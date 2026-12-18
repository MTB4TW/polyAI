"""Strategy-target z conditioning (stratz_v1, py_rl/cleanrl/cleanrl/strategy_z.py). Synthetic, no engine:

- the statistic, its vector, the match score and the gated pseudo-reward (loss pays 0, the free z pays 0);
- the bank (fingerprint rows, by-turn rows, hand-written rows, score filter) and the fingerprint file unchanged
  without POLYVISION_STRATZ_TURN;
- the runtime: one z per (slot, episode), free share, update / bootstrap rows, pruning, the global RNGs untouched,
  the pseudo-reward on each game's last row;
- the network: spatial_resnet_any+stratz_v1 warm-started from spatial_resnet_any (by --init-from) gives the same
  logits and value with no z, a zero z, the free z or any z (zero-initialised input); rows without z columns play the
  free z; the any-size width detection;
- the trainer checks (flag and arch together, fingerprint required) and the update inputs (z columns appended only
  when the runtime is set).
"""

import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from py_rl.cleanrl.cleanrl import league_roles as LR
from py_rl.cleanrl.cleanrl import strategy_z as SZ

PHASE1_N = 63913
BASE_ENV = {"POLYVISION_RULES": "tribes_2020"}


def _clean_env(extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("POLYVISION_")}
    env.update(extra)
    return patch.dict(os.environ, env, clear=True)


def _info(outcome="win", order="RIDING,ROADS,FREE_SPIRIT,ARCHERY", byturn=None, roads=7, giants=1, cities=4):
    info = {"combat_outcome": outcome, "league_fp_tech_order": order, "combat_end_raw_roads_ours": roads,
            "combat_end_raw_giants_ours": giants, "combat_end_raw_numCities_ours": cities}
    if byturn is not None:
        r, g, c = byturn
        info.update({"league_fp_byturn_roads": r, "league_fp_byturn_giants": g, "league_fp_byturn_cities": c,
                     "league_fp_byturn_turn": 10.0})
    return info


class StatisticTests(unittest.TestCase):
    def test_vector_layout(self):
        self.assertEqual(SZ.STRATZ_DIM, 1 + 3 * 25 + 3)
        np.testing.assert_array_equal(SZ.encode_z(None), np.zeros(SZ.STRATZ_DIM, np.float32))
        z = SZ.encode_z(SZ.make_stats(["RIDING", "ROADS", "NOT_A_TECH_42"], roads=5, giants=1, cities=10))
        self.assertEqual(z[0], 1.0)
        self.assertEqual(z[1 + LR.FP_TECHS.index("RIDING")], 1.0)
        self.assertEqual(z[1 + 25 + LR.FP_TECHS.index("ROADS")], 1.0)
        self.assertEqual(float(z[1 + 50:1 + 75].sum()), 0.0)  # an unknown raw id has no column
        np.testing.assert_allclose(z[-3:], [0.5, 0.5, 2.0])

    def test_game_stats_prefers_by_turn_counts(self):
        self.assertIsNone(SZ.game_stats({"combat_outcome": "win"}))  # no fingerprint: no statistic
        end = SZ.game_stats(_info())
        self.assertEqual(end, {"techs": ["RIDING", "ROADS", "FREE_SPIRIT"], "roads": 7.0, "giants": 1.0, "cities": 4.0})
        by = SZ.game_stats(_info(byturn=(2, 0, 3)))
        self.assertEqual((by["roads"], by["giants"], by["cities"]), (2.0, 0.0, 3.0))

    def test_fingerprint_round_trip(self):
        st = SZ.stats_from_fingerprint(LR.fingerprint(_info()))
        self.assertEqual(st, SZ.game_stats(_info()))
        self.assertEqual(SZ.stats_from_fingerprint(LR.fingerprint(_info(order="RIDING")))["techs"], ["RIDING"])
        self.assertIsNone(SZ.stats_from_fingerprint([1.0, 2.0]))

    def test_levenshtein_and_match(self):
        self.assertEqual(SZ.levenshtein("abc", "abc"), 0)
        self.assertEqual(SZ.levenshtein("abc", "acb"), 2)
        self.assertEqual(SZ.levenshtein("abc", ""), 3)
        a = SZ.make_stats(["RIDING", "ROADS", "FREE_SPIRIT"], 4, 1, 3)
        self.assertAlmostEqual(SZ.match_score(a, a), 1.0)
        b = SZ.make_stats(["RIDING", "FREE_SPIRIT", "ROADS"], 6, 1, 0)  # 2 edits; roads 2 off (tol 5); cities 3 off
        expect = 0.5 * (1 - 2 / 3) + 0.5 * np.mean([1 - 2 / 5, 1.0, 0.0])
        self.assertAlmostEqual(SZ.match_score(a, b), expect)
        far = SZ.make_stats(["HUNTING", "MINING", "SAILING"], 40, 9, 20)
        self.assertEqual(SZ.match_score(a, far), 0.0)

    def test_bonus_paid_only_when_not_lost_and_z_active(self):
        z = SZ.game_stats(_info())
        self.assertAlmostEqual(SZ.stratz_bonus(_info("win"), z, 2.0), 2.0)
        self.assertEqual(SZ.stratz_bonus(_info("loss"), z, 2.0), 0.0)
        self.assertAlmostEqual(SZ.stratz_bonus(_info("timeout"), z, 2.0, gate=0.5), 2.0)
        self.assertEqual(SZ.stratz_bonus(_info("timeout"), z, 2.0, gate=1.0), 0.0)
        self.assertEqual(SZ.stratz_bonus(_info("win"), None, 2.0), 0.0)   # the free z
        self.assertEqual(SZ.stratz_bonus(_info("win"), z, 0.0), 0.0)      # coefficient off
        self.assertEqual(SZ.stratz_bonus({"combat_outcome": "win"}, z, 2.0), 0.0)  # no fingerprint in the info
        # the league's own score wins over the outcome (a draw-like 0.5 is not lost)
        self.assertAlmostEqual(SZ.stratz_bonus(dict(_info("loss"), combat_league_score=0.5), z, 1.0), 1.0)


class BankTests(unittest.TestCase):
    def test_sources_and_score_filter(self):
        with tempfile.TemporaryDirectory() as d:
            fp = os.path.join(d, "main.jsonl")
            LR.append_fingerprints(fp, [(0, _info("win")), (1, _info("loss", order="HUNTING"))])
            byturn = os.path.join(d, "lexp_c0.jsonl")
            LR.append_fingerprints(byturn, [(0, _info("timeout", byturn=(1, 0, 2)))])
            hand = os.path.join(d, "bank.jsonl")
            with open(hand, "w") as f:
                f.write(json.dumps({"techs": ["ORGANIZATION", "FARMING"], "roads": 0, "giants": 0, "cities": 2}) + "\n")
                f.write("not json\n")
            own = os.path.join(d, "own", "games.jsonl")
            self.assertEqual(SZ.append_games(own, [(3, _info("win", order="CLIMBING")), (4, {"combat_outcome": "win"})]), 1)
            bank = SZ.load_bank([fp, byturn, hand, own, os.path.join(d, "missing.jsonl")], min_score=0.5)
            self.assertEqual([b["techs"][0] for b in bank], ["RIDING", "RIDING", "ORGANIZATION", "CLIMBING"])
            self.assertEqual((bank[1]["roads"], bank[1]["cities"]), (1.0, 2.0))  # the by-turn row's own statistic
            self.assertEqual(len(SZ.load_bank([fp, byturn], min_score=1.0)), 1)

    def test_bank_keeps_only_targets_of_the_runs_count_kind(self):
        """Under POLYVISION_STRATZ_TURN the games report turn-N counts: end-of-game targets (fingerprint vectors, own
        rows without by-turn counts) would set unreachable roads / cities targets, and vice versa."""
        with tempfile.TemporaryDirectory() as d:
            fp = os.path.join(d, "main.jsonl")
            LR.append_fingerprints(fp, [(0, _info("win"))])                              # end counts
            byturn = os.path.join(d, "lexp_c0.jsonl")
            LR.append_fingerprints(byturn, [(0, _info("win", order="HUNTING", byturn=(1, 0, 2)))])
            own = os.path.join(d, "games.jsonl")
            SZ.append_games(own, [(0, _info("win", order="CLIMBING")),
                                  (1, _info("win", order="MINING", byturn=(2, 0, 2)))])
            hand = os.path.join(d, "bank.jsonl")
            with open(hand, "w") as f:
                f.write(json.dumps({"techs": ["ORGANIZATION"], "roads": 0, "giants": 0, "cities": 2}) + "\n")
            paths = [fp, byturn, own, hand]
            first = lambda bank: [b["techs"][0] for b in bank]  # noqa: E731
            self.assertEqual(first(SZ.load_bank(paths)), ["RIDING", "HUNTING", "CLIMBING", "MINING", "ORGANIZATION"])
            self.assertEqual(first(SZ.load_bank(paths, by_turn=True)), ["HUNTING", "MINING", "ORGANIZATION"])
            self.assertEqual(first(SZ.load_bank(paths, by_turn=False)), ["RIDING", "CLIMBING", "ORGANIZATION"])
            cfg = SZ.StratZConfig(sources=[fp, byturn, hand])
            with patch.dict(os.environ, {"POLYVISION_STRATZ_TURN": "10"}):
                rt = SZ.StratZRuntime(cfg, own_games_path=own)
            rt.reload()
            self.assertTrue(rt.by_turn)
            self.assertEqual(first(rt.bank), ["HUNTING", "ORGANIZATION", "MINING"])
            with patch.dict(os.environ, {"POLYVISION_STRATZ_TURN": ""}):
                rt = SZ.StratZRuntime(cfg, own_games_path=own)
            rt.reload()
            self.assertEqual(first(rt.bank), ["RIDING", "ORGANIZATION", "CLIMBING"])

    def test_fingerprint_rows_unchanged_without_by_turn_fields(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "f.jsonl")
            LR.append_fingerprints(p, [(0, _info("win"))])
            row = json.loads(open(p).read())
            self.assertEqual(list(row), ["fp", "score"])
            expect = json.dumps({"fp": [round(float(x), 4) for x in LR.fingerprint(_info("win"))], "score": 1.0})
            self.assertEqual(open(p).read(), expect + "\n")


class FakeStore:
    def __init__(self, slots, episodes, done):
        self.cols = {"slot": np.asarray(slots), "episode": np.asarray(episodes, dtype=np.int64),
                     "done_next": np.asarray(done, dtype=bool), "reward": np.zeros(len(slots), dtype=np.float32)}
        self.n = len(slots)

    def col(self, name):
        return self.cols[name][: self.n]

    def segment_order(self):
        from py_rl.cleanrl.cleanrl.rollout_store import RolloutStore
        return RolloutStore.segment_order(self)


class RuntimeTests(unittest.TestCase):
    def _rt(self, free=0.0, coef=1.0, bank=True):
        rt = SZ.StratZRuntime(SZ.StratZConfig(coef=coef, free_prob=free), seed=1)
        if bank:
            rt.bank = [SZ.make_stats(["RIDING", "ROADS", "FREE_SPIRIT"], 7, 1, 4),
                       SZ.make_stats(["HUNTING", "FORESTRY", "MATHEMATICS"], 0, 0, 2)]
        return rt

    def test_one_z_per_game_and_free_share(self):
        before = (np.random.get_state()[1].copy(), torch.random.get_rng_state().clone())
        rt = self._rt()
        z1 = rt.z_rows([0, 0, 1], [5, 5, 2])
        np.testing.assert_array_equal(z1[0], z1[1])
        np.testing.assert_array_equal(rt.z_rows([0], [5])[0], z1[0])
        self.assertTrue((z1[:, 0] == 1.0).all())
        self.assertEqual(rt.current, {0: 5, 1: 2})
        np.testing.assert_array_equal(np.random.get_state()[1], before[0])  # global numpy / torch streams untouched
        self.assertTrue(torch.equal(torch.random.get_rng_state(), before[1]))
        free = self._rt(free=1.0).z_rows(np.arange(20), np.zeros(20))
        self.assertEqual(float(np.abs(free).sum()), 0.0)
        empty = self._rt(bank=False).z_rows([0], [0])  # an empty bank: the free z
        self.assertEqual(float(np.abs(empty).sum()), 0.0)

    def test_update_and_bootstrap_rows_then_prune(self):
        rt = self._rt()
        obs = np.ones((4, 6), np.float32)  # 3 real rows + 1 padding row
        out = rt.augment_update(obs, [0, 1, 1], [3, 7, 8], 3)
        self.assertEqual(out.shape, (4, 6 + SZ.STRATZ_DIM))
        np.testing.assert_array_equal(out[:, :6], obs)
        np.testing.assert_array_equal(out[0, 6:], rt.target(0, 3)[0])
        self.assertEqual(float(np.abs(out[3, 6:]).sum()), 0.0)
        boot = rt.augment_boot(np.ones((3, 6), np.float32), np.array([False, True, False]))
        np.testing.assert_array_equal(boot[0, 6:], rt.target(0, 3)[0])
        self.assertEqual(float(np.abs(boot[1, 6:]).sum()), 0.0)  # a new game: masked by 1 - done
        self.assertEqual(float(np.abs(boot[2, 6:]).sum()), 0.0)  # a slot never seen
        rt.prune()
        self.assertEqual(set(rt.memo), {(0, 3), (1, 8)})

    def test_row_policy_appends_z(self):
        rt = self._rt()
        seen = {}

        def inner(obs, legal, keys):
            seen["obs"] = obs
            return "ok"

        self.assertEqual(rt.wrap(inner)(np.zeros((2, 5), np.float32), None, (np.array([0, 1]), np.array([1, 1]),
                                                                           np.array([0, 0]))), "ok")
        self.assertEqual(seen["obs"].shape, (2, 5 + SZ.STRATZ_DIM))
        np.testing.assert_array_equal(seen["obs"][1, 5:], rt.target(1, 1)[0])

    def test_pseudo_reward_on_each_games_last_row(self):
        rt = self._rt(coef=2.0)
        rt.memo[(0, 1)] = (SZ.encode_z(rt.bank[0]), rt.bank[0])   # slot 0's first game: target = the game itself
        rt.memo[(0, 2)] = (SZ.encode_z(rt.bank[0]), rt.bank[0])   # its second game: lost
        rt.memo[(1, 4)] = (SZ.encode_z(None), None)               # slot 1: the free z
        # rows: slot 0 ep 1 (2 rows, ends), slot 1 ep 4 (ends), slot 0 ep 2 (ends)
        st = FakeStore([0, 0, 1, 0], [1, 1, 4, 2], [False, True, True, True])
        infos = [(0, _info("win")), (1, _info("win")), (0, _info("loss"))]
        paid, total, match, active = rt.apply_bonus(st, infos)
        self.assertEqual((paid, active), (1, 2))
        self.assertAlmostEqual(total, 2.0)
        np.testing.assert_allclose(st.cols["reward"], [0, 2.0, 0, 0])
        # counts that disagree: the slot is skipped
        st2 = FakeStore([0], [1], [True])
        self.assertEqual(rt.apply_bonus(st2, [(0, _info()), (0, _info())])[0], 0)

    def test_after_collect_writes_own_games_and_reloads(self):
        with tempfile.TemporaryDirectory() as d:
            own = os.path.join(d, "stratz", "games.jsonl")
            rt = SZ.StratZRuntime(SZ.StratZConfig(coef=1.0, reload_every=1), seed=0, own_games_path=own)
            self.assertEqual(rt.reload(), 0)
            logs = rt.after_collect(FakeStore([0], [0], [True]), [(0, _info("win"))])
            self.assertEqual(logs["bank_size"], 1)  # this run's win joined its own bank
            self.assertEqual(rt.bank[0]["techs"], ["RIDING", "ROADS", "FREE_SPIRIT"])
            self.assertEqual(repr(rt), "StratZRuntime(stratz_v1)")

    def test_config_from_environ(self):
        cfg = SZ.StratZConfig.from_environ({}, league_fingerprints_dir="/x/fingerprints")
        self.assertEqual((cfg.coef, cfg.gate, cfg.free_prob), (0.0, 0.5, 0.25))
        self.assertEqual(cfg.sources, ["/x/fingerprints/*.jsonl"])
        cfg = SZ.StratZConfig.from_environ({"POLYVISION_STRATZ_SOURCES": "a/*.jsonl, b.jsonl",
                                            "POLYVISION_STRATZ_COEF": "3", "POLYVISION_STRATZ_FREE_PROB": "0"})
        self.assertEqual((cfg.sources, cfg.coef, cfg.free_prob), (["a/*.jsonl", "b.jsonl"], 3.0, 0.0))
        with self.assertRaises(ValueError):
            SZ.StratZConfig.from_environ({"POLYVISION_STRATZ_FREE_PROB": "2"})


class TrainerCheckTests(unittest.TestCase):
    def test_flag_and_arch_go_together(self):
        any_z = "spatial_resnet_any+stratz_v1+tribe_guess"
        self.assertFalse(SZ.check_trainer_args("spatial_resnet_any", environ={}))
        fp = {"POLYVISION_STRATZ": "1", "POLYVISION_LEAGUE_FINGERPRINT": "1"}
        self.assertTrue(SZ.check_trainer_args(any_z, environ=fp))
        self.assertTrue(SZ.check_trainer_args(any_z, environ={"POLYVISION_STRATZ": "1", "POLYVISION_LEAGUE_ROLE": "main"}))
        for arch, env in ((any_z, {}), ("spatial_resnet_any", fp), (any_z, {"POLYVISION_STRATZ": "1"})):
            with self.assertRaises(SystemExit):
                SZ.check_trainer_args(arch, environ=env)
        with self.assertRaises(SystemExit):
            SZ.check_trainer_args(any_z, norm_obs=True, environ=fp)
        with self.assertRaises(ValueError):
            SZ.stratz_enabled({"POLYVISION_STRATZ": "maybe"})
        self.assertEqual(SZ.without_stratz_suffix(any_z), "spatial_resnet_any+tribe_guess")

    def test_update_inputs_get_z_only_with_the_runtime(self):
        from py_rl.cleanrl.cleanrl.ppo_ragged import ragged_update_host
        from py_rl.cleanrl.cleanrl.rollout_store import LearnerRows, RolloutStore

        D, F = 7, 4
        st = RolloutStore(D, F, capacity=8)
        g = np.random.default_rng(0)
        L = 3
        rows = LearnerRows(obs=g.random((L, D)).astype(np.float32), legal_offsets=np.array([0, 2, 3, 5]),
                           legal_gid=np.array([0, 4, 1, 0, 9], np.int32), legal_feats=g.random((5, F)).astype(np.float32),
                           selected_slot=np.zeros(L, np.int16), action=np.array([0, 1, 9], np.int32),
                           logprob=np.zeros(L, np.float32), value=np.zeros(L, np.float32), done=np.zeros(L, bool),
                           turn_count=np.zeros(L, np.int16), slot=np.array([0, 1, 0]), episode=np.array([2, 5, 2]),
                           decision=np.arange(L), forward_group_id=np.zeros(L, np.int32),
                           group_width=np.full(L, 32, np.int16), priv_obs=None)
        idx = st.append(rows)
        st.set_reward(idx, np.ones(L, np.float32), np.array([False, False, True]))
        batch = SimpleNamespace(store=st, boot_obs=g.random((2, D)).astype(np.float32), boot_priv=None,
                                boot_done=np.array([False, False]))
        args = SimpleNamespace(max_legal_actions=32, actor_mode="legal_features")
        plain = ragged_update_host(batch, args, 32, pad_rows=4)
        self.assertEqual(plain["obs"].shape, (4, D))
        rt = SZ.StratZRuntime(SZ.StratZConfig(free_prob=0.0), seed=0)
        rt.bank = [SZ.make_stats(["RIDING"], 1, 0, 2)]
        args.stratz_runtime = rt
        h = ragged_update_host(batch, args, 32, pad_rows=4)
        self.assertEqual(h["obs"].shape, (4, D + SZ.STRATZ_DIM))
        np.testing.assert_array_equal(h["obs"][:, :D], plain["obs"])
        self.assertTrue((h["obs"][:3, D] == 1.0).all())  # the three real rows carry an active z
        self.assertEqual(float(np.abs(h["obs"][3, D:]).sum()), 0.0)  # padding
        self.assertEqual(h["boot_obs"].shape, (2, D + SZ.STRATZ_DIM))
        np.testing.assert_array_equal(h["boot_obs"][1, D:], rt.target(1, 5)[0])
        for k in ("actions", "rewards", "dones", "values", "groups", "widths"):
            np.testing.assert_array_equal(h[k], plain[k])


class LauncherTests(unittest.TestCase):
    def test_league_launcher_flags(self):
        from tools.batched import launch_league as LL
        from tools.tests.test_league_new_model import LauncherNewModelTests

        ns = LauncherNewModelTests().ns
        with tempfile.TemporaryDirectory() as tmp:
            init = os.path.join(tmp, "m.cleanrl_model")
            for f in (init, init + ".action_interface.json"):
                open(f, "w").close()
            root = os.path.join(os.path.realpath(tmp), "league")
            with patch.dict(os.environ, {"KEVINZ_CHAMPION_WEIGHTS": "/w.npz"}):
                _, off = LL.build_all(ns(init, root, arch="spatial_resnet_any"))
                self.assertFalse(any(k.startswith("POLYVISION_STRATZ") for _, _, e in off for k in e))
                with self.assertRaises(SystemExit):  # the flag needs the +stratz_v1 arch
                    LL.build_all(ns(init, root, arch="spatial_resnet_any", stratz_coef=2.0))
                _, on = LL.build_all(ns(init, root, arch="spatial_resnet_any+stratz_v1", stratz_coef=2.0,
                                        stratz_turn=8))
            env = {r: e for r, _, e in on}
            for r, e in env.items():
                self.assertEqual((e["POLYVISION_STRATZ"], e["POLYVISION_STRATZ_TURN"],
                                  e["POLYVISION_LEAGUE_FINGERPRINT"]), ("1", "8", "1"), r)
            self.assertEqual((env["main"]["POLYVISION_STRATZ_COEF"], env["main"]["POLYVISION_STRATZ_FREE_PROB"]),
                             ("2.0", "0.25"))
            for r in ("main_exploiter", "league_exploiter"):  # the exploiters play the free z, unpaid
                self.assertEqual((env[r]["POLYVISION_STRATZ_COEF"], env[r]["POLYVISION_STRATZ_FREE_PROB"]), ("0", "1"))


class NetworkTests(unittest.TestCase):
    def setUp(self):
        self._env = _clean_env(BASE_ENV)
        self._env.start()
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()
        self._env.stop()

    def _make(self, arch, seed):
        from py_rl.cleanrl.cleanrl.agent_factory import make_agent
        envs = SimpleNamespace(single_observation_space=None, single_action_space=SimpleNamespace(n=PHASE1_N))
        torch.manual_seed(seed)
        return make_agent(envs, network_arch=arch, actor_mode="legal_features", legal_action_feature_dim=47,
                          max_legal_actions=512).eval()

    def _save(self, agent, arch, name):
        path = os.path.join(self.tmp.name, name + ".cleanrl_model")
        torch.save(agent.state_dict(), path)
        meta = {"network_arch": arch, "actor_mode": "legal_features", "map_width": 11, "map_height": 11,
                "observation_dim": 6424, "action_space_n": PHASE1_N, "legal_action_feature_dim": 47,
                "legal_action_feature_version": "v1", "phase1_environment_version": "phase1_v1"}
        with open(path + ".action_interface.json", "w") as f:
            json.dump(meta, f)
        return path, meta

    def _inputs(self, agent, B=3, K=50, seed=5):
        g = torch.Generator().manual_seed(seed)
        x = torch.rand(B, agent.spatial_dim + agent.scalar_dim, generator=g)
        legal = dict(legal_global_ids=torch.randint(0, PHASE1_N, (B, K), generator=g),
                     legal_action_valid_mask=torch.ones(B, K, dtype=torch.bool),
                     legal_action_features=torch.rand(B, K, 47, generator=g))
        return x, legal

    def _outputs(self, agent, x, legal):
        with torch.no_grad():
            d = agent.get_action_distribution(x, **legal)
            sel = torch.zeros(x.shape[0], dtype=torch.long)
            _, _, logp, ent, v = agent.get_action_and_value(x, selected_slot=sel, **legal)
            return d.logits, agent.get_value(x), logp, ent, v

    def test_warm_start_equality_with_z_off_zero_or_any(self):
        from py_rl.cleanrl.cleanrl.init_from import InitFromError, apply_init_from
        from py_rl.cleanrl.cleanrl.spatial_any import new_parameter_names

        src = self._make("spatial_resnet_any+nseat_value", 1)
        with torch.no_grad():  # non-zero new layers, so the comparison exercises the whole network
            for name, p in src.named_parameters():
                if any(t in name for t in ("gpb", "u_up", "opponent_encoder.proj")):
                    p.add_(torch.randn_like(p) * 0.1)
        path, meta = self._save(src, "spatial_resnet_any+nseat_value", "src")
        arch = "spatial_resnet_any+nseat_value+stratz_v1"
        dst = self._make(arch, 2)
        self.assertEqual(dst.strategy_z_dim, SZ.STRATZ_DIM)
        rep = apply_init_from(dst, path, target_meta=dict(meta, network_arch=arch), network_arch=arch)
        self.assertEqual(rep["kept_fresh"], ["stratz_input.weight"])
        self.assertEqual(new_parameter_names(dst, rep), ["stratz_input.weight"])
        self.assertEqual(float(dst.stratz_input.weight.detach().abs().sum()), 0.0)
        x, legal = self._inputs(src)
        ref = self._outputs(src, x, legal)
        g = torch.Generator().manual_seed(7)
        for z in (None, torch.zeros(3, SZ.STRATZ_DIM), torch.rand(3, SZ.STRATZ_DIM, generator=g),
                  torch.as_tensor(np.stack([SZ.encode_z(SZ.make_stats(["RIDING", "ROADS"], 3, 1, 4))] * 3))):
            xz = x if z is None else torch.cat([x, z], dim=1)
            for a, b in zip(self._outputs(dst, xz, legal), ref):
                torch.testing.assert_close(a, b, rtol=0, atol=0)  # bit for bit: the z layer adds exactly 0
        # z dropped by a later --init-from: refused
        path2, meta2 = self._save(dst, arch, "dst")
        plain = self._make("spatial_resnet_any+nseat_value", 3)
        with self.assertRaises(InitFromError):
            apply_init_from(plain, path2, target_meta=dict(meta2, network_arch="spatial_resnet_any+nseat_value"),
                            network_arch="spatial_resnet_any+nseat_value")

    def test_trained_z_changes_the_policy_but_rows_without_z_play_the_free_z(self):
        src = self._make("spatial_resnet_any", 1)
        dst = self._make("spatial_resnet_any+stratz_v1", 2)
        missing, unexpected = dst.load_state_dict(src.state_dict(), strict=False)
        self.assertEqual((list(missing), list(unexpected)), (["stratz_input.weight"], []))
        with torch.no_grad():
            dst.stratz_input.weight.copy_(torch.randn_like(dst.stratz_input.weight))
        x, legal = self._inputs(src)
        z = torch.as_tensor(np.stack([SZ.encode_z(SZ.make_stats(["RIDING", "ROADS", "CLIMBING"], 3, 1, 4))] * 3))
        ref = self._outputs(src, x, legal)
        for a, b in zip(self._outputs(dst, x, legal), ref):  # the free z (no columns) == the plain network
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        for a, b in zip(self._outputs(dst, torch.cat([x, torch.zeros_like(z)], 1), legal), ref):  # zero z too
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.assertFalse(torch.allclose(self._outputs(dst, torch.cat([x, z], 1), legal)[0], ref[0]))
        # a gradient reaches the z layer through the scalar branch
        dst.train()
        _, _, logp, _, v = dst.get_action_and_value(torch.cat([x, z], 1), selected_slot=torch.zeros(3, dtype=torch.long),
                                                    **legal)
        (logp.sum() + v.sum()).backward()
        self.assertGreater(float(dst.stratz_input.weight.grad.abs().sum()), 0.0)

    def test_width_detection_any_size(self):
        from py_rl.cleanrl.cleanrl.spatial_any import SpatialAnyAgent
        env = SimpleNamespace(single_observation_space=None, single_action_space=SimpleNamespace(n=PHASE1_N))
        with _clean_env({**BASE_ENV, "POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1",
                         "POLYVISION_ANY_SIZE": "1"}):
            for P in (11, 16):
                ag = SpatialAnyAgent(env, max_legal_actions=512, legal_action_feature_dim=50, legal_int_columns=True,
                                     board_size=P, any_size=True, strategy_z=True)
                w = ag.spatial_channels * P * P + ag.scalar_dim
                x = torch.zeros(2, w)
                self.assertIsNone(ag.split_z(x)[1])
                xo, z = ag.split_z(torch.cat([x, torch.ones(2, SZ.STRATZ_DIM)], 1))
                self.assertEqual((tuple(xo.shape), tuple(z.shape)), ((2, w), (2, SZ.STRATZ_DIM)))
                self.assertEqual(ag.pad_of(xo), P)

    def test_factory_suffixes(self):
        self.assertEqual(self._make("spatial_resnet_any", 0).strategy_z_dim, 0)
        self.assertFalse(hasattr(self._make("spatial_resnet_any", 0), "stratz_input"))
        with self.assertRaises(ValueError):
            self._make("spatial_resnet_any+stratz_v2", 0)
        self.assertEqual(self._make("spatial_resnet_any+stratz_v1+nseat_value", 0).strategy_z_dim, SZ.STRATZ_DIM)

    def test_anchor_strips_z(self):
        src = self._make("spatial_resnet_any", 1)
        src._boost = [([1], 0.1)]
        anchor = SZ.stripped_anchor(src)
        self.assertEqual(anchor._boost, [([1], 0.1)])
        x, legal = self._inputs(src)
        with torch.no_grad():
            a = anchor.get_action_distribution(torch.cat([x, torch.ones(3, SZ.STRATZ_DIM)], 1), **legal).logits
            torch.testing.assert_close(a, src.get_action_distribution(x, **legal).logits, rtol=0, atol=0)


class EnvCountsTests(unittest.TestCase):
    def test_turn_setting_and_counts(self):
        from pol_env.Tribes.py import polybots_env as PE
        self.assertEqual(PE.stratz_turn_of_environ({}), 0)
        self.assertEqual(PE.stratz_turn_of_environ({"POLYVISION_STRATZ_TURN": "10"}), 10)
        state = {"tribes": {"0": {"cities": 3, "score": 0, "kills": 0}, "1": {"cities": 1, "score": 0, "kills": 0}},
                 "units": [{"tribe": 0, "type": "SUPERUNIT"}, {"tribe": 1, "type": "SUPERUNIT"}],
                 "cities": [{"id": 1, "tribe": 0}], "tileCity": [[1, 1], [0, 1]], "road": [[1, 0], [0, 1]]}
        c = PE.stratz_counts(state, 10)
        self.assertEqual(c, {"league_fp_byturn_roads": 2.0, "league_fp_byturn_giants": 1.0,
                             "league_fp_byturn_cities": 3.0, "league_fp_byturn_turn": 10.0})
        info = _info(byturn=None)
        info.update(c)
        self.assertEqual(SZ.game_stats(info)["roads"], 2.0)

    def test_fingerprint_hooks_record_only_with_the_turn_set(self):
        from pol_env.Tribes.py import polybots_env as PE

        state = {"tribes": {"0": {"cities": 2, "score": 0, "kills": 0}}, "units": [], "cities": [],
                 "tileCity": [], "road": []}
        env = PE.PolybotsCombatEnv.__new__(PE.PolybotsCombatEnv)
        env._state = state
        env.game = SimpleNamespace(turns_ended={1: 4})
        env.learner_seat = 1
        for turn_setting, expect_by in ((0, False), (3, True)):
            env.stratz_turn = turn_setting
            env._fp = {"trained": {}, "first_attack": -1, "tech_turn": {}, "tech_order": []}
            env._fingerprint_action({"type": "RESEARCH_TECH", "tech_type": "RIDING"}, 1)
            self.assertNotIn("byturn", env._fp)
            env._fingerprint_action({"type": "END_TURN"}, 3)
            self.assertEqual("byturn" in env._fp, expect_by)
            out = env._fingerprint_info([])
            self.assertEqual("league_fp_byturn_turn" in out, expect_by)
            if expect_by:
                self.assertEqual(out["league_fp_byturn_turn"], 3.0)
                self.assertEqual(out["league_fp_byturn_cities"], 2.0)
        # a game over before turn N: its end counts
        env.stratz_turn = 10
        env._fp = {"trained": {}, "first_attack": -1, "tech_turn": {}, "tech_order": []}
        self.assertEqual(env._fingerprint_info([])["league_fp_byturn_turn"], 4.0)
        # an env object built before this change (no attribute): nothing new
        del env.stratz_turn
        env._fp = {"trained": {}, "first_attack": -1, "tech_turn": {}, "tech_order": []}
        env._fingerprint_action({"type": "END_TURN"}, 30)
        self.assertNotIn("league_fp_byturn_turn", env._fingerprint_info([]))


if __name__ == "__main__":
    unittest.main()
