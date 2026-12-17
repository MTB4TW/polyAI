"""CHANGELOG 190: league roles (DESIGN.md section 5): main, main exploiter, league exploiter.

league_roles.py (role config, atomic publish, exploiter cycle, LR schedules, fingerprints, novelty), the role branches
and pairing sampler in combat_selfplay.py, the fingerprint / pairing fields of polybots_env, the batched sharing and
SnapshotPool eviction, ppo_batched's LR flags, ppo_ragged's role checks and the launcher's dry run. No Java, no engine.

    .venv/bin/python -m pytest -q tools/tests/test_league_roles.py
"""

import contextlib
import io
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

# combat mode for this module only (imports below, and its tests via setUpModule): restored afterwards so the Phase 1
# tests collected after it in the same process see the environment they expect
_COMBAT_ENV = {"POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots"}
_SAVED_ENV = {k: os.environ.get(k) for k in _COMBAT_ENV}


def _restore_env():
    for k, v in _SAVED_ENV.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def setUpModule():
    for k, v in _COMBAT_ENV.items():
        os.environ.setdefault(k, v)


def tearDownModule():
    _restore_env()


setUpModule()

from pol_env.Tribes.py import combat_selfplay as S  # noqa: E402
from pol_env.Tribes.py import polybots_env as pe  # noqa: E402
from py_rl.cleanrl.cleanrl import league_roles as LR  # noqa: E402
from py_rl.cleanrl.cleanrl import ppo_ragged as ppo_mod  # noqa: E402
from tools.tests.polybots_fakes import FakeBatch, FakeEncoder, FakeEngine  # noqa: E402
from tools.tests.test_polybots_env import gid_of, weights  # noqa: E402

_restore_env()


def touch_ckpt(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for f in (path, path + ".action_interface.json"):
        with open(f, "w") as fh:
            fh.write("x")
    return path


def fake_loader(path, _wrapper):
    return SimpleNamespace(path=path)


def game(outcome, branch="target", opp="main/latest", **kw):
    info = {"combat_league_opponent": opp, "combat_league_branch": branch, "combat_outcome": outcome}
    info["combat_league_score"] = 1.0 if outcome == "win" else 0.0 if outcome == "loss" else 0.5
    info.update(kw)
    return info


# --- league_roles.py ------------------------------------------------------------------------------------------

class RoleConfigTests(unittest.TestCase):
    def test_unset_is_none_and_defaults_per_role(self):
        self.assertIsNone(LR.RoleConfig.from_env({}))
        self.assertIsNone(LR.RoleConfig.from_env({LR.ROLE_ENV_VAR: " "}))
        m = LR.RoleConfig.from_env({LR.ROLE_ENV_VAR: "main", LR.ROOT_ENV_VAR: "/tmp/lg"})
        self.assertEqual((m.reset_prob, m.novelty_beta, m.exploiter), (1.0, 0.0, False))
        me = LR.RoleConfig.from_env({LR.ROLE_ENV_VAR: "main_exploiter", LR.ROOT_ENV_VAR: "/tmp/lg"})
        self.assertEqual((me.reset_prob, me.novelty_gate, me.prefix), (1.0, 1.0, "mexp"))
        le = LR.RoleConfig.from_env({LR.ROLE_ENV_VAR: "league_exploiter", LR.ROOT_ENV_VAR: "/tmp/lg"})
        self.assertEqual((le.reset_prob, le.novelty_gate, le.prefix), (0.25, 0.5, "lexp"))
        self.assertGreater(le.novelty_beta, 0)
        self.assertEqual(le.pool_dir, "/tmp/lg/pool")
        self.assertEqual(me.main_latest, "/tmp/lg/main/latest.cleanrl_model")
        self.assertEqual(me.league_environ()["POLYVISION_COMBAT_LEAGUE_TARGET"], me.main_latest)
        self.assertEqual(m.name_for(250000, 3), "main_250000")
        self.assertEqual(le.name_for(250000, 3), "lexp_c3")

    def test_errors(self):
        with self.assertRaises(ValueError):
            LR.RoleConfig.from_env({LR.ROLE_ENV_VAR: "coach", LR.ROOT_ENV_VAR: "/x"})
        with self.assertRaises(ValueError):
            LR.RoleConfig.from_env({LR.ROLE_ENV_VAR: "main"})  # no root
        with self.assertRaises(ValueError):
            LR.RoleConfig.from_env({LR.ROLE_ENV_VAR: "main", LR.ROOT_ENV_VAR: "/x",
                                    "POLYVISION_LEAGUE_RESET_PROB": "2"})


class PublishTests(unittest.TestCase):
    def test_atomic_sidecar_first_and_cycles(self):
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            pool = os.path.join(tmp, "pool")
            order = []
            real = os.replace

            def spy(a, b):
                order.append(os.path.basename(b))
                return real(a, b)

            with mock.patch.object(os, "replace", spy):
                p = LR.publish({"w": torch.ones(2)}, {"m": 1}, pool, "mexp_c0")
            self.assertEqual(order, ["mexp_c0.cleanrl_model.action_interface.json", "mexp_c0.cleanrl_model"])
            self.assertEqual(sorted(os.listdir(pool)), ["mexp_c0.cleanrl_model",
                                                        "mexp_c0.cleanrl_model.action_interface.json"])
            self.assertTrue(torch.equal(torch.load(p)["w"], torch.ones(2)))
            with open(p + ".action_interface.json") as f:
                self.assertEqual(json.load(f), {"m": 1})
            LR.publish({"w": torch.ones(1)}, {}, pool, "mexp_c2.cleanrl_model")
            open(os.path.join(pool, "mexp_c5.cleanrl_model"), "w").close()  # no sidecar: not published
            self.assertEqual(LR.published_cycles(pool, "mexp"), [0, 2])


class ExploiterCycleTests(unittest.TestCase):
    def cfg(self, role="main_exploiter", **kw):
        base = dict(role=role, root="/tmp/lg", cycle_steps=1000, min_games=10, window=20,
                    reset_prob=1.0 if role == "main_exploiter" else 0.25)
        base.update(kw)
        return LR.RoleConfig(**base)

    def test_publish_on_win_rate_after_min_games_and_reset(self):
        cyc = LR.ExploiterCycle(self.cfg(), start_step=0, rng=np.random.default_rng(0))
        cyc.observe([(0, game("win"))] * 9)
        self.assertIsNone(cyc.should_publish(100))  # 9 < min_games
        cyc.observe([(0, game("win", branch="target_history"))] * 5)  # not the target: not counted
        self.assertEqual(len(cyc.scores), 9)
        cyc.observe([(1, game("loss"))])
        self.assertAlmostEqual(cyc.win_rate(), 0.9)
        self.assertEqual(cyc.should_publish(100), "win_rate")
        self.assertEqual(cyc.name(), "mexp_c0")
        self.assertTrue(cyc.after_publish(100, 7, "/p/mexp_c0"))  # the main exploiter always resets
        self.assertEqual((cyc.cycle, cyc.cycle_start_step, cyc.cycle_start_update, len(cyc.scores)), (1, 100, 7, 0))
        self.assertEqual(cyc.name(), "mexp_c1")

    def test_publish_on_cycle_steps_and_timeouts_score_half(self):
        cyc = LR.ExploiterCycle(self.cfg(), start_step=500)
        cyc.observe([(0, game("timeout"))] * 12)
        self.assertAlmostEqual(cyc.win_rate(), 0.5)
        self.assertIsNone(cyc.should_publish(1499))
        self.assertEqual(cyc.should_publish(1500), "cycle_steps")

    def test_league_exploiter_counts_every_game_and_resets_a_quarter(self):
        cyc = LR.ExploiterCycle(self.cfg("league_exploiter"), rng=np.random.default_rng(1))
        cyc.observe([(0, game("win", branch="pfsp")), (0, {"combat_outcome": "win"})])  # not a league game
        self.assertEqual(len(cyc.scores), 1)
        resets = [cyc.after_publish(0, 0) for _ in range(4000)]
        self.assertAlmostEqual(np.mean(resets), 0.25, delta=0.03)

    def test_state_round_trip(self):
        cyc = LR.ExploiterCycle(self.cfg())
        cyc.observe([(0, game("win"))] * 3)
        cyc.after_publish(300, 4, "a")
        cyc.observe([(0, game("loss"))])
        other = LR.ExploiterCycle(self.cfg())
        other.load_state(json.loads(json.dumps(cyc.state())))
        self.assertEqual(other.state(), cyc.state())

    def test_main_is_not_an_exploiter(self):
        with self.assertRaises(ValueError):
            LR.ExploiterCycle(self.cfg("main"))


class LearningRateTests(unittest.TestCase):
    def test_defaults_equal_the_old_anneal_bit_for_bit(self):
        lr0, total = 2.5e-4, 1_000_000
        for step in (0, 4096, 123457, 999999):
            self.assertEqual(LR.lr_at(lr0, 9, step, total, True), (1.0 - step / float(total)) * lr0)
        self.assertEqual(LR.lr_at(lr0, 9, 5000, total, False), lr0)

    def test_warmup_constant_floor_scale(self):
        lr0, total = 1e-3, 1000
        self.assertAlmostEqual(LR.lr_at(lr0, 1, 0, total, False, warmup_updates=4), lr0 / 4)
        self.assertAlmostEqual(LR.lr_at(lr0, 3, 0, total, False, warmup_updates=4), 3 * lr0 / 4)
        self.assertAlmostEqual(LR.lr_at(lr0, 4, 900, total, False, warmup_updates=4), lr0)  # constant after
        self.assertAlmostEqual(LR.lr_at(lr0, 50, 900, total, True, floor=0.3), 0.3 * lr0)  # anneal stops at floor
        self.assertAlmostEqual(LR.lr_at(lr0, 50, 500, total, True, floor=0.3), 0.5 * lr0)
        self.assertAlmostEqual(LR.lr_at(lr0, 50, 500, total, False, scale=0.5), 0.5 * lr0)

    def test_cycle_decay_restarts_each_cycle(self):
        lr0 = 1e-3
        cfg = LR.RoleConfig(role="main_exploiter", root="/tmp/lg", cycle_steps=1000)
        cyc = LR.ExploiterCycle(cfg, start_step=0)
        kw = dict(warmup_updates=2, floor=0.1)
        self.assertAlmostEqual(cyc.lr(lr0, 0, 1, **kw), lr0 / 2)     # warmup
        self.assertAlmostEqual(cyc.lr(lr0, 0, 2, **kw), lr0)
        self.assertAlmostEqual(cyc.lr(lr0, 500, 10, **kw), 0.55 * lr0)  # halfway to the floor
        self.assertAlmostEqual(cyc.lr(lr0, 1000, 20, **kw), 0.1 * lr0)
        self.assertAlmostEqual(cyc.lr(lr0, 5000, 20, **kw), 0.1 * lr0)  # never below the floor
        cyc.after_publish(1000, 20)
        self.assertAlmostEqual(cyc.lr(lr0, 1000, 21, **kw), lr0 / 2)  # restart with a new warmup
        self.assertAlmostEqual(cyc.lr(lr0, 1000, 22, **kw), lr0)
        self.assertAlmostEqual(cyc.lr(lr0, 1000, 22, cycle_decay=0.5, **kw), 0.5 * lr0)  # cycle 1 peaks at lr0 * 0.5
        self.assertAlmostEqual(LR.cycle_lr(lr0, 0, 0, 5, 100, scale=0.5), 0.5 * lr0)


class NoveltyTests(unittest.TestCase):
    def test_fingerprint_layout(self):
        info = {"combat_end_raw_numCities_ours": 3.0, "league_fp_trained_RIDER": 4.0, "league_fp_trained_X42": 2.0,
                "league_fp_tech_turn_ROADS": 2.0, "league_fp_tech_order": "RIDING,ROADS",
                "league_fp_first_attack_turn": -1.0, "combat_first_contact_tick": 5, "league_fp_end_turn": 20.0}
        names = LR.fingerprint_names()
        fp = LR.fingerprint(info)
        self.assertEqual(len(fp), len(names))
        v = dict(zip(names, fp))
        self.assertEqual(v["combat_end_raw_numCities_ours"], 3.0)
        self.assertEqual(v["trained_RIDER"], 4.0)
        self.assertEqual(v["trained_other"], 2.0)
        self.assertEqual(v["tech_turn_ROADS"], 2.0)
        self.assertEqual(v["tech_turn_FARMING"], LR.NEVER_TURN)
        self.assertEqual(v["tech_rank_RIDING"], LR.FP_TOP_K_TECHS)  # first researched: highest rank
        self.assertEqual(v["tech_rank_ROADS"], LR.FP_TOP_K_TECHS - 1)
        self.assertEqual(v["first_attack_turn"], LR.NEVER_TURN)
        self.assertEqual(v["first_contact_turn"], 5.0)

    def test_knn_distance(self):
        arch = LR.NoveltyArchive(k=2)
        self.assertEqual(arch.knn_distance(np.zeros(3)), 0.0)  # empty archive: no bonus
        pts = np.array([[0.0, 0, 0], [4, 0, 0], [0, 4, 0], [10, 10, 10]])
        arch.extend(pts)
        q = np.array([1.0, 0, 0])
        mu, sd = pts.mean(0), np.maximum(pts.std(0), 1.0)
        d = np.sqrt((((pts - mu) / sd - (q - mu) / sd) ** 2).sum(1)) / np.sqrt(3)
        self.assertAlmostEqual(arch.knn_distance(q), float(np.sort(d)[:2].mean()))
        arch.add(q)
        self.assertLess(arch.knn_distance(q), float(np.sort(d)[:2].mean()))  # now an exact neighbour

    def test_gate_only_pays_scores_at_least_the_gate(self):
        arch = LR.NoveltyArchive(k=1)
        arch.extend([LR.fingerprint({}), LR.fingerprint({"combat_end_raw_numCities_ours": 1.0})])
        novel = {"combat_end_raw_numCities_ours": 9.0, "league_fp_trained_KNIGHT": 7.0}
        win, tie, loss = (dict(novel, combat_outcome=o) for o in ("win", "timeout", "loss"))
        self.assertGreater(LR.novelty_bonus(win, arch, 0.1, 100.0, gate=0.5), 0.0)
        self.assertGreater(LR.novelty_bonus(tie, arch, 0.1, 100.0, gate=0.5), 0.0)
        self.assertEqual(LR.novelty_bonus(loss, arch, 0.1, 100.0, gate=0.5), 0.0)
        self.assertEqual(LR.novelty_bonus(tie, arch, 0.1, 100.0, gate=1.0), 0.0)  # main exploiter: wins only
        self.assertEqual(LR.novelty_bonus(win, arch, 0.0, 100.0), 0.0)
        capped = LR.novelty_bonus(win, arch, 0.1, 0.01, gate=0.5)
        self.assertAlmostEqual(capped, 0.1 * 0.01)
        self.assertAlmostEqual(LR.novelty_bonus(win, arch, 0.2, 100.0),
                               0.2 * arch.knn_distance(LR.fingerprint(win)))

    def test_fingerprint_files_and_archive_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = LR.RoleConfig(role="league_exploiter", root=tmp)
            cfg.ensure_dirs()
            main = os.path.join(cfg.fingerprints_dir, "main.jsonl")
            own = os.path.join(cfg.fingerprints_dir, "lexp_c1.jsonl")
            self.assertEqual(LR.append_fingerprints(main, [(0, {"combat_outcome": "win"}), (1, {"x": 1})]), 1)
            LR.append_fingerprints(own, [{"combat_outcome": "loss"}])
            LR.append_fingerprints(os.path.join(cfg.fingerprints_dir, "lexp_c0.jsonl"), [{"combat_outcome": "loss"}])
            with open(main, "a") as f:
                f.write("not json\n")
            srcs = LR.archive_paths(cfg, own)
            self.assertEqual([os.path.basename(p) for p in srcs], ["lexp_c0.jsonl", "main.jsonl"])
            fps = LR.load_fingerprints(srcs)
            self.assertEqual(len(fps), 2)
            self.assertEqual(len(fps[0]), len(LR.fingerprint_names()))


class FakeStore:
    """RolloutStore's segment_order / col / cols for apply_novelty_bonus."""

    def __init__(self, slots, done):
        self.cols = {"slot": np.asarray(slots), "done_next": np.asarray(done, dtype=bool),
                     "reward": np.zeros(len(slots), dtype=np.float32)}
        self.n = len(slots)

    def col(self, name):
        return self.cols[name][: self.n]

    def segment_order(self):
        from py_rl.cleanrl.cleanrl.rollout_store import RolloutStore
        return RolloutStore.segment_order(self)


class ApplyBonusTests(unittest.TestCase):
    def test_bonus_lands_on_each_games_last_row_in_slot_order(self):
        # rows in append order: slot 0 ends two games, slot 1 one, slot 2 none
        st = FakeStore(slots=[0, 1, 0, 2, 0, 1, 0], done=[0, 0, 1, 0, 1, 1, 0])
        infos = [(0, {"b": 1.0}), (1, {"b": 5.0}), (0, {"b": 2.0})]
        paid, total = LR.apply_novelty_bonus(st, infos, lambda i: i["b"])
        self.assertEqual((paid, total), (3, 8.0))
        np.testing.assert_allclose(st.cols["reward"], [0, 0, 1.0, 0, 2.0, 5.0, 0])

    def test_mismatched_slot_is_skipped(self):
        st = FakeStore(slots=[0, 0], done=[0, 1])
        paid, _ = LR.apply_novelty_bonus(st, [(0, {"b": 1.0}), (0, {"b": 1.0})], lambda i: i["b"])
        self.assertEqual(paid, 0)
        self.assertEqual(float(st.cols["reward"].sum()), 0.0)


# --- combat_selfplay.py roles ---------------------------------------------------------------------------------

class RoleMatchmakingTests(unittest.TestCase):
    def league(self, tmp, role, **env):
        e = {S.LEAGUE_ROLE_ENV_VAR: role, "POLYVISION_COMBAT_LEAGUE_SIMPLE_PROB": "0",
             "POLYVISION_COMBAT_LEAGUE_GLOB": os.path.join(tmp, "pool", "*.cleanrl_model")}
        e.update(env)
        return S.CombatLeague(e, rng=np.random.default_rng(0), loader=fake_loader)

    def test_main_exploiter_plays_target_then_falls_back_to_variance_pfsp(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = touch_ckpt(os.path.join(tmp, "main", "latest.cleanrl_model"))
            mains = [touch_ckpt(os.path.join(tmp, "pool", f"main_{s}.cleanrl_model")) for s in (250000, 500000)]
            lg = self.league(tmp, "main_exploiter", POLYVISION_COMBAT_LEAGUE_TARGET=target,
                             POLYVISION_COMBAT_LEAGUE_TARGET_HISTORY_GLOB=os.path.join(tmp, "pool", "main_*"))
            self.assertTrue(lg.scoring)
            for _ in range(S.MIN_LATEST_GAMES):
                self.assertEqual(lg.choose(None).path, target)
                self.assertEqual(lg.last_branch, "target")
                lg.record(target, 0.0)
            self.assertEqual(len(lg.target_results), S.MIN_LATEST_GAMES)
            self.assertNotIn(target, lg.stats)  # results vs the target go to their own window
            opp = lg.choose(None)  # win rate 1/22 <= 0.1: past mains
            self.assertIn(opp.path, mains)
            self.assertEqual(lg.last_branch, "target_history")
            self.assertEqual(len(lg.target_results), S.MIN_LATEST_GAMES - 1)  # non-absorbing
            self.assertEqual(lg.choose(None).path, target)  # below MIN games again: the target

    def test_main_exploiter_without_target_file_uses_the_pool(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap = touch_ckpt(os.path.join(tmp, "pool", "main_250000.cleanrl_model"))
            lg = self.league(tmp, "main_exploiter",
                             POLYVISION_COMBAT_LEAGUE_TARGET=os.path.join(tmp, "main", "latest.cleanrl_model"))
            self.assertEqual(lg.choose(None).path, snap)
            self.assertEqual(lg.last_branch, "target_fallback_pfsp")
            with self.assertRaises(ValueError):
                self.league(tmp, "main_exploiter")  # needs a target

    def test_league_exploiter_squared_pfsp_over_pool_and_champion(self):
        with tempfile.TemporaryDirectory() as tmp:
            snaps = [touch_ckpt(os.path.join(tmp, "pool", n + ".cleanrl_model")) for n in ("main_1", "mexp_c0")]
            lg = self.league(tmp, "league_exploiter")
            lg.add_fixed_bot(S.CHAMPION_KEY, S.CHAMPION)
            for _ in range(30):
                lg.record(snaps[0], 1.0)  # beaten easily: rarely picked
            picks = [lg.choose(None) for _ in range(600)]
            self.assertEqual(lg.last_branch, "pfsp")
            n_easy = sum(getattr(p, "path", None) == snaps[0] for p in picks)
            n_champ = sum(p is S.CHAMPION for p in picks)
            self.assertLess(n_easy, 30)
            self.assertGreater(n_champ, 200)

    def test_main_verifies_against_exploiters_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            mexp = touch_ckpt(os.path.join(tmp, "pool", "mexp_c0.cleanrl_model"))
            lg = self.league(tmp, "main", POLYVISION_COMBAT_LEAGUE_MIX="0,0,1", POLYVISION_COMBAT_LEAGUE_SELF_DIR=tmp,
                             POLYVISION_COMBAT_LEAGUE_EXPLOITER_GLOB=os.path.join(tmp, "pool", "mexp_*"))
            lg._announced = True
            # unplayed (0.5 >= 0.3): no exploitation check; no own history either, so verification falls through to
            # self-play, whose last fallback is the PFSP pool (where the exploiter is)
            self.assertEqual(lg.choose(None).path, mexp)
            self.assertEqual(lg.last_branch, "self_fallback_pfsp")
            for _ in range(10):
                lg.record(mexp, 0.0)  # the exploiter beats main: verification plays it
            lg.choose(None)
            self.assertEqual(lg.last_branch, "verify_exploiter")
            with self.assertRaises(ValueError):
                self.league(tmp, "main")  # main needs the mix

    def test_exploiters_refuse_a_mix_and_unknown_roles(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                self.league(tmp, "league_exploiter", POLYVISION_COMBAT_LEAGUE_MIX="0.35,0.5,0.15")
            with self.assertRaises(ValueError):
                self.league(tmp, "coach")
            plain = S.CombatLeague({}, rng=np.random.default_rng(0), loader=fake_loader)
            self.assertIsNone(plain.role)
            self.assertIsNone(plain.pairing)
            self.assertFalse(plain.scoring)

    def test_process_sharing_without_a_mix(self):
        from pol_env.Tribes.py.batched import slot_machine as SM

        with tempfile.TemporaryDirectory() as tmp:
            env = {"POLYVISION_COMBAT_LEAGUE_SHARE": "process", "POLYVISION_COMBAT_LEAGUE_SELF_DIR": tmp}
            lgs = [S.CombatLeague(env, rng=np.random.default_rng(i), loader=fake_loader) for i in range(3)]
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(SM.share_league_stats([SimpleNamespace(league=lg) for lg in lgs], environ={}), 3)
            self.assertIn("share one PFSP win-rate table", out.getvalue())
            lgs[2].record("/a.cleanrl_model", True)
            self.assertIs(lgs[0].stats, lgs[2].stats)
            self.assertEqual(lgs[1].stats["/a.cleanrl_model"], [1, 1])
            roles = [self.league(tmp, "league_exploiter", POLYVISION_LEAGUE_PAIRING="1") for _ in range(2)]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(SM.share_league_stats([SimpleNamespace(league=lg) for lg in roles], environ={}), 2)
            self.assertIs(roles[0].pairing.table, roles[1].pairing.table)
            self.assertIs(roles[0].target_results, roles[1].target_results)
            with self.assertRaises(ValueError):
                S.CombatLeague({"POLYVISION_COMBAT_LEAGUE_SHARE": "global"})


class PairingTests(unittest.TestCase):
    def test_table_record_and_rates(self):
        t = S.PairingTable()
        t.record(10, [4, 7], 1.0, size=11, seats=3)
        t.record(10, 4, 0.0, size=14, seats=2)
        self.assertEqual(t.cell_games(10, 4), 2)
        self.assertAlmostEqual(t.rate(10, 4), (1 + 1) / (2 + 2))
        self.assertAlmostEqual(t.rate(10, 7), 2 / 3)
        self.assertAlmostEqual(t.size_rate(11), 2 / 3)
        self.assertAlmostEqual(t.seats_rate(2), 1 / 3)
        self.assertEqual(t.games.shape, (16, 16))
        with self.assertRaises(ValueError):
            t.record(1, 4, 1.0)

    def test_weak_mode_prefers_weak_cells_with_a_floor_for_unvisited(self):
        sp = S.PairingSampler(mode="weak", eps=0.0, min_games=5, rng=np.random.default_rng(0))
        for _ in range(50):
            sp.table.record(10, 4, 1.0)   # strong cell
            sp.table.record(10, 7, 0.0)   # weak cell
        p = sp.cell_probs([10], [4, 7, 13])  # 13 unvisited
        self.assertLess(p[0], 0.01)
        self.assertGreater(p[1], 0.45)
        self.assertGreater(p[2], 0.45)  # unvisited weighs 1, as the weakest possible cell
        picks = [sp.sample([10], [4, 7, 13])["opponent_tribes"][0] for _ in range(3000)]
        self.assertLess(picks.count(4) / 3000, 0.02)
        self.assertAlmostEqual(picks.count(7) / 3000, p[1], delta=0.04)

    def test_band_mode_and_eps(self):
        sp = S.PairingSampler(mode="band", eps=0.2, min_games=5, out_weight=0.0, rng=np.random.default_rng(0))
        for _ in range(40):
            sp.table.record(4, 4, 1.0)
            sp.table.record(4, 7, 0.0)
        for k in range(40):
            sp.table.record(4, 10, float(k % 5 < 2))  # 40%: inside the band
        p = sp.cell_probs([4], [4, 7, 10])
        np.testing.assert_allclose(p, [0.2 / 3, 0.2 / 3, 0.8 + 0.2 / 3])

    def test_sample_size_seats_and_from_env(self):
        sp = S.PairingSampler(mode="weak", eps=0.0, rng=np.random.default_rng(3))
        for _ in range(20):
            sp.table.record(4, 7, 1.0, size=11, seats=2)
            sp.table.record(4, 7, 0.0, size=16, seats=4)
        got = [sp.sample([4], [7, 10], sizes=(11, 16), seats=(2, 4)) for _ in range(400)]
        self.assertGreater(sum(g["size"] == 16 for g in got), 330)
        four = [g for g in got if g["seats"] == 4]
        self.assertTrue(four and all(len(g["opponent_tribes"]) == 3 for g in four))
        self.assertTrue(all(len(g["opponent_tribes"]) == 1 for g in got if g["seats"] == 2))
        self.assertIsNone(S.PairingSampler.from_env({}))
        self.assertEqual(S.PairingSampler.from_env({"POLYVISION_LEAGUE_PAIRING": "1"}, role="main").mode, "weak")
        self.assertEqual(S.PairingSampler.from_env({"POLYVISION_LEAGUE_PAIRING": "1"},
                                                   role="main_exploiter").mode, "band")

    def test_tracker_pair_table_only_for_pairing_games(self):
        tr = S.LeagueStatsTracker(window=50)
        row = {"combat_league_opponent": "pool/main_1", "combat_league_learner_won": 1.0, "combat_outcome": "win",
               "polybots_learner_tribe": 10, "polybots_opponent_tribe": 4}
        tr.add(dict(row))
        self.assertNotIn("league/pair_cells_visited", tr.scalars())  # an existing run: unchanged scalars
        tr.add(dict(row, league_pair_seats=2, league_pair_size=11))
        tr.add(dict(row, combat_outcome="timeout", combat_league_learner_won=0.0, league_pair_seats=2,
                    league_pair_size=11, polybots_opponent_tribe=5))
        sc = tr.scalars()
        self.assertEqual(sc["league/pair_win_rate/oumaji_v_bardur"], 1.0)
        self.assertEqual(sc["league/pair_win_rate/oumaji_v_elyrion"], 0.5)
        self.assertEqual(sc["league/size_win_rate/11"], 0.75)
        self.assertEqual(sc["league/seats_win_rate/2"], 0.75)
        self.assertEqual(sc["league/pair_cells_visited"], 2.0)
        self.assertEqual(sc["league/pair_min_win_rate"], 0.5)


# --- polybots env ---------------------------------------------------------------------------------------------

class EnvFieldsTests(unittest.TestCase):
    def play(self, environ=None, league=None):
        with mock.patch.dict(os.environ, environ or {}):
            env = pe.PolybotsCombatEnv(engine=FakeEngine, batch=FakeBatch(capture_seat=0), encoder=FakeEncoder(),
                                       config=pe.PolybotsConfig(max_turns=2, learner_tribes=(10, 4),
                                                                opponent_tribes=(7, 13)),
                                       reward_weights=weights(), league=league)
            env.reset(seed=0)
            done = False
            while not done:
                _, _, term, trunc, info = env.step(gid_of(env, "END_TURN"))
                done = term or trunc
        return env, info

    def test_fingerprint_fields_only_when_asked(self):
        _, plain = self.play()
        self.assertFalse(any(k.startswith("league_fp_") for k in plain))
        _, info = self.play({"POLYVISION_LEAGUE_FINGERPRINT": "1"})
        for k in ("league_fp_first_attack_turn", "league_fp_tech_order", "league_fp_end_turn"):
            self.assertIn(k, info)
        self.assertEqual(info["league_fp_first_attack_turn"], -1.0)
        self.assertEqual(len(LR.fingerprint(info)), len(LR.fingerprint_names()))
        # every key of the plain end info is unchanged
        for k, v in plain.items():
            if k in info and not k.startswith(("polybots_map_seed",)):
                self.assertEqual(type(info[k]), type(v), k)

    def test_fingerprint_action_tracking(self):
        env, _ = self.play({"POLYVISION_LEAGUE_FINGERPRINT": "1"})
        env._fp = {"trained": {}, "first_attack": -1, "tech_turn": {}, "tech_order": []}
        env._fingerprint_action({"type": "SPAWN", "unit_type": "RIDER"}, 1)
        env._fingerprint_action({"type": "SPAWN", "unit_type": "RIDER"}, 2)
        env._fingerprint_action({"type": "RESEARCH_TECH", "tech_type": "ROADS"}, 2)
        env._fingerprint_action({"type": "RESEARCH_TECH", "tech_type": "RIDING"}, 3)
        env._fingerprint_action({"type": "ATTACK"}, 4)
        env._fingerprint_action({"type": "ATTACK"}, 6)
        out = env._fingerprint_info([{"type": "RIDER"}, {"type": "KNIGHT"}])
        self.assertEqual(out["league_fp_trained_RIDER"], 2.0)
        self.assertEqual(out["league_fp_first_attack_turn"], 4.0)
        self.assertEqual(out["league_fp_tech_order"], "ROADS,RIDING")
        self.assertEqual(out["league_fp_tech_turn_RIDING"], 3.0)
        self.assertEqual(out["combat_end_raw_units_KNIGHT_ours"], 1.0)

    def test_role_league_pairs_tribes_and_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            environ = {S.LEAGUE_ROLE_ENV_VAR: "league_exploiter", "POLYVISION_LEAGUE_PAIRING": "1",
                       "POLYVISION_COMBAT_LEAGUE_SIMPLE_PROB": "0.5",
                       "POLYVISION_COMBAT_LEAGUE_GLOB": os.path.join(tmp, "*.cleanrl_model")}
            league = S.CombatLeague(environ, rng=np.random.default_rng(0), loader=fake_loader)
            env, info = self.play(environ, league)
        self.assertEqual(info["combat_league_score"], 0.5)  # a timeout
        self.assertEqual(info["combat_league_branch"], "pfsp")
        self.assertEqual((info["league_pair_size"], info["league_pair_seats"]), (11, 2))
        self.assertIn("league_fp_end_turn", info)  # any role turns the fingerprint on
        lt, ot = info["polybots_learner_tribe"], info["polybots_opponent_tribe"]
        self.assertIn(lt, (10, 4))
        self.assertIn(ot, (7, 13))
        self.assertEqual(league.pairing.table.cell_games(lt, ot), 1)
        self.assertEqual(league.stats[S.SIMPLE_KEY], [1, 0.5])


# --- batched pieces -------------------------------------------------------------------------------------------

class SnapshotPoolEvictionTests(unittest.TestCase):
    def test_lru_eviction_only_when_capped(self):
        from pol_env.Tribes.py.batched.opponents import snapshot_pool as SP

        loads = []

        def load(path, enc, memo=False):
            loads.append(os.path.basename(path))
            return SimpleNamespace(path=path)

        with mock.patch.object(pe, "load_snapshot", load):
            pool = SP.SnapshotPool(encoder=None, max_base=2)
            for p in ("/a", "/b", "/a", "/c", "/b"):
                pool.loader(p)
            self.assertEqual(list(pool.base), ["/c", "/b"])
            self.assertEqual(loads, ["a", "b", "c", "b"])  # /a stayed (recently used), then /b was evicted
            self.assertEqual(pool.evicted, 2)
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("POLYVISION_SNAPSHOT_POOL_MAX", None)
                free = SP.SnapshotPool(encoder=None)
            for p in ("/a", "/b", "/c"):
                free.loader(p)
            self.assertEqual(len(free.base), 3)
            with mock.patch.dict(os.environ, {"POLYVISION_SNAPSHOT_POOL_MAX": "1"}):
                self.assertEqual(SP.SnapshotPool(encoder=None).max_base, 1)


class TrainerFlagTests(unittest.TestCase):
    def test_lr_flags_recorded_only_when_not_default(self):
        from py_rl.cleanrl.cleanrl import ppo_batched as PB

        base = ["--scheduler", "ragged", "--slots", "4", "--num-envs", "4"]
        with mock.patch.dict(os.environ):
            _, opts = PB.prepare(base)
            for k in ("lr_warmup_updates", "lr_floor", "lr_scale", "lr_cycle_decay"):
                self.assertNotIn(k, opts)
            _, opts = PB.prepare(base + ["--lr-warmup-updates", "0", "--lr-floor", "0", "--lr-scale", "1"])
            self.assertFalse({"lr_warmup_updates", "lr_floor", "lr_scale"} & set(opts))
            _, opts = PB.prepare(base + ["--lr-warmup-updates", "20", "--lr-floor", "0.1", "--lr-scale", "0.5",
                                         "--lr-cycle-decay", "0.8"])
            self.assertEqual((opts["lr_warmup_updates"], opts["lr_floor"], opts["lr_scale"], opts["lr_cycle_decay"]),
                             (20, 0.1, 0.5, 0.8))
            for bad in (["--lr-floor", "2"], ["--lr-scale", "0"], ["--lr-warmup-updates", "-1"]):
                with self.assertRaises(SystemExit):
                    PB.prepare(base + bad)
            with self.assertRaises(SystemExit):
                PB.prepare(["--num-envs", "4", "--lr-scale", "0.5"])

    def test_resume_reports_an_lr_scale_change(self):
        from py_rl.cleanrl.cleanrl import resume as R

        notes = R.check_batched_resume_args(R.batched_resume_opts({"scheduler": "ragged"}),
                                            {"scheduler": "ragged", "lr_scale": 0.5})
        self.assertTrue(any("lr_scale" in n for n in notes))
        self.assertEqual(R.check_batched_resume_args(R.batched_resume_opts({"scheduler": "ragged"}),
                                                     {"scheduler": "ragged"}), [])


class RoleSetupTests(unittest.TestCase):
    def args(self, teacher=None):
        return SimpleNamespace(teacher=teacher, init_from="")

    def test_no_role_is_none(self):
        self.assertIsNone(ppo_mod.league_role_setup(self.args(), {}, None, environ={}))
        with self.assertRaises(SystemExit):
            ppo_mod.league_role_setup(self.args(), {"lr_cycle_decay": 0.5}, None, environ={})

    def test_requirements(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = {"POLYVISION_COMBAT_LEAGUE": "1", LR.ROOT_ENV_VAR: tmp}
            ok = dict(base, **LR.OUTCOME_ONLY_REWARD_ENV, **{LR.ROLE_ENV_VAR: "league_exploiter"})
            with contextlib.redirect_stdout(io.StringIO()):
                cfg = ppo_mod.league_role_setup(self.args(), {}, None, environ=ok)
            self.assertEqual(cfg.role, "league_exploiter")
            self.assertTrue(os.path.isdir(os.path.join(tmp, "pool")))
            shaped = dict(ok, POLYVISION_COMBAT_REWARD_SHAPING_SCALE="1")
            with self.assertRaises(SystemExit):
                ppo_mod.league_role_setup(self.args(), {}, None, environ=shaped)
            with contextlib.redirect_stdout(io.StringIO()):
                ppo_mod.league_role_setup(self.args(), {}, None, environ=dict(shaped, POLYVISION_LEAGUE_ALLOW_SHAPING="1"))
            with self.assertRaises(SystemExit):
                ppo_mod.league_role_setup(self.args("checkpoint:/x.cleanrl_model"), {}, None, environ=ok)
            with self.assertRaises(SystemExit):
                ppo_mod.league_role_setup(self.args(), {"rollout_queue": 2}, None, environ=ok)
            main = dict(base, **{LR.ROLE_ENV_VAR: "main"})
            with self.assertRaises(SystemExit):
                ppo_mod.league_role_setup(self.args(), {}, (0.35, 0.5, 0.15), environ=main)  # no latest-every
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(ppo_mod.league_role_setup(self.args(), {"league_latest_every": 3},
                                                           (0.35, 0.5, 0.15), environ=main).role, "main")
            with self.assertRaises(SystemExit):
                ppo_mod.league_role_setup(self.args(), {}, None, environ={LR.ROLE_ENV_VAR: "league_exploiter",
                                                                         LR.ROOT_ENV_VAR: tmp})  # no league


class LauncherDryRunTests(unittest.TestCase):
    def test_three_roles(self):
        from tools.batched import launch_league as LL

        with tempfile.TemporaryDirectory() as tmp:
            init = touch_ckpt(os.path.join(tmp, "init", "m.cleanrl_model"))
            root = os.path.join(os.path.realpath(tmp), "league")
            with mock.patch.dict(os.environ, {"KEVINZ_CHAMPION_WEIGHTS": "/w.npz"}), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(LL.main(["--name", "t", "--init", init, "--steps", "1000", "--root", root,
                                          "--no-track", "--dry-run"]), 0)
            text = out.getvalue()
            self.assertEqual(text.count("ARGV"), 3)
            self.assertFalse(os.path.exists(os.path.join(root, "logs")))  # dry run: nothing started
            with mock.patch.dict(os.environ, {"KEVINZ_CHAMPION_WEIGHTS": "/w.npz"}):
                ns = SimpleNamespace(name="t", init=init, steps=1000, root=root, roles="main,main_exploiter,league_exploiter",
                                     econ=4, focus=None, main_teacher=True, main_teacher_decay_frac=0.5,
                                     critic_actor_pbx=False, elo_anchors="champion_polybots=1000", publish_every=250000,
                                     cycle_steps=1000000, novelty_beta=0.1, lr_warmup_updates=20,
                                     exploiter_lr_floor=0.1, snapshot_pool_max=24, learner_tribes="4,7,10,13",
                                     opponent_tribes=None, shape="4,512,4096", exploiter_shape="2,256,2048",
                                     save=25000, torch_threads=2, seed=LL.SEED_BASE, no_track=True)
                _, cmds = LL.build_all(ns)
            by = {r: (argv, env) for r, argv, env in cmds}
            self.assertEqual(list(by), ["main", "main_exploiter", "league_exploiter"])
            m_argv, m_env = by["main"]
            self.assertIn("--teacher", m_argv)  # --main-teacher: main only
            self.assertIn("--no-anneal-lr", m_argv)
            self.assertEqual(m_env["POLYVISION_COMBAT_LEAGUE_MIX"], "0.35,0.50,0.15")
            self.assertIn("--league-latest-every", m_argv)
            self.assertEqual(m_env[LR.ROLE_ENV_VAR], "main")
            self.assertIn("mexp_*", m_env["POLYVISION_COMBAT_LEAGUE_EXPLOITER_GLOB"])
            for role in ("main_exploiter", "league_exploiter"):
                argv, env = by[role]
                self.assertNotIn("--teacher", argv)
                self.assertNotIn("POLYVISION_COMBAT_LEAGUE_MIX", env)
                for k, v in LR.OUTCOME_ONLY_REWARD_ENV.items():
                    self.assertEqual(env[k], v)
                self.assertEqual(env[LR.ROLE_ENV_VAR], role)
                self.assertIn("--lr-floor", argv)
            self.assertEqual(by["main_exploiter"][1]["POLYVISION_COMBAT_LEAGUE_TARGET"],
                             os.path.join(os.path.abspath(root), "main", "latest.cleanrl_model"))
            self.assertIn("--mps", by["main_exploiter"][0])
            le_argv = by["league_exploiter"][0]
            self.assertNotIn("--mps", le_argv)
            self.assertIn("--no-cuda", le_argv)
            self.assertEqual(le_argv[le_argv.index("--slots") + 1], "256")
            seeds = [int(by[r][0][by[r][0].index("--seed") + 1]) for r in by]
            self.assertEqual(seeds, [1_000_001, 1_000_002, 1_000_003])
            for _, env in by.values():
                self.assertEqual(env["POLYVISION_POLYBOTS_LEARNER_TRIBES"], "4,7,10,13")
                self.assertEqual(env["POLYVISION_SNAPSHOT_POOL_MAX"], "24")
                self.assertIn(os.path.join(os.path.abspath(root), "pool", "*.cleanrl_model"),
                              env["POLYVISION_COMBAT_LEAGUE_GLOB"])
            with self.assertRaises(SystemExit):
                LL.main(["--name", "t", "--init", init, "--steps", "10", "--seed", "42", "--dry-run"])


if __name__ == "__main__":
    unittest.main()
