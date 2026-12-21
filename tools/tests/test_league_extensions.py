"""CHANGELOG 200-204: the league extensions (every one opt-in, default off).

(1) pairing tables saved / merged / rebased / handed back to main, (2) pairing grouped by starting tech, (3) the critic
reset on an exploiter reset, (4) the new-parameter LR window restarted per cycle, (5) population diversity over the
fingerprint archive; plus the "all flags off is unchanged" checks (golden pairing draws recorded on the base commit).
No Java, no engine.

    .venv/bin/python -m pytest -q tools/tests/test_league_extensions.py
"""

import contextlib
import io
import json
import os
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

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

import torch  # noqa: E402

from pol_env.Tribes.py import combat_selfplay as S  # noqa: E402
from py_rl.cleanrl.cleanrl import league_roles as LR  # noqa: E402
from py_rl.cleanrl.cleanrl import param_groups as PG  # noqa: E402
from py_rl.cleanrl.cleanrl import ppo_ragged as ppo_mod  # noqa: E402

_restore_env()

LEARNERS, OPPONENTS = [2, 4, 6, 7, 8, 9], [10, 11, 12, 13, 14, 15]

# PairingSampler.sample on the base commit (6272e6de) for the table and seeds of _golden_table / _golden_draws
GOLDEN = {
    "weak": [(2, (15, 2, 13), 11, 4), (4, (10, 4, 13), 14, 4), (9, (10, 2, 13), 14, 4), (2, (15, 4, 13), 14, 4),
             (6, (12, 4), 11, 3), (6, (12,), 11, 2), (7, (12, 4, 13), 14, 4), (8, (12, 2), 14, 3),
             (4, (12, 4, 13), 14, 4), (8, (14, 2, 13), 14, 4), (6, (12,), 11, 2), (4, (10, 2, 13), 11, 4)],
    "band": [(4, (10, 2, 13), 11, 4), (4, (13, 4, 13), 14, 4), (8, (15, 2), 11, 3), (9, (13, 2, 13), 14, 4),
             (2, (15, 2), 11, 3), (2, (10, 2), 11, 3), (7, (12, 4, 13), 14, 4), (8, (12,), 14, 2),
             (9, (11,), 14, 2), (2, (12,), 14, 2), (8, (14, 2), 11, 3), (2, (11,), 11, 2)],
}


def _golden_table():
    t = S.PairingTable()
    rng = np.random.default_rng(7)
    for _ in range(300):
        a, b = int(rng.choice(LEARNERS)), int(rng.choice(OPPONENTS))
        t.record(a, b, float(rng.integers(0, 3)) / 2, size=11, seats=int(rng.choice([2, 3])))
    return t


def _golden_draws(sampler, n=12):
    out = []
    for _ in range(n):
        p = sampler.sample(LEARNERS, OPPONENTS, sizes=(11, 14), seats=(2, 3, 4), seat_lists=[[2, 4], [13]])
        out.append((p["learner_tribe"], tuple(p["opponent_tribes"]), p["size"], p["seats"]))
    return out


def pair_info(lt, ot, outcome, opp="main/latest", branch="target", **kw):
    info = {"polybots_learner_tribe": lt, "polybots_opponent_tribe": ot, "league_pair_seats": 2,
            "league_pair_size": 11, "combat_league_opponent": opp, "combat_league_branch": branch,
            "combat_outcome": outcome, "combat_league_score": 1.0 if outcome == "win" else
            0.0 if outcome == "loss" else 0.5}
    info.update(kw)
    return info


# --- defaults unchanged -----------------------------------------------------------------------------------------

class DefaultsUnchangedTests(unittest.TestCase):
    def test_sampler_draws_are_bit_identical_with_every_new_option_off(self):
        for mode in ("weak", "band"):
            s = S.PairingSampler(_golden_table(), mode=mode, rng=np.random.default_rng(123))
            self.assertIsNone(s.groups)
            self.assertIsNone(s.sync)
            self.assertEqual(_golden_draws(s), GOLDEN[mode])

    def test_from_env_without_the_new_variables_builds_the_old_sampler(self):
        self.assertIsNone(S.PairingSampler.from_env({}))
        s = S.PairingSampler.from_env({"POLYVISION_LEAGUE_PAIRING": "1"}, rng=np.random.default_rng(123))
        self.assertIsNone(s.groups)
        self.assertIsNone(s.sync)
        self.assertIsNone(s.table.delta)
        s.table = _golden_table()
        self.assertEqual(_golden_draws(s), GOLDEN["weak"])
        self.assertIsNone(S.PairingSync.from_env({}))
        self.assertIsNone(S.PairingPersistence.from_env({"POLYVISION_LEAGUE_PAIRING_SHARED": "/x.json"}))  # no pairing
        self.assertIsNone(S.PairingPersistence.from_env({"POLYVISION_LEAGUE_PAIRING": "1"}))

    def test_role_config_defaults_and_environ_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            for role in LR.ROLES:
                cfg = LR.RoleConfig.from_env({LR.ROLE_ENV_VAR: role, LR.ROOT_ENV_VAR: tmp})
                self.assertFalse(cfg.reset_critic)
                self.assertEqual(cfg.new_param_lr_per_cycle, "")
                self.assertEqual(cfg.diversity_every, 0)
                self.assertFalse(cfg.pairing_persist)
                self.assertEqual(cfg.extensions(), {})
                env = cfg.league_environ()
                self.assertFalse([k for k in env if "PAIRING_" in k or "PERSIST" in k], env)
                cfg.ensure_dirs()
                self.assertFalse(os.path.exists(os.path.join(tmp, "pairing")))

    def test_set_learning_rate_without_restart_is_unchanged(self):
        a, b = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
        opt = torch.optim.Adam([{"params": a.parameters(), "lr": 1.0},
                                {"params": b.parameters(), "lr": 1.0, PG.LR_MULT_KEY: 3.0, PG.LR_MULT_UPDATES_KEY: 2}])
        rates = []
        for u in range(4):
            PG.set_learning_rate(opt, 0.5, u)
            rates.append([g["lr"] for g in opt.param_groups])
        self.assertEqual(rates, [[0.5, 1.5], [0.5, 1.5], [0.5, 0.5], [0.5, 0.5]])

    def test_tracker_pairs_unchanged_by_the_refactor(self):
        tr = S.LeagueStatsTracker()
        tr.add(pair_info(4, 10, "win"))
        tr.add(pair_info(4, 10, "timeout"))
        tr.add(dict(pair_info(4, 10, "loss"), league_pair_seats=3, league_pair_score=0.5,
                    league_pair_opponent_tribes="10,13"))
        tr.add({"combat_league_opponent": "simple", "combat_outcome": "win"})  # not a pairing game
        self.assertEqual(tr.pairs.cell_games(4, 10), 3.0)
        self.assertAlmostEqual(tr.pairs.score[S._tribe_index(4), S._tribe_index(10)], 2.0)
        self.assertEqual(tr.pairs.cell_games(4, 13), 1.0)
        self.assertEqual(tr.pairs.seats[3], [1.0, 0.5])


# --- (1) saving, merging, rebasing, hand-back --------------------------------------------------------------------

class PairingTableIOTests(unittest.TestCase):
    def test_round_trip_merge_and_opponent_view(self):
        t = _golden_table()
        u = S.PairingTable.from_dict(json.loads(json.dumps(t.to_dict())))
        np.testing.assert_array_equal(t.games, u.games)
        np.testing.assert_array_equal(t.score, u.score)
        self.assertEqual(t.size, u.size)
        self.assertEqual(t.seats, u.seats)
        m = t.copy().merge(u, 0.5)
        np.testing.assert_allclose(m.games, 1.5 * t.games)
        self.assertEqual(m.seats[2][0], 1.5 * t.seats[2][0])
        v = S.PairingTable()
        v.record(4, 10, 1.0)
        v.record(4, 10, 0.0)
        v.record(4, 10, 1.0)
        o = v.opponent_view()
        self.assertEqual(o.cell_games(10, 4), 3.0)
        self.assertEqual(o.cell_games(4, 10), 0.0)
        self.assertAlmostEqual(o.score[S._tribe_index(10), S._tribe_index(4)], 1.0)  # main won 1 of 3
        with self.assertRaises(ValueError):
            S.PairingTable.from_dict({"version": "pairing_table_v0"})

    def test_save_load_and_merge_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = _golden_table()
            p = S.save_pairing_table(os.path.join(tmp, "a", "t.json"), t, {"kind": "main"})
            self.assertFalse([f for f in os.listdir(os.path.dirname(p)) if ".tmp" in f])
            self.assertEqual(json.load(open(p))["kind"], "main")
            np.testing.assert_array_equal(S.load_pairing_table(p).games, t.games)
            self.assertIsNone(S.load_pairing_table(os.path.join(tmp, "missing.json")))
            bad = os.path.join(tmp, "bad.json")
            open(bad, "w").write("{")
            self.assertIsNone(S.load_pairing_table(bad))
            q = S.save_pairing_table(os.path.join(tmp, "q.json"), t)
            m = S.merge_pairing_tables([p, q, bad])  # per-shard tables summed, the unreadable one skipped
            np.testing.assert_allclose(m.games, 2 * t.games)
            self.assertEqual(LR.PAIRING_SUFFIX, S.PAIRING_FILE_SUFFIX)

    def test_rebase_keeps_the_games_since_the_last_rebase(self):
        t = S.PairingTable()
        t.delta = S.PairingTable()
        t.record(4, 10, 1.0)            # a local game the merged file does not have yet
        base = S.PairingTable()
        base.record(2, 12, 0.0)
        base.record(2, 12, 0.0)
        t.rebase(base)
        self.assertEqual(t.cell_games(2, 12), 2.0)
        self.assertEqual(t.cell_games(4, 10), 1.0)
        self.assertEqual(t.delta.total_games, 0.0)
        base.record(4, 10, 1.0)        # the next merged file includes it: counted once
        t.rebase(base)
        self.assertEqual(t.cell_games(4, 10), 1.0)


class PairingSyncTests(unittest.TestCase):
    def test_shard_rebases_on_the_shared_file_every_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            shared = os.path.join(tmp, "pairing", "main.json")
            env = {"POLYVISION_LEAGUE_PAIRING": "1", "POLYVISION_LEAGUE_PAIRING_SHARED": shared,
                   "POLYVISION_LEAGUE_PAIRING_RELOAD_EVERY": "3"}
            s = S.PairingSampler.from_env(env, rng=np.random.default_rng(0))
            self.assertIsNotNone(s.sync)
            s.sample(LEARNERS, OPPONENTS)  # no file yet: the table starts tracking its own games
            self.assertIsNotNone(s.table.delta)
            s.table.record(4, 10, 1.0)
            merged = S.PairingTable()
            for _ in range(7):
                merged.record(2, 15, 0.0)
            S.save_pairing_table(shared, merged)
            s.sample(LEARNERS, OPPONENTS)
            s.sample(LEARNERS, OPPONENTS)
            self.assertEqual(s.table.cell_games(2, 15), 0.0)  # not checked yet (every 3 samples)
            s.sample(LEARNERS, OPPONENTS)
            self.assertEqual(s.table.cell_games(2, 15), 7.0)
            self.assertEqual(s.table.cell_games(4, 10), 1.0)
            self.assertEqual(s.sync.rebases, 1)

    def test_handback_prior_turns_main_toward_the_cells_an_exploiter_won(self):
        with tempfile.TemporaryDirectory() as tmp:
            pool = os.path.join(tmp, "pool")
            ex = S.PairingTable()
            for _ in range(40):  # the exploiter (Bardur 4) beat main (Oumaji 10) every time
                ex.record(4, 10, 1.0)
            S.save_pairing_table(os.path.join(pool, "mexp_c0.cleanrl_model.pairing.json"), ex, {"kind": "vs_main"})
            cfg = LR.RoleConfig(role="main", root=tmp, pairing_persist=True)
            env = cfg.league_environ()
            self.assertEqual(env["POLYVISION_LEAGUE_PAIRING_SHARED"], cfg.pairing_path)
            hb = S.PairingSampler(mode="weak", eps=0.0, rng=np.random.default_rng(0),
                                  sync=S.PairingSync(handback_globs=env["POLYVISION_LEAGUE_PAIRING_HANDBACK"].split(":"),
                                                     handback_weight=0.5))
            plain = S.PairingSampler(mode="weak", eps=0.0, rng=np.random.default_rng(0))
            hb.sync.maybe_sync(hb.table, force=True)
            self.assertEqual(len(hb.sync.prior_files), 1)
            rate, games = hb.cell_stats((10,), (4,))
            self.assertEqual(games, 20.0)                # 40 games at weight 0.5, seen from main's side
            self.assertAlmostEqual(rate, 1.0 / 22.0)     # main scored 0 in them
            for t in (hb.table, plain.table):  # main's own games: it won every cell 10 / 10, (10 v 4) included
                for a in (10, 7):
                    for b in (4, 13):
                        for _ in range(10):
                            t.record(a, b, 1.0)
            p_hb = hb.cell_probs([10, 7], [4, 13])
            p_plain = plain.cell_probs([10, 7], [4, 13])
            np.testing.assert_allclose(p_plain, np.full(4, 0.25))
            self.assertGreater(p_hb[0], 0.9)             # the exploiter's win at (10 v 4) dominates main's draws

    def test_share_stats_shares_the_sync(self):
        from pol_env.Tribes.py.batched import slot_machine as SM

        with tempfile.TemporaryDirectory() as tmp:
            env = {"POLYVISION_COMBAT_LEAGUE": "1", LR.ROLE_ENV_VAR: "league_exploiter", LR.ROOT_ENV_VAR: tmp,
                   "POLYVISION_COMBAT_LEAGUE_GLOB": os.path.join(tmp, "pool", "*.cleanrl_model"),
                   "POLYVISION_COMBAT_LEAGUE_SHARE": "process", "POLYVISION_LEAGUE_PAIRING": "1",
                   "POLYVISION_LEAGUE_PAIRING_SHARED": os.path.join(tmp, "pairing", "x.json")}
            lgs = [S.CombatLeague(env, rng=np.random.default_rng(i), loader=lambda p, w: SimpleNamespace(path=p))
                   for i in range(2)]
            with contextlib.redirect_stdout(io.StringIO()):
                SM.share_league_stats([SimpleNamespace(league=lg) for lg in lgs], environ={})
            self.assertIs(lgs[0].pairing.table, lgs[1].pairing.table)
            self.assertIs(lgs[0].pairing.sync, lgs[1].pairing.sync)


class PairingPersistenceTests(unittest.TestCase):
    def test_load_prefers_the_resumed_checkpoint_then_the_shared_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            shared = os.path.join(tmp, "shared.json")
            pp = S.PairingPersistence.from_env({"POLYVISION_LEAGUE_PAIRING": "1",
                                                "POLYVISION_LEAGUE_PAIRING_SHARED": shared})
            t = S.PairingTable()
            self.assertIsNone(pp.load_into(t))
            a = S.PairingTable()
            a.record(4, 10, 1.0)
            pp.write(a)
            ck = os.path.join(tmp, "model_checkpoint_100.cleanrl_model")
            b = S.PairingTable()
            for _ in range(3):
                b.record(7, 13, 0.5)
            self.assertEqual(pp.save_beside(ck, b), ck + ".pairing.json")
            self.assertEqual(pp.load_into(t), shared)
            self.assertEqual(t.cell_games(4, 10), 1.0)
            self.assertIsNone(t.delta)
            self.assertEqual(pp.load_into(t, ck), ck + ".pairing.json")
            self.assertEqual(t.cell_games(7, 13), 3.0)
            self.assertEqual(t.cell_games(4, 10), 0.0)

    def test_handback_records_only_games_against_main(self):
        t = S.PairingTable()
        infos = [(0, pair_info(4, 10, "win")),                                         # target branch
                 (1, pair_info(4, 13, "win", opp="pool/mexp_c0", branch="pfsp")),     # another exploiter
                 (2, pair_info(6, 10, "loss", opp="pool/main_250000", branch="target_history")),
                 (3, {"combat_league_opponent": "main/latest", "combat_outcome": "win"})]  # no pairing fields
        self.assertEqual(LR.observe_handback(t, infos, "main_exploiter"), 2)
        self.assertEqual(t.cell_games(4, 10), 1.0)
        self.assertEqual(t.cell_games(6, 10), 1.0)
        self.assertEqual(t.cell_games(4, 13), 0.0)
        t2 = S.PairingTable()
        le = [pair_info(4, 10, "win", opp="pool/main_250000", branch="pfsp"),
              pair_info(4, 11, "win", opp="simple", branch="pfsp"),
              pair_info(4, 12, "win", opp="pool/lexp_c1", branch="pfsp")]
        self.assertEqual(LR.observe_handback(t2, le, "league_exploiter"), 1)
        self.assertFalse(LR.is_main_opponent({"combat_league_opponent": "self/latest"}, "league_exploiter"))


# --- (2) starting-tech groups ------------------------------------------------------------------------------------

class TribeGroupTests(unittest.TestCase):
    def test_groups_from_our_starting_tech_table(self):
        g = S.tribe_groups("branch")
        self.assertEqual(set(g), set(S.TRIBE_IDS))
        self.assertEqual(g[2], g[12])          # Ai-Mo (philosophy) and Vengir (smithery): climbing branch
        self.assertEqual(g[13], "climbing")    # Xin-xi
        self.assertEqual(g[6], g[4])           # Hoodrick (archery) and Bardur (hunting)
        self.assertEqual(g[7], g[11])          # Imperius (organization), Quetzali (shields)
        self.assertEqual(g[15], "organization")
        self.assertEqual(g[10], g[14])         # Oumaji (riding), Yadakk (roads)
        self.assertEqual(g[9], "none")         # Luxidoor
        self.assertTrue(g[3].startswith("tech") and g[5].startswith("tech") and g[16].startswith("tech"))
        self.assertEqual(len(set(g.values())), 9)
        standard = (2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
        self.assertEqual(len({g[t] for t in standard}), 6)
        st = S.tribe_groups("start_tech")
        self.assertEqual(st[2], "philosophy")
        self.assertEqual(st[15], st[17])       # Zebasi and Cymanti both start with farming
        with self.assertRaises(ValueError):
            S.tribe_groups("climate")

    def test_grouped_sampling_draws_a_group_then_a_tribe(self):
        groups = S.tribe_groups("branch")
        s = S.PairingSampler(mode="weak", eps=0.0, rng=np.random.default_rng(1), groups=groups)
        lg, og, members, p = s.group_probs(LEARNERS, OPPONENTS)
        self.assertEqual(lg, ["climbing", "hunting", "organization", "fishing", "none"])
        self.assertEqual(og, ["riding", "organization", "climbing"])
        self.assertEqual(members[("o", "climbing")], [12, 13])
        np.testing.assert_allclose(p, np.full(15, 1.0 / 15))
        for _ in range(30):  # the hunting learners lose every game against the climbing opponents
            s.table.record(4, 12, 0.0)
            s.table.record(6, 13, 0.0)
            s.table.record(2, 10, 1.0)
        rate, games = s.cell_stats(members[("l", "hunting")], members[("o", "climbing")])
        self.assertEqual(games, 60.0)
        _, _, _, p = s.group_probs(LEARNERS, OPPONENTS)
        k_lost = lg.index("hunting") * len(og) + og.index("climbing")
        k_won = lg.index("climbing") * len(og) + og.index("riding")
        self.assertGreater(p[k_lost], 50 * p[k_won])  # the lost group cell is played, the won one hardly
        seen = set()
        for _ in range(200):
            d = s.sample(LEARNERS, OPPONENTS, seats=(2, 3), seat_lists=[[2, 4, 13]])
            self.assertIn(d["learner_tribe"], LEARNERS)
            self.assertIn(d["opponent_tribes"][0], OPPONENTS)
            self.assertEqual(groups[d["learner_tribe"]], d["learner_group"])
            if d["seats"] == 3:
                self.assertIn(d["opponent_tribes"][1], [2, 4, 13])
            seen.add((d["learner_group"], d["opponent_group"]))
        self.assertIn(("hunting", "climbing"), seen)

    def test_from_env_groups(self):
        s = S.PairingSampler.from_env({"POLYVISION_LEAGUE_PAIRING": "1", "POLYVISION_LEAGUE_PAIRING_GROUPS": "branch"})
        self.assertEqual(s.groups, S.tribe_groups("branch"))
        s = S.PairingSampler.from_env({"POLYVISION_LEAGUE_PAIRING": "1", "POLYVISION_LEAGUE_PAIRING_GROUPS": "0"})
        self.assertIsNone(s.groups)


# --- (3) critic reset --------------------------------------------------------------------------------------------

class CriticResetTests(unittest.TestCase):
    def test_value_head_keys(self):
        for k in ("critic.0.weight", "critic.2.bias", "seat_value_head.0.weight", "trunk.critic.0.weight"):
            self.assertTrue(LR.is_value_head_key(k), k)
        for k in ("actor.0.weight", "critic_input.weight", "tribe_guess.0.weight", "trunk.conv.weight"):
            self.assertFalse(LR.is_value_head_key(k), k)

    def test_with_start_value_heads(self):
        main = {"actor.w": torch.ones(2), "critic.0.weight": torch.ones(3), "seat_value_head.0.bias": torch.ones(4),
                "critic.9.weight": torch.ones(2)}
        start = {"actor.w": torch.zeros(2), "critic.0.weight": torch.zeros(3),
                 "seat_value_head.0.bias": torch.zeros(4), "critic.9.weight": torch.zeros(5)}  # shape differs
        out, n = LR.with_start_value_heads(main, start)
        self.assertEqual(n, 2)
        self.assertTrue(torch.equal(out["actor.w"], torch.ones(2)))          # the actor stays main's
        self.assertTrue(torch.equal(out["critic.0.weight"], torch.zeros(3)))
        self.assertTrue(torch.equal(out["seat_value_head.0.bias"], torch.zeros(4)))
        self.assertTrue(torch.equal(out["critic.9.weight"], torch.ones(2)))
        self.assertTrue(torch.equal(main["critic.0.weight"], torch.ones(3)))  # input not modified

    def test_role_config_and_setup(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {LR.ROLE_ENV_VAR: "main_exploiter", LR.ROOT_ENV_VAR: tmp, "POLYVISION_LEAGUE_RESET_CRITIC": "1",
                   "POLYVISION_LEAGUE_NEW_PARAM_LR_PER_CYCLE": "1", "POLYVISION_LEAGUE_DIVERSITY_EVERY": "5"}
            cfg = LR.RoleConfig.from_env(env)
            self.assertTrue(cfg.reset_critic)
            self.assertEqual(cfg.new_param_lr_per_cycle, "cycle")
            self.assertEqual(cfg.extensions(), {"reset_critic": True, "new_param_lr_per_cycle": "cycle",
                                                "diversity_every": 5, "diversity_bandwidth": 1.0})
            with self.assertRaises(ValueError):
                LR.RoleConfig.from_env(dict(env, POLYVISION_LEAGUE_NEW_PARAM_LR_PER_CYCLE="sometimes"))
            with self.assertRaises(ValueError):
                LR.RoleConfig.from_env({LR.ROLE_ENV_VAR: "main", LR.ROOT_ENV_VAR: tmp,
                                        "POLYVISION_LEAGUE_RESET_CRITIC": "1"})
            full = dict(env, POLYVISION_COMBAT_LEAGUE="1", **LR.OUTCOME_ONLY_REWARD_ENV)
            args = SimpleNamespace(teacher=None, init_from="")
            with self.assertRaises(SystemExit):  # the window restart needs the new-parameter group
                ppo_mod.league_role_setup(args, {}, None, environ=full)
            with contextlib.redirect_stdout(io.StringIO()):
                cfg = ppo_mod.league_role_setup(args, {"new_param_lr_updates": 10}, None, environ=full)
            self.assertEqual(cfg.new_param_lr_per_cycle, "cycle")


# --- (4) the new-parameter window per cycle ----------------------------------------------------------------------

class NewParamWindowTests(unittest.TestCase):
    def test_restart_window_and_resume(self):
        a, b = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
        opt = PG.build_optimizer(SimpleNamespace(named_parameters=lambda: list(
            [("a." + n, p) for n, p in a.named_parameters()] + [("b." + n, p) for n, p in b.named_parameters()])),
            None, 1.0, ["b.weight", "b.bias"], 3.0, 2)
        self.assertEqual(len(opt.param_groups), 2)
        PG.set_learning_rate(opt, 1.0, 5)
        self.assertEqual(opt.param_groups[1]["lr"], 1.0)  # window over
        self.assertTrue(PG.restart_window(opt, 6))      # a new cycle starts with update index 6
        rates = []
        for u in range(5, 10):
            PG.set_learning_rate(opt, 1.0, u)
            rates.append(opt.param_groups[1]["lr"])
        self.assertEqual(rates, [1.0, 3.0, 3.0, 1.0, 1.0])
        sd = opt.state_dict()
        opt2 = PG.build_optimizer(SimpleNamespace(named_parameters=lambda: list(
            [("a." + n, p) for n, p in a.named_parameters()] + [("b." + n, p) for n, p in b.named_parameters()])),
            None, 1.0, ["b.weight", "b.bias"], 3.0, 2)
        opt2.load_state_dict(sd)                         # --resume keeps the window's start
        PG.set_learning_rate(opt2, 1.0, 7)
        self.assertEqual(opt2.param_groups[1]["lr"], 3.0)
        one = torch.optim.Adam(a.parameters(), lr=1.0)
        self.assertFalse(PG.restart_window(one, 3))


# --- (5) population diversity ------------------------------------------------------------------------------------

class DiversityTests(unittest.TestCase):
    def test_metrics(self):
        self.assertEqual(LR.diversity_metrics({}), {})
        rng = np.random.default_rng(0)
        dim = len(LR.fingerprint_names())
        same = {f"m{i}": [np.ones(dim) + 1e-3 * rng.standard_normal(dim) for _ in range(5)] for i in range(4)}
        spread = {f"m{i}": [np.full(dim, 10.0 * i) + rng.standard_normal(dim) for _ in range(5)] for i in range(4)}
        a, b = LR.diversity_metrics(same), LR.diversity_metrics(spread)
        for k in ("population_logdet", "population_mean_distance", "games_logdet_per_game", "games_mean_distance"):
            self.assertIn(f"league/diversity/{k}", a)
        self.assertEqual(a["league/diversity/population_members"], 4.0)
        self.assertEqual(a["league/diversity/games"], 20.0)
        self.assertLess(a["league/diversity/population_logdet"], -10.0)   # near-duplicates
        self.assertGreater(b["league/diversity/population_logdet"], a["league/diversity/population_logdet"] + 10)
        tight = LR.diversity_metrics(spread, bandwidth=0.1)
        self.assertGreater(tight["league/diversity/population_logdet"], -1e-3)  # far apart at this scale: ~0
        self.assertLessEqual(b["league/diversity/population_logdet"], 1e-6)
        self.assertGreater(b["league/diversity/population_mean_distance"],
                           a["league/diversity/population_mean_distance"])
        one = LR.diversity_metrics({"main": [np.zeros(dim), np.ones(dim)]})
        self.assertNotIn("league/diversity/population_logdet", one)      # needs two members
        self.assertIn("league/diversity/games_mean_distance", one)
        big = LR.diversity_metrics({"m": [rng.standard_normal(dim) for _ in range(300)]}, max_games=64)
        self.assertTrue(np.isfinite(big["league/diversity/games_logdet_per_game"]))

    def test_league_diversity_reads_the_fingerprint_files_and_cli(self):
        from tools.batched import league_diversity as LD

        with tempfile.TemporaryDirectory() as tmp:
            cfg = LR.RoleConfig(role="main", root=tmp)
            cfg.ensure_dirs()
            for name, turn in (("main", 3), ("mexp_c0", 9), ("lexp_c0", 15)):
                LR.append_fingerprints(os.path.join(cfg.fingerprints_dir, f"{name}.jsonl"),
                                       [{"combat_outcome": "win", "league_fp_end_turn": turn + k,
                                         "league_fp_first_attack_turn": turn} for k in range(4)])
            out = LR.league_diversity(cfg)
            self.assertEqual(out["league/diversity/population_members"], 3.0)
            self.assertEqual(out["league/diversity/games"], 12.0)
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                self.assertEqual(LD.main([tmp]), 0)
            js = json.loads(buf.getvalue())
            self.assertEqual(js["label"], "diagnostic")
            self.assertAlmostEqual(js["league/diversity/population_logdet"], out["league/diversity/population_logdet"])


# --- launcher ----------------------------------------------------------------------------------------------------

class LauncherTests(unittest.TestCase):
    def ns(self, init, root, **kw):
        base = dict(name="t", init=init, steps=1000, root=root, roles="main,main_exploiter,league_exploiter", econ=4,
                    focus=None, main_teacher=False, main_teacher_decay_frac=0.5, critic_actor_pbx=False,
                    elo_anchors="champion_polybots=1000", publish_every=250000, cycle_steps=1000000,
                    novelty_beta=0.1, lr_warmup_updates=20, exploiter_lr_floor=0.1, snapshot_pool_max=24,
                    learner_tribes=None, opponent_tribes=None, shape="4,512,4096", exploiter_shape="2,256,2048",
                    save=25000, torch_threads=2, seed=1_000_001, no_track=True)
        base.update(kw)
        return SimpleNamespace(**base)

    def test_off_unchanged_and_on(self):
        from tools.batched import launch_league as LL

        with tempfile.TemporaryDirectory() as tmp:
            init = os.path.join(tmp, "init", "m.cleanrl_model")
            os.makedirs(os.path.dirname(init))
            for f in (init, init + ".action_interface.json"):
                open(f, "w").write("x")
            root = os.path.join(os.path.realpath(tmp), "league")
            with mock.patch.dict(os.environ, {"KEVINZ_CHAMPION_WEIGHTS": "/w.npz"}):
                _, off = LL.build_all(self.ns(init, root))
                _, off2 = LL.build_all(self.ns(init, root, pairing_persist=False, pairing_groups=None,
                                               reset_critic=False, new_param_lr_per_cycle=None, diversity_every=0))
                _, on = LL.build_all(self.ns(init, root, pairing_persist=True, pairing_groups="branch",
                                             reset_critic=True, new_param_lr_per_cycle="reset", diversity_every=10))
            self.assertEqual(off, off2)  # the new options at their defaults change nothing
            for _, _, env in off:
                self.assertFalse([k for k in env if k.startswith(("POLYVISION_LEAGUE_PAIRING_",
                                                                  "POLYVISION_LEAGUE_RESET_CRITIC",
                                                                  "POLYVISION_LEAGUE_NEW_PARAM", "POLYVISION_LEAGUE_DIV"))])
            by = {r: env for r, _, env in on}
            for role, env in by.items():
                self.assertEqual(env["POLYVISION_LEAGUE_PAIRING_GROUPS"], "branch")
                self.assertEqual(env["POLYVISION_LEAGUE_PAIRING_PERSIST"], "1")
                self.assertEqual(env["POLYVISION_LEAGUE_PAIRING_SHARED"],
                                 os.path.join(os.path.abspath(root), "pairing", f"{role}.json"))
            self.assertIn("mexp_c*.pairing.json", by["main"]["POLYVISION_LEAGUE_PAIRING_HANDBACK"])
            self.assertNotIn("POLYVISION_LEAGUE_PAIRING_HANDBACK", by["main_exploiter"])
            self.assertEqual(by["main"]["POLYVISION_LEAGUE_DIVERSITY_EVERY"], "10")
            self.assertNotIn("POLYVISION_LEAGUE_RESET_CRITIC", by["main"])
            for role in ("main_exploiter", "league_exploiter"):
                self.assertEqual(by[role]["POLYVISION_LEAGUE_RESET_CRITIC"], "1")
                self.assertEqual(by[role]["POLYVISION_LEAGUE_NEW_PARAM_LR_PER_CYCLE"], "reset")
                self.assertNotIn("POLYVISION_LEAGUE_DIVERSITY_EVERY", by[role])
                cfg = LR.RoleConfig.from_env(by[role])  # what the trainer reads back
                self.assertTrue(cfg.reset_critic and cfg.pairing_persist)


if __name__ == "__main__":
    unittest.main()

_restore_env()


class LauncherSetEnvTest(unittest.TestCase):
    """launch_league.py --set-env KEY=VALUE (CHANGELOG 223): every role gets it, after the launcher's own."""

    def test_set_env_reaches_every_role_and_default_changes_nothing(self):
        from tools.batched import launch_league as LL

        with tempfile.TemporaryDirectory() as tmp:
            init = os.path.join(tmp, "m.cleanrl_model")
            for f in (init, init + ".action_interface.json"):
                open(f, "w").write("x")
            base = ["--name", "t", "--init", init, "--steps", "1000", "--root", os.path.join(tmp, "league")]
            with mock.patch.dict(os.environ, {"KEVINZ_CHAMPION_WEIGHTS": "/w.npz", "POLYVISION_WANDB_LIVE": "1"}):
                _, off = LL.build_all(LL.parse_args(base))
                _, on = LL.build_all(LL.parse_args(base + ["--set-env", "POLYVISION_WANDB_LIVE=1",
                                                           "--set-env", "POLYVISION_GAME_TURNS=side"]))
            for (_, argv0, env0), (_, argv1, env1) in zip(off, on):
                self.assertNotIn("POLYVISION_WANDB_LIVE", env0)  # the shell's POLYVISION_* are dropped
                self.assertEqual(env1["POLYVISION_WANDB_LIVE"], "1")
                self.assertEqual(env1["POLYVISION_GAME_TURNS"], "side")
                self.assertEqual(argv0, argv1)
                self.assertEqual({k: v for k, v in env1.items() if k not in ("POLYVISION_WANDB_LIVE",
                                                                             "POLYVISION_GAME_TURNS")}, env0)
            with self.assertRaises(SystemExit):
                LL.parse_args(base + ["--set-env", "NOEQUALS"])


class LauncherStage2KnobsTest(unittest.TestCase):
    """CHANGELOG 227: --main-teacher-floor (main only) and timeout = loss through --set-env (every role's env)."""

    def test_teacher_floor_main_only_and_timeout_as_loss_reaches_the_reward(self):
        from pol_env.Tribes.py.register_env import TribesGymWrapper
        from tools.batched import launch_league as LL

        with tempfile.TemporaryDirectory() as tmp:
            init = os.path.join(tmp, "m.cleanrl_model")
            for f in (init, init + ".action_interface.json"):
                open(f, "w").write("x")
            base = ["--name", "t", "--init", init, "--steps", "1000", "--root", os.path.join(tmp, "league"),
                    "--main-teacher"]
            with mock.patch.dict(os.environ, {"KEVINZ_CHAMPION_WEIGHTS": "/w.npz"}):
                _, off = LL.build_all(LL.parse_args(base))
                _, zero = LL.build_all(LL.parse_args(base + ["--main-teacher-floor", "0"]))
                _, on = LL.build_all(LL.parse_args(base + ["--main-teacher-floor", "0.1", "--set-env",
                                                           "POLYVISION_COMBAT_REWARD_TIMEOUT_AS_LOSS=1"]))
                with self.assertRaises(SystemExit):
                    LL.parse_args(base[:-1] + ["--main-teacher-floor", "0.1"])  # needs --main-teacher
            self.assertEqual(off, zero)
            for (role, argv0, env0), (_, argv1, env1) in zip(off, on):
                self.assertNotIn("--teacher-floor", argv0)
                if role == "main":
                    i = argv1.index("--teacher-floor")
                    self.assertEqual(argv1[i + 1], "0.1")
                    self.assertEqual(argv1[:i] + argv1[i + 2:], argv0)
                else:
                    self.assertEqual(argv1, argv0)
                self.assertNotIn("POLYVISION_COMBAT_REWARD_TIMEOUT_AS_LOSS", env0)
                self.assertEqual(env1["POLYVISION_COMBAT_REWARD_TIMEOUT_AS_LOSS"], "1")
                w0 = TribesGymWrapper._load_combat_reward_weights(env0)
                w1 = TribesGymWrapper._load_combat_reward_weights(env1)
                self.assertLess(w0["loss"], w0["timeout"])
                self.assertEqual(w1["timeout"], w1["loss"])
                self.assertEqual(w1["loss"], w0["loss"])


class LauncherEloV2Test(unittest.TestCase):
    """CHANGELOG 228: --elo-v2 sets the three Elo variables for every role; off changes nothing."""

    def test_elo_v2_every_role_and_off_unchanged(self):
        from tools.batched import launch_league as LL

        with tempfile.TemporaryDirectory() as tmp:
            init = os.path.join(tmp, "m.cleanrl_model")
            for f in (init, init + ".action_interface.json"):
                open(f, "w").write("x")
            base = ["--name", "t", "--init", init, "--steps", "1000", "--root", os.path.join(tmp, "league")]
            with mock.patch.dict(os.environ, {"KEVINZ_CHAMPION_WEIGHTS": "/w.npz"}):
                _, off = LL.build_all(LL.parse_args(base))
                _, off2 = LL.build_all(LL.parse_args(base + ["--elo-window-steps", "5000"]))
                _, on = LL.build_all(LL.parse_args(base + ["--elo-v2", "--elo-window-steps", "150000"]))
                with self.assertRaises(SystemExit):
                    LL.parse_args(base + ["--elo-v2", "--elo-window-steps", "0"])
            self.assertEqual(off, off2)  # the window alone (without --elo-v2) changes nothing
            new = ("POLYVISION_ELO_SNAPSHOT_ANCHORS", "POLYVISION_ELO_WINDOW_STEPS", "POLYVISION_ELO_DETAIL",
                   "POLYVISION_ELO_RATE_HOURS")
            self.assertEqual(sorted(r for r, _, _ in on), sorted(LR.ROLES))
            for (role, argv0, env0), (_, argv1, env1) in zip(off, on):
                self.assertFalse([k for k in env0 if k in new])
                self.assertEqual((env1["POLYVISION_ELO_SNAPSHOT_ANCHORS"], env1["POLYVISION_ELO_WINDOW_STEPS"],
                                  env1["POLYVISION_ELO_DETAIL"]), ("1", "150000", "1"))
                self.assertEqual(argv1, argv0)
                self.assertEqual({k: v for k, v in env1.items() if k not in new}, env0)
                from py_rl.cleanrl.cleanrl.combat_metrics import EloTracker
                t = EloTracker.from_env(env1)  # what the trainer reads back: the pool from POLYVISION_LEAGUE_ROOT
                self.assertEqual(t.snapshot_dir, os.path.join(env1["POLYVISION_LEAGUE_ROOT"], "pool"))
                self.assertEqual((t.window_steps, t.detail), (150000, True))
                from py_rl.cleanrl.cleanrl.combat_metrics import EloRate
                self.assertEqual(EloRate.from_env(env1).hours, 2.0)  # CHANGELOG 229
                self.assertIsNone(EloRate.from_env(env0))
