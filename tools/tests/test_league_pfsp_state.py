"""CHANGELOG 225: PFSP win-rate table kept across --resume (POLYVISION_COMBAT_LEAGUE_PFSP_STATE) and the own-snapshot
cap of the league mix's PFSP pool (POLYVISION_COMBAT_LEAGUE_MIX_MAX_SELF). No Java, no engine.

    .venv/bin/python -m pytest -q tools/tests/test_league_pfsp_state.py
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from pol_env.Tribes.py import combat_selfplay as S

MIX = "0.35,0.50,0.15"


def make_snapshots(folder, n):
    paths = []
    for i in range(n):
        p = os.path.join(folder, f"model_checkpoint_{(i + 1) * 1000}.cleanrl_model")
        for f in (p, p + ".action_interface.json"):
            open(f, "w").close()
        paths.append(os.path.abspath(p))
    return paths


def fake_loader(path, _wrapper):
    return SimpleNamespace(path=path)


def league(self_dir, rng=0, **env):
    environ = {"POLYVISION_COMBAT_LEAGUE_SELF_DIR": self_dir, "POLYVISION_COMBAT_LEAGUE_SIMPLE_PROB": "0",
               S.LEAGUE_MIX_ENV_VAR: MIX, **env}
    lg = S.CombatLeague(environ, rng=np.random.default_rng(rng), loader=fake_loader)
    lg._announced = True
    return lg


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


class CapOwnHistoryTests(unittest.TestCase):
    def test_which_are_kept(self):
        h = [f"s{i}" for i in range(20)]
        # n=4 of 20: ages 0-3 (s16-s19), age 8 (s11), age 16 (s3), the oldest (s0)
        self.assertEqual(S.cap_own_history(h, 4), ["s0", "s3", "s11", "s16", "s17", "s18", "s19"])
        self.assertEqual(S.cap_own_history(h, 1), ["s0", "s3", "s11", "s15", "s17", "s19"])
        self.assertEqual(S.cap_own_history(h, 0), h)       # off
        self.assertEqual(S.cap_own_history(h, 20), h)      # n >= length
        self.assertEqual(S.cap_own_history(h[:5], 4), ["s0", "s1", "s2", "s3", "s4"])

    def test_pool_capped_only_when_set_and_verification_uncapped(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as other:
            own = make_snapshots(tmp, 12)
            g = make_snapshots(other, 2)
            env = {"POLYVISION_COMBAT_LEAGUE_GLOB": os.path.join(other, "*.cleanrl_model")}
            off = league(tmp, **env)
            off.refresh()
            self.assertEqual(off.pool, own + g)  # default: every own snapshot (unchanged)
            on = league(tmp, POLYVISION_COMBAT_LEAGUE_MIX_MAX_SELF="3", **env)
            on.refresh()
            # ages 0-2 (own[9:12]), 6 (own[5]), the oldest (own[0]); GLOB snapshots untouched
            self.assertEqual(on.pool, [own[0], own[5]] + own[9:] + g)
            self.assertEqual(on.own_history(), own)
            with self.assertRaises(ValueError):
                league(tmp, POLYVISION_COMBAT_LEAGUE_MIX_MAX_SELF="-1")


class PfspStateTests(unittest.TestCase):
    def test_off_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            lg = league(tmp)
            self.assertIsNone(lg.pfsp_state)
            lg.record(os.path.join(tmp, "a.cleanrl_model"), 1.0)
            self.assertEqual(os.listdir(tmp), [])

    def test_saves_periodically_and_reloads_averaged_and_halved(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = os.path.join(tmp, "pfsp_state")
            env = {S.PFSP_STATE_ENV_VAR: state, S.PFSP_STATE_EVERY_ENV_VAR: "3"}
            a, b = league(tmp, **env), league(tmp, **env)
            a.pfsp_state.key, b.pfsp_state.key = "shard0", "shard8"
            snap = os.path.join(tmp, "x.cleanrl_model")
            a.record(snap, 1.0)  # both start (load) before either has written, as the shards of one run
            b.record(snap, 1.0)
            a.record(snap, 1.0)
            self.assertFalse(os.path.exists(state))  # not yet 3 results
            a.record(None, 0.0)  # SIMPLE_PROB 0: the simple opponent is not a member, not recorded
            a.record(snap, 0.0)
            self.assertTrue(os.path.isfile(os.path.join(state, "pfsp_shard0.json")))
            for r in (1.0, 1.0, 1.0, 0.0, 0.0):
                b.record(snap, r)
            d = json.load(open(os.path.join(state, "pfsp_shard8.json")))
            self.assertEqual(d["stats"][snap], [6.0, 4.0])
            self.assertFalse([f for f in os.listdir(state) if ".tmp" in f])  # atomic replace leaves no temp file
            with quiet() as out:
                c = league(tmp, **env)
                c.choose(None)  # lazy load before the first pick
            self.assertIn("2 file(s)", out.getvalue())
            # average of (3 games, 2 wins) and (6, 4), halved: (2.25, 1.5)
            self.assertEqual(c.stats[snap], [2.25, 1.5])
            self.assertAlmostEqual(c.win_rate(snap), 2.5 / 4.25)
            c.choose(None)
            self.assertEqual(c.stats[snap], [2.25, 1.5])  # loaded once

    def test_shared_table_one_file_per_shard(self):
        with mock.patch.dict(os.environ, {"POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots"}):
            from pol_env.Tribes.py.batched import scheduler as SCH
            from pol_env.Tribes.py.batched import slot_machine as SM

        with tempfile.TemporaryDirectory() as tmp:
            env = {S.PFSP_STATE_ENV_VAR: os.path.join(tmp, "st"), S.PFSP_STATE_EVERY_ENV_VAR: "1"}
            lgs = [league(tmp, rng=i, **env) for i in range(3)]
            slots = [SimpleNamespace(league=lg) for lg in lgs]
            with quiet():
                SM.share_league_stats(slots, environ={})
            self.assertEqual(SCH.set_pfsp_state_keys(SimpleNamespace(slots=slots), 16), 1)
            for lg in lgs:
                self.assertIs(lg.pfsp_state, lgs[0].pfsp_state)
            lgs[2].record(os.path.join(tmp, "x.cleanrl_model"), 1.0)
            self.assertEqual(os.listdir(os.path.join(tmp, "st")), ["pfsp_shard16.json"])
            # unshared tables (no mix, no share): one name per slot
            plain = [S.CombatLeague({S.PFSP_STATE_ENV_VAR: os.path.join(tmp, "p")}, loader=fake_loader)
                     for _ in range(2)]
            self.assertEqual(SCH.set_pfsp_state_keys(SimpleNamespace(slots=[SimpleNamespace(league=lg)
                                                                            for lg in plain]), 4), 2)
            self.assertEqual([lg.pfsp_state.key for lg in plain], ["shard4", "shard5"])
            self.assertEqual(SCH.set_pfsp_state_keys(SimpleNamespace(slots=[SimpleNamespace(league=None)])), 0)

    def test_plain_league_and_bad_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            st = os.path.join(tmp, "st")
            os.makedirs(st)
            open(os.path.join(st, "pfsp_broken.json"), "w").write("{not json")
            json.dump({"version": 99, "stats": {"a": [10, 10]}}, open(os.path.join(st, "pfsp_old.json"), "w"))
            env = {S.PFSP_STATE_ENV_VAR: st, S.PFSP_STATE_EVERY_ENV_VAR: "2"}
            lg = S.CombatLeague(env, loader=fake_loader)  # no mix: win/not-win results
            with quiet() as out:
                lg.record("a", True)
                lg.record("a", False)
            self.assertIn("read of pfsp_broken.json failed", out.getvalue())
            self.assertEqual(lg.stats["a"], [2, 1])
            d = json.load(open(os.path.join(st, "pfsp_worker.json")))  # no key set: the worker file
            self.assertEqual(d["stats"]["a"], [2.0, 1.0])
            with self.assertRaises(ValueError):
                S.CombatLeague({S.PFSP_STATE_ENV_VAR: st, S.PFSP_STATE_EVERY_ENV_VAR: "0"})

    def test_resolve_relative_to_run_dir(self):
        env = {S.PFSP_STATE_ENV_VAR: "pfsp_state"}
        self.assertEqual(S.resolve_pfsp_state_dir("/r/run1", env), "/r/run1/pfsp_state")
        self.assertEqual(env[S.PFSP_STATE_ENV_VAR], "/r/run1/pfsp_state")
        env = {S.PFSP_STATE_ENV_VAR: "/abs/x"}
        self.assertEqual(S.resolve_pfsp_state_dir("/r/run1", env), "/abs/x")
        env = {}
        self.assertIsNone(S.resolve_pfsp_state_dir("/r/run1", env))
        self.assertEqual(env, {})


class LauncherTests(unittest.TestCase):
    def test_flag_off_by_default_and_on(self):
        from tools.batched import launch_league as LL

        with tempfile.TemporaryDirectory() as tmp:
            init = os.path.join(tmp, "m.cleanrl_model")
            for f in (init, init + ".action_interface.json"):
                open(f, "w").write("x")
            base = ["--name", "t", "--init", init, "--steps", "1000", "--root", os.path.join(tmp, "league"),
                    "--no-track"]
            with mock.patch.dict(os.environ, {"KEVINZ_CHAMPION_WEIGHTS": "/w.npz"}):
                _, off = LL.build_all(LL.parse_args(base))
                _, on = LL.build_all(LL.parse_args(base + ["--pfsp-persist"]))
            for _, _, env in off:
                self.assertNotIn(S.PFSP_STATE_ENV_VAR, env)
            self.assertEqual(len(on), 3)
            for _, _, env in on:
                self.assertEqual(env[S.PFSP_STATE_ENV_VAR], "pfsp_state")


if __name__ == "__main__":
    unittest.main()
