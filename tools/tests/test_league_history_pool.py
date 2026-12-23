"""CHANGELOG 231: own history from the league pool (POLYVISION_COMBAT_LEAGUE_HISTORY=pool) and the league exploiter's
PFSP weighting (POLYVISION_LEAGUE_EXPLOITER_PFSP_WEIGHTING). No Java, no engine.

    .venv/bin/python -m pytest -q tools/tests/test_league_history_pool.py
"""
from __future__ import annotations

import contextlib
import io
import os
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from pol_env.Tribes.py import combat_selfplay as S

MIX = "0.35,0.50,0.15"


def touch_model(path):
    for f in (path, path + ".action_interface.json"):
        open(f, "w").close()
    return os.path.abspath(path)


def fake_loader(path, _wrapper):
    return SimpleNamespace(path=path)


class Layout:
    """A league root with pool/ snapshots, a SELF_DIR with checkpoints and an ancestor."""

    def __init__(self, tmp):
        self.root = os.path.join(tmp, "league")
        self.pool = os.path.join(self.root, "pool")
        self.self_dir = os.path.join(tmp, "run")
        for d in (self.pool, self.self_dir):
            os.makedirs(d)
        # main_500 sorts before main_2000 by step, not by name
        self.main = [touch_model(os.path.join(self.pool, f"main_{s}.cleanrl_model")) for s in (500, 2000, 10000)]
        self.mexp = touch_model(os.path.join(self.pool, "mexp_c0.cleanrl_model"))
        self.lexp = [touch_model(os.path.join(self.pool, f"lexp_c{c}.cleanrl_model")) for c in (0, 1)]
        self.ckpts = [touch_model(os.path.join(self.self_dir, f"model_checkpoint_{s}.cleanrl_model"))
                      for s in (100, 200, 300)]
        self.ancestor = touch_model(os.path.join(tmp, "anchor.cleanrl_model"))

    def environ(self, role, **extra):
        env = {"POLYVISION_COMBAT_LEAGUE_SELF_DIR": self.self_dir, "POLYVISION_COMBAT_LEAGUE_SIMPLE_PROB": "0",
               "POLYVISION_COMBAT_LEAGUE_GLOB": os.path.join(self.pool, "*.cleanrl_model"),
               S.LEAGUE_ANCESTOR_ENV_VAR: self.ancestor, S.LEAGUE_ROLE_ENV_VAR: role,
               S.LEAGUE_ROOT_ENV_VAR: self.root}
        if role == "main":
            env[S.LEAGUE_MIX_ENV_VAR] = MIX
        if role == "main_exploiter":
            env["POLYVISION_COMBAT_LEAGUE_TARGET"] = os.path.join(self.root, "main", "latest.cleanrl_model")
        env.update(extra)
        return env


def league(environ, rng=0):
    with contextlib.redirect_stdout(io.StringIO()):
        lg = S.CombatLeague(environ, rng=np.random.default_rng(rng), loader=fake_loader)
    lg._announced = True
    return lg


class HistoryPoolTests(unittest.TestCase):
    def test_default_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            L = Layout(tmp)
            lg = league(L.environ("main"))
            self.assertIsNone(lg.history_glob)
            self.assertEqual(lg.own_history(), [L.ancestor] + L.ckpts)
            lg.refresh()
            self.assertEqual(lg.pool, [L.ancestor] + L.ckpts + sorted(L.lexp + L.main + [L.mexp]))

    def test_main_history_is_its_published_snapshots(self):
        with tempfile.TemporaryDirectory() as tmp:
            L = Layout(tmp)
            lg = league(L.environ("main", POLYVISION_COMBAT_LEAGUE_HISTORY="pool"))
            self.assertEqual(lg.own_history(), [L.ancestor] + L.main)  # by step: 500, 2000, 10000
            lg.refresh()
            # AlphaStar: every historical player of the league (own published, exploiters), no SELF_DIR checkpoints
            self.assertEqual(lg.pool, [L.ancestor] + L.main + sorted(L.lexp + [L.mexp]))
            self.assertFalse(set(L.ckpts) & set(lg.pool))
            # 'latest' still comes from SELF_DIR
            self.assertEqual(lg.latest_path(), os.path.join(os.path.abspath(L.self_dir), S.LATEST_NAME))

    def test_exploiter_history_uses_its_own_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            L = Layout(tmp)
            lexp = league(L.environ("league_exploiter", POLYVISION_COMBAT_LEAGUE_HISTORY="pool"))
            self.assertEqual(lexp.own_history(), [L.ancestor] + L.lexp)
            mexp = league(L.environ("main_exploiter", POLYVISION_COMBAT_LEAGUE_HISTORY="pool"))
            self.assertEqual(mexp.own_history(), [L.ancestor, L.mexp])

    def test_cap_drops_own_snapshots_also_matched_by_glob(self):
        with tempfile.TemporaryDirectory() as tmp:
            L = Layout(tmp)
            lg = league(L.environ("main", POLYVISION_COMBAT_LEAGUE_HISTORY="pool",
                                  POLYVISION_COMBAT_LEAGUE_MIX_MAX_SELF="1"))
            lg.refresh()
            # cap 1 of [ancestor, main_500, main_2000, main_10000]: the newest (age 0), age 2 (main_500), the oldest
            self.assertEqual(lg.pool, [L.ancestor, L.main[0], L.main[2]] + sorted(L.lexp + [L.mexp]))
            self.assertNotIn(L.main[1], lg.pool)  # not re-added through pool/*
            self.assertEqual(lg.own_history(), [L.ancestor] + L.main)  # verification / curriculum: uncapped

    def test_verification_uses_pool_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            L = Layout(tmp)
            lg = league(L.environ("main", POLYVISION_COMBAT_LEAGUE_HISTORY="pool",
                                  POLYVISION_COMBAT_LEAGUE_EXPLOITER_GLOB=os.path.join(L.pool, "mexp_*.cleanrl_model")))
            lg.stats[L.mexp] = [100, 60]  # main scores 0.6 against the exploiter: no exploitation check
            # rising over its own history (remove_monotonic_suffix keeps it), lowest < 0.7: verification plays it
            lg.stats[L.ancestor] = [100, 10]
            for p, wins in zip(L.main, (20, 40, 60)):
                lg.stats[p] = [100, wins]
            lg.stats[L.ckpts[0]] = [100, 0]  # a SELF_DIR checkpoint is not own history any more
            picked = {lg._verification_branch(None).path for _ in range(50)}
            self.assertTrue(picked <= set([L.ancestor] + L.main), picked)
            self.assertEqual(lg.last_branch, "verify")

    def test_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            L = Layout(tmp)
            with self.assertRaises(ValueError):
                league(L.environ("main", POLYVISION_COMBAT_LEAGUE_HISTORY="checkpoints"))
            env = L.environ("main", POLYVISION_COMBAT_LEAGUE_HISTORY="pool")
            env.pop(S.LEAGUE_ROOT_ENV_VAR)
            with self.assertRaises(ValueError):
                league(env)
            env = L.environ("main", POLYVISION_COMBAT_LEAGUE_HISTORY="pool")
            env.pop(S.LEAGUE_ROLE_ENV_VAR)
            with self.assertRaises(ValueError):
                league(env)

    def test_prefixes_match_league_roles(self):
        from py_rl.cleanrl.cleanrl import league_roles as LR

        self.assertEqual(S.LEAGUE_ROLE_PREFIX, LR.ROLE_PREFIX)
        self.assertEqual(S.LEAGUE_ROOT_ENV_VAR, LR.ROOT_ENV_VAR)


class ExploiterWeightingTests(unittest.TestCase):
    def test_only_the_league_exploiter_reads_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            L = Layout(tmp)
            env = {S.LEAGUE_EXPLOITER_WEIGHTING_ENV_VAR: "variance"}
            self.assertEqual(league(L.environ("league_exploiter", **env)).pfsp_weighting, "variance")
            self.assertEqual(league(L.environ("main", **env)).pfsp_weighting, "squared")
            self.assertEqual(league(L.environ("main_exploiter", **env)).pfsp_weighting, "squared")
            self.assertEqual(league(L.environ("league_exploiter")).pfsp_weighting, "squared")
            with self.assertRaises(ValueError):
                league(L.environ("league_exploiter", **{S.LEAGUE_EXPLOITER_WEIGHTING_ENV_VAR: "cubic"}))

    def test_variance_plays_an_unbeatable_bot_less(self):
        with tempfile.TemporaryDirectory() as tmp:
            L = Layout(tmp)

            def champion_share(weighting):
                env = {S.LEAGUE_EXPLOITER_WEIGHTING_ENV_VAR: weighting} if weighting else {}
                lg = league(L.environ("league_exploiter", **env), rng=1)
                lg.add_fixed_bot(S.CHAMPION_KEY, S.CHAMPION)
                lg.refresh()
                lg.stats[S.CHAMPION_KEY] = [1000, 30]  # 3% against the champion
                for p in lg.pool:
                    if p != S.CHAMPION_KEY:
                        lg.stats[p] = [1000, 400]      # 40% against every snapshot
                picks = [lg._choose_role(None) for _ in range(2000)]
                return sum(1 for o in picks if o is S.CHAMPION) / len(picks)

            squared, variance = champion_share(None), champion_share("variance")
            # 7 snapshots + champion: squared (0.97^2 vs 0.6^2) ~ 0.25; variance (0.029 vs 0.24) ~ 0.017
            self.assertGreater(squared, 0.18)
            self.assertLess(variance, 0.05)


if __name__ == "__main__":
    unittest.main()
