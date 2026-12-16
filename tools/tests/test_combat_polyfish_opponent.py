"""Polyfish (greedy port of HenBOMB/polyfish's move scorer) as a combat opponent (CHANGELOG 103).

Pure tests always run; the Java puzzles need a JDK and a compiled engine; the live-engine tests need
POLYVISION_RUN_JAVA_TESTS=1 (as test_combat_integration.py).
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pol_env.Tribes.py import combat_selfplay as S
from tools import evaluate_combat as E
from tools.combat_eval_core import ALL_POLICIES

ROOT = Path(__file__).resolve().parents[2]
TRIBES = ROOT / "pol_env" / "Tribes"
OUT = TRIBES / "out"


class PolyfishLabelTests(unittest.TestCase):
    def test_label_and_canonical_rule(self):
        self.assertIn("polyfish", E.OPPONENTS)
        self.assertEqual(E.opponent_label("polyfish", E.DEFAULT_SEARCH_BUDGET, False), "polyfish")
        self.assertEqual(E.opponent_label("polyfish", E.DEFAULT_SEARCH_BUDGET, True), "polyfish_full")
        args = ("eval_validation", 120, 5, 42, ALL_POLICIES, None)
        self.assertTrue(E.canonical_for_opponent("polyfish", E.DEFAULT_SEARCH_BUDGET, False, *args))
        self.assertFalse(E.canonical_for_opponent("polyfish", E.DEFAULT_SEARCH_BUDGET, True, *args))

    def test_budget_is_refused_for_polyfish(self):
        argv = ["evaluate_combat.py", "--opponent", "polyfish", "--opponent-budget", "500"]
        with patch.object(sys, "argv", argv), self.assertRaises(SystemExit) as cm:
            E.main()
        self.assertIn("--opponent-budget", str(cm.exception))


class ScriptedLeagueTests(unittest.TestCase):
    def test_default_league_has_no_scripted_opponent(self):
        league = S.CombatLeague({}, rng=np.random.default_rng(0))
        self.assertIsNone(league.scripted)
        self.assertEqual(league.scripted_prob, 0.0)
        # Unchanged random stream: the same picks as a league built before the option existed would make.
        ref = np.random.default_rng(0)
        for _ in range(20):
            self.assertIsNone(league.choose(None))  # no snapshots: SimpleAgent
        self.assertEqual(league.rng.random(), ref.random())

    def test_scripted_share(self):
        league = S.CombatLeague({"POLYVISION_COMBAT_LEAGUE_SCRIPTED": "polyfish",
                                 "POLYVISION_COMBAT_LEAGUE_SCRIPTED_PROB": "0.3"}, rng=np.random.default_rng(1))
        picks = [league.choose(None) for _ in range(4000)]
        share = sum(isinstance(p, S.ScriptedOpponent) for p in picks) / len(picks)
        self.assertAlmostEqual(share, 0.3, delta=0.03)
        self.assertTrue(all(p is None or p.name == "polyfish" for p in picks))

    def test_default_scripted_prob_and_bad_name(self):
        self.assertEqual(S.CombatLeague({"POLYVISION_COMBAT_LEAGUE_SCRIPTED": "polyfish"}).scripted_prob, 0.25)
        with self.assertRaises(ValueError):
            S.CombatLeague({"POLYVISION_COMBAT_LEAGUE_SCRIPTED": "stockfish"})
        with self.assertRaises(ValueError):
            S.CombatLeague({"POLYVISION_COMBAT_LEAGUE_SCRIPTED": "polyfish", "POLYVISION_COMBAT_LEAGUE_SCRIPTED_PROB": "2"})

    def test_stats_treat_polyfish_as_fixed(self):
        t = S.LeagueStatsTracker()
        for label, won in (("polyfish", 1), ("polyfish", 0), ("simple", 1), ("self/a", 0)):
            t.add({"combat_league_opponent": label, "combat_league_learner_won": won})
        out = t.scalars()
        self.assertAlmostEqual(out["league/win_rate/polyfish"], 0.5)
        self.assertNotIn("league/pfsp_weight/polyfish", out)
        self.assertAlmostEqual(out["league/pfsp_weight/self/a"], 1.0)


@unittest.skipUnless(shutil.which("javac") and shutil.which("java"), "JDK not on PATH")
@unittest.skipUnless((OUT / "players" / "PolyfishAgent.class").exists(), "compile pol_env/Tribes/out first")
class PolyfishPuzzles(unittest.TestCase):
    def test_puzzles(self):
        cp = os.pathsep.join([str(OUT), str(TRIBES / "lib" / "json.jar")])
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["javac", "-nowarn", "-cp", cp, "-d", tmp,
                            str(TRIBES / "tests" / "java" / "players" / "PolyfishAgentTest.java")],
                           check=True, capture_output=True, text=True)
            for level in ("map_2p_010000.csv", "map_2p_010042.csv"):
                r = subprocess.run(["java", "-cp", os.pathsep.join([cp, tmp]), "players.PolyfishAgentTest",
                                    f"levels/phase2_pool_1v1/train/{level}"], cwd=TRIBES, capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertIn("PolyfishAgentTest: PASS", r.stdout)


def _engine_settings(**extra):
    jdks = sorted((ROOT / ".runtime").glob("jdk-*/Contents/Home"))
    settings = dict(POLYVISION_PHASE="2", POLYVISION_COMBAT_MODE="1", POLYVISION_SOLO_NO_OPPONENT_MODE="0",
                    POLYVISION_MAX_TURNS="4", POLYVISION_INFO_MODE="fast",
                    POLYVISION_LEVEL_POOL_GLOB="levels/phase2_pool_1v1/train/*.csv", **extra)
    if jdks:
        settings["JAVA_HOME"] = str(jdks[-1])
        settings["PATH"] = str(jdks[-1] / "bin") + os.pathsep + os.environ["PATH"]
    return settings


@unittest.skipUnless(os.environ.get("POLYVISION_RUN_JAVA_TESTS") == "1", "requires local Java gateway")
class PolyfishEngineTests(unittest.TestCase):
    """Real combat games against the polyfish opponent (4 turns)."""

    def make_env(self, **extra):
        from pol_env.Tribes.py.register_env import TribesGymWrapper

        p = patch.dict(os.environ, _engine_settings(**extra))
        p.start()
        self.addCleanup(p.stop)
        env = TribesGymWrapper()
        self.addCleanup(env.close)
        return env

    @staticmethod
    def play(env, seed, opponent=None):
        java = env.tribes_env._env
        if opponent:
            java.setOpponentAgent(opponent, 0)
        level = str(sorted((ROOT / "pol_env/Tribes/levels/phase2_pool_1v1/train").glob("*.csv"))[0].resolve())
        env._level_pool, env._level_pool_size = [level], 1
        obs, info = env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        trace, done = [], False
        while not done:
            ids = np.asarray(info["legal_global_ids_padded"]).reshape(-1)
            valid = np.flatnonzero(np.asarray(info["legal_action_valid_mask"], dtype=bool).reshape(-1))
            gid = int(ids[int(rng.choice(valid))])
            obs, _r, term, trunc, info = env.step(gid)
            done = term or trunc
            gs = java.getGameState()
            trace.append((gid, int(gs.getTick()), tuple(int(s) for s in java.getScores())))
        return trace, info, java

    def test_polyfish_plays_reproducibly_on_its_fogged_view(self):
        env = self.make_env()
        a, info, java = self.play(env, seed=11, opponent="polyfish")
        self.assertTrue(java.playsOwnView())
        self.assertFalse(java.isSearchOpponent())
        self.assertIn(info["combat_outcome"], ("win", "loss", "timeout"))
        self.assertEqual(java.getSearchForcedEndTurns(), 0)
        self.assertEqual(java.getSearchInfeasibleActions(), 0)
        cfg = json.loads(str(java.opponentConfigJson()))
        self.assertEqual(cfg["agent"], "players.PolyfishAgent")
        self.assertFalse(cfg["full_information"])
        b, _, _ = self.play(env, seed=11, opponent="polyfish")
        self.assertEqual(a, b)

    def test_league_scripted_polyfish(self):
        env = self.make_env(POLYVISION_COMBAT_LEAGUE="1", POLYVISION_COMBAT_LEAGUE_SIMPLE_PROB="1",
                            POLYVISION_COMBAT_LEAGUE_SCRIPTED="polyfish", POLYVISION_COMBAT_LEAGUE_SCRIPTED_PROB="1",
                            POLYVISION_COMBAT_LEAGUE_SWAP_PROB="0.5")
        seats = set()
        for seed, swap in ((1, 0.0), (2, 1.0), (3, 0.0), (4, 1.0)):
            env._combat_league.swap_prob = swap  # both seats, deterministically (the league RNG is per process)
            _, info, java = self.play(env, seed=seed)
            self.assertTrue(java.playsOwnView())
            self.assertEqual(info.get("combat_league_opponent"), "polyfish")
            self.assertEqual(info.get("combat_end_raw_opponent_snapshot"), 0.0)
            self.assertIn("combat_end_raw_win_vs_polyfish", info)
            seats.add(int(info["combat_end_raw_learner_seat"]))
        self.assertEqual(seats, {0, 1})

    def test_evaluator_smoke(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, _engine_settings()):
            cmd = [sys.executable, str(ROOT / "tools" / "evaluate_combat.py"), "--opponent", "polyfish",
                   "--policy", "random_legal", "--max-maps", "1", "--repeats-per-map", "1", "--max-turns", "4",
                   "--output-root", tmp, "--progress-every", "0"]
            r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])
            (folder,) = Path(tmp).iterdir()
            self.assertIn("polyfish", folder.name)
            cfg = json.loads((folder / "config.json").read_text())
            self.assertEqual(cfg["opponent_type"], "polyfish")
            self.assertEqual(cfg["opponent_config"]["name"], "Polyfish")
            row = json.loads((folder / "episodes.jsonl").read_text().splitlines()[0])
            self.assertEqual(row["opponent"], "polyfish")
            self.assertEqual(row["opponent_infeasible_actions"], 0)


if __name__ == "__main__":
    unittest.main()
