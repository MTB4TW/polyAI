"""MCTS and RHEA as combat evaluation opponents (CHANGELOG 073).

Pure tests always run; the live-engine tests need POLYVISION_RUN_JAVA_TESTS=1 (as test_combat_integration.py).
"""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tools import evaluate_combat as E
from tools.combat_eval_core import ALL_POLICIES
from tools.compare_combat_evals import compare

ROOT = Path(__file__).resolve().parents[2]


class OpponentLabelTests(unittest.TestCase):
    def test_simple_keeps_existing_ids(self):
        self.assertEqual(E.opponent_label("simple", E.DEFAULT_SEARCH_BUDGET, False), "")

    def test_search_labels(self):
        self.assertEqual(E.opponent_label("mcts", E.DEFAULT_SEARCH_BUDGET, False), "mcts")
        self.assertEqual(E.opponent_label("rhea", 500, False), "rhea_b500")
        self.assertEqual(E.opponent_label("mcts", E.DEFAULT_SEARCH_BUDGET, True), "mcts_full")

    def test_canonical_rule(self):
        args = ("eval_validation", 120, 5, 42, ALL_POLICIES, None)
        for opp in E.OPPONENTS:
            self.assertTrue(E.canonical_for_opponent(opp, E.DEFAULT_SEARCH_BUDGET, False, *args))
        self.assertFalse(E.canonical_for_opponent("mcts", 500, False, *args))
        self.assertFalse(E.canonical_for_opponent("rhea", E.DEFAULT_SEARCH_BUDGET, True, *args))
        self.assertFalse(E.canonical_for_opponent("mcts", E.DEFAULT_SEARCH_BUDGET, False,
                                                  "eval_validation", 120, 5, 42, ("ppo_argmax",), None))


class CompareOpponentTests(unittest.TestCase):
    def write_eval(self, tmp, name, **config):
        folder = Path(tmp) / name
        folder.mkdir()
        cfg = {"pool": "eval_validation", "manifest_sha256": "x", "evaluation_seed": 42, "repeats_per_map": 1,
               "max_turns": 20, "rules": "tribes_2020", **config}
        (folder / "config.json").write_text(json.dumps(cfg))
        row = {"policy": "ppo_argmax", "map_filename": "a", "outcome": "win", "end_turn": 9}
        (folder / "episodes.jsonl").write_text(json.dumps(row) + "\n")
        return folder

    def test_refuses_different_opponents(self):
        with tempfile.TemporaryDirectory() as tmp:
            simple = self.write_eval(tmp, "simple")  # written before --opponent existed: SimpleAgent
            mcts = self.write_eval(tmp, "mcts", opponent_type="mcts",
                                   opponent_config={"budget": 2000, "full_information": False})
            mcts_full = self.write_eval(tmp, "mcts_full", opponent_type="mcts",
                                        opponent_config={"budget": 2000, "full_information": True})
            mcts2 = self.write_eval(tmp, "mcts2", opponent_type="mcts",
                                    opponent_config={"budget": 2000, "full_information": False})
            with self.assertRaises(SystemExit):
                compare(simple, mcts, "ppo_argmax")
            with self.assertRaises(SystemExit):
                compare(mcts, mcts_full, "ppo_argmax")
            self.assertEqual(compare(mcts, mcts2, "ppo_argmax")["opponent"]["type"], "mcts")

    def test_legacy_and_new_simple_evaluations_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            legacy = self.write_eval(tmp, "legacy")
            new = self.write_eval(tmp, "new", opponent_type="simple", opponent_config={"type": "simple"})
            compare(legacy, new, "ppo_argmax")


@unittest.skipUnless(os.environ.get("POLYVISION_RUN_JAVA_TESTS") == "1", "requires local Java gateway")
class SearchOpponentEngineTests(unittest.TestCase):
    """Real combat games against the engine's MCTS and RHEA (small budget, 3 turns)."""

    def make_env(self, max_turns=3):
        from pol_env.Tribes.py.register_env import TribesGymWrapper

        jdks = sorted((ROOT / ".runtime").glob("jdk-*/Contents/Home"))
        settings = dict(POLYVISION_PHASE="2", POLYVISION_COMBAT_MODE="1", POLYVISION_SOLO_NO_OPPONENT_MODE="0",
                        POLYVISION_MAX_TURNS=str(max_turns), POLYVISION_INFO_MODE="fast",
                        POLYVISION_LEVEL_POOL_GLOB="levels/phase2_pool_1v1/train/*.csv")
        if jdks:
            settings["JAVA_HOME"] = str(jdks[-1])
            settings["PATH"] = str(jdks[-1] / "bin") + os.pathsep + os.environ["PATH"]
        p = patch.dict(os.environ, settings)
        p.start()
        self.addCleanup(p.stop)
        env = TribesGymWrapper()
        self.addCleanup(env.close)
        return env

    def play(self, env, opponent, seed, budget=200):
        java = env.tribes_env._env
        java.setSearchOpponentBudget(budget)
        java.setOpponentAgent(opponent, 0)
        level = str(sorted((ROOT / "pol_env/Tribes/levels/phase2_pool_1v1/train").glob("*.csv"))[0].resolve())
        env._level_pool, env._level_pool_size = [level], 1  # same map every game (as the evaluator pins it)
        obs, info = env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        trace = []
        done = False
        while not done:
            ids = np.asarray(info["legal_global_ids_padded"]).reshape(-1)
            valid = np.flatnonzero(np.asarray(info["legal_action_valid_mask"], dtype=bool).reshape(-1))
            gid = int(ids[int(rng.choice(valid))])
            obs, _r, term, trunc, info = env.step(gid)
            done = term or trunc
            gs = java.getGameState()
            trace.append((gid, int(gs.getTick()), tuple(int(s) for s in java.getScores())))
        return trace, info, java

    def test_mcts_and_rhea_play_reproducibly(self):
        env = self.make_env()
        for opponent in ("mcts", "rhea"):
            with self.subTest(opponent=opponent):
                a, info, java = self.play(env, opponent, seed=11)
                self.assertTrue(java.isSearchOpponent())
                self.assertIn(info["combat_outcome"], ("win", "loss", "timeout"))
                self.assertEqual(java.getSearchForcedEndTurns(), 0)
                self.assertEqual(java.getSearchInfeasibleActions(), 0)
                cfg = json.loads(str(java.opponentConfigJson()))
                self.assertEqual(cfg["budget"], 200)
                self.assertFalse(cfg["full_information"])
                b, _, _ = self.play(env, opponent, seed=11)
                self.assertEqual(a, b)

    def test_simple_opponent_unchanged(self):
        env = self.make_env()
        java = env.tribes_env._env
        java.setOpponentAgent("simple", 0)
        env.reset(seed=3)
        self.assertFalse(java.isSearchOpponent())
        self.assertEqual(json.loads(str(java.opponentConfigJson()))["type"], "simple")

    def test_simple_agent_act_among_all_matches_act(self):
        env = self.make_env()
        env.reset(seed=5)
        jvm = env.tribes_env._gateway.jvm
        gs = env.tribes_env._env.getGameState()
        a, b = jvm.players.SimpleAgent(9), jvm.players.SimpleAgent(9)
        for _ in range(5):
            x = a.act(gs, None)
            y = b.actAmong(gs, gs.getAllAvailableActions())
            self.assertTrue(x.equals(y))


if __name__ == "__main__":
    unittest.main()
