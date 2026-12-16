"""Shards (batched-pipeline plan, M2): shards.ShardedVecEnv (2 shard processes x 4 slots, obs through one
shared-memory block) equals AsyncVectorEnv over 8 legacy envs, step by step (the L3 harness,
tools/batched/vecenv_parity.py, with the batched side sharded). Same seeds and actions; obs, rewards, flags and
the whole info dict must be equal.

Needs engine_fast, JDK 11 on PATH and POLYVISION_RUN_JAVA_TESTS=1 (and KEVINZ_CHAMPION_WEIGHTS for the league mix).
"""
import os
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

RUN_JAVA = os.environ.get("POLYVISION_RUN_JAVA_TESTS") == "1"
STEPS = int(os.environ.get("POLYVISION_BATCHED_L3_STEPS", "150"))


def _engine_ok():
    try:
        import engine_fast
        return int(getattr(engine_fast, "RULES", 0)) == 124
    except ImportError:
        return False


@unittest.skipUnless(RUN_JAVA and _engine_ok(), "needs engine_fast, the JVM and POLYVISION_RUN_JAVA_TESTS=1")
class ShardedVecEnvParityTest(unittest.TestCase):
    def setUp(self):
        self._environ = dict(os.environ)
        self._cwd = os.getcwd()
        os.environ.update(POLYVISION_COMBAT_MODE="1", POLYVISION_ENGINE="polybots")

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._environ)
        os.chdir(self._cwd)

    def _run(self, config, min_episodes):
        from tools.batched import vecenv_parity as V
        r = V.run(config, n=8, steps=STEPS, verbose=False, shards=2)
        self.assertIsNone(r["mismatch"], r)
        self.assertEqual(r["steps"], STEPS)
        self.assertGreaterEqual(r["episodes"], min_episodes, r)
        self.assertEqual(len(r["batched_stats"]), 2, r)
        return r

    def test_rush_padded_two_shards(self):
        r = self._run("rush_padded", 10)
        self.assertEqual(set(r["seats"]), {1, 2}, r)

    @unittest.skipUnless(os.environ.get("KEVINZ_CHAMPION_WEIGHTS"), "champion weights not set")
    def test_league_mix_two_shards(self):
        r = self._run("league", 5)
        self.assertGreater(len(r["kinds"]), 1, r)


if __name__ == "__main__":
    unittest.main()
