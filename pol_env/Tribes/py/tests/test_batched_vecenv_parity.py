"""L3 (batched-pipeline plan, M2): BatchedPolybotsVecEnv (lockstep, N=8) equals AsyncVectorEnv over legacy envs.

Same seeds, same actions every step; obs, reward, terminated, truncated and the whole batched info dict (compact or
padded legal rows, final_obs / final_info with end-of-game infos, privileged obs or its shared-memory rows) must be
equal, except the wall-clock episode.t. Three configurations (tools/batched/vecenv_parity.py): the coach league
mix (rush, champion, allfeat 1M snapshot, both seats), champion:sample with privileged obs through shared memory,
and rush with padded legal tensors. Also checks the `batched` backend is registered with the vector-env factory.

Needs engine_fast, JDK 11 on PATH, POLYVISION_RUN_JAVA_TESTS=1 and KEVINZ_CHAMPION_WEIGHTS (champion configs).
Starts 8 legacy env workers (one JVM each) per configuration.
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


class BackendRegistrationTest(unittest.TestCase):
    def test_batched_backend_is_registered(self):
        from py_rl.cleanrl.cleanrl import vector_env_factory as vf
        self.assertIn("batched", vf.available_backends())
        self.assertEqual(vf.DEFAULT_BACKEND, "async")


@unittest.skipUnless(RUN_JAVA and _engine_ok(), "needs engine_fast, the JVM and POLYVISION_RUN_JAVA_TESTS=1")
class VecEnvParityL3Test(unittest.TestCase):
    def setUp(self):
        self._environ = dict(os.environ)
        self._cwd = os.getcwd()
        os.environ.update(POLYVISION_COMBAT_MODE="1", POLYVISION_ENGINE="polybots")

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._environ)
        os.chdir(self._cwd)

    def _run(self, config, min_episodes=10):
        from tools.batched import vecenv_parity as V
        r = V.run(config, n=8, steps=STEPS, verbose=False)
        self.assertIsNone(r["mismatch"], r)
        self.assertEqual(r["steps"], STEPS)
        self.assertGreaterEqual(r["episodes"], min_episodes, r)
        return r

    @unittest.skipUnless(os.environ.get("KEVINZ_CHAMPION_WEIGHTS"), "champion weights not set")
    def test_league_mix(self):
        r = self._run("league", min_episodes=5)
        self.assertGreater(len(r["kinds"]), 1, r)

    @unittest.skipUnless(os.environ.get("KEVINZ_CHAMPION_WEIGHTS"), "champion weights not set")
    def test_champion_sample_shared_memory_rows(self):
        r = self._run("champion_shm")
        self.assertEqual(set(r["seats"]), {1, 2}, r)

    def test_rush_padded_legal(self):
        r = self._run("rush_padded")
        self.assertEqual(set(r["seats"]), {1, 2}, r)


if __name__ == "__main__":
    unittest.main()
