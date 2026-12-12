"""T3 (batched-pipeline plan, M3): ragged scheduling gives the same per-slot learner rows as lockstep.

tools/batched/ragged_invariance.py: the same seeds on two shards, one collected with RaggedScheduler (3 rollouts,
each ending in a drain), one with lockstep rows, both sampling with GumbelSampler(CounterRng) keyed by
(slot, episode, decision) and batch-1 policy forwards (allfeat 1M). Every ragged row must equal the lockstep row
with the same slot and position (obs, privileged obs, CSR legal rows, action, logprob, value, reward, flags), and
ragged GAE must equal lockstep GAE for rows of games that ended inside both runs.

Needs engine_fast, JDK 11 on PATH, POLYVISION_RUN_JAVA_TESTS=1 and runs/init/allfeat_1m; the champion and league
configurations also need KEVINZ_CHAMPION_WEIGHTS.
"""
import os
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

RUN_JAVA = os.environ.get("POLYVISION_RUN_JAVA_TESTS") == "1"
INIT = REPO_ROOT / "runs" / "init" / "allfeat_1m" / "model_checkpoint_1000000.cleanrl_model"
CHAMPION = bool(os.environ.get("KEVINZ_CHAMPION_WEIGHTS"))


def _engine_ok():
    try:
        import engine_fast
        return int(getattr(engine_fast, "RULES", 0)) == 124
    except ImportError:
        return False


@unittest.skipUnless(RUN_JAVA and _engine_ok() and INIT.exists(),
                     "needs engine_fast, the JVM, POLYVISION_RUN_JAVA_TESTS=1 and the allfeat 1M checkpoint")
class SchedulerInvarianceT3Test(unittest.TestCase):
    def setUp(self):
        self._environ = dict(os.environ)
        self._cwd = os.getcwd()

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._environ)
        os.chdir(self._cwd)

    def _run(self, config, min_compared=400, min_gae=100, kernels=None, shards=1):
        from tools.batched import ragged_invariance as RI
        r = RI.run(config, n=6, rows=150, rollouts=3, verbose=False, kernels=kernels, shards=shards)
        self.assertIsNone(r["mismatch"], r)
        if kernels == "all=vec":
            # the observations really went through the vec pipeline (one call per tick), with no fallback
            reps = r["ragged_kernel_report"] if shards > 1 else [r["ragged_kernel_report"]]
            for rep in reps:
                self.assertTrue(rep and rep["vec"], r)
                slots = sum(v["slots"] for v in rep["fallback"].values())
                self.assertGreater(slots, 0, r)
                self.assertEqual(sum(v["fallback"] for v in rep["fallback"].values()), 0, r)
            self.assertGreater(r["ragged_stats"]["observe_calls"], 0, r)
        self.assertGreaterEqual(r["compared"], min_compared, r)
        self.assertGreaterEqual(r["gae_rows_checked"], min_gae, r)
        # the drain really cut rollouts with games in flight (otherwise ragged == lockstep trivially)
        self.assertGreater(r["ragged_stats"]["drain_ticks"], 0, r)
        return r

    def test_rush(self):
        self._run("rush")

    def test_rush_vec_kernels(self):
        self._run("rush", kernels="all=vec")

    def test_rush_vec_kernels_two_shards(self):
        self._run("rush", kernels="all=vec", shards=2)

    @unittest.skipUnless(CHAMPION, "needs KEVINZ_CHAMPION_WEIGHTS")
    def test_champion_vec_kernels_two_shards(self):
        self._run("champion", kernels="all=vec", shards=2)

    @unittest.skipUnless(CHAMPION, "needs KEVINZ_CHAMPION_WEIGHTS")
    def test_league_mix_vec_kernels_two_shards(self):
        self._run("league", min_gae=20, kernels="all=vec", shards=2)

    @unittest.skipUnless(CHAMPION, "needs KEVINZ_CHAMPION_WEIGHTS")
    def test_champion_sample(self):
        self._run("champion")

    @unittest.skipUnless(CHAMPION, "needs KEVINZ_CHAMPION_WEIGHTS")
    def test_league_mix(self):
        self._run("league", min_gae=20)


if __name__ == "__main__":
    unittest.main()
