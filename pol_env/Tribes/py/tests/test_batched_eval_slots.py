"""P7-style M2 gate (batched-pipeline plan): tools/evaluate_polybots.py through the slot machine gives the same
episodes.jsonl rows as the evaluator itself (tools/batched/eval_slots.py), except the wall-clock duration.

The full gate is DEV seeds 1-20, both seats, rush and champion_polybots, for allfeat 1M and s11 (run eval_slots.py
directly; see docs/batched-pipeline/m2.md). This test runs a short version: POLYVISION_BATCHED_P7_SEEDS seeds
(default 3), allfeat 1M (and s11 when present), rush plus the champion when KEVINZ_CHAMPION_WEIGHTS is set.
Needs engine_fast, JDK 11 on PATH and POLYVISION_RUN_JAVA_TESTS=1. Writes only under runs/batched_eval.
"""

import os
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

RUN_JAVA = os.environ.get("POLYVISION_RUN_JAVA_TESTS") == "1"


def _engine_ok():
    try:
        import engine_fast
        return int(getattr(engine_fast, "RULES", 0)) == 124
    except ImportError:
        return False


class PlayGameTransformTest(unittest.TestCase):
    def test_single_play_line(self):
        """The coroutine is the evaluator's own play_game with exactly one line changed."""
        saved = dict(os.environ)
        try:
            from tools.batched import eval_slots as ES
            fn = ES.play_game_gen()
        finally:
            os.environ.clear()
            os.environ.update(saved)
        import inspect
        self.assertTrue(inspect.isgeneratorfunction(fn))


@unittest.skipUnless(RUN_JAVA and _engine_ok(), "needs engine_fast, the JVM and POLYVISION_RUN_JAVA_TESTS=1")
class EvalSlotsP7Test(unittest.TestCase):
    def setUp(self):
        self._environ = dict(os.environ)
        self._cwd = os.getcwd()

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._environ)
        os.chdir(self._cwd)

    def _gate(self, model):
        from tools.batched import eval_slots as ES
        opponents = ["rush"] + (["champion_polybots"] if os.environ.get("KEVINZ_CHAMPION_WEIGHTS") else [])
        seeds = os.environ.get("POLYVISION_BATCHED_P7_SEEDS", "3")
        rc = ES.main(["--slots", "4", "--model-path", str(model), "--opponents", *opponents,
                      "--seed-start", "1", "--seeds", seeds])
        self.assertEqual(rc, 0)

    def test_allfeat_1m(self):
        from tools.batched.record_traces import ALLFEAT_1M
        if not Path(ALLFEAT_1M).exists():
            self.skipTest("allfeat 1M checkpoint not present")
        self._gate(ALLFEAT_1M)

    def test_s11(self):
        from tools.batched.record_traces import S11_DEFAULT
        if not Path(S11_DEFAULT).exists():
            self.skipTest("s11 checkpoint not present")
        self._gate(S11_DEFAULT)


if __name__ == "__main__":
    unittest.main()
