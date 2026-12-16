"""M3 (batched-pipeline plan, E3): act-time / close-time classes of the combat reward terms.

Static (no JVM): the two tuples in kernels/reward_split.py are disjoint and cover every reward component the legacy
CombatReward can produce (outcome, early_win, every phi term, every event in COMBAT_EVENT_TERMS).

Live (POLYVISION_RUN_JAVA_TESTS=1): tools/batched/reward_term_classes.py records 1,800 learner reward calls from
slot games with every term switched on in a shadow reward, recomputes each with post / next_pre swapped, synthetic
post edits (a unit on the enemy capital, a giant) and the outcome flipped. Every observed component must be in the
class the perturbations give it, capital_hold must be close-time (E3), and the only components allowed to stay
unobserved are the five rare research / embassy events, which read the action alone. The "act + close == legacy
reward" check is a consistency check only: both halves are selected from the same legacy CombatReward.step call, so
it can fail only for an unclassified component or through float summation order; it does not validate the split.
"""
import os
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

RUN_JAVA = os.environ.get("POLYVISION_RUN_JAVA_TESTS") == "1"
# The only components allowed to stay unobserved: the five the recorded run (n=6, steps=300, seed 30700) never
# produces, all act-time by reading the code (they read the action alone). Every other term must be observed.
RARE = {"avoid_fishing", "avoid_whaling", "embassy", "riding_tech", "tech_order"}


def _engine_ok():
    try:
        import engine_fast
        return int(getattr(engine_fast, "RULES", 0)) == 124
    except ImportError:
        return False


class StaticClassesTest(unittest.TestCase):
    def setUp(self):
        self._environ = dict(os.environ)
        os.environ.update(POLYVISION_COMBAT_MODE="1", POLYVISION_ENGINE="polybots")

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._environ)

    def test_disjoint_and_complete(self):
        from pol_env.Tribes.py.batched.kernels import reward_split as RS
        from pol_env.Tribes.py.register_env import TribesGymWrapper as W

        act, close = set(RS.ACT_TERMS), set(RS.CLOSE_TERMS)
        self.assertFalse(act & close)
        events = set(W.COMBAT_EVENT_TERMS)
        phi = {"phi_" + k for k in ("city", "score", "kill", "unit", "unit_value", "giant", "tile", "road",
                                    "capital_proximity", "capital_proximity_late", "zone_of_control", "rider",
                                    "unit_types")}
        self.assertEqual(act | close, events | phi | {"outcome", "early_win"})
        self.assertIn("capital_hold", close)          # E3
        self.assertIn("hanging_population", act)      # reads (turn start, pre)


@unittest.skipUnless(RUN_JAVA and _engine_ok(), "needs engine_fast, the JVM and POLYVISION_RUN_JAVA_TESTS=1")
class LiveClassesTest(unittest.TestCase):
    def setUp(self):
        self._environ = dict(os.environ)
        self._cwd = os.getcwd()

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._environ)
        os.chdir(self._cwd)

    def test_perturbation_classes_agree(self):
        from tools.batched import reward_term_classes as RC

        r = RC.run(n=6, steps=300, verbose=False)
        self.assertGreaterEqual(r["calls"], 1500)
        self.assertEqual(r["disagree"], {}, r)
        self.assertEqual(r["unclassified"], [], r)
        self.assertEqual(r["sum_mismatch"], 0, r)
        self.assertEqual(r["classes"].get("capital_hold"), "close", r)
        self.assertTrue(set(r["unobserved"]) <= RARE, r["unobserved"])


if __name__ == "__main__":
    unittest.main()
