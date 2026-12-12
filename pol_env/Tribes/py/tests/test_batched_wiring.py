"""Kernel wiring (docs/batched-pipeline/wiring.md): the slot machine with the vec kernels on.

No-JVM part: flag resolution and the oracle pins. JVM part (POLYVISION_RUN_JAVA_TESTS=1, JDK 11 on PATH): a short
L3 run (batched vec env vs AsyncVectorEnv of legacy envs, bitwise, rush opponent) with `all=vec`, requiring zero
fallbacks; the long gates are tools/batched/vecenv_parity.py --kernels all=vec, tools/batched/eval_slots.py
--kernels all=vec and tools/tests/test_train_equivalence_batched.py (the *_vec_kernels tests).
"""
import os
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
os.environ.setdefault("POLYVISION_COMBAT_MODE", "1")
os.environ.setdefault("POLYVISION_ENGINE", "polybots")

RUN_JAVA = os.environ.get("POLYVISION_RUN_JAVA_TESTS") == "1"


def _engine_ok():
    try:
        import engine_fast  # noqa: F401
        return True
    except Exception:
        return False


class ResolveTest(unittest.TestCase):
    """Leaves the kernel registry and the imported kernel modules as it found them (test_batched_spec clears the
    registry, and the kernel modules' tests expect their own import-time registration)."""

    def setUp(self):
        from pol_env.Tribes.py.batched import kernels as K
        self._reg = dict(K._REGISTRY)
        self._mods = {m for m in sys.modules if m.startswith("pol_env.Tribes.py.batched.kernels.")}

    def tearDown(self):
        from pol_env.Tribes.py.batched import kernels as K
        K._REGISTRY.clear()
        K._REGISTRY.update(self._reg)
        for m in [m for m in sys.modules if m.startswith("pol_env.Tribes.py.batched.kernels.")]:
            if m not in self._mods:
                del sys.modules[m]

    def test_all_vec_downgrades_missing_kernels(self):
        from pol_env.Tribes.py.batched import wiring as W
        r = W.resolve("all=vec")
        self.assertTrue(r.active)
        for c in ("catalog", "base_obs", "privileged", "pbx.units", "pbx.cities", "pbx.actions", "pbx.terrain",
                  "pbx.territory", "pbx.opponent"):
            self.assertEqual(r.choice[c], "vec", c)
        for c in ("legal_features", "pbx.threat", "pbx.memory", "reward", "rush", "champion", "snapshot"):
            self.assertEqual(r.choice[c], "legacy", c)
            self.assertIn(c, r.downgraded)

    def test_default_is_inactive(self):
        from pol_env.Tribes.py.batched import wiring as W
        self.assertFalse(W.resolve(None).active)
        self.assertFalse(W.resolve("all=legacy").active)
        self.assertFalse(W.resolve("legal_features=vec").active)   # nothing available: legacy
        self.assertTrue(W.resolve("pbx.units=vec").active)

    def test_bad_flag_raises(self):
        from pol_env.Tribes.py.batched import wiring as W
        with self.assertRaises(ValueError):
            W.resolve("nonsense=vec")

    def test_wired_kernelset_uses_wired_legacy(self):
        from pol_env.Tribes.py.batched import wiring as W
        ks = W.WiredKernelSet(W.resolve("all=vec").choice)
        self.assertIsInstance(ks._kernel("catalog", "legacy"), W.WiredCatalog)
        self.assertIsInstance(ks._kernel("pbx.memory", "legacy"), W.WiredPbx)
        self.assertEqual(ks.get("catalog").impl, "vec")

    def test_policy_seat_pin(self):
        from pol_env.Tribes.py.batched import wiring as W
        self.assertEqual(W.policy_seat_move_hash(), W.POLICY_SEAT_MOVE_SHA256,
                         "polybots_env.PolicySeat._move changed: re-derive wiring._move_gen and update the pin")


@unittest.skipUnless(RUN_JAVA and _engine_ok(), "needs engine_fast, the JVM and POLYVISION_RUN_JAVA_TESTS=1")
class WiredVecEnvParityTest(unittest.TestCase):
    def setUp(self):
        self._environ = dict(os.environ)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._environ)

    def test_l3_rush_all_vec(self):
        from tools.batched import vecenv_parity as V
        os.environ["POLYVISION_BATCHED_KERNELS"] = "all=vec"
        out = V.run("rush_padded", n=4, steps=int(os.environ.get("POLYVISION_WIRING_L3_STEPS", "30")), verbose=False)
        self.assertIsNone(out["mismatch"], out["mismatch"])
        self.assertIsNone(out["rng_leak"])
        self.assertGreater(out["episodes"], 0)
        k = out["batched_stats"][0]["kernels"]
        self.assertIn("pbx.units", k["vec"])
        for name, v in k["fallback"].items():
            self.assertGreater(v["slots"], 0, name)
            self.assertLessEqual(v["rate"], 0.001, name)


if __name__ == "__main__":
    unittest.main()
