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
# The JVM tests below play combat games on the polybots engine. These defaults used to be set at import time, which
# put every pytest session that collected this file (even with -k deselecting it) into combat mode and broke the
# Phase 1 tests. Set them for this module's tests only and restore the environment afterwards.
_MODULE_ENV_DEFAULTS = {"POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots"}
_SAVED_ENV = None


def setUpModule():
    global _SAVED_ENV
    _SAVED_ENV = dict(os.environ)
    for k, v in _MODULE_ENV_DEFAULTS.items():
        os.environ.setdefault(k, v)


def tearDownModule():
    if _SAVED_ENV is not None:
        os.environ.clear()
        os.environ.update(_SAVED_ENV)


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

    def test_all_vec_covers_every_encode_component(self):
        from pol_env.Tribes.py.batched import wiring as W
        r = W.resolve("all=vec")
        self.assertTrue(r.active)
        for c in W.ENCODE_COMPONENTS:
            self.assertEqual(r.choice[c], "vec", c)
        for c in ("reward", "rush", "champion", "snapshot", "unit_ids"):
            self.assertEqual(r.choice[c], "legacy", c)
            self.assertIn(c, r.downgraded)

    def test_default_is_inactive(self):
        from pol_env.Tribes.py.batched import wiring as W
        self.assertFalse(W.resolve(None).active)
        self.assertFalse(W.resolve("all=legacy").active)
        self.assertFalse(W.resolve("reward=vec").active)           # not an encode component: legacy
        self.assertTrue(W.resolve("legal_features=vec").active)
        self.assertTrue(W.resolve("pbx.units=vec").active)

    def test_registry_order_independent(self):
        """kernels/legacy.py before or after the vec modules: the same order-independent legacy kernels."""
        from pol_env.Tribes.py.batched import kernels as K
        from pol_env.Tribes.py.batched import wiring as W
        import importlib
        W.load_vec_kernels()
        L = importlib.import_module("pol_env.Tribes.py.batched.kernels.legacy")
        for c in W.ENCODE_COMPONENTS:
            self.assertEqual(type(K._REGISTRY[(c, "legacy")]()).__name__, "AutoLegacy", c)
        K._REGISTRY.clear()
        L.register_all()
        W.load_vec_kernels()
        for c in W.ENCODE_COMPONENTS:
            self.assertEqual(type(K._REGISTRY[(c, "legacy")]()).__name__, "AutoLegacy", c)
            self.assertTrue(K.registered(c, "vec"), c)

    def test_bank_mode(self):
        from pol_env.Tribes.py.batched import wiring as W
        ks = W.WiredKernelSet(W.resolve("all=vec").choice)
        self.assertTrue(any(ks.choice[f"pbx.{g}"] == "vec" for g in W.STATEFUL_GROUPS))
        ks2 = W.WiredKernelSet(W.resolve("all=vec,pbx.memory=legacy,pbx.territory=legacy,pbx.terrain=legacy,"
                                         "pbx.opponent=legacy").choice)
        self.assertFalse(any(ks2.choice[f"pbx.{g}"] == "vec" for g in W.STATEFUL_GROUPS))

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
        from pol_env.Tribes.py.batched import wiring as W
        self.assertEqual(set(k["vec"]), set(W.ENCODE_COMPONENTS))
        self.assertTrue(k["bank"]["mode"])
        self.assertGreater(k["bank"]["resets"], 0)
        observes = out["batched_stats"][0]["observes"]
        for name, v in k["fallback"].items():    # this pipeline's own counts (not the process-wide STATS)
            self.assertGreater(v["slots"], 0, name)
            self.assertLessEqual(v["slots"], observes, name)
            self.assertLessEqual(v["rate"], 0.001, name)

    def test_l3_rush_villages_all_vec(self):
        """Village rules on (only city_wall_mask off): the catalog's per-slot village gate sends the slots where the
        wrapper's forced village captures could apply to the legacy path; still bitwise, with some vec slots."""
        from tools.batched import vecenv_parity as V
        os.environ["POLYVISION_BATCHED_KERNELS"] = "all=vec"
        out = V.run("rush_villages", n=4, steps=int(os.environ.get("POLYVISION_WIRING_L3_STEPS", "40")),
                    verbose=False)
        self.assertIsNone(out["mismatch"], out["mismatch"])
        self.assertIsNone(out["rng_leak"])
        fb = out["batched_stats"][0]["kernels"]["fallback"]["catalog"]
        self.assertGreater(fb["slots"], 0)
        self.assertLess(fb["fallback"], fb["slots"], fb)

    def test_l3_random_full_comprehension_all_vec(self):
        """POLYVISION_POLYBOTS_MONUMENTS=1 and POLYVISION_POLYBOTS_DIPLOMACY_TECH=1 (CHANGELOG 155, 157): full 20-turn
        random games reach monument Build moves and the DIPLOMACY research (and take some); the vec catalog, base_obs
        and pbx tables follow the flags, bitwise, with zero fallbacks."""
        from tools.batched import vecenv_parity as V
        os.environ["POLYVISION_BATCHED_KERNELS"] = "all=vec"
        out = V.run("random_full", n=4, steps=int(os.environ.get("POLYVISION_WIRING_L3_FULL_STEPS", "1500")),
                    verbose=False)
        self.assertIsNone(out["mismatch"], out["mismatch"])
        self.assertIsNone(out["rng_leak"])
        for name in ("monument_builds", "diplomacy_research"):
            self.assertGreater(out[name]["offered"], 0, (name, out[name]))
            self.assertGreater(out[name]["chosen"], 0, (name, out[name]))
        for name, v in out["batched_stats"][0]["kernels"]["fallback"].items():
            self.assertEqual(v["fallback"], 0, name)

    def test_l3_league_lazy_translate(self):
        """League snapshot seats (PolicySeat) read only the legal rows' engine moves: with every encode component
        vec they skip translate (RowTranslation from the CSR), and L3 still holds bitwise."""
        from tools.batched import vecenv_parity as V
        os.environ["POLYVISION_BATCHED_KERNELS"] = "all=vec"
        out = V.run("league", n=4, steps=int(os.environ.get("POLYVISION_WIRING_L3_STEPS", "60")), verbose=False)
        self.assertIsNone(out["mismatch"], out["mismatch"])
        self.assertIsNone(out["rng_leak"])
        st = out["batched_stats"][0]
        p = st["kernels"]["pipeline"]
        self.assertGreater(out["kinds"].get("snapshot", 0), 0, f"no snapshot seat played: {out['kinds']}")
        self.assertLess(p["translations"], st["observes"])
        for name, v in st["kernels"]["fallback"].items():
            self.assertEqual(v["fallback"], 0, name)

    def _forced(self, mode, config="rush_padded", steps="30"):
        from pol_env.Tribes.py.batched import wiring as W
        from tools.batched import forced_fallback as F
        res = F.run(config, mode, steps=int(os.environ.get("POLYVISION_WIRING_L3_STEPS", steps)), n=4)
        self.assertIsNone(res["mismatch"], res["mismatch"])
        self.assertIsNone(res["rng_leak"])
        self.assertGreater(res["episodes"], 0)
        if config == "league":
            self.assertGreater((res["kinds"] or {}).get("snapshot", 0), 0, res["kinds"])
        self.assertEqual(set(res["fallback"]), set(W.ENCODE_COMPONENTS))
        for name, v in res["fallback"].items():
            self.assertGreater(v["fallback"], 0, name)
            if mode == "all":
                self.assertEqual(v["fallback"], v["slots"], name)
            else:
                self.assertLess(v["fallback"], v["slots"], name)

    def test_l3_forced_fallback_half(self):
        """Every vec kernel refuses every second slot: the wired legacy kernels (bank-aware) redo them, bitwise."""
        self._forced("half")

    def test_l3_forced_fallback_all(self):
        self._forced("all")

    def test_l3_forced_fallback_league_half(self):
        """League snapshot seats with lazy translate: a refused slot makes a legacy piece build SlotObs.tr on demand
        for a request that skipped translate; still bitwise."""
        self._forced("half", config="league", steps="60")


if __name__ == "__main__":
    unittest.main()
