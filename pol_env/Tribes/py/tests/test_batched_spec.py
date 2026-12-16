"""The batched pipeline's frozen interface constants (pol_env/Tribes/py/batched/spec.py) and kernel contract.

- Always: the observation blocks tile [0, 22423) and agree with environment_contract.observation_layout; the 161
  legal columns are the wrapper's 47 + 4 attack-outcome names + polybots_extra's 110; INTERFACE_KEYS equals
  anchor_kl's; the engine outputs equal make_batch's; TRANSPOSE is the [x][y] <-> y*11+x permutation; the kernel
  flag parser and the legacy fallback of the dispatcher; the package refuses to import outside combat on polybots.
- When the checkpoints are present: the interface strings equal the allfeat 1M and coach s11 sidecars.
- When engine_fast is installed: the engine pin equals the installed build, and TRANSPOSE matches arena_bot.planes.

    .venv/bin/python -m unittest -v pol_env.Tribes.py.tests.test_batched_spec
"""

import importlib
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
BATCHED_ENV = {"POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots"}
ALLFEAT_SIDECAR = REPO_ROOT / "runs/init/allfeat_1m/model_checkpoint_1000000.cleanrl_model.action_interface.json"
# the coach-v1 s11 1.5M sidecar: POLYVISION_BATCHED_S11_SIDECAR, else the polyAI-coach checkout next to this
# repository (read-only; the test skips when neither sidecar is present)
S11_SIDECAR = Path(os.environ.get(
    "POLYVISION_BATCHED_S11_SIDECAR",
    REPO_ROOT.parent / ("polyAI-coach/runs/modal/devin_coach_v1_modal_s11/"
                        "PolybotsCombat-v0__devin_coach_v1_modal_s11__11__1796389101/"
                        "model_checkpoint_1500000.cleanrl_model.action_interface.json")))


def import_batched(name: str):
    """Import pol_env.Tribes.py.batched.<name> with the combat-on-polybots switches set for the import only."""
    with mock.patch.dict(os.environ, BATCHED_ENV):
        return importlib.import_module(f"pol_env.Tribes.py.batched.{name}")


def engine_fast_or_none():
    try:
        import engine_fast
        engine_fast.Batch(games=1, size=11)
    except (ImportError, ValueError, OSError):
        return None
    return engine_fast


class SpecTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = import_batched("spec")

    def test_blocks_tile_the_observation(self):
        s = self.spec
        blocks = sorted(s.OBS_BLOCKS.values(), key=lambda sl: sl.start)
        self.assertEqual(blocks[0].start, 0)
        for a, b in zip(blocks, blocks[1:]):
            self.assertEqual(a.stop, b.start)
        self.assertEqual(blocks[-1].stop, s.OBS_DIM)
        self.assertEqual(sum(sl.stop - sl.start for sl in blocks), 22423)
        self.assertEqual(s.OBS_BLOCKS["pbx_planes"], s.PBX_OBS)
        self.assertEqual(s.OBS_BLOCKS["pbx_scalars"], s.PBX_SCALARS)
        self.assertEqual(s.BASE_SCALARS, slice(s.OBS_BLOCKS["legacy_scalars"].start,
                                               s.OBS_BLOCKS["diplomacy_scalars"].stop))

    def test_blocks_match_environment_contract(self):
        from pol_env.Tribes.py import environment_contract as ec

        lay = ec.observation_layout(11, 11, "polytopia_2_15", False, True, True)
        self.assertEqual(lay.expected_obs_dim, self.spec.OBS_DIM)
        self.assertEqual(self.spec.OBS_BLOCKS["unit_status"], slice(lay.unit_status_start, lay.unit_status_end))

    def test_legal_columns(self):
        from pol_env.Tribes.py import polybots_extra
        from pol_env.Tribes.py.environment_contract import UNIT_STATUS_ACTION_FEATURES
        from pol_env.Tribes.py.register_env import TribesGymWrapper

        s = self.spec
        self.assertEqual(len(s.LEGAL_COLS), 161)
        self.assertEqual(s.LEGAL_COLS, tuple(TribesGymWrapper.LEGAL_ACTION_FEATURE_NAMES)
                         + tuple(UNIT_STATUS_ACTION_FEATURES) + tuple(f"pbx.{n}" for n in polybots_extra.legal_names()))
        self.assertEqual((s.LEGAL_BASE.stop, s.LEGAL_ATTACK.stop, s.LEGAL_PBX.stop), (47, 51, 161))
        self.assertEqual(s.decode_legal_col(8), "is_immediate_backtrack")
        with self.assertRaises(IndexError):
            s.decode_legal_col(161)

    def test_interface_keys_match_anchor_kl(self):
        from py_rl.cleanrl.cleanrl.anchor_kl import INTERFACE_KEYS

        self.assertEqual(tuple(INTERFACE_KEYS), self.spec.INTERFACE_KEYS)
        self.assertEqual(set(self.spec.EXPECTED_INTERFACE), set(INTERFACE_KEYS))

    def test_engine_outputs_match_make_batch(self):
        from pol_env.Tribes.py import polybots_env as pe

        seen = {}

        class FakeEF:
            @staticmethod
            def Batch(**kw):
                seen.update(kw)

        pe.make_batch(FakeEF, 11)
        self.assertEqual(tuple(seen["outputs"]), self.spec.ENGINE_OUTPUTS)
        self.assertFalse({"defence", "max_health"} & set(self.spec.ENGINE_OUTPUTS))

    def test_transpose(self):
        t = self.spec.TRANSPOSE
        self.assertEqual(t.dtype, np.int64)
        self.assertTrue(np.array_equal(t[t], np.arange(121)))  # its own inverse
        for x in range(11):
            for y in range(11):
                self.assertEqual(t[x * 11 + y], y * 11 + x)

    def test_decode_obs_index(self):
        s = self.spec
        self.assertEqual(s.decode_obs_index(0), ("terrain", 0, 0, 0))
        self.assertEqual(s.decode_obs_index(121 + 121 + 13), ("unit_types", 1, 1, 2))
        self.assertEqual(s.decode_obs_index(22183), ("pbx_scalars", 0, -1, -1))
        self.assertIn("pbx_planes.units.", s.describe_obs_index(7139))
        with self.assertRaises(IndexError):
            s.decode_obs_index(22423)

    def test_assert_interface_on_sidecars(self):
        found = 0
        for path in (ALLFEAT_SIDECAR, S11_SIDECAR):
            if not path.exists():
                continue
            found += 1
            meta = json.loads(path.read_text())
            self.spec.assert_interface(meta)
            bad = dict(meta, legal_action_feature_dim=160)
            with self.assertRaises(ValueError):
                self.spec.assert_interface(bad)
        if not found:
            self.skipTest("neither the allfeat 1M nor the s11 sidecar is present")

    def test_engine_pin(self):
        ef = engine_fast_or_none()
        if ef is None:
            self.skipTest("engine_fast not installed")
        pin = self.spec.engine_pin()
        self.assertEqual(pin["rules_sha256"], self.spec.RULES_SHA256)
        self.assertEqual(pin["engine_fast_version"], self.spec.ENGINE_FAST_VERSION)
        self.spec.check_engine_pin(pin)
        with self.assertRaises(RuntimeError):
            self.spec.check_engine_pin(dict(pin, rules_sha256="0" * 64))

    def test_transpose_matches_arena_planes(self):
        ef = engine_fast_or_none()
        if ef is None:
            self.skipTest("engine_fast not installed")
        from pol_env.Tribes.py import polybots_env as pe
        from tools import arena_bot as ab

        batch = pe.make_batch(ef, 11)
        game = pe.EngineGame(batch, ef)
        game.reset(30990, [10, 7], 1, pe.MODE_MIGHT, 3000)
        turn = game.turn()
        p = ab.planes(turn)
        names = list(ef.TILE_PLANES)
        for name in ("explored", "terrain", "unit_kind", "owner"):
            obs_order = np.asarray(turn.tiles)[names.index(name)][self.spec.TRANSPOSE].reshape(11, 11)
            self.assertTrue(np.array_equal(obs_order, np.asarray(p[name])), name)


class KernelContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.K = import_batched("kernels")

    def setUp(self):
        # the registry is process-wide: restore what other test files registered (vec modules register on import
        # only, so a cleared registry would break every later dispatch test in the same pytest process)
        self._saved_registry = dict(self.K._REGISTRY)
        self._saved_stats = {k: dict(v) for k, v in self.K.STATS.items()}
        self.K.reset_stats()
        self.K._REGISTRY.clear()

    def tearDown(self):
        self.K._REGISTRY.clear()
        self.K._REGISTRY.update(self._saved_registry)
        self.K.STATS.clear()
        for k, v in self._saved_stats.items():
            self.K.STATS[k].update(v)

    def test_flags(self):
        K = self.K
        self.assertEqual(set(K.parse_flag(None).values()), {"legacy"})
        c = K.parse_flag("all=legacy,pbx=vec,pbx.threat=legacy,catalog=vec")
        self.assertEqual(c["catalog"], "vec")
        self.assertEqual(c["pbx.units"], "vec")
        self.assertEqual(c["pbx.threat"], "legacy")
        self.assertEqual(c["base_obs"], "legacy")
        for bad in ("nope=vec", "catalog=fast", "catalog"):
            with self.assertRaises(ValueError):
                K.parse_flag(bad)
        ks = K.KernelSet.from_flag("base_obs=vec")
        self.assertIn("base_obs=vec", ks.flag())
        self.assertEqual(K.KernelSet.from_flag().flag().count("=legacy"), len(K.COMPONENTS))

    def test_dispatcher_falls_back_per_slot(self):
        K = self.K

        class Legacy:
            name, impl = "base_obs", "legacy"

            def __call__(self, ctx, sel, out):
                out.obs[out.rows(sel), 0] = 1.0
                return np.ones(len(sel), bool)

        class Vec:
            name, impl = "base_obs", "vec"

            def __call__(self, ctx, sel, out):
                out.obs[out.rows(sel), 0] = 2.0
                return sel % 2 == 0  # odd slots are not handled

        K.register("base_obs", "legacy", Legacy)
        K.register("base_obs", "vec", Vec)
        self.assertIsInstance(Vec(), K.Kernel)
        sel = np.array([3, 4, 7, 8])
        out = K.KernelOut.for_selection(16, sel, obs=np.zeros((4, 3), np.float32))
        ok = K.KernelSet.from_flag("base_obs=vec").run("base_obs", K.TickContext(tick=None), sel, out)
        self.assertTrue(ok.all())
        self.assertEqual(out.obs[:, 0].tolist(), [1.0, 2.0, 1.0, 2.0])
        self.assertEqual(K.STATS["base_obs"], {"calls": 1, "slots": 4, "fallback": 2})
        self.assertEqual(K.fallback_rate("base_obs"), 0.5)

    def test_legacy_failure_raises(self):
        K = self.K

        class Bad:
            name, impl = "catalog", "legacy"

            def __call__(self, ctx, sel, out):
                return np.zeros(len(sel), bool)

        K.register("catalog", "legacy", Bad)
        sel = np.array([0])
        with self.assertRaises(RuntimeError):
            K.KernelSet.from_flag().run("catalog", K.TickContext(tick=None), sel, K.KernelOut.for_selection(1, sel))

    def test_legal_csr_checks_lengths(self):
        K = self.K
        K.LegalCSR(np.array([0, 2, 3]), np.zeros(3, np.int32), np.zeros(3, np.int16), np.zeros(3, np.int32),
                   np.ones(2, bool))
        with self.assertRaises(ValueError):
            K.LegalCSR(np.array([0, 2, 3]), np.zeros(2, np.int32), np.zeros(3, np.int16), np.zeros(3, np.int32),
                       np.ones(2, bool))


class ImportGuardTest(unittest.TestCase):
    def test_refuses_outside_combat_on_polybots(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("POLYVISION_")}
        code = "import pol_env.Tribes.py.batched"
        r = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, env=env, capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("ImportError", r.stderr)
        r = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, env=dict(env, **BATCHED_ENV),
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
