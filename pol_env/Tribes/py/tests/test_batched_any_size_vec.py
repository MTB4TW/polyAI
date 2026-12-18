"""veckernel: the batched vec kernels at any board side (POLYVISION_BATCHED_ANY_SIZE_VEC=1, opt-in).

No-JVM part:
- 11x11 bit-identity: the digest of every vec kernel's output on the committed golden traces
  (tools/batched/veckernel_digest.py) equals the digest recorded on the code before the change (commit 6272e6de);
- the per-side tables / layouts / slices at 11 are the very module constants, and at other sides equal a brute force;
- the generic-lane bitboards (bitboard.Boards) equal the two-lane module functions at 11 and a numpy brute force at
  8 / 14 / 16 / 30;
- the opt-in is off by default: an any-size wrapper of another side is not eligible without the flag.

JVM part (POLYVISION_RUN_JAVA_TESTS=1, the econ11 checkpoint for its interface, engine_fast): short lockstep runs of a
legacy shard against a vec shard of the same side (tools/batched/any_size_vec_parity.py) at 11, 14 and 16: every
observation, reward and info (legal ids, legal columns, privileged observation) equal bitwise, every slot on the vec
pipeline, no fallback. Dev map seeds 5001-5200 only; diagnostic.

    POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots nice -n 15 .venv/bin/python -m pytest \\
        pol_env/Tribes/py/tests/test_batched_any_size_vec.py
"""
import glob
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[4]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
BATCHED_ENV = {"POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots"}
RUN_JAVA = os.environ.get("POLYVISION_RUN_JAVA_TESTS") == "1"
SMOKE = REPO / "pol_env/Tribes/py/tests/data/batched/smoke"

# tools/batched/veckernel_digest.py on commit 6272e6de (before veckernel), this machine's numpy 2 / Accelerate.
# Regenerate on the pre-change commit if the golden traces or the numpy build change.
DIGEST_BEFORE = {
    "_legal_rows": 29509,
    "_states": 1322,
    "base_obs": "052e237354e710f01e8010453f7f8213cdfde1a9fa445c57742cabc24062ddf0",
    "catalog": "950ce2054ac150b0c543ab4088ae18e3c521c831040d3d927e4aad1449d7907c",
    "legal_features": "0dcf17610a4bbe7625a8181e424e9a572d97ed9ee1bfa39f316cde97c82de920",
    "pbx.actions": "4a6fd0a3a955ea0856031e451d790d53cb19de3869754e818480f16015f3e63c",
    "pbx.cities": "abda0a0146c513a9ea85184421a6a7f9da237cc37b8a2967403f0a90299776f2",
    "pbx.memory": "4fdcfdadef19bc5f08666f69ec8ace90d12f72a1e781447f752b82655ebd2045",
    "pbx.opponent": "539161bacadf1e82b3bbe2efeb1c47527496f44f8b7bc6d294dc484ae897dd5b",
    "pbx.terrain": "9c6d3d172d845c9801881e788b095aeb07b69c7dd25b63eecc47ed1fc98bf114",
    "pbx.territory": "e5b3476b47fee8769522b468c1dbcc210e36ac6c1a4b34938b1bd0396253b7b9",
    "pbx.threat": "4417efe02eb36bbe5b53d6e9cfc853793f026abd18bfb493d2f5dd3a1f70f3be",
    "pbx.units": "1cdb22c085dbaba397321306f8c8a27ecca0d8d540e8d9c2547d164ba174e2d9",
    "privileged": "63d586102bbe30abb2054da5b49e103de94c80f43484681efe8101109f540065",
    "tribe": "37087ee05aa359eae2ef0997eae2caae781516cdb4a7a242972bc1082c026fe4",
}


def _engine_ok():
    try:
        import engine_fast  # noqa: F401
        return True
    except Exception:
        return False


def _mods():
    with mock.patch.dict(os.environ, BATCHED_ENV):
        from pol_env.Tribes.py.batched import spec
        from pol_env.Tribes.py.batched.kernels import base_obs as B
        from pol_env.Tribes.py.batched.kernels import bitboard as bb
        from pol_env.Tribes.py.batched.kernels import tables as TB
    return spec, B, bb, TB


def _dilate_np(m: np.ndarray, side: int) -> np.ndarray:
    """Chebyshev-1 dilation of bool[..., side*side] (tile y*side+x), zero outside the board."""
    g = m.reshape(-1, side, side)
    p = np.zeros((g.shape[0], side + 2, side + 2), bool)
    p[:, 1:-1, 1:-1] = g
    out = np.zeros_like(g)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            out |= p[:, dy:dy + side, dx:dx + side]
    return out.reshape(m.shape)


class DigestTest(unittest.TestCase):
    @unittest.skipUnless(glob.glob(str(SMOKE / "*.npz")) and _engine_ok(), "needs the golden traces and engine_fast")
    def test_vec_kernels_bit_identical_at_11(self):
        """Every vec kernel at 11x11 on the golden traces: the same bytes as before veckernel."""
        from tools.batched.veckernel_digest import digest

        got = digest()
        self.assertEqual(got, DIGEST_BEFORE)


class SizeTablesTest(unittest.TestCase):
    def test_spec_slices_at_11_are_the_module_constants(self):
        spec, *_ = _mods()
        s = spec.Spec(11)
        self.assertEqual(s.blocks, spec.OBS_BLOCKS)
        self.assertEqual((s.pbx_obs, s.base_scalars, s.pbx_scalars, s.tribe_scalars),
                         (spec.PBX_OBS, spec.BASE_SCALARS, spec.PBX_SCALARS, spec.TRIBE_SCALARS))
        self.assertEqual(s.base_planes, slice(0, spec.PBX_OBS.start))
        for side in (8, 14, 16, 30):
            t = spec.Spec(side)
            self.assertEqual(t.pbx_obs.start, 59 * side * side)                   # 59 base planes first
            self.assertEqual(t.pbx_obs.stop - t.pbx_obs.start, (spec.PBX_OBS.stop - spec.PBX_OBS.start) // 121 * side * side)
            self.assertEqual(t.base_scalars.stop - t.base_scalars.start, 161)
            self.assertEqual(t.pbx_scalars.stop - t.pbx_scalars.start, 240)
            self.assertEqual(t.pbx_scalars.stop, t.obs_dim)
        self.assertEqual(spec.side_of(196), 14)
        with self.assertRaises(ValueError):
            spec.side_of(120)

    def test_tables_for_side(self):
        spec, B, bb, TB = _mods()
        t11 = TB.for_side(11)
        for name in ("TILE_X", "TILE_Y", "CHEB", "MANH", "MANH16", "MANH_PAD", "BOX1", "BOX2", "BOX12", "OBS_ORDER"):
            self.assertIs(getattr(t11, name), getattr(TB, name), name)
        for side in (8, 14, 16, 30):
            t = TB.for_side(side)
            n = side * side
            xs, ys = np.arange(n) % side, np.arange(n) // side
            a, b = np.random.default_rng(side).integers(0, n, (2, 200))
            np.testing.assert_array_equal(t.CHEB[a, b], np.maximum(abs(xs[a] - xs[b]), abs(ys[a] - ys[b])))
            np.testing.assert_array_equal(t.MANH[a, b], abs(xs[a] - xs[b]) + abs(ys[a] - ys[b]))
            self.assertEqual(int(t.MANH_PAD[n, 0]), 1000)
            mask = np.random.default_rng(side + 1).random((5, n)) < 0.2
            want = np.array([[np.sum(mask[i][(t.CHEB[k] <= 1)]) for k in range(n)] for i in range(5)])
            np.testing.assert_array_equal(TB.window_counts(mask, t.BOX1), want)
            np.testing.assert_array_equal(t.OBS_ORDER, spec.Spec(side).transpose)

    def test_base_obs_layout_11(self):
        spec, B, *_ = _mods()
        L = B.layout(11)
        self.assertEqual((L.PLANES_END, L.N_PLANES, L.SCAL, L.N_SCAL), (B.PLANES_END, B.N_PLANES, B.SCAL, B.N_SCAL))
        self.assertEqual((L.CH_TERRAIN, L.CH_UNIT, L.CH_TERR, L.CH_HOME, L.CH_ROAD, L.CH_BLD, L.CH_RES, L.CH_DIP,
                          L.CH_STATUS), (B.CH_TERRAIN, B.CH_UNIT, B.CH_TERR, B.CH_HOME, B.CH_ROAD, B.CH_BLD,
                                         B.CH_RES, B.CH_DIP, B.CH_STATUS))
        self.assertEqual((L.S_LEGACY, L.S_ECON, L.S_TECH, L.S_CITY, L.S_DIPLO, L.PEACE_TRIBE1),
                         (B.S_LEGACY, B.S_ECON, B.S_TECH, B.S_CITY, B.S_DIPLO, B._PEACE_TRIBE1))
        np.testing.assert_array_equal(B.base_columns(), B.base_columns(11))
        L14 = B.layout(14)
        self.assertEqual(L14.PLANES_END, 59 * 196)
        self.assertEqual(int(B.base_columns(14).sum()), 59 * 196 + 161)


class BitboardTest(unittest.TestCase):
    def test_boards_11_is_the_module(self):
        _spec, _B, bb, _TB = _mods()
        self.assertIs(bb.boards(11), bb)

    def test_generic_lanes_equal_two_lane_functions_at_11(self):
        """Boards(11) (the generic lane loop) gives the module's two-lane results bit for bit."""
        _spec, _B, bb, _TB = _mods()
        G = bb.Boards(11)
        rng = np.random.default_rng(11)
        m = rng.random((64, 121)) < 0.15
        a, b = bb.from_bool(m), G.from_bool(m)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(bb.to_bool(a), G.to_bool(b))
        for k in (1, 11, 13, 63):
            np.testing.assert_array_equal(bb.shl(a, k), G.shl(b, k))
            np.testing.assert_array_equal(bb.shr(a, k), G.shr(b, k))
        np.testing.assert_array_equal(bb.dil(a), G.dil(b))
        n = rng.integers(0, 4, 64)
        np.testing.assert_array_equal(bb.dil_n(a, n), G.dil_n(b, n))
        t = rng.integers(0, 121, 64)
        np.testing.assert_array_equal(bb.single(t), G.single(t))
        np.testing.assert_array_equal(bb.any_(a), G.any_(b))
        np.testing.assert_array_equal(bb.popcount(a), G.popcount(b))
        np.testing.assert_array_equal(bb.chebyshev_field(a), G.chebyshev_field(b))
        np.testing.assert_array_equal(bb.counts(a.reshape(8, 8, 2)), G.counts(b.reshape(8, 8, 2)))
        for name in ("BOARD", "NOT_X0", "NOT_XL", "ZERO"):
            np.testing.assert_array_equal(getattr(bb, name), getattr(G, name))

    def test_other_sides_match_brute_force(self):
        _spec, _B, bb, _TB = _mods()
        for side in (8, 14, 16, 30):
            G = bb.boards(side)
            n = side * side
            self.assertEqual(G.LANES, (n + 63) // 64)
            rng = np.random.default_rng(side)
            m = rng.random((32, n)) < 0.1
            x = G.from_bool(m)
            np.testing.assert_array_equal(G.to_bool(x), m)
            np.testing.assert_array_equal(G.to_bool(G.dil(x)), _dilate_np(m, side))
            two = _dilate_np(_dilate_np(m, side), side)
            np.testing.assert_array_equal(G.to_bool(G.dil_n(x, np.full(32, 2))), two)
            np.testing.assert_array_equal(G.popcount(x), m.sum(axis=1))
            t = rng.integers(0, n, 32)
            np.testing.assert_array_equal(G.to_bool(G.single(t)), np.eye(n, dtype=bool)[t])
            # Chebyshev distance to the nearest set tile, capped at the side
            xs, ys = np.arange(n) % side, np.arange(n) // side
            cheb = np.maximum(abs(xs[:, None] - xs[None, :]), abs(ys[:, None] - ys[None, :]))
            want = np.where(m[:, None, :], cheb[None], 10 ** 6).min(axis=2)
            want = np.where(m.any(axis=1)[:, None], np.minimum(want, side), side)
            np.testing.assert_array_equal(G.chebyshev_field(x), want)
            self.assertFalse(G.to_bool(G.dil(G.from_bool(np.ones((1, n), bool))))[:, n:].any())


class OptInTest(unittest.TestCase):
    def _wrapper(self, side, tribe=False):
        spec, *_ = _mods()
        return SimpleNamespace(_catalog=SimpleNamespace(width=side, height=side), POLYBOTS_EXTRA=True,
                               UNIT_STATUS=True, FOG_MEMORY=False, FULL_GAME=False, TRIBE_INPUTS=tribe,
                               observation_space=SimpleNamespace(shape=(spec.Spec(side).obs_dim_tribe(tribe),)),
                               ACTION_FEATURE_DIM=spec.LEGAL_FEAT_DIM, _max_legal_actions=spec.MAX_LEGAL)

    def test_flag_default_off(self):
        env = dict(BATCHED_ENV)
        with mock.patch.dict(os.environ, env):
            os.environ.pop("POLYVISION_BATCHED_ANY_SIZE_VEC", None)
            os.environ.pop("POLYVISION_N_PLAYERS", None)
            from pol_env.Tribes.py.batched import wiring as W
            self.assertFalse(W.any_size_vec_enabled())
            self.assertTrue(W.wrapper_eligible(self._wrapper(11)))
            self.assertTrue(W.wrapper_eligible(self._wrapper(11, tribe=True)))
            for side in (8, 14, 16, 30):
                self.assertFalse(W.wrapper_eligible(self._wrapper(side)), side)
            os.environ["POLYVISION_BATCHED_ANY_SIZE_VEC"] = "1"
            for side in (8, 14, 16, 30):
                self.assertTrue(W.wrapper_eligible(self._wrapper(side)), side)
                self.assertTrue(W.wrapper_eligible(self._wrapper(side, tribe=True)), side)
            bad = self._wrapper(14)
            bad.observation_space = SimpleNamespace(shape=(_mods()[0].OBS_DIM,))
            self.assertFalse(W.wrapper_eligible(bad))     # a 14x14 catalog with the 11x11 width: refused
            os.environ["POLYVISION_BATCHED_ANY_SIZE_VEC"] = "maybe"
            with self.assertRaises(ValueError):
                W.any_size_vec_enabled()

    def test_memory_bank_side(self):
        with mock.patch.dict(os.environ, BATCHED_ENV):
            from pol_env.Tribes.py.batched.kernels.pbx import memory_bank as MB
        bank = MB.MemoryBank(2, roles=1, side=14)
        self.assertEqual(bank.m_seen_turn.shape, (1, 2, 196))
        self.assertEqual(MB.MemoryBank(2).m_seen_turn.shape, (2, 2, 121))      # default: roles 2, side 11
        with self.assertRaises(ValueError):
            bank.observe_inputs(SimpleNamespace(side=11, ok=np.ones(1, bool)), np.zeros(1, np.int64),
                                np.zeros(1, np.int64), object())


ECON11 = os.environ.get(
    "ECON11_CHECKPOINT",
    "/Users/kevinlai/repos/polyAI-wt-f3/runs/play/lev_econ11_5002k/model_checkpoint_5002649.cleanrl_model")
REAL_OK = RUN_JAVA and _engine_ok() and os.path.isfile(ECON11) and os.path.isfile(ECON11 + ".action_interface.json")


@unittest.skipUnless(REAL_OK, "needs POLYVISION_RUN_JAVA_TESTS=1, the JVM, engine_fast and the econ11 checkpoint")
class LockstepParityTest(unittest.TestCase):
    """A legacy shard and a vec shard of the same side, the same seeds and actions: bitwise equal (diagnostic)."""

    def setUp(self):
        self._env = dict(os.environ)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._env)

    def _run(self, size, steps=60, slots=4, seed=5001):
        from tools.batched import any_size_vec_parity as P

        r = P.run(size=size, n=slots, steps=steps, seed=seed, verbose=False)
        self.assertIsNone(r["mismatch"], r)
        self.assertEqual(r["steps"], steps)
        cov = r["coverage"]
        self.assertEqual(cov["observer_on"], slots, cov)
        fb = cov["fallback"]
        self.assertEqual(set(fb), {"catalog", "base_obs", "legal_features", "privileged",
                                   *(f"pbx.{g}" for g in ("units", "cities", "territory", "terrain", "threat",
                                                          "memory", "opponent", "actions"))})
        for comp, s in fb.items():
            self.assertGreater(s["slots"], 0, comp)
            self.assertLessEqual(s["rate"], 0.001, (comp, s))
        return r

    def test_11(self):
        self._run(11)

    def test_14(self):
        self._run(14, seed=5021)

    def test_16(self):
        self._run(16, seed=5041)


if __name__ == "__main__":
    unittest.main()
