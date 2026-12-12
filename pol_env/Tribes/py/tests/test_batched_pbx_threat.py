"""M5f gates of the `pbx.threat` vec kernel (batched-pipeline plan, section 4 M5; docs/batched-pipeline/m5f-threat.md).

First the per-unit flood fill: `kernels/pbx/threat.reach` (uint64[g, U, 2] bitboards) equals the legacy
`Board.reach` stand and cover masks of every unit of both sides. Then the group's planes, scalars and legal columns,
np.array_equal and bitwise (signed zeros included) against the legacy polybots_extra/threat.py: every attach point of
the committed golden traces, a live fuzz (random / rush / champion seats, both seats, data seeds >= 30000), batch
hygiene (1 slot of G=1024 == G=1, permutation, subset, 0 / 1 / 512 legal rows, ten cities, no capital), synthetic
boards (peace, truce, dense units of every kind, terrain, techs), the BLAS residue model of features 13 / 14, finite
outputs without warnings, a fallback rate <= 0.1%, and the legacy fallback path. Skipped without engine_fast
(rules 124).

    POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots .venv/bin/python -m pytest \\
        pol_env/Tribes/py/tests/test_batched_pbx_threat.py
"""

import importlib
import os
import unittest
import warnings
from unittest import mock

import numpy as np

BATCHED_ENV = {"POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots"}
FALLBACK_CEILING = 0.001


def _harness():
    try:
        import engine_fast
        engine_fast.Batch(games=1, size=11)
        if int(getattr(engine_fast, "RULES", 0)) != 124:
            return None
    except (ImportError, ValueError, OSError):
        return None
    with mock.patch.dict(os.environ, BATCHED_ENV):
        importlib.import_module("pol_env.Tribes.py.batched.kernels")
        return importlib.import_module("tools.batched.pbx_threat_check")


C = _harness()


@unittest.skipIf(C is None, "engine_fast (rules 124) is not installed")
class PbxThreatKernelTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.K, cls.V, cls.H = C._imports()
        cls._samples = None

    def samples(self):
        if PbxThreatKernelTest._samples is None:
            f = C.fuzz(1200, seed0=34500, G=48, reach_every=0, collect=80)
            PbxThreatKernelTest._samples = f["samples"]
        return PbxThreatKernelTest._samples

    def _ok(self, res, min_decisions=1):
        t = res["groups"][C.GROUP]
        self.assertTrue(res["ok"], str({k: v for k, v in res.items() if k != "samples"})[:4000])
        self.assertGreaterEqual(t["decisions"], min_decisions)
        self.assertEqual(t["nonfinite"], 0)
        self.assertEqual(t["bitwise_only"], 0)      # signed zeros match too
        if t.get("slots"):
            self.assertLessEqual(t["fallback"] / t["slots"], FALLBACK_CEILING)
        return t

    def test_registered(self):
        ks = self.K.KernelSet.from_flag("pbx.threat=vec")
        self.assertEqual(ks.get("pbx.threat").impl, "vec")
        self.assertEqual(self.K.KernelSet.from_flag("all=legacy").choice["pbx.threat"], "legacy")
        self.assertTrue(self.K.registered("pbx.threat", "legacy"))

    def test_bitboard_matches_legacy_geometry(self):
        from pol_env.Tribes.py.batched.kernels import bitboard as bb
        from pol_env.Tribes.py.polybots_extra import threat as TH

        g = TH.Geometry(11)
        rng = np.random.default_rng(30000)
        masks = rng.random((400, 121)) < rng.random((400, 1))
        b = bb.from_bool(masks)
        self.assertTrue(np.array_equal(bb.to_bool(b), masks))
        self.assertTrue(np.array_equal(bb.popcount(b), masks.sum(axis=1)))
        d1, d3 = bb.dil(b), bb.dil_n(b, np.full(400, 3))
        for i in range(400):
            m = sum(1 << g.bit(int(t)) for t in np.flatnonzero(masks[i]))
            for got, n in ((d1[i], 1), (d3[i], 3)):
                want = m
                for _ in range(n):
                    want = g.dil(want)
                tiles = np.zeros(121, bool)
                for bit in TH._bits(want):
                    tiles[g.tile(bit)] = True
                self.assertTrue(np.array_equal(bb.to_bool(got), tiles))
        dist = bb.chebyshev_field(bb.from_bool(masks[:50]))
        cheb = np.maximum(np.abs(np.arange(121)[:, None] % 11 - np.arange(121)[None] % 11),
                          np.abs(np.arange(121)[:, None] // 11 - np.arange(121)[None] // 11))
        for i in range(50):
            want = np.where(masks[i][:, None], cheb, 11).min(axis=0) if masks[i].any() else np.full(121, 11)
            self.assertTrue(np.array_equal(dist[i], want))

    def test_reach_masks_and_exposed_units_golden(self):
        res = C.golden([str(C.SMOKE)], check_live=False, reach=True)
        self.assertGreater(res["reach_units"], 1000)
        self.assertGreater(res["exposed_units"]["lethal_not_exempt"], 100)
        self._ok(res, min_decisions=700)

    def test_attack_damage_matches_unit_safety(self):
        from pol_env.Tribes.py.batched.kernels import unit_safety as VU
        from tools import unit_safety as US

        rng = np.random.default_rng(30002)
        kinds = np.array(list(range(0, 50)) + [300, -1])
        n = 4000
        args = (rng.choice(kinds, n), rng.integers(-2, 45, n), rng.integers(-1, 45, n), rng.choice(kinds, n),
                rng.integers(-2, 45, n), rng.integers(-1, 45, n), rng.choice([0, 10, 15, 40, -5], n))
        got = VU.attack_damage(*args)
        want = [US.attack_damage(*(int(a[i]) for a in args)) for i in range(n)]
        self.assertEqual(got.tolist(), want)

    def test_golden_traces(self):
        dirs = [str(C.SMOKE)] + [d for d in os.environ.get("POLYVISION_BATCHED_TRACES", "").split(",") if d]
        res = C.golden(dirs, reach=False)
        t = self._ok(res, min_decisions=700)
        self.assertEqual(t["fallback"], 0)

    def test_fuzz_live(self):
        n = int(os.environ.get("POLYVISION_PBX_FUZZ_DECISIONS", "1536"))
        res = C.fuzz(n, seed0=int(os.environ.get("POLYVISION_PBX_FUZZ_SEED", "33500")), G=48, reach_every=3)
        self._ok(res, min_decisions=n)
        self.assertTrue(res["reach"]["ok"], res["reach"]["first"][:3])
        self.assertGreater(res["reach"]["exposed_units"], 0)
        self.assertGreater(res["reach"]["units"], 0)
        self.assertGreater(res["seat_decisions"][1], 0)
        self.assertGreater(res["seat_decisions"][2], 0)

    def test_batch_hygiene(self):
        res = self.H.hygiene(self.samples(), groups=(C.GROUP,), G_big=1024)
        self._ok(res, min_decisions=60)
        self.assertGreater(res["zero_enemy_samples"], 0)

    def test_synthetic_boards(self):
        res = C.synthetic(self.samples(), per_mode=60, seed=30001)
        self._ok(res, min_decisions=300)
        self.assertGreater(res["cover"]["peace"], 0)
        self.assertGreater(res["cover"]["blocked"], 0)
        self.assertGreater(res["cover"]["walls"], 0)
        self.assertGreater(res["exposed_units"]["lethal_not_exempt"], 50)

    def test_blas_residue_model(self):
        res = C.blas_model(max_n=int(os.environ.get("POLYVISION_THREAT_BLAS_N", "64")), extra=(127, 128, 512, 513))
        self.assertTrue(res["ok"], res["bad"])

    def test_finite_without_warnings(self):
        states = [s for s, _ in self.samples()]
        tick = self.H.make_tick(states)
        sel = np.arange(len(states))
        rows = np.concatenate([s.rows for s in states])
        pos = np.repeat(sel, [len(s.rows) for s in states])
        self.V._residue_pattern(1)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            planes, scalars, legal, ok = self.V.compute_batch(tick, sel, rows=rows, rows_pos=pos)
        self.assertTrue(ok.all())
        for a in (planes, scalars, legal):
            self.assertTrue(np.isfinite(a).all())
            self.assertEqual(a.dtype, np.float32)

    def test_writes_only_its_slices(self):
        from pol_env.Tribes.py import polybots_env as pe
        from pol_env.Tribes.py.batched.kernels.pbx import m5e_common as M

        states = [s for s, _ in self.samples()][:20]
        G = len(states) + 3
        states = states + states[:3]
        tick = self.H.make_tick(states)
        sel = np.arange(2, G)                                  # a subset of the tick
        csr = self.H.make_csr(states, sel)
        out = self.K.KernelOut.for_selection(G, sel, obs=np.full((len(sel), 22423), np.nan, np.float32),
                                             feats=np.full((len(csr.raw_row), 161), np.nan, np.float32))
        ctx = self.K.TickContext(tick=tick, legal=csr, extras={"engine_names": pe.engine_names(pe.import_engine())})
        self.K.KernelSet.from_flag("all=legacy,pbx.threat=vec").run("pbx.threat", ctx, sel, out)
        ps, ss, ls = M.group_slices("threat")
        mine = np.zeros(22423, bool)
        mine[ps], mine[ss] = True, True
        self.assertTrue(np.isfinite(out.obs[:, mine]).all())
        self.assertTrue(np.isnan(out.obs[:, ~mine]).all())
        cols = np.zeros(161, bool)
        cols[ls] = True
        self.assertTrue(np.isfinite(out.feats[:, cols]).all())
        self.assertTrue(np.isnan(out.feats[:, ~cols]).all())

    def test_legacy_fallback_path(self):
        orig = self.V.compute_batch

        def refuse_odd(*a, **kw):
            p, s, l, ok = orig(*a, **kw)
            ok = ok.copy()
            ok[1::2] = False
            return p, s, l, ok

        self.V.compute_batch = refuse_odd
        try:
            res = C.golden([str(C.SMOKE)], reach=False)
        finally:
            self.V.compute_batch = orig
        t = res["groups"][C.GROUP]
        self.assertTrue(res["ok"], res["first"][:3])
        self.assertGreater(t["fallback"], 0)
        self.assertEqual(t["bitwise_only"], 0)


if __name__ == "__main__":
    unittest.main()
