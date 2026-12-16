"""M5d (batched-pipeline plan): the legal-feature kernel (47 base + 4 attack columns,
`batched/kernels/legal_features.py`, tables in `batched/kernels/tables.py`) equals legacy, bit for bit.

Without the JVM (engine data only):
- every learner observation point of the golden traces (the committed smoke set, plus every set named in
  POLYVISION_BATCHED_TRACES, comma separated): the kernel's columns 0-50 equal the env's recorded legal features
  (`o_feats`), on the env's own legal list; fallback rate <= 0.1%;
- every state of the traces (both seats, all opponents) on the M5b catalog list: equal to translate + the Tribes
  wrapper's own `_build_legal_action_features_padded` (a JVM-free wrapper, tools/batched/fuzz_legal_features.py);
- synthetic states (perturbed boards, made-up move lists with every family, random attack previews): equal to the
  same legacy code wherever the kernel is ok, and never ok where legacy raises;
- batch hygiene: one slot inside G=1024 equals G=1, permutation, subset, ragged extremes (an empty list, the longest
  list, 512 rows, no enemy units, exactly 9 and 10 own cities); finite outputs; only columns 0-50 are written;
- the tables (window counts == the wrapper's `_window_counts_r1_r2`), registration, and the dispatcher's legacy
  fallback.

With POLYVISION_RUN_JAVA_TESTS=1 (the coach-v1 env; JDK 11 on PATH; champion games only with
KEVINZ_CHAMPION_WEIGHTS): a live fuzz of POLYVISION_BATCHED_LEGAL_FUZZ decisions (default 2000) of both seats
against the env encoder (`WrapperEncoder.encode`), plus the env's own returned features; and the per-slot legacy
kernel through the dispatcher. The M5d gate ran >= 100k live decisions (docs/batched-pipeline/m5d-legal-features.md).

    POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots .venv/bin/python -m pytest -q \\
        pol_env/Tribes/py/tests/test_batched_legal_features.py
"""

import importlib
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
BATCHED_ENV = {"POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots"}
FIXTURE_DIR = Path(__file__).resolve().parent / "data/batched"
RUN_JAVA = os.environ.get("POLYVISION_RUN_JAVA_TESTS") == "1"
FUZZ = int(os.environ.get("POLYVISION_BATCHED_LEGAL_FUZZ", "2000"))


def _engine():
    try:
        import engine_fast
        engine_fast.Batch(games=1, size=11)
    except (ImportError, ValueError, OSError):
        return None
    return engine_fast if int(getattr(engine_fast, "RULES", 0)) == 124 else None


EF = _engine()


def _coach():
    from tools.batched.record_traces import COACH_ENV

    return dict(COACH_ENV)


def _modules():
    with mock.patch.dict(os.environ, BATCHED_ENV):
        K = importlib.import_module("pol_env.Tribes.py.batched.kernels")
        C = importlib.import_module("pol_env.Tribes.py.batched.kernels.catalog")
        LF = importlib.import_module("pol_env.Tribes.py.batched.kernels.legal_features")
        TB = importlib.import_module("pol_env.Tribes.py.batched.kernels.tables")
    from tools.batched import fuzz_legal_features as FZ
    from tools.batched import traces as T

    return K, C, LF, TB, FZ, T


def _trace_sets():
    sets = [str(FIXTURE_DIR / "smoke")]
    extra = os.environ.get("POLYVISION_BATCHED_TRACES", "")
    return sets + [s.strip() for s in extra.split(",") if s.strip()]


def _tick(d):
    return SimpleNamespace(tiles=d["s_tiles"], scalars=d["s_scalars"], players=d["s_players"], tech=d["s_tech"],
                           moves_off=d["s_moves_off"], moves=d["s_moves"], previews=d["s_previews"])


def _subtick(ta, slots):
    slots = np.asarray(slots, np.int64)
    counts = ta.moves_off[slots + 1] - ta.moves_off[slots]
    off = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    idx = np.concatenate([np.arange(ta.moves_off[s], ta.moves_off[s + 1]) for s in slots]) if len(slots) else \
        np.zeros(0, np.int64)
    return SimpleNamespace(tiles=ta.tiles[slots], scalars=ta.scalars[slots], players=ta.players[slots],
                           tech=ta.tech[slots], moves_off=off, moves=ta.moves[idx], previews=ta.previews[idx])


def _stack(ticks):
    off, moves, prev = [0], [], []
    for t in ticks:
        off += list(off[-1] + t.moves_off[1:])
        moves.append(t.moves)
        prev.append(t.previews)
    cat = lambda name: np.concatenate([getattr(t, name) for t in ticks])  # noqa: E731
    return SimpleNamespace(tiles=cat("tiles"), scalars=cat("scalars"), players=cat("players"), tech=cat("tech"),
                           moves_off=np.array(off, np.int64),
                           moves=np.concatenate(moves), previews=np.concatenate(prev))


@unittest.skipIf(EF is None, "engine_fast (rules 124) is not installed")
class LegalFeaturesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.K, cls.C, cls.LF, cls.TB, cls.FZ, cls.T = _modules()
        cls.COACH = _coach()
        cls.spec = cls.C.CatalogSpec.from_env(environ=cls.COACH)
        cls.traces = [t for s in _trace_sets() for t in cls.T.iter_traces(s)]
        cls.names = cls.traces[0].meta["engine_names"]
        cls.tb = cls.LF.LegalFeatureTables.build(cls.spec, cls.names, "polytopia_2_15")
        cls.ctb = cls.C.CatalogTables.build(cls.spec, cls.names)
        smoke = [t for t in cls.traces if str(FIXTURE_DIR) in str(t.path)]
        cls.big = _stack([_tick(t.data) for t in smoke])
        n = len(cls.big.scalars)
        cls.csr = cls.C.legal_from_moves(cls.big, np.arange(n), cls.ctb)
        cls.stub = cls.FZ.StubWrapper(cls.spec.catalog())

    def _run(self, ta, csr, sel=None):
        out = np.full((int(csr.offsets[-1]), self.LF.N_COLS), np.nan, np.float32)
        ok = self.LF.legal_base(ta, csr, out, sel, tables=self.tb)
        return out, ok

    def _slot_rows(self, csr, j):
        a, b = int(csr.offsets[j]), int(csr.offsets[j + 1])
        return csr.gid[a:b], csr.raw_row[a:b]

    def _legacy(self, ta, j, gid, raw):
        return self.stub.features(self.C.turn_from_tick(ta, int(j), self.names), gid, raw)

    # --- legacy equality ------------------------------------------------------------------------------------------

    def test_learner_points_equal_recorded_env_features(self):
        points = rows = fallback = 0
        for tr in self.traces:
            d = tr.data
            injected = set(int(i) for i in tr.meta.get("injected_obs", []) or [])
            sel, off, gids, raws, ref = [], [0], [], [], []
            for o in range(len(d["o_state"])):
                ids = tr.csr("o_ids", o)
                if o in injected or len(ids) == 0:
                    continue
                i2r = dict(zip(tr.csr("o_i2r_gid", o, "o_i2r_off").tolist(),
                               tr.csr("o_i2r_raw", o, "o_i2r_off").tolist()))
                ai = tr.csr("o_arena_index", o, "o_ai_off")
                sel.append(int(d["o_state"][o]))
                gids.append(ids)
                raws.append(np.array([ai[i2r[int(g)]] for g in ids]))
                off.append(off[-1] + len(ids))
                ref.append(tr.csr("o_feats", o, "o_ids_off")[:, self.LF.COLS])
            if not sel:
                continue
            csr = self.K.LegalCSR(np.array(off, np.int64), np.concatenate(gids).astype(np.int32),
                                  np.zeros(off[-1], np.int16), np.concatenate(raws).astype(np.int32),
                                  np.ones(len(sel), bool))
            out, ok = self._run(_tick(d), csr, np.array(sel))
            ref = np.concatenate(ref)
            fallback += int((~ok).sum())
            keep = np.repeat(ok, np.diff(csr.offsets))
            if out[keep].tobytes() != ref[keep].tobytes():
                bad = np.flatnonzero((out[keep].view(np.uint32) != ref[keep].view(np.uint32)).any(axis=1))
                self.fail(f"{tr.path.name}: {len(bad)} rows differ, first {bad[:5].tolist()}")
            points += len(sel)
            rows += int(keep.sum())
        self.assertGreater(points, 600)
        self.assertGreater(rows, 10000)
        self.assertLessEqual(fallback / points, 0.001)

    def test_every_trace_state_equals_wrapper(self):
        with mock.patch.dict(os.environ, self.COACH):
            st = self.FZ.fuzz_traces(_trace_sets())
        self.assertEqual(st["mismatch"], 0, st["reports"])
        self.assertGreater(st["states"], 1200)
        self.assertLessEqual(st["fallback_rate"], 0.001)

    def test_synthetic_states_equal_wrapper(self):
        with mock.patch.dict(os.environ, self.COACH):
            st = self.FZ.fuzz_synthetic([str(FIXTURE_DIR / "smoke")], 400, seed=33600)
        self.assertEqual(st["mismatch"], 0, st["reports"])
        self.assertEqual(st["legacy_raised_vec_ok"], 0, st["reports"])
        self.assertGreater(st["compared"], 300)
        for fam in ("CONVERT", "DESTROY", "HEAL_OTHERS", "BREAK_PEACE", "ATTACK", "LEVEL_UP", "BURN_FOREST"):
            self.assertGreater(st["family_rows"][fam], 0, fam)
        self.assertGreater(st["attack_present"], 50)

    # --- batch hygiene ------------------------------------------------------------------------------------------

    def _alone(self):
        """Each smoke state alone (G=1) through the kernel: (feats, ok) per state."""
        n = len(self.big.scalars)
        ref = []
        for j in range(n):
            gid, raw = self._slot_rows(self.csr, j)
            one = self.K.LegalCSR(np.array([0, len(gid)], np.int64), gid, np.zeros(len(gid), np.int16), raw,
                                  np.ones(1, bool))
            ref.append(self._run(_subtick(self.big, [j]), one))
        return ref

    def _check(self, ta, slots, sel=None):
        """Kernel on (ta, the CSR of `slots`) equals each state alone."""
        parts = [self._slot_rows(self.csr, s) for s in slots]
        off = np.concatenate([[0], np.cumsum([len(p[0]) for p in parts])]).astype(np.int64)
        gid = np.concatenate([p[0] for p in parts]) if parts else np.zeros(0, np.int32)
        raw = np.concatenate([p[1] for p in parts]) if parts else np.zeros(0, np.int32)
        csr = self.K.LegalCSR(off, gid, np.zeros(len(gid), np.int16), raw, np.ones(len(slots), bool))
        out, ok = self._run(ta, csr, sel)
        for j, s in enumerate(slots):
            want, wok = self.ref[s]
            self.assertEqual(bool(ok[j]), bool(wok[0]))
            self.assertEqual(out[off[j]:off[j + 1]].tobytes(), want.tobytes())

    @classmethod
    def _ref_once(cls, self):
        if not hasattr(cls, "ref"):
            cls.ref = self._alone()

    def test_hygiene_embed_permute_subset(self):
        self._ref_once(self)
        n = len(self.big.scalars)
        rng = np.random.default_rng(30011)
        fill = rng.integers(0, n, 1024)
        for s in rng.choice(n, 12, replace=False):
            pos = int(rng.integers(0, 1024))
            slots = fill.copy()
            slots[pos] = s
            ta = _subtick(self.big, slots)
            self._check(ta, [s], np.array([pos]))                 # one slot of a 1024-slot tick
            self._check(ta, list(slots), np.arange(1024))         # the whole tick
        perm = rng.permutation(n)
        self._check(self.big, list(perm), perm)
        sub = np.sort(rng.choice(n, n // 3, replace=False))
        self._check(self.big, list(sub), sub)
        self._check(self.big, list(sub[::-1]), sub[::-1].copy())
        out, ok = self._run(self.big, self.K.LegalCSR(np.zeros(1, np.int64), np.zeros(0, np.int32),
                                                      np.zeros(0, np.int16), np.zeros(0, np.int32),
                                                      np.zeros(0, bool)), np.zeros(0, np.int64))
        self.assertEqual(out.shape, (0, self.LF.N_COLS))
        self.assertEqual(len(ok), 0)

    def test_ragged_extremes(self):
        self._ref_once(self)
        counts = np.diff(self.csr.offsets)
        longest = int(np.argmax(counts))
        self.assertGreater(int(counts[longest]), 50)
        # an empty legal list next to the longest one
        gid, raw = self._slot_rows(self.csr, longest)
        csr = self.K.LegalCSR(np.array([0, 0, len(gid)], np.int64), gid, np.zeros(len(gid), np.int16), raw,
                              np.ones(2, bool))
        out, ok = self._run(self.big, csr, np.array([longest, longest]))
        self.assertTrue(ok.all())
        self.assertEqual(out.tobytes(), self.ref[longest][0].tobytes())
        # 512 rows (rows are independent: the longest list's rows drawn with repetition)
        pick = np.random.default_rng(30012).integers(0, len(gid), 512)
        csr = self.K.LegalCSR(np.array([0, 512], np.int64), gid[pick], np.zeros(512, np.int16), raw[pick],
                              np.ones(1, bool))
        out, ok = self._run(self.big, csr, np.array([longest]))
        self.assertTrue(ok.all())
        self.assertEqual(out.tobytes(), self.ref[longest][0][pick].tobytes())
        # no enemy units: blank every other-seat unit, compare with legacy
        P = {n: i for i, n in enumerate(self.names["tile_planes"])}
        for s in np.random.default_rng(30013).choice(len(self.big.scalars), 20, replace=False):
            ta = _subtick(self.big, [s])
            me = int(ta.scalars[0, 0])
            enemy = (ta.tiles[0, P["unit_kind"]] > 0) & (ta.tiles[0, P["unit_owner"]] != me)
            ta.tiles = ta.tiles.copy()
            for pl in ("unit_kind", "unit_owner", "unit_health"):
                ta.tiles[0, P[pl], enemy] = 0
            self._against_legacy(ta, expect_ok=True)

    def _against_legacy(self, ta, expect_ok):
        csr = self.C.legal_from_moves(ta, np.array([0]), self.ctb)
        if not csr.ok[0]:
            return False
        gid, raw = self._slot_rows(csr, 0)
        out, ok = self._run(ta, csr, np.array([0]))
        self.assertEqual(bool(ok[0]), expect_ok)
        if expect_ok and len(gid):
            self.assertEqual(out.tobytes(), self._legacy(ta, 0, gid, raw).tobytes())
        return True

    def test_nine_and_ten_cities(self):
        P = {n: i for i, n in enumerate(self.names["tile_planes"])}
        rng = np.random.default_rng(30014)
        tested = {9: 0, 10: 0}
        for s in rng.permutation(len(self.big.scalars))[:200]:
            ta = _subtick(self.big, [s])
            T = ta.tiles[0]
            me = int(ta.scalars[0, 0])
            city = (T[P["explored"]] == 1) & (T[P["improvement"]] == 1) & (T[P["owner"]] > 0) & \
                ((T[P["ruling_city"]] < 0) | (T[P["ruling_city"]] == np.arange(121)))
            mine = int((city & (T[P["owner"]] == me)).sum())
            free = np.flatnonzero((T[P["improvement"]] <= 0) & (T[P["unit_kind"]] <= 0))
            for want in (9, 10):
                if want - mine <= 0 or len(free) < want - mine:
                    continue
                t2 = T.copy()
                c = rng.choice(free, want - mine, replace=False)
                t2[P["explored"], c], t2[P["improvement"], c], t2[P["owner"], c] = 1, 1, me
                t2[P["ruling_city"], c], t2[P["improvement_level"], c] = c, rng.integers(1, 5, len(c))
                ta2 = SimpleNamespace(**dict(vars(ta), tiles=t2[None]))
                if want == 9:
                    tested[9] += int(self._against_legacy(ta2, expect_ok=True))
                else:   # the catalog refuses it too; check the kernel on the 9-city list of the same board
                    gid, raw = self._slot_rows(self.csr, s)
                    csr = self.K.LegalCSR(np.array([0, len(gid)], np.int64), gid, np.zeros(len(gid), np.int16),
                                          raw, np.ones(1, bool))
                    _out, ok = self._run(ta2, csr, np.array([0]))
                    self.assertFalse(ok[0])
                    tested[10] += 1
            if min(tested.values()) >= 10:
                break
        self.assertGreaterEqual(min(tested.values()), 10, tested)

    def test_finite_and_columns(self):
        n = len(self.big.scalars)
        out = np.full((int(self.csr.offsets[-1]), 161), np.nan, np.float32)
        ok = self.LF.legal_base(self.big, self.csr, out, np.arange(n), tables=self.tb)
        self.assertTrue(ok.all())
        self.assertTrue(np.isfinite(out[:, :51]).all())
        self.assertTrue(np.isnan(out[:, 51:]).all())           # the pbx columns are not touched
        self.assertEqual(out.dtype, np.float32)
        self.assertTrue((out[:, 8] == 0).all())                  # is_immediate_backtrack: always 0 on polybots

    # --- tables, registration, dispatcher -------------------------------------------------------------------------

    def test_window_counts_equal_wrapper(self):
        from pol_env.Tribes.py.register_env import TribesGymWrapper

        rng = np.random.default_rng(30015)
        masks = rng.random((200, 121)) < rng.random((200, 1))
        r1 = self.TB.window_counts(masks, self.TB.BOX1)
        r2 = self.TB.window_counts(masks, self.TB.BOX2)
        for k in range(len(masks)):
            grid = masks[k][self.TB.OBS_ORDER].reshape(11, 11).astype(np.int16)    # [x][y]
            w1, w2 = TribesGymWrapper._window_counts_r1_r2(grid)
            np.testing.assert_array_equal(r1[k][self.TB.OBS_ORDER].reshape(11, 11), w1)
            np.testing.assert_array_equal(r2[k][self.TB.OBS_ORDER].reshape(11, 11), w2)
        self.assertEqual(int(self.TB.CHEB[0, 120]), 10)
        self.assertEqual(int(self.TB.MANH[0, 120]), 20)
        self.assertEqual(int(self.TB.TILE_X[13]), 2)
        self.assertEqual(int(self.TB.TILE_Y[13]), 1)

    def test_static_table_covers_translate_families(self):
        fams = {self.LF.FAMILIES[f] for f in self.tb.fam_of_type if f < len(self.LF.FAMILIES)}
        self.assertEqual(fams, set(self.LF.FAMILIES))
        for name in ("CLEAR_FOREST", "GROW_FOREST", "INFILTRATE", "CAPTURE/UNKNOWN", "BREAK_PEACE/T0"):
            self.assertEqual(self.tb.fam_of_type[self.tb.type_names.index(name)], self.LF.UNSUPPORTED)

    def test_registration_and_dispatcher_fallback(self):
        self.LF.register()       # idempotent; another test file may have cleared the registry after our import
        ks = self.K.KernelSet.from_flag("legal_features=vec")
        k = ks.get("legal_features")
        self.assertEqual((k.name, k.impl), ("legal_features", "vec"))
        self.assertTrue(self.K.registered("legal_features", "legacy"))
        self.assertEqual(self.K.KernelSet.from_flag(None).choice["legal_features"], "legacy")
        n = len(self.big.scalars)
        sel = np.random.default_rng(30016).permutation(n)[:150]
        # make one selected slot refuse (10 own cities on its board; its list stays the 9-city one)
        P = {nm: i for i, nm in enumerate(self.names["tile_planes"])}
        tiles = self.big.tiles.copy()
        bad_slot = int(sel[7])
        me = int(self.big.scalars[bad_slot, 0])
        free = np.flatnonzero((tiles[bad_slot, P["improvement"]] <= 0) & (tiles[bad_slot, P["unit_kind"]] <= 0))[:10]
        tiles[bad_slot, P["explored"], free], tiles[bad_slot, P["improvement"], free] = 1, 1
        tiles[bad_slot, P["owner"], free], tiles[bad_slot, P["ruling_city"], free] = me, free
        tick = SimpleNamespace(**dict(vars(self.big), tiles=tiles))
        parts = [self._slot_rows(self.csr, s) for s in sel]
        off = np.concatenate([[0], np.cumsum([len(p[0]) for p in parts])]).astype(np.int64)
        legal = self.K.LegalCSR(off, np.concatenate([p[0] for p in parts]), np.zeros(off[-1], np.int16),
                                np.concatenate([p[1] for p in parts]), np.ones(len(sel), bool))
        stub, names, C = self.stub, self.names, self.C

        class StubLegacy:          # the legacy kernel with the JVM-free wrapper (the real one needs the env encoder)
            name, impl = "legal_features", "legacy"
            calls = []

            def __call__(self, ctx, s, out):
                rows = out.rows(s)
                for r, slot in zip(rows, s):
                    a, b = int(ctx.legal.offsets[r]), int(ctx.legal.offsets[r + 1])
                    out.feats[a:b, :51] = stub.features(C.turn_from_tick(ctx.tick, int(slot), names),
                                                        ctx.legal.gid[a:b], ctx.legal.raw_row[a:b])
                StubLegacy.calls.append(list(map(int, s)))
                return np.ones(len(s), bool)

        ks._cache[("legal_features", "legacy")] = StubLegacy()
        ctx = self.K.TickContext(tick=tick, legal=legal, extras={"legal_feature_tables": self.tb})
        out = self.K.KernelOut.for_selection(n, sel, feats=np.full((int(off[-1]), 161), np.nan, np.float32))
        self.K.reset_stats()
        ks.run("legal_features", ctx, sel, out)
        self.assertEqual(StubLegacy.calls, [[bad_slot]])
        self.assertEqual(self.K.STATS["legal_features"]["fallback"], 1)
        for j, s in enumerate(sel):
            a, b = int(off[j]), int(off[j + 1])
            want = stub.features(C.turn_from_tick(tick, int(s), names), legal.gid[a:b], legal.raw_row[a:b])
            self.assertEqual(out.feats[a:b, :51].tobytes(), want.tobytes(), int(s))
        self.assertTrue(np.isnan(out.feats[:, 51:]).all())
        # a subset in another order through the vec kernel alone (rows follow out.rows)
        sub = sel[::-3].copy()
        out2 = self.K.KernelOut.for_selection(n, sel, feats=np.full((int(off[-1]), 161), np.nan, np.float32))
        ok = k(self.K.TickContext(tick=self.big, legal=legal, extras={"legal_feature_tables": self.tb}), sub, out2)
        self.assertTrue(ok.all())
        for s in sub:
            j = int(np.flatnonzero(sel == s)[0])
            a, b = int(off[j]), int(off[j + 1])
            want = stub.features(C.turn_from_tick(self.big, int(s), names), legal.gid[a:b], legal.raw_row[a:b])
            self.assertEqual(out2.feats[a:b, :51].tobytes(), want.tobytes())


@unittest.skipIf(EF is None or not RUN_JAVA, "needs engine_fast and POLYVISION_RUN_JAVA_TESTS=1 (JVM)")
class LegalFeaturesLiveTest(unittest.TestCase):
    def test_live_fuzz_and_legacy_kernel(self):
        K, C, LF, TB, FZ, T = _modules()
        saved = dict(os.environ)
        cwd = os.getcwd()
        try:
            st = FZ.fuzz_live(FUZZ, 54000)
            self.assertEqual(st["mismatch"], 0, st["reports"])
            self.assertEqual(st["catalog_mismatch"], 0)
            self.assertLessEqual(st["fallback_rate"], 0.001)
            self.assertGreaterEqual(st["decision_points"], FUZZ)
            self.assertGreater(st["env_checked"], 0)
            self.assertGreater(st["family_rows"]["ATTACK"], 0)
        finally:
            os.environ.clear()
            os.environ.update(saved)
            os.chdir(cwd)

    def test_legacy_kernel_equals_vec_on_traces(self):
        K, C, LF, TB, FZ, T = _modules()
        saved = dict(os.environ)
        cwd = os.getcwd()
        try:
            from tools.batched.record_traces import setup_env

            pe, env, _league, _champ = setup_env()
            enc = env.encoder.copy()
            names = pe.engine_names(env.ef)
            spec = C.CatalogSpec.from_wrapper(enc.wrapper)
            tb = LF.tables_for(spec, names, enc.wrapper.RULES_VERSION)
            tr = next(iter(T.iter_traces(str(FIXTURE_DIR / "smoke"))))
            ta = _tick(tr.data)
            n = len(ta.scalars)
            sel = np.flatnonzero(np.diff(ta.moves_off) > 0)
            legal = C.legal_from_moves(ta, sel, C.tables_for(spec, names))
            outs = []
            for impl in ("legacy", "vec"):
                ks = K.KernelSet.from_flag(f"legal_features={impl}")
                if impl == "legacy":
                    ks._cache[("legal_features", "legacy")] = LF.LegalFeaturesLegacy()
                ctx = K.TickContext(tick=ta, legal=legal, extras={"encoder": enc, "engine_names": names,
                                                                  "legal_feature_tables": tb,
                                                                  "turns_ended": tr.data["s_turns_ended"].max(1)})
                out = K.KernelOut.for_selection(n, sel, feats=np.zeros((int(legal.offsets[-1]), 161), np.float32))
                ks.run("legal_features", ctx, sel, out)
                outs.append(out.feats[:, :51].copy())
            self.assertEqual(outs[0].tobytes(), outs[1].tobytes())
            env.close()
        finally:
            os.environ.clear()
            os.environ.update(saved)
            os.chdir(cwd)


if __name__ == "__main__":
    unittest.main()
