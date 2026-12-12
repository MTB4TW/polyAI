"""M5e (batched-pipeline plan): the `pbx.units` vec kernel equals polybots_extra.units bit for bit.

- every attach point of the committed golden traces (both roles): vec vs the recorded attach output and vs the
  legacy group recomputed on the same turn;
- a fuzz of fresh legacy games (data seeds >= 30000; random / rush / research-biased players and, with
  KEVINZ_CHAMPION_WEIGHTS, the champion, in both seats; every decision of both seats, plus perturbed copies).
  POLYVISION_PBX_UNITS_FUZZ sets the number of decisions (default 3000 here; the >= 100k gate run is
  `tools/batched/pbx_units_check.py fuzz --decisions 120000 --champion`, recorded in docs/batched-pipeline/m5e-units.md);
- batch hygiene: one slot inside G=1024 equals G=1, permutation, subset, ragged extremes (no move row, one row,
  more than 512 rows, no enemy, more than 9 own city tiles);
- finite outputs, a fallback rate of at most 0.1%, and the KernelSet dispatch writing only its own obs / feature
  slices (including a slot the vec kernel refuses, which the legacy kernel redoes).

Needs engine_fast (rules 124); no JVM.

    POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots .venv/bin/python -m pytest -q \\
        pol_env/Tribes/py/tests/test_batched_pbx_units.py
"""

import importlib
import os
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

BATCHED_ENV = {"POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots"}
FUZZ = int(os.environ.get("POLYVISION_PBX_UNITS_FUZZ", "3000"))


def _engine():
    try:
        import engine_fast
        engine_fast.Batch(games=1, size=11)
    except (ImportError, ValueError, OSError):
        return None
    return engine_fast if int(getattr(engine_fast, "RULES", 0)) == 124 else None


EF = _engine()


def _modules():
    with mock.patch.dict(os.environ, BATCHED_ENV):
        K = importlib.import_module("pol_env.Tribes.py.batched.kernels")
        KU = importlib.import_module("pol_env.Tribes.py.batched.kernels.pbx.units")
    from tools.batched import pbx_units_check as C

    return K, KU, C


def _bits(a):
    a = np.ascontiguousarray(a, dtype=np.float32)
    return a.shape, a.tobytes()


class LegacyUnitsKernel:
    """Test-only legacy kernel: units.compute per slot on the turns the context carries (M2's kernels/legacy.py is
    the real one)."""

    name = "pbx.units"
    impl = "legacy"

    def __call__(self, ctx, sel, out):
        from pol_env.Tribes.py.batched.kernels.pbx import units as KU
        from tools.batched.pbx_units_check import legacy_units

        rows = out.rows(sel)
        for s, r in zip(np.asarray(sel).tolist(), rows.tolist()):
            turn, te = ctx.extras["turns"][s], ctx.extras["turns_ended"][s]
            want, tr = legacy_units(turn, te)
            out.obs[r, KU.OBS_PLANES] = np.asarray(want["planes"], np.float32).reshape(-1)
            out.obs[r, KU.OBS_SCALARS] = want["scalars"]
            if out.feats is not None and ctx.legal is not None:
                a, b = int(ctx.legal.offsets[r]), int(ctx.legal.offsets[r + 1])
                raw_to_tr = {int(e): i for i, e in enumerate(tr.arena_index)}
                for j in range(a, b):
                    out.feats[j, KU.FEAT_COLS] = want["legal"][raw_to_tr[int(ctx.legal.raw_row[j])]]
        return np.ones(len(sel), bool)


@unittest.skipIf(EF is None, "engine_fast (rules 124) is not installed")
class PbxUnitsVecTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.K, cls.KU, cls.C = _modules()
        champion = bool(os.environ.get("KEVINZ_CHAMPION_WEIGHTS"))
        pts = list(cls.C.iter_fuzz_turns(600, seed0=34000, champion=champion, max_plays_per_game=150))
        cls.turns = [p[0] for p in pts]
        cls.te = [p[1] for p in pts]

    # --- helpers ---------------------------------------------------------------------------------------------
    def _legacy(self, turns, te):
        return [self.C.legacy_units(t, e) for t, e in zip(turns, te)]

    def _run(self, turns, sel=None):
        ctx = self.C.context(turns)
        sel = np.arange(len(turns)) if sel is None else np.asarray(sel)
        planes, scalars, legal, ok = self.KU.compute_batch(ctx, sel)
        moff = self.KU.move_offsets(ctx.tick, sel)
        return planes, scalars, [legal[moff[i]:moff[i + 1]] for i in range(len(sel))], ok

    def _assert_equal_legacy(self, turns, te, label=""):
        res = self.C.check_turns(turns, te)
        self.assertEqual(res["mismatch"], 0, f"{label}: {res['errors']}")
        self.assertEqual(res["not_ok"], 0, label)
        self.assertTrue(res["finite"], label)
        return res

    # --- L2: golden traces and fuzz --------------------------------------------------------------------------
    def test_golden_traces(self):
        res = self.C.check_traces()
        self.assertGreaterEqual(res["traces"], 8)
        self.assertGreater(res["points"], 500)
        self.assertEqual(res["mismatch"], 0, res["errors"])
        self.assertEqual(res["recorded_mismatch"], 0, res["errors"])
        self.assertLessEqual(res["not_ok"], 0.001 * res["points"])

    def test_fuzz(self):
        res = self.C.run_fuzz(FUZZ, batch=512, seed0=35000,
                              champion=bool(os.environ.get("KEVINZ_CHAMPION_WEIGHTS")))
        self.assertEqual(res["decisions"], FUZZ)
        self.assertEqual(res["mismatch"], 0, res["errors"])
        self.assertTrue(res["finite"])
        self.assertLessEqual(res["not_ok"], 0.001 * res["slots_checked"])
        self.assertGreater(res["masked_sums"]["blas"], 0)          # both masked-sum paths are exercised
        self.assertGreater(res["masked_sums"]["vectorized"], 0)
        self.assertGreater(res["coverage"]["kill_preview_rows"], 0)

    # --- L2b: batch hygiene ----------------------------------------------------------------------------------
    def test_one_slot_in_1024_equals_g1(self):
        rng = np.random.default_rng(0)
        fill = [self.turns[i] for i in rng.integers(0, len(self.turns), 1024)]
        for i in rng.choice(len(self.turns), 24, replace=False).tolist():
            one = self._run([self.turns[i]])
            pos = int(rng.integers(0, 1024))
            big_turns = list(fill)
            big_turns[pos] = self.turns[i]
            big = self._run(big_turns, sel=np.arange(1024))
            self.assertEqual(_bits(one[0][0]), _bits(big[0][pos]))
            self.assertEqual(_bits(one[1][0]), _bits(big[1][pos]))
            self.assertEqual(_bits(one[2][0]), _bits(big[2][pos]))
            self.assertEqual(bool(one[3][0]), bool(big[3][pos]))

    def test_permutation_and_subset(self):
        rng = np.random.default_rng(1)
        base = self._run(self.turns)
        perm = rng.permutation(len(self.turns))
        got = self._run(self.turns, sel=perm)
        for j, i in enumerate(perm.tolist()):
            self.assertEqual(_bits(got[0][j]), _bits(base[0][i]))
            self.assertEqual(_bits(got[1][j]), _bits(base[1][i]))
            self.assertEqual(_bits(got[2][j]), _bits(base[2][i]))
        sub = np.sort(rng.choice(len(self.turns), 37, replace=False))
        got = self._run(self.turns, sel=sub)
        for j, i in enumerate(sub.tolist()):
            self.assertEqual(_bits(got[0][j]), _bits(base[0][i]))
            self.assertEqual(_bits(got[2][j]), _bits(base[2][i]))
        empty = self._run(self.turns, sel=np.zeros(0, np.int64))
        self.assertEqual(empty[0].shape[0], 0)

    def test_ragged_extremes(self):
        def with_moves(t, rows):
            return SimpleNamespace(**{k: v for k, v in vars(t).items() if k not in ("_planes", "moves", "previews")},
                                   moves=np.asarray(t.moves)[rows], previews=np.asarray(t.previews)[rows])

        richest = max(self.turns, key=lambda t: len(t.moves))
        n = len(richest.moves)
        big = with_moves(richest, np.tile(np.arange(n), 512 // n + 2))      # > 512 rows (duplicated rows)
        self.assertGreater(len(big.moves), 512)
        kinds = np.asarray(richest.moves)[:, 0]
        move_row = int(np.flatnonzero(kinds == richest.names["kinds"]["Move"])[0])
        one = with_moves(richest, np.array([move_row]))                    # a single (unit) row
        none = with_moves(richest, np.zeros(0, np.int64))
        names = list(richest.names["tile_planes"])
        me = int(richest.scalars[0])
        no_enemy = [t for t in self.turns
                    if not ((np.asarray(t.tiles)[names.index("unit_owner")] > 0)
                            & (np.asarray(t.tiles)[names.index("unit_owner")] != me)).any()]
        self.assertTrue(no_enemy)
        tiles = np.array(richest.tiles, copy=True)
        tiles[names.index("improvement"), :12] = 1
        tiles[names.index("owner"), :12] = int(richest.scalars[0])
        cities = SimpleNamespace(**{k: v for k, v in vars(richest).items() if k not in ("_planes", "tiles")},
                                 tiles=tiles)
        turns = [big, one, none, no_enemy[0], cities, richest]
        self._assert_equal_legacy(turns, [0] * len(turns), "ragged")
        # each alone, too
        for t in turns:
            self._assert_equal_legacy([t], [0], "ragged alone")

    def test_undetermined_slot_is_refused_and_redone_by_legacy(self):
        """A slot whose legal count the vec kernel cannot prove (own units, only a Destroy-like row) is not ok, and
        the dispatcher's legacy rerun gives the legacy values."""
        t = next(t for t in self.turns if (np.asarray(t.tiles)[list(t.names["tile_planes"]).index("unit_owner")]
                                           == int(t.scalars[0])).any())
        kinds = t.names["kinds"]
        row = np.array([[kinds["Destroy"], 0, 5, -1, -1, 0]], np.int32)
        odd = SimpleNamespace(**{k: v for k, v in vars(t).items() if k not in ("_planes", "moves", "previews")},
                              moves=row, previews=np.zeros((1, 4), np.int16))
        planes, scalars, legal, ok = self._run([odd, t])
        self.assertFalse(ok[0])
        self.assertTrue(ok[1])
        self._dispatch([odd, t], expect_fallback=1)

    # --- the KernelSet path (plan section 3.3) ---------------------------------------------------------------
    def _dispatch(self, turns, expect_fallback=0):
        K, KU = self.K, self.KU
        te = [0] * len(turns)
        legacy = self._legacy(turns, te)
        rng = np.random.default_rng(5)
        offs, gid, raw = [0], [], []
        for want, tr in legacy:   # a catalog stand-in: a random sorted subset of the translation's rows
            ai = np.asarray(tr.arena_index, np.int64)
            keep = np.sort(rng.choice(len(ai), max(0, len(ai) - len(ai) // 4), replace=False)) if len(ai) else ai
            raw += ai[keep].tolist()
            gid += list(range(len(keep)))
            offs.append(offs[-1] + len(keep))
        csr = K.LegalCSR(offsets=np.array(offs, np.int64), gid=np.array(gid, np.int32),
                         type_idx=np.zeros(len(gid), np.int16), raw_row=np.array(raw, np.int32),
                         ok=np.ones(len(turns), bool))
        G = len(turns) + 3
        sel = np.arange(len(turns)) + 2                       # slots 2.. of a larger batch; rows 0..
        tick_turns = [turns[0], turns[0]] + list(turns) + [turns[0]]
        ctx = K.TickContext(tick=self.C.tick_from_turns(tick_turns), legal=csr,
                            extras={"engine_names": turns[0].names, "turns": tick_turns,
                                    "turns_ended": [0] * len(tick_turns)})
        out = K.KernelOut.for_selection(G, sel, obs=np.full((len(sel), 22423), 7.0, np.float32),
                                        feats=np.full((len(raw), 161), 7.0, np.float32))
        reg = dict(K._REGISTRY)
        reg[("pbx.units", "legacy")] = LegacyUnitsKernel
        with mock.patch.dict(K._REGISTRY, reg):
            K.reset_stats()
            ks = K.KernelSet.from_flag("all=legacy,pbx.units=vec")
            self.assertEqual(ks.get("pbx.units").impl, "vec")
            ok = ks.run("pbx.units", ctx, sel, out)
        self.assertTrue(ok.all())
        self.assertEqual(K.STATS["pbx.units"]["fallback"], expect_fallback)
        for r, (want, tr) in enumerate(legacy):
            self.assertEqual(_bits(out.obs[r, KU.OBS_PLANES]), _bits(np.asarray(want["planes"]).reshape(-1)))
            self.assertEqual(_bits(out.obs[r, KU.OBS_SCALARS]), _bits(want["scalars"]))
            raw_to_tr = {int(e): i for i, e in enumerate(tr.arena_index)}
            a, b = offs[r], offs[r + 1]
            exp = np.asarray([want["legal"][raw_to_tr[x]] for x in raw[a:b]], np.float32).reshape(b - a, KU.N_LEGAL)
            self.assertEqual(_bits(out.feats[a:b, KU.FEAT_COLS]), _bits(exp))
        # nothing outside the group's own slices was written
        untouched = np.ones(22423, bool)
        untouched[KU.OBS_PLANES] = untouched[KU.OBS_SCALARS] = False
        self.assertTrue((out.obs[:, untouched] == 7.0).all())
        cols = np.ones(161, bool)
        cols[KU.FEAT_COLS] = False
        self.assertTrue((out.feats[:, cols] == 7.0).all())

    def test_kernelset_dispatch(self):
        self._dispatch(self.turns[:200])

    def test_fallback_rate_on_traces(self):
        """KernelSet.run on every attach point of the golden traces: fallback rate <= 0.1%."""
        from tools.batched import traces as T

        turns = [p[2] for p in self.C.trace_points(T.FIXTURE_ROOT / "smoke")]
        K = self.K
        ctx = K.TickContext(tick=self.C.tick_from_turns(turns), extras={"engine_names": turns[0].names,
                                                                         "turns": turns,
                                                                         "turns_ended": [0] * len(turns)})
        out = K.KernelOut.for_selection(len(turns), np.arange(len(turns)),
                                        obs=np.zeros((len(turns), 22423), np.float32))
        reg = dict(K._REGISTRY)
        reg[("pbx.units", "legacy")] = LegacyUnitsKernel
        with mock.patch.dict(K._REGISTRY, reg):
            K.reset_stats()
            K.KernelSet.from_flag("pbx.units=vec").run("pbx.units", ctx, np.arange(len(turns)), out)
            self.assertLessEqual(K.fallback_rate("pbx.units"), 0.001)
            self.assertEqual(K.STATS["pbx.units"]["slots"], len(turns))

    def test_registered_and_layout(self):
        K, KU = self.K, self.KU
        self.assertTrue(K.registered("pbx.units", "vec"))
        from pol_env.Tribes.py.batched import spec

        self.assertEqual(spec.decode_legal_col(KU.FEAT_COLS.start), "pbx.units.src_hp_frac")
        self.assertEqual(spec.decode_legal_col(KU.FEAT_COLS.stop - 1), "pbx.units.tgt_killable")
        self.assertEqual(KU.OBS_PLANES.stop - KU.OBS_PLANES.start, 21 * 121)
        self.assertEqual(spec.decode_obs_index(KU.OBS_PLANES.start)[0], "pbx_planes")
        self.assertEqual(KU.OBS_SCALARS, slice(22183, 22183 + 42))


if __name__ == "__main__":
    unittest.main()
