"""M5b (batched-pipeline plan): the catalog + legal sort kernel (`batched/kernels/catalog.py`) equals legacy.

Without the JVM (engine data only):
- every learner observation point of the golden traces (the committed smoke set, plus every set named in
  POLYVISION_BATCHED_TRACES, comma separated, e.g. runs/positions/batched/full,runs/positions/batched/edge): the
  vec kernel's ids, engine rows and type indices equal the recorded legal list (`o_ids`, `o_i2r_*` ->
  `o_arena_index`); the fallback rate over every state of both seats is <= 0.1%;
- batch hygiene: one slot inside G=1024 equals G=1, any permutation / subset of the selection gives the same per
  slot lists, ragged extremes (no moves, the longest list, exactly 512, more than 512, a duplicate id);
- the JVM-free spec rebuilds the coach-v1 catalog (fingerprint), type indices equal the network's bucketize, and
  the kernel registers under the section 3.3 contract.

With POLYVISION_RUN_JAVA_TESTS=1 (starts the coach-v1 env's Tribes wrapper; JDK 11 on PATH):
- the wrapper's own settings give the same spec as the JVM-free one;
- every state of every trace (both seats, opponents included): vec == the legacy per-slot code (translate + the
  wrapper's mapping), and that legacy code == the recorded env lists;
- a fuzz of games generated on the fly (random / rush / champion, both seats, data seeds >= 30000):
  POLYVISION_BATCHED_CATALOG_FUZZ decisions (default 3000; the M5b gate ran 120k, docs/batched-pipeline/m5b-catalog.md)
  in a 32-slot EngineBatch against `WrapperEncoder.encode`, plus env-driven steps against the env's own lists;
- the dispatcher's legacy fallback (`run_catalog`) on slots the vec kernel refuses (more than 512 rows, the
  resource-gather filter switched on) gives the legacy result, and legacy's own exception where legacy raises.

    POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots .venv/bin/python -m pytest -q \\
        pol_env/Tribes/py/tests/test_batched_catalog.py
"""

import dataclasses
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
FUZZ = int(os.environ.get("POLYVISION_BATCHED_CATALOG_FUZZ", "3000"))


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
        importlib.import_module("pol_env.Tribes.py.batched.spec")
        C = importlib.import_module("pol_env.Tribes.py.batched.kernels.catalog")
        K = importlib.import_module("pol_env.Tribes.py.batched.kernels")
    from tools.batched import traces as T
    from tools.batched.record_traces import COACH_ENV

    return C, K, T, COACH_ENV


def _trace_sets():
    sets = [str(FIXTURE_DIR / "smoke")]
    extra = os.environ.get("POLYVISION_BATCHED_TRACES", "")
    sets += [s.strip() for s in extra.split(",") if s.strip()]
    return sets


def _tick(tr):
    d = tr.data
    return SimpleNamespace(tiles=d["s_tiles"], scalars=d["s_scalars"], players=d["s_players"], tech=d["s_tech"],
                           moves_off=d["s_moves_off"], moves=d["s_moves"], previews=d["s_previews"],
                           status=d["s_status"], winner=d["s_winner"])


def _recorded(tr, o):
    ids = tr.csr("o_ids", o).astype(np.int32)
    i2r = dict(zip(tr.csr("o_i2r_gid", o, "o_i2r_off").tolist(), tr.csr("o_i2r_raw", o, "o_i2r_off").tolist()))
    ai = tr.csr("o_arena_index", o, "o_ai_off")
    return ids, np.array([ai[i2r[int(g)]] for g in ids], np.int32)


def _slot(csr, j):
    a, b = int(csr.offsets[j]), int(csr.offsets[j + 1])
    return csr.gid[a:b], csr.type_idx[a:b], csr.raw_row[a:b]


def _stack(ticks):
    """One TickArrays-like of every state of several traces (slot = state)."""
    off, moves, prev = [0], [], []
    for t in ticks:
        base = off[-1]
        off += list(base + t.moves_off[1:])
        moves.append(t.moves)
        prev.append(t.previews)
    cat = lambda name: np.concatenate([getattr(t, name) for t in ticks])  # noqa: E731
    return SimpleNamespace(tiles=cat("tiles"), scalars=cat("scalars"), players=cat("players"), tech=cat("tech"),
                           moves_off=np.array(off, np.int64), moves=np.concatenate(moves), previews=np.concatenate(prev),
                           status=cat("status"), winner=cat("winner"))


def _subtick(ta, slots):
    """A TickArrays-like holding only `slots` of `ta` (in that order)."""
    slots = np.asarray(slots, np.int64)
    counts = ta.moves_off[slots + 1] - ta.moves_off[slots]
    off = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    idx = np.concatenate([np.arange(ta.moves_off[s], ta.moves_off[s + 1]) for s in slots]) if len(slots) else \
        np.zeros(0, np.int64)
    return SimpleNamespace(tiles=ta.tiles[slots], scalars=ta.scalars[slots], players=ta.players[slots],
                           tech=ta.tech[slots], moves_off=off, moves=ta.moves[idx], previews=ta.previews[idx],
                           status=ta.status[slots], winner=ta.winner[slots])


@unittest.skipIf(EF is None, "engine_fast (rules 124) is not installed")
class CatalogTracesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.C, cls.K, cls.T, cls.COACH = _modules()
        cls.spec = cls.C.CatalogSpec.from_env(environ=dict(cls.COACH))
        cls.traces = [t for s in _trace_sets() for t in cls.T.iter_traces(s)]
        cls.names = cls.traces[0].meta["engine_names"]
        cls.tb = cls.C.CatalogTables.build(cls.spec, cls.names)
        cls.big = _stack([_tick(t) for t in cls.traces])

    def test_spec_is_coach_v1(self):
        from pol_env.Tribes.py.batched.spec import EXPECTED_INTERFACE

        self.assertEqual(self.spec.fingerprint, EXPECTED_INTERFACE["action_catalog_fingerprint"])
        self.assertEqual(self.spec.action_n, EXPECTED_INTERFACE["action_space_n"])
        self.assertEqual(self.spec.max_legal, 512)
        self.assertTrue(self.spec.supported())
        self.assertTrue(self.spec.fishing_mask)
        self.assertFalse(self.spec.rg_filter)
        for t in self.traces:
            self.assertEqual(t.meta["interface"]["action_catalog_fingerprint"], self.spec.fingerprint)

    def test_learner_points_equal_recorded(self):
        checked = rows = 0
        for tr in self.traces:
            csr = self.C.legal_from_moves(_tick(tr), np.arange(tr.n_states), self.tb)
            injected = set(int(i) for i in tr.meta.get("injected_obs", []) or [])
            for o in range(len(tr["o_state"])):
                if o in injected:  # the edge set's fault injection blanked the env's list there
                    continue
                s = int(tr["o_state"][o])
                ids, raw = _recorded(tr, o)
                self.assertTrue(csr.ok[s], tr.where(obs=o, state=s))
                gid, ti, rr = _slot(csr, s)
                np.testing.assert_array_equal(gid, ids, err_msg=tr.where(obs=o, state=s))
                np.testing.assert_array_equal(rr, raw, err_msg=tr.where(obs=o, state=s))
                self.assertEqual(gid.dtype, np.int32)
                self.assertEqual(rr.dtype, np.int32)
                self.assertEqual(ti.dtype, np.int16)
                checked += 1
                rows += len(ids)
        self.assertGreater(checked, 600)
        self.assertGreater(rows, 10000)

    def test_fallback_rate_and_well_formed(self):
        n = len(self.big.status)
        csr = self.C.legal_from_moves(self.big, np.arange(n), self.tb)
        self.assertLessEqual((~csr.ok).sum() / n, 0.001)
        self.assertEqual(csr.offsets.dtype, np.int64)
        self.assertEqual(csr.offsets[0], 0)
        self.assertTrue((np.diff(csr.offsets) >= 0).all())
        self.assertTrue((np.diff(csr.offsets) <= 512).all())
        for j in range(n):
            gid, ti, rr = _slot(csr, j)
            self.assertTrue((np.diff(gid.astype(np.int64)) > 0).all())   # strictly ascending, no duplicates
            m = int(self.big.moves_off[j + 1] - self.big.moves_off[j])
            self.assertTrue(((rr >= 0) & (rr < m)).all())
            self.assertTrue(((gid >= 0) & (gid < self.spec.action_n)).all())

    def test_type_index_equals_network_bucketize(self):
        import torch

        from py_rl.cleanrl.cleanrl.action_types import action_type_table_for_action_space

        with mock.patch.dict(os.environ, dict(self.COACH)):
            table = action_type_table_for_action_space(self.spec.action_n, 11, 11)
        starts = torch.tensor([s for _, s, _ in table], dtype=torch.long)
        np.testing.assert_array_equal(starts.numpy(), self.tb.type_starts)
        csr = self.C.legal_from_moves(self.big, np.arange(len(self.big.status)), self.tb)
        want = (torch.bucketize(torch.from_numpy(csr.gid.astype(np.int64)), starts, right=True) - 1).numpy()
        np.testing.assert_array_equal(csr.type_idx.astype(np.int64), want)

    # --- batch hygiene ------------------------------------------------------------------------------------------

    def _ref(self):
        n = len(self.big.status)
        return [_slot(self.C.legal_from_moves(_subtick(self.big, [j]), np.array([0]), self.tb), 0) for j in range(n)]

    def _same(self, csr, slots, ref):
        for j, s in enumerate(slots):
            for got, want in zip(_slot(csr, j), ref[s]):
                np.testing.assert_array_equal(got, want)

    def test_hygiene_embed_permute_subset(self):
        ref = self._ref()                                       # each state alone (G=1)
        n = len(self.big.status)
        rng = np.random.default_rng(30001)
        # one state inside a 1024-slot tick (the others random states), selected alone and with everything
        fill = rng.integers(0, n, 1024)
        for s in rng.choice(n, 16, replace=False):
            pos = int(rng.integers(0, 1024))
            slots = fill.copy()
            slots[pos] = s
            ta = _subtick(self.big, slots)
            self._same(self.C.legal_from_moves(ta, np.array([pos]), self.tb), [s], ref)
            self._same(self.C.legal_from_moves(ta, np.arange(1024), self.tb), list(slots), ref)
        # permutation and subsets of the selection
        perm = rng.permutation(n)
        self._same(self.C.legal_from_moves(self.big, perm, self.tb), list(perm), ref)
        sub = np.sort(rng.choice(n, n // 3, replace=False))
        self._same(self.C.legal_from_moves(self.big, sub, self.tb), list(sub), ref)
        self._same(self.C.legal_from_moves(self.big, sub[::-1].copy(), self.tb), list(sub[::-1]), ref)
        empty = self.C.legal_from_moves(self.big, np.zeros(0, np.int64), self.tb)
        self.assertEqual(len(empty.offsets), 1)
        self.assertEqual(len(empty.gid), 0)

    def test_ragged_extremes(self):
        n = len(self.big.status)
        counts = np.diff(self.big.moves_off)
        csr = self.C.legal_from_moves(self.big, np.arange(n), self.tb)
        longest = int(np.argmax(np.diff(csr.offsets)))
        self.assertGreater(int(np.diff(csr.offsets)[longest]), 100)
        # a slot with no moves (a finished game) next to the longest list
        nomoves = _subtick(self.big, [longest])
        nomoves.moves_off = np.array([0, 0], np.int64)
        nomoves.moves = nomoves.moves[:0]
        out = self.C.legal_from_moves(nomoves, np.array([0]), self.tb)
        self.assertTrue(out.ok[0])
        self.assertEqual(int(out.offsets[-1]), 0)
        self.assertTrue((counts >= 0).all())
        # synthetic move lists: 511 / 512 / 513 distinct moves + EndTurn, and a duplicated row
        for k, want_ok in ((510, True), (511, True), (512, False)):
            ta = synthetic_moves(self.big, longest, k, self.names)
            out = self.C.legal_from_moves(ta, np.array([0]), self.tb)
            self.assertEqual(bool(out.ok[0]), want_ok, k)
            if want_ok:
                self.assertEqual(int(out.offsets[1]), k + 1)
            else:
                self.assertEqual(int(out.offsets[1]), 0)
        ta = synthetic_moves(self.big, longest, 20, self.names, duplicate=True)
        self.assertFalse(bool(self.C.legal_from_moves(ta, np.array([0]), self.tb).ok[0]))

    def test_registration_and_contract(self):
        ks = self.K.KernelSet.from_flag("catalog=vec")
        k = ks.get("catalog")
        self.assertEqual((k.name, k.impl), ("catalog", "vec"))
        self.assertTrue(self.K.registered("catalog", "legacy"))
        self.assertEqual(self.K.KernelSet.from_flag(None).choice["catalog"], "legacy")   # default stays legacy
        n = len(self.big.status)
        sel = np.random.default_rng(3).permutation(n)[:200]
        ctx = self.K.TickContext(tick=self.big, extras={"catalog_tables": self.tb})
        out = self.K.KernelOut.for_selection(n, sel)
        self.K.reset_stats()
        legal = self.C.run_catalog(ks, ctx, sel, out)
        self.assertIs(ctx.legal, legal)
        self.assertEqual(self.K.fallback_rate("catalog"), 0.0)
        direct = self.C.legal_from_moves(self.big, sel, self.tb)   # same order: output rows follow sel here
        for a, b in zip((legal.offsets, legal.gid, legal.type_idx, legal.raw_row),
                        (direct.offsets, direct.gid, direct.type_idx, direct.raw_row)):
            np.testing.assert_array_equal(a, b)

    def test_unsupported_settings_refuse_every_slot(self):
        from tools import arena_bot as ab

        n = len(self.big.status)
        sel = np.arange(n)
        base = self.C.legal_from_moves(self.big, sel, self.tb)
        # a village rule on: refused exactly where the viewer owns fewer than 2 (translated) cities
        spec = dataclasses.replace(self.spec, rules_off=tuple(r for r in self.spec.rules_off
                                                              if r != "village_forced_moves"))
        self.assertFalse(spec.supported())
        tb = self.C.CatalogTables.build(spec, self.names)
        out = self.C.legal_from_moves(self.big, sel, tb)
        # ... and a village tile (translated terrain OUR_VILLAGE) is visible
        trs = [ab.translate(self.C.turn_from_tick(self.big, j, self.names)) for j in sel]
        few = np.array([sum(1 for c in tr.obs["city"].values() if c["tribeID"] == 0) < 2 for tr in trs])
        # the proxy above is the wrapper's own condition (register_env: `_get_city_count(obs) < 2`, the tribe's
        # citiesID list) on every translated observation
        from pol_env.Tribes.py.register_env import TribesGymWrapper
        wrapper_few = np.array([TribesGymWrapper._get_city_count(None, tr.obs) < 2 for tr in trs])
        np.testing.assert_array_equal(few, wrapper_few)
        self.assertGreater(int(few.sum()), 0)
        self.assertGreater(int((~few).sum()), 0)
        vis = np.array([bool((np.asarray(tr.obs["board"]["terrain"]) == ab.OUR_VILLAGE).any()) for tr in trs])
        gated = few & vis
        self.assertGreater(int(gated.sum()), 0)
        self.assertGreater(int((~gated).sum()), 0)
        np.testing.assert_array_equal(out.ok, base.ok & ~gated)
        for j in np.flatnonzero(out.ok):
            for a, b in zip(_slot(out, j), _slot(base, j)):
                np.testing.assert_array_equal(a, b)
        # the unit-2 backtrack rule on: refused at turn counts 1 and 2 (and everywhere without turns)
        spec = dataclasses.replace(self.spec, rules_off=tuple(r for r in self.spec.rules_off if r != "unit2_backtrack"))
        tb = self.C.CatalogTables.build(spec, self.names)
        self.assertFalse(self.C.legal_from_moves(self.big, sel, tb).ok.any())
        turns = np.arange(n) % 5
        out = self.C.legal_from_moves(self.big, sel, tb, turns)
        np.testing.assert_array_equal(out.ok, base.ok & (turns != 1) & (turns != 2))
        spec = dataclasses.replace(self.spec, rg_filter=True)
        tb = self.C.CatalogTables.build(spec, self.names)
        out = self.C.legal_from_moves(self.big, np.arange(len(self.big.status)), tb)
        base = self.C.legal_from_moves(self.big, np.arange(len(self.big.status)), self.tb)
        self.assertGreater(int((~out.ok).sum()), 0)              # slots with a gather row now go to legacy
        for j in np.flatnonzero(out.ok):                         # the others are unchanged
            for a, b in zip(_slot(out, j), _slot(base, j)):
                np.testing.assert_array_equal(a, b)


def synthetic_moves(ta, slot, k, names, duplicate=False):
    """Slot `slot`'s board with a made-up move list: EndTurn plus k distinct Move rows (or 20 + a duplicate)."""
    kinds = names["kinds"]
    rows = [[kinds["EndTurn"], -1, -1, -1, -1, 0]]
    for s in range(121):
        for t in range(121):
            if s != t and len(rows) <= k:
                rows.append([kinds["Move"], s, t, -1, -1, 0])
    if duplicate:
        rows.append(list(rows[-1]))
    moves = np.array(rows, np.int32)
    one = _subtick(ta, [slot])
    one.moves_off = np.array([0, len(moves)], np.int64)
    one.moves = moves
    one.previews = np.zeros((len(moves), 4), np.int16)
    return one


@unittest.skipIf(EF is None or not RUN_JAVA, "needs engine_fast and POLYVISION_RUN_JAVA_TESTS=1 (JVM)")
class CatalogLegacyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.C, cls.K, cls.T, cls.COACH = _modules()
        with mock.patch.dict(os.environ, BATCHED_ENV):
            from tools.batched import replay_parity

        cls.R = replay_parity
        cls.sess = replay_parity.legacy_session()
        cls.enc = cls.sess.env.encoder
        cls.names = cls.sess.pe.engine_names(cls.sess.env.ef)
        cls.spec = cls.C.CatalogSpec.from_wrapper(cls.enc.wrapper)
        cls.tb = cls.C.CatalogTables.build(cls.spec, cls.names)
        cls.traces = [t for s in _trace_sets() for t in cls.T.iter_traces(s)]

    @classmethod
    def tearDownClass(cls):
        cls.R.close_legacy_session()

    def test_wrapper_spec_equals_env_spec(self):
        self.assertEqual(self.spec, self.C.CatalogSpec.from_env(environ=dict(self.COACH)))

    def test_every_state_vec_equals_legacy(self):
        states = learner = 0
        for tr in self.traces:
            ta = _tick(tr)
            n = tr.n_states
            csr = self.C.legal_from_moves(ta, np.arange(n), self.tb)
            te = np.array([int(tr["s_turns_ended"][s][int(tr["s_scalars"][s][0])]) for s in range(n)])
            leg = self.C.legacy_legal(ta, np.arange(n), self.enc, self.names, turns_ended=te,
                                      type_starts=self.tb.type_starts)
            for s in range(n):
                self.assertTrue(csr.ok[s], tr.where(state=s))
                for a, b in zip(_slot(csr, s), _slot(leg, s)):
                    np.testing.assert_array_equal(a, b, err_msg=tr.where(state=s))
                states += 1
            injected = set(int(i) for i in tr.meta.get("injected_obs", []) or [])
            for o in range(len(tr["o_state"])):
                if o in injected:
                    continue
                ids, raw = _recorded(tr, o)
                gid, _ti, rr = _slot(leg, int(tr["o_state"][o]))
                np.testing.assert_array_equal(gid, ids, err_msg=tr.where(obs=o))
                np.testing.assert_array_equal(rr, raw, err_msg=tr.where(obs=o))
                learner += 1
        self.assertGreater(states, 1300)
        self.assertGreater(learner, 600)

    def _session(self):
        s = self.sess
        return s.pe, s.env, s.league, s.have_champion

    def test_fuzz_batch(self):
        from tools.batched.fuzz_catalog import fuzz_batch

        res = fuzz_batch(FUZZ, G=32, workers=2, seed0=31000 + 7919, session=self._session(), log_every=1e9)
        self.assertGreaterEqual(res["compared"], FUZZ * 0.99)
        self.assertLessEqual(res["fallback"], max(0, int(0.001 * res["decisions"])))

    def test_fuzz_env(self):
        from tools.batched.fuzz_catalog import fuzz_env

        res = fuzz_env(max(300, FUZZ // 4), seed0=32000 + 7919, session=self._session(), log_every=1e9)
        self.assertGreater(res["compared"], 0)
        self.assertLessEqual(res["fallback"], max(0, int(0.001 * res["decisions"])))

    def test_synthetic_rows_every_family(self):
        """Made-up move lists on trace boards: every engine kind, geometry edge (-1 source / target) and option,
        mind benders planted, so the families the played games never reach (CONVERT, HEAL_OTHERS, DESTROY,
        BREAK_PEACE, ...) are compared too."""
        from tools.batched.fuzz_catalog import fuzz_synthetic

        res = fuzz_synthetic(self.traces, max(300, FUZZ // 10), seed=33000 + 7919, session=self._session())
        self.assertGreater(res["compared"], 0.8 * res["states"])
        for fam in ("END_TURN", "MOVE", "ATTACK", "CONVERT", "CAPTURE", "TRAIN", "RESEARCH_TECH", "LEVEL_UP",
                    "EXAMINE", "RECOVER", "DISBAND", "HEAL_OTHERS", "MAKE_VETERAN", "DESTROY", "BREAK_PEACE",
                    "BUILD", "BUILD_ROAD", "RESOURCE_GATHERING"):
            self.assertGreater(res["families"].get(fam, 0), 0, fam)

    def _run(self, ta, sel, tb):
        ks = self.K.KernelSet.from_flag("catalog=vec")
        ctx = self.K.TickContext(tick=ta, extras={"catalog_tables": tb, "encoder": self.enc,
                                                  "engine_names": self.names})
        out = self.K.KernelOut.for_selection(len(ta.status), sel)
        return self.C.run_catalog(ks, ctx, sel, out)

    def test_fallback_to_legacy(self):
        tr = self.traces[0]
        big = _tick(tr)
        n = tr.n_states
        # the resource-gather filter on: the vec kernel refuses those slots, the legacy kernel (with the same
        # wrapper setting) fills them in; with the filter off in the wrapper the result equals the vec lists
        tb = self.C.CatalogTables.build(dataclasses.replace(self.spec, rg_filter=True), self.names)
        self.K.reset_stats()
        legal = self._run(big, np.arange(n), tb)
        ref = self.C.legal_from_moves(big, np.arange(n), self.tb)
        for a, b in zip((legal.offsets, legal.gid, legal.raw_row, legal.type_idx),
                        (ref.offsets, ref.gid, ref.raw_row, ref.type_idx)):
            np.testing.assert_array_equal(a, b)
        # 512 + EndTurn rows: legacy raises its own error through the fallback; 511 + EndTurn is the cap
        longest = int(np.argmax(np.diff(big.moves_off)))
        ok = synthetic_moves(big, longest, 511, self.names)
        legal = self._run(ok, np.array([0]), self.tb)
        leg = self.C.legacy_legal(ok, np.array([0]), self.enc, self.names, type_starts=self.tb.type_starts)
        self.assertEqual(int(legal.offsets[1]), 512)
        np.testing.assert_array_equal(legal.gid, leg.gid)
        np.testing.assert_array_equal(legal.raw_row, leg.raw_row)
        over = synthetic_moves(big, longest, 512, self.names)
        with self.assertRaisesRegex(RuntimeError, "max_legal_actions"):
            self._run(over, np.array([0]), self.tb)
        self.assertGreater(self.K.STATS["catalog"]["fallback"], 0)


if __name__ == "__main__":
    unittest.main()
