"""Kernel M5e, polybots_extra group `actions` (pol_env/Tribes/py/batched/kernels/pbx/actions.py): the vec kernel is
bitwise equal (np.array_equal plus equal bytes, so signed zeros count) to the legacy per-game code.

- golden traces: every state of every committed trace (both seats: the mover of each state), the vec kernel run once
  per trace on all its states, against translate + polybots_extra.actions.compute; and every attach point against
  the planes / scalars / legal columns the trace recorded. POLYVISION_BATCHED_PBX_TRACE_SETS (comma-separated trace
  directories, e.g. the `full` and `edge` sets) adds more trace sets.
- fuzz: real games on an EngineBatch (random, attack-biased, rush, scripted mind-bender and, with
  KEVINZ_CHAMPION_WEIGHTS, champion players; both seats; map seeds >= 31000) plus mutated copies of their states
  (tools/batched/fuzz_pbx_actions.py). POLYVISION_PBX_ACTIONS_FUZZ sets the number of real decisions (default 1500;
  the 100k run is the script's, see docs/batched-pipeline/m5e-pbx-actions.md).
- batch hygiene: one slot inside G=1024 equals G=1, permutations, subsets, ragged extremes (no legal action, only
  END_TURN, >= 512 legal rows, no visible enemy, 9 owned cities, over 9: the fallback).
- finite outputs; fallback rate <= 0.1% on real states; the dispatcher (KernelSet.run) with pbx.actions=vec writes
  the same obs and legal columns as the legacy kernel, the over-9-cities slots through the legacy fallback.

    .venv/bin/python -m pytest -q pol_env/Tribes/py/tests/test_batched_pbx_actions.py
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
SMOKE = REPO_ROOT / "pol_env/Tribes/py/tests/data/batched/smoke"


def _engine_ok():
    try:
        import engine_fast  # noqa: F401
    except ImportError:
        return False
    return True


def setUpModule():
    if not _engine_ok():
        raise unittest.SkipTest("engine_fast is not installed")
    global V, K, FZ, T, spec, ab
    with mock.patch.dict(os.environ, BATCHED_ENV):
        V = importlib.import_module("pol_env.Tribes.py.batched.kernels.pbx.actions")
        K = importlib.import_module("pol_env.Tribes.py.batched.kernels")
        spec = importlib.import_module("pol_env.Tribes.py.batched.spec")
    FZ = importlib.import_module("tools.batched.fuzz_pbx_actions")
    T = importlib.import_module("tools.batched.traces")
    ab = importlib.import_module("tools.arena_bot")


def same_bytes(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes()


def trace_sets():
    sets = [SMOKE]
    extra = os.environ.get("POLYVISION_BATCHED_PBX_TRACE_SETS", "")
    sets += [Path(p) for p in extra.split(",") if p.strip()]
    return sets


def trace_states(trace):
    """(tiles, scalars, moves, players, tech) of every state of a trace."""
    d = trace.data
    return [(d["s_tiles"][s], d["s_scalars"][s], trace.state_moves(s), d["s_players"][s], d["s_tech"][s])
            for s in range(trace.n_states)]


def run_vec(tick, sel):
    return V.compute_arrays(tick.tiles, tick.scalars, tick.moves_off, tick.moves, sel, tick.names)


def legacy_of(tick, slot):
    return V.legacy_turn(V.slot_turn(SimpleNamespace(tick=tick, games=None, extras={}), slot))


def slot_equal(res, i, other, j):
    """Row i of result `res` equals row j of result `other` (planes, scalars, legal rows, engine rows, ok)."""
    a, b = int(res.legal_off[i]), int(res.legal_off[i + 1])
    c, d = int(other.legal_off[j]), int(other.legal_off[j + 1])
    return (same_bytes(res.planes[i], other.planes[j]) and same_bytes(res.scalars[i], other.scalars[j])
            and same_bytes(res.legal[a:b], other.legal[c:d]) and np.array_equal(res.legal_row[a:b],
                                                                                 other.legal_row[c:d])
            and bool(res.ok[i]) == bool(other.ok[j]))


def assert_legacy_equal(test, res, i, tick, slot, where):
    pl, sc, lg, ai = legacy_of(tick, slot)
    a, b = int(res.legal_off[i]), int(res.legal_off[i + 1])
    test.assertTrue(same_bytes(np.asarray(pl, np.float32), res.planes[i]), f"planes differ at {where}")
    test.assertTrue(same_bytes(np.asarray(sc, np.float32), res.scalars[i]), f"scalars differ at {where}")
    test.assertTrue(same_bytes(np.asarray(lg, np.float32), res.legal[a:b]), f"legal rows differ at {where}")
    test.assertTrue(np.array_equal(ai, res.legal_row[a:b]), f"legal engine rows differ at {where}")


def finite(res):
    return np.isfinite(res.planes).all() and np.isfinite(res.scalars).all() and np.isfinite(res.legal).all()


def owned_cities(tick, names):
    P = {n: i for i, n in enumerate(names["tile_planes"])}
    t = np.asarray(tick.tiles).astype(np.int64)
    me = np.asarray(tick.scalars)[:, 0].astype(np.int64)
    ex = t[:, P["explored"]] == 1
    imp, ow, ru = t[:, P["improvement"]], t[:, P["owner"]], t[:, P["ruling_city"]]
    cgm = ex & (imp == 1) & (ow > 0) & ((ru < 0) | (ru == np.arange(t.shape[2])))
    enemy = ex & (t[:, P["unit_kind"]] > 0) & (t[:, P["unit_owner"]] > 0) & (t[:, P["unit_owner"]] != me[:, None])
    return (cgm & (ow == me[:, None])).sum(1), enemy.any(1)


def with_owned_cities(state, names, k):
    """A copy of a state where the mover owns exactly k visible cities (cities added on explored empty tiles)."""
    P = {n: i for i, n in enumerate(names["tile_planes"])}
    t = np.array(state[0], np.int16, copy=True)
    me = int(state[1][0])
    tick = FZ.stack_states([state], names)
    have = int(owned_cities(tick, names)[0][0])
    free = [e for e in range(t.shape[1]) if t[P["explored"], e] == 1 and t[P["improvement"], e] == 0]
    for e in free[:max(0, k - have)]:
        t[P["improvement"], e] = ab.IMPROVEMENT_CITY
        t[P["owner"], e] = me
        t[P["ruling_city"], e] = e
        t[P["improvement_level"], e] = 2
        t[P["city_progress"], e] = 1
    return (t,) + tuple(state[1:])


class Pool:
    """The smoke trace states plus mutated and extreme copies of them (built once)."""
    _states = None

    @classmethod
    def get(cls):
        if cls._states is None:
            names, states = None, []
            for tr in T.iter_traces(SMOKE):
                names = tr.names()
                states += trace_states(tr)
            rng = np.random.default_rng(30123)
            base = list(states)
            for j in rng.choice(len(base), size=400, replace=False):
                s = base[int(j)]
                states.append(FZ.mutate(s[0], s[1], s[2], names, rng) + (s[3], s[4]))
            mid = [s for s in base if len(s[2]) > 40][:8]
            for s in mid:
                states += [with_owned_cities(s, names, 9), with_owned_cities(s, names, 10)]
            cls._states = (states, names)
        return cls._states


class RegistrationTest(unittest.TestCase):
    def test_registered_and_selectable(self):
        self.assertTrue(K.registered("pbx.actions", "vec"))
        self.assertTrue(K.registered("pbx.actions", "legacy"))
        ks = K.KernelSet.from_flag("pbx.actions=vec")
        self.assertEqual(ks.get("pbx.actions").impl, "vec")
        self.assertEqual(K.KernelSet.from_flag().get("pbx.actions").impl, "legacy")   # default stays legacy

    def test_slices_match_the_contract(self):
        names = spec._CHANNEL_NAMES["pbx_planes"]
        p0 = (V.OBS_PLANES.start - spec.PBX_OBS.start) // spec.NT
        self.assertEqual(names[p0:p0 + V.N_PLANES], tuple(f"actions.{n}" for n in V.A.PLANES))
        s0 = V.OBS_SCALARS.start - spec.PBX_SCALARS.start
        self.assertEqual(spec._CHANNEL_NAMES["pbx_scalars"][s0:s0 + V.N_SCALARS],
                         tuple(f"actions.{n}" for n in V.A.SCALARS))
        self.assertEqual(spec.LEGAL_COLS[V.LEGAL_COLS], tuple(f"pbx.actions.{n}" for n in V.A.LEGAL))


class GoldenTraceTest(unittest.TestCase):
    def test_every_state_and_attach_point(self):
        n_states = n_attach = n_rows = not_ok = 0
        for ts in trace_sets():
            for tr in T.iter_traces(ts):
                names = tr.names()
                tick = FZ.stack_states(trace_states(tr), names)
                sel = np.arange(tr.n_states)
                res = run_vec(tick, sel)
                self.assertTrue(finite(res), tr.where())
                for s in sel.tolist():
                    n_states += 1
                    if not res.ok[s]:
                        not_ok += 1
                        continue
                    assert_legacy_equal(self, res, s, tick, s, tr.where(state=s))
                    n_rows += int(res.legal_off[s + 1] - res.legal_off[s])
                # the values the trace recorded at its attach points (learner and snapshot roles)
                ps, ss, ls = V._P0, V._S0, V._L0
                n_pbx = spec.PBX_OBS.stop - spec.PBX_OBS.start
                for a in range(len(tr["a_state"])):
                    s = int(tr["a_state"][a])
                    if not res.ok[s]:
                        continue
                    n_attach += 1
                    planes = tr.sparse_vec("a_planes", a, n_pbx).reshape(-1, 11, 11)
                    lo, hi = int(res.legal_off[s]), int(res.legal_off[s + 1])
                    where = tr.where(attach=a, state=s)
                    self.assertTrue(same_bytes(planes[ps:ps + V.N_PLANES], res.planes[s]), f"planes at {where}")
                    self.assertTrue(same_bytes(tr["a_scalars"][a][ss:ss + V.N_SCALARS], res.scalars[s]),
                                    f"scalars at {where}")
                    self.assertTrue(same_bytes(np.ascontiguousarray(tr.csr("a_legal", a)[:, ls:ls + V.N_LEGAL]),
                                               res.legal[lo:hi]), f"legal at {where}")
        self.assertGreater(n_attach, 500)
        self.assertLessEqual(not_ok, 0.001 * n_states)
        print(f"\n[pbx.actions golden] {n_states} states, {n_rows} legal rows, {n_attach} attach points, "
              f"{not_ok} fallbacks")


class FuzzTest(unittest.TestCase):
    def test_real_and_synthetic(self):
        n = int(os.environ.get("POLYVISION_PBX_ACTIONS_FUZZ", "1500"))
        out = FZ.run(decisions=n, G=16, workers=1, synthetic=2, max_game_decisions=400)
        for k in ("real", "synthetic"):
            r = out[k]
            self.assertEqual(r["mismatches"], 0, f"{k}: {r['first_mismatches']}")
            self.assertEqual(r["nonfinite"], 0, k)
            self.assertEqual(r["legacy_raised"], 0, f"{k}: {r['first_mismatches']}")
        self.assertGreaterEqual(out["real"]["states"], n)
        self.assertLessEqual(out["real"]["fallback_rate"], 0.001)
        self.assertGreater(out["synthetic"]["not_ok_fallback"], 0)   # the over-9-cities mutation is exercised
        print(f"\n[pbx.actions fuzz] real {out['real']['states']} decisions, synthetic {out['synthetic']['states']}, "
              f"0 mismatches, real fallbacks {out['real']['not_ok_fallback']}")


class HygieneTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        states, names = Pool.get()
        cls.names = names
        rng = np.random.default_rng(30321)
        idx = rng.permutation(np.resize(np.arange(len(states)), max(1024, len(states))))[:1024]
        cls.big = FZ.stack_states([states[i] for i in idx], names)
        cls.all_tick = FZ.stack_states(states, names)
        cls.res = run_vec(cls.big, np.arange(1024))

    def test_embedding_one_slot_of_1024_equals_g1(self):
        for i in list(range(0, 1024, 37)) + [1023]:
            one = run_vec(self.big, np.array([i]))
            self.assertTrue(slot_equal(self.res, i, one, 0), f"slot {i}")

    def test_permutation_and_subset(self):
        rng = np.random.default_rng(30322)
        perm = rng.permutation(1024)
        pr = run_vec(self.big, perm)
        for j in range(0, 1024, 7):
            self.assertTrue(slot_equal(self.res, int(perm[j]), pr, j), f"perm position {j}")
        for size in (1, 2, 63, 64, 513):
            sub = np.sort(rng.choice(1024, size=size, replace=False))
            sr = run_vec(self.big, sub)
            for j in range(size):
                self.assertTrue(slot_equal(self.res, int(sub[j]), sr, j), f"subset {size} position {j}")
        dup = np.array([5, 5, 900, 5])   # a slot selected twice gives the same rows twice
        dr = run_vec(self.big, dup)
        self.assertTrue(slot_equal(dr, 0, dr, 1) and slot_equal(dr, 0, dr, 3))

    def test_ragged_extremes_against_legacy(self):
        tick = self.all_tick
        res = run_vec(tick, np.arange(len(tick.scalars)))
        self.assertTrue(finite(res))
        n = np.diff(res.legal_off)
        cities, enemy = owned_cities(tick, self.names)
        cats = {"no legal action": n == 0, "only END_TURN": (n == 1) & (res.scalars[:, V._SI["only_end_turn"]] == 1),
                ">= 512 legal rows": n >= 512, "no visible enemy": ~enemy, "9 owned cities": cities == 9,
                "over 9 owned cities": cities > 9}
        for name, mask in cats.items():
            hits = np.flatnonzero(mask if name == "over 9 owned cities" else mask & (cities <= 9))
            self.assertGreater(len(hits), 0, f"no state with {name}")
            for i in hits[:40].tolist():
                if name == "over 9 owned cities":
                    self.assertFalse(res.ok[i], f"{name}: slot {i} must fall back")
                    continue
                self.assertTrue(res.ok[i], f"{name}: slot {i}")
                assert_legacy_equal(self, res, i, tick, i, f"{name}, state {i}")
                one = run_vec(tick, np.array([i]))
                self.assertTrue(slot_equal(res, i, one, 0), f"{name}: G=1, state {i}")
        self.assertEqual(int((~res.ok).sum()), int((cities > 9).sum()))

    def test_every_pool_state_against_legacy(self):
        tick = self.all_tick
        res = run_vec(tick, np.arange(len(tick.scalars)))
        for i in np.flatnonzero(res.ok).tolist():
            assert_legacy_equal(self, res, i, tick, i, f"pool state {i}")


class DispatcherTest(unittest.TestCase):
    def test_kernelset_vec_with_fallback_equals_legacy(self):
        states, names = Pool.get()
        rng = np.random.default_rng(30444)
        pick = rng.choice(len(states), size=300, replace=False).tolist()
        over = [i for i in range(len(states)) if i not in pick][-8:]   # the forced 10-city states are at the end
        tick = FZ.stack_states([states[i] for i in pick + over], names)
        G = len(tick.scalars)
        sel = rng.permutation(G)[: G - 3]          # not every slot, in a shuffled order
        ctx = SimpleNamespace(tick=tick, games=None, extras={"engine_names": names}, legal=None, state=None,
                              role=None)
        # a LegalCSR per output row with the slot's legal rows in a shuffled order (as gid order would be)
        res = run_vec(tick, sel)
        offs, raw = [0], []
        for r in range(len(sel)):
            pl, sc, lg, ai = legacy_of(tick, int(sel[r]))
            raw.extend(rng.permutation(ai).tolist())
            offs.append(len(raw))
        offs = np.asarray(offs, np.int64)
        R = int(offs[-1])
        ctx.legal = K.LegalCSR(offsets=offs, gid=np.arange(R, dtype=np.int32), type_idx=np.zeros(R, np.int16),
                               raw_row=np.asarray(raw, np.int32), ok=np.ones(len(sel), bool))
        outs = {}
        for flag in ("pbx.actions=legacy", "pbx.actions=vec"):
            K.reset_stats()
            out = K.KernelOut.for_selection(G, sel, obs=np.zeros((len(sel), spec.OBS_DIM), np.float32),
                                            feats=np.zeros((R, spec.LEGAL_FEAT_DIM), np.float32))
            ok = K.KernelSet.from_flag(flag).run("pbx.actions", ctx, sel, out)
            self.assertTrue(ok.all())
            outs[flag] = (out, dict(K.STATS["pbx.actions"]))
        lo, ls = outs["pbx.actions=legacy"]
        vo, vs = outs["pbx.actions=vec"]
        self.assertTrue(same_bytes(lo.obs, vo.obs))
        self.assertTrue(same_bytes(lo.feats, vo.feats))
        expect = int((~res.ok).sum())
        self.assertGreater(expect, 0)
        self.assertEqual(vs["fallback"], expect)
        self.assertEqual(ls["fallback"], 0)
        # only the actions slices were written
        mask = np.zeros(spec.OBS_DIM, bool)
        mask[V.OBS_PLANES] = mask[V.OBS_SCALARS] = True
        self.assertFalse(vo.obs[:, ~mask].any())
        cmask = np.zeros(spec.LEGAL_FEAT_DIM, bool)
        cmask[V.LEGAL_COLS] = True
        self.assertFalse(vo.feats[:, ~cmask].any())

    def test_csr_row_not_translated_is_not_ok(self):
        states, names = Pool.get()
        s = next(s for s in states[:200] if len(s[2]) > 5)
        tick = FZ.stack_states([s, s], names)
        res = run_vec(tick, np.arange(2))
        bogus = int(len(s[2]) + 50)                # an engine row the slot does not have
        rows0 = res.legal_row[res.legal_off[0]:res.legal_off[1]]
        offs = np.array([0, len(rows0), len(rows0) + 1], np.int64)
        vals, found = res.gather(offs, np.concatenate((rows0, [bogus])))
        self.assertTrue(found[0])
        self.assertFalse(found[1])
        self.assertTrue(same_bytes(vals[:len(rows0)], res.legal[res.legal_off[0]:res.legal_off[1]]))


if __name__ == "__main__":
    unittest.main()
