"""M5c (batched-pipeline plan): the vec privileged kernel equals the legacy env's privileged observation.

Legacy (polybots_env._info): merge_views(learner turn, other seat's turn) -> translate(with_moves=False) ->
WrapperEncoder.array; the polybots_extra block stays zero. Gate: the full float32 [22423] row, np.array_equal and
equal bytes:
- every fresh privileged observation of every committed golden trace (what the legacy env returned);
- the JVM-free oracle (batched_obs_oracle.StubEncoder + polybots_env.merge_views) on every trace state of both
  seats, and on randomly perturbed pairs of views (both views perturbed independently, so hidden tiles and unseen
  units of every kind are exercised);
- merge_tiles equals merge_views on the full 29 planes;
- batch hygiene: one slot inside G=1024 equals G=1, permutation, subset, g=1 and g=1024; finite; full rows written
  (the pbx block zero); the dispatcher's legacy fallback on a > 9-city merged view.
- POLYVISION_RUN_JAVA_TESTS=1: the live fuzz on a short run (tools/batched/fuzz_base_obs.py checks both kernels).

    POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots .venv/bin/python -m pytest \\
        pol_env/Tribes/py/tests/test_batched_privileged.py
"""

import json
import os
import subprocess
import sys
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import batched_obs_oracle as O  # noqa: E402

K, B, PV, spec = O.kernels()
RUN_JAVA = os.environ.get("POLYVISION_RUN_JAVA_TESTS") == "1"


def bits_equal(a, b) -> bool:
    a, b = np.ascontiguousarray(a, np.float32), np.ascontiguousarray(b, np.float32)
    return a.shape == b.shape and np.array_equal(a, b) and a.tobytes() == b.tobytes()


def legacy_row(enc, ta, other, i, turns, names):
    return PV.legacy_privileged_vector(enc, B.slot_turn(ta, int(i), names), PV.slot_other_turn(other, int(i), names),
                                       int(turns))


def run_vec(ta, other, sel, turns):
    out = np.zeros((len(sel), spec.OBS_DIM), np.float32)
    ok = PV.privileged(ta, other, np.asarray(sel), out, np.asarray(turns))
    return out, ok


class PrivilegedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.golden = O.golden()
        cls.names = O.names()
        cls.enc = O.StubEncoder()
        cls.states, cls.others, cls.turns = O.stacked_states()

    def test_golden_traces(self):
        n = 0
        for tr, ta, other, o_s, o_t in self.golden:
            fresh = np.flatnonzero(tr["o_returned"] & tr["o_priv_fresh"])
            out, ok = run_vec(ta, other, o_s[fresh], o_t[fresh])
            self.assertTrue(ok.all())
            for k, o in enumerate(fresh):
                self.assertTrue(bits_equal(tr.sparse_vec("o_priv", int(o), spec.OBS_DIM), out[k]),
                                tr.where(obs=int(o)))
                n += 1
        self.assertGreater(n, 500)

    def test_merge_tiles_equals_merge_views(self):
        from pol_env.Tribes.py.polybots_env import merge_views

        ta, other = self.states, self.others
        n = len(self.turns)
        M = PV.merge_tiles(ta.tiles, other.tiles, other.scalars[:, 0])
        for i in range(n):
            ref = merge_views(B.slot_turn(ta, i, self.names), PV.slot_other_turn(other, i, self.names)).tiles
            self.assertTrue(np.array_equal(ref, M[i]), f"state {i}")
        sel = np.arange(n)
        self.assertTrue(np.array_equal(PV.merged_planes(ta.tiles, other.tiles, sel, other.scalars[:, 0]),
                                       B.gather_planes(M, sel)))

    def test_every_trace_state_both_seats(self):
        ta, other, turns = self.states, self.others, self.turns
        sel = np.arange(len(turns))
        out, ok = run_vec(ta, other, sel, turns)
        self.assertTrue(ok.all())
        for i in sel:
            self.assertTrue(bits_equal(legacy_row(self.enc, ta, other, i, turns[i], self.names), out[i]), f"state {i}")

    def _random_check(self, n, seed, own_cities=(0, 1)):
        from pol_env.Tribes.py.polybots_env import merge_views
        from tools import arena_bot as ab

        rng = np.random.default_rng(seed)
        src = rng.integers(0, len(self.turns), n)
        st, ot = self.states, self.others
        tiles = np.stack([O.perturb(st.tiles[i], rng, 0.05, own_cities=int(rng.integers(*own_cities)),
                                    me=int(st.scalars[i, 0])) for i in src])
        otiles = np.stack([O.perturb(ot.tiles[i], rng, 0.05, own_cities=int(rng.integers(*own_cities)),
                                     me=int(ot.scalars[i, 0])) for i in src])
        meta = [O.perturb_meta(st.scalars[i], st.players[i], st.tech[i], rng) for i in src]
        ta = SimpleNamespace(tiles=tiles, scalars=np.stack([m[0] for m in meta]),
                             players=np.stack([m[1] for m in meta]), tech=np.stack([m[2] for m in meta]))
        oscal = ot.scalars[src].copy()
        oscal[:, 0] = np.where(rng.random(n) < 0.9, 3 - ta.scalars[:, 0], rng.integers(0, 4, n))
        other = SimpleNamespace(tiles=otiles, scalars=oscal, players=ot.players[src], tech=ot.tech[src])
        turns = rng.integers(0, 26, n)
        out, ok = run_vec(ta, other, np.arange(n), turns)
        checked = capped = 0
        for i in range(n):
            merged = merge_views(B.slot_turn(ta, i, self.names), PV.slot_other_turn(other, i, self.names))
            tr = ab.translate(merged, int(turns[i]), with_moves=False)
            if not ok[i]:
                self.assertIn("owned_city_over_cap", tr.notes, f"unexplained fallback at random pair {i}")
                capped += 1
                continue
            ref = self.enc.array(tr.obs, int(turns[i]))
            self.assertTrue(bits_equal(ref, out[i]), f"random pair {i} (seed {seed})")
            self.assertTrue(np.isfinite(out[i]).all())
            checked += 1
        return checked, capped

    def test_random_pairs(self):
        checked, capped = self._random_check(2000, 30201)
        self.assertGreater(checked, 1900)

    def test_random_pairs_many_cities(self):
        checked, capped = self._random_check(800, 30202, own_cities=(3, 8))
        self.assertGreater(checked, 200)
        self.assertGreater(capped, 20)

    def test_batch_hygiene_and_full_rows(self):
        ta, other, turns = self.states, self.others, self.turns
        n = len(turns)
        rng = np.random.default_rng(30203)
        single = np.zeros((n, spec.OBS_DIM), np.float32)
        for i in range(n):
            sl = slice(i, i + 1)
            PV.privileged(SimpleNamespace(tiles=ta.tiles[sl], scalars=ta.scalars[sl], players=ta.players[sl],
                                          tech=ta.tech[sl]),
                          SimpleNamespace(tiles=other.tiles[sl], scalars=other.scalars[sl]), np.array([0]),
                          single[sl], turns[sl])
        G = 1024
        idx = rng.integers(0, n, G)
        big = SimpleNamespace(tiles=ta.tiles[idx], scalars=ta.scalars[idx], players=ta.players[idx], tech=ta.tech[idx])
        bo = SimpleNamespace(tiles=other.tiles[idx], scalars=other.scalars[idx])
        bt = turns[idx]
        for slot in rng.choice(G, 40, replace=False):
            out = np.zeros((1, spec.OBS_DIM), np.float32)
            PV.privileged(big, bo, np.array([slot]), out, bt[slot:slot + 1])
            self.assertTrue(bits_equal(out[0], single[idx[slot]]))
        out = np.full((G, spec.OBS_DIM), np.nan, np.float32)        # every column is written
        PV.privileged(big, bo, np.arange(G), out, bt)
        self.assertTrue(bits_equal(out, single[idx]))
        self.assertTrue((out[:, spec.PBX_OBS] == 0).all() and (out[:, spec.PBX_SCALARS] == 0).all())
        perm = rng.permutation(G)
        outp = np.zeros((G, spec.OBS_DIM), np.float32)
        PV.privileged(big, bo, perm, outp, bt[perm], rows=perm[::-1].copy())
        self.assertTrue(bits_equal(outp[perm[::-1]], single[idx[perm]]))
        sub = np.sort(rng.choice(G, 51, replace=False))
        outs = np.zeros((51, spec.OBS_DIM), np.float32)
        PV.privileged(big, bo, sub, outs, bt[sub])
        self.assertTrue(bits_equal(outs, single[idx[sub]]))

    def test_kernel_dispatch_and_fallback(self):
        ta, other, turns = self.states, self.others, self.turns
        G = 16
        sl = slice(0, G)
        tiles = ta.tiles[sl].copy()
        me = int(ta.scalars[5, 0])
        tiles[5, 0] = 1; tiles[5, 4, :11] = 1; tiles[5, 6, :11] = me; tiles[5, 8, :11] = np.arange(11)
        tick = SimpleNamespace(tiles=tiles, scalars=ta.scalars[sl], players=ta.players[sl], tech=ta.tech[sl])
        oth = SimpleNamespace(tiles=other.tiles[sl], scalars=other.scalars[sl], players=other.players[sl],
                              tech=other.tech[sl])
        K.reset_stats()
        ks = K.KernelSet.from_flag("all=legacy,privileged=vec")
        ctx = K.TickContext(tick=tick, extras={"names": self.names, "encoder": self.enc, "turns": turns[sl],
                                                "other": oth})
        sel = np.array([9, 5, 2, 14, 0], np.int64)
        out = K.KernelOut.for_selection(G, sel, priv=np.zeros((len(sel), spec.OBS_DIM), np.float32))
        ks.run("privileged", ctx, sel, out)
        self.assertEqual(K.STATS["privileged"]["fallback"], 1)
        for r, s in enumerate(sel):
            self.assertTrue(bits_equal(legacy_row(self.enc, tick, oth, s, turns[s], self.names), out.priv[r]))

    @unittest.skipUnless(RUN_JAVA, "POLYVISION_RUN_JAVA_TESTS=1 starts the legacy env (JVM)")
    def test_live_fuzz_short(self):
        env = dict(os.environ, **O.BATCHED_ENV)
        p = subprocess.run([sys.executable, str(O.REPO_ROOT / "tools/batched/fuzz_base_obs.py"), "--decisions",
                            os.environ.get("POLYVISION_M5C_FUZZ_DECISIONS", "3000"), "--seed", "38500"],
                           env=env, cwd=str(O.REPO_ROOT), capture_output=True, text=True)
        body = p.stdout[p.stdout.index("{"):]
        st = json.loads(body)
        self.assertEqual(p.returncode, 0, body[-3000:] + p.stderr[-2000:])
        self.assertEqual(st["priv_mismatch"], 0)
        self.assertGreaterEqual(st["priv_checked"], 3000)


if __name__ == "__main__":
    unittest.main()
