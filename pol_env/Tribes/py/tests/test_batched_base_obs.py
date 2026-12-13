"""M5c (batched-pipeline plan): the vec base_obs kernel equals the legacy per-game observation code.

Gate (np.array_equal and equal bytes on every base column: planes [0, 7139) and scalars [22022, 22183)):
- every learner observation point of every committed golden trace, against the vector the legacy env returned;
- the JVM-free oracle (TribesGymWrapper._dict_to_array on a wrapper made with __new__, batched_obs_oracle) on
  every trace state of both seats, and on randomly perturbed states with ids outside every table, cities by the
  ruling rule, 9 cities, zero enemies, full fog, unknown unit kinds, homes off the board;
- batch hygiene: one slot inside G=1024 equals G=1, any permutation, any subset, g=1 and g=1024 (ragged);
- outputs finite; only the base columns are written; ok=False exactly where the legacy caps cities (> 9) or
  would raise (a ruling index off the board), and the dispatcher's legacy fallback fills those slots;
- fallback rate 0 on the golden traces (gate: <= 0.1%).
- POLYVISION_RUN_JAVA_TESTS=1: the live fuzz (tools/batched/fuzz_base_obs.py, real wrapper, random / rush /
  champion opponents, both seats) on a short run; the >= 100k-decision gate run is documented in
  docs/batched-pipeline/m5c-base-obs.md.

    POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots .venv/bin/python -m pytest \\
        pol_env/Tribes/py/tests/test_batched_base_obs.py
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
MASK = B.base_columns()


def bits_equal(a, b) -> bool:
    a, b = np.ascontiguousarray(a, np.float32), np.ascontiguousarray(b, np.float32)
    return a.shape == b.shape and np.array_equal(a, b) and a.tobytes() == b.tobytes()


def legacy_rows(enc, ta, sel, turns, names):
    return np.stack([B.legacy_vector(enc, B.slot_turn(ta, int(i), names), int(t)) for i, t in zip(sel, turns)])


def run_vec(ta, sel, turns, G=None):
    out = np.zeros((len(sel), spec.OBS_DIM), np.float32)
    ok = B.base_obs(ta, np.asarray(sel), out, np.asarray(turns))
    return out, ok


class BaseObsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.golden = O.golden()
        cls.names = O.names()
        cls.enc = O.StubEncoder()
        cls.states, cls.others, cls.turns = O.stacked_states()

    def test_layout_and_names(self):
        for tr, *_ in self.golden:
            B.check_names(tr.names())
        self.assertEqual(B.PLANES_END, 7139)
        self.assertEqual((B.SCAL.start, B.SCAL.stop), (22022, 22183))
        self.assertEqual(int(MASK.sum()), 7139 + 161)
        self.assertEqual(B.default_config(), B.BaseObsConfig.from_env({}))
        self.assertEqual(B.BaseObsConfig.from_wrapper(self.enc.wrapper), B.default_config())
        bad = dict(self.names, tile_planes=list(self.names["tile_planes"])[::-1])
        with self.assertRaises(ValueError):
            B.check_names(bad)

    def test_golden_traces(self):
        """Every learner observation point of every committed trace: the env's own vector, base columns."""
        n = 0
        for tr, ta, _other, o_s, o_t in self.golden:
            out, ok = run_vec(ta, o_s, o_t)
            self.assertTrue(ok.all(), tr.path.name)
            for o in range(len(o_s)):
                ref = tr.sparse_vec("o_obs", o, spec.OBS_DIM)
                self.assertTrue(bits_equal(ref[MASK], out[o, MASK]), tr.where(obs=o))
                n += 1
        self.assertGreater(n, 500)

    def test_stub_equals_traces(self):
        """The JVM-free oracle reproduces the env's recorded vectors (so the random-state tests use the real code)."""
        for tr, ta, _other, o_s, o_t in self.golden:
            for o in range(0, len(o_s), 7):
                ref = tr.sparse_vec("o_obs", o, spec.OBS_DIM)
                v = B.legacy_vector(self.enc, B.slot_turn(ta, int(o_s[o]), self.names), int(o_t[o]))
                self.assertTrue(bits_equal(ref[MASK], v[MASK]), tr.where(obs=o))

    def test_every_trace_state_both_seats(self):
        ta, turns = self.states, self.turns
        sel = np.arange(len(turns))
        self.assertTrue(set(ta.scalars[:, 0].tolist()) >= {1, 2})
        out, ok = run_vec(ta, sel, turns)
        self.assertTrue(ok.all())
        ref = legacy_rows(self.enc, ta, sel, turns, self.names)
        for i in sel:
            self.assertTrue(bits_equal(ref[i, MASK], out[i, MASK]), f"state {i}")

    def _random_check(self, n, seed, city_rate, far_ruling=False, turn_hi=26, own_cities=(0, 1)):
        from tools import arena_bot as ab

        rng = np.random.default_rng(seed)
        src = rng.integers(0, len(self.turns), n)
        tiles = np.stack([O.perturb(self.states.tiles[i], rng, city_rate, far_ruling,
                                    int(rng.integers(*own_cities)), int(self.states.scalars[i, 0])) for i in src])
        meta = [O.perturb_meta(self.states.scalars[i], self.states.players[i], self.states.tech[i], rng) for i in src]
        ta = SimpleNamespace(tiles=tiles, scalars=np.stack([m[0] for m in meta]),
                             players=np.stack([m[1] for m in meta]), tech=np.stack([m[2] for m in meta]))
        turns = rng.integers(0, turn_hi, n)
        sel = np.arange(n)
        out, ok = run_vec(ta, sel, turns)
        checked = capped = raised = 0
        for i in sel:
            turn = B.slot_turn(ta, int(i), self.names)
            try:
                tr = ab.translate(turn, int(turns[i]), with_moves=False)
                ref = self.enc.array(tr.obs, int(turns[i]))
            except IndexError:
                self.assertFalse(ok[i], f"legacy raised at random state {i} but the kernel said ok")
                raised += 1
                continue
            if not ok[i]:
                self.assertIn("owned_city_over_cap", tr.notes, f"unexplained fallback at random state {i}")
                capped += 1
                continue
            self.assertNotIn("owned_city_over_cap", tr.notes)
            self.assertTrue(bits_equal(ref[MASK], out[i, MASK]), f"random state {i} (seed {seed})")
            self.assertTrue(np.isfinite(out[i]).all())
            checked += 1
        return checked, capped, raised

    def test_random_states(self):
        checked, capped, raised = self._random_check(3000, 30101, city_rate=0.06)
        self.assertGreater(checked, 2700)

    def test_random_states_many_cities(self):
        """Dense cities: 9-city boards are compared, more than 9 must fall back (translate caps them)."""
        checked, capped, raised = self._random_check(1500, 30102, city_rate=0.1, own_cities=(5, 13))
        self.assertGreater(checked, 300)
        self.assertGreater(capped, 50)

    def test_random_states_ruling_off_board(self):
        checked, capped, raised = self._random_check(600, 30103, city_rate=0.06, far_ruling=True)
        self.assertGreater(raised, 20)
        self.assertGreater(checked, 100)

    def test_extremes(self):
        """Full fog, zero enemies, exactly 9 cities, every unit kind, turns past the limit."""
        from tools import arena_bot as ab

        base = self.states
        i0 = int(np.argmax((base.tiles[:, 13] > 0).sum(axis=1)))
        cases = []
        fog = base.tiles[i0].copy(); fog[0] = 0; cases.append(fog)
        noen = base.tiles[i0].copy(); me = int(base.scalars[i0, 0])
        noen[13] = np.where(noen[14] != me, 0, noen[13]); cases.append(noen)
        nine = base.tiles[i0].copy(); nine[0] = 1
        cells = np.arange(0, 121, 13)[:9]
        nine[4, :] = 0; nine[4, cells] = 1; nine[6, cells] = me; nine[8, cells] = cells; nine[5, cells] = np.arange(9)
        nine[23, cells] = np.arange(9); nine[7, cells[0]] = me
        nine[13, :] = 0; nine[13, cells + 1] = 2; nine[14, cells + 1] = me; nine[22, cells + 1] = cells
        cases.append(nine)
        ten = nine.copy(); ten[4, 120] = 1; ten[6, 120] = me; ten[8, 120] = 120; cases.append(ten)
        kinds = base.tiles[i0].copy(); kinds[0] = 1
        kinds[13] = np.arange(121) % 64; kinds[14] = 1 + (np.arange(121) % 2); kinds[15] = np.arange(121) % 50
        kinds[16] = np.arange(121) % 3 == 0; cases.append(kinds)
        tiles = np.stack(cases)
        n = len(cases)
        ta = SimpleNamespace(tiles=tiles, scalars=np.repeat(base.scalars[i0:i0 + 1], n, 0),
                             players=np.repeat(base.players[i0:i0 + 1], n, 0), tech=np.repeat(base.tech[i0:i0 + 1], n, 0))
        for turns in (np.zeros(n, np.int64), np.full(n, 20), np.full(n, 31)):
            out, ok = run_vec(ta, np.arange(n), turns)
            self.assertEqual(ok.tolist(), [True, True, True, False, True])
            for i in range(n):
                tr = ab.translate(B.slot_turn(ta, i, self.names), int(turns[i]), with_moves=False)
                if ok[i]:
                    ref = self.enc.array(tr.obs, int(turns[i]))
                    self.assertTrue(bits_equal(ref[MASK], out[i, MASK]), f"extreme case {i}")
            self.assertTrue((out[0, B._B["unit_types"]] == 0).all())                  # fog: nothing seen
            self.assertEqual(out[2, B.SCAL.start + B.S_LEGACY + 2], np.float32(9 / 6))  # 9 own cities

    def test_batch_hygiene(self):
        ta, turns = self.states, self.turns
        n = len(turns)
        rng = np.random.default_rng(30104)
        single = np.zeros((n, spec.OBS_DIM), np.float32)
        for i in range(n):                                   # G = 1 per slot
            sub = SimpleNamespace(tiles=ta.tiles[i:i + 1], scalars=ta.scalars[i:i + 1], players=ta.players[i:i + 1],
                                  tech=ta.tech[i:i + 1])
            B.base_obs(sub, np.array([0]), single[i:i + 1], turns[i:i + 1])
        # embedding: G = 1024 slots made of the trace states, one selected slot at a time
        G = 1024
        idx = rng.integers(0, n, G)
        big = SimpleNamespace(tiles=ta.tiles[idx], scalars=ta.scalars[idx], players=ta.players[idx], tech=ta.tech[idx])
        bturns = turns[idx]
        for slot in rng.choice(G, 40, replace=False):
            out = np.zeros((1, spec.OBS_DIM), np.float32)
            B.base_obs(big, np.array([slot]), out, bturns[slot:slot + 1])
            self.assertTrue(bits_equal(out[0], single[idx[slot]]))
        # the whole batch (g = 1024), a permutation, a subset, written through rows
        out = np.zeros((G, spec.OBS_DIM), np.float32)
        B.base_obs(big, np.arange(G), out, bturns)
        self.assertTrue(bits_equal(out, single[idx]))
        perm = rng.permutation(G)
        outp = np.zeros((G, spec.OBS_DIM), np.float32)
        B.base_obs(big, perm, outp, bturns[perm], rows=perm[::-1].copy())
        self.assertTrue(bits_equal(outp[perm[::-1]], single[idx[perm]]))
        sub = np.sort(rng.choice(G, 77, replace=False))
        outs = np.zeros((77, spec.OBS_DIM), np.float32)
        B.base_obs(big, sub, outs, bturns[sub])
        self.assertTrue(bits_equal(outs, single[idx[sub]]))
        self.assertEqual(len(B.base_obs(big, np.zeros(0, np.int64), outs, np.zeros(0))), 0)

    def test_writes_only_base_columns(self):
        ta, turns = self.states, self.turns
        out = np.full((len(turns), spec.OBS_DIM), np.nan, np.float32)
        B.base_obs(ta, np.arange(len(turns)), out, turns)
        self.assertTrue(np.isfinite(out[:, MASK]).all())
        self.assertTrue(np.isnan(out[:, ~MASK]).all())

    def test_kernel_dispatch_and_fallback(self):
        """Through KernelSet: vec on the golden points (no fallback), a > 9-city slot redone by the legacy kernel."""
        from pol_env.Tribes.py.batched.slot_state import SlotState

        K.reset_stats()
        ks = K.KernelSet.from_flag("base_obs=vec")
        self.assertEqual(ks.get("base_obs").impl, "vec")
        compared = dispatched = 0
        for tr, ta, _other, o_s, o_t in self.golden:
            G = int(len(ta.scalars))
            state = SlotState(G)
            state.turns_ended[o_s, ta.scalars[o_s, 0]] = o_t      # the viewer's counter, read by viewer_turns
            sel = o_s[np.unique(o_s, return_index=True)[1]]       # one point per state (a slot appears once)
            ctx = K.TickContext(tick=ta, state=state, extras={"names": self.names, "encoder": self.enc})
            out = K.KernelOut.for_selection(G, sel, obs=np.zeros((len(sel), spec.OBS_DIM), np.float32))
            ks.run("base_obs", ctx, sel, out)
            for r, s in enumerate(sel):
                o = int(np.flatnonzero(o_s == s)[0])
                dispatched += 1
                if int(o_t[o]) == int(state.turns_ended[s, ta.scalars[s, 0]]):
                    self.assertTrue(bits_equal(tr.sparse_vec("o_obs", o, spec.OBS_DIM)[MASK], out.obs[r, MASK]))
                    compared += 1
        self.assertEqual(K.fallback_rate("base_obs"), 0.0)
        # not vacuous: almost every dispatched row is compared against the env's own vector
        self.assertGreater(compared, 500)
        self.assertGreaterEqual(compared, int(0.95 * dispatched))
        self.assertGreater(K.STATS["base_obs"]["slots"], 500)
        # fallback: an 11-city state among ordinary ones
        ta, turns = self.states, self.turns
        tiles = ta.tiles[:8].copy()
        me = int(ta.scalars[3, 0])
        tiles[3, 0] = 1; tiles[3, 4, :11] = 1; tiles[3, 6, :11] = me; tiles[3, 8, :11] = np.arange(11)
        t8 = SimpleNamespace(tiles=tiles, scalars=ta.scalars[:8], players=ta.players[:8], tech=ta.tech[:8])
        K.reset_stats()
        ctx = K.TickContext(tick=t8, extras={"names": self.names, "encoder": self.enc, "turns": turns[:8]})
        sel = np.array([6, 3, 0, 5], np.int64)
        out = K.KernelOut.for_selection(8, sel, obs=np.zeros((4, spec.OBS_DIM), np.float32))
        ks.run("base_obs", ctx, sel, out)
        self.assertEqual(K.STATS["base_obs"]["fallback"], 1)
        ref = legacy_rows(self.enc, t8, sel, turns[:8][sel], self.names)
        self.assertTrue(bits_equal(ref[:, MASK], out.obs[:, MASK]))

    def test_viewer_without_player_row_falls_back(self):
        """Third fallback: a viewer seat with no player row is ok=False; the other rows are unaffected and exact."""
        ta, turns = self.states, self.turns
        n = 12
        players = ta.players[:n].copy()
        blank = np.array([1, 4, 9])
        for i in blank:
            me = int(ta.scalars[i, 0])
            players[i, players[i, :, 0] == me] = -1
            self.assertFalse((players[i, :, 0] == me).any())
        t = SimpleNamespace(tiles=ta.tiles[:n], scalars=ta.scalars[:n], players=players, tech=ta.tech[:n])
        sel = np.arange(n)
        out, ok = run_vec(t, sel, turns[:n])
        self.assertEqual(np.flatnonzero(~ok).tolist(), blank.tolist())
        ref = legacy_rows(self.enc, ta, sel, turns[:n], self.names)
        for i in np.flatnonzero(ok):
            self.assertTrue(bits_equal(ref[i, MASK], out[i, MASK]), f"state {i}")
        pout = np.zeros((n, spec.OBS_DIM), np.float32)
        pok = PV.privileged(t, self.others, sel, pout, turns[:n])
        self.assertEqual(np.flatnonzero(~pok).tolist(), blank.tolist())
        # through the dispatcher: each blanked slot is counted as a fallback and handed to the legacy kernel
        K.reset_stats()
        ks = K.KernelSet.from_flag("base_obs=vec")
        ctx = K.TickContext(tick=t, extras={"names": self.names, "encoder": self.enc, "turns": turns[:n]})
        kout = K.KernelOut.for_selection(n, sel, obs=np.zeros((n, spec.OBS_DIM), np.float32))
        ks.run("base_obs", ctx, sel, kout)
        self.assertEqual(K.STATS["base_obs"]["fallback"], len(blank))
        lref = legacy_rows(self.enc, t, sel, turns[:n], self.names)       # legacy handles the missing row itself
        self.assertTrue(bits_equal(lref[:, MASK], kout.obs[:, MASK]))

    @unittest.skipUnless(RUN_JAVA, "POLYVISION_RUN_JAVA_TESTS=1 starts the legacy env (JVM)")
    def test_live_fuzz_short(self):
        env = dict(os.environ, **O.BATCHED_ENV)
        p = subprocess.run([sys.executable, str(O.REPO_ROOT / "tools/batched/fuzz_base_obs.py"), "--decisions",
                            os.environ.get("POLYVISION_M5C_FUZZ_DECISIONS", "3000"), "--seed", "38000"],
                           env=env, cwd=str(O.REPO_ROOT), capture_output=True, text=True)
        body = p.stdout[p.stdout.index("{"):]
        st = json.loads(body)
        self.assertEqual(p.returncode, 0, body[-3000:] + p.stderr[-2000:])
        self.assertEqual(st["base_mismatch"], 0)
        self.assertGreaterEqual(st["base_checked"], 3000)


if __name__ == "__main__":
    unittest.main()
