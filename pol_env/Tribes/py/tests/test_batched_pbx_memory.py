"""M5g gates: the memory bank and the stateful pbx kernels (batched-pipeline plan, section 4 M5g;
docs/batched-pipeline/m5g-memory.md).

The vec kernels `pbx.memory`, `pbx.territory`, `pbx.opponent` and `pbx.terrain` on a `MemoryBank` must equal the
legacy polybots_extra code (np.array_equal, plus a bitwise check), and the memory digest (the bank exported to the
legacy dict format, tools/batched/traces.digest) must equal the legacy dict's digest after every observation point:
on every attach point of the committed golden traces (also against the digests the legacy env recorded), a live fuzz
(random / rush / champion seats, both seats with memory, data seeds >= 30000), synthetic memory states (moves,
losses, ghosts up to the cap of 16, damage layouts), batch hygiene (1 slot of G=1024 == G=1, permutation, subset,
0 / 1 / 512 legal rows), the legacy fallback path and the dict-compatible path. Finite outputs; fallback rate <= 0.1%.
Skipped without engine_fast (rules 124).

    POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots .venv/bin/python -m pytest \\
        pol_env/Tribes/py/tests/test_batched_pbx_memory.py
"""

import copy
import importlib
import json
import os
import unittest
from unittest import mock

import numpy as np

BATCHED_ENV = {"POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots"}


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
        return importlib.import_module("tools.batched.pbx_memory")


P = _harness()
GROUPS = ("memory", "territory", "opponent", "terrain")


@unittest.skipIf(P is None, "engine_fast (rules 124) is not installed")
class MemoryBankTest(unittest.TestCase):

    def _ok(self, res, min_decisions=1, fallback_zero=False):
        self.assertTrue(res["ok"], json.dumps({k: v for k, v in res.items() if k != "samples"}, default=str)[:4000])
        for g in GROUPS:
            t = res["groups"][g]
            self.assertGreaterEqual(t["decisions"], min_decisions, g)
            self.assertEqual(t["nonfinite"], 0, g)
            self.assertEqual(t["digest_mismatch"], 0, g)
            self.assertGreater(t["digest_checked"], 0, g)
            if t.get("slots"):
                self.assertLessEqual(t["fallback"] / t["slots"], P.FALLBACK_CEILING, g)
                if fallback_zero:
                    self.assertEqual(t["fallback"], 0, g)
        self.assertEqual(res["groups"]["bank"]["digest_mismatch"], 0)

    def test_registered(self):
        K, _, _ = P._imports()
        for g in GROUPS:
            self.assertEqual(K.KernelSet.from_flag(f"pbx.{g}=vec").get(f"pbx.{g}").impl, "vec")
            self.assertEqual(K.KernelSet.from_flag("all=legacy").choice[f"pbx.{g}"], "legacy")
            self.assertTrue(K.registered(f"pbx.{g}", "legacy"))

    def test_golden_traces(self):
        dirs = [str(P.SMOKE)] + [d for d in os.environ.get("POLYVISION_BATCHED_TRACES", "").split(",") if d]
        res = P.golden(dirs)
        self._ok(res, min_decisions=700, fallback_zero=True)
        # every attach point: the recorded whole-memory digest and the four group digests
        self.assertEqual(res["groups"]["bank"]["digest_checked"], 2 * res["attach_points"])

    def test_golden_kernels_observe_alone(self):
        """No explicit observe: each kernel observes its own group (once per tick)."""
        self._ok(P.golden([str(P.SMOKE)], observe_every=0), min_decisions=700, fallback_zero=True)

    def test_fuzz_live(self):
        n = int(os.environ.get("POLYVISION_PBX_FUZZ_DECISIONS", "1920"))
        res = P.fuzz(n, seed0=int(os.environ.get("POLYVISION_PBX_FUZZ_SEED", "72000")), G=48,
                     max_turn_choices=(30, 60))
        self._ok(res, min_decisions=n)
        self.assertGreater(res["seat_decisions"][1], 0)
        self.assertGreater(res["seat_decisions"][2], 0)

    def test_synthetic_and_hygiene(self):
        f = P.fuzz(1440, seed0=73000, G=48, collect=90, nomem_every=0, max_turn_choices=(30, 60))
        syn = P.synthetic(f["samples"], per_sample=3, seed=1)
        self._ok(syn, min_decisions=100)
        c = syn["cover"]["bank"]
        for key in ("within", "boundary", "ghosts_created", "ghost_consumed", "ghost_expired", "excess_fix",
                    "within_kills", "broke_peace", "damage_moved", "boundary_damage", "captures", "temple_destroyed",
                    "temple_back", "territory_ref", "territory_clear", "fresh", "temple_seen", "ghost_trimmed"):
            self.assertGreater(c[key], 0, key)
        self.assertGreater(syn["cover"]["memory"]["damage_sum_legacy"], 0)
        self.assertGreater(syn["cover"]["terrain"]["temple_level"], 0)
        hyg = P.hygiene(f["samples"], G_big=1024)
        self._ok(hyg, min_decisions=60)
        self.assertGreater(hyg["zero_enemy_samples"], 0)
        self.assertGreater(hyg["ragged"], 0)

    def test_legacy_fallback_path(self):
        """Slots a vec kernel refuses are redone by the legacy kernel through export / compute / import."""
        for g in GROUPS:
            res = P.fallback_golden([str(P.SMOKE)], g)
            self.assertTrue(res["ok"], (g, res["first"][:3]))
            self.assertGreater(res["groups"][g]["fallback"], 0)
            for q in GROUPS + ("bank",):
                self.assertEqual(res["groups"][q]["digest_mismatch"], 0, (g, q))

    def test_mixed_legacy_and_vec(self):
        """Some groups legacy (bank-aware legacy kernels), the others vec, on one bank."""
        res = P.golden([str(P.SMOKE)], impl={"memory": "legacy", "opponent": "legacy"})
        self.assertTrue(res["ok"], res["first"][:3])
        self.assertEqual(res["groups"]["bank"]["digest_mismatch"], 0)

    def test_export_import_round_trip(self):
        """export -> import -> export is the identity (digest), for every state of a short fuzz."""
        _, _, MB = P._imports()
        from tools.batched import traces as T
        f = P.fuzz(480, seed0=74000, G=48, collect=40, nomem_every=0)
        bank = MB.MemoryBank(1, roles=2)
        for st, mem in f["samples"]:
            root = copy.deepcopy(mem)
            P.legacy_all(st, root)
            bank.import_root(1, 0, root)
            self.assertEqual(bank.digest(1, 0), T.memory_digest(root))
            again = bank.export_root(1, 0)
            bank.import_root(1, 0, again)
            self.assertEqual(bank.digest(1, 0), T.memory_digest(root))

    def test_reset_and_ghost_cap(self):
        _, _, MB = P._imports()
        bank = MB.MemoryBank(4, roles=2)
        self.assertEqual(bank.m_ghosts.shape[2:], (16, 4))
        self.assertEqual(bank.m_ghosts.dtype, np.int16)
        self.assertEqual(MB.MemoryBank(1).export_root(0, 0), {})
        bank.reset([1, 2])
        self.assertEqual(bank.export_root(0, 1), {})
        with self.assertRaises(ValueError):
            st = {"size": 11, "ghosts": [(0, 0, 1, 0)] * 17}
            bank._import_memory(0, 0, dict(_fresh_state(), **st))

    def test_mark_unmark_guard_api(self):
        """mark / observed / unmark (the guard API batched/wiring.py uses): unmark clears only the chosen rows and
        groups, and keeps the state."""
        _, _, MB = P._imports()
        bank = MB.MemoryBank(3, roles=2)
        tick = object()
        r, s = np.array([1, 0]), np.array([2, 1])
        for g in MB.GROUPS:
            bank.mark(g, tick, r, s)
        for g in MB.GROUPS:
            self.assertTrue(bank.observed(g, tick, r, s).all(), g)
        dec = bank.m_dec.copy()
        bank.unmark(np.array([1]), np.array([2]), groups=("memory",))
        self.assertFalse(bank.observed("memory", tick, np.array([1]), np.array([2]))[0])
        self.assertTrue(bank.observed("memory", tick, np.array([0]), np.array([1]))[0])
        others = [g for g in MB.GROUPS if g != "memory"]
        for g in others:
            self.assertTrue(bank.observed(g, tick, np.array([1]), np.array([2]))[0], g)
        bank.unmark(np.array([1]), np.array([2]))
        for g in MB.GROUPS:
            self.assertFalse(bank.observed(g, tick, np.array([1]), np.array([2]))[0], g)
            self.assertTrue(bank.observed(g, tick, np.array([0]), np.array([1]))[0], g)
        np.testing.assert_array_equal(bank.m_dec, dec)

    def test_guard_per_slot_interleaved_ticks(self):
        """Tick A on slot 0, tick B on slot 1, tick A on slot 0 again: slot 0 observes once (the legacy turn_obj
        guard is per seat dict), and A, B, A on the same slot observes three times, as the legacy dict does."""
        K, _, MB = P._imports()
        from tools.batched import traces as T
        H = P.H
        from pol_env.Tribes.py import polybots_env as pe
        names = pe.engine_names(pe.import_engine())
        samples = P.golden_samples([str(P.SMOKE)])
        (st0, mem0), (st1, mem1) = samples[40], samples[41]
        kset = K.KernelSet.from_flag(P._flag({}))
        # (slot, role of slot 0) per call: B on another slot, or on the other role of the same slot
        for case in (((0, 0), (1, 0), (0, 0)), ((0, 0), (0, 1), (0, 0))):
            bank = MB.MemoryBank(2, roles=2)
            bank.import_root(0, 0, copy.deepcopy(mem0))
            bank.import_root(1, 0, copy.deepcopy(mem1))
            bank.import_root(0, 1, copy.deepcopy(mem1))
            states = [st0, st1]
            tickA, tickB = H.make_tick(states), H.make_tick(states)
            for tk, (slot, r0) in zip((tickA, tickB, tickA), case):
                P.run_groups(tk, states, [slot], bank, np.array([r0, 0]), names, groups=("memory",), kset=kset)
            root = copy.deepcopy(mem0)
            H.legacy_group("memory", st0, root)
            self.assertEqual(int(bank.m_dec[0, 0]), root["memory"]["decisions"], case)
            self.assertEqual(bank.digest(0, 0)[1][0], T.memory_digest(root)[1][0], case)
        # A, B, A on the same slot: the legacy dict's turn_obj is B before the second A, so A counts again
        bank = MB.MemoryBank(1, roles=1)
        bank.import_root(0, 0, copy.deepcopy(mem0))
        ticks = [H.make_tick([st0]) for _ in range(2)]
        for tk in (ticks[0], ticks[1], ticks[0]):
            P.run_groups(tk, [st0], [0], bank, np.zeros(1, np.int64), names, groups=("memory",), kset=kset)
        root = copy.deepcopy(mem0)
        tA, tB = (H.State(copy.copy(st0.turn), st0.tr, st0.te, st0.rows) for _ in range(2))
        for st in (tA, tB, tA):                # distinct turn objects, as the two ticks are
            H.legacy_group("memory", st, root)
        self.assertEqual(int(bank.m_dec[0, 0]), root["memory"]["decisions"])
        self.assertEqual(bank.digest(0, 0)[1][0], T.memory_digest(root)[1][0])

    def test_bank_aware_legacy_regardless_of_import_order(self):
        """Whichever of kernels/legacy.py and the pbx modules registers first, the registered legacy kernel of a
        stateful group is bank-aware (bank mode gets the bank-aware kernel); a non-bank-aware legacy kernel makes
        bank mode raise."""
        K, C, _ = P._imports()
        from pol_env.Tribes.py.batched.kernels import legacy as L  # noqa: F401  (registers M2's kernels)
        for g in GROUPS:
            key = (f"pbx.{g}", "legacy")
            fac = K._REGISTRY[key]
            self.assertTrue(getattr(fac, "bank_aware", False), g)
            saved = dict(K._REGISTRY)
            try:
                del K._REGISTRY[key]
                L.register_all()                       # M2 first ...
                self.assertIsInstance(K._REGISTRY[key](), L.AutoLegacy)
                C.require_bank_aware_legacy(g)
                C.register_group(g, lambda inp: None)  # ... then the pbx module: kept
                self.assertIsInstance(K._REGISTRY[key](), L.AutoLegacy)
                del K._REGISTRY[key]
                C.register_group(g, lambda inp: None)  # the pbx module first ...
                self.assertIsInstance(K._REGISTRY[key](), C.BankAwareLegacyKernel)
                L.register_all()                       # ... then M2: the same dispatcher
                self.assertIsInstance(K._REGISTRY[key](), L.AutoLegacy)
                C.require_bank_aware_legacy(g)
                K._REGISTRY[key] = lambda: L.PbxGroupKernel(g)
                with self.assertRaises(RuntimeError):
                    C.require_bank_aware_legacy(g)
            finally:
                K._REGISTRY.clear()
                K._REGISTRY.update(saved)

    def test_roles_validation(self):
        """Bank mode needs roles over all G slots of the tick, indexed by slot; no silent default."""
        K, C, MB = P._imports()
        samples = P.golden_samples([str(P.SMOKE)])
        states = [samples[0][0], samples[1][0], samples[2][0]]
        tick = P.H.make_tick(states)
        sel = np.array([2, 0])
        mk = lambda role, extras=None: K.TickContext(tick=tick, role=role, extras=dict(extras or {}))  # noqa: E731
        np.testing.assert_array_equal(C.roles_of(mk(np.array([1, -1, 0])), sel), [0, 1])
        np.testing.assert_array_equal(C.roles_of(mk(None, {"pbx_role": np.array([0, 0, 1])}), sel), [1, 0])
        with self.assertRaises(ValueError):
            C.roles_of(mk(None), sel)
        with self.assertRaises(ValueError):
            C.roles_of(mk(np.array([0, 1])), sel)          # per selected slot: rejected

    def test_dict_mode_golden_with_memory(self):
        """The dict-compatible mode (ctx.extras['pbx_memory']) of all four stateful groups, golden traces."""
        res = P.H.golden([str(P.SMOKE)], groups=("memory", "terrain", "territory", "opponent"))
        self.assertTrue(res["ok"], json.dumps({k: v for k, v in res.items() if k != "samples"}, default=str)[:3000])
        t = res["groups"]["memory"]
        self.assertGreaterEqual(t["decisions"], 700)
        self.assertEqual(t["digest_mismatch"], 0)
        self.assertEqual(t.get("mismatch", 0), 0)


def _fresh_state():
    from pol_env.Tribes.py.polybots_extra import memory as M
    return M._new_state(11)


if __name__ == "__main__":
    unittest.main()
