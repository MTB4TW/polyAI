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


def _fresh_state():
    from pol_env.Tribes.py.polybots_extra import memory as M
    return M._new_state(11)


if __name__ == "__main__":
    unittest.main()
