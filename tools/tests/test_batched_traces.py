"""The batched-pipeline parity harness (tools/batched): comparator, trace format, and legacy replays of the
committed smoke traces (pol_env/Tribes/py/tests/data/batched/smoke, 8 games recorded on data seeds 30000-30007).

- Always: compare.diff_report / assert_same (dtype, shape, NaN, ULP, signed zeros, decoded indices), the bitwise
  sparse round trip, memory digests, the data-seed guard.
- engine_fast installed: rush and polybots_extra (all groups, then group by group with the memory digests) replayed
  on the smoke traces with zero mismatches, and a corrupted trace is caught and named; the champion too when
  KEVINZ_CHAMPION_WEIGHTS is set.
- POLYVISION_RUN_JAVA_TESTS=1 (starts the Tribes wrapper's JVM; needs runs/init/allfeat_1m): the encoder,
  privileged obs, snapshot opponent and the whole legacy env re-run with the traces' learner actions -- every
  recorded array equal (the M0b gate). The session is closed afterwards and restores the process (environment
  variables, cwd, module functions), so other tests can run in the same process.
- When recorded (runs/positions/batched/edge, not committed): every tagged edge game reached its case.

    .venv/bin/python -m unittest -v tools.tests.test_batched_traces
"""

import copy
import importlib
import os
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
BATCHED_ENV = {"POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots"}
SMOKE = Path(os.environ.get("POLYVISION_BATCHED_TRACES",
                            REPO_ROOT / "pol_env/Tribes/py/tests/data/batched/smoke"))
RUN_JAVA = os.environ.get("POLYVISION_RUN_JAVA_TESTS") == "1"

with mock.patch.dict(os.environ, BATCHED_ENV):
    importlib.import_module("pol_env.Tribes.py.batched.spec")

from tools.batched import traces as T  # noqa: E402
from tools.batched.compare import Mismatch, assert_same, diff_report  # noqa: E402


def _engine():
    try:
        import engine_fast
        engine_fast.Batch(games=1, size=11)
    except (ImportError, ValueError, OSError):
        return None
    return engine_fast if int(getattr(engine_fast, "RULES", 0)) == 124 else None


EF = _engine()


class CompareTest(unittest.TestCase):
    def test_equal_and_mismatch(self):
        a = np.arange(10, dtype=np.float32)
        self.assertTrue(assert_same("x", a, a.copy()).ok)
        b = a.copy()
        b[3] = np.nextafter(np.float32(3), np.float32(4))
        rep = diff_report("x", a, b)
        self.assertFalse(rep.ok)
        self.assertEqual((rep.n_mismatch, rep.max_ulp), (1, 1))
        with self.assertRaises(Mismatch):
            assert_same("x", a, b)

    def test_dtype_shape_nan(self):
        a = np.zeros(4, np.float32)
        self.assertIn("dtype", diff_report("x", a, a.astype(np.float64)).reason)
        self.assertIn("shape", diff_report("x", a, a[:3]).reason)
        n = a.copy()
        n[1] = np.nan
        self.assertFalse(diff_report("x", n, n.copy(), check_finite=False).ok)  # NaN is never equal
        self.assertFalse(diff_report("x", np.full(2, np.inf, np.float32), np.full(2, np.inf, np.float32)).ok)

    def test_signed_zero_is_bitwise_info(self):
        a, b = np.zeros(3, np.float32), np.zeros(3, np.float32)
        b[1] = -0.0
        rep = assert_same("x", a, b)
        self.assertTrue(rep.ok)
        self.assertFalse(rep.bitwise_equal)
        with self.assertRaises(Mismatch):
            assert_same("x", a, b, bitwise=True)

    def test_decoded_indices(self):
        a = np.zeros(22423, np.float32)
        b = a.copy()
        b[7139] = 1.0
        rep = diff_report("obs", a, b, kind="obs")
        self.assertIn("pbx_planes.units.", rep.first[0])
        f = np.zeros((2, 161), np.float32)
        g = f.copy()
        g[1, 8] = 1
        self.assertIn("is_immediate_backtrack", diff_report("feats", f, g, kind="feats").first[0])


class TraceFormatTest(unittest.TestCase):
    def test_sparse_round_trip_is_bitwise(self):
        v = np.zeros(100, np.float32)
        v[[3, 50]] = [1.5, -2.0]
        v[7] = -0.0
        idx, val = T.sparse(v)
        self.assertEqual(idx.tolist(), [3, 7, 50])
        back = T.dense(idx, val, 100)
        self.assertTrue(np.array_equal(back.view(np.uint32), v.view(np.uint32)))

    def test_memory_digest(self):
        m = {"memory": {"seen_turn": np.zeros((11, 11), np.int64), "ghosts": [(1, 2, 3, 4)], "turn_obj": object()},
             "opponent": {"contact": False}}
        d1, g1 = T.memory_digest(m)
        m2 = copy.deepcopy({k: v for k, v in m.items()})
        m2["memory"]["turn_obj"] = object()  # the identity guard is not state
        self.assertEqual(T.memory_digest(m2)[0], d1)
        m2["memory"]["seen_turn"][3, 4] = 1
        d2, g2 = T.memory_digest(m2)
        self.assertNotEqual(d2, d1)
        self.assertNotEqual(g2[0], g1[0])
        self.assertEqual(g2[2], g1[2])  # the opponent group did not change
        m3 = copy.deepcopy(m2)
        m3["memory"]["seen_turn"] = m3["memory"]["seen_turn"].astype(np.int32)  # dtype is part of the state
        self.assertNotEqual(T.memory_digest(m3)[0], d2)

    def test_data_seeds_only(self):
        for bad in (20000, 25000, 29999, 1, 5001):
            with self.assertRaises(ValueError):
                T.check_seed(bad)
        self.assertEqual(T.check_seed(30000), 30000)


class UnreachableCasesTest(unittest.TestCase):
    """The learner deferred-capture path (polybots_env.step, END_TURN with _enc.queued) needs a village rule on;
    the coach-v1 interface switches all three off, so no trace can reach it (record_traces docstring)."""

    VILLAGE_RULES = {"village_capture_freeze", "village_forced_moves", "village_progress_moves"}

    def test_coach_interface_keeps_village_rules_off(self):
        from pol_env.Tribes.py.environment_contract import rules_off_of_version
        from tools.batched.record_traces import COACH_ENV

        self.assertLessEqual(self.VILLAGE_RULES, set(COACH_ENV["POLYVISION_COMBAT_RULES_OFF"].split(",")))
        import json

        sidecar = REPO_ROOT / "runs/init/allfeat_1m/model_checkpoint_1000000.cleanrl_model.action_interface.json"
        if sidecar.exists():
            version = json.loads(sidecar.read_text())["phase1_environment_version"]
            self.assertLessEqual(self.VILLAGE_RULES, set(rules_off_of_version(version)))

    @unittest.skipIf(EF is None, "engine_fast (rules 124) is not installed")
    def test_no_trace_has_a_deferred_capture(self):
        for t in T.iter_traces(SMOKE):
            self.assertFalse((t["d_source"] == T.SOURCE["learner_deferred_capture"]).any(), t.path.name)
            self.assertEqual(int(t["k_counts"][:, T.COUNT_KEYS.index("deferred_capture")].max(initial=0)), 0)


EDGE = T.TRACE_ROOT / "edge"


@unittest.skipIf(EF is None, "engine_fast (rules 124) is not installed")
class EdgeCasesTest(unittest.TestCase):
    def test_every_edge_tag_reached_its_case(self):
        from tools.batched.record_traces import EDGE_CASES, edge_case_reached

        traces = list(T.iter_traces(EDGE)) if EDGE.exists() else []
        if not traces:
            self.skipTest(f"no edge traces in {EDGE} (tools/batched/record_traces.py --set edge)")
        seen = {}
        for t in traces:
            tag = str(t.meta.get("tag", ""))
            self.assertIn(tag, EDGE_CASES, t.path.name)
            seen[tag] = edge_case_reached(t)
        missing = sorted(set(EDGE_CASES) - set(seen))
        champion_tags = {"decisions_limit_seat2", "economy_seat2", "opponent_ends_seat1", "opponent_ends_seat2"}
        if not os.environ.get("KEVINZ_CHAMPION_WEIGHTS"):
            missing = [m for m in missing if m not in champion_tags]
        self.assertEqual(missing, [], "edge tags with no trace")
        self.assertEqual(sorted(k for k, v in seen.items() if not v), [], "edge tags that did not reach their case")

    def test_predicates_reject_the_smoke_games(self):
        """The E8 and :1585 predicates are not vacuous: no natural smoke game satisfies them."""
        from tools.batched import record_traces as R

        for t in T.iter_traces(SMOKE):
            self.assertFalse(R._e8_carry(t), t.path.name)
            self.assertFalse(R._break_1585(t), t.path.name)


@unittest.skipIf(EF is None, "engine_fast (rules 124) is not installed")
class SmokeReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tools.batched import replay_parity

        cls.R = replay_parity
        cls.traces = list(T.iter_traces(SMOKE))
        if not cls.traces:
            raise unittest.SkipTest(f"no traces in {SMOKE}")

    def _replay(self, component, traces=None, impl="legacy", **kw):
        rep = self.R.Report(component, impl, traces=len(traces or self.traces))
        key = component.split(".")[0] if component.startswith("pbx.") else component
        self.R._IMPLS[(key, impl)](traces or self.traces, rep, component=component, **kw)
        return rep

    def test_trace_invariants(self):
        for t in self.traces:
            self.assertEqual(t.n_states, t.n_plays + 1, t.path.name)
            self.assertTrue(np.array_equal(t["d_state"], np.arange(t.n_plays)))
            self.assertEqual(int(t.meta["reward_check_failures"]), 0)
            self.assertTrue(t["o_returned"][t["k_obs"]].all())  # every acted-on obs was returned
            self.assertIn(int(t["o_returned"].sum()) - len(t["k_gid"]), (0, 1))  # (+ the last, when not terminal)
            self.assertGreaterEqual(int(t.meta["map_seed"]), T.MIN_DATA_SEED)
            for o in range(len(t["o_state"])):  # legal ids ascending
                row = t.csr("o_ids", o)
                self.assertTrue(np.all(np.diff(row) > 0))
            k = t["k_obs"]
            slots = t["k_slot"].astype(np.int64)
            got = np.array([t.csr("o_ids", int(o))[s] for o, s in zip(k, slots)], np.int64)
            self.assertTrue(np.array_equal(got, t["k_gid"]))
        opp = {t.meta["opponent"] for t in self.traces}
        self.assertTrue({"rush", "champion", "champion:sample", "snapshot"} <= opp)
        self.assertEqual({t.meta["learner_seat"] for t in self.traces}, {1, 2})

    def test_rush(self):
        rep = self._replay("rush")
        self.assertTrue(rep.ok, str(rep))
        self.assertGreater(rep.checked, 50)

    def test_pbx_all_groups(self):
        rep = self._replay("pbx")
        self.assertTrue(rep.ok, str(rep))
        self.assertGreater(rep.checked, 1000)

    def test_pbx_per_group(self):
        from pol_env.Tribes.py import polybots_extra

        for g in polybots_extra.GROUPS:
            rep = self._replay(f"pbx.{g}", traces=self.traces[:3])
            self.assertTrue(rep.ok, str(rep))

    def test_corruption_is_caught_and_named(self):
        t = self.traces[0]
        bad = T.Trace(t.path, dict(t.data), t.meta)
        sc = bad.data["a_scalars"].copy()
        sc[2, 0] += 1.0
        bad.data["a_scalars"] = sc
        rep = self._replay("pbx", traces=[bad])
        self.assertFalse(rep.ok)
        from pol_env.Tribes.py import polybots_extra

        self.assertIn(polybots_extra.scalar_names()[0], rep.mismatches[0])  # decoded to the scalar's name
        self.assertIn("attach 2", rep.mismatches[0])
        dg = bad.data["a_digest"].copy()
        dg[5, 0] ^= 1
        bad.data["a_digest"] = dg
        bad.data["a_scalars"] = t.data["a_scalars"]
        rep = self._replay("pbx", traces=[bad])
        self.assertEqual(len(rep.mismatches), 1)
        self.assertIn("memory digest differs", rep.mismatches[0])

    def test_engine_alone(self):
        rep = self._replay("engine")
        self.assertTrue(rep.ok, str(rep))

    def test_champion(self):
        if not os.environ.get("KEVINZ_CHAMPION_WEIGHTS"):
            self.skipTest("KEVINZ_CHAMPION_WEIGHTS is not set: the champion decisions of the smoke games are not "
                          "replayed")
        rep = self._replay("champion")
        self.assertTrue(rep.ok, str(rep))
        self.assertGreater(rep.checked, 100)


@unittest.skipUnless(RUN_JAVA and EF is not None, "POLYVISION_RUN_JAVA_TESTS=1 and engine_fast needed")
class SmokeLegacyEnvTest(unittest.TestCase):
    """Starts the JVM once (the recorder's Session); the champion games need KEVINZ_CHAMPION_WEIGHTS."""

    @classmethod
    def setUpClass(cls):
        from tools.batched import record_traces, replay_parity

        if not record_traces.ALLFEAT_1M.exists():
            raise unittest.SkipTest(f"{record_traces.ALLFEAT_1M} is missing (the interface and snapshot checkpoint)")
        cls.R = replay_parity
        cls.traces = list(T.iter_traces(SMOKE))
        cls.champion_games = {t.path.name for t in cls.traces if t.meta["opponent"].startswith("champion")}

    @classmethod
    def tearDownClass(cls):
        cls.R.close_legacy_session()  # restores os.environ, cwd and the module functions the recorder replaced

    def _replay(self, component):
        rep = self.R.Report(component, "legacy", traces=len(self.traces))
        self.R._IMPLS[(component, "legacy")](self.traces, rep, component=component)
        self.assertTrue(rep.ok, str(rep))
        self.assertGreater(rep.checked, 0)
        return rep

    def test_encode(self):
        self._replay("encode")

    def test_privileged(self):
        self._replay("privileged")

    def test_snapshot(self):
        rep = self._replay("snapshot")
        self.assertEqual(rep.skipped, [])  # the snapshot checkpoint (allfeat 1M) is present: nothing may be skipped

    def test_legacy_env_gate(self):
        """Every non-champion smoke game replays; champion games are skipped only without the weights, and then
        test_legacy_env_champion_games reports itself as skipped (coverage never disappears silently)."""
        rep = self._replay("legacy_env")
        skipped = {s.split(":")[0] for s in rep.skipped}
        if os.environ.get("KEVINZ_CHAMPION_WEIGHTS"):
            self.assertEqual(rep.skipped, [])
        else:
            self.assertEqual(skipped, self.champion_games)
        self.assertGreaterEqual(len(self.traces) - len(skipped), 5)

    def test_legacy_env_champion_games(self):
        if not os.environ.get("KEVINZ_CHAMPION_WEIGHTS"):
            self.skipTest(f"KEVINZ_CHAMPION_WEIGHTS is not set: {len(self.champion_games)} champion smoke games "
                          f"({', '.join(sorted(self.champion_games))}) are not replayed")
        champ = [t for t in self.traces if t.path.name in self.champion_games]
        rep = self.R.Report("legacy_env", "legacy", traces=len(champ))
        self.R._IMPLS[("legacy_env", "legacy")](champ, rep, component="legacy_env")
        self.assertTrue(rep.ok, str(rep))
        self.assertEqual(rep.skipped, [])


if __name__ == "__main__":
    unittest.main()
