"""League snapshots in the slot machine (batched-pipeline plan M2, E5, E12; opponents/snapshot_pool.py).

- batch1 with the pool (one shared model per checkpoint, a Generator per slot) replays every recorded snapshot game
  exactly (the full L1 comparison);
- grouped (one forward per snapshot per round, padded to a common width): agreement with batch1 is REPORTED
  (divergence D-4): every grouped decision is also decided at batch 1 from the same Generator state, and the
  chosen ids and the max |p - p_batch1| are counted. The test requires agreement >= 99% and prints the numbers;
- E5: snapshots with interface adapters (strip / id_map), deterministic or tempered snapshots take the batch-1
  route.

Needs engine_fast, JDK 11 on PATH and POLYVISION_RUN_JAVA_TESTS=1.
"""

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

RUN_JAVA = os.environ.get("POLYVISION_RUN_JAVA_TESTS") == "1"
FIXTURE_SMOKE = Path(__file__).resolve().parent / "data/batched/smoke"


def _engine_ok():
    try:
        import engine_fast
        return int(getattr(engine_fast, "RULES", 0)) == 124
    except ImportError:
        return False


class ExactRouteTest(unittest.TestCase):
    def test_e5_routes(self):
        # combat env for this test only (it used to leak into later modules, e.g. test_rules_version)
        saved = {k: os.environ.get(k) for k in ("POLYVISION_COMBAT_MODE", "POLYVISION_ENGINE")}

        def _restore():
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

        self.addCleanup(_restore)
        os.environ.setdefault("POLYVISION_COMBAT_MODE", "1")
        os.environ.setdefault("POLYVISION_ENGINE", "polybots")
        from pol_env.Tribes.py.batched.opponents.snapshot_pool import SnapshotPool
        base = dict(strip=None, id_map=None, deterministic=False, temperature=1.0)
        self.assertFalse(SnapshotPool.exact_route(SimpleNamespace(**base)))
        for k, v in (("strip", ((0, 1), 47)), ("id_map", lambda x: x), ("deterministic", True), ("temperature", 0.5)):
            self.assertTrue(SnapshotPool.exact_route(SimpleNamespace(**dict(base, **{k: v}))), k)


@unittest.skipUnless(RUN_JAVA and _engine_ok(), "needs engine_fast, the JVM and POLYVISION_RUN_JAVA_TESTS=1")
class SnapshotPoolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._environ = dict(os.environ)
        cls._cwd = os.getcwd()
        os.environ.update(POLYVISION_COMBAT_MODE="1", POLYVISION_ENGINE="polybots")
        from tools.batched import slot_replay as S
        from tools.batched import traces as T

        cls.S = S
        S.setup_coach_process()
        traces = list(T.iter_traces(FIXTURE_SMOKE))
        for s in ["edge"] + os.environ.get("POLYVISION_BATCHED_L1_SETS", "full").split():
            if (T.TRACE_ROOT / s).exists():
                traces += list(T.iter_traces(s))
        cls.traces = [t for t in traces if t.meta["opponent"] == "snapshot"]

    @classmethod
    def tearDownClass(cls):
        os.environ.clear()
        os.environ.update(cls._environ)
        os.chdir(cls._cwd)

    def test_batch1_pool_is_exact(self):
        sr = self.S.SlotReplay(min(16, len(self.traces)), snapshot_pool=True)
        rep = self.S.replay_traces(self.traces, sr=sr)
        self.assertTrue(rep.ok, str(rep))
        pool = sr.machine.snapshot_pool
        self.assertEqual(len(pool.base), 1)  # one model for every slot
        snaps = list(sr.snapshots.values())
        self.assertEqual(len({id(s.agent) for s in snaps}), 1)
        self.assertEqual(len({id(s.generator) for s in snaps}), len(snaps))

    def test_grouped_agreement_is_reported(self):
        from pol_env.Tribes.py.batched.opponents import snapshot_pool as SP

        for k in SP.GROUPED_STATS:
            SP.GROUPED_STATS[k] = 0 if k != "max_abs_prob_diff" else 0.0
        modes = {"snapshot": "grouped"}
        sr = self.S.SlotReplay(min(16, len(self.traces)), modes=modes, snapshot_pool=True,
                               deciders={"snapshot": SP.decider("grouped", check=True)})
        rep = self.S.replay_traces(self.traces, sr=sr)
        st = dict(SP.GROUPED_STATS)
        print("[grouped snapshot agreement]", st, "games exact:", rep.ok)
        self.assertTrue(rep.ok, rep)  # every game equals the recorded legacy game, not just >= 99% of decisions
        self.assertGreater(st["checked"], 0)
        self.assertGreaterEqual(st["agree"] / st["checked"], 0.99, st)
        self.assertLess(st["forwards"], st["decisions"])  # requests really were grouped


if __name__ == "__main__":
    unittest.main()
