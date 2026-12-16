"""Encoder interleaving (batched-pipeline plan M2, design_parity 6.3): one learner encoder shared by every slot.

`WrapperEncoder.encode` writes wrapper fields (_turn_count, _controlled_tribe_id, the queued village captures) and
uses shared memo caches. A shard with ONE learner encoder object for all its slots (the slots' observation points
interleave every round) must give exactly what the legacy env gives (one encoder per game): the trace games are
replayed with the full L1 comparison (tools/batched/slot_replay.py). Until this passes on every recorded set the
slot machine keeps one `encoder.copy()` per slot (the default); the shared mode is never used in training.

Needs engine_fast, JDK 11 on PATH and POLYVISION_RUN_JAVA_TESTS=1 (champion games: KEVINZ_CHAMPION_WEIGHTS).
POLYVISION_BATCHED_L1_SETS adds recorded sets (e.g. "full").
"""

import os
import sys
import unittest
from pathlib import Path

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


@unittest.skipUnless(RUN_JAVA and _engine_ok(), "needs engine_fast, the JVM and POLYVISION_RUN_JAVA_TESTS=1")
class EncoderInterleavingTest(unittest.TestCase):
    def setUp(self):
        self._environ = dict(os.environ)
        self._cwd = os.getcwd()
        os.environ.update(POLYVISION_COMBAT_MODE="1", POLYVISION_ENGINE="polybots")

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._environ)
        os.chdir(self._cwd)

    def test_one_shared_learner_encoder_equals_one_per_game(self):
        from tools.batched import slot_replay as S
        from tools.batched import traces as T

        have = S.setup_coach_process()
        traces = list(T.iter_traces(FIXTURE_SMOKE))
        for s in ["edge"] + os.environ.get("POLYVISION_BATCHED_L1_SETS", "").split():
            if (T.TRACE_ROOT / s).exists() or Path(s).exists():
                traces += list(T.iter_traces(s))
        sr = S.SlotReplay(min(32, len(traces)), share_encoder=True)
        encs = {id(e.encoder) for e in sr.machine.slots}
        self.assertEqual(len(encs), 1)
        rep = S.replay_traces(traces, have_champion=have, sr=sr)
        self.assertTrue(rep.ok, str(rep))
        self.assertGreaterEqual(rep.traces, 8)


if __name__ == "__main__":
    unittest.main()
