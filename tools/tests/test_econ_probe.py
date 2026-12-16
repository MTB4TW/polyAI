"""tools/econ_probe.py: summary arithmetic and the metrics hook (CHANGELOG 176)."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools import coach_metrics, econ_probe


class SummaryTest(unittest.TestCase):
    def test_summary(self):
        rows = [dict(roads_turn=10, end_roads=3, end_connected=1, end_farms=2, win=1),
                dict(roads_turn=None, end_roads=0, end_connected=0, end_farms=1, win=0)]
        with tempfile.TemporaryDirectory() as d:
            Path(d, "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            s = econ_probe.summarize(Path(d))
        self.assertEqual((s["games"], s["roads_researched"], s["roads_turn_mean"]), (2, 1, 10.0))
        self.assertEqual((s["roads_per_game"], s["games_with_road"]), (1.5, 1))
        self.assertEqual((s["connected_cities"], s["games_with_connected"], s["farms_per_game"]), (1, 1, 1.5))
        self.assertEqual(s["win_rate"], 0.5)


class HookTest(unittest.TestCase):
    def test_fields_added_and_roads_turn_first_seen(self):
        original = coach_metrics.GameMetrics
        states = iter([dict(end_roads=0, end_farms=0, end_connected=0, roads=False),
                       dict(end_roads=1, end_farms=1, end_connected=0, roads=True),
                       dict(end_roads=2, end_farms=1, end_connected=1, roads=True)])
        try:
            with mock.patch.object(original, "observe", lambda self, t, te: None), \
                    mock.patch.object(original, "finish", lambda self, o: {"win": 1}), \
                    mock.patch.object(econ_probe, "econ_state", lambda turn: next(states)):
                econ_probe.install()
                m = coach_metrics.GameMetrics.__new__(coach_metrics.GameMetrics)
                m._econ = {"roads_turn": None, "end_roads": 0, "end_connected": 0, "end_farms": 0}
                for te in (3, 7, 9):
                    m.observe(None, te)
                out = m.finish("win")
        finally:
            coach_metrics.GameMetrics = original
        self.assertEqual(out, {"win": 1, "roads_turn": 7, "end_roads": 2, "end_connected": 1, "end_farms": 1})


if __name__ == "__main__":
    unittest.main()
