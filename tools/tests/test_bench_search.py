"""tools/bench_search.py: the identical-games check and the summary (no engine needed)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

from tools import bench_search as bs


def _transcript(mode, seed=30000, seat=1, moves=None, outcome="loss", times=(2.0, 4.0), row=None):
    moves = moves if moves is not None else [[1, 3, "Move", [1, 2, 3, 4, 5]], [1, 0, "EndTurn", [0, 0, 0, 0, 0]],
                                             [2, 0, "EndTurn", [0, 0, 0, 0, 0]], [1, 0, "EndTurn", [0, 0, 0, 0, 0]]]
    return {"mode": mode, "seed": seed, "seat": seat, "outcome": outcome, "moves": moves,
            "row": row if row is not None else {"outcome": outcome, "decisions": 4, "duration_seconds": 9.0,
                                                "learner_kevinz_turn_ms_total": 123},
            "turns": [{"turn": i + 1, "complete": True, "moves": 1, "decisions": 1, "search_seconds": t,
                       "wall_seconds": t + 0.1} for i, t in enumerate(times)],
            "process_seconds": 10.0, "startup_seconds": 1.0, "fast_champion_on": mode == "fast",
            "fast_encoder_on": mode == "fast", "fast_encoder_stats": {"obs": [5, 0]}}


class BenchSearchTest(unittest.TestCase):
    def test_parse_seeds(self):
        self.assertEqual(bs.parse_seeds("30000-30002,30010"), [30000, 30001, 30002, 30010])

    def test_identical_ignores_timing_fields(self):
        a, b = _transcript("slow"), _transcript("fast", times=(1.0, 1.0))
        b["row"]["duration_seconds"] = 1.0
        b["row"]["learner_kevinz_turn_ms_total"] = 5
        c = bs.compare_games(a, b)
        self.assertTrue(c["identical"])
        self.assertNotIn("row_differences", c)

    def test_first_divergence(self):
        a = _transcript("slow")
        moves = json.loads(json.dumps(a["moves"]))
        moves[2] = [2, 1, "Move", [9, 9, 9, 9, 9]]
        c = bs.compare_games(a, _transcript("fast", moves=moves))
        self.assertFalse(c["identical"])
        self.assertEqual(c["first_divergence"]["move_number"], 2)
        self.assertEqual(c["first_divergence"]["learner_turns_before"], 1)
        self.assertFalse(bs.compare_games(a, _transcript("fast", moves=a["moves"][:3]))["identical"])
        self.assertFalse(bs.compare_games(a, _transcript("fast", outcome="win"))["identical"])

    def test_report(self):
        with tempfile.TemporaryDirectory() as d:
            bench = Path(d)
            (bench / "transcripts").mkdir()
            (bench / "bench_config.json").write_text(json.dumps({"smoke_turns": 0}))
            for t in (_transcript("slow", times=(2.0, 4.0)), _transcript("fast", times=(1.0, 1.0))):
                (bench / "transcripts" / f"{t['mode']}.json").write_text(json.dumps(t))
            s = bs.report(bench)
            self.assertTrue(s["all_identical"])
            self.assertEqual(s["speedup_slow_over_fast_search_seconds_per_turn"]["mean"], 3.0)
            self.assertEqual(s["paired_turn_speedup"]["median"], 3.0)
            self.assertEqual(len((bench / "per_turn.csv").read_text().splitlines()), 5)
            (bench / "transcripts" / "fast.json").unlink()
            self.assertFalse(bs.report(bench)["all_identical"])  # a missing game is not a pass

    def test_report_merge(self):
        with tempfile.TemporaryDirectory() as d:
            benches = []
            for seed in (30000, 30001):
                bench = Path(d) / f"aws_bench_{seed}"
                (bench / "transcripts").mkdir(parents=True)
                (bench / "bench_config.json").write_text(json.dumps({"smoke_turns": 0, "seeds": [seed]}))
                for mode in ("slow", "fast"):
                    (bench / "transcripts" / f"{mode}_seed{seed}_seat1.json").write_text(
                        json.dumps(_transcript(mode, seed=seed)))
                benches.append(bench)
            with self.assertRaises(SystemExit) as e:
                bs.report_main([str(benches[0]), "--merge", str(benches[1])])
            self.assertEqual(e.exception.code, 0)
            s = json.loads((benches[0] / "summary.json").read_text())
            self.assertEqual(s["identical_games"]["identical"], 2)
            self.assertEqual(s["config"]["seeds"], [30000, 30001])


class GuardsTest(unittest.TestCase):
    def test_profile_refuses_non_data_seeds(self):
        for rest in ([], ["--first-seed", "5"], ["--first-seed=29999"], ["--first-seed", "x"]):
            with self.assertRaises(SystemExit) as e:
                bs.profile_main(["--bench-turns", "1", "--", *rest])
            self.assertIn("first-seed", str(e.exception.code))

    def test_flag_value(self):
        self.assertEqual(bs._flag_value(["--a", "1", "--first-seed", "30001"], "--first-seed"), "30001")
        self.assertEqual(bs._flag_value(["--first-seed=30002"], "--first-seed"), "30002")
        self.assertIsNone(bs._flag_value(["--first-seed"], "--first-seed"))

    def test_default_processes_capped_on_mac(self):
        n = bs._default_processes()
        self.assertGreaterEqual(n, 1)
        if sys.platform == "darwin":
            self.assertLessEqual(n, 4)


if __name__ == "__main__":
    unittest.main()
