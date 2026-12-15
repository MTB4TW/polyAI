"""tools/eval_protocol.py (seed blocks, merging, pairing) and tools/winrate_vs_hours.py, without playing games."""

import json
import os
import tempfile
import unittest
from pathlib import Path

from tools import eval_protocol as ep
from tools import evaluate_polybots as ev
from tools import winrate_vs_hours as wh


def fake_row(opp, seed, seat, win, index=0):
    out = "win" if win else "loss"
    return {"schema_version": ev.SCHEMA_VERSION, "opponent": opp, "seed": seed, "seat": seat, "map": 1,
            "learner_tribe": 10, "opponent_tribe": 4, "index": index, "outcome": out,
            **{o: int(o == out) for o in ev.OUTCOMES}, "decisions": 100, "learner_turns": 10}


def write_eval(folder: Path, rows, config=None):
    folder.mkdir(parents=True)
    cfg = {"schema_version": ev.SCHEMA_VERSION, "engine": "polybots", "learner_tribe": "oumaji", "policy": "argmax",
           "map": 1, "size": 11, "max_turns": 20, "unit_safety": "off", "model_path": "/x/run/m.cleanrl_model",
           "started": "2026-12-14T00:00:00+00:00", "seeds": [rows[0]["seed"], rows[-1]["seed"]]}
    cfg.update(config or {})
    (folder / "config.json").write_text(json.dumps(cfg))
    with open(folder / "episodes.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    (folder / "summary.json").write_text(json.dumps({"by_opponent": ev.summarize(rows), "finished": "z"}))


class ProtocolTest(unittest.TestCase):
    def test_blocks_cover_seeds_in_order(self):
        seeds = range(5001, 5201)
        for k in (1, 3, 7, 16, 500):
            blocks = ep.split_seeds(seeds, k)
            self.assertEqual([s for b in blocks for s in b], list(seeds))
            self.assertLessEqual(max(map(len, blocks)) - min(map(len, blocks)), 1)
            self.assertEqual(len(blocks), min(k, 200))

    def test_reserved_seeds_are_refused(self):
        for bad in (range(101, 102), range(590, 610), range(1360, 1361), range(29999, 30001)):
            with self.assertRaises(SystemExit):
                ep.check_seeds(bad)
        ep.check_seeds(range(5001, 5201))

    def test_names(self):
        self.assertEqual(ep.protocol_name(200), "S0")
        self.assertEqual(ep.protocol_name(40), "S0-quick80")
        self.assertIn("not the protocol", ep.protocol_name(4))
        m = Path("/r/runs/PolybotsCombat-v0__kevin_ab__1__1797298746/model_checkpoint_525881.cleanrl_model")
        self.assertEqual(ep.default_eval_id(m, 200), "kevin_ab_525881_s0_5001x200")
        self.assertEqual(ep.default_eval_id(m, 40, "p_"), "p_kevin_ab_525881_s0quick_5001x40")

    def test_args(self):
        a = ep.parse_args(["m.cleanrl_model", "--quick"])
        self.assertEqual((a.n_seeds, a.opponents, a.unit_safety), (40, ["champion_polybots", "rush"], "off"))
        self.assertEqual(ep.parse_args(["m.cleanrl_model"]).n_seeds, 200)
        with self.assertRaises(SystemExit):
            ep.parse_args(["a.cleanrl_model", "b.cleanrl_model", "--eval-id", "x"])
        cmd = ep.shard_command("py", Path("m.cleanrl_model"), ["champion_polybots"], range(5001, 5011), "id",
                               Path("/o"), "off")
        joined = " ".join(cmd)
        for part in ("--seed-start 5001", "--seeds 10", "--seats 1 2", "--learner-tribe oumaji", "--policy argmax",
                     "--unit-safety off"):
            self.assertIn(part, joined)

    def test_merge_matches_single_run_order_and_pairs(self):
        opps, seeds = ["champion_polybots", "rush"], range(5001, 5005)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            shards = []
            for k, block in enumerate(ep.split_seeds(seeds, 2)):
                rows = [fake_row(o, s, seat, (s + seat) % 2 == 0, index=i)
                        for i, (o, s, seat) in enumerate((o, s, seat) for o in opps for s in block for seat in (1, 2))]
                write_eval(tmp / f"shard{k}", rows)
                shards.append(tmp / f"shard{k}")
            base_rows = [fake_row(o, s, seat, False) for o in opps for s in seeds for seat in (1, 2)]
            write_eval(tmp / "base", base_rows)
            res = ep.merge(Path("m"), shards, tmp / "out", opps, seeds, {"name": "S0-custom16 (not the protocol)"},
                           tmp / "base")
            merged = [json.loads(line) for line in open(tmp / "out/episodes.jsonl")]
            single = ev.schedule(opps, seeds, (1, 2), 1, learner_tribe=ev.LEARNER_TRIBES["oumaji"])
            self.assertEqual([(r["opponent"], r["seed"], r["seat"], r["index"]) for r in merged],
                             [(g.opponent, g.seed, g.seat, g.index) for g in single])
            self.assertEqual(res["summary"]["rush"]["games"], 8)
            self.assertAlmostEqual(res["paired"]["rush"]["difference"], 0.5)
            cfg = json.loads((tmp / "out/config.json").read_text())
            self.assertEqual(cfg["seeds"], [5001, 5004])
            self.assertIn("not canonical", cfg["label"])
            with self.assertRaises(SystemExit):  # a missing block is refused, not silently merged
                ep.merge(Path("m"), shards[:1], tmp / "out2", opps, seeds, {"name": "x"}, None)

    def test_pairable(self):
        a = {"engine": "polybots", "learner_tribe": "oumaji", "policy": "argmax", "max_turns": 20,
             "unit_safety": None}
        self.assertEqual(ep.check_pairable(a, dict(a, unit_safety="off")), [])
        self.assertTrue(ep.check_pairable(a, dict(a, learner_tribe=None)))  # old configs: bardur
        self.assertTrue(ep.check_pairable(a, dict(a, max_turns=30)))


class WinrateVsHoursTest(unittest.TestCase):
    def test_hours_sources_and_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            run = tmp / "PolybotsCombat-v0__exp__1__1797000000"
            run.mkdir()
            (run / "events.out.tfevents.1797000000.host.1.0").write_text("")
            for step, minutes in ((100, 30), (200, 90), (300, 150)):
                m = run / f"model_checkpoint_{step}.cleanrl_model"
                m.write_text("")
                side = {"actor_mode": "x"}
                if step == 300:
                    side[wh.WALLCLOCK_KEY] = 7200.0
                Path(str(m) + ".action_interface.json").write_text(json.dumps(side))
                os.utime(m, (1797000000 + 60 * minutes, 1797000000 + 60 * minutes))
                write_eval(tmp / "evals" / f"e{step}", [fake_row("champion_polybots", 5001 + i, 1, i < step // 50)
                                                         for i in range(10)],
                           {"model_path": f"/elsewhere/{run.name}/{m.name}"})
            out = wh.main([str(run), "--evals", str(tmp / "evals"), "--target", "30", "50", "70",
                           "--plot", str(tmp / "p.svg"), "--json", str(tmp / "o.json")])
            rows = out["runs"][run.name]["rows"]
            self.assertEqual([round(r["hours"], 2) for r in rows], [0.5, 1.5, 2.0])
            self.assertEqual([r["hours_source"] for r in rows], ["mtime-tfevents", "mtime-tfevents", "sidecar"])
            self.assertEqual([r["win_rate"] for r in rows], [0.2, 0.4, 0.6])
            reach = out["runs"][run.name]["hours_to"]
            self.assertAlmostEqual(reach["30"]["hours"], 1.5)
            self.assertAlmostEqual(reach["50"]["hours"], 2.0)
            self.assertIsNone(reach["70"])
            self.assertTrue((tmp / "p.svg").read_text().startswith("<svg"))

    def test_run_start_fallbacks(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "PolybotsCombat-v0__exp__1__1797000123"
            run.mkdir()
            (run / "a.txt").write_text("")
            self.assertEqual(wh.run_start(run), (1797000123.0, "run-name"))
            other = Path(tmp) / "plain"
            other.mkdir()
            (other / "a.txt").write_text("")
            os.utime(other / "a.txt", (1000, 1000))
            self.assertEqual(wh.run_start(other), (1000.0, "earliest-file"))


if __name__ == "__main__":
    unittest.main()
