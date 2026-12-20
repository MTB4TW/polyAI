"""--track for the ragged trainer (wandb_track.py) and polybots evaluations in wandb_log_eval.py (CHANGELOG 166).
No JVM, no network: W&B is replaced by fakes."""
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from py_rl.cleanrl.cleanrl import wandb_track  # noqa: E402


class FakeWriter:
    def __init__(self):
        self.scalars, self.texts, self.closed = [], [], False

    def add_scalar(self, name, value, step):
        self.scalars.append((name, value, step))

    def add_text(self, tag, text):
        self.texts.append((tag, text))

    def flush(self):
        self.flushed = True

    def close(self):
        self.closed = True


class FakeConfig(dict):
    def update(self, values, allow_val_change=False):
        self.allow_val_change = allow_val_change
        super().update(values)


class FakeRun:
    def __init__(self, **kw):
        self.kw, self.rows, self.metrics, self.finished = kw, [], [], None
        self.steps = []
        self.config = FakeConfig(kw.get("config") or {})
        self.id, self.entity, self.project = kw.get("id"), kw.get("entity"), kw.get("project")

    def log(self, row, step=None):
        assert step is not None and step == row["global_step"], (step, row)  # CHANGELOG 174: Step = env step
        self.steps.append(step)
        self.rows.append(dict(row))

    def define_metric(self, name, step_metric=None):
        self.metrics.append((name, step_metric))

    def finish(self, exit_code=0):
        self.finished = exit_code


def fake_args(**kw):
    base = dict(wandb_project_name="cleanRL", wandb_entity=None, exp_name="x", seed=1, track=True, save_model=False)
    base.update(kw)
    return types.SimpleNamespace(**base)


class WandbTrackTest(unittest.TestCase):
    def test_project_name_default_becomes_team_project(self):
        self.assertEqual(wandb_track.project_name(fake_args(), environ={}), "polyAI")
        self.assertEqual(wandb_track.project_name(fake_args(), environ={"WANDB_PROJECT": "p2"}), "p2")
        self.assertEqual(wandb_track.project_name(fake_args(wandb_project_name="mine"), environ={"WANDB_PROJECT": "p2"}),
                         "mine")

    def test_run_id_is_kept_in_the_run_folder(self):
        with tempfile.TemporaryDirectory() as d:
            ids = iter(["abc123", "zzz999"])
            first = wandb_track.run_id_for(d, new_id=lambda: next(ids))
            again = wandb_track.run_id_for(d, new_id=lambda: next(ids))
            self.assertEqual(first, "abc123")
            self.assertEqual(again, "abc123")  # --resume continues the same W&B run
            self.assertEqual(Path(d, wandb_track.RUN_ID_FILE).read_text().strip(), "abc123")

    def test_start_resumes_by_id_and_tees_scalars_per_step(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, wandb_track.RUN_ID_FILE).write_text("keepme\n")
            runs = []

            def init(**kw):
                runs.append(FakeRun(**kw))
                return runs[-1]

            w = FakeWriter()
            tee = wandb_track.start(w, fake_args(), {"slots": 512}, d, "RUN", init=init)
            run = runs[0]
            self.assertEqual(run.kw["id"], "keepme")
            self.assertEqual(run.kw["resume"], "allow")
            self.assertEqual(run.kw["project"], wandb_track.project_name(fake_args()))
            self.assertEqual(run.config["batched_slots"], 512)
            self.assertIn(("*", "global_step"), run.metrics)
            tee.add_scalar("a", 1.0, 10)
            tee.add_scalar("b", 2, 10)
            tee.add_scalar("bad", float("nan"), 10)  # TensorBoard only
            tee.add_scalar("a", 3.0, 7)  # an async update's older step: a row of its own
            tee.add_scalar("c", 4.0, 20)
            tee.add_text("t", "x")
            tee.update_config({"training_reward_weights": {"w": 1}})
            tee.close()
            self.assertEqual(run.rows, [{"global_step": 10, "a": 1.0, "b": 2.0}, {"global_step": 7, "a": 3.0},
                                        {"global_step": 20, "c": 4.0}])  # no --save-model: sent as steps complete
            self.assertEqual(len(w.scalars), 5)  # TensorBoard gets every scalar, the NaN included
            self.assertEqual(w.texts, [("t", "x")])
            self.assertTrue(w.closed)
            self.assertEqual(run.finished, 0)
            self.assertEqual(run.config["training_reward_weights"], {"w": 1})
            self.assertTrue(run.config.allow_val_change)

    def test_rows_wait_for_a_checkpoint_and_abort_keeps_only_covered_rows(self):
        run = FakeRun()
        tee = wandb_track.WandbTee(FakeWriter(), run, defer_to_checkpoints=True, covered_step=100)
        for step in (110, 120, 130):
            tee.add_scalar("a", float(step), step)
        tee.add_scalar("loss", 0.5, 110)  # an async update logged at its rollout's older step
        self.assertEqual(run.rows, [])  # nothing is covered by a checkpoint yet
        tee.checkpoint(120)  # signal-handler safe: no W&B call
        self.assertEqual(run.rows, [])
        tee.add_scalar("a", 140.0, 140)
        self.assertEqual(run.rows, [{"global_step": 110, "a": 110.0, "loss": 0.5}, {"global_step": 120, "a": 120.0}])
        tee.abort(143)  # SIGTERM: 130 and 140 stay TensorBoard-only (a resume from 120 logs them again)
        self.assertEqual([r["global_step"] for r in run.rows], [110, 120])
        self.assertEqual(run.finished, 143)

    def test_close_sends_everything_and_abort_active_uses_the_exit_code(self):
        run = FakeRun()
        tee = wandb_track.WandbTee(FakeWriter(), run, defer_to_checkpoints=True)
        tee.add_scalar("a", 1.0, 5)
        tee.close()
        self.assertEqual(run.rows, [{"global_step": 5, "a": 1.0}])
        self.assertEqual(wandb_track.exit_code_of(SystemExit(143)), 143)
        self.assertEqual(wandb_track.exit_code_of(SystemExit(None)), 0)
        self.assertEqual(wandb_track.exit_code_of(RuntimeError("x")), 1)
        run2 = FakeRun()
        wandb_track._ACTIVE = wandb_track.WandbTee(FakeWriter(), run2, defer_to_checkpoints=False)
        wandb_track._ACTIVE.add_scalar("a", 1.0, 3)
        wandb_track.abort_active(SystemExit(143))
        self.assertEqual((run2.rows, run2.finished, wandb_track._ACTIVE), ([{"global_step": 3, "a": 1.0}], 143, None))
        wandb_track.abort_active(SystemExit(1))  # nothing active: no-op

    def test_scrub_paths(self):
        root = Path("/u/repo/.worktrees/wt")
        self.assertEqual(wandb_track.scrub_path("/u/repo/.worktrees/wt/runs/x/m.cleanrl_model", root), "runs/x/m.cleanrl_model")
        self.assertEqual(wandb_track.scrub_path("/u/repo/runs/human_bc/d", root), "runs/human_bc/d")
        self.assertEqual(wandb_track.scrub_path("/elsewhere/secret/dir/m.pt", root), "m.pt")
        self.assertEqual(wandb_track.scrub_path("checkpoint:/u/repo/runs/B.cleanrl_model", root),
                         "checkpoint:runs/B.cleanrl_model")
        self.assertEqual(wandb_track.scrub_path("0:1.0,0.6:1.0", root), "0:1.0,0.6:1.0")
        self.assertEqual(wandb_track.scrub_paths({"a": ["/x/y/z.json", 3], "b": "plain"}, root),
                         {"a": ["z.json", 3], "b": "plain"})

    def test_ppo_batched_finishes_the_run_on_errors(self):
        src = (ROOT / "py_rl/cleanrl/cleanrl/ppo_batched.py").read_text()
        self.assertIn("wandb_track.abort_active(exc)", src)
        ragged = (ROOT / "py_rl/cleanrl/cleanrl/ppo_ragged.py").read_text()
        # started after the argument checks: right before the stop handlers, not at the writer's creation
        self.assertLess(ragged.index("writer = SummaryWriter(run_dir)"), ragged.index("writer = wandb_track.start("))
        self.assertLess(ragged.index("writer = wandb_track.start("), ragged.index("stop_requests = resume_lib.StopRequests("))
        self.assertEqual(ragged.count("writer.checkpoint("), 2)

    def test_tee_delegates_other_attributes(self):
        tee = wandb_track.WandbTee(FakeWriter(), FakeRun())
        tee.flush()  # nothing pending: no row
        self.assertEqual(tee.run.rows, [])
        self.assertEqual(tee.scalars, [])

    def test_ragged_build_args_accepts_track(self):
        src = (ROOT / "py_rl/cleanrl/cleanrl/ppo_ragged.py").read_text()
        self.assertNotIn('("track", "--track")', src)
        self.assertIn("wandb_track.start(writer, args, opts, run_dir, run_name, start_step=start_step)", src)


class PolybotsEvalLogTest(unittest.TestCase):
    def setUp(self):
        import wandb_log_eval
        self.mod = wandb_log_eval
        self.summary = {"schema_version": "polybots_eval_v1", "games": 4, "label": "polybots diagnostic",
                        "by_opponent": {"rush": {"win_rate": 0.75, "games": 2, "flag": True, "name": "x"},
                                        "champion_polybots": {"win_rate": 0.25, "games": 2}}}
        self.paired = {"baseline": "outputs/evaluations/BASE",
                       "by_opponent": {"rush": {"difference": 0.1, "standard_error": 0.02, "games": 2,
                                                "metrics": {"monuments": {"difference": 0.5, "standard_error": 0.1}}}}}

    def test_detects_polybots_summaries(self):
        self.assertTrue(self.mod.is_polybots(self.summary))
        self.assertFalse(self.mod.is_polybots({"policies": {}}))

    def test_metrics(self):
        m = self.mod.polybots_metrics(self.summary, self.paired)
        self.assertEqual(m["rush/win_rate"], 0.75)
        self.assertEqual(m["champion_polybots/win_rate"], 0.25)
        self.assertNotIn("rush/flag", m)  # booleans and strings are not metrics
        self.assertNotIn("rush/name", m)
        self.assertEqual(m["vs_baseline/rush/difference"], 0.1)
        self.assertEqual(m["vs_baseline/rush/monuments/difference"], 0.5)
        self.assertEqual(m["vs_baseline/evaluation"], "BASE")
        self.assertEqual(self.mod.polybots_metrics(self.summary)["games"], 4)

    def test_snapshot_opponents_get_short_labels(self):
        s = {"schema_version": "polybots_eval_v1",
             "by_opponent": {"snapshot:/Users/x/runs/RUN/model_checkpoint_5.cleanrl_model": {"win_rate": 0.5}}}
        m = self.mod.polybots_metrics(s)
        keys = [k for k in m if k != "games"]
        self.assertEqual(len(keys), 1)
        key = keys[0]
        self.assertTrue(key.startswith("snapshot:RUN_model_checkpoint_5"))
        self.assertNotIn("/Users", key)
        self.assertEqual(key.count("/"), 1)

    def test_rows_and_config(self):
        cols, rows = self.mod.polybots_rows(self.summary)
        self.assertEqual(cols, ["opponent", "games", "win_rate"])
        self.assertEqual(rows, [["champion_polybots", 2, 0.25], ["rush", 2, 0.75]])
        cfg = self.mod.polybots_config({"model_path": "/x/runs/RUN/model_checkpoint_5.cleanrl_model",
                                        "protocol": {"name": "S0"}, "policy": "argmax"}, Path("/e/EVAL"))
        self.assertEqual((cfg["run"], cfg["checkpoint"], cfg["protocol"], cfg["canonical"]),
                         ("RUN", "model_checkpoint_5.cleanrl_model", "S0", False))

    def test_resolve_any_finds_polybots_folders_by_name(self):
        name = "kevin_lev_n2_kevin_lev_n2_3_246897_s0_5001x200"
        if not (ROOT / "outputs/evaluations" / name).is_dir():
            self.skipTest("lever evaluation folder not present")
        self.assertEqual(self.mod.resolve_any(name), ROOT / "outputs/evaluations" / name)
        self.assertIsNone(self.mod.resolve_any("no_such_evaluation_folder"))

    def test_real_lever_eval_folder_if_present(self):
        folder = ROOT / "outputs/evaluations/kevin_lev_n2_kevin_lev_n2_3_246897_s0_5001x200"
        if not folder.is_dir():
            self.skipTest("lever evaluation folder not present")
        summary = json.loads((folder / "summary.json").read_text())
        paired = json.loads((folder / "paired.json").read_text())
        m = self.mod.polybots_metrics(summary, paired)
        self.assertAlmostEqual(m["champion_polybots/win_rate"], 0.3075)
        self.assertAlmostEqual(m["vs_baseline/champion_polybots/difference"], 0.085)


class BackfillTest(unittest.TestCase):
    def setUp(self):
        import wandb_backfill_tb
        self.mod = wandb_backfill_tb

    def test_merge_cuts_at_the_resumed_checkpoint(self):
        crashed = {("a", 10): 1.0, ("a", 20): 2.0, ("a", 25): 2.5, ("a", 30): 3.0}
        resumed = {("a", 28): 28.0, ("a", 40): 40.0}  # resumed from checkpoint 20, first rollout ends at 28
        merged = self.mod.merge_segments([crashed, resumed], checkpoint_steps=[10, 20, 40])
        self.assertEqual(merged, {("a", 10): 1.0, ("a", 20): 2.0, ("a", 28): 28.0, ("a", 40): 40.0})

    def test_merge_later_segment_replaces_from_its_first_step(self):
        crashed = {("a", 10): 1.0, ("a", 20): 2.0, ("a", 30): 3.0, ("b", 30): 9.0}
        resumed = {("a", 20): 20.0, ("a", 40): 40.0}
        merged = self.mod.merge_segments([crashed, {}, resumed])
        self.assertEqual(merged, {("a", 10): 1.0, ("a", 20): 20.0, ("a", 40): 40.0})

    def test_rows_by_step_sorted_and_finite(self):
        rows = self.mod.rows_by_step({("a", 20): 2.0, ("b", 20): float("inf"), ("a", 10): 1.0, ("b", 10): 5.0})
        self.assertEqual(rows, [{"global_step": 10, "a": 1.0, "b": 5.0}, {"global_step": 20, "a": 2.0}])

    def test_parse_hparams_and_config(self):
        text = "|param|value|\n|-|-|\n|seed|1|\n|exp_name|kevin_lev|\n|init_from|None|\n|schedule|0:1.0,1.0:0.0|"
        cfg = self.mod.parse_hparams(text)
        self.assertEqual(cfg, {"seed": 1, "exp_name": "kevin_lev", "init_from": None, "schedule": "0:1.0,1.0:0.0"})
        full = self.mod.run_config({"hyperparameters": text, "meta/action_interface": json.dumps(
            {"training_reward_weights": {"w": 1}, "network_arch": "spatial_resnet_composed", "other": 2})})
        self.assertEqual(full["training_reward_weights"], {"w": 1})
        self.assertEqual(full["network_arch"], "spatial_resnet_composed")
        self.assertNotIn("other", full)

    def test_backfill_writes_one_run_and_refuses_twice(self):
        from torch.utils.tensorboard import SummaryWriter
        with tempfile.TemporaryDirectory() as d:
            run_dir = Path(d) / "RUN"
            w = SummaryWriter(str(run_dir))
            w.add_text("hyperparameters", "|param|value|\n|-|-|\n|seed|3|")
            for step in (100, 200):
                w.add_scalar("charts/SPS", step / 10, step)
                w.add_scalar("losses/value_loss", 0.5, step)
            w.close()
            Path(run_dir, "model_checkpoint_200.cleanrl_model").write_bytes(b"")
            runs = []

            def init(**kw):
                runs.append(FakeRun(**kw))
                runs[-1].url = "https://example.invalid/run"
                return runs[-1]

            dry = self.mod.backfill(run_dir, "polyAI", None, ["backfill"], dry_run=True, init=init)
            self.assertEqual((dry["rows"], runs), (2, []))
            r = self.mod.backfill(run_dir, "polyAI", None, ["backfill"], init=init)
            run = runs[0]
            self.assertEqual(run.kw["id"], Path(run_dir, wandb_track.RUN_ID_FILE).read_text().strip())
            self.assertEqual(run.kw["config"]["seed"], 3)
            self.assertEqual(run.kw["config"]["final_checkpoint_step"], 200)
            self.assertEqual(run.rows, [{"global_step": 100, "charts/SPS": 10.0, "losses/value_loss": 0.5},
                                        {"global_step": 200, "charts/SPS": 20.0, "losses/value_loss": 0.5}])
            self.assertEqual(run.finished, 0)
            self.assertEqual(r["url"], "https://example.invalid/run")
            with self.assertRaises(self.mod.BackfillSkip):
                self.mod.backfill(run_dir, "polyAI", None, ["backfill"], init=init)
            first_id = run.kw["id"]
            again = self.mod.backfill(run_dir, "polyAI", None, ["backfill"], force=True, init=init)
            self.assertNotEqual(runs[1].kw["id"], first_id)  # --force: a new W&B run, never the same rows twice
            self.assertEqual(again["rows"], 2)

    def test_backfill_skips_a_folder_tracked_live(self):
        with tempfile.TemporaryDirectory() as d:
            run_dir = Path(d) / "RUN"
            run_dir.mkdir()
            wandb_track.write_run_id(str(run_dir), "live1234")
            with self.assertRaises(self.mod.BackfillSkip) as cm:
                self.mod.backfill(run_dir, "polyAI", None, ["backfill"], init=lambda **kw: self.fail("no init"))
            self.assertFalse(cm.exception.error)
            self.assertIn("--track", str(cm.exception))

    def test_main_continues_past_bad_folders(self):
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as d:
            empty = Path(d) / "EMPTY"
            empty.mkdir()
            out = io.StringIO()
            with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as cm:
                self.mod.main([str(empty), str(Path(d) / "MISSING"), "--dry-run"])
            self.assertEqual(cm.exception.code, 1)
            lines = [json.loads(x) for x in out.getvalue().splitlines()]
            self.assertEqual([("skipped" in x) for x in lines], [True, True])


if __name__ == "__main__":
    unittest.main()


class FakeLiveRun(FakeRun):
    def log(self, row, step=None):
        assert step is None  # the live run's Step is W&B's row counter
        self.rows.append(dict(row))


class LiveRunTest(unittest.TestCase):
    def test_live_enabled_is_opt_in(self):
        self.assertFalse(wandb_track.live_enabled({}))
        self.assertTrue(wandb_track.live_enabled({"POLYVISION_WANDB_LIVE": "1"}))

    def test_live_run_logs_elo_against_wall_hours_and_keeps_its_id(self):
        with tempfile.TemporaryDirectory() as d:
            runs = []
            init = lambda **kw: runs.append(FakeLiveRun(**kw)) or runs[-1]
            live = wandb_track.start_live(fake_args(), d, "r1", init=init)
            self.assertEqual(runs[0].kw["name"], "r1-live")
            self.assertEqual(runs[0].kw["group"], "r1")
            self.assertIn(("*", "time/wall_hours"), runs[0].metrics)
            live.log({"elo/estimate": 900.0, "elo_tribe/Oumaji": 1100.0, "charts/SPS": 5.0,
                      "elo/score_x": float("nan")}, 0.5, 1234)
            self.assertEqual(runs[0].rows, [{"elo/estimate": 900.0, "elo_tribe/Oumaji": 1100.0,
                                             "time/wall_hours": 0.5, "global_step": 1234}])
            wandb_track.start_live(fake_args(), d, "r1", init=init)  # resume: same id
            self.assertEqual(runs[0].kw["id"], runs[1].kw["id"])
            tee = wandb_track.WandbTee(FakeWriter(), FakeRun(id="m"))
            tee.live = live
            tee.close(0)
            self.assertEqual(runs[0].finished, 0)

    def test_live_run_never_breaks_training(self):
        with tempfile.TemporaryDirectory() as d:
            def boom(**kw):
                raise RuntimeError("no network")
            self.assertIsNone(wandb_track.start_live(fake_args(), d, "r1", init=boom))
            bad = FakeLiveRun()
            bad.log = lambda row, step=None: (_ for _ in ()).throw(RuntimeError("x"))
            live = wandb_track.LiveRun(bad)
            live.log({"elo/estimate": 1.0}, 0.1, 1)
            live.log({"elo/estimate": 1.0}, 0.2, 2)  # stopped after the first failure, no exception
