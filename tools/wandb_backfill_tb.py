#!/usr/bin/env python
"""Backfill a finished run's TensorBoard scalars into W&B (CHANGELOG 166).

For runs trained without W&B logging (e.g. the ragged trainer before --track existed). Each run folder becomes one
W&B run (job type "train", tag "backfill", named after the folder) in the same format as `--track`: x-axis
`global_step`, one row per step. The W&B run id is kept in `<run dir>/wandb_run_id.txt` (wandb_track.RUN_ID_FILE),
so a later `--resume --track` of that folder continues the same W&B run, and backfilling the same folder twice
reuses the id (it refuses unless --force: the second pass would log the rows again).

Resumed runs hold several event files. They are read oldest first; a later file (a resume) restarts at the newest
checkpoint before its first logged step, so the earlier files' points past that checkpoint are dropped (they were
superseded and never reached the final weights). `--track` (wandb_track.py) sends rows the same way: only up to the
last checkpoint before a crash.

A folder already logged live with `--track` (it has wandb_run_id.txt but no wandb_backfilled.json) or already
backfilled is skipped: logging into that W&B run again would duplicate every row. `--force` backfills it into a new
W&B run (a fresh id, written to wandb_run_id.txt). A folder that cannot be backfilled is reported and skipped; the
exit status is 1 if any folder was skipped for an error.

The config (absolute paths shortened, wandb_track.scrub_paths) holds the trainer's hyperparameter table (TensorBoard text "hyperparameters") and the run records in
the "meta/action_interface" text (training_reward_weights, training_run_config with the POLYVISION_* variables).

Usage:
    python tools/wandb_backfill_tb.py RUN_DIR [RUN_DIR ...] [--project P] [--entity E] [--tag T] [--dry-run]

Project and entity: --project/--entity, else WANDB_PROJECT/WANDB_ENTITY, else project "polyAI" under the default
entity.
"""
from __future__ import annotations

import argparse
import ast
import glob
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from py_rl.cleanrl.cleanrl import wandb_track  # noqa: E402

DEFAULT_PROJECT = "polyAI"
BACKFILL_MARK = "wandb_backfilled.json"


def event_files(run_dir: Path) -> list[Path]:
    files = [Path(p) for p in glob.glob(str(run_dir / "events.out.tfevents.*"))]

    def wall(p: Path):  # events.out.tfevents.<unix seconds>.<host>.<pid>.<n>
        try:
            return (int(p.name.split(".")[3]), p.name)
        except (IndexError, ValueError):
            return (int(p.stat().st_mtime), p.name)
    return sorted(files, key=wall)


def read_events(path: Path) -> tuple[dict, dict]:
    """({(tag, step): value} scalars, {tag: text}) of one event file."""
    from tensorboard.backend.event_processing.event_file_loader import EventFileLoader
    from tensorboard.util import tensor_util

    scalars, texts = {}, {}
    for event in EventFileLoader(str(path)).Load():
        if not event.HasField("summary"):
            continue
        for v in event.summary.value:
            kind = v.WhichOneof("value")
            if kind == "simple_value":
                scalars[(v.tag, int(event.step))] = float(v.simple_value)
                continue
            if kind != "tensor":
                continue
            plugin = v.metadata.plugin_data.plugin_name
            arr = tensor_util.make_ndarray(v.tensor)
            if plugin == "text":
                item = arr.reshape(-1)[0] if arr.size else b""
                texts[v.tag.rsplit("/text_summary", 1)[0]] = item.decode("utf-8", "replace") \
                    if isinstance(item, bytes) else str(item)
            elif arr.size == 1:
                scalars[(v.tag, int(event.step))] = float(arr.reshape(-1)[0])
    return scalars, texts


class BackfillSkip(Exception):
    """This folder is not backfilled (the message says why); `error` False for an expected skip."""

    def __init__(self, message: str, error: bool = True):
        super().__init__(message)
        self.error = error


def merge_segments(segments: list[dict], checkpoint_steps=()) -> dict:
    """Oldest first; a later segment restarts at the newest checkpoint before its first step (else at its first
    step), and replaces the earlier points past it."""
    merged: dict = {}
    ckpts = sorted(int(c) for c in checkpoint_steps)
    for seg in segments:
        if not seg:
            continue
        first = min(step for _, step in seg)
        before = [c for c in ckpts if c < first]
        if merged and before:
            cut = before[-1]
            merged = {k: v for k, v in merged.items() if k[1] <= cut}
        else:
            merged = {k: v for k, v in merged.items() if k[1] < first}
        merged.update(seg)
    return merged


def rows_by_step(scalars: dict) -> list[dict]:
    by_step: dict[int, dict] = {}
    for (tag, step), value in scalars.items():
        if math.isfinite(value):
            by_step.setdefault(step, {})[tag] = value
    return [{"global_step": step, **by_step[step]} for step in sorted(by_step)]


def _value(text: str):
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def parse_hparams(text: str) -> dict:
    """The trainer's '|param|value|' markdown table."""
    out = {}
    for line in (text or "").splitlines():
        parts = line.strip().split("|")
        if len(parts) >= 4 and parts[1] not in ("param", "-", ""):
            out[parts[1]] = _value("|".join(parts[2:-1]))
    return out


def run_config(texts: dict) -> dict:
    return wandb_track.scrub_paths(_run_config(texts))


def _run_config(texts: dict) -> dict:
    config = parse_hparams(texts.get("hyperparameters", ""))
    try:
        meta = json.loads(texts.get("meta/action_interface") or "{}")
    except json.JSONDecodeError:
        meta = {}
    config.update({k: v for k, v in meta.items() if k.startswith("training_")})
    if meta.get("network_arch"):
        config.setdefault("network_arch", meta["network_arch"])
    return config


def load_run(run_dir: Path) -> tuple[list[dict], dict, list[Path]]:
    files = event_files(run_dir)
    segments, texts = [], {}
    for f in files:
        s, t = read_events(f)
        segments.append(s)
        for k, v in t.items():
            texts.setdefault(k, v)  # the first segment's hyperparameters (a resume writes them again)
    return rows_by_step(merge_segments(segments, checkpoints(run_dir))), run_config(texts), files


def checkpoints(run_dir: Path) -> list[int]:
    steps = []
    for p in run_dir.glob("model_checkpoint_*.cleanrl_model"):
        try:
            steps.append(int(p.name[len("model_checkpoint_"):-len(".cleanrl_model")]))
        except ValueError:
            pass
    return sorted(steps)


def backfill(run_dir: Path, project: str, entity, tags, dry_run=False, force=False, init=None) -> dict:
    if not run_dir.is_dir():
        raise BackfillSkip(f"{run_dir}: not a folder")
    mark = run_dir / BACKFILL_MARK
    if mark.exists() and not force:
        raise BackfillSkip(f"already backfilled ({json.loads(mark.read_text()).get('url')}); --force for a new W&B run",
                           error=False)
    if wandb_track.read_run_id(str(run_dir)) and not mark.exists() and not force:
        raise BackfillSkip("already logged live with --track (wandb_run_id.txt); --force for a new W&B run",
                           error=False)
    rows, config, files = load_run(run_dir)
    if not rows:
        raise BackfillSkip("no TensorBoard scalars")
    ckpts = checkpoints(run_dir)
    config.update({"backfilled_from_tensorboard": True, "event_files": [f.name for f in files],
                   "final_checkpoint_step": ckpts[-1] if ckpts else None})
    report = {"run": run_dir.name, "rows": len(rows), "first_step": rows[0]["global_step"],
              "last_step": rows[-1]["global_step"], "event_files": len(files),
              "metrics": len({k for r in rows for k in r} - {"global_step"})}
    if dry_run:
        return report
    if init is None:
        import wandb
        init = wandb.init
    run_id = wandb_track.write_run_id(str(run_dir), wandb_track.new_run_id()) if force else \
        wandb_track.run_id_for(str(run_dir))
    run = init(project=project, entity=entity, id=run_id, resume="allow",
               name=run_dir.name, job_type="train", tags=list(tags), config=config)
    run.define_metric("global_step")
    run.define_metric("*", step_metric="global_step")
    for row in rows:  # step=: W&B's Step axis is the environment step (CHANGELOG 174)
        run.log(row, step=int(row["global_step"]))
    url = getattr(run, "url", None)
    run.finish()
    mark.write_text(json.dumps({"url": url, "id": getattr(run, "id", None), **report}, indent=1) + "\n")
    return {**report, "url": url}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--project")
    p.add_argument("--entity")
    p.add_argument("--tag", action="append", default=[], help="extra W&B tag (repeatable); 'backfill' is always set")
    p.add_argument("--dry-run", action="store_true", help="read and merge only; print what would be logged")
    p.add_argument("--force", action="store_true", help="log again a folder that was already backfilled")
    args = p.parse_args(argv)
    project = args.project or os.environ.get("WANDB_PROJECT") or DEFAULT_PROJECT
    entity = args.entity or os.environ.get("WANDB_ENTITY") or None
    failed = 0
    for d in args.run_dirs:
        run_dir = Path(d).resolve()
        try:
            r = backfill(run_dir, project, entity, ["backfill", *args.tag], args.dry_run, args.force)
        except BackfillSkip as e:
            failed += int(e.error)
            r = {"run": run_dir.name, "skipped": str(e)}
        print(json.dumps(r), flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
