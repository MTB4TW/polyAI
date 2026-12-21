#!/usr/bin/env python3
"""Rate a league's already-published pool snapshots from the roles' logged Elo (CHANGELOG 228).

With POLYVISION_ELO_SNAPSHOT_ANCHORS=1 a role writes <pool>/<snapshot>.elo.json (its elo/estimate at that moment)
whenever it publishes; snapshots published before that have no rating and are ignored as anchors. This tool writes
the missing sidecars from each role's own logged history: the elo/estimate scalar the trainer wrote to TensorBoard
(the events.out.tfevents.* files in the role's run folder, every resume included) or a CSV / JSONL of (step, value).
For each snapshot it takes the value logged at the step nearest the snapshot's step (the step in its
.action_interface.json league_published record, else the <step> of main_<step>), only within --tolerance steps.

    python tools/league_backfill_elo.py --pool runs/league/NAME/pool \\
        --run main=runs/<main run dir> --run league_exploiter=runs/<lexp run dir> [--run main_exploiter=...] \\
        [--history main=elo.csv] [--tolerance 50000] [--tag elo/estimate] [--overwrite] [--dry-run]

Snapshots that already have a rating are kept unless --overwrite. --dry-run prints what would be written. A running
league picks the new sidecars up at its next rescan (POLYVISION_ELO_SNAPSHOT_RELOAD rollouts).
"""
from __future__ import annotations

import argparse
import bisect
import csv
import glob
import json
import os
import re
import sys
from typing import Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from py_rl.cleanrl.cleanrl.combat_metrics import snapshot_rating_path, write_snapshot_rating  # noqa: E402

PREFIX_ROLE = {"main": "main", "mexp": "main_exploiter", "lexp": "league_exploiter"}
SIDECAR_SUFFIX = ".action_interface.json"  # league_roles.SIDECAR_SUFFIX
_MAIN_STEP_RE = re.compile(r"^main_(\d+)$")


def tensorboard_history(run_dir: str, tag: str) -> List[Tuple[int, float]]:
    """(step, value) of `tag` over every event file under run_dir; a step logged twice (a resume repeats steps)
    keeps the later write."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    by_step: Dict[int, Tuple[float, float]] = {}
    for path in sorted(glob.glob(os.path.join(run_dir, "**", "events.out.tfevents.*"), recursive=True)):
        acc = EventAccumulator(path, size_guidance={"scalars": 0})
        acc.Reload()
        if tag not in acc.Tags().get("scalars", []):
            continue
        for ev in acc.Scalars(tag):
            if int(ev.step) not in by_step or ev.wall_time >= by_step[int(ev.step)][0]:
                by_step[int(ev.step)] = (float(ev.wall_time), float(ev.value))
    return sorted((s, v) for s, (_w, v) in by_step.items())


def file_history(path: str, tag: str) -> List[Tuple[int, float]]:
    """(step, value) from a CSV with step and value (or `tag`) columns, or JSONL rows {"step": s, tag or "value": v}."""
    rows: List[Tuple[int, float]] = []
    with open(path, encoding="utf-8") as f:
        if path.endswith(".jsonl"):
            items = (json.loads(line) for line in f if line.strip())
        else:
            items = csv.DictReader(f)
        for it in items:
            v = it.get(tag, it.get("value"))
            s = it.get("step", it.get("global_step"))
            if v in (None, "") or s in (None, ""):
                continue
            rows.append((int(float(s)), float(v)))
    return sorted(rows)


def snapshot_step(path: str) -> Optional[int]:
    """The step a snapshot was published at: its sidecar's league_published.step, else main_<step>'s number."""
    try:
        with open(path + SIDECAR_SUFFIX, encoding="utf-8") as f:
            step = (json.load(f).get("league_published") or {}).get("step")
        if step is not None:
            return int(step)
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    m = _MAIN_STEP_RE.match(os.path.basename(path)[: -len(".cleanrl_model")])
    return int(m.group(1)) if m else None


def nearest(history: List[Tuple[int, float]], step: int, tolerance: int) -> Optional[Tuple[int, float]]:
    """The (step, value) logged nearest `step` (the earlier one on a tie), None if none is within tolerance."""
    if not history:
        return None
    steps = [s for s, _ in history]
    i = bisect.bisect_left(steps, step)
    cands = [history[j] for j in (i - 1, i) if 0 <= j < len(history)]
    best = min(cands, key=lambda sv: (abs(sv[0] - step), sv[0]))
    return best if abs(best[0] - step) <= tolerance else None


def plan(pool: str, histories: Dict[str, List[Tuple[int, float]]], tolerance: int, overwrite: bool = False):
    """[(snapshot path, role, snapshot step, logged step or None, rating or None, note)] for every pool snapshot."""
    out = []
    for path in sorted(glob.glob(os.path.join(pool, "*.cleanrl_model"))):
        stem = os.path.basename(path)[: -len(".cleanrl_model")]
        role = PREFIX_ROLE.get(stem.split("_", 1)[0])
        if role is None:
            continue
        step = snapshot_step(path)
        if os.path.isfile(snapshot_rating_path(path)) and not overwrite:
            out.append((path, role, step, None, None, "already rated"))
        elif step is None:
            out.append((path, role, None, None, None, "no step"))
        elif role not in histories:
            out.append((path, role, step, None, None, f"no history for {role}"))
        else:
            hit = nearest(histories[role], step, tolerance)
            if hit is None:
                out.append((path, role, step, None, None, f"nothing logged within {tolerance} steps"))
            else:
                out.append((path, role, step, hit[0], hit[1], "ok"))
    return out


def _role_paths(items, what):
    out = {}
    for kv in items or []:
        role, _, path = kv.partition("=")
        if role not in PREFIX_ROLE.values() or not path:
            raise SystemExit(f"{what} {kv!r}: expected ROLE=PATH with ROLE in {sorted(PREFIX_ROLE.values())}")
        out[role] = path
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pool", required=True, help="the league's pool folder (<league root>/pool)")
    p.add_argument("--run", action="append", default=[], metavar="ROLE=RUN_DIR",
                   help="a role's run folder (its TensorBoard event files); repeatable")
    p.add_argument("--history", action="append", default=[], metavar="ROLE=FILE",
                   help="a role's (step, value) history as .csv or .jsonl instead of TensorBoard; repeatable")
    p.add_argument("--tag", default="elo/estimate")
    p.add_argument("--tolerance", type=int, default=50_000, help="max steps between the snapshot and the log entry")
    p.add_argument("--overwrite", action="store_true", help="replace existing ratings too")
    p.add_argument("--dry-run", action="store_true", help="print the plan, write nothing")
    a = p.parse_args(argv)
    if not os.path.isdir(a.pool):
        raise SystemExit(f"--pool {a.pool}: not a folder")
    histories = {role: tensorboard_history(d, a.tag) for role, d in _role_paths(a.run, "--run").items()}
    histories.update({role: file_history(f, a.tag) for role, f in _role_paths(a.history, "--history").items()})
    written = 0
    for path, role, step, logged, rating, note in plan(a.pool, histories, a.tolerance, a.overwrite):
        name = os.path.basename(path)
        if rating is None:
            print(f"skip  {name} ({role}, step {step}): {note}")
            continue
        if a.dry_run:
            print(f"would {name} ({role}, step {step}): {rating:.1f} (logged at step {logged})")
            continue
        out = write_snapshot_rating(path, rating, step=step, role=role, logged_step=logged, source="backfill")
        print(f"wrote {name} ({role}, step {step}): {rating:.1f} (logged at step {logged}) -> {out}")
        written += int(out is not None)
    print(f"{written} rating(s) written" + (" (dry run)" if a.dry_run else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
