#!/usr/bin/env python
"""Win rate against an opponent (default: the champion) versus wall-clock training hours, per training run.

    python tools/winrate_vs_hours.py runs/PolybotsCombat-v0__NAME__1__T [MORE RUNS ...] \
        [--evals outputs/evaluations] [--opponent champion_polybots] [--target 30 40 50] [--plot out.png|out.svg]

For every checkpoint X.cleanrl_model in a run folder, finds the polybots evaluation folders (tools/evaluate_polybots.py
or tools/eval_protocol.py: config.json + summary.json) whose model_path names that checkpoint (matched on the run
folder's name and the checkpoint's file name, so folders evaluated from another worktree or machine still match). When
a checkpoint has several evaluations, the one with the most games against --opponent is used (ties: the latest).

Training hours per checkpoint, first source that exists:
  sidecar  - `training_wallclock_seconds` in X.cleanrl_model.action_interface.json (written by the trainer)
  mtime    - the checkpoint file's modification time minus the run's start: the epoch in the first
             events.out.tfevents.<epoch>.* file, else the trailing epoch of the run folder's name
             (Env__exp__seed__<epoch>), else the earliest file modification time in the folder.
The source is printed per row. mtime hours include any pause between a stop and its --resume (into the same
folder) and are wrong if the folder was copied without keeping modification times. Neither counts the training
of an --init-from checkpoint.

Also reports, per run and target, the first evaluated checkpoint whose win rate reaches the target ("hours to X%").
These are polybots diagnostics (not canonical results); the game counts and seeds are printed so that 80-game screens
and 400-game S0 evaluations are not mistaken for one another.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SIDECAR_SUFFIX = ".action_interface.json"
WALLCLOCK_KEY = "training_wallclock_seconds"
STEP_RE = re.compile(r"_(\d+)$")


def checkpoint_step(path: Path) -> int | None:
    m = STEP_RE.search(path.stem)
    return int(m.group(1)) if m else None


def run_start(run_dir: Path) -> tuple[float, str]:
    """(epoch seconds the run started, how that was found)."""
    events = []
    for f in run_dir.glob("events.out.tfevents.*"):
        parts = f.name.split(".")
        if len(parts) > 3 and parts[3].isdigit():
            events.append(int(parts[3]))
    if events:
        return float(min(events)), "tfevents"
    tail = run_dir.name.rsplit("__", 1)[-1]
    if tail.isdigit() and len(tail) >= 9:
        return float(tail), "run-name"
    mtimes = [f.stat().st_mtime for f in run_dir.iterdir() if f.is_file()]
    if not mtimes:
        raise ValueError(f"{run_dir}: empty")
    return min(mtimes), "earliest-file"


def checkpoint_hours(model: Path, start: float, start_source: str) -> tuple[float, str]:
    sidecar = Path(str(model) + SIDECAR_SUFFIX)
    if sidecar.is_file():
        try:
            value = json.loads(sidecar.read_text()).get(WALLCLOCK_KEY)
        except (OSError, json.JSONDecodeError):
            value = None
        if isinstance(value, (int, float)) and value >= 0:
            return float(value) / 3600.0, "sidecar"
    return (model.stat().st_mtime - start) / 3600.0, f"mtime-{start_source}"


def load_evals(roots: list[Path]) -> dict[tuple[str, str], list[dict]]:
    """{(run folder name, checkpoint file name): [evaluation records]} for every polybots evaluation under roots."""
    out: dict[tuple[str, str], list[dict]] = {}
    folders = []
    for root in roots:
        if (root / "config.json").is_file():
            folders.append(root)
        else:
            folders += sorted(p.parent for p in root.glob("*/config.json"))
    for folder in folders:
        try:
            config = json.loads((folder / "config.json").read_text())
            summary = json.loads((folder / "summary.json").read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if not str(config.get("schema_version", "")).startswith("polybots_eval") or not config.get("model_path"):
            continue
        model = Path(config["model_path"])
        out.setdefault((model.parent.name, model.name), []).append(
            {"dir": folder, "config": config, "by_opponent": summary.get("by_opponent", {}),
             "finished": summary.get("finished", "")})
    return out


def pick_eval(records: list[dict], opponent: str) -> dict | None:
    have = [r for r in records if opponent in r["by_opponent"]]
    if not have:
        return None
    return max(have, key=lambda r: (r["by_opponent"][opponent]["games"], r["finished"]))


def collect(run_dir: Path, evals: dict, opponent: str) -> list[dict]:
    start, start_source = run_start(run_dir)
    rows = []
    for model in sorted(run_dir.glob("*.cleanrl_model"), key=lambda p: (checkpoint_step(p) or -1, p.name)):
        rec = pick_eval(evals.get((run_dir.name, model.name), []), opponent)
        if rec is None:
            continue
        s = rec["by_opponent"][opponent]
        n, p = int(s["games"]), float(s["win_rate"])
        hours, source = checkpoint_hours(model, start, start_source)
        seeds = rec["config"].get("seeds") or [None, None]
        rows.append({"run": run_dir.name, "checkpoint": model.name, "step": checkpoint_step(model),
                     "hours": hours, "hours_source": source, "games": n, "win_rate": p,
                     "standard_error": math.sqrt(p * (1 - p) / n) if n else float("nan"),
                     "seeds": seeds, "protocol": (rec["config"].get("protocol") or {}).get("name"),
                     "eval_dir": str(rec["dir"])})
    rows.sort(key=lambda r: r["hours"])
    return rows


def hours_to(rows: list[dict], target: float) -> dict | None:
    """The first checkpoint (by training hours) whose win rate reaches `target` (a fraction)."""
    for r in rows:
        if r["win_rate"] >= target - 1e-12:
            return r
    return None


def table(rows: list[dict]) -> str:
    out = [f"{'hours':>7} {'source':<18} {'step':>9} {'games':>5} {'win %':>6} {'+/-SE':>6}  seeds        eval"]
    for r in rows:
        seeds = f"{r['seeds'][0]}-{r['seeds'][1]}" if r["seeds"][0] is not None else "?"
        out.append(f"{r['hours']:7.2f} {r['hours_source']:<18} {r['step'] if r['step'] is not None else '?':>9} "
                   f"{r['games']:5d} {100 * r['win_rate']:6.1f} {100 * r['standard_error']:6.1f}  {seeds:<12} "
                   f"{Path(r['eval_dir']).name}")
    return "\n".join(out)


def write_svg(series: dict[str, list[dict]], path: Path, opponent: str, targets: list[float]) -> None:
    """A dependency-free line chart (used when matplotlib is missing or the path ends in .svg)."""
    w, h, left, right, top, bottom = 760, 420, 60, 200, 30, 50
    pts = [r for rows in series.values() for r in rows]
    xmax = max([r["hours"] for r in pts] + [1e-6]) * 1.05
    colors = ["#2a6fdb", "#d9480f", "#2b8a3e", "#862e9c", "#c92a2a", "#1098ad", "#5c940d", "#e67700"]
    sx = lambda x: left + (w - left - right) * x / xmax  # noqa: E731
    sy = lambda y: top + (h - top - bottom) * (1 - y)  # noqa: E731
    el = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" font-family="sans-serif" '
          f'font-size="12"><rect width="100%" height="100%" fill="white"/>']
    for y in range(0, 101, 20):
        el.append(f'<line x1="{left}" x2="{w - right}" y1="{sy(y / 100):.1f}" y2="{sy(y / 100):.1f}" stroke="#ddd"/>'
                  f'<text x="{left - 6}" y="{sy(y / 100) + 4:.1f}" text-anchor="end">{y}%</text>')
    for t in targets:
        el.append(f'<line x1="{left}" x2="{w - right}" y1="{sy(t):.1f}" y2="{sy(t):.1f}" stroke="#999" '
                  f'stroke-dasharray="4 4"/>')
    for i in range(6):
        x = xmax * i / 5
        el.append(f'<text x="{sx(x):.1f}" y="{h - bottom + 18}" text-anchor="middle">{x:.1f}</text>')
    el.append(f'<text x="{(left + w - right) / 2}" y="{h - 10}" text-anchor="middle">training wall-clock hours</text>')
    el.append(f'<text x="{left}" y="{top - 10}">win rate vs {opponent} (polybots diagnostic)</text>')
    for k, (name, rows) in enumerate(series.items()):
        c = colors[k % len(colors)]
        if rows:
            path_d = " ".join(f"{'M' if i == 0 else 'L'}{sx(r['hours']):.1f},{sy(r['win_rate']):.1f}"
                              for i, r in enumerate(rows))
            el.append(f'<path d="{path_d}" fill="none" stroke="{c}" stroke-width="2"/>')
            for r in rows:
                lo, hi = (max(0.0, r["win_rate"] - r["standard_error"]), min(1.0, r["win_rate"] + r["standard_error"]))
                el.append(f'<line x1="{sx(r["hours"]):.1f}" x2="{sx(r["hours"]):.1f}" y1="{sy(lo):.1f}" '
                          f'y2="{sy(hi):.1f}" stroke="{c}"/><circle cx="{sx(r["hours"]):.1f}" '
                          f'cy="{sy(r["win_rate"]):.1f}" r="3" fill="{c}"/>')
        label = name if len(name) <= 28 else name[:27] + "~"
        el.append(f'<rect x="{w - right + 12}" y="{top + 18 * k}" width="10" height="10" fill="{c}"/>'
                  f'<text x="{w - right + 26}" y="{top + 18 * k + 9}">{label}</text>')
    el.append("</svg>")
    path.write_text("\n".join(el) + "\n")


def plot(series: dict[str, list[dict]], path: Path, opponent: str, targets: list[float]) -> str:
    if path.suffix.lower() == ".svg":
        write_svg(series, path, opponent, targets)
        return str(path)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        svg = path.with_suffix(".svg")
        write_svg(series, svg, opponent, targets)
        return f"{svg} (matplotlib is not installed: wrote SVG instead of {path.name})"
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, rows in series.items():
        ax.errorbar([r["hours"] for r in rows], [100 * r["win_rate"] for r in rows],
                    yerr=[100 * r["standard_error"] for r in rows], marker="o", capsize=3, label=name)
    for t in targets:
        ax.axhline(100 * t, color="grey", linestyle="--", linewidth=0.8)
    ax.set_xlabel("training wall-clock hours")
    ax.set_ylabel(f"win rate vs {opponent} (%)")
    ax.set_title("polybots diagnostic (not canonical)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    return str(path)


def short_name(run: str) -> str:
    parts = run.split("__")
    return parts[1] if len(parts) >= 4 else run


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("runs", nargs="+", type=Path, help="training run folders (runs/PolybotsCombat-v0__*)")
    p.add_argument("--evals", nargs="+", type=Path, default=[REPO_ROOT / "outputs/evaluations"],
                   help="evaluation folders, or folders holding them (default outputs/evaluations)")
    p.add_argument("--opponent", default="champion_polybots")
    p.add_argument("--target", nargs="*", type=float, default=[30.0, 40.0, 50.0], help="win rates in percent")
    p.add_argument("--min-games", type=int, default=1, help="ignore evaluations with fewer games than this")
    p.add_argument("--plot", type=Path, default=None, help="write a chart (.png needs matplotlib; .svg never does)")
    p.add_argument("--json", type=Path, default=None, help="write the rows and hours-to-target as JSON")
    args = p.parse_args(argv)
    evals = load_evals(args.evals)
    targets = [t / 100.0 for t in args.target]
    result = {"opponent": args.opponent, "label": "polybots diagnostic (not canonical)", "runs": {}}
    series = {}
    for run in args.runs:
        run = run.resolve()
        if not run.is_dir():
            raise SystemExit(f"{run}: not a folder")
        rows = [r for r in collect(run, evals, args.opponent) if r["games"] >= args.min_games]
        reach = {}
        for t in targets:
            hit = hours_to(rows, t)
            reach[f"{100 * t:g}"] = (None if hit is None else
                                     {"hours": hit["hours"], "step": hit["step"], "win_rate": hit["win_rate"],
                                      "games": hit["games"], "hours_source": hit["hours_source"]})
        result["runs"][run.name] = {"rows": rows, "hours_to": reach}
        series[short_name(run.name)] = rows
        print(f"\n== {run.name}  (win rate vs {args.opponent}; polybots diagnostic)")
        print(table(rows) if rows else "  no evaluations of this run's checkpoints found")
        for t, hit in reach.items():
            print(f"  hours to {t}%: " + ("not reached" if hit is None else
                                         f"{hit['hours']:.2f} h (step {hit['step']}, {100 * hit['win_rate']:.1f}% "
                                         f"over {hit['games']} games, {hit['hours_source']})"))
    if args.plot is not None:
        print(f"\nplot: {plot(series, args.plot, args.opponent, targets)}")
    if args.json is not None:
        args.json.write_text(json.dumps(result, indent=2, default=str) + "\n")
    return result


if __name__ == "__main__":
    main()
