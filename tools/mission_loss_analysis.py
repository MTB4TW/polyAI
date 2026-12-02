"""Loss analysis over polybots evaluation folders (polybots diagnostic, not canonical).

For each folder and opponent: outcomes by seat, final cities and kills by outcome, and, for folders run with
`--trace` (tools/evaluate_polybots.py, tools/search_polybots.py), the per-turn curves of cities, explored tiles,
units and kills averaged over wins / losses / timeouts.

    python tools/mission_loss_analysis.py FOLDER [FOLDER ...] [--opponent champion_polybots]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

FIELDS = ["turn", "own_cities", "enemy_cities", "kills_ours", "kills_theirs", "explored", "own_units",
          "enemy_units", "own_score", "enemy_score"]
TURNS = [2, 4, 6, 8, 10, 12, 15, 19]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else float("nan")


def at(trace, turn, field):
    """Value of `field` at the start of learner turn `turn`, or the last value if the game ended earlier."""
    i = FIELDS.index(field)
    row = None
    for t in trace:
        if t[0] <= turn:
            row = t
    return row[i] if row else None


def first_turn(trace, cond):
    for t in trace:
        if cond(dict(zip(FIELDS, t))):
            return t[0]
    return None


def analyse(rows, label):
    out = [f"### {label}", ""]
    n = len(rows)
    by = defaultdict(list)
    for r in rows:
        by[r["outcome"]].append(r)
    out.append(f"{n} games: " + ", ".join(f"{k} {len(v)} ({len(v) / n:.0%})" for k, v in sorted(by.items())))
    for seat in (1, 2):
        s = [r for r in rows if r["seat"] == seat]
        if s:
            out.append(f"- seat {seat}: " + ", ".join(
                f"{k} {sum(r['outcome'] == k for r in s) / len(s):.0%}" for k in ("win", "loss", "timeout")) +
                f" (n={len(s)})")
    out += ["", "| Outcome | n | turns | own cities (end) | enemy cities (end) | kills ours | kills theirs | kill ratio |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k in ("win", "loss", "timeout"):
        v = by.get(k, [])
        if not v:
            continue
        ko, kt = mean([r["kills_ours"] for r in v]), mean([r["kills_theirs"] for r in v])
        out.append(f"| {k} | {len(v)} | {mean([r['learner_turns'] for r in v]):.1f} | "
                   f"{mean([r['own_cities'] for r in v]):.2f} | {mean([r['enemy_cities'] for r in v]):.2f} | "
                   f"{ko:.1f} | {kt:.1f} | {ko / kt if kt else float('nan'):.2f} |")
    traced = [r for r in rows if r.get("trace")]
    if traced:
        out += ["", f"Per-turn means (start of learner turn t; {len(traced)} traced games):", "",
                "| Field | Outcome | " + " | ".join(f"t={t}" for t in TURNS) + " |",
                "|---|---|" + "---:|" * len(TURNS)]
        for field in ("own_cities", "enemy_cities", "explored", "own_units", "enemy_units", "kills_ours",
                      "kills_theirs"):
            for k in ("win", "loss", "timeout"):
                v = [r for r in traced if r["outcome"] == k]
                if v:
                    out.append(f"| {field} | {k} | " + " | ".join(
                        f"{mean([at(r['trace'], t, field) for r in v]):.1f}" for t in TURNS) + " |")
        for k in ("win", "loss", "timeout"):
            v = [r for r in traced if r["outcome"] == k]
            if not v:
                continue
            behind = [first_turn(r["trace"], lambda d: d["enemy_cities"] > d["own_cities"]) for r in v]
            third = [first_turn(r["trace"], lambda d: d["own_cities"] >= 3) for r in v]
            peak = [max(t[1] for t in r["trace"]) for r in v]
            out.append(f"- {k}: behind on cities at some turn in {sum(b is not None for b in behind) / len(v):.0%} "
                       f"(first at t={mean(behind):.1f}); reached 3 cities in "
                       f"{sum(t is not None for t in third) / len(v):.0%} (at t={mean(third):.1f}); "
                       f"peak cities {mean(peak):.2f}; end cities {mean([r['own_cities'] for r in v]):.2f}")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--opponent", default=None)
    args = p.parse_args(argv)
    lines = []
    for d in args.folders:
        rows = [json.loads(line) for line in open(d / "episodes.jsonl") if line.strip()]
        for opp in sorted({r["opponent"] for r in rows}):
            if args.opponent and opp != args.opponent:
                continue
            name = opp if not opp.startswith("snapshot:") else "snapshot:" + Path(opp).name
            lines += analyse([r for r in rows if r["opponent"] == opp], f"{d.name} vs {name}") + [""]
    print("\n".join(lines))


if __name__ == "__main__":
    main()
