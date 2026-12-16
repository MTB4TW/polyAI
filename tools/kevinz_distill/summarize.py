#!/usr/bin/env python
"""Summary of generate.py's per-worker stats in a data folder: positions, speed, teacher mass we cannot express."""
import glob
import json
import sys
from pathlib import Path


def summarize(folder):
    S = [json.load(open(f)) for f in sorted(glob.glob(str(Path(folder) / "*_stats.json")))]
    pos = sum(s["positions"] for s in S)
    kinds = {}
    for s in S:
        for a, b in s["unexpressed_by_kind"].items():
            kinds[a] = kinds.get(a, 0.0) + b
    games = sum(s["games"] for s in S)
    out = {"folder": str(folder), "workers": len(S), "games": games, "positions": pos,
           "positions_per_s_total": round(sum(s["positions_per_s"] for s in S), 1),
           "label_ms_per_position": round(1000 * sum(s["label_seconds"] for s in S) / max(1, pos), 2),
           "unexpressed_mass_mean": round(sum(s["unexpressed_sum"] for s in S) / max(1, pos), 4),
           "positions_unexpressed_ge_10pct": round(sum(s["unexpressed_ge_10pct"] for s in S) / max(1, pos), 4),
           "unexpressed_mass_by_kind": {a: round(b / max(1, pos), 4) for a, b in sorted(kinds.items(), key=lambda x: -x[1])},
           "teacher_moves_unexpressible": round(sum(s["teacher_unexpressed_moves"] for s in S)
                                                / max(1, sum(s["teacher_moves"] for s in S)), 4),
           "decisions_without_valid_slot": sum(s["no_valid_slot"] for s in S),
           "wins_seat1": sum(s["wins_seat1"] for s in S), "wins_seat2": sum(s["wins_seat2"] for s in S),
           "undecided": games - sum(s["wins_seat1"] + s["wins_seat2"] for s in S)}
    if any(s.get("student_moves") for s in S):
        out.update({"student_wins": sum(s["student_wins"] for s in S), "student_losses": sum(s["student_losses"] for s in S)})
    return out


if __name__ == "__main__":
    for f in sys.argv[1:]:
        print(json.dumps(summarize(f), indent=2))
