#!/usr/bin/env python
"""Pair two finished evaluate_polybots.py folders game by game, after the fact (what --baseline does when the
baseline exists before the run starts). Writes CANDIDATE/paired.json and prints it.

    python tools/pair_polybots_evals.py outputs/evaluations/CANDIDATE outputs/evaluations/BASELINE
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from tools.evaluate_polybots import paired  # noqa: E402


def rows(folder: Path) -> list[dict]:
    return [json.loads(line) for line in open(folder / "episodes.jsonl") if line.strip()]


def config(folder: Path) -> dict:
    path = folder / "config.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("candidate", type=Path)
    p.add_argument("baseline", type=Path)
    p.add_argument("--no-write", action="store_true", help="print only")
    args = p.parse_args(argv)
    # games are keyed on (opponent, seed, seat, map): evaluations of different learner tribes or engines would pair
    # different games without any error, so refuse them
    for key, default in (("learner_tribe", "bardur"), ("engine", "polybots")):
        a, b = (config(f).get(key) or default for f in (args.candidate, args.baseline))
        if a != b:
            raise SystemExit(f"{key} differs ({a} vs {b}): the games are not the same games")
    pair = {"baseline": str(args.baseline), "by_opponent": paired(rows(args.candidate), rows(args.baseline))}
    if not pair["by_opponent"]:
        raise SystemExit("no games in common: the two evaluations used different opponents, seeds, seats or maps")
    if not args.no_write:
        (args.candidate / "paired.json").write_text(json.dumps(pair, indent=2, sort_keys=True) + "\n")
    print(json.dumps(pair, indent=2, sort_keys=True))
    return pair


if __name__ == "__main__":
    main()
