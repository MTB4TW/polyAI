#!/usr/bin/env python
"""Merge evaluation folders that each played a range of seeds (same settings) into one folder, and optionally pair
it with baselines (game by game, as tools/evaluate_polybots.py --baseline does).

    python tools/merge_eval_chunks.py --chunks DIR1 DIR2 ... --out outputs/evaluations/NAME [--baseline DIR ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import evaluate_polybots as ev  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--chunks", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--baseline", nargs="*", type=Path, default=[])
    args = p.parse_args(argv)
    rows, configs = [], []
    for d in args.chunks:
        rows += [json.loads(line) for line in open(d / "episodes.jsonl")]
        configs.append(json.loads((d / "config.json").read_text()))
    keys = [(r["opponent"], r["seed"], r["seat"], r["map"]) for r in rows]
    if len(set(keys)) != len(keys):
        raise SystemExit("the chunks overlap")
    rows.sort(key=lambda r: (r["opponent"], r["seed"], r["seat"]))
    args.out.mkdir(parents=True, exist_ok=False)
    config = dict(configs[0])
    seeds = sorted({r["seed"] for r in rows})
    config.update(seeds=[seeds[0], seeds[-1]], merged_from=[str(d) for d in args.chunks],
                  merged=datetime.now(timezone.utc).isoformat())
    (args.out / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True, default=str) + "\n")
    with open(args.out / "episodes.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
    summary = {"schema_version": ev.SCHEMA_VERSION, "label": config.get("label"), "by_opponent": ev.summarize(rows),
               "games": len(rows), "finished": datetime.now(timezone.utc).isoformat()}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print({k: (v["games"], round(v["win_rate"], 3), round(v["loss_rate"], 3), round(v["timeout_rate"], 3))
           for k, v in summary["by_opponent"].items()})
    pairs = {}
    for b in args.baseline:
        base = [json.loads(line) for line in open(b / "episodes.jsonl")]
        pairs[str(b)] = ev.paired(rows, base)
        print(b.name, {k: (v["games"], round(v["candidate_win_rate"], 3), round(v["baseline_win_rate"], 3),
                           round(v["difference"], 3), round(v["standard_error"], 3)) for k, v in pairs[str(b)].items()})
    if pairs:
        (args.out / "paired.json").write_text(json.dumps(pairs, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
