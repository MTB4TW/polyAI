"""Merge worker folders of one polybots evaluation (same settings, disjoint seeds) into one folder.

    python tools/merge_polybots_evals.py OUT WORKER_DIR [WORKER_DIR ...] [--baseline FOLDER ...]

Keeps the first worker's config (with "seeds" widened and a "workers" list), concatenates episodes.jsonl (refusing
duplicate games), writes summary.json (tools/evaluate_polybots.summarize) and, with --baseline, paired.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import evaluate_polybots as ev  # noqa: E402

SETTINGS = ("engine", "learner_tribe", "map", "max_turns", "policy", "model_path", "search", "seats", "opponents")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("workers", nargs="+", type=Path)
    p.add_argument("--baseline", nargs="*", type=Path, default=[])
    p.add_argument("--mixed-opponents", action="store_true",
                   help="workers may cover different opponents (same settings otherwise); config lists the union")
    args = p.parse_args(argv)
    configs = [json.loads((w / "config.json").read_text()) for w in args.workers]
    def norm(v):
        """Settings with file paths reduced to file names (the same checkpoint on the Mac and on a VM)."""
        if isinstance(v, dict):
            return {k: norm(x) for k, x in v.items()}
        if isinstance(v, list):
            return [norm(x) for x in v]
        if isinstance(v, str) and "/" in v:
            head, _, tail = v.rpartition(":") if v.startswith("snapshot:") else ("", "", v)
            return (head + ":" if head else "") + Path(tail).name
        return v

    for c, w in zip(configs[1:], args.workers[1:]):
        diff = [k for k in SETTINGS if norm(c.get(k)) != norm(configs[0].get(k))
                and not (args.mixed_opponents and k == "opponents")]
        if diff:
            sys.exit(f"{w}: settings differ from {args.workers[0]}: {diff}")
    rows, keys = [], set()
    for w in args.workers:
        if not (w / "summary.json").exists():
            sys.exit(f"{w}: not finished (no summary.json)")
        for line in open(w / "episodes.jsonl"):
            if line.strip():
                r = json.loads(line)
                k = (r["opponent"], r["seed"], r["seat"], r["map"])
                if k in keys:
                    sys.exit(f"duplicate game {k} in {w}")
                keys.add(k)
                rows.append(r)
    rows.sort(key=lambda r: (r["opponent"], r["seed"], r["seat"]))
    cfg = dict(configs[0])
    cfg["seeds"] = [min(c["seeds"][0] for c in configs), max(c["seeds"][1] for c in configs)]
    if args.mixed_opponents:
        cfg["opponents"] = sorted({o for c in configs for o in c["opponents"]})
    cfg["workers"] = [{"folder": w.name, "seeds": c["seeds"], "opponents": c["opponents"], "started": c.get("started")}
                      for w, c in zip(args.workers, configs)] if args.mixed_opponents else [{"folder": w.name, "seeds": c["seeds"], "started": c.get("started")}
                      for w, c in zip(args.workers, configs)]
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True, default=str) + "\n")
    with open(args.out / "episodes.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
    summary = {"schema_version": ev.SCHEMA_VERSION, "label": cfg.get("label"), "by_opponent": ev.summarize(rows),
               "games": len(rows), "merged": datetime.now(timezone.utc).isoformat(),
               "merged_from": [w.name for w in args.workers]}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    if args.baseline:
        pairs = []
        for b in args.baseline:
            base = [json.loads(line) for line in open(b / "episodes.jsonl") if line.strip()]
            pairs.append({"baseline": str(b), "by_opponent": ev.paired(rows, base)})
        (args.out / "paired.json").write_text(json.dumps(pairs, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary["by_opponent"], indent=1))


if __name__ == "__main__":
    main()
