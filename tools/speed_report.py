"""Training speed from a ppo.py log: steps per second by part and, given the machine's price, dollars per million
steps (cluster/azure/benchmark.sh; docs/azure.md).

ppo.py prints one line per iteration:
  SPS: 512 | progress=... | rollout=1.20s (main cpu 0.40s) update=0.90s wait=0.00s sps_now=830

  .venv/bin/python tools/speed_report.py logs/bench.log --skip 3 --price-per-hour 0.68 --batch 8192

- rollout: wall time collecting one rollout (num_envs x num_steps learner steps); main cpu: the trainer's main
  thread's own CPU time in it (the serial part: policy inference launch, info merging, logging).
- update: the PPO update's wall time. With --async-update it overlaps the next rollout, and wait is how long the
  main thread then waited for it.
- sps_now: steps per second over the iteration (batch / wall time since the previous line).
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys

LINE = re.compile(
    r"^SPS: (?P<sps>\d+) \| progress=(?P<step>[\d,]+)/.*?rollout=(?P<rollout>[\d.]+)s \(main cpu (?P<cpu>[\d.]+)s\)"
    r" update=(?P<update>[\d.]+)s wait=(?P<wait>[\d.]+)s sps_now=(?P<now>\d+)"
)


def parse(path):
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = LINE.search(line.strip())
            if m:
                rows.append({k: float(v.replace(",", "")) for k, v in m.groupdict().items()})
    return rows


def summarize(rows, skip=3, batch=None):
    rows = rows[skip:] if len(rows) > skip else rows
    if not rows:
        return None
    med = lambda k: statistics.median(r[k] for r in rows)
    steps = None
    if len(rows) >= 2:
        steps = rows[-1]["step"] - rows[0]["step"]
    b = batch or (rows[1]["step"] - rows[0]["step"] if len(rows) >= 2 else None)
    out = {
        "iterations": len(rows),
        "sps_now_median": med("now"),
        "sps_now_mean_harmonic": len(rows) / sum(1.0 / max(1.0, r["now"]) for r in rows),
        "rollout_s": med("rollout"),
        "rollout_main_cpu_s": med("cpu"),
        "update_s": med("update"),
        "wait_s": med("wait"),
        "batch": b,
        "steps_measured": steps,
    }
    if b:
        out["rollout_sps"] = b / max(1e-9, out["rollout_s"])
        out["update_sps"] = b / max(1e-9, out["update_s"])
        out["main_thread_ceiling_sps"] = b / max(1e-9, out["rollout_main_cpu_s"])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--skip", type=int, default=3, help="first iterations to leave out (start-up, MPS/CUDA warm-up)")
    ap.add_argument("--batch", type=int, default=None, help="steps per iteration (num_envs x num_steps)")
    ap.add_argument("--price-per-hour", type=float, default=None, help="the machine's price in $/h (you supply it)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    results = {}
    for path in args.logs:
        s = summarize(parse(path), args.skip, args.batch)
        if s is None:
            print(f"{path}: no speed lines (needs ppo.py from CHANGELOG 100 or later)", file=sys.stderr)
            continue
        sps = s["sps_now_mean_harmonic"]
        if args.price_per_hour:
            s["price_per_hour"] = args.price_per_hour
            s["dollars_per_million_steps"] = args.price_per_hour / (sps * 3600.0) * 1e6
            s["hours_per_billion_steps"] = 1e9 / sps / 3600.0
            s["dollars_per_billion_steps"] = s["dollars_per_million_steps"] * 1000.0
        results[path] = s
        if args.json:
            continue
        print(f"== {path}  ({s['iterations']} iterations after skipping {args.skip})")
        print(f"  SPS (end to end)         {sps:9.0f}   (median per iteration {s['sps_now_median']:.0f})")
        if s.get("batch"):
            print(f"  rollout                  {s['rollout_s']:9.2f} s per {s['batch']:.0f} steps = {s['rollout_sps']:.0f} SPS while collecting")
            print(f"    main thread CPU        {s['rollout_main_cpu_s']:9.2f} s  (ceiling {s['main_thread_ceiling_sps']:.0f} SPS if workers were free)")
            print(f"  update                   {s['update_s']:9.2f} s = {s['update_sps']:.0f} SPS of learning")
        print(f"  wait for the learner     {s['wait_s']:9.2f} s per iteration (--async-update)")
        if args.price_per_hour:
            print(f"  cost                     ${s['dollars_per_million_steps']:.3f} per million steps at ${args.price_per_hour}/h; "
                  f"1B steps = {s['hours_per_billion_steps']:.0f} h, ${s['dollars_per_billion_steps']:.0f}")
    if args.json:
        print(json.dumps(results, indent=2))
    return 0 if results else 1


if __name__ == "__main__":
    raise SystemExit(main())
