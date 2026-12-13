#!/usr/bin/env python
"""Collect-only A/B of ragged layouts, interleaved per collect (diagnostic, not canonical).

Every layout is built once and kept alive; the benchmark then runs one collect of --rows learner rows per layout in
turn, round after round (A, B, C, A, B, C, ...), so a change in machine load hits every layout alike instead of
whole runs (bench_combined.py's unit). No learner: the policy is the allfeat 1M agent through TorchRowPolicy on the
trainer's device (MPS: bucketed rows, as ppo_ragged.py), so this measures collection, the part --ragged-pipeline
changes. Environment: the coach-v1 mix of bench_combined.py, all-on (all=vec, pairsafe, stacked + pool, FE=1),
privileged rows through shared memory.

Layout syntax: S x K [m M]: S shard processes, K lanes per shard (--ragged-pipeline K; 1 = the plain
ShardedRaggedScheduler), min lanes M (--ragged-pipeline-min-lanes). Example:

    python tools/batched/bench_pipeline.py --layouts 4x1 4x2 4x2m2 2x1 2x2 --slots 512 --rounds 8 --device mps
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def parse_layout(s: str):
    m = re.fullmatch(r"(\d+)x(\d+)(?:m(\d+))?", s)
    if not m:
        raise SystemExit(f"layout {s!r}: SxK or SxKmM")
    return int(m.group(1)), int(m.group(2)), int(m.group(3) or 1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layouts", nargs="+", default=["4x1", "4x2"])
    ap.add_argument("--slots", type=int, default=512)
    ap.add_argument("--rows", type=int, default=4096)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=1, help="rounds dropped from the summary")
    ap.add_argument("--device", default="mps", choices=("mps", "cpu", "cuda"))
    ap.add_argument("--torch-threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=30700)
    ap.add_argument("--out", type=Path, default=None, help="JSONL of every collect")
    ap.add_argument("--pin-memory", action="store_true",
                    help="the policy stages its inputs in pinned host memory (--rollout-pin-memory; CUDA only)")
    ap.add_argument("--autocast", choices=("off", "bf16"), default="off",
                    help="rollout forwards under bf16 autocast (--rollout-autocast; not exact)")
    a = ap.parse_args(argv)

    from tools.batched.bench_combined import coach_env
    env = coach_env(True)
    for k in [k for k in os.environ if k.startswith("POLYVISION_")]:
        os.environ.pop(k)
    os.environ.update(env)
    from pol_env.Tribes.py.environment_contract import PRIVILEGED_OBS_ENV_VAR
    os.environ[PRIVILEGED_OBS_ENV_VAR] = "1"
    os.environ["POLYVISION_BATCHED_KERNELS"] = "all=vec"

    import torch
    from pol_env.Tribes.py.batched.rng import CounterRng
    from pol_env.Tribes.py.batched.scheduler import PipelinedShardedRaggedScheduler, ShardedRaggedScheduler
    from py_rl.cleanrl.cleanrl.batched_sampler import GumbelSampler, TorchRowPolicy
    from tools.batched.ragged_invariance import load_agent
    from tools.batched.record_traces import ALLFEAT_1M

    torch.set_num_threads(a.torch_threads)
    spec = {"champion_batch": "pairsafe", "snapshot_batch": "stacked", "snapshot_pool": True, "engine_workers": 1,
            "kernels": "all=vec", "observe_min": 0.0}
    layouts = []
    for name in a.layouts:
        S, K, M = parse_layout(name)
        t0 = time.perf_counter()
        if K > 1:
            sched = PipelinedShardedRaggedScheduler(a.slots, S, K, spec, legal_trim=32, priv=True, min_lanes=M)
        else:
            sched = ShardedRaggedScheduler(a.slots, S, spec, legal_trim=32, priv=True)
        sched.reset(seed=a.seed)
        layouts.append((name, sched))
        print(f"[BENCH] {name}: built and reset in {time.perf_counter() - t0:.1f}s", flush=True)
    sched0 = layouts[0][1]
    agent, meta = load_agent(ALLFEAT_1M, sched0.observation_space, sched0.action_space)
    dev = torch.device(a.device)
    agent = agent.to(dev)
    fwd = {}
    if a.pin_memory:
        if dev.type != "cuda":
            raise SystemExit("--pin-memory needs --device cuda")
        fwd["pin_memory"] = True
    if a.autocast != "off":
        fwd["autocast"] = a.autocast
    policy = TorchRowPolicy(agent, dev, GumbelSampler(CounterRng(a.seed)), features=meta["actor_mode"] == "legal_features",
                            bucket_rows=dev.type != "cpu", **fwd)
    recs = {name: [] for name, _ in layouts}
    # every counter in the scheduler's stats is cumulative over the run (the shards' too): difference them per collect
    counters = ("seconds_policy", "forwards", "seconds_wait", "pipeline_partial_ticks", "overlapped_forwards", "ticks")
    prev = {name: dict.fromkeys(counters, 0) for name, _ in layouts}
    for r in range(a.rounds):
        for name, sched in layouts:
            t0 = time.perf_counter()
            b = sched.collect(policy, a.rows)
            dt = time.perf_counter() - t0
            st = b.stats
            d = {k: st.get(k, 0) - prev[name][k] for k in counters}
            prev[name] = {k: st.get(k, 0) for k in counters}
            rec = {"layout": name, "round": r, "rows": len(b.store), "seconds": round(dt, 3),
                   "rows_per_s": round(len(b.store) / dt, 1), "policy_s": round(d["seconds_policy"], 3),
                   "forwards": int(d["forwards"]), "wait_s": round(d["seconds_wait"], 3),
                   "load": round(os.getloadavg()[0], 2), "partial_ticks": int(d["pipeline_partial_ticks"]),
                   "overlapped_forwards": int(d["overlapped_forwards"]), "ticks": int(d["ticks"])}
            recs[name].append(rec)
            print(json.dumps(rec), flush=True)
            if a.out:
                with open(a.out, "a") as f:
                    f.write(json.dumps(rec) + "\n")
    print("| layout | collects | rows/s median (min-max) | collect s median | policy s / collect | forwards / collect | "
          "rows / forward |")
    print("|---|---|---|---|---|---|---|")
    base = None
    for name, _ in layouts:
        rs = recs[name][a.warmup:]
        rps = [x["rows_per_s"] for x in rs]
        med = statistics.median(rps)
        base = base or med
        print(f"| {name} | {len(rs)} | {med:.0f} ({min(rps):.0f}-{max(rps):.0f}), {med / base:.2f}x | "
              f"{statistics.median([x['seconds'] for x in rs]):.2f} | "
              f"{statistics.median([x['policy_s'] for x in rs]):.2f} | "
              f"{statistics.median([x['forwards'] for x in rs]):.0f} | "
              f"{statistics.median([x['rows'] / max(1, x['forwards']) for x in rs]):.0f} |")
    # paired: per round, each layout's rows/s over the first layout's in the same round
    if len(layouts) > 1:
        first = layouts[0][0]
        for name, _ in layouts[1:]:
            ratios = [y["rows_per_s"] / x["rows_per_s"] for x, y in zip(recs[first][a.warmup:], recs[name][a.warmup:])]
            print(f"[BENCH] paired {name} / {first}: median {statistics.median(ratios):.3f} "
                  f"(min {min(ratios):.3f}, max {max(ratios):.3f}, n={len(ratios)})")
    for _name, sched in layouts:
        sched.close()


if __name__ == "__main__":
    main()
