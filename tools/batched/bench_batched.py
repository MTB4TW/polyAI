"""Benchmarks of the batched pipeline (plan sections M0b and 5). JSON on stdout (and --json PATH).

  --mode engine   EngineBatch ticks/s and decisions/s at G slots (default 256, 1024, 4096) with W engine workers
                  (default 8): every playing slot steps one uniformly random legal row (no Resign / EndMatch);
                  finished slots are reset. Reported per tick: step (engine), fetch (views + moves + previews +
                  status + winner through the cache), pick (the benchmark's own numpy policy, not engine cost),
                  reset, and the optional outputs (other_views, progression, city_work) measured on some ticks.

                  Read `decisions_per_s_with_legacy_outputs` against the plan's ~124k decisions/s: the legacy path
                  reads other_views, progression and city_work at every state (privileged obs, reward, champion),
                  which roughly doubles the per-tick engine cost; `engine_decisions_per_s` leaves them out. The
                  random policy keeps games short and early (about 32 legal rows per slot, few games finish in a
                  few hundred ticks); mid-game states in the traces have 100-240 legal rows, so these numbers are an
                  upper bound for the mid-game, not a measurement of it.

  --mode trainer  (M1) real ppo.py with --backend async|multigame --workers W --games-per-worker M: trainer SPS,
                  p50/p99 vector step time and barrier efficiency. Implemented in tools/batched/bench_trainer.py,
                  which takes the remaining arguments (see its docstring).

Later milestones add --mode component (us per learner row, legacy vs vec, on the full traces).

    POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots .venv/bin/python tools/batched/bench_batched.py --mode engine
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def bench_engine(G: int, workers: int, ticks: int, warmup: int, seed: int = 0, optional_every: int = 10) -> dict:
    from pol_env.Tribes.py.batched.engine_batch import EngineBatch
    from tools.batched.replay_parity import _random_rows

    rng = np.random.default_rng(seed)
    eb = EngineBatch(G, workers)
    never = np.array([int(dict(eb.ef.KINDS)[k]) for k in ("Resign", "EndMatch")], np.int64)
    next_seed = 50000 + 100000 * seed
    t0 = time.perf_counter()
    eb.reset(np.arange(G), np.arange(next_seed, next_seed + G), [10, 7], map=1, mode=4, action_limit=3000)
    next_seed += G
    t_initial_reset = time.perf_counter() - t0
    tot = {"step": 0.0, "fetch": 0.0, "pick": 0.0, "reset": 0.0, "other_views": 0.0, "progression+city_work": 0.0}
    n_opt, decisions, resets, rows_seen = 0, 0, 0, 0
    for k in range(warmup + ticks):
        timed = k >= warmup
        a = time.perf_counter()
        tick = eb.fetch()
        b = time.perf_counter()
        if timed and (k - warmup) % optional_every == 0:
            tick.other()
            c = time.perf_counter()
            tick.progression()
            tick.city_work()
            d = time.perf_counter()
            tot["other_views"] += c - b
            tot["progression+city_work"] += d - c
            n_opt += 1
            b = time.perf_counter()
        rows = _random_rows(tick, rng, never)
        c = time.perf_counter()
        applied = eb.step(rows)
        d = time.perf_counter()
        st = eb.fetch().status
        e = time.perf_counter()
        fin = np.flatnonzero(st != 1)
        if len(fin):
            eb.reset(fin, np.arange(next_seed, next_seed + len(fin)), [10, 7], map=1, mode=4, action_limit=3000)
            next_seed += len(fin)
        f = time.perf_counter()
        if timed:
            tot["fetch"] += (b - a) + (e - d)
            tot["pick"] += c - b
            tot["step"] += d - c
            tot["reset"] += f - e
            decisions += int((applied == 1).sum())
            resets += len(fin)
            rows_seen += int(tick.moves_off[-1])
    engine_s = tot["step"] + tot["fetch"] + tot["reset"]
    return {
        "G": G, "workers": workers, "ticks": ticks, "warmup": warmup,
        "initial_reset_ms_per_game": 1000 * t_initial_reset / G,
        "ms_per_tick": {k: 1000 * v / (n_opt if k in ("other_views", "progression+city_work") else ticks)
                        for k, v in tot.items()},
        "decisions": decisions, "games_reset": resets, "mean_legal_rows_per_slot": rows_seen / (ticks * G),
        "engine_ticks_per_s": ticks / engine_s,
        "engine_decisions_per_s": decisions / engine_s,
        "decisions_per_s_with_pick": decisions / (engine_s + tot["pick"]),
        # every tick paying the optional outputs too, as the legacy path does at every state
        "decisions_per_s_with_legacy_outputs": decisions / (
            engine_s + ticks * (tot["other_views"] + tot["progression+city_work"]) / max(n_opt, 1)),
        "step_only_decisions_per_s": decisions / tot["step"],
    }


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--mode" in argv and argv[argv.index("--mode") + 1:argv.index("--mode") + 2] == ["trainer"]:
        i = argv.index("--mode")
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import bench_trainer

        return bench_trainer.main(argv[:i] + argv[i + 2:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("engine", "trainer"), default="engine")
    ap.add_argument("--G", default="256,1024,4096")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--ticks", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)
    out = {"mode": args.mode, "machine": os.uname().machine, "cpu_count": os.cpu_count(), "results": []}
    try:
        from pol_env.Tribes.py.batched.spec import engine_pin

        out.update(engine_pin())
    except Exception:
        pass
    for g in [int(x) for x in args.G.split(",") if x.strip()]:
        r = bench_engine(g, args.workers, args.ticks, args.warmup)
        out["results"].append(r)
        print(json.dumps(r), file=sys.stderr, flush=True)
    text = json.dumps(out, indent=1)
    print(text)
    if args.json:
        Path(args.json).write_text(text)


if __name__ == "__main__":
    sys.exit(main())
