"""Vector-env throughput (batched-pipeline plan M2): env steps/s of the legacy envs vs the batched slot machine,
with a seeded random legal action per column (the L3 harness's configurations, tools/batched/vecenv_parity.py).

  legacy_sync    N legacy envs in this process (gymnasium SyncVectorEnv, SAME_STEP): the per-core legacy cost
  legacy_async   N legacy envs in N worker processes (what ppo.py uses); --async-max caps N (CPU budget)
  batched        BatchedPolybotsVecEnv: N slots, one engine Batch, this process
  sharded        shards.ShardedVecEnv: N slots in S shard processes

Opponent batching modes are options of `batched`/`sharded` (--champion-batch, --snapshot-batch). JSON per line.

    POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots .venv/bin/python tools/batched/bench_vecenv.py \\
        --config league --num-envs 8 --steps 150 --kinds legacy_sync batched sharded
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


def make(kind: str, n: int, league_seed: int, shards: int, modes: dict, pool: bool = False):
    import gymnasium as gym
    from tools.batched import vecenv_parity as V
    if kind == "legacy_sync":
        return gym.vector.SyncVectorEnv([V._LegacyThunk(i, league_seed) for i in range(n)],
                                        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    if kind == "legacy_async":
        return V.make_legacy(n, league_seed)
    if kind == "batched":
        from pol_env.Tribes.py.batched.rng import LegacyRng
        from pol_env.Tribes.py.batched.vector_env import make_vec_env
        return make_vec_env(n, modes=modes, snapshot_pool=pool,
                            league_rngs=[LegacyRng(league_seed, i + 1).league_rng(i) for i in range(n)])
    if kind == "sharded":
        from pol_env.Tribes.py.batched.shards import ShardedVecEnv
        return ShardedVecEnv(n, shards=shards, modes=modes, league_seed=league_seed, snapshot_pool=pool)
    raise ValueError(kind)


def bench(kind: str, config: str, n: int, steps: int, warmup: int, shards: int, modes: dict, seed: int = 30500,
          pool: bool = False):
    from tools.batched import vecenv_parity as V
    V.setup(config)
    t0 = time.perf_counter()
    env = make(kind, n, seed + 1, shards, modes, pool)
    startup = time.perf_counter() - t0
    rng = np.random.default_rng([seed, 7])
    try:
        _, infos = env.reset(seed=seed)
        _reset_stats(env, kind)
        episodes, t_run = 0, 0.0
        for t in range(warmup + steps):
            acts = V.choose_actions(infos, n, rng)
            t1 = time.perf_counter()
            _, _, te, tr, infos = env.step(acts)
            if t >= warmup:
                t_run += time.perf_counter() - t1
                episodes += int((te | tr).sum())
        out = {"kind": kind, "config": config, "num_envs": n, "shards": shards if kind == "sharded" else None,
               "modes": modes if kind in ("batched", "sharded") else None, "steps": steps,
               "kernels": os.environ.get("POLYVISION_BATCHED_KERNELS", "all=legacy") if kind in ("batched", "sharded")
               else None,
               "startup_s": round(startup, 1), "env_steps_per_s": round(n * steps / t_run, 1),
               "ms_per_vector_step": round(1000 * t_run / steps, 1), "episodes": episodes}
        prof = _profile(env, kind, n * (warmup + steps))
        if prof:
            out["profile"] = prof
        return out
    finally:
        env.close()


def _machine_stats(env, kind):
    if kind == "batched":
        return [env.machine.stats]
    if kind == "sharded":
        return env.stats()
    return []


def _reset_stats(env, kind):
    """Zero the machine counters after the reset so the profile covers steps only (in-process shard only)."""
    if kind == "batched":
        m = env.machine
        for k, v in list(m.stats.items()):
            if isinstance(v, (int, float)):
                m.stats[k] = type(v)(0)
        if m.observer is not None:
            from pol_env.Tribes.py.batched import kernels as K
            K.reset_stats()
            if hasattr(m.observer.kset, "stats"):
                m.observer.kset.stats.clear()   # the pipeline's own fallback counts
            st = m.observer.stats
            for k, v in list(st.items()):
                st[k] = {} if isinstance(v, dict) else type(v)(0)


def _profile(env, kind, rows):
    """Per learner row (one slot's step), summed over shards: machine time, engine, the observation pipeline and
    each kernel's share (ms per learner row; shards run in parallel, so these are CPU, not wall, ms)."""
    stats = _machine_stats(env, kind)
    if not stats:
        return None
    tot = lambda k: sum(float(s.get(k, 0.0)) for s in stats)  # noqa: E731
    out = {"rows": rows, "ms_machine": 1e3 * tot("seconds_total") / rows,
           "ms_engine": 1e3 * tot("seconds_engine") / rows, "ms_observe": 1e3 * tot("seconds_observe") / rows,
           "observes_per_row": tot("observes") / rows,
           "slots_per_observe_call": tot("observes") / max(1.0, tot("observe_calls"))}
    kern: dict = {}
    fb: dict = {}
    for s in stats:
        k = s.get("kernels")
        if not k:
            continue
        p = k["pipeline"]
        kern["translate"] = kern.get("translate", 0.0) + p["seconds_translate"]
        out["translations_per_row"] = out.get("translations_per_row", 0.0) + p.get("translations", 0) / rows
        for name, sec in p["seconds_kernels"].items():
            kern[name] = kern.get(name, 0.0) + sec
        for name, v in k["fallback"].items():
            a = fb.setdefault(name, [0, 0])
            a[0] += v["fallback"]
            a[1] += v["slots"]
    if kern:
        out["ms_kernels"] = {k: round(1e3 * v / rows, 4) for k, v in kern.items()}
        out["fallback"] = {k: f"{a}/{b}" for k, (a, b) in fb.items()}
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="league")
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--shards", type=int, default=2)
    p.add_argument("--async-max", type=int, default=3, help="legacy_async uses min(N, this) workers")
    p.add_argument("--champion-batch", default="exact")
    p.add_argument("--snapshot-batch", default="batch1")
    p.add_argument("--kinds", nargs="+", default=["legacy_sync", "batched", "sharded"])
    p.add_argument("--kernels", default=None, help="kernel flag for batched/sharded (POLYVISION_BATCHED_KERNELS)")
    p.add_argument("--snapshot-pool", action="store_true", help="batched/sharded: one model per league snapshot")
    p.add_argument("--seed", type=int, default=30500)
    a = p.parse_args(argv)
    if a.kernels is not None:
        os.environ["POLYVISION_BATCHED_KERNELS"] = a.kernels
    saved = dict(os.environ)
    modes = {"champion": a.champion_batch, "snapshot": a.snapshot_batch}
    for k in a.kinds:
        n = min(a.num_envs, a.async_max) if k == "legacy_async" else a.num_envs
        r = bench(k, a.config, n, a.steps, a.warmup, a.shards, modes, seed=a.seed, pool=a.snapshot_pool)
        r["snapshot_pool"] = bool(a.snapshot_pool) if k in ("batched", "sharded") else None
        print(json.dumps(r), flush=True)
        os.environ.clear()
        os.environ.update(saved)


if __name__ == "__main__":
    main()
