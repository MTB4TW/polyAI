#!/usr/bin/env python
"""L3 with the batched opponent modes (batched-pipeline plan M5h, docs/batched-pipeline/m5h-opponents.md).

tools/batched/vecenv_parity.py's L3 run (BatchedPolybotsVecEnv vs AsyncVectorEnv over legacy envs, obs / rewards /
flags / the whole info dict at every step, global RNG leak check), with the batched side's opponents in the given
modes instead of the exact per-slot ones: `--champion-batch pairsafe` (champion_slots + champion_fast) and
`--snapshot-batch stacked` (snapshot_pool + snapshot_exact) with the snapshot pool. The modes must be exact, so the
run must match the legacy envs bit for bit; the report adds how many opponent decisions went through each batched
path (so a pass cannot come from the modes never firing).

    export PATH=<jdk11>/bin:$PATH POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots KEVINZ_CHAMPION_WEIGHTS=...
    python tools/batched/opponents_parity.py --config league --num-envs 8 --steps 300 \\
        --champion-batch pairsafe --snapshot-batch stacked --snapshot-pool [--kernels all=vec]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def run(config: str, n: int, steps: int, modes: dict, pool: bool, seed: int = 30400, shards: int = 1) -> dict:
    """shards > 1: the batched side is ShardedVecEnv with the same modes and pool (opponent counters are read from
    each shard process)."""
    from tools.batched import vecenv_parity as V

    orig = V.make_batched

    def make_batched(nn, league_seed, **kw):
        from pol_env.Tribes.py.batched.opponents import deciders
        kw.setdefault("modes", dict(modes))
        kw.setdefault("deciders", deciders(modes) or None)
        kw.setdefault("snapshot_pool", pool)
        return orig(nn, league_seed, **kw)

    V.make_batched = make_batched
    try:
        from pol_env.Tribes.py.batched.opponents import champion_fast as CF
        from pol_env.Tribes.py.batched.opponents import champion_slots as CSL
        from pol_env.Tribes.py.batched.opponents import snapshot_exact as SE
        from pol_env.Tribes.py.batched.opponents import snapshot_pool as SP
        for d in (CSL.STATS, SP.STACKED_STATS, SE.STATS):
            for k in d:
                d[k] = 0
        CF.STATS["gemm_states"] = 0
        out = V.run(config, n, steps, seed=seed, league_seed=seed + 1, verbose=False, shards=int(shards),
                    sharded_kw={"modes": dict(modes), "snapshot_pool": pool})
        if int(shards) > 1:
            out["opponent_paths"] = [st.get("opponent_paths") for st in out.get("batched_stats", [])]
        else:
            out["opponent_paths"] = {"champion_slots": dict(CSL.STATS),
                                     "champion_gemm_states": CF.STATS["gemm_states"],
                                     "champion_gemm_selftest": CF.STATS["gemm_selftest"],
                                     "snapshot_stacked": dict(SP.STACKED_STATS),
                                     "snapshot_exact": dict(SE.STATS)}
        out["modes"], out["snapshot_pool"] = modes, pool
        out["kernels"] = os.environ.get("POLYVISION_BATCHED_KERNELS", "all=legacy")
        return out
    finally:
        V.make_batched = orig


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", nargs="+", default=["league"])
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--seed", type=int, default=30400)
    p.add_argument("--champion-batch", default="pairsafe")
    p.add_argument("--snapshot-batch", default="stacked")
    p.add_argument("--snapshot-pool", action="store_true")
    p.add_argument("--kernels", default=None)
    p.add_argument("--shards", type=int, default=1, help="batched side in S shard processes (ShardedVecEnv)")
    a = p.parse_args(argv)
    if a.kernels is not None:
        os.environ["POLYVISION_BATCHED_KERNELS"] = a.kernels
    saved = dict(os.environ)
    bad = 0
    for c in a.config:
        r = run(c, a.num_envs, a.steps, {"champion": a.champion_batch, "snapshot": a.snapshot_batch},
                a.snapshot_pool, a.seed, shards=a.shards)
        kr = [st.get("kernels") for st in r.pop("batched_stats", None) or []]
        r["kernel_reports"] = [{"vec": k.get("vec"), "fallbacks": sum(v["fallback"] for v in k["fallback"].values()),
                                "component_slots": sum(v["slots"] for v in k["fallback"].values())}
                               if isinstance(k, dict) and "fallback" in k else None for k in kr]
        print(json.dumps(r, default=str), flush=True)
        bad += r["mismatch"] is not None or r.get("rng_leak") is not None
        os.environ.clear()
        os.environ.update(saved)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
