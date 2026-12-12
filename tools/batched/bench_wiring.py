#!/usr/bin/env python
"""Kernel wiring benchmark (docs/batched-pipeline/wiring.md): trainer SPS of the batched lockstep trainer with the
legacy kernels vs every available vec kernel, at several slot and shard counts.

Each configuration is one real ppo.py run (through py_rl/cleanrl/cleanrl/ppo_batched.py --kernels) on the coach mix (record_traces.COACH_ENV: league with the allfeat 1M snapshot, champion
p=0.5, rush), initialised from allfeat 1M, `--mps --async-update --trim-legal-padding`, 8 epochs, minibatch 512.
The rollout length is chosen so every configuration collects about the same batch (T = max(8, batch // N)).
SPS is ppo.py's per-iteration `sps_now`, the median over iterations 2.. (the first includes start-up).
Diagnostic only.

    python tools/batched/bench_wiring.py --slots 32 128 --shards 1 2 --kernels all=legacy all=vec --iterations 4
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

LAUNCHER = REPO / "py_rl" / "cleanrl" / "cleanrl" / "ppo_batched.py"
PPO_ARGS = [
    "--network-arch", "spatial_resnet_composed", "--actor-mode", "legal_features", "--max-legal-actions", "512",
    "--privileged-critic", "--gamma", "0.99", "--gamma-per-turn", "--no-clip-vloss", "--update-epochs", "8",
    "--target-kl", "0.02", "--ent-coef", "0.01", "--learning-rate", "2.5e-4", "--critic-warmup-steps", "0",
    "--old-logprob-recompute-tol", "0.02", "--trim-legal-padding", "--torch-threads", "4", "--mps",
    "--async-update", "--init-from", str(REPO / "runs/init/allfeat_1m/model_checkpoint_1000000.cleanrl_model"),
]
_ITER_RE = re.compile(r"rollout=([\d.]+)s .*? update=([\d.]+)s wait=([\d.]+)s sps_now=(\d+)")


def coach_env() -> dict:
    from tools.batched.record_traces import ALLFEAT_1M, COACH_ENV

    e = dict(os.environ)
    e.update(COACH_ENV)
    e["POLYVISION_COMBAT_LEAGUE_GLOB"] = str(ALLFEAT_1M)
    if not e.get("KEVINZ_CHAMPION_WEIGHTS"):
        e.pop("POLYVISION_COMBAT_LEAGUE_SCRIPTED", None)
    return e


def run(slots: int, shards: int, kernels: str, iterations: int, batch: int, seed: int, log_dir: Path, extra=(),
        env_extra=None):
    T = max(8, batch // slots)
    b = slots * T
    nmb = max(1, b // 512)
    tag = f"N{slots}_S{shards}_{kernels.replace('=', '-').replace(',', '_')}"
    env = coach_env()
    if env_extra:
        env.update(env_extra)
        tag += "_" + "_".join(f"{k.replace('POLYVISION_', '')}-{v}" for k, v in sorted(env_extra.items()))
    argv = ["--kernels", kernels, "--shards", str(shards), *PPO_ARGS, *extra, "--num-envs", str(slots),
            "--num-steps", str(T), "--num-minibatches", str(nmb), "--total-timesteps", str(b * iterations),
            "--seed", str(seed), "--exp-name", f"bench_wiring_{tag}"]
    t0 = time.time()
    p = subprocess.run([sys.executable, str(LAUNCHER), *argv], cwd=REPO, env=env, capture_output=True,
                       text=True)
    wall = time.time() - t0
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / f"{tag}.log").write_text(p.stdout + "\n--- stderr ---\n" + p.stderr[-20000:])
    it = [tuple(float(x) for x in m.groups()) for m in _ITER_RE.finditer(p.stdout)]
    out = {"slots": slots, "shards": shards, "kernels": kernels, "env": dict(env_extra or {}), "num_steps": T,
           "batch": b,
           "iterations": len(it), "returncode": p.returncode, "wall_s": round(wall, 1),
           "per_iteration": [{"rollout_s": r, "update_s": u, "wait_s": w, "sps_now": s} for r, u, w, s in it]}
    steady = it[1:] if len(it) > 1 else it
    if steady:
        out["sps_now_median"] = float(np.median([s for *_, s in steady]))
        out["rollout_s_median"] = float(np.median([r for r, *_ in steady]))
        out["update_s_median"] = float(np.median([u for _, u, *_ in steady]))
        out["rollout_sps_median"] = round(b / out["rollout_s_median"], 1)
    if p.returncode != 0:
        out["error_tail"] = p.stderr[-1500:]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slots", type=int, nargs="+", default=[32, 128, 512])
    ap.add_argument("--shards", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--kernels", nargs="+", default=["all=legacy", "all=vec"])
    ap.add_argument("--iterations", type=int, default=4)
    ap.add_argument("--batch", type=int, default=4096, help="samples per iteration (T = max(8, batch // N))")
    ap.add_argument("--seed", type=int, default=30600)
    ap.add_argument("--log-dir", type=Path, default=REPO / "runs" / "bench_wiring")
    ap.add_argument("--fast-encoder", choices=("0", "1", "both"), default="0",
                    help="POLYVISION_FAST_ENCODER_EXTRA for every run (both: each configuration twice)")
    a = ap.parse_args(argv)
    fes = ["0", "1"] if a.fast_encoder == "both" else [a.fast_encoder]
    for n in a.slots:
        for s in a.shards:
            if n % s:
                continue
            for fe in fes:
                for k in a.kernels:
                    env_extra = {"POLYVISION_FAST_ENCODER_EXTRA": fe} if fe == "1" else None
                    print(json.dumps(run(n, s, k, a.iterations, a.batch, a.seed, a.log_dir, env_extra=env_extra)),
                          flush=True)


if __name__ == "__main__":
    main()
