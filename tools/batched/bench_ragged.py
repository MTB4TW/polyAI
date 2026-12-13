"""Trainer benchmark, lockstep vs ragged scheduler (batched-pipeline plan M3). Diagnostic only.

Runs `ppo_batched.py` twice in child processes with the same flags and one in-process shard of G slots:
`--scheduler lockstep` (ppo.py's loop, num_steps x G rows per rollout) and `--scheduler ragged --rows-per-rollout
num_steps x G` (ppo_ragged.py). Reports the median per-iteration trainer SPS (rows / iteration wall, first
iteration left out), rollout and update seconds.

    python tools/batched/bench_ragged.py --config coach --slots 16 --num-steps 32 --iterations 6 -- --mps
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

INIT = REPO_ROOT / "runs/init/allfeat_1m/model_checkpoint_1000000.cleanrl_model"
BASE = ["--gamma", "0.99", "--gamma-per-turn", "--no-clip-vloss", "--network-arch", "spatial_resnet_composed",
        "--actor-mode", "legal_features", "--max-legal-actions", "512", "--privileged-critic",
        "--old-logprob-recompute-tol", "0.02", "--trim-legal-padding", "--critic-warmup-steps", "0",
        "--target-kl", "0.02", "--ent-coef", "0.01", "--learning-rate", "2.5e-4", "--init-from", str(INIT),
        "--startup-jitter-min-s", "0", "--startup-jitter-max-s", "0.01"]


def config_env(config: str) -> dict:
    from tools.batched.record_traces import ALLFEAT_1M, COACH_ENV
    e = dict(os.environ)
    e.update(COACH_ENV)
    e.pop("POLYVISION_PRIVILEGED_OBS", None)
    e.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    if config == "coach":  # the coach league mix: champion, snapshot (allfeat 1M), rush; 20-turn games
        e["POLYVISION_COMBAT_LEAGUE_GLOB"] = str(ALLFEAT_1M)
        if not e.get("KEVINZ_CHAMPION_WEIGHTS"):
            raise SystemExit("--config coach needs KEVINZ_CHAMPION_WEIGHTS")
    elif config == "champion":
        for k in list(e):
            if k.startswith("POLYVISION_COMBAT_LEAGUE"):
                e.pop(k)
        e["POLYVISION_POLYBOTS_OPPONENT"] = "champion_polybots:sample"
    elif config == "rush":
        for k in list(e):
            if k.startswith("POLYVISION_COMBAT_LEAGUE"):
                e.pop(k)
    else:
        raise SystemExit(f"unknown config {config}")
    return e


LOCK_RE = re.compile(r"rollout=([0-9.]+)s .*update=([0-9.]+)s .*sps_now=([0-9.]+)")
RAG_RE = re.compile(r"\[RAGGED\] it=\d+ .*rows=(\d+) .*sps_now=(\d+) rollout_s=([0-9.]+) update_s=([0-9.]+)")


def run_one(scheduler: str, config: str, G: int, T: int, iterations: int, extra, minibatches: int, epochs: int,
            champion_batch: str) -> dict:
    B = G * T
    flags = ["--slots", str(G), "--champion-batch", champion_batch]
    if scheduler.startswith("ragged"):  # ragged | ragged-fixed (--ragged-minibatch fixed) | ragged-padded
        flags += ["--scheduler", "ragged", "--rows-per-rollout", str(B)]
        if scheduler == "ragged-fixed":
            flags += ["--ragged-minibatch", "fixed"]
        if scheduler == "ragged-padded":  # --ragged-update-rows -1: constant update shapes
            flags += ["--ragged-update-rows", "-1"]
    args = [*flags, *BASE, "--num-envs", str(G), "--num-steps", str(T), "--total-timesteps", str(B * iterations),
            "--num-minibatches", str(minibatches), "--update-epochs", str(epochs), "--seed", "30800",
            "--exp-name", f"bench_{scheduler}", *extra]
    with tempfile.TemporaryDirectory() as tmp:
        p = subprocess.run([sys.executable, "-W", "ignore", str(REPO_ROOT / "py_rl/cleanrl/cleanrl/ppo_batched.py"),
                            *args], cwd=tmp, env=config_env(config), capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"{scheduler} failed:\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}")
    its = []
    for line in p.stdout.splitlines():
        if scheduler.startswith("ragged"):
            m = RAG_RE.search(line)
            if m:
                its.append({"rows": int(m.group(1)), "sps": float(m.group(2)), "rollout_s": float(m.group(3)),
                            "update_s": float(m.group(4))})
        else:
            m = LOCK_RE.search(line)
            if m and line.startswith("SPS:"):
                its.append({"rows": B, "rollout_s": float(m.group(1)), "update_s": float(m.group(2)),
                            "sps": float(m.group(3))})
    use = its[1:] if len(its) > 1 else its
    med = lambda k: round(statistics.median(x[k] for x in use), 2)  # noqa: E731
    return {"scheduler": scheduler, "iterations": len(its), "sps_median": med("sps"),
            "rollout_s_median": med("rollout_s"), "update_s_median": med("update_s"),
            "rows_median": med("rows"), "per_iteration": its}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="coach", choices=("coach", "champion", "rush"))
    p.add_argument("--slots", type=int, default=16)
    p.add_argument("--num-steps", type=int, default=32)
    p.add_argument("--iterations", type=int, default=6)
    p.add_argument("--num-minibatches", type=int, default=4)
    p.add_argument("--update-epochs", type=int, default=4)
    p.add_argument("--champion-batch", default="pairsafe")
    p.add_argument("--schedulers", nargs="+", default=["lockstep", "ragged"])
    p.add_argument("extra", nargs="*", help="extra ppo.py flags after --, e.g. -- --mps --torch-threads 2")
    a = p.parse_args(argv)
    out = {"config": a.config, "slots": a.slots, "rows_per_rollout": a.slots * a.num_steps, "extra": a.extra,
           "results": []}
    for s in a.schedulers:
        r = run_one(s, a.config, a.slots, a.num_steps, a.iterations, a.extra, a.num_minibatches, a.update_epochs,
                    a.champion_batch)
        print(f"[BENCH] {a.config} {s}: sps={r['sps_median']} rollout_s={r['rollout_s_median']} "
              f"update_s={r['update_s_median']} rows={r['rows_median']}", flush=True)
        out["results"].append(r)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
