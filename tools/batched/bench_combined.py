#!/usr/bin/env python
"""Combined trainer benchmark (docs/batched-pipeline/benchmark.md): the coach-v1 recipe through today's ppo.py
(async backend, the production N) and through the batched pipeline with every switch on, lockstep and ragged.
Diagnostic, not canonical.

Recipe (the s11 run's own arguments, read from its resume bundle, and cluster/combat_coach_v1.env without the anchor,
as s11 ran): spatial_resnet_composed, legal_features, 512 legal rows, privileged critic, gamma 0.99 per turn,
GAE 0.95, lr 2.5e-4 annealed, 8 epochs, minibatch 512 (4096 samples per iteration), target_kl 0.02, ent 0.01, no
value clipping, old-logprob recompute tol 0.02, trimmed legal padding, 4 torch threads; on this Mac `--mps`
(s11 ran on CUDA). Env: record_traces.COACH_ENV (league: allfeat 1M snapshot, champion_polybots scripted p=0.5,
rush p=0.35, seat swap 0.5, 20-turn games), the learner initialised from allfeat 1M.

Configurations (`--configs`):

  async            ppo.py --env-backend async, N=32 envs x 128 steps, --async-update --shm-privileged-obs (s11)
  lockstep         ppo_batched.py, all-on: --kernels all=vec --champion-batch pairsafe --snapshot-batch stacked
                   --snapshot-pool, POLYVISION_FAST_ENCODER_EXTRA=1, N slots x 4096/N steps, --shards S,
                   --async-update
  ragged           the same with --scheduler ragged --rows-per-rollout 4096 (ppo_ragged.py; synchronous update)

Each (configuration, N, S) runs --repeats times (seed 30700 + repeat), each for --warmup + --iterations iterations;
per run the median over the post-warm-up iterations of the trainer's per-iteration SPS (4096 / iteration wall),
rollout seconds and update seconds, and the epochs completed under target_kl (from the run's TensorBoard scalars).
JSON per run on stdout; --out collects all of them.

    python tools/batched/bench_combined.py --configs async lockstep ragged --slots 128 512 --shards 1 2 4 \\
        --repeats 3 --iterations 12 --warmup 2 --out runs/bench_combined/results.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

PPO = REPO / "py_rl" / "cleanrl" / "cleanrl" / "ppo.py"
BATCHED = REPO / "py_rl" / "cleanrl" / "cleanrl" / "ppo_batched.py"
INIT = REPO / "runs/init/allfeat_1m/model_checkpoint_1000000.cleanrl_model"
BATCH = 4096
RECIPE = [
    "--network-arch", "spatial_resnet_composed", "--actor-mode", "legal_features", "--max-legal-actions", "512",
    "--privileged-critic", "--gamma", "0.99", "--gae-lambda", "0.95", "--gamma-per-turn", "--no-clip-vloss",
    "--update-epochs", "8", "--target-kl", "0.02", "--ent-coef", "0.01", "--learning-rate", "2.5e-4",
    "--critic-warmup-steps", "0", "--old-logprob-recompute-tol", "0.02", "--trim-legal-padding",
    "--torch-threads", "4", "--mps", "--init-from", str(INIT), "--save-frequency", "100000000",
    "--startup-jitter-min-s", "0", "--startup-jitter-max-s", "0.01",
]
ALL_ON = ["--kernels", "all=vec", "--champion-batch", "pairsafe", "--snapshot-batch", "stacked", "--snapshot-pool"]
LOCK_RE = re.compile(r"^SPS: .*rollout=([0-9.]+)s .*update=([0-9.]+)s wait=([0-9.]+)s sps_now=([0-9.]+)")
RAG_RE = re.compile(r"\[RAGGED\] it=\d+ .*rows=(\d+) .*sps_now=(\d+) rollout_s=([0-9.]+) update_s=([0-9.]+) "
                    r"inputs_s=([0-9.]+) epochs=(\d+) policy_s=([0-9.]+)")


def coach_env(fast_encoder: bool) -> dict:
    from tools.batched.record_traces import ALLFEAT_1M, COACH_ENV

    e = dict(os.environ)
    for k in list(e):
        if k.startswith("POLYVISION_"):
            e.pop(k)
    e.update(COACH_ENV)
    e.update({"POLYVISION_COMBAT_LEAGUE_GLOB": str(ALLFEAT_1M), "POLYVISION_COMBAT_LEAGUE_SIMPLE_PROB": "0.35",
              "POLYVISION_COMBAT_LEAGUE_MAX_SELF": "16", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    if not e.get("KEVINZ_CHAMPION_WEIGHTS"):
        raise SystemExit("the coach mix needs KEVINZ_CHAMPION_WEIGHTS")
    if fast_encoder:
        e["POLYVISION_FAST_ENCODER_EXTRA"] = "1"
    return e


def _epochs(run_glob: str):
    """losses/epochs_completed per iteration from the run's TensorBoard events (ppo.py runs)."""
    try:
        from tools.batched.train_equivalence import _scalars
        dirs = sorted(glob.glob(run_glob))
        if not dirs:
            return []
        return [v for _, v in _scalars(dirs[-1]).get("losses/epochs_completed", [])]
    except Exception:
        return []


def run_one(config: str, slots: int, shards: int, iterations: int, warmup: int, seed: int, log_dir: Path,
            extra=()) -> dict:
    total_it = iterations + warmup
    tag = f"{config}_N{slots}_S{shards}_seed{seed}"
    exp = f"bench_combined_{tag}_{int(time.time())}"
    if config == "async":
        T = BATCH // slots
        argv = [str(PPO), *RECIPE, "--num-envs", str(slots), "--num-steps", str(T), "--num-minibatches", "8",
                "--async-update", "--shm-privileged-obs"]
        env = coach_env(False)
    else:
        T = max(1, BATCH // slots)
        argv = [str(BATCHED), *ALL_ON, "--shards", str(shards), *RECIPE, "--num-envs", str(slots),
                "--num-steps", str(T), "--num-minibatches", "8"]
        if config == "lockstep":
            argv += ["--async-update"]
        elif config == "ragged":
            argv += ["--scheduler", "ragged", "--slots", str(slots), "--rows-per-rollout", str(BATCH)]
        else:
            raise SystemExit(f"unknown config {config}")
        env = coach_env(True)
    argv += [*extra, "--total-timesteps", str(BATCH * total_it), "--seed", str(seed), "--exp-name", exp]
    t0 = time.time()
    p = subprocess.run([sys.executable, "-W", "ignore", *argv], cwd=REPO, env=env, capture_output=True, text=True)
    wall = time.time() - t0
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / f"{tag}.log").write_text(p.stdout + "\n--- stderr ---\n" + p.stderr[-30000:])
    its = []
    for line in p.stdout.splitlines():
        if config == "ragged":
            m = RAG_RE.search(line)
            if m:
                rows, sps, ro, up, inp, ep, pol = m.groups()
                its.append({"rows": int(rows), "sps": float(sps), "rollout_s": float(ro), "update_s": float(up),
                            "inputs_s": float(inp), "epochs": int(ep), "policy_s": float(pol)})
        else:
            m = LOCK_RE.search(line)
            if m:
                ro, up, wt, sps = m.groups()
                its.append({"rows": BATCH, "sps": float(sps), "rollout_s": float(ro), "update_s": float(up),
                            "wait_s": float(wt)})
    if config != "ragged":
        # With --async-update, the line of iteration k reports the update of rollout k - 1 (line 0: no update yet),
        # and the k-th epochs_completed scalar belongs to update k: shift by one so epochs match update_s.
        eps = _epochs(str(REPO / "runs" / f"*__{exp}__*"))
        for k, it in enumerate(its):
            if 1 <= k <= len(eps):
                it["epochs"] = eps[k - 1]
    steady = its[warmup:]
    out = {"config": config, "slots": slots, "shards": shards if config != "async" else None, "seed": seed,
           "num_steps": T, "iterations": len(its), "steady": len(steady), "returncode": p.returncode,
           "wall_s": round(wall, 1), "per_iteration": its}
    if steady:
        for k in ("sps", "rollout_s", "update_s", "wait_s", "epochs", "inputs_s", "policy_s"):
            vals = [it[k] for it in steady if k in it]
            if vals:
                out[f"{k}_median"] = round(float(statistics.median(vals)), 3)
        with_ep = [it for it in steady if "epochs" in it and it["update_s"] > 0]
        if with_ep:
            out["update_samples_per_s"] = round(sum(it["rows"] * it["epochs"] for it in with_ep)
                                                / sum(it["update_s"] for it in with_ep), 1)
    if p.returncode != 0:
        out["error_tail"] = (p.stdout[-1500:] + p.stderr[-2500:])
    return out


def load_avg() -> float:
    try:
        return float(os.getloadavg()[0])
    except OSError:
        return -1.0


def wait_quiet(limit: float, max_wait_s: float = 900.0) -> float:
    t0 = time.time()
    while load_avg() > limit and time.time() - t0 < max_wait_s:
        time.sleep(30)
    return load_avg()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", default=["async", "lockstep", "ragged"])
    ap.add_argument("--slots", type=int, nargs="+", default=[128, 512])
    ap.add_argument("--shards", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--async-envs", type=int, default=32, help="the production N of the async baseline")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--iterations", type=int, default=12, help="iterations measured after the warm-up")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--seed", type=int, default=30700)
    ap.add_argument("--load-limit", type=float, default=2.0, help="wait (up to 15 min) until the 1-min load is below")
    ap.add_argument("--log-dir", type=Path, default=REPO / "runs" / "bench_combined")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--interleave", action="store_true", help="repeat-major order (each repeat runs every config)")
    a = ap.parse_args(argv)
    cells = []
    for c in a.configs:
        if c == "async":
            cells.append((c, a.async_envs, 1))
            continue
        for n in a.slots:
            for s in a.shards:
                if n % s == 0:
                    cells.append((c, n, s))
    order = [(r, cell) for r in range(a.repeats) for cell in cells] if a.interleave else \
        [(r, cell) for cell in cells for r in range(a.repeats)]
    for r, (c, n, s) in order:
        before = wait_quiet(a.load_limit)
        res = run_one(c, n, s, a.iterations, a.warmup, a.seed + r, a.log_dir)
        res["repeat"], res["load_before"], res["load_after"] = r, round(before, 2), round(load_avg(), 2)
        line = json.dumps(res)
        print(line, flush=True)
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            with open(a.out, "a") as f:
                f.write(line + "\n")


if __name__ == "__main__":
    main()
