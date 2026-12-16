"""Trainer benchmark (batched pipeline M1): real ppo.py, `--env-backend async` vs `multigame`, with per-step timing.

Runs ppo.py in a child process (unchanged; through runpy) with two extra backends registered that wrap the real ones:
`async_timed` and `multigame_timed`. They time every vector step (wall) and, through a shared float64[N] array that
each env adds its env.step/env.reset seconds to (a thin gym wrapper outermost on every env), the busy time of
every worker process (async: one env per worker; multigame: the sum of its M games). From those:

  - vector step time p50 / p99 (ms),
  - barrier efficiency = sum over workers of busy / (W x wall), averaged over steps (and the aggregate
    sum(busy) / (W x sum(wall))); the rest of the wall time is workers idling at the barrier plus IPC,
  - trainer SPS: ppo.py's own per-iteration `sps_now` (the first iteration, which includes start-up and the
    critic warm-up, is left out of the median), rollout_s and update_s per iteration.

Diagnostic only: the numbers depend on machine load and say nothing about model quality.

    python tools/batched/bench_batched.py --mode trainer --backend multigame --workers 4 --games-per-worker 8 \\
        --iterations 5 -- --mps --num-steps 128 ...
"""
from __future__ import annotations

import argparse
import json
import os
import re
import runpy
import subprocess
import sys
import time
from multiprocessing import shared_memory
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import gymnasium as gym  # noqa: E402

PPO = REPO_ROOT / "py_rl/cleanrl/cleanrl/ppo.py"
STATS_ENV = "POLYVISION_BENCH_VEC_STATS"

DEFAULT_PPO_ARGS = [
    "--network-arch", "spatial_resnet_composed", "--actor-mode", "legal_features", "--max-legal-actions", "512",
    "--privileged-critic", "--gamma", "0.99", "--gamma-per-turn", "--no-clip-vloss", "--update-epochs", "8",
    "--target-kl", "0.02", "--ent-coef", "0.01", "--learning-rate", "2.5e-4", "--critic-warmup-steps", "0",
    "--old-logprob-recompute-tol", "0.02", "--trim-legal-padding", "--torch-threads", "4", "--mps",
    "--startup-jitter-min-s", "0", "--startup-jitter-max-s", "0.2",
    "--init-from", str(REPO_ROOT / "runs/init/allfeat_1m/model_checkpoint_1000000.cleanrl_model"),
]


class TimedEnv(gym.Wrapper):
    """Adds the seconds spent in step/reset to busy[col] of a named shared float64 array."""

    def __init__(self, env, shm_name: str, col: int):
        super().__init__(env)
        self._shm = shared_memory.SharedMemory(name=shm_name)
        self._busy = np.ndarray((self._shm.size // 8,), dtype=np.float64, buffer=self._shm.buf)
        self._col = int(col)

    def step(self, action):
        t0 = time.perf_counter()
        out = self.env.step(action)
        self._busy[self._col] += time.perf_counter() - t0
        return out

    def reset(self, **kwargs):
        t0 = time.perf_counter()
        out = self.env.reset(**kwargs)
        self._busy[self._col] += time.perf_counter() - t0
        return out

    def close(self):
        self._busy = None
        try:
            self._shm.close()
        except Exception:
            pass
        return super().close()


class TimedThunk:
    def __init__(self, inner, shm_name, col):
        self.inner, self.shm_name, self.col = inner, shm_name, col

    def __call__(self):
        return TimedEnv(self.inner(), self.shm_name, self.col)


class TimedVectorEnv:
    """Proxy around a vector env: times step(), reads per-column busy deltas, groups them per worker."""

    def __init__(self, inner, shm, busy, games_per_worker: int, label: str):
        self._inner, self._shm, self._busy = inner, shm, busy
        self._m = int(games_per_worker)
        self._label = label
        self._last = busy.copy()
        self.walls, self.effs, self.busy_sum, self.max_worker = [], [], [], []

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def step(self, actions):
        t0 = time.perf_counter()
        out = self._inner.step(actions)
        wall = time.perf_counter() - t0
        now = self._busy.copy()
        delta = now - self._last
        self._last = now
        per_worker = delta.reshape(-1, self._m).sum(axis=1)
        self.walls.append(wall)
        self.busy_sum.append(float(per_worker.sum()))
        self.max_worker.append(float(per_worker.max()))
        self.effs.append(float(per_worker.sum() / (len(per_worker) * wall)) if wall > 0 else 0.0)
        return out

    def reset(self, **kwargs):
        out = self._inner.reset(**kwargs)
        self._last = self._busy.copy()
        return out

    def close(self, **kwargs):
        try:
            self._inner.close(**kwargs)
        finally:
            path = os.environ.get(STATS_ENV)
            if path and self.walls:
                w = np.asarray(self.walls)
                W = self._busy.shape[0] // self._m
                Path(path).write_text(json.dumps({
                    "backend": self._label, "workers": W, "games_per_worker": self._m, "steps": len(w),
                    "step_ms_p50": float(np.percentile(w, 50) * 1e3), "step_ms_p99": float(np.percentile(w, 99) * 1e3),
                    "step_ms_mean": float(w.mean() * 1e3),
                    "barrier_efficiency_mean": float(np.mean(self.effs)),
                    "barrier_efficiency_aggregate": float(np.sum(self.busy_sum) / (W * w.sum())),
                    "slowest_worker_share_of_wall": float(np.sum(self.max_worker) / w.sum()),
                    "env_busy_ms_per_game_step": float(np.sum(self.busy_sum) / (len(w) * W * self._m) * 1e3),
                }))
            try:
                self._shm.close()
                self._shm.unlink()
            except Exception:
                pass


def _register_timed_backends():
    from py_rl.cleanrl.cleanrl import vector_env_factory as vf
    from py_rl.cleanrl.cleanrl.multigame_vector_env import build_multigame, games_per_worker_from

    def wrap(env_fns):
        shm = shared_memory.SharedMemory(create=True, size=8 * len(env_fns))
        busy = np.ndarray((len(env_fns),), dtype=np.float64, buffer=shm.buf)
        busy[:] = 0.0
        return shm, busy, [TimedThunk(fn, shm.name, i) for i, fn in enumerate(env_fns)]

    def build_async(args, env_fns):
        shm, busy, fns = wrap(env_fns)
        inner = vf.make_async_vector_env(fns, overlap_rollout=bool(getattr(args, "overlap_rollout", False)))
        return TimedVectorEnv(inner, shm, busy, 1, "async")

    def build_mg(args, env_fns):
        shm, busy, fns = wrap(env_fns)
        inner = build_multigame(args, fns)
        return TimedVectorEnv(inner, shm, busy, games_per_worker_from(args), "multigame")

    vf.register_backend("async_timed", build_async, replace=True)
    vf.register_backend("multigame_timed", build_mg, replace=True)


def child_main(ppo_argv):
    """In the child: register the timed backends and run ppo.py as __main__ with ppo_argv."""
    _register_timed_backends()
    sys.argv = [str(PPO), *ppo_argv]
    runpy.run_path(str(PPO), run_name="__main__")


_ITER_RE = re.compile(r"rollout=([\d.]+)s .*? update=([\d.]+)s wait=([\d.]+)s sps_now=(\d+)")


def run_trainer(backend: str, workers: int, games_per_worker: int, iterations: int, num_steps: int,
                minibatch: int, seed: int, extra, log_dir: Path) -> dict:
    n = workers * games_per_worker
    batch = n * num_steps
    nmb = max(1, batch // minibatch)
    tag = f"{backend}_W{workers}xM{games_per_worker}_T{num_steps}"
    log_dir.mkdir(parents=True, exist_ok=True)
    stats_path = log_dir / f"{tag}.vec.json"
    if stats_path.exists():
        stats_path.unlink()
    ppo_argv = [*DEFAULT_PPO_ARGS, *extra, "--num-envs", str(n), "--num-steps", str(num_steps),
                "--num-minibatches", str(nmb), "--total-timesteps", str(batch * iterations), "--seed", str(seed),
                "--exp-name", f"bench_m1_{tag}", "--env-backend", f"{backend}_timed",
                "--games-per-worker", str(games_per_worker)]
    env = {**os.environ, STATS_ENV: str(stats_path)}
    t0 = time.time()
    proc = subprocess.run([sys.executable, __file__, "--child", "--", *ppo_argv], cwd=REPO_ROOT, env=env,
                          capture_output=True, text=True)
    wall = time.time() - t0
    (log_dir / f"{tag}.log").write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr[-20000:])
    iters = [tuple(float(x) for x in m.groups()) for m in _ITER_RE.finditer(proc.stdout)]
    out = {"backend": backend, "workers": workers, "games_per_worker": games_per_worker, "num_envs": n,
           "num_steps": num_steps, "iterations": iterations, "returncode": proc.returncode, "wall_s": round(wall, 1),
           "per_iteration": [{"rollout_s": r, "update_s": u, "wait_s": w, "sps_now": s} for r, u, w, s in iters]}
    steady = iters[1:] if len(iters) > 1 else iters
    if steady:
        out["sps_now_median"] = float(np.median([s for *_, s in steady]))
        out["rollout_s_median"] = float(np.median([r for r, *_ in steady]))
        out["update_s_median"] = float(np.median([u for _, u, *_ in steady]))
        out["rollout_sps_median"] = float(batch / out["rollout_s_median"])
    if stats_path.exists():
        out["vector"] = json.loads(stats_path.read_text())
    if proc.returncode != 0:
        out["error_tail"] = proc.stderr[-2000:]
    return out


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--child":
        rest = argv[1:]
        if rest and rest[0] == "--":
            rest = rest[1:]
        return child_main(rest)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=("async", "multigame"), required=True)
    ap.add_argument("--workers", type=int, required=True, help="worker processes (async: = num_envs)")
    ap.add_argument("--games-per-worker", type=int, default=1)
    ap.add_argument("--iterations", type=int, default=5)
    ap.add_argument("--num-steps", type=int, default=128)
    ap.add_argument("--minibatch", type=int, default=512)
    ap.add_argument("--seed", type=int, default=30001)
    ap.add_argument("--log-dir", default=str(REPO_ROOT / "runs/bench_m1"))
    ap.add_argument("--json", default="")
    ap.add_argument("ppo_args", nargs=argparse.REMAINDER)
    ns = ap.parse_args(argv)
    extra = ns.ppo_args[1:] if ns.ppo_args[:1] == ["--"] else ns.ppo_args
    if ns.backend == "async" and ns.games_per_worker != 1:
        raise SystemExit("async runs one env per worker: --games-per-worker 1")
    res = run_trainer(ns.backend, ns.workers, ns.games_per_worker, ns.iterations, ns.num_steps, ns.minibatch,
                      ns.seed, extra, Path(ns.log_dir))
    text = json.dumps(res, indent=1)
    print(text)
    if ns.json:
        Path(ns.json).write_text(text)
    return 0 if res["returncode"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
