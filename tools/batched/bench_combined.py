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
  ragged_async     ragged with --async-update (CHANGELOG 141: the update of rollout k runs in a learner thread while
                   rollout k+1 is collected, policy lag 1)
  <config>_p<K>    a ragged config with --ragged-pipeline K (pipelined inference: K lanes per shard), e.g.
                   ragged_async_p2; _p<K>m<M> adds --ragged-pipeline-min-lanes M (ragged_p2m2); combines with
                   _cpu as ragged_async_p2_cpu
  ragged_async_q<Q>  ragged_async with --rollout-queue Q (decoupled learner, CHANGELOG 146); <ragged config>_vt
                   adds --vtrace; the suffixes go in the order _q<Q>, _vt, _p<K>[m<M>], _cpu, e.g. ragged_async_q2_vt_p2.
                   With Q > 1 the update fields of line k are still shifted onto iteration k + 1 (exact only for Q = 1;
                   sps and rollout_s are unaffected)
  <config>_k<K>    after _q: --actor-param-refresh-updates K (policy lag <= Q + K - 1), e.g. ragged_async_q2_k2_vt
  <config>_pin     after _p: --rollout-pin-memory (CUDA, exact); _bf16 after _pin: --rollout-autocast bf16 with
                   --old-logprob-recompute-tol 0.15 --recompute-sample-every 1 (not exact), e.g. ragged_async_p2_pin_bf16.
                   Full order: _q<Q>, _k<K>, _vt, _p<K>[m<M>], _pin, _bf16, _cpu
  <config>_cpu     any of the above without --mps (learner and rollout forwards on the CPU), e.g. ragged_async_cpu
  <config>_t<T>    --torch-threads T instead of the recipe's 4 (the main process: rollout forwards, learner
                   thread's CPU side), before _wide: e.g. ragged_async_p2m2_t6
  <config>_wide    last suffix, env only: POLYVISION_BATCHED_SNAPSHOT_CONV_MODES=wide, the stacked snapshot opponent's
                   pre-145 conv batching (its selftest fails on Linux, so it falls back to batch 1): the A/B for 145

--fixed-epochs E drops --target-kl and runs exactly E epochs per update (the epoch-matched comparison: under
target_kl the configurations stop after different numbers of epochs, see benchmark.md). A cell CONFIG:N:S:E sets E
for that cell alone (E = 0: target_kl), whatever --fixed-epochs says.

policy_s on the [RAGGED] line is cumulative over the run; each record also carries policy_iter_s, its per-iteration
difference. Ragged records carry the shards' end-of-run batched-path counters summed over shards (paths: champion
states, stacked snapshot decisions, kernel fallbacks, champion trunk-GEMM states, snapshot selftest failures).

Each (configuration, N, S) runs --repeats times (seed 30700 + repeat), each for --warmup + --iterations iterations;
per run the median over the post-warm-up iterations of the trainer's per-iteration SPS (4096 / iteration wall),
rollout seconds and update seconds, and the epochs completed under target_kl (from the run's TensorBoard scalars).
JSON per run on stdout; --out collects all of them. Every per-iteration record is aligned like ppo.py's line: the
sps / rollout of iteration k with the update that overlapped it (k - 1) under --async-update (update_s, epochs,
wait_s, overlap_s), with the update of rollout k for a synchronous ragged run. --summarize FILE... prints the table
of benchmark.md from such files (median of the run medians, epoch-bucketed SPS, env rows/s, learner wait / overlap).
Each record also carries load_before / load_after (1-minute load average) and, on macOS, cpu_speed_limit_before /
cpu_speed_limit_after (CPU_Speed_Limit from `pmset -g therm`, percent: below 100 means the CPU is thermally throttled;
None where pmset is missing), so throttled runs can be told apart.

    python tools/batched/bench_combined.py --configs async lockstep ragged --slots 128 512 --shards 1 2 4 \\
        --repeats 3 --iterations 12 --warmup 2 --out runs/bench_combined/results.jsonl
    python tools/batched/bench_combined.py --cells async:32:1 lockstep:512:1 ragged_async:512:4 --repeats 3 \
        --iterations 12 --warmup 2 --interleave --fixed-epochs 3 --out runs/bench_combined/fixed3.jsonl
    python tools/batched/bench_combined.py --summarize runs/bench_combined/results.jsonl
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
PATHS_RE = re.compile(r"\[RAGGED\] batched paths: shard=\d+ (.*)$")
# the end of a --async-update [RAGGED] line (decoupled: lag=; --learner-uploads: learner_inputs_s=)
RAG_ASYNC_RE = re.compile(r" wait_s=([0-9.]+) overlap_s=([0-9.]+)(?: lag=\d+)?(?: learner_inputs_s=([0-9.]+))?"
                          r"(?: cpu_limit=\d+)?\s*$")


def coach_env(fast_encoder: bool) -> dict:
    from tools.batched.record_traces import ALLFEAT_1M, COACH_ENV

    e = dict(os.environ)
    for k in list(e):
        # POLYVISION_JVM_OPTS is a launch option, not part of the recipe: train_app.py's batched_bench sets
        # -XX:-UsePerfData against the container's /tmp/hsperfdata race (a JVM warning on stdout breaks py4j's port read)
        if k.startswith("POLYVISION_") and k != "POLYVISION_JVM_OPTS":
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


DEVICE = "mps"  # --device: mps (this Mac), cuda (ppo.py's default when CUDA is present), cpu


def recipe(cpu: bool = False, fixed_epochs: int = 0) -> list:
    """RECIPE, without --mps for a CPU learner (adding --no-cuda) or on CUDA (--device cuda: ppo.py uses CUDA by
    default), and with exactly fixed_epochs epochs (no target_kl) if > 0."""
    r = list(RECIPE)
    if cpu or DEVICE != "mps":
        r.remove("--mps")
    if cpu or DEVICE == "cpu":
        r.append("--no-cuda")
    if fixed_epochs:
        i = r.index("--target-kl")
        del r[i:i + 2]
        r[r.index("--update-epochs") + 1] = str(int(fixed_epochs))
    return r


def run_one(config: str, slots: int, shards: int, iterations: int, warmup: int, seed: int, log_dir: Path,
            extra=(), fixed_epochs: int = 0) -> dict:
    total_it = iterations + warmup
    tag = f"{config}_N{slots}_S{shards}{f'_E{fixed_epochs}' if fixed_epochs else ''}_seed{seed}"
    exp = f"bench_combined_{tag}_{int(time.time())}"
    wide = config.endswith("_wide")  # env only: POLYVISION_BATCHED_SNAPSHOT_CONV_MODES=wide (pre-145 snapshot A/B)
    config_args = config.removesuffix("_wide")
    threads = re.search(r"_t(\d+)$", config_args)
    if threads:  # --torch-threads T (replaces the recipe's 4)
        config_args = config_args[:threads.start()]
    base, cpu = (config_args[:-4], True) if config_args.endswith("_cpu") else (config_args, False)
    if base.endswith("_bf16"):  # --rollout-autocast bf16 (CHANGELOG 144; not exact: needs tol >= 0.15)
        base = base[:-5]
        extra = ["--rollout-autocast", "bf16", "--old-logprob-recompute-tol", "0.15", "--recompute-sample-every", "1",
                 *extra]
    if base.endswith("_pin"):  # --rollout-pin-memory (CHANGELOG 144; CUDA only, exact)
        base = base[:-4]
        extra = ["--rollout-pin-memory", *extra]
    pipe = re.search(r"_p(\d+)(?:m(\d+))?$", base)
    if pipe:
        base = base[:pipe.start()]
        if not base.startswith("ragged"):
            raise SystemExit(f"{config}: --ragged-pipeline needs a ragged config")
        extra = ["--ragged-pipeline", pipe.group(1), *extra]
        if pipe.group(2):
            extra = ["--ragged-pipeline-min-lanes", pipe.group(2), *extra]
    if base.endswith("_vt"):  # --vtrace (CHANGELOG 146)
        base = base[:-3]
        if not base.startswith("ragged"):
            raise SystemExit(f"{config}: --vtrace needs a ragged config")
        extra = ["--vtrace", *extra]
    refresh = re.search(r"_k(\d+)$", base)
    if refresh:  # --actor-param-refresh-updates K (CHANGELOG 146)
        base = base[:refresh.start()]
        extra = ["--actor-param-refresh-updates", refresh.group(1), *extra]
    queue = re.search(r"_q(\d+)$", base)
    if queue:  # --rollout-queue Q (CHANGELOG 146): needs --async-update
        base = base[:queue.start()]
        if base != "ragged_async":
            raise SystemExit(f"{config}: --rollout-queue needs ragged_async")
        extra = ["--rollout-queue", queue.group(1), *extra]
    rec = recipe(cpu, fixed_epochs)
    if threads:
        rec[rec.index("--torch-threads") + 1] = threads.group(1)
    if base == "async":
        T = BATCH // slots
        argv = [str(PPO), *rec, "--num-envs", str(slots), "--num-steps", str(T), "--num-minibatches", "8",
                "--async-update", "--shm-privileged-obs"]
        env = coach_env(False)
    else:
        T = max(1, BATCH // slots)
        argv = [str(BATCHED), *ALL_ON, "--shards", str(shards), *rec, "--num-envs", str(slots),
                "--num-steps", str(T), "--num-minibatches", "8"]
        if base == "lockstep":
            argv += ["--async-update"]
        elif base in ("ragged", "ragged_async"):
            argv += ["--scheduler", "ragged", "--slots", str(slots), "--rows-per-rollout", str(BATCH)]
            if base == "ragged_async":
                argv += ["--async-update"]
        else:
            raise SystemExit(f"unknown config {config}")
        env = coach_env(True)
    if wide:
        env["POLYVISION_BATCHED_SNAPSHOT_CONV_MODES"] = "wide"
    argv += [*extra, "--total-timesteps", str(BATCH * total_it), "--seed", str(seed), "--exp-name", exp]
    t0 = time.time()
    p = subprocess.run([sys.executable, "-W", "ignore", *argv], cwd=REPO, env=env, capture_output=True, text=True)
    wall = time.time() - t0
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / f"{tag}.log").write_text(p.stdout + "\n--- stderr ---\n" + p.stderr[-30000:])
    its, paths = [], {}
    for line in p.stdout.splitlines():
        mp = PATHS_RE.search(line)
        if mp:
            for kv in mp.group(1).split():
                k, _, v = kv.partition("=")
                if re.fullmatch(r"-?\d+", v):
                    paths[k] = paths.get(k, 0) + int(v)
                else:
                    paths.setdefault(k + "_values", []).append(v)
            continue
        if base.startswith("ragged"):
            m = RAG_RE.search(line)
            if m:
                rows, sps, ro, up, inp, ep, pol = m.groups()
                its.append({"rows": int(rows), "sps": float(sps), "rollout_s": float(ro), "update_s": float(up),
                            "inputs_s": float(inp), "epochs": int(ep), "policy_s": float(pol)})
                ma = RAG_ASYNC_RE.search(line)
                if ma:
                    its[-1]["wait_s"], its[-1]["overlap_s"] = float(ma.group(1)), float(ma.group(2))
                    if ma.group(3) is not None:  # the learner thread's upload time (belongs to the update)
                        its[-1]["learner_inputs_s"] = float(ma.group(3))
        else:
            m = LOCK_RE.search(line)
            if m:
                ro, up, wt, sps = m.groups()
                its.append({"rows": BATCH, "sps": float(sps), "rollout_s": float(ro), "update_s": float(up),
                            "wait_s": float(wt)})
    if base == "ragged_async":
        # A --async-update [RAGGED] line k holds rollout k's sps / rollout_s (its wall includes the wait for update
        # k - 1) and update k's update_s / epochs / wait_s / overlap_s (printed once update k finished, during
        # rollout k + 1). Shift the update fields by one line so iteration k carries the update that overlapped it,
        # as ppo.py's and lockstep's lines do (line 0: no update yet).
        upd = [{k: it.pop(k) for k in ("update_s", "epochs", "wait_s", "overlap_s", "learner_inputs_s") if k in it}
               for it in its]
        for k, it in enumerate(its):
            it.update(upd[k - 1] if k >= 1 else {"update_s": 0.0})
    elif base != "ragged":
        # With --async-update, the line of iteration k reports the update of rollout k - 1 (line 0: no update yet),
        # and the k-th epochs_completed scalar belongs to update k: shift by one so epochs match update_s.
        eps = _epochs(str(REPO / "runs" / f"*__{exp}__*"))
        for k, it in enumerate(its):
            if 1 <= k <= len(eps):
                it["epochs"] = eps[k - 1]
    prev = 0.0
    for it in its:  # policy_s is a running total (the scheduler's stats are never reset)
        if "policy_s" in it:
            it["policy_iter_s"], prev = round(it["policy_s"] - prev, 3), it["policy_s"]
    for it in its:
        if it.get("rollout_s"):
            it["rows_per_s"] = round(it["rows"] / it["rollout_s"], 1)
    steady = its[warmup:]
    out = {"config": config, "slots": slots, "shards": shards if base != "async" else None, "seed": seed,
           "fixed_epochs": int(fixed_epochs), "num_steps": T, "iterations": len(its), "steady": len(steady),
           "returncode": p.returncode, "wall_s": round(wall, 1), "per_iteration": its, "paths": paths,
           "argv_extra": list(extra)}
    if steady:
        for k in ("sps", "rollout_s", "update_s", "wait_s", "overlap_s", "epochs", "inputs_s", "policy_s",
                  "policy_iter_s", "rows_per_s", "learner_inputs_s"):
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


def _med(xs):
    return float(statistics.median(xs)) if xs else float("nan")


def summarize(paths, warmup: int = 2, exclude=()) -> str:
    """The benchmark.md table from bench_combined JSONL files: per (config, N, S, fixed epochs), the median of the run
    medians of trainer SPS (and their range), medians over every measured iteration of rollout / update seconds,
    epochs, learner wait and overlap and env rows/s in the rollout, the SPS of the iterations whose update ran
    <= 3, exactly 4 and 8 epochs (with their counts), and the time-weighted SPS (all measured rows over all measured
    iteration walls: unlike the median it is not flattered by alternating fast / slow iterations).
    --exclude SEED:CONFIG... drops runs (e.g. ones a disturbed window slowed down)."""
    from collections import defaultdict

    cells = defaultdict(list)
    for path in paths:
        for line in open(path):
            if line.strip():
                r = json.loads(line)
                if f"{r['seed']}:{r['config']}" in exclude:
                    continue
                cells[(r["config"], r["slots"], r["shards"] or 0, int(r.get("fixed_epochs") or 0))].append(r)
    order = ["async", "lockstep", "ragged", "ragged_async"]
    key = lambda k: (k[3], order.index(k[0].removesuffix("_cpu")) if k[0].removesuffix("_cpu") in order else 9,
                     k[0].endswith("_cpu"), k[1], k[2])  # noqa: E731
    head = ("| config | learner | N | shards | epochs cap | runs (rc!=0) | trainer SPS, median of runs (range) | "
            "time-weighted SPS | rollout s | update s | epochs median / mean | SPS <= 3 epochs (n) | SPS at 4 (n) | SPS at 8 (n) | "
            "wait s | overlap s | env rows/s in rollout | policy s / iteration |")
    out = [head, "|" + "---|" * (head.count("|") - 1)]
    for k in sorted(cells, key=key):
        rs = cells[k]
        meds = [r["sps_median"] for r in rs if "sps_median" in r]
        st = [it for r in rs for it in r["per_iteration"][warmup:]]

        def bucket(pred):
            xs = [it["sps"] for it in st if it.get("epochs") is not None and pred(it["epochs"])]
            return f"{_med(xs):.0f} ({len(xs)})" if xs else "- (0)"

        def m(name, fmt="{:.2f}"):
            xs = [it[name] for it in st if name in it]
            return fmt.format(_med(xs)) if xs else "-"
        eps = [it["epochs"] for it in st if it.get("epochs") is not None]
        tw = sum(it["rows"] for it in st) / max(sum(it["rows"] / it["sps"] for it in st if it["sps"] > 0), 1e-9)
        cfg = k[0].removesuffix("_cpu")
        out.append(f"| {cfg} | {'cpu' if k[0].endswith('_cpu') else rs[0].get('device', 'mps')} | {k[1]} | {k[2] or '-'} | "
                   f"{k[3] or 'target_kl'} | {len(rs)} ({sum(r['returncode'] != 0 for r in rs)}) | "
                   f"{_med(meds):.0f} ({min(meds, default=float('nan')):.0f}-{max(meds, default=float('nan')):.0f}) | "
                   f"{tw:.0f} | {m('rollout_s')} | {m('update_s')} | "
                   f"{_med(eps):.1f} / {(sum(eps) / len(eps)) if eps else float('nan'):.2f} | {bucket(lambda e: e <= 3)} | "
                   f"{bucket(lambda e: e == 4)} | {bucket(lambda e: e == 8)} | {m('wait_s')} | {m('overlap_s')} | "
                   f"{m('rows_per_s', '{:.0f}')} | {m('policy_iter_s')} |")
    return "\n".join(out)


def load_avg() -> float:
    try:
        return float(os.getloadavg()[0])
    except OSError:
        return -1.0


def cpu_speed_limit():
    """CPU_Speed_Limit (percent) from `pmset -g therm` on macOS (100: no thermal throttling); None elsewhere."""
    try:
        out = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    from py_rl.cleanrl.cleanrl.training_records import parse_cpu_speed_limit  # shared with the trainers' cpu_limit=
    return parse_cpu_speed_limit(out)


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
    ap.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps",
                    help="the learner device of the non-_cpu configurations (cuda: e.g. the L4 on Modal)")
    ap.add_argument("--fixed-epochs", type=int, default=0, help="> 0: no target_kl, exactly this many epochs")
    ap.add_argument("--cells", nargs="+", default=None, metavar="CONFIG:N:S",
                    help="explicit cells instead of --configs x --slots x --shards, e.g. lockstep:512:1 "
                         "ragged_async:512:4 async:32:1")
    ap.add_argument("--exclude", nargs="*", default=[], metavar="SEED:CONFIG", help="--summarize: runs to drop")
    ap.add_argument("--summarize", type=Path, nargs="+", default=None, help="print the table of these JSONL files")
    a = ap.parse_args(argv)
    global DEVICE
    DEVICE = a.device
    if a.summarize:
        print(summarize(a.summarize, a.warmup, set(a.exclude)))
        return
    cells = []
    for spec in a.cells or ():
        parts = spec.split(":")
        if len(parts) not in (3, 4):
            raise SystemExit(f"--cells {spec}: CONFIG:N:S or CONFIG:N:S:E")
        cells.append((parts[0], int(parts[1]), int(parts[2]), int(parts[3]) if len(parts) == 4 else a.fixed_epochs))
    for c in (a.configs if not a.cells else ()):
        if c.removesuffix("_cpu") == "async":
            cells.append((c, a.async_envs, 1, a.fixed_epochs))
            continue
        for n in a.slots:
            for s in a.shards:
                if n % s == 0:
                    cells.append((c, n, s, a.fixed_epochs))
    order = [(r, cell) for r in range(a.repeats) for cell in cells] if a.interleave else \
        [(r, cell) for cell in cells for r in range(a.repeats)]
    for r, (c, n, s, e) in order:
        before = wait_quiet(a.load_limit)
        speed_before = cpu_speed_limit()
        res = run_one(c, n, s, a.iterations, a.warmup, a.seed + r, a.log_dir, fixed_epochs=e)
        res["repeat"], res["load_before"], res["load_after"] = r, round(before, 2), round(load_avg(), 2)
        res["cpu_speed_limit_before"], res["cpu_speed_limit_after"] = speed_before, cpu_speed_limit()
        res["device"] = "cpu" if c.endswith("_cpu") else a.device
        line = json.dumps(res)
        print(line, flush=True)
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            with open(a.out, "a") as f:
                f.write(line + "\n")


if __name__ == "__main__":
    main()
