#!/usr/bin/env python
"""Run the frozen S0 polybots evaluation (docs/polybots-eval-protocol.md) on one or more checkpoints, with N local
worker processes, and write one evaluation folder per checkpoint.

    python tools/eval_protocol.py runs/RUN/model_checkpoint_N.cleanrl_model [MORE ...] --workers 8 \
        [--quick] [--baseline outputs/evaluations/BASELINE] [--nice 10]

S0 = tools/evaluate_polybots.py --opponents champion_polybots rush --seed-start 5001 --seeds 200 --seats 1 2
--learner-tribe oumaji --policy argmax --unit-safety off: 400 games per opponent per checkpoint. --quick is the
80-game screen (seeds 5001-5040), labelled "S0-quick80" in config.json and in the default folder name.

How it runs: every (checkpoint, contiguous block of seeds) is one evaluate_polybots.py process, at most --workers at a
time, each niced and limited to --threads-per-worker torch/BLAS threads (1 by default: the same games, about 5x less
CPU than letting each process take every core). The blocks of a checkpoint are then merged into one folder:
config.json, episodes.jsonl (rows in single-run order with single-run `index` values), summary.json and, with
--baseline, paired.json in evaluate_polybots.py's own format (candidate - baseline win rate per opponent, with its
standard error, over the games both played). The checkpoint plays argmax, so a game is a pure function of
(opponent, seed, seat, map): the merged folder holds exactly the games one evaluate_polybots.py process would play.

These are polybots diagnostics, not canonical results in CLAUDE.md's Phase 1 sense. Commit the folders.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PROTOCOL_VERSION = "polybots_s0_v1"
SEED_START = 5001
FULL_SEEDS = 200
QUICK_SEEDS = 40
SEATS = (1, 2)
LEARNER_TRIBE = "oumaji"
DEFAULT_OPPONENTS = ("champion_polybots", "rush")
# Map seeds no development evaluation may play (the protocol only ever plays 5001 and up; this is a guard).
FORBIDDEN_SEEDS = (range(101, 601), range(1001, 1361), range(20000, 30000))
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
               "NUMEXPR_NUM_THREADS")
# Settings two evaluations must share for their games to be the same games.
PAIRING_KEYS = (("engine", "polybots"), ("learner_tribe", "bardur"), ("policy", "argmax"), ("max_turns", None),
                ("map", 1), ("size", 11), ("unit_safety", "off"))


def protocol_name(n_seeds: int) -> str:
    if n_seeds == FULL_SEEDS:
        return "S0"
    if n_seeds == QUICK_SEEDS:
        return "S0-quick80"
    return f"S0-custom{2 * n_seeds} (not the protocol)"


def check_seeds(seeds: range) -> None:
    for bad in FORBIDDEN_SEEDS:
        hit = [s for s in seeds if s in bad]
        if hit:
            raise SystemExit(f"seeds {hit[0]}..{hit[-1]} are reserved ({bad.start}-{bad.stop - 1}): never evaluate them")


def split_seeds(seeds: range, blocks: int) -> list[range]:
    """Contiguous, non-empty blocks covering `seeds` in order (sizes differ by at most one)."""
    blocks = max(1, min(blocks, len(seeds)))
    base, extra = divmod(len(seeds), blocks)
    out, start = [], seeds.start
    for i in range(blocks):
        n = base + (1 if i < extra else 0)
        out.append(range(start, start + n))
        start += n
    return out


def run_tag(model: Path) -> str:
    """`kevin_ab_full_B_r2_525881` for runs/PolybotsCombat-v0__kevin_ab_full_B_r2__1__T/model_checkpoint_525881."""
    parts = model.parent.name.split("__")
    exp = parts[1] if len(parts) >= 4 else model.parent.name
    step = model.stem.rsplit("_", 1)[-1]
    return f"{exp}_{step}" if step.isdigit() else f"{exp}_{model.stem}"


def default_eval_id(model: Path, n_seeds: int, prefix: str = "") -> str:
    kind = {FULL_SEEDS: "s0", QUICK_SEEDS: "s0quick"}.get(n_seeds, "s0custom")
    return f"{prefix}{run_tag(model)}_{kind}_{SEED_START}x{n_seeds}"


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def shard_command(python: str, model: Path, opponents, seeds: range, eval_id: str, out_root: Path,
                  unit_safety: str, econ_rules: str | None = None) -> list[str]:
    extra = ["--econ-rules", econ_rules] if econ_rules is not None else []  # default: the checkpoint's sidecar
    return [python, str(REPO_ROOT / "tools/evaluate_polybots.py"), "--model-path", str(model),
            "--opponents", *opponents, "--seed-start", str(seeds.start), "--seeds", str(len(seeds)),
            "--seats", *map(str, SEATS), "--learner-tribe", LEARNER_TRIBE, "--policy", "argmax",
            "--unit-safety", unit_safety, "--eval-id", eval_id, "--output-root", str(out_root), *extra]


def child_env(threads: int) -> dict:
    env = dict(os.environ)
    for var in THREAD_VARS:
        env[var] = str(threads)
    root = str(REPO_ROOT)
    env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("PYTHONUNBUFFERED", "1")
    return env


def run_jobs(jobs: list[dict], workers: int, nice: int, threads: int) -> None:
    """Run every job's command, at most `workers` at once; raise SystemExit naming the first failure."""
    env = child_env(threads)
    pending, running, failed = list(jobs), [], []
    preexec = (lambda: os.nice(nice)) if nice and hasattr(os, "nice") else None
    total, done = len(jobs), 0
    while pending or running:
        while pending and len(running) < workers and not failed:
            job = pending.pop(0)
            job["log_path"].parent.mkdir(parents=True, exist_ok=True)
            log = open(job["log_path"], "w")
            job["started"] = time.time()
            job["proc"] = subprocess.Popen(job["cmd"], stdout=log, stderr=subprocess.STDOUT, env=env, cwd=REPO_ROOT,
                                           preexec_fn=preexec)
            job["log"] = log
            running.append(job)
        time.sleep(0.5)
        for job in list(running):
            code = job["proc"].poll()
            if code is None:
                continue
            running.remove(job)
            job["log"].close()
            job["seconds"] = round(time.time() - job["started"], 1)
            done += 1
            print(f"[{done}/{total}] {job['label']} exit {code} in {job['seconds']}s", flush=True)
            if code != 0:
                failed.append(job)
        if failed and not running:
            break
    if failed:
        job = failed[0]
        tail = job["log_path"].read_text().splitlines()[-25:]
        raise SystemExit(f"{job['label']} failed (log {job['log_path']}):\n" + "\n".join(tail))


def read_rows(folder: Path) -> list[dict]:
    return [json.loads(line) for line in open(folder / "episodes.jsonl") if line.strip()]


def check_pairable(candidate: dict, baseline: dict) -> list[str]:
    """Settings that differ between two evaluation configs (games keyed the same way would not be the same games)."""
    diffs = []
    for key, default in PAIRING_KEYS:
        a, b = (default if c.get(key) is None else c.get(key) for c in (candidate, baseline))
        if a != b:
            diffs.append(f"{key}: {a!r} vs {b!r}")
    return diffs


def merge(model: Path, shard_dirs: list[Path], out_dir: Path, opponents, seeds: range, protocol: dict,
          baseline: Path | None) -> dict:
    from tools import evaluate_polybots as ev

    rows, configs = [], []
    for d in shard_dirs:
        rows += read_rows(d)
        configs.append(json.loads((d / "config.json").read_text()))
    keys = [(r["opponent"], r["seed"], r["seat"], r["map"]) for r in rows]
    if len(set(keys)) != len(keys):
        raise SystemExit(f"{model}: shards overlap")
    tribe = ev.LEARNER_TRIBES[LEARNER_TRIBE]
    order = {g.key: g.index for g in ev.schedule(list(opponents), seeds, SEATS, configs[0].get("map", 1),
                                                 learner_tribe=tribe)}
    if set(order) != set(keys):
        missing = sorted(set(order) - set(keys))[:5]
        raise SystemExit(f"{model}: merged games differ from the schedule (missing e.g. {missing})")
    for r in rows:  # the index one evaluate_polybots.py process would have given the game (argmax: unused in play)
        r["index"] = order[(r["opponent"], r["seed"], r["seat"], r["map"])]
    rows.sort(key=lambda r: r["index"])
    for c in configs[1:]:
        for key in ("model_path", "environment_version", "engine_rules_version", "adapter_version", "max_turns"):
            if c.get(key) != configs[0].get(key):
                raise SystemExit(f"{model}: shards disagree on {key}")
    config = dict(configs[0])
    config.update(seeds=[seeds[0], seeds[-1]], started=min(c["started"] for c in configs), protocol=protocol,
                  label=f"polybots diagnostic, {protocol['name']} (not canonical)")
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True, default=str) + "\n")
    with open(out_dir / "episodes.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
    summary = {"schema_version": ev.SCHEMA_VERSION, "label": config["label"], "by_opponent": ev.summarize(rows),
               "games": len(rows), "finished": datetime.now(timezone.utc).isoformat()}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    result = {"eval_dir": str(out_dir), "summary": summary["by_opponent"]}
    if baseline is not None:
        pair = {"baseline": str(baseline), "by_opponent": ev.paired(rows, read_rows(baseline))}
        (out_dir / "paired.json").write_text(json.dumps(pair, indent=2, sort_keys=True) + "\n")
        result["paired"] = pair["by_opponent"]
    return result


def report(results: list[dict]) -> str:
    lines = []
    for res in results:
        lines.append(res["eval_dir"])
        for opp, s in sorted(res["summary"].items()):
            n, p = s["games"], s["win_rate"]
            se = math.sqrt(p * (1 - p) / n) if n else float("nan")
            line = (f"  {opp:<20} games {n:4d}  win {100 * p:5.1f}% +/- {100 * se:4.1f}  "
                    f"loss {100 * s['loss_rate']:5.1f}%  timeout {100 * s['timeout_rate']:5.1f}%")
            pr = res.get("paired", {}).get(opp)
            if pr:
                d, e = pr["difference"], pr["standard_error"]
                line += (f"  | vs baseline: {100 * d:+5.1f} pts +/- {100 * e:4.1f} (paired SE, {pr['games']} games; "
                         f"{pr['candidate_only_wins']} candidate-only / {pr['baseline_only_wins']} baseline-only wins)")
            lines.append(line)
    return "\n".join(lines)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("models", nargs="+", type=Path, help="X.cleanrl_model files (each with its sidecar beside it)")
    p.add_argument("--quick", action="store_true", help="the 80-game screen: seeds 5001-5040 (label S0-quick80)")
    p.add_argument("--seeds", type=int, default=None,
                   help="override the number of seeds from 5001 (smoke tests only; labelled S0-customN, not the "
                        "protocol)")
    p.add_argument("--opponents", nargs="+", default=list(DEFAULT_OPPONENTS),
                   help="default: champion_polybots rush (the protocol); anything else is still paired by game")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                   help="parallel evaluate_polybots.py processes (default: half the cores)")
    p.add_argument("--threads-per-worker", type=int, default=1, help="torch/BLAS threads per process (default 1)")
    p.add_argument("--nice", type=int, default=10, help="nice increment for the worker processes (0: none)")
    p.add_argument("--blocks-per-model", type=int, default=None,
                   help="seed blocks per checkpoint (default: enough to keep every worker busy)")
    p.add_argument("--baseline", type=Path, default=None,
                   help="an earlier polybots evaluation folder: writes paired.json (candidate - baseline)")
    p.add_argument("--eval-id", default=None, help="folder name (one checkpoint only)")
    p.add_argument("--id-prefix", default="", help="prefix for the default folder names")
    p.add_argument("--output-root", type=Path, default=REPO_ROOT / "outputs/evaluations")
    p.add_argument("--work-dir", type=Path, default=None, help="where the per-block folders go (default: a temp dir)")
    p.add_argument("--keep-shards", action="store_true", help="keep the per-block folders after merging")
    p.add_argument("--unit-safety", choices=["off", "basic", "strict"], default="off",
                   help="the learner's play-time filter; the protocol is off (pinned so the environment cannot "
                        "turn it on)")
    p.add_argument("--econ-rules", default=None,
                   help="the learner's econ_rules masks (CHANGELOG 182): all, off or a list; default: what the "
                        "checkpoint's sidecar records")
    p.add_argument("--python", default=sys.executable, help="the interpreter for the workers")
    p.add_argument("--dry-run", action="store_true", help="print the commands and exit")
    args = p.parse_args(argv)
    if args.quick and args.seeds is not None:
        p.error("--quick and --seeds are exclusive")
    args.n_seeds = QUICK_SEEDS if args.quick else (args.seeds if args.seeds is not None else FULL_SEEDS)
    if args.n_seeds < 1 or args.workers < 1 or args.threads_per_worker < 1:
        p.error("--seeds, --workers and --threads-per-worker must be >= 1")
    if args.eval_id and len(args.models) != 1:
        p.error("--eval-id names one folder: give one checkpoint")
    return args


def main(argv=None) -> list[dict]:
    args = parse_args(argv)
    seeds = range(SEED_START, SEED_START + args.n_seeds)
    check_seeds(seeds)
    models = [m.resolve() for m in args.models]
    for m in models:
        if not m.is_file() or not Path(str(m) + ".action_interface.json").is_file():
            raise SystemExit(f"{m}: need X.cleanrl_model and X.cleanrl_model.action_interface.json together")
    out_ids = [args.eval_id or default_eval_id(m, args.n_seeds, args.id_prefix) for m in models]
    if len(set(out_ids)) != len(out_ids):
        raise SystemExit(f"two checkpoints map to the same folder name: {out_ids}; pass --id-prefix or rename")
    for i in out_ids:
        if (args.output_root / i).exists():
            raise SystemExit(f"{args.output_root / i} exists already")
    baseline_config = None
    if args.baseline is not None:
        baseline_config = json.loads((args.baseline / "config.json").read_text())
        if not (args.baseline / "episodes.jsonl").is_file():
            raise SystemExit(f"{args.baseline}: no episodes.jsonl")
        early = check_pairable({"engine": "polybots", "learner_tribe": LEARNER_TRIBE, "policy": "argmax",
                                "unit_safety": args.unit_safety}, {k: baseline_config.get(k) for k in
                                                                    ("engine", "learner_tribe", "policy",
                                                                     "unit_safety")})
        if early:
            raise SystemExit(f"{args.baseline} is not pairable with this protocol: {'; '.join(early)}")
    blocks = args.blocks_per_model or max(1, math.ceil(args.workers / len(models)))
    seed_blocks = split_seeds(seeds, blocks)
    work = args.work_dir or Path(tempfile.mkdtemp(prefix="eval_protocol_"))
    jobs = []
    for m, out_id in zip(models, out_ids):
        for k, block in enumerate(seed_blocks):
            shard_id = f"{out_id}__block{k:02d}_{block.start}-{block.stop - 1}"
            jobs.append({"model": m, "out_id": out_id, "shard_dir": work / shard_id, "label": shard_id,
                         "log_path": work / "logs" / f"{shard_id}.log",
                         "cmd": shard_command(args.python, m, args.opponents, block, shard_id, work,
                                              args.unit_safety, args.econ_rules)})
    games = len(models) * len(seeds) * len(SEATS) * len(args.opponents)
    print(f"{protocol_name(args.n_seeds)}: {len(models)} checkpoint(s) x {len(args.opponents)} opponent(s) x "
          f"{len(seeds)} seeds x {len(SEATS)} seats = {games} games, {len(jobs)} processes, {args.workers} at a time, "
          f"nice {args.nice}, {args.threads_per_worker} thread(s) each; blocks in {work}", flush=True)
    if args.dry_run:
        for job in jobs:
            print(" ".join(job["cmd"]))
        if args.work_dir is None:
            shutil.rmtree(work, ignore_errors=True)
        return []
    started = time.time()
    run_jobs(jobs, args.workers, args.nice, args.threads_per_worker)
    results = []
    for m, out_id in zip(models, out_ids):
        mine = [j for j in jobs if j["out_id"] == out_id]
        protocol = {"name": protocol_name(args.n_seeds), "version": PROTOCOL_VERSION, "seed_start": SEED_START,
                    "seeds": len(seeds), "seats": list(SEATS), "games_per_opponent": len(seeds) * len(SEATS),
                    "tool": "tools/eval_protocol.py", "git_commit": git_commit(), "workers": args.workers,
                    "threads_per_worker": args.threads_per_worker, "nice": args.nice,
                    "blocks": [[j["shard_dir"].name, j["seconds"]] for j in mine],
                    "wall_seconds": round(time.time() - started, 1)}
        res = merge(m, [j["shard_dir"] for j in mine], args.output_root / out_id, args.opponents, seeds, protocol,
                    args.baseline)
        if baseline_config is not None:
            diffs = check_pairable(json.loads((args.output_root / out_id / "config.json").read_text()),
                                   baseline_config)
            if diffs:
                print(f"WARNING {out_id}: the baseline was played with other settings, the pairs are not the same "
                      f"games: {'; '.join(diffs)}", flush=True)
        results.append(res)
    if not args.keep_shards:
        for job in jobs:
            shutil.rmtree(job["shard_dir"], ignore_errors=True)
            job["log_path"].unlink(missing_ok=True)
        if args.work_dir is None:
            shutil.rmtree(work, ignore_errors=True)
    print(report(results))
    return results


if __name__ == "__main__":
    main()
