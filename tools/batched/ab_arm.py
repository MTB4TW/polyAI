#!/usr/bin/env python
"""One arm of the ResNet vs transformer RL A/B (docs/transformer-policy.md, "RL A/B"). Diagnostic, not canonical.

Runs ppo_batched.py with exactly the batched coach-v1 recipe of tools/batched/bench_combined.py (recipe(): s11's
arguments, cluster/combat_coach_v1.env without the anchor; coach_env(True): the coach opponent mix, league = the
allfeat 1M snapshot only, FAST_ENCODER_EXTRA=1) in its fastest Mac configuration (ragged all-on, 512 slots,
4096 rows per rollout, --async-update, --mps), changing only the initial checkpoint, the network arch, the seed, the
step budget and the checkpoint frequency, and saving checkpoints (--save-model; bench_combined saves none).
Both arms of an A/B take the same flags apart from --init-from/--arch.

    python tools/batched/ab_arm.py --init-from S11.cleanrl_model --arch spatial_resnet_composed \
        --exp-name tab_resnet --seed 30801 --total-timesteps 750000 --shards 4 > runs/tab/resnet.log 2>&1
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.batched import bench_combined as bc  # noqa: E402


def build(args) -> tuple[list, dict]:
    rec = bc.recipe(cpu=args.cpu)
    rec[rec.index("--init-from") + 1] = str(Path(args.init_from).resolve())
    rec[rec.index("--network-arch") + 1] = args.arch
    rec[rec.index("--save-frequency") + 1] = str(int(args.save_frequency))
    if getattr(args, "learning_rate", None) is not None:
        rec[rec.index("--learning-rate") + 1] = str(args.learning_rate)
    argv = [str(bc.BATCHED), *bc.ALL_ON, "--shards", str(args.shards), *rec,
            "--num-envs", str(args.slots), "--num-steps", str(max(1, bc.BATCH // args.slots)),
            "--num-minibatches", "8", "--scheduler", "ragged", "--slots", str(args.slots),
            "--rows-per-rollout", str(bc.BATCH), "--async-update",
            "--total-timesteps", str(int(args.total_timesteps)), "--seed", str(int(args.seed)),
            "--exp-name", args.exp_name, "--save-model"]
    return argv, bc.coach_env(True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init-from", required=True)
    p.add_argument("--arch", required=True)
    p.add_argument("--exp-name", required=True)
    p.add_argument("--seed", type=int, default=30801)
    p.add_argument("--total-timesteps", type=int, default=750_000)
    p.add_argument("--save-frequency", type=int, default=250_000)
    p.add_argument("--shards", type=int, default=4)
    p.add_argument("--slots", type=int, default=512)
    p.add_argument("--learning-rate", default=None, help="override the recipe's 2.5e-4 (both arms must match)")
    p.add_argument("--cpu", action="store_true", help="no --mps (learner on the CPU)")
    p.add_argument("--dry-run", action="store_true", help="print the command and exit")
    args = p.parse_args(argv)
    cmd, env = build(args)
    full = [sys.executable, "-W", "ignore", *cmd]
    print("[AB_ARM] " + " ".join(full), flush=True)
    if args.dry_run:
        return 0
    return subprocess.call(full, cwd=REPO, env=env)


if __name__ == "__main__":
    sys.exit(main())
