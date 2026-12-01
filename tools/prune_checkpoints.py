"""Delete old periodic checkpoints of a long run so the disk does not fill (cluster/cloud/launch.sh runs it every
15 minutes). A 1B-step run saving every 2M steps writes 500 checkpoints of about 8 MB each (weights, sidecar,
privileged critic, resume bundle with the optimizer state).

Kept: the newest --keep-last (default 40; the league plays the newest 16 and resume needs the newest one), every
checkpoint at a multiple of --keep-every steps (default 50M), and every final model (not model_checkpoint_*).
Sidecars go first and the rest a minute later, so a league worker that just listed the folder never opens a file
that has gone (the league skips checkpoints without a sidecar).

  .venv/bin/python tools/prune_checkpoints.py --exp-name polybots_az_1b [--dry-run]
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys
import time

SUFFIXES = (".action_interface.json", ".privileged_critic.pt", ".resume.pt")
STEP = re.compile(r"model_checkpoint_(\d+)\.cleanrl_model$")


def plan(paths, keep_last, keep_every):
    steps = sorted((int(STEP.search(p).group(1)), p) for p in paths if STEP.search(p))
    newest = {p for _, p in steps[-keep_last:]} if keep_last > 0 else set()
    return [p for s, p in steps if p not in newest and not (keep_every > 0 and s % keep_every == 0)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp-name", required=True)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--keep-last", type=int, default=40)
    ap.add_argument("--keep-every", type=int, default=50_000_000)
    ap.add_argument("--grace-s", type=float, default=60.0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    paths = glob.glob(os.path.join(args.runs, f"*__{args.exp_name}__*", "model_checkpoint_*.cleanrl_model"))
    doomed = plan(paths, args.keep_last, args.keep_every)
    if not doomed:
        return 0
    print(f"pruning {len(doomed)} of {len(paths)} checkpoints" + (" (dry run)" if args.dry_run else ""), flush=True)
    if args.dry_run:
        for p in doomed:
            print("  ", p)
        return 0
    for p in doomed:
        try:
            os.remove(p + ".action_interface.json")
        except FileNotFoundError:
            pass
    time.sleep(args.grace_s)
    for p in doomed:
        for f in [p] + [p + s for s in SUFFIXES[1:]]:
            try:
                os.remove(f)
            except FileNotFoundError:
                pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
