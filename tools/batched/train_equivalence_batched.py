"""T0 / T1 for the batched trainer (batched-pipeline plan M2): ppo.py (N legacy envs in AsyncVectorEnv) vs
ppo_batched.py (lockstep slot machine, N slots, LegacyRng, all kernels legacy), identical ppo.py arguments.

Everything both runs save must be bitwise equal (tools/batched/train_equivalence.compare_runs): every checkpoint's
policy and privileged-critic tensors, the resume bundle (Adam moments, PopArt, RNG states), the
.action_interface.json sidecar, and every TensorBoard scalar except wall-clock timings.

    source <coach env, no league>   # docs/batched-pipeline/m0a.md; rush (or a fixed champion) opponent
    python tools/batched/train_equivalence_batched.py [--batched-args "..."] -- <ppo.py args>

T1 adds --async-update to the ppo.py args. Exit 0 on PASS.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from tools.batched.train_equivalence import PPO_REL, _run, _scalars, compare_runs  # noqa: E402

BATCHED_REL = os.path.join("py_rl", "cleanrl", "cleanrl", "ppo_batched.py")
KERNELS_REL = os.path.join("tools", "batched", "ppo_batched_kernels.py")   # ppo_batched.py with vec kernels allowed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batched-args", default="", help="ppo_batched.py flags for the candidate (quoted)")
    ap.add_argument("--ignore-tags", default=None)
    ap.add_argument("--kernels", default=None, help="candidate kernel flag (e.g. all=vec: every available vec kernel); "
                    "runs tools/batched/ppo_batched_kernels.py")
    ap.add_argument("--log-dir", default=os.path.join(REPO, "runs", "equivalence_logs"))
    ap.add_argument("ppo_args", nargs=argparse.REMAINDER)
    ns = ap.parse_args(argv)
    ppo_args = ns.ppo_args[1:] if ns.ppo_args[:1] == ["--"] else ns.ppo_args
    os.makedirs(ns.log_dir, exist_ok=True)
    tag = f"{int(time.time())}_{os.getpid()}"
    t0 = time.time()
    dir_a = _run(PPO_REL, f"equiv_async_{tag}", ppo_args, os.path.join(ns.log_dir, f"async_{tag}.log"))
    t1 = time.time()
    extra = ns.batched_args.split() if ns.batched_args else []
    cand = BATCHED_REL
    if ns.kernels:
        cand, extra = KERNELS_REL, ["--kernels", ns.kernels] + extra
    dir_b = _run(cand, f"equiv_batched_{tag}", extra + ppo_args, os.path.join(ns.log_dir, f"batched_{tag}.log"))
    t2 = time.time()
    print(f"[EQUIV] reference ppo.py (async): {dir_a} ({t1 - t0:.0f} s)\n"
          f"[EQUIV] candidate ppo_batched.py: {dir_b} ({t2 - t1:.0f} s)")
    sc = _scalars(dir_b)
    games = max([v for _, v in sc.get("combat/games_completed", [])], default=0.0)
    print(f"[EQUIV] episodes: games_completed={int(games)} episodic_length_events="
          f"{len(sc.get('charts/episodic_length', []))}")
    n, diffs = compare_runs(dir_a, dir_b, ignore_tags=ns.ignore_tags)
    if diffs:
        print(f"[EQUIV] FAIL: {len(diffs)} differences")
        for d in diffs[:50]:
            print("  " + d)
        return 1
    print(f"[EQUIV] PASS: {n} items bitwise equal")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
