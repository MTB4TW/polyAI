#!/usr/bin/env python
"""Thin alias of ppo_batched.py (kept for older commands and the trainer benchmark). ppo_batched.py now accepts
vec `--kernels` itself; this launcher only prints the resolved vec components and runs ppo_batched.main.

    python tools/batched/ppo_batched_kernels.py --kernels all=vec [ppo_batched flags] <ppo.py args>
"""ppo_batched.py with `--kernels` vec kernels allowed (batched-pipeline kernel wiring, docs/batched-pipeline/wiring.md).

ppo_batched.py (owned by the scheduler work running in parallel) still refuses any non-legacy `--kernels`. Until
that refusal is dropped (the 3 lines after `choice = parse_flag(ns.kernels)` in its `prepare`), this launcher takes
`--kernels FLAG` itself, lets ppo_batched.prepare handle every other flag exactly as ppo_batched.main does, then sets
POLYVISION_BATCHED_KERNELS=FLAG (read by slot_machine.attach_kernels in every shard) and runs ppo.py the same way.

    python tools/batched/ppo_batched_kernels.py --kernels all=vec [ppo_batched flags] <ppo.py args>
"""
from __future__ import annotations

import os
import runpy
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)


def split_kernels(argv):
    flag, rest, i = None, [], 0
    while i < len(argv):
        a = argv[i]
        if a == "--kernels" and i + 1 < len(argv):
            flag = argv[i + 1]
            i += 2
            continue
        if a.startswith("--kernels="):
            flag = a.split("=", 1)[1]
        else:
            rest.append(a)
        i += 1
    return flag or "all=legacy", rest


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    flag, rest = split_kernels(argv)
    from py_rl.cleanrl.cleanrl import ppo_batched as PB
    from pol_env.Tribes.py.batched.wiring import resolve

    r = resolve(flag)  # validates the flag
    print(f"[BATCHED] vec kernels: {list(r.vec_components())}", flush=True)
    PB.main(["--kernels", flag] + rest)


if __name__ == "__main__":
    main()
