#!/usr/bin/env python
"""Forced-fallback L3 gate for the kernel wiring (docs/batched-pipeline/wiring.md).

Every vec encode kernel is wrapped so that it refuses a share of the slots it is asked for (`half`: every second
slot, the parity alternating per call; `all`: every slot). The refused slots must be redone by the wired legacy
kernels (`wiring.WIRED_LEGACY`, bank-aware for the stateful pbx groups), and L3 (`vecenv_parity.run`: the batched vec
env vs an AsyncVectorEnv of legacy envs, bitwise, every step) must still hold. This exercises the per-slot fallback
of every component on organic states, including the memory bank's export / compute / import path.

    python tools/batched/forced_fallback.py --config rush_padded --mode half --steps 60
    python tools/batched/forced_fallback.py --config league --mode all --steps 120

The wrapping happens in this process only (`--shards 1`): shard processes would import the unwrapped kernels.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import warnings

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
os.environ.setdefault("POLYVISION_COMBAT_MODE", "1")
os.environ.setdefault("POLYVISION_ENGINE", "polybots")

import numpy as np  # noqa: E402

MODES = ("half", "all")


class Flaky:
    """A vec kernel that refuses part of its selection (the rest runs the real kernel on the kept subset)."""

    impl = "vec"

    def __init__(self, name: str, real, mode: str, counter: dict):
        self.name, self.real, self.mode, self.counter = name, real, mode, counter

    def __call__(self, ctx, sel, out):
        self.counter["calls"] += 1
        sel = np.asarray(sel, np.int64)
        if self.mode == "all":
            keep = np.zeros(len(sel), bool)
        else:
            keep = ((sel + self.counter["calls"]) % 2) == 0
        ok = np.zeros(len(sel), bool)
        if keep.any():
            ok[np.flatnonzero(keep)] = np.asarray(self.real(ctx, sel[keep], out), bool)
        self.counter["refused"] += int((~keep).sum())
        return ok


@contextlib.contextmanager
def forced_fallback(mode: str = "half", components=None):
    """Wrap the registered vec kernels of `components` (default: every encode component) for the duration."""
    if mode not in MODES:
        raise ValueError(f"mode {mode!r}: one of {MODES}")
    from pol_env.Tribes.py.batched import kernels as K
    from pol_env.Tribes.py.batched import wiring as W

    W.load_vec_kernels()
    comps = list(components or W.ENCODE_COMPONENTS)
    saved = dict(K._REGISTRY)
    counter = {"calls": 0, "refused": 0}
    try:
        for c in comps:
            real_factory = K._REGISTRY[(c, "vec")]
            K._REGISTRY[(c, "vec")] = (lambda c=c, f=real_factory: Flaky(c, f(), mode, counter))
        yield counter
    finally:
        K._REGISTRY.clear()
        K._REGISTRY.update(saved)


def run(config: str = "rush_padded", mode: str = "half", steps: int = 60, n: int = 8, components=None) -> dict:
    from tools.batched import vecenv_parity as V

    old = os.environ.get("POLYVISION_BATCHED_KERNELS")
    os.environ["POLYVISION_BATCHED_KERNELS"] = "all=vec"
    try:
        with forced_fallback(mode, components) as counter, warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out = V.run(config, n=n, steps=steps, verbose=False)
    finally:
        if old is None:
            os.environ.pop("POLYVISION_BATCHED_KERNELS", None)
        else:
            os.environ["POLYVISION_BATCHED_KERNELS"] = old
    st = out["batched_stats"][0]
    k = st.get("kernels", {})
    return {"config": config, "mode": mode, "steps": out["steps"], "episodes": out["episodes"],
            "kinds": out.get("kinds"), "mismatch": out["mismatch"], "rng_leak": out["rng_leak"],
            "observes": st.get("observes"), "observe_calls": st.get("observe_calls"), "refused": counter["refused"],
            "fallback": k.get("fallback", {}), "bank": k.get("bank")}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="rush_padded")
    p.add_argument("--mode", default="half", choices=MODES)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--components", default=None, help="comma list (default: every encode component)")
    a = p.parse_args(argv)
    comps = a.components.split(",") if a.components else None
    res = run(a.config, a.mode, a.steps, a.num_envs, comps)
    print(json.dumps(res, default=str))
    ok = res["mismatch"] is None and res["rng_leak"] is None
    print(f"[FORCED-FALLBACK] {a.config} {a.mode}: {'OK' if ok else 'MISMATCH'}; episodes {res['episodes']}, "
          f"observations {res['observes']}, refused slot-calls {res['refused']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
