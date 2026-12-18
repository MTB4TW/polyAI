#!/usr/bin/env python
"""Any board size (POLYVISION_ANY_SIZE=1): the batched vec kernels against the legacy per-slot path, bitwise.

Two in-process shards of the same board side are built side by side, one with `--kernels all=legacy` (every slot
encodes inline, the oracle) and one with the vec kernels (`all=vec` by default). Both get the same reset seeds and,
every step, the same seeded random legal action per slot. Per step the stacked observations, rewards, terminations
and the legal tensors (ids, valid mask, the 164 legal columns) and the privileged observation must be equal
bitwise. The script reports how many slots the vec pipeline really covered (`observer_on`), the kernels' fallback
counts and the wall time of each side's steps (diagnostic, not canonical: dev map seeds only).

    POLYVISION_RUN_JAVA_TESTS=1 nice -n 15 .venv/bin/python tools/batched/any_size_vec_parity.py --size 14 --slots 8 \\
        --steps 60

`--bench` times the step loop of each side alone (same actions, no comparison), for the speed table of
docs/tribes-maps/changelog/veckernel.md.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

ECON11 = os.environ.get(
    "ECON11_CHECKPOINT",
    "/Users/kevinlai/repos/polyAI-wt-f3/runs/play/lev_econ11_5002k/model_checkpoint_5002649.cleanrl_model")

BASE_ENV = {
    "POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots",
    "POLYVISION_COMBAT_LEAGUE": "0", "POLYVISION_POLYBOTS_OPPONENT": "rush", "POLYVISION_MAX_TURNS": "20",
    "POLYVISION_PRIVILEGED_OBS": "1", "POLYVISION_COMPACT_LEGAL_INFO": "0", "POLYVISION_MAX_LEGAL_ACTIONS": "512",
    "POLYVISION_ANY_SIZE": "1", "POLYVISION_LEGAL_CEILING": "16384", "POLYVISION_RULES": "polytopia_2_15",
    "POLYVISION_POLYBOTS_LEARNER_TRIBES": "10,4,3,16", "POLYVISION_POLYBOTS_OPPONENT_TRIBES": "7,13,17,5",
}


def setup(size: int, tribe_inputs: bool, extra: Optional[dict] = None) -> None:
    """Process settings for one board side: the env above, econ11's checkpoint interface (as the any-size tests)."""
    for k in [k for k in os.environ if k.startswith("POLYVISION_")]:
        del os.environ[k]
    os.environ.update(BASE_ENV)
    os.environ["POLYVISION_POLYBOTS_SIZES"] = str(int(size))
    os.environ["POLYVISION_TRIBE_INPUTS"] = "1" if tribe_inputs else "0"
    # the opt-in under test (the legacy side runs all=legacy, which never reads it)
    os.environ["POLYVISION_BATCHED_ANY_SIZE_VEC"] = "1"
    os.environ.update(extra or {})
    from pol_env.Tribes.py import environment_contract as C
    from pol_env.Tribes.py import polybots_env as pe

    meta = C.read_checkpoint_metadata(ECON11)
    pe.use_checkpoint_interface(meta, source="--init-from checkpoint", growable=(C.TRIBE_INPUTS_ENV_VAR,))


def make_env(n: int, size: int, kernels: str, encoder=None):
    from pol_env.Tribes.py.batched import slot_machine as SM
    from pol_env.Tribes.py.batched.vector_env import BatchedPolybotsVecEnv, isolated_global_rngs

    with isolated_global_rngs():
        machine, encoder = SM.build_shard(int(n), encoder=encoder, leagues=None, privileged_obs=True,
                                          kernels=kernels, board_size=int(size))
    return BatchedPolybotsVecEnv(n, machine=machine, encoder=encoder), encoder


def _diff(a, b, where: str) -> Optional[str]:
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k in ("episode", "_episode", "final_info", "_final_info", "final_obs", "_final_obs"):
                continue
            if k not in a or k not in b:
                return f"{where}.{k}: only on one side"
            d = _diff(a[k], b[k], f"{where}.{k}")
            if d:
                return d
        return None
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        if a.dtype == object or b.dtype == object:
            if a.shape != b.shape:
                return f"{where}: shape {a.shape} vs {b.shape}"
            for i, (x, y) in enumerate(zip(a.reshape(-1), b.reshape(-1))):
                d = _diff(x, y, f"{where}[{i}]")
                if d:
                    return d
            return None
        if a.shape != b.shape or a.dtype != b.dtype:
            return f"{where}: {a.dtype}{a.shape} vs {b.dtype}{b.shape}"
        if not (np.array_equal(a, b, equal_nan=a.dtype.kind == "f") and
                np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes()):
            bad = np.argwhere(~((a == b) | (np.isnan(a) & np.isnan(b)) if a.dtype.kind == "f" else a == b))
            return f"{where}: {len(bad)} values differ, first at {bad[:3].tolist()}"
        return None
    if a != b and not (isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b)):
        return f"{where}: {a!r} vs {b!r}"
    return None


def _actions(info: dict, n: int, rng) -> np.ndarray:
    ids = np.asarray(info["legal_global_ids_padded"]).reshape(n, -1)
    valid = np.asarray(info["legal_action_valid_mask"], bool).reshape(n, -1)
    return np.array([int(ids[i][rng.choice(np.flatnonzero(valid[i]))]) for i in range(n)], np.int64)


def coverage(env) -> dict:
    m = env.machine
    pipe = getattr(m, "observer", None)
    rep = pipe.report() if pipe is not None else {}
    return {"observer_on": sum(1 for s in m.slots if getattr(s, "observer_on", False)), "slots": len(m.slots),
            "vec": rep.get("vec", []), "fallback": rep.get("fallback", {}),
            "seconds_kernels": rep.get("pipeline", {}).get("seconds_kernels", {})}


def run(size: int = 14, n: int = 8, steps: int = 60, seed: int = 5001, kernels: str = "all=vec",
        tribe_inputs: bool = True, extra: Optional[dict] = None, verbose: bool = True) -> dict:
    setup(size, tribe_inputs, extra)
    leg, encoder = make_env(n, size, "all=legacy")
    vec, _ = make_env(n, size, kernels, encoder=encoder)
    out = {"size": size, "slots": n, "kernels": kernels, "steps": 0, "episodes": 0, "mismatch": None,
           "step_s": {"legacy": 0.0, "vec": 0.0}}
    try:
        lo, li = leg.reset(seed=seed)
        vo, vi = vec.reset(seed=seed)
        d = _diff(lo, vo, "reset.obs") or _diff(li, vi, "reset.info")
        if d:
            out["mismatch"] = d
            return out
        rng = np.random.default_rng([seed, 7])
        for t in range(steps):
            acts = _actions(li, n, rng)
            t0 = time.perf_counter()
            lr = leg.step(acts)
            t1 = time.perf_counter()
            vr = vec.step(acts)
            t2 = time.perf_counter()
            out["step_s"]["legacy"] += t1 - t0
            out["step_s"]["vec"] += t2 - t1
            for k, name in enumerate(("obs", "reward", "terminated", "truncated", "info")):
                d = _diff(lr[k], vr[k], f"step{t}.{name}")
                if d:
                    out["mismatch"] = d
                    return out
            li = lr[4]
            out["steps"] += 1
            out["episodes"] += int((lr[2] | lr[3]).sum())
        return out
    finally:
        out["coverage"] = coverage(vec)
        out["step_s"] = {k: round(v, 3) for k, v in out["step_s"].items()}
        leg.close()
        vec.close()
        if verbose:
            print(json.dumps(out, default=str), flush=True)


def bench(size: int = 14, n: int = 32, steps: int = 100, seed: int = 5001, kernels: str = "all=vec",
          tribe_inputs: bool = True, rounds: int = 3, verbose: bool = True) -> dict:
    """Step-loop wall time of each side alone on the same seeded action stream (legacy picks the actions; the vec
    side replays them, so both play the same games). Interleaved rounds; median per side. Diagnostic."""
    setup(size, tribe_inputs)
    leg, encoder = make_env(n, size, "all=legacy")
    vec, _ = make_env(n, size, kernels, encoder=encoder)
    times = {"legacy": [], "vec": []}
    try:
        for r in range(rounds):
            s = seed + n * r   # slot i plays seed s + i: every game on a dev seed
            _, li = leg.reset(seed=s)
            rng = np.random.default_rng([s, 7])
            acts = []
            t0 = time.perf_counter()
            for _ in range(steps):
                a = _actions(li, n, rng)
                acts.append(a)
                li = leg.step(a)[4]
            times["legacy"].append(time.perf_counter() - t0)
            vec.reset(seed=s)
            t0 = time.perf_counter()
            for a in acts:
                vec.step(a)
            times["vec"].append(time.perf_counter() - t0)
        med = {k: float(np.median(v)) for k, v in times.items()}
        out = {"size": size, "slots": n, "steps": steps, "rounds": rounds, "kernels": kernels,
               "seconds": {k: [round(x, 2) for x in v] for k, v in times.items()},
               "steps_per_s": {k: round(n * steps / v, 1) for k, v in med.items()},
               "speedup": round(med["legacy"] / med["vec"], 2), "coverage": coverage(vec),
               "label": "diagnostic (dev seeds, rush opponent, random legal actions, CPU)"}
    finally:
        leg.close()
        vec.close()
    if verbose:
        print(json.dumps(out, default=str), flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", type=int, default=14)
    ap.add_argument("--slots", type=int, default=8)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--seed", type=int, default=5001, help="dev map seeds only (5001-5200)")
    ap.add_argument("--kernels", default="all=vec")
    ap.add_argument("--no-tribe-inputs", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args(argv)
    last = a.seed + a.slots * (a.rounds if a.bench else 1) - 1
    if not ((5001 <= a.seed and last <= 5200) or (1 <= a.seed and last <= 100)):
        raise SystemExit("--seed: dev seeds 1-100 or 5001-5200 only")
    if a.bench:
        bench(a.size, a.slots, a.steps, a.seed, a.kernels, not a.no_tribe_inputs, a.rounds)
    else:
        r = run(a.size, a.slots, a.steps, a.seed, a.kernels, not a.no_tribe_inputs)
        sys.exit(1 if r["mismatch"] else 0)


if __name__ == "__main__":
    main()
