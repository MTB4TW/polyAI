"""Microbenchmark of the M5c kernels (base_obs, privileged): microseconds per learner row, legacy vs vec (diagnostic).

Rows are the committed golden traces' states (both seats; tools/batched traces under pol_env/Tribes/py/tests/data/
batched/smoke), sampled with replacement into batches of G rows.

- legacy base:  tools.arena_bot.translate(turn, with_moves=False) + TribesGymWrapper._dict_to_array, per row (the
                slow path the coach-v1 env runs by default; the wrapper is built without a JVM, the code is the
                wrapper's own);
- legacy base, M5a fast: translate + polybots_fast_encoder.obs_vector (POLYVISION_FAST_ENCODER_EXTRA=1);
- legacy priv:  merge_views + translate + _dict_to_array, per row;
- vec:          base_obs.base_obs / privileged.privileged on G rows at once.

One process, one thread. The Mac is shared with other jobs, so expect about 10-20% noise.

    POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots .venv/bin/python tools/batched/bench_m5c.py [--G 1,64,1024]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (str(REPO_ROOT), str(REPO_ROOT / "pol_env/Tribes/py/tests")):
    if p not in sys.path:
        sys.path.insert(0, p)


def _sub(ns, idx):
    return SimpleNamespace(**{k: v[idx] for k, v in vars(ns).items()})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--G", default="1,64,1024")
    ap.add_argument("--rows", type=int, default=4096, help="rows timed per configuration")
    ap.add_argument("--legacy-rows", type=int, default=600)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)
    import batched_obs_oracle as O
    from pol_env.Tribes.py import polybots_fast_encoder as fe
    from pol_env.Tribes.py.polybots_env import merge_views
    from tools import arena_bot as ab

    _K, B, PV, spec = O.kernels()
    names = O.names()
    ta, other, turns = O.stacked_states()
    n = len(turns)
    enc = O.StubEncoder()
    rng = np.random.default_rng(30300)
    res = {"states": n, "machine": os.uname().machine, "results": {}}

    def best(fn, reps):
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t0)
        return min(ts)

    pick = rng.integers(0, n, args.legacy_rows)

    def leg_base():
        for i in pick:
            tr = ab.translate(B.slot_turn(ta, int(i), names), int(turns[i]), with_moves=False)
            enc.array(tr.obs, int(turns[i]))

    def leg_fast():
        w = enc.wrapper
        for i in pick:
            tr = ab.translate(B.slot_turn(ta, int(i), names), int(turns[i]), with_moves=False)
            w._turn_count = int(turns[i])
            fe.obs_vector(w, tr.obs)

    def leg_priv():
        for i in pick:
            m = merge_views(B.slot_turn(ta, int(i), names), PV.slot_other_turn(other, int(i), names))
            tr = ab.translate(m, int(turns[i]), with_moves=False)
            enc.array(tr.obs, int(turns[i]))

    def leg_translate():
        for i in pick:
            ab.translate(B.slot_turn(ta, int(i), names), int(turns[i]), with_moves=False)

    L = len(pick)
    res["results"]["legacy_us_per_row"] = {
        "base (translate + _dict_to_array)": 1e6 * best(leg_base, args.repeats) / L,
        "base (translate + M5a fast obs_vector)": 1e6 * best(leg_fast, args.repeats) / L,
        "translate alone": 1e6 * best(leg_translate, args.repeats) / L,
        "privileged (merge_views + translate + _dict_to_array)": 1e6 * best(leg_priv, args.repeats) / L,
    }
    vec = {}
    for G in [int(g) for g in args.G.split(",")]:
        idx = rng.integers(0, n, max(G, 1))
        big, bo, bt = _sub(ta, idx), _sub(other, idx), turns[idx]
        out = np.zeros((G, spec.OBS_DIM), np.float32)
        calls = max(1, args.rows // G)
        sel = np.arange(G)

        def vb():
            for _ in range(calls):
                B.base_obs(big, sel, out, bt)

        def vp():
            for _ in range(calls):
                PV.privileged(big, bo, sel, out, bt)

        vec[str(G)] = {"base_obs": 1e6 * best(vb, args.repeats) / (calls * G),
                       "privileged": 1e6 * best(vp, args.repeats) / (calls * G)}
    res["results"]["vec_us_per_row"] = vec
    text = json.dumps(res, indent=1)
    print(text)
    if args.json:
        Path(args.json).write_text(text)


if __name__ == "__main__":
    main()
