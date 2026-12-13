"""Microseconds per learner row of the `pbx.cities` group: legacy vs vec (plan M5e; diagnostic).

States: every attach point of the committed golden traces plus live fuzz decisions (data seeds >= 31000), so the
pool has early and late positions. For each G in --G the pool is cut into ticks of G slots and timed:

  legacy_compute   polybots_extra.cities.compute per slot, translation precomputed (the group's own cost when the
                   encoder's translation is shared)
  legacy_kernel    translate + cities.compute per slot (what the legacy kernel does on its own)
  vec              compute_batch on the G slots (planes, scalars, legal columns of every engine move row)
  vec_kernel       CitiesVec through a KernelOut / LegalCSR (writes obs slices and legal columns)

    POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots .venv/bin/python tools/batched/bench_pbx_cities.py
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--G", default="1,64,1024")
    ap.add_argument("--fuzz", type=int, default=3500, help="live fuzz decisions added to the trace states")
    ap.add_argument("--min-rows", type=int, default=2048, help="slots timed per configuration (at least)")
    ap.add_argument("--repeats", type=int, default=3, help="each timing is the best of this many runs")
    args = ap.parse_args(argv)
    os.environ.setdefault("POLYVISION_COMBAT_MODE", "1")
    os.environ.setdefault("POLYVISION_ENGINE", "polybots")
    from pol_env.Tribes.py import polybots_extra as pbx
    from pol_env.Tribes.py.batched import kernels as K
    from pol_env.Tribes.py.batched.kernels.pbx import cities as C
    from pol_env.Tribes.py.polybots_extra import cities as L
    from pol_env.Tribes.py.tests import test_batched_pbx_cities as TT
    from tools import arena_bot as ab
    from tools.batched import traces as T

    turns = []
    for ts in TT.trace_sets():
        for tr in T.iter_traces(ts, check_pin=False):
            for a in range(len(tr["a_state"])):
                turns.append(tr.turn(int(tr["a_state"][a])))
    turns += [t for _, _, _, t in TT.fuzz_turns(args.fuzz, seed0=33000, champion=False)]
    names = turns[0].names
    trs = [ab.translate(t, 0) for t in turns]
    print(f"pool: {len(turns)} states, {sum(len(tr.legal) for tr in trs) / len(trs):.1f} legal actions per state")
    rng = np.random.default_rng(30003)
    results = {}
    for G in [int(x) for x in args.G.split(",")]:
        reps = max(1, -(-args.min_rows // G))
        sels = [rng.choice(len(turns), G, replace=len(turns) < G) for _ in range(reps)]
        ticks = [TT.stack([turns[i] for i in s]) for s in sels]
        n = G * reps
        def best(fn):
            ts = []
            for _ in range(args.repeats):
                t0 = time.perf_counter()
                fn()
                ts.append(time.perf_counter() - t0)
            return min(ts) / n * 1e6

        leg = best(lambda: [L.compute(pbx.Ctx(turn=turns[i], tr=trs[i], turns_ended=0, memory=None))
                            for s in sels for i in s.tolist()])
        legk = best(lambda: [C.legacy_slot(turns[i]) for s in sels for i in s.tolist()])
        C.compute_batch(ticks[0], np.arange(G), names)  # warm
        vec = best(lambda: [C.compute_batch(tick, np.arange(G), names) for tick in ticks])
        # kernel: LegalCSR = every translated row (as the encoder would keep them), obs / feats preallocated
        outs = []
        for s, tick in zip(sels, ticks):
            raws = [np.asarray(trs[i].arena_index, np.int64) for i in s.tolist()]
            off = np.zeros(G + 1, np.int64)
            np.cumsum([len(r) for r in raws], out=off[1:])
            raw = np.concatenate(raws).astype(np.int32)
            legal = K.LegalCSR(offsets=off, gid=np.arange(len(raw), dtype=np.int32), type_idx=np.zeros(len(raw), np.int16),
                               raw_row=raw, ok=np.ones(G, bool))
            sel = np.arange(G, dtype=np.int64)
            out = K.KernelOut.for_selection(G, sel, obs=np.zeros((G, 22423), np.float32),
                                            feats=np.zeros((len(raw), 161), np.float32))
            outs.append((K.TickContext(tick=tick, legal=legal, extras={"engine_names": names}), sel, out))
        kern = C.CitiesVec()
        veck = best(lambda: [kern(ctx, sel, out) for ctx, sel, out in outs])
        results[G] = (leg, legk, vec, veck)
        print(f"G={G:5d} rows={n:5d}  legacy_compute {leg:8.1f} us  legacy_kernel {legk:8.1f} us  "
              f"vec {vec:7.1f} us  vec_kernel {veck:7.1f} us  speedup(compute/vec) {leg / vec:5.1f}x", flush=True)
    return results


if __name__ == "__main__":
    main()
