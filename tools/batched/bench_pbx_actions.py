"""Microseconds per learner row of the pbx.actions group, legacy vs vec (batched-pipeline plan M5e; diagnostic).

States come from golden traces (every state of every trace in the set, the mover's view). Reported per row:

  legacy_compute    polybots_extra.actions.compute with the translation already built (what the group itself
                    costs on the legacy path, where translate is shared with the encoder and the other groups)
  legacy_translate  arena_bot.translate alone (the vec kernel does not need it)
  vec_G             compute_arrays on G slots at once (G = 1: one slot per call), divided by G

    POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots .venv/bin/python tools/batched/bench_pbx_actions.py \\
        --trace-set pol_env/Tribes/py/tests/data/batched/smoke --G 1,64,1024
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace-set", default=str(REPO_ROOT / "pol_env/Tribes/py/tests/data/batched/smoke"))
    ap.add_argument("--G", default="1,64,1024")
    ap.add_argument("--legacy-states", type=int, default=3000)
    ap.add_argument("--rows", type=int, default=20000, help="slots evaluated per vec measurement")
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)

    from pol_env.Tribes.py.batched.kernels.pbx import actions as V
    from pol_env.Tribes.py.polybots_extra import Ctx
    from tools import arena_bot as ab
    from tools.batched import traces as T
    from tools.batched.fuzz_pbx_actions import stack_states

    states, names = [], None
    for tr in T.iter_traces(args.trace_set):
        names = tr.names()
        d = tr.data
        states += [(d["s_tiles"][s], d["s_scalars"][s], tr.state_moves(s), d["s_players"][s], d["s_tech"][s])
                   for s in range(tr.n_states)]
    rng = np.random.default_rng(0)
    order = rng.permutation(len(states))
    tick = stack_states([states[i] for i in order], names)
    n_states = len(states)
    counts = np.diff(tick.moves_off)

    # legacy, per state
    ctx = __import__("types").SimpleNamespace(tick=tick, games=None, extras={})
    m = min(args.legacy_states, n_states)
    turns = [V.slot_turn(ctx, i) for i in range(m)]
    t0 = time.perf_counter()
    trs = [ab.translate(t, 0) for t in turns]
    t_tr = time.perf_counter() - t0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        t0 = time.perf_counter()
        for t, tr in zip(turns, trs):
            V.A.compute(Ctx(turn=t, tr=tr, turns_ended=0, memory=None))
        t_cmp = time.perf_counter() - t0
    out = {"trace_set": str(args.trace_set), "states": n_states, "mean_engine_rows_per_state": float(counts.mean()),
           "machine": os.uname().machine, "legacy_states_timed": m,
           "us_per_row": {"legacy_compute": 1e6 * t_cmp / m, "legacy_translate": 1e6 * t_tr / m}}
    for g in [int(x) for x in args.G.split(",") if x.strip()]:
        calls = max(1, args.rows // g)
        V.compute_arrays(tick.tiles, tick.scalars, tick.moves_off, tick.moves, np.arange(min(g, n_states)), names)
        t0 = time.perf_counter()
        done = 0
        for c in range(calls):
            sel = (np.arange(g) + c * g) % n_states
            V.compute_arrays(tick.tiles, tick.scalars, tick.moves_off, tick.moves, sel, names)
            done += g
        out["us_per_row"][f"vec_G{g}"] = 1e6 * (time.perf_counter() - t0) / done
    text = json.dumps(out, indent=1)
    print(text)
    if args.json:
        Path(args.json).write_text(text)


if __name__ == "__main__":
    main()
