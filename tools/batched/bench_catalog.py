"""Diagnostic benchmark of the M5b catalog kernel: microseconds per learner row (one slot's legal list), legacy vs
vec, at G slots per call (default 1, 64, 1024), on the states of a trace set (default: the committed smoke set).

- vec: `catalog.legal_from_moves` on a G-slot tick (one call per G slots; one core).
- legacy: per slot, what the legacy env runs for the list: `ab.translate` (which also builds the observation dict
  the encoder needs anyway) and the wrapper's mapping (`catalog.legacy_mapping`: fast `legal_mapping` +
  `legal_slot_tensors`) + the id -> engine row lookup. `legacy_mapping_only` times the mapping given a translation
  (a lower bound on what the vec kernel replaces, since translate is shared with the observation encoder).

    POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots .venv/bin/python tools/batched/bench_catalog.py \\
        --traces runs/positions/batched/full [--legacy]      # --legacy starts the JVM (the coach-v1 wrapper)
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
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _stack(traces):
    off, moves, tiles, scal = [0], [], [], []
    for tr in traces:
        d = tr.data
        base = off[-1]
        off += list(base + d["s_moves_off"][1:])
        moves.append(d["s_moves"])
        tiles.append(d["s_tiles"])
        scal.append(d["s_scalars"])
    return SimpleNamespace(tiles=np.concatenate(tiles), scalars=np.concatenate(scal), moves_off=np.array(off, np.int64),
                           moves=np.concatenate(moves))


def _sub(ta, slots):
    counts = ta.moves_off[slots + 1] - ta.moves_off[slots]
    off = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    idx = np.concatenate([np.arange(ta.moves_off[s], ta.moves_off[s + 1]) for s in slots])
    return SimpleNamespace(tiles=np.ascontiguousarray(ta.tiles[slots]), scalars=ta.scalars[slots], moves_off=off,
                           moves=np.ascontiguousarray(ta.moves[idx]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default=str(REPO_ROOT / "pol_env/Tribes/py/tests/data/batched/smoke"))
    ap.add_argument("--G", default="1,64,1024")
    ap.add_argument("--rows", type=int, default=20000, help="learner rows timed per (impl, G)")
    ap.add_argument("--legacy", action="store_true", help="also time the legacy path (starts the JVM)")
    ap.add_argument("--legacy-rows", type=int, default=3000)
    args = ap.parse_args(argv)

    from tools.batched import traces as T
    from tools.batched.record_traces import COACH_ENV

    traces = list(T.iter_traces(args.traces))
    big = _stack(traces)
    n = len(big.scalars)
    names = traces[0].meta["engine_names"]
    from pol_env.Tribes.py.batched.kernels import catalog as C

    tb = C.CatalogTables.build(C.CatalogSpec.from_env(environ=dict(COACH_ENV)), names)
    rng = np.random.default_rng(30123)
    res = {"states": n, "mean_moves_per_state": float(np.diff(big.moves_off).mean()), "vec": {}, "legacy": {}}
    for G in [int(g) for g in args.G.split(",")]:
        calls = max(3, args.rows // G)
        ticks = [_sub(big, rng.integers(0, n, G)) for _ in range(min(calls, 64))]
        sel = np.arange(G)
        for t in ticks[:3]:
            C.legal_from_moves(t, sel, tb)
        t0 = time.perf_counter()
        rows = 0
        for c in range(calls):
            csr = C.legal_from_moves(ticks[c % len(ticks)], sel, tb)
            rows += G
        dt = time.perf_counter() - t0
        res["vec"][G] = {"us_per_row": round(dt / rows * 1e6, 2), "rows": rows,
                         "legal_rows_per_slot": float(np.diff(csr.offsets).mean())}
    if args.legacy:
        from tools import arena_bot as ab
        from tools.batched.record_traces import setup_env

        pe, env, _l, _c = setup_env()
        enc = env.encoder
        tb_w = C.tables_for(C.CatalogSpec.from_wrapper(enc.wrapper), names)
        where = [(tr, s) for tr in traces for s in range(tr.n_states)]
        turns = [where[j][0].turn(where[j][1]) for j in rng.integers(0, n, args.legacy_rows)]
        for t in turns[:50]:
            C.legacy_legal_one(enc, t, 0, tb_w.type_starts)
        t0 = time.perf_counter()
        for t in turns:
            C.legacy_legal_one(enc, t, 0, tb_w.type_starts)
        full = (time.perf_counter() - t0) / len(turns) * 1e6
        trs = [ab.translate(t, 0) for t in turns]
        t0 = time.perf_counter()
        for tr in trs:
            C.legacy_mapping(enc, tr, 0)
        mapping = (time.perf_counter() - t0) / len(trs) * 1e6
        # legacy cost does not depend on G (one slot at a time)
        res["legacy"] = {"us_per_row_translate_plus_mapping": round(full, 1), "us_per_row_mapping_only": round(mapping, 1),
                         "rows": len(turns)}
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    os.environ.setdefault("POLYVISION_COMBAT_MODE", "1")
    os.environ.setdefault("POLYVISION_ENGINE", "polybots")
    main()
