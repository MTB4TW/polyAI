"""Microseconds per learner row of the M5d legal-feature kernel, legacy vs vec (diagnostic).

A learner row is one slot's legal list (all its rows, columns 0-50). Pool: every state with a legal list of the
traces in --traces (default: the committed smoke set; the M5d numbers used the `full` set). Lists come from the M5b
catalog kernel and are not timed.

- legacy slow: the Tribes wrapper's `_build_legal_action_features_padded` on translate's (obs, legal), what the
  coach-v1 env runs by default (POLYVISION_FAST_ENCODER_EXTRA unset); translate itself is not included (it is
  shared with the observation);
- legacy fast: M5a's `polybots_fast_encoder.legal_features` (POLYVISION_FAST_ENCODER_EXTRA=1), same inputs;
- translate: `arena_bot.translate` alone, for scale;
- vec: `legal_base` on G slots drawn at random, per slot = call time / G, best of --repeats.

One process; set OMP_NUM_THREADS / VECLIB_MAXIMUM_THREADS=1 for a one-core number.

    POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \\
        .venv/bin/python tools/batched/bench_legal_features.py --traces runs/positions/batched/full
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

from tools.batched import fuzz_legal_features as FZ  # noqa: E402
from tools.batched import traces as T  # noqa: E402


def _pool(sets, C, ctb):
    ticks, sel_all = [], []
    for s in sets:
        for tr in T.iter_traces(s):
            ticks.append(FZ._tick(tr.data))
    off, moves, prev = [0], [], []
    for t in ticks:
        off += list(off[-1] + t.moves_off[1:])
        moves.append(t.moves)
        prev.append(t.previews)
    cat = lambda n: np.concatenate([getattr(t, n) for t in ticks])  # noqa: E731
    big = SimpleNamespace(tiles=cat("tiles"), scalars=cat("scalars"), players=cat("players"), tech=cat("tech"),
                          moves_off=np.array(off, np.int64), moves=np.concatenate(moves),
                          previews=np.concatenate(prev))
    n = len(big.scalars)
    csr = C.legal_from_moves(big, np.arange(n), ctb)
    keep = np.flatnonzero(csr.ok & (np.diff(csr.offsets) > 0))
    return big, csr, keep


def _sub_csr(K, csr, slots):
    a, b = csr.offsets[slots], csr.offsets[slots + 1]
    cnt = b - a
    off = np.zeros(len(slots) + 1, np.int64)
    np.cumsum(cnt, out=off[1:])
    rep = np.repeat(np.arange(len(slots)), cnt)
    idx = a[rep] + (np.arange(int(off[-1])) - off[:-1][rep])
    return K.LegalCSR(off, csr.gid[idx], csr.type_idx[idx], csr.raw_row[idx], np.ones(len(slots), bool))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default=str(T.FIXTURE_ROOT / "smoke"))
    ap.add_argument("--legacy-rows", type=int, default=300)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--calls", type=int, default=64, help="vec calls per repeat at G=1 (fewer at larger G)")
    ap.add_argument("--seed", type=int, default=30500)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    K, C, LF = FZ._modules()
    from tools import arena_bot as ab
    from pol_env.Tribes.py import polybots_fast_encoder as fe

    spec = C.CatalogSpec.from_env()
    sets = [s for s in args.traces.split(",") if s]
    names = next(iter(T.iter_traces(sets[0]))).meta["engine_names"]
    tb, ctb = LF.tables_for(spec, names), C.tables_for(spec, names)
    big, csr, keep = _pool(sets, C, ctb)
    rng = np.random.default_rng(args.seed)
    res = dict(pool_states=int(len(keep)), mean_legal_rows=float(np.diff(csr.offsets)[keep].mean()))

    # legacy
    stub = FZ.StubWrapper(spec.catalog())
    w = stub.w
    pick = rng.choice(keep, min(args.legacy_rows, len(keep)), replace=False)
    prepared = []
    t_tr = 0.0
    for j in pick:
        gid, raw = csr.gid[csr.offsets[j]:csr.offsets[j + 1]], csr.raw_row[csr.offsets[j]:csr.offsets[j + 1]]
        turn = C.turn_from_tick(big, int(j), names)
        t0 = time.perf_counter()
        tr = ab.translate(turn, 0)
        t_tr += time.perf_counter() - t0
        inv = {int(r): i for i, r in enumerate(tr.arena_index)}
        i2r = {int(g): inv[int(r)] for g, r in zip(gid, raw)}
        ids = np.zeros(512, np.int64)
        ids[:len(gid)] = gid
        valid = np.zeros(512, bool)
        valid[:len(gid)] = True
        prepared.append((tr, ids, valid, i2r))
    res["translate_us"] = 1e6 * t_tr / len(pick)
    best_slow = best_fast = float("inf")
    os.environ["POLYVISION_FAST_ENCODER_EXTRA"] = "1"
    fast_ok = 0
    for _ in range(args.repeats):
        t0 = time.perf_counter()
        for tr, ids, valid, i2r in prepared:
            w._current_legal_actions = tr.legal
            w._build_legal_action_features_padded(ids, valid, i2r, tr.legal, tr.obs)
        best_slow = min(best_slow, time.perf_counter() - t0)
        t0 = time.perf_counter()
        fast_ok = 0
        for tr, ids, valid, i2r in prepared:
            w._current_legal_actions = tr.legal
            fast_ok += fe.legal_features(w, ids, valid, i2r, tr.legal, tr.obs) is not None
        best_fast = min(best_fast, time.perf_counter() - t0)
    res["legacy_slow_us"] = 1e6 * best_slow / len(prepared)
    res["legacy_fast_us"] = 1e6 * best_fast / len(prepared) if fast_ok == len(prepared) else None
    res["legacy_fast_ok"] = fast_ok

    # vec
    for G in (1, 64, 1024):
        calls = max(2, args.calls * 64 // max(G, 64)) if G > 1 else args.calls
        sets_ = [rng.choice(keep, G, replace=True) for _ in range(calls)]
        subs = [(_sub_csr(K, csr, s), s) for s in sets_]
        outs = [np.empty((int(c.offsets[-1]), LF.N_COLS), np.float32) for c, _ in subs]
        best = float("inf")
        for _ in range(args.repeats):
            t0 = time.perf_counter()
            for (c, s), o in zip(subs, outs):
                LF.legal_base(big, c, o, s, tables=tb)
            best = min(best, time.perf_counter() - t0)
        res[f"vec_G{G}_us"] = 1e6 * best / (calls * G)
        res[f"vec_G{G}_rows_per_slot"] = float(np.mean([c.offsets[-1] / G for c, _ in subs]))
    res["load_avg"] = os.getloadavg()
    text = json.dumps(res, indent=1)
    print(text)
    if args.out:
        Path(args.out).write_text(text)


if __name__ == "__main__":
    main()
