"""Diagnostic (idea 2): which row layouts of the champion's conv GEMM reproduce numpy's per-board-row GEMM here."""
import ctypes
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def corename():
    out = {}
    libs = glob.glob(os.path.join(os.path.dirname(np.__file__), "..", "numpy.libs", "*openblas*"))
    out["libs"] = [os.path.basename(x) for x in libs]
    for lib in libs:
        try:
            L = ctypes.CDLL(lib)
        except OSError as e:
            out["err"] = repr(e)
            continue
        for sym in ("scipy_openblas_get_corename64_", "openblas_get_corename64_", "openblas_get_corename",
                    "scipy_openblas_get_config64_", "openblas_get_config64_", "openblas_get_config",
                    "scipy_openblas_get_num_threads64_", "openblas_get_num_threads64_"):
            f = getattr(L, sym, None)
            if f is None:
                continue
            if "num_threads" in sym:
                f.restype = ctypes.c_int
                out[sym] = f()
            else:
                f.restype = ctypes.c_char_p
                out[sym] = f().decode()
    return out


def im2col(x):
    nb, h, w, c = x.shape
    cols = np.zeros((nb, h, w, 9, c), np.float32)
    for dy in range(3):
        oy = dy - 1
        y0, y1 = max(0, -oy), min(h, h - oy)
        for dx in range(3):
            ox = dx - 1
            x0, x1 = max(0, -ox), min(w, w - ox)
            cols[:, y0:y1, x0:x1, dy * 3 + dx] = x[:, y0 + oy:y1 + oy, x0 + ox:x1 + ox]
    return cols.reshape(nb, h, w, 9 * c)


def t(fn, reps=3):
    best = 1e9
    for _ in range(reps):
        a = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - a)
    return best


def main():
    from tools.kevinz_bot import champion as C
    net = C.Network(C.load_params())
    c = int(net.p["stem"].shape[2])
    C._fast_trunk_ok(net, np.zeros((1, 11, 11, c), np.float32), np.zeros((1, 397), np.float32))
    k2 = net.__dict__["_k2d"]
    rng = np.random.default_rng(5)
    nb = 32
    rep = {"openblas": corename(), "threads_env": os.environ.get("OPENBLAS_NUM_THREADS"), "convs": {}}
    for name, cin in (("stem", c), ("blocks.0.0", 64)):
        B = k2[name]
        x = rng.standard_normal((nb, 11, 11, cin)).astype(np.float32)
        x[::3] = (rng.random((len(x[::3]), 11, 11, cin)) < 0.08).astype(np.float32)
        A = im2col(x)                                  # [nb, 11, 11, K]
        R = nb * 11
        rows = A.reshape(R, 11, -1)                    # one board row per item
        K = rows.shape[-1]
        with np.errstate(all="ignore"):
            ref = rows @ B                             # [R, 11, N] the reference
            res = {}
            for M in range(1, 45):
                pass
            # exact_M within one board row (first M rows of a single board row call)
            res["exact_M_single"] = [M for M in range(1, 12) if all(
                (rows[i, :M] @ B).tobytes() == ref[i, :M].tobytes() for i in range(0, R, 37))]
            big = (rows.reshape(-1, K) @ B).reshape(R, 11, -1)
            res["big_rows_exact"] = [r for r in range(11) if big[:, r].tobytes() == ref[:, r].tobytes()]
            for lo, hi in ((0, 8), (0, 4), (4, 8), (8, 11), (0, 11)):
                sub = np.ascontiguousarray(rows[:, lo:hi])
                g = (sub.reshape(-1, K) @ B).reshape(R, hi - lo, -1)
                res[f"big_rows{lo}_{hi}"] = [lo + r for r in range(hi - lo) if g[:, r].tobytes() == ref[:, lo + r].tobytes()]
                g2 = sub @ B
                res[f"stacked_rows{lo}_{hi}"] = [lo + r for r in range(hi - lo) if g2[:, r].tobytes() == ref[:, lo + r].tobytes()]
            pad = np.zeros((R, 12, K), np.float32)
            pad[:, :11] = rows
            g = (pad.reshape(-1, K) @ B).reshape(R, 12, -1)
            res["big_pad12"] = [r for r in range(11) if g[:, r].tobytes() == ref[:, r].tobytes()]
            pad16 = np.zeros((R, 16, K), np.float32)
            pad16[:, :11] = rows
            g = (pad16.reshape(-1, K) @ B).reshape(R, 16, -1)
            res["big_pad16"] = [r for r in range(11) if g[:, r].tobytes() == ref[:, r].tobytes()]
            # chunks of rows: one call per chunk of j board rows (M = 11 j)
            for j in (2, 3, 4, 8):
                g = (rows[: (R // j) * j].reshape(R // j, 11 * j, K) @ B).reshape(-1, 11, B.shape[1])
                res[f"stack_{j}rows"] = [r for r in range(11) if g[:, r].tobytes() == ref[:(R // j) * j, r].tobytes()]
            res["us_per_state"] = {
                "ref": round(1e6 * t(lambda: rows @ B) / nb, 1),
                "big": round(1e6 * t(lambda: rows.reshape(-1, K) @ B) / nb, 1),
                "rows0_8_big+8_11_stacked": round(1e6 * t(lambda: (np.ascontiguousarray(rows[:, :8]).reshape(-1, K) @ B,
                                                                  rows[:, 8:] @ B)) / nb, 1),
                "rows8_11_stacked": round(1e6 * t(lambda: rows[:, 8:] @ B) / nb, 1),
            }
        rep["convs"][name] = res
    print("[ROWS] " + json.dumps(rep))


if __name__ == "__main__":
    main()
