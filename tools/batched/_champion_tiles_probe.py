"""Diagnostic (idea 2): head rows (0-7, full 4-row tiles) in chunks of Mc rows, tail rows (8-10) as one padded GEMM."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.batched._champion_rows_probe import corename, im2col, t  # noqa: E402


def main():
    from tools.kevinz_bot import champion as C
    net = C.Network(C.load_params())
    c = int(net.p["stem"].shape[2])
    C._fast_trunk_ok(net, np.zeros((1, 11, 11, c), np.float32), np.zeros((1, 397), np.float32))
    k2 = net.__dict__["_k2d"]
    rng = np.random.default_rng(6)
    nb = 48
    rep = {"openblas": corename().get("scipy_openblas_get_corename64_"), "convs": {}}
    for name, cin in (("stem", c), ("blocks.0.0", 64)):
        B = k2[name]
        x = rng.standard_normal((nb, 11, 11, cin)).astype(np.float32)
        x[::3] = (rng.random((len(x[::3]), 11, 11, cin)) < 0.08).astype(np.float32)
        rows = im2col(x).reshape(nb * 11, 11, -1)
        R, _, K = rows.shape
        res = {}
        with np.errstate(all="ignore"):
            ref = rows @ B
            head = np.ascontiguousarray(rows[:, :8]).reshape(R * 8, K)
            for mc in (4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 64, 128):
                L = np.lcm(mc, 8); n = int((R * 8 // L) * L)
                g = (head[:n].reshape(-1, mc, K) @ B).reshape(-1, 8, B.shape[1])
                res[f"head_mc{mc}"] = bool(g.tobytes() == ref[:n // 8, :8].tobytes())
            for pad in (4, 8, 12, 16):
                tl = np.zeros((R, pad, K), np.float32)
                tl[:, :3] = rows[:, 8:]
                g = (tl.reshape(-1, K) @ B).reshape(R, pad, -1)[:, :3]
                res[f"tail_pad{pad}_big"] = bool(g.tobytes() == ref[:, 8:].tobytes())
                # in chunks (bounded buffers): 16 states per call
                ok = True
                for a in range(0, R, 176):
                    gg = (tl[a:a + 176].reshape(-1, K) @ B).reshape(-1, pad, B.shape[1])[:, :3]
                    ok &= gg.tobytes() == ref[a:a + 176, 8:].tobytes()
                res[f"tail_pad{pad}_chunk176"] = bool(ok)
            tl4 = np.zeros((R, 4, K), np.float32)
            tl4[:, :3] = rows[:, 8:]
            res["us_per_state"] = {"ref": round(1e6 * t(lambda: rows @ B) / nb, 1),
                                   "big": round(1e6 * t(lambda: rows.reshape(-1, K) @ B) / nb, 1)}
            for mc in (8, 12, 24):
                L = np.lcm(mc, 8); n = int((R * 8 // L) * L)
                res["us_per_state"][f"head_mc{mc}"] = round(1e6 * t(lambda: head[:n].reshape(-1, mc, K) @ B) / nb, 1)
            res["us_per_state"]["tail_pad4_big"] = round(1e6 * t(lambda: tl4.reshape(-1, K) @ B) / nb, 1)
            res["us_per_state"]["copy_head_tail"] = round(1e6 * t(lambda: (np.ascontiguousarray(rows[:, :8]),
                                                                          tl4.__setitem__((slice(None), slice(0, 3)), rows[:, 8:]))) / nb, 1)
        rep["convs"][name] = res
    print("[TILES] " + json.dumps(rep))


if __name__ == "__main__":
    main()
