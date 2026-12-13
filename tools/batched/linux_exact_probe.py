"""Diagnostic: which batched formulations of the two exact opponent paths are bitwise equal to their per-state
references on THIS machine's BLAS / oneDNN (batched-pipeline idea 2, "Linux-exact opponents").

Prints one JSON report:
- `env`: torch / numpy builds, mkldnn, threads, CPU model and flags, the BLAS numpy loads (threadpoolctl if present);
- `snapshot`: for every conv of the allfeat 1M snapshot (or a random-init SpatialResNetAgent), the kernel the
  batch-1 reference dispatches to (torch profiler op names) and, per candidate batched formulation, whether it
  equals the batch-1 module call on every state and how long it takes per state;
- `champion`: for every conv of the champion's trunk, the M values (rows per GEMM) at which `cols[:M] @ K` gives the
  per-board-row reference's bits, and the timings of the trunk formulations.

    python tools/batched/linux_exact_probe.py [--states 24] [--quick]

Never used by training; nothing here changes a code path.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
ALLFEAT = REPO / "runs" / "init" / "allfeat_1m" / "model_checkpoint_1000000.cleanrl_model"


def env_report():
    import torch
    rep = {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
           "torch": torch.__version__, "numpy": np.__version__, "torch_threads": torch.get_num_threads(),
           "mkldnn_available": bool(torch.backends.mkldnn.is_available()),
           "mkldnn_enabled": bool(torch.backends.mkldnn.enabled),
           "mkl_available": bool(torch.backends.mkl.is_available()),
           "matmul_precision": torch.get_float32_matmul_precision(),
           "env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                  "MKL_CBWR", "ONEDNN_DEFAULT_FPMATH_MODE")}}
    try:
        rep["torch_config"] = torch.__config__.show()
    except Exception as e:  # noqa: BLE001
        rep["torch_config"] = repr(e)
    try:
        import threadpoolctl
        rep["threadpools"] = threadpoolctl.threadpool_info()
    except Exception as e:  # noqa: BLE001
        rep["threadpools"] = repr(e)
    try:
        out = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=10).stdout
        rep["lscpu"] = "\n".join(l for l in out.splitlines() if l.split(":")[0].strip() in
                                 ("Model name", "CPU(s)", "Thread(s) per core", "Flags", "Vendor ID"))
    except Exception as e:  # noqa: BLE001
        rep["lscpu"] = repr(e)
    return rep


# --- snapshot ---------------------------------------------------------------------------------------------------

def _agent():
    os.environ.setdefault("POLYVISION_COMBAT_MODE", "1")
    os.environ.setdefault("POLYVISION_ENGINE", "polybots")
    from tools.batched.record_traces import COACH_ENV
    os.environ.update(COACH_ENV)
    import torch
    from py_rl.cleanrl.cleanrl.spatial_agent import SpatialResNetAgent
    torch.manual_seed(5)
    a = SpatialResNetAgent(action_space_n=108821, composed_actions=True, legal_action_feature_dim=161,
                           max_legal_actions=512)
    name = "random"
    if ALLFEAT.exists():
        a.load_state_dict(torch.load(str(ALLFEAT), map_location="cpu", weights_only=False))
        name = "allfeat_1m"
    return a.eval(), name


def _ops_of(fn):
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        fn()
    return sorted({e.key for e in prof.key_averages() if "conv" in e.key or "mm" in e.key or "gemm" in e.key})


def _timed(fn, reps=3):
    best = 1e9
    out = None
    for _ in range(reps):
        t = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t)
    return out, best


def snapshot_probe(n_states: int, quick: bool):
    import torch
    agent, name = _agent()
    bb = agent.spatial_backbone
    rng = np.random.default_rng(7)
    D = agent.spatial_dim
    x = (rng.random((n_states, D)) < 0.05).astype(np.float32) * rng.random((n_states, D)).astype(np.float32)
    x[1::3] = rng.random((len(x[1::3]), D)).astype(np.float32)
    from py_rl.cleanrl.cleanrl.spatial_agent import BOARD_HEIGHT, BOARD_WIDTH
    spatial = torch.as_tensor(x).view(-1, agent.spatial_channels, BOARD_HEIGHT, BOARD_WIDTH)
    convs = [("stem", bb.stem[0])]
    for i in range(1, bb.blocks + 1):
        convs += [(f"res{i}.conv1", getattr(bb, f"res{i}").conv1), (f"res{i}.conv2", getattr(bb, f"res{i}").conv2)]
    # each conv's batch-1 inputs, from the reference forward (state by state)
    inputs = {}
    with torch.inference_mode():
        cur = [spatial[i:i + 1].contiguous() for i in range(n_states)]
        inputs["stem"] = cur
        out = [torch.relu(bb.stem[0](c)) for c in cur]
        for i in range(1, bb.blocks + 1):
            blk = getattr(bb, f"res{i}")
            inputs[f"res{i}.conv1"] = out
            o1 = [torch.relu(blk.conv1(o)) for o in out]
            inputs[f"res{i}.conv2"] = o1
            o2 = [blk.conv2(o) for o in o1]
            out = [torch.relu(a + b) for a, b in zip(o2, out)]
    from pol_env.Tribes.py.batched.opponents import snapshot_exact as SE
    fw = SE.ExactForward(agent)
    rep = {"agent": name, "layers": {}}
    ks = [1, 2, 5, 16] if quick else [1, 2, 3, 5, 8, 16, n_states]
    ks = sorted({k for k in ks if k <= n_states})
    for lname, conv in convs:
        xs = inputs[lname]
        with torch.inference_mode():
            ref = [conv(xi) for xi in xs]
            ref_ops = _ops_of(lambda: conv(xs[0]))
            stack_ops = _ops_of(lambda: conv(torch.cat(xs[:4])))

            def wide(k):
                xb = torch.cat(xs[:k]).transpose(0, 1)
                return fw._conv(conv, xb).permute(1, 0, 2, 3)

            def stacked(k):
                return conv(torch.cat(xs[:k]))

            def stacked_nomkldnn(k):
                with torch.backends.mkldnn.flags(enabled=False):
                    return conv(torch.cat(xs[:k]))

            def per_sample_gemm(k):
                c = xs[0].shape[1]
                h, w = xs[0].shape[2], xs[0].shape[3]
                xb = torch.cat(xs[:k])
                pad = torch.zeros(k, c, h + 2, w + 2)
                pad[:, :, 1:h + 1, 1:w + 1] = xb
                s = pad.stride()
                cols = pad.as_strided((k, c, 3, 3, h, w), (s[0], s[1], s[2], s[3], s[2], s[3])).contiguous()
                cols = cols.view(k, c * 9, h * w)
                o = conv.out_channels
                wt = conv.weight.reshape(o, c * 9)
                bias = conv.bias[:, None].expand(o, h * w)
                out = torch.empty(k, o, h * w)
                for j in range(k):
                    torch.addmm(bias, wt, cols[j], out=out[j])
                return out.view(k, o, h, w)

            def per_sample_gemm_fresh(k):
                c = xs[0].shape[1]
                h, w = xs[0].shape[2], xs[0].shape[3]
                xb = torch.cat(xs[:k])
                pad = torch.zeros(k, c, h + 2, w + 2)
                pad[:, :, 1:h + 1, 1:w + 1] = xb
                s = pad.stride()
                cols = pad.as_strided((k, c, 3, 3, h, w), (s[0], s[1], s[2], s[3], s[2], s[3])).contiguous()
                cols = cols.view(k, c * 9, h * w)
                o = conv.out_channels
                wt = conv.weight.reshape(o, c * 9)
                bias = conv.bias[:, None].expand(o, h * w)
                return torch.stack([torch.addmm(bias, wt, cols[j]) for j in range(k)]).view(k, o, h, w)

            def baddbmm(k):
                c = xs[0].shape[1]
                h, w = xs[0].shape[2], xs[0].shape[3]
                xb = torch.cat(xs[:k])
                pad = torch.zeros(k, c, h + 2, w + 2)
                pad[:, :, 1:h + 1, 1:w + 1] = xb
                s = pad.stride()
                cols = pad.as_strided((k, c, 3, 3, h, w), (s[0], s[1], s[2], s[3], s[2], s[3])).contiguous()
                cols = cols.view(k, c * 9, h * w)
                o = conv.out_channels
                wt = conv.weight.reshape(1, o, c * 9).expand(k, o, c * 9)
                bias = conv.bias.view(1, o, 1).expand(k, o, h * w)
                return torch.baddbmm(bias, wt, cols).view(k, o, h, w)

            def per_sample_module(k):
                return torch.cat([conv(xs[j]) for j in range(k)])

            cands = {"wide": wide, "stacked": stacked, "stacked_nomkldnn": stacked_nomkldnn,
                     "per_sample_gemm": per_sample_gemm, "per_sample_gemm_fresh": per_sample_gemm_fresh,
                     "baddbmm": baddbmm, "per_sample_module": per_sample_module}
            lrep = {"in_shape": list(xs[0].shape), "ref_ops": ref_ops, "stacked_ops": stack_ops, "cands": {}}
            for cn, fn in cands.items():
                ok = True
                bad = []
                try:
                    for k in ks:
                        got = fn(k)
                        for j in range(k):
                            if not torch.equal(got[j:j + 1], ref[j]):
                                ok = False
                                bad.append([k, j, float((got[j:j + 1] - ref[j]).abs().max())])
                                break
                    _, t = _timed(lambda: fn(ks[-1]))
                    lrep["cands"][cn] = {"exact": ok, "us_per_state": round(1e6 * t / ks[-1], 1),
                                         "first_mismatch": bad[:3]}
                except Exception as e:  # noqa: BLE001
                    lrep["cands"][cn] = {"error": repr(e)[:300]}
            rep["layers"][lname] = lrep
    # the module's own selftest as it stands
    fw2 = SE.ExactForward(agent)
    SE._CHECKS.clear()
    t = time.perf_counter()
    rep["selftest_as_is"] = fw2.selftest(22423, 512, 161)
    rep["selftest_s"] = round(time.perf_counter() - t, 2)
    return rep


# --- champion ---------------------------------------------------------------------------------------------------

def champion_probe(quick: bool):
    from tools.kevinz_bot import champion as C
    from pol_env.Tribes.py.batched.opponents import champion_fast as CF
    net = C.Network(C.load_params())
    c = int(net.p["stem"].shape[2])
    gdim = int(net.p["global.w"].shape[0]) - 2 * int(net.width)
    rep = {"width": int(net.width), "c": c, "gdim": gdim}
    rep["fast_trunk_ok"] = bool(C._fast_trunk_ok(net, np.zeros((1, 11, 11, c), np.float32),
                                                 np.zeros((1, gdim), np.float32)))
    rep["gemm_ok_as_is"] = bool(CF.gemm_ok(net, 11, 11, c))
    k2 = net.__dict__["_k2d"]
    rng = np.random.default_rng(99)
    nb = 34
    rep["convs"] = {}
    for name, cin in (("stem", c), ("blocks.0.0", int(net.width))):
        kern = k2[name]
        x = rng.standard_normal((nb, 11, 11, cin)).astype(np.float32)
        x[::3] = (rng.random((len(x[::3]), 11, 11, cin)) < 0.08).astype(np.float32)
        cols = np.zeros((nb, 11, 11, 9, cin), np.float32)
        for dy in range(3):
            oy = dy - 1
            y0, y1 = max(0, -oy), min(11, 11 - oy)
            for dx in range(3):
                ox = dx - 1
                x0, x1 = max(0, -ox), min(11, 11 - ox)
                cols[:, y0:y1, x0:x1, dy * 3 + dx] = x[:, y0 + oy:y1 + oy, x0 + ox:x1 + ox]
        cols4 = cols.reshape(nb, 11, 11, 9 * cin)
        with np.errstate(all="ignore"):
            ref = cols4 @ kern                         # the reference: stacked matmul, one GEMM per (state, row)
            flat = cols4.reshape(-1, 9 * cin)
            refflat = ref.reshape(-1, kern.shape[1])
            Ms = list(range(1, 64)) + [66, 77, 88, 99, 110, 121, 132, 176, 242, 363, 484, 968, 1936, nb * 121]
            match = []
            for M in Ms:
                got = flat[:M] @ kern
                match.append(bool(got.tobytes() == refflat[:M].tobytes()))
            # other layouts of the same products
            alt = {}
            kf = np.asfortranarray(kern)
            alt["big_fortranK"] = bool((flat @ kf).tobytes() == refflat.tobytes())
            alt["big_T"] = bool((np.ascontiguousarray((kern.T @ flat.T).T)).tobytes() == refflat.tobytes())
            alt["stack_rows22"] = bool((cols4.reshape(nb * 11 // 2, 22, 9 * cin) @ kern).reshape(-1, kern.shape[1])
                                       .tobytes() == refflat.tobytes()) if (nb * 11) % 2 == 0 else None
            alt["stack_state121"] = bool((cols4.reshape(nb, 121, 9 * cin) @ kern).reshape(-1, kern.shape[1])
                                         .tobytes() == refflat.tobytes())
            try:
                import torch
                tt = torch.from_numpy(flat) @ torch.from_numpy(kern)
                alt["torch_big"] = bool(tt.numpy().tobytes() == refflat.tobytes())
                t11 = torch.from_numpy(cols4) @ torch.from_numpy(kern)
                alt["torch_stacked"] = bool(t11.numpy().tobytes() == ref.tobytes())
            except Exception as e:  # noqa: BLE001
                alt["torch"] = repr(e)[:200]
            # timings per state
            _, t_ref = _timed(lambda: cols4 @ kern)
            _, t_big = _timed(lambda: flat @ kern)
            _, t_s121 = _timed(lambda: cols4.reshape(nb, 121, 9 * cin) @ kern)
        rep["convs"][name] = {"K": 9 * cin, "N": int(kern.shape[1]),
                              "exact_M": [M for M, ok in zip(Ms, match) if ok],
                              "inexact_M": [M for M, ok in zip(Ms, match) if not ok][:40], "alt": alt,
                              "us_per_state": {"ref_rows": round(1e6 * t_ref / nb, 1),
                                               "big": round(1e6 * t_big / nb, 1),
                                               "stack121": round(1e6 * t_s121 / nb, 1)}}
    b = rng.standard_normal((32, 11, 11, c)).astype(np.float32)
    with np.errstate(all="ignore"):
        _, t1 = _timed(lambda: C._trunk_fast(net, b))
        _, t2 = _timed(lambda: CF.trunk_gemm(net, b))
    rep["trunk_us_per_state"] = {"trunk_fast": round(1e6 * t1 / 32, 1), "trunk_gemm": round(1e6 * t2 / 32, 1)}
    return rep


def openblas_core() -> dict:
    """numpy's OpenBLAS core and threads (DYNAMIC_ARCH picks the kernels per CPU: Haswell, SkylakeX, ...)."""
    import ctypes
    import glob
    out = {}
    for lib in glob.glob(os.path.join(os.path.dirname(np.__file__), "..", "numpy.libs", "*openblas*")):
        try:
            L = ctypes.CDLL(lib)
        except OSError:
            continue
        for sym, key in (("scipy_openblas_get_corename64_", "core"), ("openblas_get_corename64_", "core"),
                         ("scipy_openblas_get_num_threads64_", "threads"), ("openblas_get_num_threads64_", "threads")):
            f = getattr(L, sym, None)
            if f is not None:
                f.restype = ctypes.c_int if key == "threads" else ctypes.c_char_p
                v = f()
                out[key] = v.decode() if isinstance(v, bytes) else v
    return out or {"core": "not OpenBLAS"}


def summary(bench: bool = False):
    """One line: what the two exact opponent paths decide on this machine."""
    import torch
    agent, name = _agent()
    from pol_env.Tribes.py.batched.opponents import snapshot_exact as SE
    fw = SE.ExactForward(agent)
    ok = fw.selftest(22423, 512, 161)
    rep = {"torch": torch.__version__, "numpy": np.__version__, "openblas": openblas_core(),
           "mkldnn": bool(torch.backends.mkldnn.is_available()), "snapshot_agent": name,
           "snapshot_selftest": ok, "snapshot_conv_modes": fw.conv_modes,
           # convs that run at batch-1 cost (still exact, but the stacked speedup is gone for them)
           "snapshot_batch1_cost_convs": [i for i, m in enumerate(fw.conv_modes or []) if m == "state_module"]}
    if rep["snapshot_batch1_cost_convs"]:
        print(f"[EXACT-SUMMARY] WARNING: convs {rep['snapshot_batch1_cost_convs']} chose state_module (batch-1 cost)"
              + (" including the stem" if 0 in rep["snapshot_batch1_cost_convs"] else ""))
    if os.environ.get("KEVINZ_CHAMPION_WEIGHTS"):
        from tools.kevinz_bot import champion as C
        from pol_env.Tribes.py.batched.opponents import champion_fast as CF
        net = C.Network(C.load_params())
        c = int(net.p["stem"].shape[2])
        gdim = int(net.p["global.w"].shape[0]) - 2 * int(net.width)
        rep["champion_fast_selftest"] = CF.selftest(net, 11, 11, c, gdim)
        rep["champion_gemm_ok"] = CF.gemm_ok(net, 11, 11, c)
    if bench:
        rep["bench_us_per_state"] = _bench(agent, fw)
    print("[EXACT-SUMMARY] " + json.dumps(rep, default=str))


def _bench(agent, fw, k=16, reps=5):
    """Per decision: the snapshot's batch-1 forward against the exact stacked forward on k states (legal widths
    as in league play: 20-200 valid rows of 512)."""
    import torch
    rng = np.random.default_rng(3)
    vecs = (rng.random((k, 22423)) < 0.04).astype(np.float32) * rng.random((k, 22423)).astype(np.float32)
    idss, valids, featss = [], [], []
    for j in range(k):
        cnt = int(rng.integers(20, 200))
        ids = np.zeros(512, np.int64)
        ids[:cnt] = np.sort(rng.choice(108821, size=cnt, replace=False))
        valid = np.zeros(512, bool)
        valid[:cnt] = True
        feats = np.zeros((512, 161), np.float32)
        feats[:cnt] = rng.random((cnt, 161)).astype(np.float32)
        feats[:cnt, 43:47] = rng.integers(0, 11, (cnt, 4)) / 10.0
        idss.append(ids)
        valids.append(valid)
        featss.append(feats)
    out = {}
    with torch.inference_mode():
        _, t1 = _timed(lambda: [fw.batch1(vecs[j], idss[j], valids[j], featss[j]) for j in range(k)], reps)
        _, t2 = _timed(lambda: fw.probs(vecs, idss, valids, featss), reps)
        _, t3 = _timed(lambda: fw.grid(torch.as_tensor(vecs[:, :agent.spatial_dim]).contiguous().view(
            k, agent.spatial_channels, 11, 11)), reps)
    out["snapshot_batch1"] = round(1e6 * t1 / k, 1)
    out["snapshot_stacked"] = round(1e6 * t2 / k, 1)
    out["snapshot_stacked_convs_only"] = round(1e6 * t3 / k, 1)
    if os.environ.get("KEVINZ_CHAMPION_WEIGHTS"):
        from tools.kevinz_bot import champion as C
        from pol_env.Tribes.py.batched.opponents import champion_fast as CF
        net = C.Network(C.load_params())
        c = int(net.p["stem"].shape[2])
        b = (rng.random((32, 11, 11, c)) < 0.08).astype(np.float32)
        gdim = int(net.p["global.w"].shape[0]) - 2 * int(net.width)
        C._fast_trunk_ok(net, b[:1], np.zeros((1, gdim), np.float32))
        with np.errstate(all="ignore"):
            _, ta = _timed(lambda: C._trunk_fast(net, b), reps)
            _, tb = _timed(lambda: CF.trunk_gemm(net, b), reps)
        out["champion_trunk_per_state_rows"] = round(1e6 * ta / 32, 1)
        out["champion_trunk_gemm_blocks"] = round(1e6 * tb / 32, 1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--states", type=int, default=24)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", choices=["snapshot", "champion", "env"], default=None)
    ap.add_argument("--summary", action="store_true", help="only the one-line decision summary")
    ap.add_argument("--bench", action="store_true", help="with --summary: per-state timings of both paths")
    ns = ap.parse_args(argv)
    if ns.summary:
        summary(ns.bench)
        return
    rep = {"env": env_report()}
    if ns.only in (None, "snapshot"):
        rep["snapshot"] = snapshot_probe(ns.states, ns.quick)
    if ns.only in (None, "champion") and os.environ.get("KEVINZ_CHAMPION_WEIGHTS"):
        rep["champion"] = champion_probe(ns.quick)
    print("[PROBE] " + json.dumps(rep, default=str))


if __name__ == "__main__":
    main()
