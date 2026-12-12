"""Exact batched arithmetic for the numpy champion (batched-pipeline plan M5h; tools/kevinz_bot/champion.py is
imported, never edited).

The champion's per-state code (`ChampionPolicy._act` on `Network.encode(board[None], glob[None])`) runs every
floating-point operation on one state at a time: the trunk's convolutions as stacked matmuls (one GEMM per
(state, board row)), then the pooled / global / critic matmuls on a [1, k] row, then three heads on 1-D vectors.
This module computes the same numbers for k states at once by keeping, for every BLAS call, the per-state core
shape and letting numpy's matmul loop over the states (a stacked matmul runs the same BLAS routine on the same
core shapes and strides for each stack item; numpy never fuses the stack into one bigger GEMM), and by applying
the elementwise ufuncs and last-axis reductions (`add.reduce` over a contiguous last axis: the same pairwise sum
per row as for a single row) to [k, ...] arrays:

- `encode_stacked`: the trunk batched (`champion._trunk_fast`, per state by construction, in chunks), then
  pooled / global / critic as [k, 1, d] @ [d, e] stacked matmuls (core [1, d] @ [d, e], exactly the batch-of-one
  call) instead of champion_slots.encode_pairsafe's Python loop over states;
- `heads_stacked`: family, source and target logits of every state as stacked matmuls with the per-state core
  shapes, the masked log-softmax on [k, m] rows, then each state's pick with its own policy (argmax, or its own rng
  for `:sample`, in the same order f, s, t: one rng per seat, so the order across states does not matter).

Everything here is checked bitwise against the per-state code, never assumed: `selftest(net)` (random inputs
and edge rows) runs once per network and shape and the module refuses (returns None, so callers take the
per-state path) when it fails; tools/batched/bench_opponents.py --check compares triples, logits and memories on
captured live states, and pol_env/Tribes/py/tests/test_batched_opponents_m5h.py runs the same on its own states.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

STATS = {"stacked_calls": 0, "stacked_states": 0, "selftest": None, "gemm_selftest": None, "gemm_states": 0}
CHUNK = 8   # states per trunk pass (the trunk is per state by construction; this only sets the buffer size)


def _C():
    from tools.kevinz_bot import champion as C
    return C


def _ln_rows(x):
    """champion._layer_norm on [..., d] rows (its own ufunc calls: mean = add.reduce / count, etc.)."""
    c = x - x.mean(axis=-1, keepdims=True)
    return c / np.sqrt(np.mean(c * c, axis=-1, keepdims=True) + 1e-5)


def trunk(net, x_in: np.ndarray, chunk: int = CHUNK) -> np.ndarray:
    """The champion's trunk for k states ([k, h, w, C] -> [k, h, w, width]): `trunk_gemm` when its selftest passed
    for this network and shape (and GEMM[0] is on), else champion._trunk_fast in chunks of `chunk` states."""
    C = _C()
    if GEMM[0] and gemm_ok(net, x_in.shape[1], x_in.shape[2], x_in.shape[3]):
        return trunk_gemm(net, x_in)
    if len(x_in) <= chunk:
        return C._trunk_fast(net, x_in)
    return np.concatenate([C._trunk_fast(net, x_in[i:i + chunk]) for i in range(0, len(x_in), chunk)])


# --- the trunk as one GEMM per conv over a fixed-size block of states -----------------------------------------------
#
# champion._conv3x3_fast multiplies the im2col matrix as a stacked matmul [b, h, w, 9c] @ [9c, K]: one GEMM of core
# shape [w, 9c] @ [9c, K] per (state, board row), 11 rows each. trunk_gemm multiplies the same im2col rows (same
# values, same K order) as ONE [CH*h*w, 9c] @ [9c, K] GEMM per block of CH states (CH in GEMM_BLOCKS; the last block
# is padded with zero states, never smaller than the selftested shapes). Each output element is still the dot
# product of one im2col row with one kernel column over the same K; whether the BLAS computes it with the same
# rounding for M = 11 and M = CH*h*w is a property of the library, so it is never assumed: `gemm_ok` runs the
# selftest below once per (network, shape, block size) and any differing bit keeps champion._trunk_fast. On the Mac
# (numpy 2.x on Accelerate) it holds and is 2-3x faster per conv (M = 11 GEMMs leave the matrix units idle).

GEMM = [str(__import__("os").environ.get("POLYVISION_BATCHED_CHAMPION_GEMM", "1")).strip().lower()
        not in ("0", "false", "no", "off")]
GEMM_BLOCKS = (1, 2, 4, 8, 16)
_GEMM_BUF: dict = {}


def _blocks(k: int):
    """(start, stop, block size) covering k states: blocks of 16, then the remainder padded up to a power of two."""
    out, a = [], 0
    big = GEMM_BLOCKS[-1]
    while k - a >= big:
        out.append((a, a + big, big))
        a += big
    if a < k:
        r = k - a
        out.append((a, k, next(b for b in GEMM_BLOCKS if b >= r)))
    return out


def _conv_gemm(x, kernel2d, ch: int):
    """_conv3x3 on [ch, h, w, c] (exactly ch states) as one [ch*h*w, 9c] @ [9c, K] GEMM."""
    b, h, w, c = x.shape
    buf = _GEMM_BUF.get((ch, h, w, c))
    if buf is None:
        buf = _GEMM_BUF[(ch, h, w, c)] = np.zeros((ch, h, w, 9, c), dtype=np.float32)
    for dy in range(3):
        oy = dy - 1
        y0, y1 = max(0, -oy), min(h, h - oy)
        for dx in range(3):
            ox = dx - 1
            x0, x1 = max(0, -ox), min(w, w - ox)
            buf[:, y0:y1, x0:x1, dy * 3 + dx] = x[:, y0 + oy:y1 + oy, x0 + ox:x1 + ox]
    return (buf.reshape(ch * h * w, 9 * c) @ kernel2d).reshape(ch, h, w, -1)


def _trunk_block(net, xb, ch: int):
    """champion._trunk_fast's ops on one block of exactly ch states."""
    C = _C()
    k2 = net.__dict__["_k2d"]
    t = np.empty((ch, xb.shape[1], xb.shape[2], net.width), dtype=np.float32)
    x = C._ln_silu_(_conv_gemm(xb, k2["stem"], ch), t)
    for k in range(2):
        hh = C._ln_silu_(_conv_gemm(x, k2[f"blocks.{k}.0"], ch), t)
        z = _conv_gemm(hh, k2[f"blocks.{k}.1"], ch)
        np.add(x, z, out=z)
        x = C._ln_silu_(z, t)
    return x


def trunk_gemm(net, x_in: np.ndarray) -> np.ndarray:
    """[k, h, w, C] -> [k, h, w, width] in blocks of GEMM_BLOCKS states (callers check gemm_ok first)."""
    x_in = np.asarray(x_in, dtype=np.float32)
    k, h, w, c = x_in.shape
    out = np.empty((k, h, w, net.width), dtype=np.float32)
    with np.errstate(all="ignore"):
        for a, b, ch in _blocks(k):
            xb = x_in[a:b]
            if b - a < ch:
                pad = np.zeros((ch, h, w, c), dtype=np.float32)
                pad[:b - a] = xb
                xb = pad
            out[a:b] = _trunk_block(net, xb, ch)[:b - a]
    STATS["gemm_states"] += k
    return out


_GEMM_SELFTEST: dict = {}


def gemm_ok(net, h: int, w: int, c: int) -> bool:
    """trunk_gemm equals champion._trunk_fast state by state, bit for bit, for every block size, on random
    (normal and sparse binary) states with duplicates and zero padding. Cached per (network, shape)."""
    key = (id(net.p), h, w, c)
    hit = _GEMM_SELFTEST.get(key)
    if hit is not None and hit[0] is net.p:
        return hit[1]
    C = _C()
    ok = True
    try:
        gdim = int(net.p["global.w"].shape[0]) - 2 * int(net.width)
        if not C._fast_trunk_ok(net, np.zeros((1, h, w, c), np.float32), np.zeros((1, gdim), np.float32)):
            raise ValueError("the champion's fast trunk does not apply")
        rng = np.random.default_rng(777 + h)
        n = 2 * GEMM_BLOCKS[-1] + 7
        x = rng.standard_normal((n, h, w, c)).astype(np.float32)
        x[::3] = (rng.random((len(x[::3]), h, w, c)) < 0.08).astype(np.float32)
        x[5] = x[1]
        with np.errstate(all="ignore"):
            ref = np.concatenate([C._trunk_fast(net, x[i:i + 1]) for i in range(n)])
            for kk in sorted({1, 2, 3, 4, 5, 8, 9, 16, 17, n}):
                got = trunk_gemm(net, x[:kk])
                if got.tobytes() != ref[:kk].tobytes():
                    ok = False
                    break
    except Exception:
        ok = False
    STATS["gemm_states"] = 0
    _GEMM_SELFTEST[key] = (net.p, bool(ok))
    STATS["gemm_selftest"] = bool(ok)
    return bool(ok)


def encode_stacked(net, boards: np.ndarray, globs: np.ndarray, chunk: int = CHUNK):
    """Network.encode(board[None], glob[None]) for each state: (tiles [k, n, width], g [k, width], value [k]).
    Callers check `fast_ok(net, boards, globs)` first (else use the per-state encode)."""
    C = _C()
    p = net.p
    x_in = np.asarray(boards, dtype=np.float32)
    bsz = x_in.shape[0]
    with np.errstate(all="ignore"):
        tiles = trunk(net, x_in, chunk).reshape(bsz, -1, net.width)
        glob32 = np.asarray(globs).astype(np.float32)
        # [k, 1, d]: each state's pooled row as the [1, d] matrix the batch-of-one encode multiplies
        pooled = np.concatenate((tiles.mean(1), tiles.max(1), glob32), axis=-1)[:, None, :]
        g = C._silu(_ln_rows(pooled @ p["global.w"] + p["global.b"]) * p["norm.scale"] + p["norm.bias"])
        critic = C._silu(_ln_rows(pooled @ p["critic_hidden.w"] + p["critic_hidden.b"]))
        value = (critic @ p["value.w"] + p["value.b"])[:, 0, 0]
    return tiles, g[:, 0, :], value


def fast_ok(net, boards, globs) -> bool:
    """The champion's fast trunk applies (its own gate) and this module's selftest passed for the network."""
    C = _C()
    if not C._FAST[0]:
        return False
    b = np.asarray(boards)
    if not C._fast_trunk_ok(net, b[:1], np.asarray(globs)[:1]):
        return False
    return selftest(net, b.shape[1], b.shape[2], b.shape[3], np.asarray(globs).shape[1])


def _masked_log_softmax(logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """champion.log_softmax_masked on [k, m] rows."""
    x = np.where(mask, logits.astype(np.float64), -np.inf)
    m = x.max(axis=-1, keepdims=True)
    return x - (m + np.log(np.exp(x - m).sum(axis=-1, keepdims=True)))


def _pick_rows(policies: Sequence, lp: np.ndarray) -> List[int]:
    """ChampionPolicy._pick per row with each state's own policy (argmax, or its rng's choice for :sample)."""
    out = []
    for pol, row in zip(policies, lp):
        if pol.sample:
            p = np.exp(row - row.max())
            p /= p.sum()
            out.append(int(pol.rng.choice(len(p), p=p)))
        else:
            out.append(int(np.argmax(row)))
    return out


def family_logits(net, g: np.ndarray) -> np.ndarray:
    p = net.p
    with np.errstate(all="ignore"):
        return (g[:, None, :] @ p["family.w"])[:, 0, :] + p["family.b"]


def source_logits(net, tiles: np.ndarray, fam: np.ndarray) -> np.ndarray:
    p = net.p
    w = np.ascontiguousarray(p["source.w"].T[fam])[:, :, None]       # [k, width, 1]: each state's column
    with np.errstate(all="ignore"):
        return (tiles @ w)[:, :, 0] + p["source.b"][fam][:, None]


def target_logits(net, tiles: np.ndarray, g: np.ndarray, fam: np.ndarray, src: np.ndarray) -> np.ndarray:
    C = _C()
    p = net.p
    k, n, width = tiles.shape
    rows = max(n, C.PARAMETER_TARGETS)
    with np.errstate(all="ignore"):
        q_in = np.concatenate((tiles[np.arange(k), src], g), axis=-1)[:, None, :]   # [k, 1, 2 width]
        pre = (q_in @ p["query.w"])[:, 0, :] + p["query.b"] + p["family_embedding"][fam]
        query = _ln_rows(pre)
        keys = np.zeros((k, rows, width), dtype=np.float32)
        tile_fam = fam < 2
        keys[tile_fam, :n] = tiles[tile_fam]
        for j in np.flatnonzero(~tile_fam):
            keys[j, :C.PARAMETER_TARGETS] = p["parameter_embedding"][fam[j]][:C.PARAMETER_TARGETS]
        return (keys @ query[:, :, None])[:, :, 0] / np.sqrt(np.float32(width))


def heads_stacked(policies: Sequence, net, tiles: np.ndarray, g: np.ndarray, cats: Sequence, size: int
                  ) -> List[Tuple[int, int, int]]:
    """champion_slots.heads for k states at once (one policy per state)."""
    n = size * size
    k = len(cats)
    with np.errstate(all="ignore"):
        fm = np.stack([c.family_mask() for c in cats])
        f = np.asarray(_pick_rows(policies, _masked_log_softmax(family_logits(net, g), fm)), dtype=np.int64)
        sm = np.stack([cats[j].source_mask(int(f[j]), n) for j in range(k)])
        s = np.asarray(_pick_rows(policies, _masked_log_softmax(source_logits(net, tiles, f), sm)), dtype=np.int64)
        tm = np.stack([cats[j].target_mask(int(f[j]), int(s[j]), n) for j in range(k)])
        t = _pick_rows(policies, _masked_log_softmax(target_logits(net, tiles, g, f, s), tm))
    return [(int(f[j]), int(s[j]), int(t[j])) for j in range(k)]


def act_stacked(policies: Sequence, boards, globs, cats, size: int) -> Optional[List[Tuple[int, int, int]]]:
    """Triples for prepared states, bitwise those of each policy's own `act`; None when the fast trunk or this
    module's selftest does not apply (the caller then runs the per-state path)."""
    if not len(boards):
        return []
    net = policies[0].net
    B, G = np.stack(boards), np.stack(globs)
    if not fast_ok(net, B, G):
        return None
    STATS["stacked_calls"] += 1
    STATS["stacked_states"] += len(boards)
    tiles, g, _ = encode_stacked(net, B, G)
    return heads_stacked(policies, net, tiles, g, cats, size)


# --- the selftest: this module against the champion's per-state code on random inputs -----------------------------

_SELFTEST: dict = {}


def selftest(net, h: int, w: int, c: int, gdim: int, k: int = 13) -> bool:
    """Bitwise: encode_stacked vs Network.encode(board[None], glob[None]) per state, and every head's logits vs
    the per-state Network.*_logits, for k random states (including duplicates, every family, source 0 and the
    last tile). Cached per (network, shape)."""
    key = (id(net.p), h, w, c, gdim)
    hit = _SELFTEST.get(key)
    if hit is not None and hit[0] is net.p:
        return hit[1]
    C = _C()
    rng = np.random.default_rng(12345)
    board = (rng.random((k, h, w, c)) < 0.05).astype(np.float32) * rng.standard_normal((k, h, w, c)).astype(np.float32)
    glob = rng.standard_normal((k, gdim)).astype(np.float32)
    board[3], glob[3] = board[1], glob[1]
    ok = True
    try:
        with np.errstate(all="ignore"):
            if not C._fast_trunk_ok(net, board[:1], glob[:1]):   # also builds the network's fast-trunk kernels
                raise ValueError("the champion's fast trunk does not apply")
            tiles, g, value = encode_stacked(net, board, glob)
            n = h * w
            fam = np.arange(k) % C.FAMILIES
            src = np.array([0, n - 1] + [int(x) for x in rng.integers(0, n, k - 2)])
            fl, sl, tl = family_logits(net, g), source_logits(net, tiles, fam), target_logits(net, tiles, g, fam, src)
            for j in range(k):
                t1, g1, v1 = net.encode(board[j:j + 1], glob[j:j + 1])
                ok &= (t1[0].tobytes() == tiles[j].tobytes() and g1[0].tobytes() == g[j].tobytes()
                       and v1.tobytes() == value[j:j + 1].tobytes())
                ok &= net.family_logits(g1[0]).tobytes() == fl[j].tobytes()
                ok &= net.source_logits(t1[0], int(fam[j])).tobytes() == sl[j].tobytes()
                ok &= net.target_logits(t1[0], g1[0], int(fam[j]), int(src[j])).tobytes() == tl[j].tobytes()
                if not ok:
                    break
            x = rng.standard_normal((k, C.FAMILIES)).astype(np.float32)
            mask = rng.random((k, C.FAMILIES)) < 0.4
            mask[:, 0] = True
            lp = _masked_log_softmax(x, mask)
            for j in range(k):
                ok &= C.log_softmax_masked(x[j], mask[j]).tobytes() == lp[j].tobytes()
    except Exception:
        ok = False
    _SELFTEST[key] = (net.p, bool(ok))
    STATS["selftest"] = bool(ok)
    return bool(ok)
