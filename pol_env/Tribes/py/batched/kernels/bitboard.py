"""128-bit bitboards for the 11x11 board as numpy uint64[..., 2] lanes (batched-pipeline plan, milestone M5f).
Any other board side: `boards(n)` (veckernel), the same functions on ceil(n*n/64) lanes.

Bit t = y * 11 + x (the engine's tile order) of a 128-bit integer, lane 0 holding bits 0-63 and lane 1 bits
64-127. Only bits 0-120 are on the board. There is no guard column (11 * 12 = 132 bits would not fit in two lanes),
so horizontal shifts are masked by column instead. The result of every operation is the same set of tiles as the
legacy Python-int bitboards of `polybots_extra/threat.py` (bit y * 12 + x, a guard column at x = 11), which is what
`tests/test_batched_pbx_threat.py` checks per unit.

All functions take and return uint64 arrays whose last axis has length 2, broadcasting over the leading axes. Board
operations never produce a bit outside the board when their inputs have none.
"""

from __future__ import annotations

import numpy as np

SIZE = 11
NT = SIZE * SIZE
LANES = 2
U64 = np.uint64


def _from_tiles(tiles) -> np.ndarray:
    a = np.zeros(LANES, np.uint64)
    for t in tiles:
        a[t >> 6] |= U64(1) << U64(t & 63)
    return a


BOARD = _from_tiles(range(NT))
NOT_X0 = _from_tiles(t for t in range(NT) if t % SIZE != 0)            # destination mask of a +x shift
NOT_XL = _from_tiles(t for t in range(NT) if t % SIZE != SIZE - 1)     # destination mask of a -x shift
ZERO = np.zeros(LANES, np.uint64)


def zeros(shape=()) -> np.ndarray:
    return np.zeros(tuple(np.atleast_1d(shape).tolist()) + (LANES,), np.uint64) if shape != () else ZERO.copy()


def from_bool(mask: np.ndarray) -> np.ndarray:
    """bool[..., 121] (tile y*11+x) -> uint64[..., 2]."""
    mask = np.asarray(mask, bool)
    lead = mask.shape[:-1]
    pad = np.zeros(lead + (LANES * 64,), bool)
    pad[..., :NT] = mask
    packed = np.packbits(pad, axis=-1, bitorder="little")              # uint8[..., 16]
    return np.ascontiguousarray(packed).view("<u8").astype(np.uint64, copy=False).reshape(lead + (LANES,))


def to_bool(bb: np.ndarray) -> np.ndarray:
    """uint64[..., 2] -> bool[..., 121]."""
    bb = np.ascontiguousarray(np.asarray(bb, np.uint64).astype("<u8", copy=False))
    lead = bb.shape[:-1]
    bits = np.unpackbits(bb.view(np.uint8).reshape(lead + (LANES * 8,)), axis=-1, bitorder="little")
    return bits[..., :NT].astype(bool)


def shl(a: np.ndarray, k: int) -> np.ndarray:
    """a << k (0 < k < 64), across lanes; bits shifted past bit 127 are dropped."""
    k64, r64 = U64(k), U64(64 - k)
    out = np.empty_like(a)
    out[..., 0] = a[..., 0] << k64
    out[..., 1] = (a[..., 1] << k64) | (a[..., 0] >> r64)
    return out


def shr(a: np.ndarray, k: int) -> np.ndarray:
    """a >> k (0 < k < 64), across lanes."""
    k64, r64 = U64(k), U64(64 - k)
    out = np.empty_like(a)
    out[..., 0] = (a[..., 0] >> k64) | (a[..., 1] << r64)
    out[..., 1] = a[..., 1] >> k64
    return out


def dil(a: np.ndarray) -> np.ndarray:
    """Chebyshev-1 dilation on the board (the legacy Geometry.dil)."""
    b = a | (shl(a, 1) & NOT_X0) | (shr(a, 1) & NOT_XL)
    return b | ((shl(b, SIZE) | shr(b, SIZE)) & BOARD)


def dil_n(a: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Dilate each board n times (n broadcast against a's leading axes, values >= 0)."""
    n = np.asarray(n)
    out = a.copy()
    top = int(n.max()) if n.size else 0
    for k in range(top):
        grow = (n > k)[..., None]
        out = np.where(grow, dil(out), out)
    return out


def any_(a: np.ndarray) -> np.ndarray:
    """bool[...]: the board is not empty."""
    return (a[..., 0] | a[..., 1]) != 0


def popcount(a: np.ndarray) -> np.ndarray:
    """int64[...]: number of set bits."""
    return np.bitwise_count(a).sum(axis=-1, dtype=np.int64)


def andnot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a & ~b."""
    return a & ~b


def where(cond: np.ndarray, a, b) -> np.ndarray:
    """Per-board select: cond bool[...] broadcast over the lane axis."""
    return np.where(np.asarray(cond)[..., None], a, b)


def single(tiles: np.ndarray) -> np.ndarray:
    """uint64[..., 2] with only bit `tiles` set (tiles int[...] in [0, 121))."""
    t = np.asarray(tiles, np.int64)
    out = np.zeros(t.shape + (LANES,), np.uint64)
    lane = t >> 6
    bit = U64(1) << (t & 63).astype(np.uint64)
    out[..., 0] = np.where(lane == 0, bit, U64(0))
    out[..., 1] = np.where(lane == 1, bit, U64(0))
    return out


def counts(boards: np.ndarray, valid: np.ndarray = None) -> np.ndarray:
    """Per-tile count of set bits over the board axis: uint64[..., K, 2] -> int32[..., 121] (`valid` bool[..., K]
    masks boards out)."""
    b = to_bool(boards)
    if valid is not None:
        b &= np.asarray(valid, bool)[..., None]
    return b.sum(axis=-2, dtype=np.int32)


def chebyshev_field(mask: np.ndarray, cap: int = SIZE) -> np.ndarray:
    """int32[..., 121]: the number of dilations of `mask` until each tile is covered (Chebyshev distance to the
    nearest set tile), capped at `cap` (also where the mask is empty)."""
    dist = np.full(mask.shape[:-1] + (NT,), cap, np.int32)
    grown = mask.copy()
    full = np.broadcast_to(BOARD, grown.shape)
    for r in range(cap):
        cov = to_bool(grown)
        dist[cov & (dist == cap)] = r
        if np.array_equal(grown, full) or not any_(grown).any():
            break
        grown = dil(grown)
    return dist


# --- any board side (veckernel) ------------------------------------------------------------------------------------

class Boards:
    """The functions above for an n x n board (bit t = y * n + x, LANES = ceil(n * n / 64) uint64 lanes, no guard
    column: horizontal shifts are masked by column, vertical ones by the board), as methods with the same names and
    the same results as the legacy Python-int bitboards of polybots_extra/threat.py on that board. `boards(11)` is
    this module itself (its two-lane functions, unchanged); `boards(n)` for any other side is a Boards. Shifts by n
    need n < 64 (the engine's sides are 8 and 11 to 30)."""

    def __init__(self, side: int):
        side = int(side)
        if not 1 <= side < 64:
            raise ValueError(f"bitboard: a {side}x{side} board (vertical shifts need side < 64)")
        self.SIZE = side
        self.NT = nt = side * side
        self.LANES = lanes = (nt + 63) // 64
        self.BOARD = self._from_tiles(range(nt))
        self.NOT_X0 = self._from_tiles(t for t in range(nt) if t % side != 0)
        self.NOT_XL = self._from_tiles(t for t in range(nt) if t % side != side - 1)
        self.ZERO = np.zeros(lanes, np.uint64)

    def _from_tiles(self, tiles) -> np.ndarray:
        a = np.zeros(self.LANES, np.uint64)
        for t in tiles:
            a[t >> 6] |= U64(1) << U64(t & 63)
        return a

    def zeros(self, shape=()) -> np.ndarray:
        if shape == ():
            return self.ZERO.copy()
        return np.zeros(tuple(np.atleast_1d(shape).tolist()) + (self.LANES,), np.uint64)

    def from_bool(self, mask: np.ndarray) -> np.ndarray:
        mask = np.asarray(mask, bool)
        lead = mask.shape[:-1]
        pad = np.zeros(lead + (self.LANES * 64,), bool)
        pad[..., :self.NT] = mask
        packed = np.packbits(pad, axis=-1, bitorder="little")
        return np.ascontiguousarray(packed).view("<u8").astype(np.uint64, copy=False).reshape(lead + (self.LANES,))

    def to_bool(self, bb: np.ndarray) -> np.ndarray:
        bb = np.ascontiguousarray(np.asarray(bb, np.uint64).astype("<u8", copy=False))
        lead = bb.shape[:-1]
        bits = np.unpackbits(bb.view(np.uint8).reshape(lead + (self.LANES * 8,)), axis=-1, bitorder="little")
        return bits[..., :self.NT].astype(bool)

    def shl(self, a: np.ndarray, k: int) -> np.ndarray:
        """a << k (0 < k < 64) across lanes; bits shifted past the last lane are dropped."""
        k64, r64 = U64(k), U64(64 - k)
        out = np.empty_like(a)
        out[..., 0] = a[..., 0] << k64
        for i in range(1, self.LANES):
            out[..., i] = (a[..., i] << k64) | (a[..., i - 1] >> r64)
        return out

    def shr(self, a: np.ndarray, k: int) -> np.ndarray:
        """a >> k (0 < k < 64) across lanes."""
        k64, r64 = U64(k), U64(64 - k)
        out = np.empty_like(a)
        last = self.LANES - 1
        for i in range(last):
            out[..., i] = (a[..., i] >> k64) | (a[..., i + 1] << r64)
        out[..., last] = a[..., last] >> k64
        return out

    def dil(self, a: np.ndarray) -> np.ndarray:
        b = a | (self.shl(a, 1) & self.NOT_X0) | (self.shr(a, 1) & self.NOT_XL)
        return b | ((self.shl(b, self.SIZE) | self.shr(b, self.SIZE)) & self.BOARD)

    def dil_n(self, a: np.ndarray, n: np.ndarray) -> np.ndarray:
        n = np.asarray(n)
        out = a.copy()
        top = int(n.max()) if n.size else 0
        for k in range(top):
            grow = (n > k)[..., None]
            out = np.where(grow, self.dil(out), out)
        return out

    @staticmethod
    def any_(a: np.ndarray) -> np.ndarray:
        return np.bitwise_or.reduce(a, axis=-1) != 0

    popcount = staticmethod(popcount)
    andnot = staticmethod(andnot)
    where = staticmethod(where)

    def single(self, tiles: np.ndarray) -> np.ndarray:
        t = np.asarray(tiles, np.int64)
        out = np.zeros(t.shape + (self.LANES,), np.uint64)
        lane = t >> 6
        bit = U64(1) << (t & 63).astype(np.uint64)
        for i in range(self.LANES):
            out[..., i] = np.where(lane == i, bit, U64(0))
        return out

    def counts(self, boards: np.ndarray, valid: np.ndarray = None) -> np.ndarray:
        b = self.to_bool(boards)
        if valid is not None:
            b &= np.asarray(valid, bool)[..., None]
        return b.sum(axis=-2, dtype=np.int32)

    def chebyshev_field(self, mask: np.ndarray, cap: int = None) -> np.ndarray:
        cap = self.SIZE if cap is None else int(cap)
        dist = np.full(mask.shape[:-1] + (self.NT,), cap, np.int32)
        grown = mask.copy()
        full = np.broadcast_to(self.BOARD, grown.shape)
        for r in range(cap):
            cov = self.to_bool(grown)
            dist[cov & (dist == cap)] = r
            if np.array_equal(grown, full) or not self.any_(grown).any():
                break
            grown = self.dil(grown)
        return dist


_BOARDS = {}


def boards(side: int):
    """The bitboard functions of an n x n board: this module at 11 (unchanged), a cached Boards otherwise."""
    side = int(side)
    if side == SIZE:
        import sys
        return sys.modules[__name__]
    hit = _BOARDS.get(side)
    if hit is None:
        hit = _BOARDS[side] = Boards(side)
    return hit
