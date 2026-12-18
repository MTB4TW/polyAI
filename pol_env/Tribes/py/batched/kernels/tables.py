"""Precomputed board tables for the batched kernels (batched-pipeline plan, M5d).

All tables are indexed by **engine tile** (`y*11 + x`, the order of `TickArrays.tiles`), are built once at import,
and are read-only. The module constants are the 11x11 tables; `for_side(n)` gives the same tables for an n x n board
(veckernel, cached; `for_side(11)` holds the very arrays below):

- `TILE_X`, `TILE_Y`   int64[121]: the obs coordinates of an engine tile (`arena_bot.Planes.xy`: x = t % 11,
  y = t // 11).
- `CHEB`               int64[121,121]: Chebyshev distance max(|dx|, |dy|) between two tiles.
- `MANH`               int64[121,121]: Manhattan distance |dx| + |dy| (`MANH16`: the same as int16).
- `BOX1`, `BOX2`       float32[121,121]: 1 where CHEB <= 1 (3x3 window) / CHEB <= 2 (5x5 window), else 0. A row of
  `mask @ BOX1` is the number of set tiles in the 3x3 window around each tile, clipped at the board edge: exactly
  `TribesGymWrapper._window_counts_r1_r2` (its zero-padded separable sums). The products are float32 sums of at
  most 25 ones, so they are exact integers whatever the summation order. `BOX12` is both side by side.
- `MANH_PAD`           int16[122,122]: MANH plus a padding tile 121 at distance 1000 from every tile (for masked
  minimums over padded tile lists).

Nothing here depends on the game rules.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from pol_env.Tribes.py.batched import spec

_CACHE = {}


def for_side(side: int) -> SimpleNamespace:
    """The tables of one board side (veckernel: any side the engine plays), built once and cached. `for_side(11)`
    holds the module constants below (the same arrays)."""
    side = int(side)
    hit = _CACHE.get(side)
    if hit is not None:
        return hit
    nt = side * side
    t = np.arange(nt, dtype=np.int64)
    tile_x = t % side
    tile_y = t // side
    dx = np.abs(tile_x[:, None] - tile_x[None, :])
    dy = np.abs(tile_y[:, None] - tile_y[None, :])
    cheb = np.maximum(dx, dy)
    manh = dx + dy
    manh16 = manh.astype(np.int16)   # the same distances, for cheap masked minimums (FAR16: larger than any)
    manh_pad = np.full((nt + 1, nt + 1), FAR16, np.int16)   # MANH16 plus a pad tile NT, FAR16 from every tile
    manh_pad[:nt, :nt] = manh16
    box1 = (cheb <= 1).astype(np.float32)
    box2 = (cheb <= 2).astype(np.float32)
    box12 = np.concatenate([box1, box2], axis=1)            # both windows in one product: [g,NT] @ [NT,2NT]
    # obs order (x-major, cell x*side+y) of engine tiles: OBS_ORDER[k] is the engine tile of the k-th cell
    obs_order = np.asarray(spec.Spec(side).transpose, dtype=np.int64)
    ns = SimpleNamespace(SIZE=side, NT=nt, TILE_X=tile_x, TILE_Y=tile_y, CHEB=cheb, MANH=manh, MANH16=manh16,
                         MANH_PAD=manh_pad, BOX1=box1, BOX2=box2, BOX12=box12, OBS_ORDER=obs_order)
    for a in (tile_x, tile_y, cheb, manh, manh16, manh_pad, box1, box2, box12):
        a.setflags(write=False)
    _CACHE[side] = ns
    return ns


FAR16 = np.int16(1000)
_T11 = for_side(spec.BOARD)
SIZE = _T11.SIZE
NT = _T11.NT
TILE_X, TILE_Y, CHEB, MANH, MANH16 = _T11.TILE_X, _T11.TILE_Y, _T11.CHEB, _T11.MANH, _T11.MANH16
MANH_PAD, BOX1, BOX2, BOX12, OBS_ORDER = _T11.MANH_PAD, _T11.BOX1, _T11.BOX2, _T11.BOX12, _T11.OBS_ORDER


def window_counts(mask: np.ndarray, box: np.ndarray) -> np.ndarray:
    """int64[g,121]: per tile, the number of set tiles of `mask` (bool/int [g,121], engine order) in the window
    `box` (BOX1 or BOX2). Exact: float32 sums of at most 25 ones."""
    m = np.asarray(mask, dtype=np.float32)
    with np.errstate(all="ignore"):   # BLAS may raise spurious FP flags on 0/1 operands (see m5e-pbx-actions.md)
        return (m @ box).astype(np.int64)
