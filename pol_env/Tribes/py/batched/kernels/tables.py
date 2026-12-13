"""Precomputed board tables for the batched kernels (batched-pipeline plan, M5d).

All tables are indexed by **engine tile** (`y*11 + x`, the order of `TickArrays.tiles`), are built once at import,
and are read-only:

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

import numpy as np

from pol_env.Tribes.py.batched import spec

SIZE = spec.BOARD
NT = spec.NT

_t = np.arange(NT, dtype=np.int64)
TILE_X = _t % SIZE
TILE_Y = _t // SIZE
_dx = np.abs(TILE_X[:, None] - TILE_X[None, :])
_dy = np.abs(TILE_Y[:, None] - TILE_Y[None, :])
CHEB = np.maximum(_dx, _dy)
MANH = _dx + _dy
MANH16 = MANH.astype(np.int16)   # the same distances, for cheap masked minimums (FAR16: larger than any)
FAR16 = np.int16(1000)
MANH_PAD = np.full((NT + 1, NT + 1), FAR16, np.int16)   # MANH16 plus a pad tile NT, FAR16 from every tile
MANH_PAD[:NT, :NT] = MANH16
BOX1 = (CHEB <= 1).astype(np.float32)
BOX2 = (CHEB <= 2).astype(np.float32)
BOX12 = np.concatenate([BOX1, BOX2], axis=1)            # both windows in one product: [g,121] @ [121,242]
# obs order (x-major, cell x*11+y) of engine tiles: OBS_ORDER[k] is the engine tile of the k-th cell
OBS_ORDER = np.asarray(spec.TRANSPOSE, dtype=np.int64)

for _a in (TILE_X, TILE_Y, CHEB, MANH, MANH16, MANH_PAD, BOX1, BOX2, BOX12, OBS_ORDER):
    _a.setflags(write=False)
del _a, _t, _dx, _dy


def window_counts(mask: np.ndarray, box: np.ndarray) -> np.ndarray:
    """int64[g,121]: per tile, the number of set tiles of `mask` (bool/int [g,121], engine order) in the window
    `box` (BOX1 or BOX2). Exact: float32 sums of at most 25 ones."""
    m = np.asarray(mask, dtype=np.float32)
    with np.errstate(all="ignore"):   # BLAS may raise spurious FP flags on 0/1 operands (see m5e-pbx-actions.md)
        return (m @ box).astype(np.int64)
