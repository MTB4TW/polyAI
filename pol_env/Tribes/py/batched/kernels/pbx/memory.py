"""`pbx.memory` vec kernel (plan M5g): polybots_extra/memory.py for many slots at once, on a memory bank.

The state update (`memory._update`: ghosts, the within-turn and turn-boundary diffs, the counters and the
(turn, version)-keyed cache) is `MemoryBank.observe` (memory_bank.py), run once per observation point. This kernel
observes its slots (a no-op for slots already observed this tick) and then reads the bank:

- planes: the twelve cached planes, the ghost plane (max over ghosts of 0.5^age on the unexplored tiles of each
  ghost's box) and own damage taken (`since.own_damage * own`);
- scalars: the cached ones plus ghost count, damaged count and damage sum, decisions this turn, clipped to [-1, 2];
- legal: destination / target lookups through the arena move each row stands for (memory._legal_tiles, here from
  the engine rows of the tick's LegalCSR).

Rows without memory (bank role -1) are all zero, as the legacy no-memory path. The damage sum is a float32 sum whose
order follows the legacy array's memory layout: slots with three or more damaged units use the legacy expression on
arrays of the same layouts (memory_bank.py notes).
"""

from __future__ import annotations

import numpy as np

from pol_env.Tribes.py.batched.kernels.pbx import m5e_common as C
from pol_env.Tribes.py.batched.kernels.pbx import memory_bank as MB
from pol_env.Tribes.py.polybots_extra import memory as M

GROUP = "memory"
N, SIZE = C.N, C.SIZE
_P, _S, _L = M._P, M._S, M._L
_NP, _NS, _NL = len(M.PLANES), len(M.SCALARS), len(M.LEGAL)
_CACHED_IDX = np.array(M._CACHED_IDX, np.int64)
_LEGAL_PLANES = np.array(M._LEGAL_PLANES, np.int64)
_LEGAL_COLS = np.array(M._LEGAL_COLS, np.int64)
_XY_OF_ENGINE = np.argsort(MB.XY_TO_ENGINE)       # engine tile -> xy flat
COVER = {"slots": 0, "memory": 0, "ghost_rows": 0, "damaged": 0, "damage_sum_legacy": 0, "former": 0, "rows": 0}


def _near(ghost: np.ndarray) -> np.ndarray:
    """max over the 3x3 neighbourhood (zero padded) of [n, N] xy planes."""
    n, N = ghost.shape[0], ghost.shape[1]
    SIZE = C.spec.side_of(N)
    p = np.zeros((n, SIZE + 2, SIZE + 2), np.float32)
    p[:, 1:-1, 1:-1] = ghost.reshape(n, SIZE, SIZE)
    out = ghost.reshape(n, SIZE, SIZE).copy()
    for dx in (0, 1, 2):
        for dy in (0, 1, 2):
            np.maximum(out, p[:, dx:dx + SIZE, dy:dy + SIZE], out=out)
    return out.reshape(n, N)


def compute_batch(inp: C.PbxInputs):
    g = inp.g
    N, SIZE = inp.N, inp.side           # the board side (veckernel); 121 / 11 on the coach board
    planes = np.zeros((g, _NP, N), np.float32)
    scalars = np.zeros((g, _NS), np.float32)
    lg = np.zeros((inp.R, _NL), np.float32)
    ok = inp.ok.copy()
    bank = inp.bank
    if bank is None:
        return planes.reshape(g, _NP, SIZE, SIZE), scalars, lg, ok
    bank.observe_inputs(inp, inp.bank_role, inp.bank_slot, inp.tick, (GROUP,))
    m = np.flatnonzero((inp.bank_role >= 0) & ok & bank.m_has[np.maximum(inp.bank_role, 0), inp.bank_slot])
    n = len(m)
    COVER["slots"] += g
    COVER["memory"] += n
    if n:
        rr, ss = inp.bank_role[m], inp.bank_slot[m]
        t = bank.m_turn[rr, ss]
        explored = bank.p["explored"][rr, ss]
        own = bank.p["own"][rr, ss]
        block = bank.m_block[rr, ss]
        sc = bank.m_sc[rr, ss].copy()
        pl = np.zeros((n, _NP, N), np.float32)
        pl[:, _CACHED_IDX] = block

        # ghost plane
        gn = bank.m_ghost_n[rr, ss].astype(np.int64)
        ghost = np.zeros((n, N), np.float32)
        top = int(gn.max())
        if top:
            gh = bank.m_ghosts[rr, ss].astype(np.int64)
            unexplored = ~explored
            for j in range(top):
                act = j < gn
                x, y, mv, t0 = gh[:, j, 0], gh[:, j, 1], gh[:, j, 2], gh[:, j, 3]
                age = t - t0
                r = np.minimum(M.GHOST_MAX_RADIUS, mv * (age + 1))
                box = MB.geom(SIZE).BOX[np.clip(x * SIZE + y, 0, N - 1), np.clip(r, 0, M.GHOST_MAX_RADIUS)]
                val = np.power(M.SEEN_DECAY, age.astype(np.float64)).astype(np.float32)
                np.maximum(ghost, np.where(box & unexplored & act[:, None], val[:, None], np.float32(0.0)),
                           out=ghost)
            COVER["ghost_rows"] += int((gn > 0).sum())
        ghost_any = ghost.any(axis=1)
        pl[:, _P["enemy_ghost"]] = ghost

        # own damage taken (the legacy damage-sum order where it can matter)
        dmg = bank.m_dmg[rr, ss]
        damage = dmg * own
        pl[:, _P["own_damage_taken"]] = damage
        damaged = np.count_nonzero(damage, axis=1)
        dsum = np.add.reduce(damage.astype(np.float64), axis=1).astype(np.float32)   # exact for <= 2 terms
        for q in np.flatnonzero(damaged >= 3).tolist():
            d2 = dmg[q].reshape(SIZE, SIZE)
            d2 = d2.copy() if bank.m_dmg_c[rr[q], ss[q]] else np.asfortranarray(d2)
            o2 = np.asfortranarray(own[q].reshape(SIZE, SIZE))
            dsum[q] = (d2 * o2).sum()
            COVER["damage_sum_legacy"] += 1
        COVER["damaged"] += int((damaged > 0).sum())
        sc[:, _S["ghost_count"]] = gn / 5.0
        sc[:, _S["own_damaged_count"]] = damaged / 5.0
        sc[:, _S["own_damage_sum"]] = np.where(damaged > 0, dsum.astype(np.float64) / 5.0, 0.0)
        sc[:, _S["decisions_this_turn"]] = bank.m_dec[rr, ss] / 20.0
        np.clip(sc, -1.0, 2.0, out=sc)
        planes[m] = pl
        scalars[m] = sc

        # legal rows of the slots with memory
        if inp.R:
            pos_of = np.full(g, -1, np.int64)
            pos_of[m] = np.arange(n)
            q = pos_of[inp.row_pos]
            rows = np.flatnonzero(q >= 0)
            if len(rows):
                q = q[rows]
                dst_table, unit_table, capture = M._kind_tables(inp.names["kinds"])
                kid = np.minimum(np.maximum(inp.kind[rows], 0), len(dst_table) - 1)
                srct, dstt = inp.src[rows], inp.dst[rows]
                tile = np.where((kid == capture) & (dstt < 0), srct, dstt)
                kind = np.where(tile >= 0, dst_table[kid], 0)
                tile = np.maximum(tile, 0)
                di = (tile % SIZE) * SIZE + tile // SIZE
                src = np.where(unit_table[kid] & (srct >= 0), (srct % SIZE) * SIZE + srct // SIZE, -1)
                has_dst, has_src, si = kind > 0, src >= 0, np.maximum(src, 0)
                di = np.minimum(di, N - 1)
                vals = pl[q[:, None], _LEGAL_PLANES[None, :], di[:, None]]          # [R, 4]
                vals[:, :2] *= has_dst[:, None]
                vals[:, 2:] *= (kind == 2)[:, None]
                lg[rows[:, None], _LEGAL_COLS[None, :]] = vals
                if ghost_any.any():
                    near = _near(ghost)
                    lg[rows, _L["dst_near_ghost"]] = np.where(has_dst & ghost_any[q], near[q, di], np.float32(0.0))
                lg[rows, _L["src_damaged_since"]] = np.where(has_src, damage[q, si], np.float32(0.0))
                former = bank.m_former[rr, ss]
                if former.any():
                    COVER["former"] += int(former.any(axis=1).sum())
                    lg[rows, _L["recapture_former_city"]] = np.where(kind == 3, former[q, di], False)
                COVER["rows"] += len(rows)
    return planes.reshape(g, _NP, SIZE, SIZE), scalars, lg, ok


C.register_group(GROUP, compute_batch)
