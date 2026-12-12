"""`pbx.territory` vec kernel (plan M5e): polybots_extra/territory.py for many slots at once.

The planes, the 24 stateless scalars and the 13 legal columns are array code over the selected slots (integer
masks and counts, float64 for the scalars as the legacy Python floats, float32 where the legacy arrays are
float32). The four memory scalars (territory change since the end of our previous turn and the game-long enemy
maximum, `memory["territory"]`) stay the legacy bookkeeping, run per slot on the slot's own memory dict with the
legacy code's exact steps (M5g replaces it with a memory bank).

The nearest-enemy-territory distance is a chebyshev distance transform (repeated 3x3 dilation, exact integers)
instead of the legacy [121, 121] distance-matrix minimum; both give the same integers.
"""

from __future__ import annotations

import numpy as np

from pol_env.Tribes.py.batched.kernels.pbx import m5e_common as C
from pol_env.Tribes.py.polybots_extra import territory as TT

GROUP = "territory"
N, SIZE = C.N, C.SIZE
_C = len(TT.PLANES)
_FX = (np.arange(N) % SIZE).astype(np.int64)
_FY = (np.arange(N) // SIZE).astype(np.int64)
_CHEB = np.maximum(np.abs(_FX[:, None] - _FX[None, :]), np.abs(_FY[:, None] - _FY[None, :])).astype(np.int64)
_FAR = 1 << 20
COVER = {"slots": 0, "enemy_territory": 0, "enemy_climate": 0, "effects": 0, "ruin_hint": 0, "unseen_city": 0,
         "ref_capital": 0, "ref_own": 0, "ref_units": 0, "ref_centre": 0, "move_rows": 0, "mountain_rows": 0,
         "memory_ref": 0}


def _dilate(m: np.ndarray) -> np.ndarray:
    """[g, SIZE, SIZE] bool -> its 3x3 dilation (separable: rows, then columns)."""
    g = m.shape[0]
    p = np.zeros((g, SIZE + 2, SIZE + 2), bool)
    p[:, 1:-1, 1:-1] = m
    r = p[:, :-2] | p[:, 1:-1] | p[:, 2:]
    return r[:, :, :-2] | r[:, :, 1:-1] | r[:, :, 2:]


def _cheb_distance(mask: np.ndarray) -> np.ndarray:
    """int64 [g, N]: chebyshev distance to the nearest True tile of the slot (_FAR where the slot has none)."""
    g = mask.shape[0]
    reach = mask.reshape(g, SIZE, SIZE)
    d = np.where(reach, 0, _FAR).astype(np.int64)
    for k in range(1, SIZE):
        nxt = _dilate(reach)
        new = nxt & ~reach
        if not new.any():
            break
        d[new] = k
        reach = nxt
    return d.reshape(g, N)


def _memory_vals(mem_root, te: int, cur: tuple, n_enemy: int):
    """The legacy memory bookkeeping (territory.compute, `if isinstance(ctx.memory, dict)`), step for step."""
    mem_vals = [0.0, 0.0, 0.0, 0.0]
    if isinstance(mem_root, dict):
        mem = mem_root.setdefault("territory", {})
        if te < mem.get("te", te):
            mem.clear()
        if "te" in mem and te != mem["te"]:
            mem["ref"] = mem["cur"]
        mem["te"], mem["cur"] = te, cur
        mem["max_enemy"] = max(int(mem.get("max_enemy", 0)), n_enemy)
        then = mem.get("ref")
        if then is not None:
            mem_vals[0] = max(-1.0, min(1.0, (cur[0] - then[0]) / 10.0))
            mem_vals[1] = max(-1.0, min(1.0, (cur[1] - then[1]) / 10.0))
            mem_vals[2] = max(0.0, min(2.0, (cur[2] - then[2]) / 20.0))
        mem_vals[3] = min(2.0, mem["max_enemy"] / 30.0)
    return mem_vals


def _cnt(n: np.ndarray, k: int) -> np.ndarray:
    return np.minimum(2.0, n / k)


def compute_batch(inp: C.PbxInputs):
    g = inp.g
    me = inp.me[:, None]
    scale = float(max(1, SIZE - 1))
    B = np.zeros((g, _C, N), bool)
    explored = inp.plane("explored") == 1
    unexplored = ~explored
    owner = inp.plane("owner").astype(np.int64)
    own = (owner == me) & explored
    enemy = (owner > 0) & explored & ~own
    unclaimed = (owner == 0) & explored
    B[:, 0], B[:, 1], B[:, 2], B[:, 3] = explored, own, enemy, unclaimed
    n_enemy = np.count_nonzero(enemy, axis=1)
    has_enemy = n_enemy > 0

    r = inp.plane("ruling_city").astype(np.int64)
    rv = (r >= 0) & (r < N)
    ruled_explored = np.take_along_axis(explored, np.where(rv, r, 0), axis=1) & rv
    B[:, 4] = enemy & ~ruled_explored

    # our tribe: the first players row with seat == me (-1 if none)
    pl = inp.players
    seat, tribe = pl[:, :, inp.tb.pf["seat"]], pl[:, :, inp.tb.pf["tribe"]]
    mine = seat == me
    my_tribe = np.where(mine.any(axis=1), tribe[np.arange(g), np.argmax(mine, axis=1)], -1)
    climate = inp.plane("climate").astype(np.int64)
    own_climate = (climate == my_tribe[:, None]) & explored
    enemy_climate = (climate > 0) & explored & ~own_climate
    B[:, 5], B[:, 6] = own_climate, enemy_climate

    cnt_own, cnt_enemy, unexp_n1 = C.box_count(own, 1), C.box_count(enemy, 1), C.box_count(unexplored, 1)
    B[:, 8] = (unexp_n1 > 0) & explored
    B[:, 7] = (own & (cnt_enemy > 0)) | (enemy & (cnt_own > 0))
    B[:, 10] = (inp.plane("route") > 0) & explored
    B[:, 11] = (inp.plane("ruin_hint") > 0) & unexplored
    effects = np.where(explored, inp.plane("effects"), 0).astype(np.int64)
    eff_any = effects != 0
    for k, b in enumerate(TT._EFFECT_BITS):
        B[:, 12 + k] = (effects & (1 << b)) != 0
    B[:, 16] = (effects & ~TT._EFFECT_KNOWN_MASK) != 0

    counts = np.count_nonzero(B, axis=2).astype(np.int64)
    n_explored, n_own, n_unclaimed, n_unseen = counts[:, 0], counts[:, 1], counts[:, 3], counts[:, 4]
    n_own_climate, n_eclim, n_border, n_frontier = counts[:, 5], counts[:, 6], counts[:, 7], counts[:, 8]
    n_route, n_ruin = counts[:, 10], counts[:, 11]
    n_eff = np.count_nonzero(eff_any, axis=1)
    n_unexp = N - n_explored

    def xsum(m):
        return (m * _FX).sum(axis=1).astype(np.float64), (m * _FY).sum(axis=1).astype(np.float64)

    sx_e, sy_e = xsum(enemy)
    sx_c, sy_c = xsum(enemy_climate)
    sx_u, sy_u = xsum(unexplored)
    sx_o, sy_o = xsum(own)

    # reference tile
    cap = own & (inp.plane("improvement") == TT._IMPROVEMENT_CITY) & (inp.plane("capital_of") == me)
    has_cap = cap.any(axis=1)
    ref = np.full(g, (SIZE // 2) * SIZE + SIZE // 2, np.int64)
    base = explored & (inp.plane("unit_kind") > 0) & (inp.plane("unit_owner") == me)
    nb = np.count_nonzero(base, axis=1)
    bx, by = (base * _FX).sum(axis=1), (base * _FY).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ref_u = np.rint(by / np.maximum(nb, 1)).astype(np.int64) * SIZE + np.rint(bx / np.maximum(nb, 1)).astype(np.int64)
        ref_o = (np.rint(sy_o / np.maximum(n_own, 1)).astype(np.int64) * SIZE
                 + np.rint(sx_o / np.maximum(n_own, 1)).astype(np.int64))
    ref = np.where(nb > 0, ref_u, ref)
    ref = np.where(n_own > 0, ref_o, ref)
    ref = np.where(has_cap, np.argmax(cap, axis=1), ref)
    rx, ry = _FX[ref].astype(np.float64), _FY[ref].astype(np.float64)

    d_enemy = _cheb_distance(enemy)                                  # int64, _FAR where no enemy territory
    ar = np.arange(g)
    dist_e = np.where(has_enemy, d_enemy[ar, ref], 0).astype(np.float64)
    dist_c = np.where(n_eclim > 0, np.where(enemy_climate, _CHEB[ref], _FAR).min(axis=1), 0).astype(np.float64)

    def direction(sx, sy, n, dist):
        has = n > 0
        nn = np.maximum(n, 1)
        return (np.where(has, 1.0, 0.0), np.where(has, (sx / nn - rx) / scale, 0.0),
                np.where(has, (sy / nn - ry) / scale, 0.0), np.where(has, dist / scale, 0.0))

    sc = np.empty((g, len(TT.SCALARS)), np.float64)
    sc[:, 0] = n_explored / N
    sc[:, 1], sc[:, 2], sc[:, 3] = _cnt(n_own, 30), _cnt(n_enemy, 30), _cnt(n_unseen, 30)
    sc[:, 4] = n_unclaimed / N
    sc[:, 5] = (n_own - n_enemy) / (n_own + n_enemy + 1.0)
    sc[:, 6], sc[:, 7] = n_own_climate / N, n_eclim / N
    sc[:, 8:12] = np.stack(direction(sx_e, sy_e, n_enemy, dist_e), axis=1)
    sc[:, 12:16] = np.stack(direction(sx_c, sy_c, n_eclim, dist_c), axis=1)
    nu = np.maximum(n_unexp, 1)
    sc[:, 16] = np.where(n_unexp > 0, (sx_u / nu - rx) / scale, 0.0)
    sc[:, 17] = np.where(n_unexp > 0, (sy_u / nu - ry) / scale, 0.0)
    sc[:, 18] = np.where(has_cap, 1.0, 0.0)
    sc[:, 19], sc[:, 20], sc[:, 21] = _cnt(n_border, 10), _cnt(n_frontier, 30), _cnt(n_ruin, 5)
    sc[:, 22], sc[:, 23] = _cnt(n_eff, 10), _cnt(n_route, 20)
    sc[:, 24:28] = 0.0
    for i in range(g):  # memory scalars: the legacy bookkeeping on the slot's memory (stateful; M5g)
        if inp.memory[i] is not None and inp.ok[i]:
            sc[i, 24:28] = _memory_vals(inp.memory[i], int(inp.turns_ended[i]),
                                        (int(n_own[i]), int(n_enemy[i]), int(n_explored[i])), int(n_enemy[i]))
    sc32 = sc.astype(np.float32)

    out = B.astype(np.float32)
    prox = np.float32(1.0) - d_enemy.astype(np.float32) / np.float32(scale)
    out[:, 9] = np.where(has_enemy[:, None], prox, np.float32(0.0))

    # legal rows: features of the target tile (and of the source tile for MOVE rows)
    R = inp.R
    lg = np.zeros((R, len(TT.LEGAL)), np.float32)
    if R:
        pos = inp.row_pos
        has_t = inp.tgt >= 0
        t = np.where(has_t, inp.tgt, 0)
        mv = inp.is_move & has_t
        s = np.where(mv, inp.msrc, 0)
        lr = TT._LEGAL_ROWS
        gfeat = out[pos[:, None], np.array(lr)[None, :], t[:, None]]          # [R, 8]
        gfeat = np.where(has_t[:, None], gfeat, np.float32(0.0))
        lg[:, :8] = gfeat
        lg[:, 8] = np.where(has_t, eff_any[pos, t], False)
        # move_reveal_n: unexplored within 1 (radius 2 on an explored mountain) of dst, / 8, clip 2, x explored
        mount = mv & (inp.plane("terrain")[pos, t] == TT._MOUNTAIN) & explored[pos, t]
        vision = unexp_n1[pos, t].astype(np.float32)
        if mount.any():
            un2 = C.box_count(unexplored, 2)
            vision = np.where(mount, un2[pos, t].astype(np.float32), vision)
        g9 = np.minimum(np.float32(2.0), vision / np.float32(8.0)) * explored[pos, t]
        lg[:, 9] = np.where(mv, g9, np.float32(0.0))
        s1 = np.where(mv, out[pos, 1, s], np.float32(0.0))
        s2 = np.where(mv, out[pos, 2, s], np.float32(0.0))
        lg[:, 10] = s1 * (np.float32(1.0) - gfeat[:, 1])
        lg[:, 11] = np.where(mv, (np.float32(1.0) - s2) * gfeat[:, 2], np.float32(0.0))
        he = has_enemy[pos]
        de_s = d_enemy[pos, s].astype(np.float32)
        de_t = d_enemy[pos, t].astype(np.float32)
        lg[:, 12] = np.where(mv & he, np.clip(de_s - de_t, np.float32(-1.0), np.float32(1.0)), np.float32(0.0))

    COVER["slots"] += g
    COVER["enemy_territory"] += int(has_enemy.sum())
    COVER["enemy_climate"] += int((n_eclim > 0).sum())
    COVER["effects"] += int((n_eff > 0).sum())
    COVER["ruin_hint"] += int((n_ruin > 0).sum())
    COVER["unseen_city"] += int((n_unseen > 0).sum())
    COVER["ref_capital"] += int(has_cap.sum())
    COVER["ref_own"] += int((~has_cap & (n_own > 0)).sum())
    COVER["ref_units"] += int((~has_cap & (n_own == 0) & (nb > 0)).sum())
    COVER["ref_centre"] += int((~has_cap & (n_own == 0) & (nb == 0)).sum())
    COVER["memory_ref"] += int(np.count_nonzero(sc[:, 24:27]))
    if R:
        COVER["move_rows"] += int(mv.sum())
        COVER["mountain_rows"] += int(mount.sum())
    return C.to_xy(out), sc32, lg, inp.ok.copy()


C.register_group(GROUP, compute_batch)
