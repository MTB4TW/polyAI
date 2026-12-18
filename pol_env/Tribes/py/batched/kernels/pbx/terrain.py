"""`pbx.terrain` vec kernel (plan M5e): polybots_extra/terrain.py for many slots at once.

Everything but the temple level is array code over the selected slots (engine tile order, integer counts first,
float32 where the legacy code is float32). The temple level needs the seat's memory (the game turn each temple was
first seen, `memory["terrain"]`): it is read from the memory bank (`memory_bank.MemoryBank`, M5g; in the
dict-compatible mode a temporary bank imported from and exported back to the slots' dicts). Slots whose temple plane is non-zero also take the
legacy expression for the level sums (its float32 summation order matters there: level / 5 is not dyadic).

Exactness notes (np.array_equal and bitwise against the legacy code):
- one-hot, structure and count planes are 0/1 or small integers: any summation order is exact;
- supply / market / producer planes are written only where the legacy branch runs (`sign * 0` there is -0.0 on
  enemy tiles, +0.0 where the branch is skipped), as is the temple plane;
- the per-row target features are exact integer sums, the build levels dyadic (n / 4, n / 8).
"""

from __future__ import annotations

import numpy as np

from pol_env.Tribes.py.batched.kernels.pbx import m5e_common as C
from pol_env.Tribes.py.polybots_extra import terrain as T

GROUP = "terrain"
N, SIZE = C.N, C.SIZE
_C = len(T.PLANES)
_I0, _LV0, _N_T, _N_R = T._I0, T._LV0, T._N_T, T._N_R
_P_TEMPLE, _P_PROD = T._P["temple"], T._P["producer_linked"]
_L = T._L

# supply building -> the producer it counts; producer -> the supply building it feeds (by raw id, -1 none)
_PROD_OF = np.full(T._LUT, -1, np.int64)
for _s, _p in T.SUPPLY.items():
    _PROD_OF[_s] = _p
_SUPPLY_OF = np.full(T._LUT, -1, np.int64)
for _p, _s in T.PRODUCER.items():
    _SUPPLY_OF[_p] = _s
# BUILD rows: option (raw improvement id) -> the legacy `kind` (_BUILD_TO_ID of its building name)
_BUILD_KIND = np.full(T._LUT, -1, np.int64)
for _k, _name in T.ab.IMPROVEMENT_TO_BUILDING.items():
    _BUILD_KIND[_k] = T._BUILD_TO_ID.get(_name, -1)
_IS_SUPPLY_KIND = np.zeros(T._LUT, bool)
_IS_SUPPLY_KIND[list(T.SUPPLY)] = True
_IS_PRODUCER_KIND = np.zeros(T._LUT, bool)
_IS_PRODUCER_KIND[list(T.PRODUCER)] = True
_TERR_AR = np.arange(_N_T, dtype=np.int16)[None, :, None]
_RES_AR = np.arange(1, _N_R + 1, dtype=np.int16)[None, :, None]
_TILE = np.arange(N, dtype=np.int64)
# How often each branch ran (slots / rows): diagnostics for the parity tests' coverage report.
COVER = {"slots": 0, "supply_branch": 0, "producer_branch": 0, "temple_level": 0, "rows": 0, "build_supply_rows": 0,
         "build_market_rows": 0, "build_boost_rows": 0, "village_tiles": 0}


def _neighbour_match_count(val: np.ndarray, want: np.ndarray, owner: np.ndarray) -> np.ndarray:
    """int32 [g, N]: 8-neighbours n of each tile t with val[n] == want[t] and owner[n] == owner[t] (want < 0 never
    matches; off-board neighbours never match)."""
    pv, po = C.pad_grid(val, 1, -2), C.pad_grid(owner, 1, -2)
    cnt = np.zeros(val.shape, np.int32)
    for dy, dx in C.NEIGHBOURS8:
        cnt += (C.shifted(pv, dy, dx) == want) & (C.shifted(po, dy, dx) == owner)
    return cnt


def _neighbour_sum(a: np.ndarray) -> np.ndarray:
    """Sum over the 8 neighbours (off-board 0), same dtype."""
    p = C.pad_grid(a, 1, 0)
    s = np.zeros_like(a)
    for dy, dx in C.NEIGHBOURS8:
        s = s + C.shifted(p, dy, dx)
    return s


def compute_batch(inp: C.PbxInputs):
    g = inp.g
    N, SIZE = inp.N, inp.side           # the board side (veckernel); 121 / 11 on the coach board
    _TILE = np.arange(N, dtype=np.int64)
    me = inp.me[:, None]
    explored = inp.plane("explored") == 1
    hidden = ~explored
    imp = np.where(explored, inp.plane("improvement"), 0).astype(np.int64)
    owner = np.where(explored, inp.plane("owner"), 0).astype(np.int64)
    t_cls = T.TERRAIN_CLASS[np.clip(inp.plane("terrain"), 0, T._LUT - 1)]
    t_cls[hidden] = 0
    r_cls = T.RESOURCE_CLASS[np.clip(inp.plane("resource"), 0, T._LUT - 1)]
    r_cls[hidden] = 0
    imp_c = np.clip(imp, 0, T._LUT - 1)
    flags = T.IMP_FLAGS[imp_c]
    own = owner == me
    enemy = (owner > 0) & ~own
    sign = own.astype(np.float32) - enemy.astype(np.float32)

    planes = np.zeros((g, _C, N), dtype=np.float32)
    planes[:, :_N_T] = t_cls[:, None, :] == _TERR_AR
    planes[:, _N_T:_N_T + _N_R] = r_cls[:, None, :] == _RES_AR
    planes[:, _I0:_I0 + 8] = T.IMP_PLANES_T[:, imp_c].transpose(1, 0, 2)
    ruling = inp.plane("ruling_city").astype(np.int64)
    village = planes[:, _I0]
    village[(village > 0) & (owner > 0) & ((ruling < 0) | (ruling == _TILE))] = 0

    # structure levels (exact small integers)
    is_supply = (flags & T.F_SUPPLY) > 0
    is_market = imp == T.MARKET
    supply = np.where(is_supply & (owner > 0), _neighbour_match_count(imp, _PROD_OF[imp_c], owner), 0)
    supply = supply.astype(np.float32)
    contrib = np.where(is_supply, np.maximum(supply, 1.0), 0.0).astype(np.float32)
    # market: same-owner supply neighbours' max(level, 1), capped at 8
    pc, po = C.pad_grid(contrib, 1, 0), C.pad_grid(owner, 1, -2)
    msum = np.zeros((g, N), np.float32)
    for dy, dx in C.NEIGHBOURS8:
        msum += np.where(C.shifted(po, dy, dx) == owner, C.shifted(pc, dy, dx), 0)
    market = np.where(is_market & (owner > 0), np.minimum(msum, 8.0), 0).astype(np.float32)
    branch = ((flags & (T.F_SUPPLY | T.F_MARKET)) > 0).any(axis=1)
    bcol = branch[:, None]
    planes[:, _LV0] = np.where(bcol, sign * np.minimum(supply / T.SUPPLY_SCALE, T.CLIP), 0)
    planes[:, _LV0 + 1] = np.where(bcol, sign * market / T.MARKET_SCALE, 0)
    pbranch = branch & ((flags & T.F_PRODUCER) > 0).any(axis=1)
    if pbranch.any():
        is_prod = (flags & T.F_PRODUCER) > 0
        linked = is_prod & (owner > 0) & (_neighbour_match_count(imp, _SUPPLY_OF[imp_c], owner) > 0)
        planes[:, _P_PROD] = np.where(pbranch[:, None], sign * linked, 0)

    # temple level: the game turn each temple was first seen, from the memory bank (M5g)
    temple_any = np.zeros(g, bool)
    bank = inp.bank
    if bank is not None:
        bank.observe_inputs(inp, inp.bank_role, inp.bank_slot, inp.tick, ("terrain",))
        rows = np.flatnonzero((inp.bank_role >= 0) & inp.ok)
        if len(rows):
            temple, _, gt = bank.temple_inputs(inp)
            tm = temple[rows]
            hit = tm.any(axis=1)
            rows, tm = rows[hit], tm[hit]
            if len(rows):
                level = bank.temple_levels(inp.bank_role[rows], inp.bank_slot[rows], tm, gt[rows])
                planes[rows, _LV0 + 2] = sign[rows] * level / T.TEMPLE_SCALE
                temple_any[rows] = True

    # scalars
    tsum = np.count_nonzero(planes[:, :_I0 + 3], axis=2).astype(np.float32)
    n_explored = np.maximum(np.float32(N) - tsum[:, 0], np.float32(1.0)).astype(np.float32)
    mon, tem = planes[:, T._P["monument"]] > 0, planes[:, _P_TEMPLE] > 0
    lv0 = (np.maximum(planes[:, _LV0], 0).sum(axis=1) * T._LV_UNSCALE[0]).astype(np.float32)
    lv1 = (np.maximum(planes[:, _LV0 + 1], 0).sum(axis=1) * T._LV_UNSCALE[1]).astype(np.float32)
    lv2 = np.zeros(g, np.float32)
    sc = np.empty((g, len(T.SCALARS)), np.float32)
    sc[:, 0] = (tsum[:, 1] + tsum[:, 2]) / n_explored
    sc[:, 1] = tsum[:, 4] / n_explored
    sc[:, 2] = (tsum[:, 5] + tsum[:, 8]) / n_explored
    sc[:, 3] = tsum[:, _I0]
    sc[:, 4] = tsum[:, _I0 + 1]
    sc[:, 5] = tsum[:, _I0 + 2]
    sc[:, 6] = np.count_nonzero(mon & own, axis=1)
    sc[:, 7] = np.count_nonzero(mon & enemy, axis=1)
    sc[:, 8] = np.count_nonzero(tem & own, axis=1)
    sc[:, 9] = np.count_nonzero(tem & enemy, axis=1)
    sc[:, 10] = lv0
    sc[:, 11] = lv1
    sc[:, 12] = lv2
    sc[:, 13] = np.count_nonzero(own & (r_cls > 0) & (imp <= 0), axis=1)
    for i in np.flatnonzero(temple_any).tolist():  # the legacy expression (float32 summation order)
        xy = np.ascontiguousarray(C.to_xy(planes[i:i + 1, _LV0:_LV0 + 3])[0])
        lv = (np.maximum(xy, 0).sum(axis=(1, 2)) * T._LV_UNSCALE).tolist()
        sc[i, 10:13] = lv
    sc /= T._SC_SCALE
    np.minimum(sc, T.CLIP, out=sc)

    # legal rows with a target tile
    lg = np.zeros((inp.R, len(T.LEGAL)), np.float32)
    rows = np.flatnonzero(inp.tgt >= 0)
    if len(rows):
        pos, t = inp.row_pos[rows], inp.tgt[rows]
        tc, rc = t_cls[pos, t], r_cls[pos, t]
        lg[rows, 0] = (tc == 5) | (tc == 8)
        lg[rows, 1] = tc == 4
        lg[rows, 2] = (tc == 1) | (tc == 2)
        lg[rows, 3] = rc > 0
        lg[rows, 4] = planes[pos, _I0, t]
        lg[rows, 5] = planes[pos, _I0 + 1, t]
        lg[rows, 6] = imp_c[pos, t] >= 4
        build = inp.kind[rows] == inp.tb.k_build
        kind = np.where(build, _BUILD_KIND[np.clip(inp.option[rows], 0, T._LUT - 1)], -1)
        kind = np.where(build & (inp.option[rows] >= 0) & (inp.option[rows] < T._LUT), kind, -1)
        sup = _IS_SUPPLY_KIND[np.clip(kind, 0, T._LUT - 1)] & (kind >= 0)
        prd = _IS_PRODUCER_KIND[np.clip(kind, 0, T._LUT - 1)] & (kind >= 0)
        mkt = kind == T.MARKET
        if sup.any() or prd.any():
            # adjacent own tiles with improvement == want (want: the producer / supply building of the build kind)
            want = np.where(sup, _PROD_OF[np.clip(kind, 0, T._LUT - 1)], _SUPPLY_OF[np.clip(kind, 0, T._LUT - 1)])
            r2 = rows[sup | prd]
            p2, t2, w2 = pos[sup | prd], t[sup | prd], want[sup | prd]
            pi = C.pad_grid(np.where(own, imp, -3), 1, -3)
            y, x = t2 // SIZE, t2 % SIZE
            n = np.zeros(len(r2), np.float32)
            for dy, dx in C.NEIGHBOURS8:
                n += pi[p2, 1 + y + dy, 1 + x + dx] == w2
            is_sup = sup[sup | prd]
            scale = np.where(is_sup, np.float32(T.SUPPLY_SCALE), np.float32(T.BOOST_SCALE)).astype(np.float32)
            val = np.minimum(n / scale, np.float32(T.CLIP))
            lg[r2[is_sup], _L["build_supply_level"]] = val[is_sup]
            lg[r2[~is_sup], _L["build_boost"]] = val[~is_sup]
        if mkt.any():
            r3, p3, t3 = rows[mkt], pos[mkt], t[mkt]
            c3 = np.where(own & is_supply, np.maximum(supply, np.float32(1.0)), np.float32(0.0))
            pc3 = C.pad_grid(c3.astype(np.float32), 1, 0)
            y, x = t3 // SIZE, t3 % SIZE
            n = np.zeros(len(r3), np.float32)
            for dy, dx in C.NEIGHBOURS8:
                n += pc3[p3, 1 + y + dy, 1 + x + dx]
            lg[r3, _L["build_market_level"]] = np.minimum(n, np.float32(8.0)) / np.float32(T.MARKET_SCALE)

    COVER["slots"] += g
    COVER["supply_branch"] += int(branch.sum())
    COVER["producer_branch"] += int(pbranch.sum())
    COVER["temple_level"] += int(temple_any.sum())
    COVER["rows"] += inp.R
    COVER["village_tiles"] += int(np.count_nonzero(planes[:, _I0]))
    if len(rows):
        COVER["build_supply_rows"] += int(sup.sum())
        COVER["build_market_rows"] += int(mkt.sum())
        COVER["build_boost_rows"] += int(prd.sum())
    return C.to_xy(planes), sc, lg, inp.ok.copy()


C.register_group(GROUP, compute_batch)
