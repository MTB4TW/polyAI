"""Vec kernel for the polybots_extra `cities` group (batched-pipeline plan, milestone M5e).

`compute_batch` computes, for many slots at once with numpy array ops, exactly what the legacy per-game
`polybots_extra.cities.compute` returns for the mover's own view of each slot: the 23 planes, the 22 scalars and the
16 legal columns. The legal columns are produced per **engine move row** (the oracle builds them per translated
action, and every translated action is one engine row, `Translation.arena_index`), so a caller gathers them by the
LegalCSR's `raw_row`; untranslated rows get zeros.

Porting rule (plan section 4, M5): integer counts first, then float64 with the legacy expressions (same divisions,
same clips; every legacy sum is a sum of small integers, so its order does not matter), cast to float32 at the
point where legacy builds its float32 arrays. Enemy cities write `-min(1, parks / 4)` like legacy, so a park-less
enemy city keeps its -0.0 in the parks plane.

What legacy reads, and so what this reads: the mover's raw tiles (explored, improvement, owner, ruling_city,
capital_of, improvement_level, city_wall/progress/connected/parks/super_units, unit_kind/owner/home), the viewer
scalar, and the move rows (kind, source, target, option) re-translated with `arena_bot.translate_moves`' rules
for the fields cities.py uses (target tile, unit actions and their source, MOVE, city actions and their city).

Per-slot fallback (`ok=False`, the dispatcher reruns the slot with the legacy kernel):
- the mover owns more than MAX_OWNED_CITIES (9) explored cities: `arena_bot.translate` then hides the extra cities'
  actions from the legal list, which changes `own_city_can_train` / `own_city_reward_pending`; not ported;
- a tile or ruling index outside the board, or an unknown board size.

Registration: importing this module registers `("pbx.cities", "vec")` and, unless another module (M2's
`kernels/legacy.py`) already did, a `("pbx.cities", "legacy")` kernel that runs the oracle per slot.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Optional

import numpy as np

from pol_env.Tribes.py import polybots_extra as _pbx
from pol_env.Tribes.py.batched import kernels as K
from pol_env.Tribes.py.batched import spec
from pol_env.Tribes.py.environment_contract import MAX_OWNED_CITIES
from pol_env.Tribes.py.polybots_extra import cities as legacy_cities
from tools import arena_bot as ab

NAME = "pbx.cities"
GROUP = "cities"
N_PLANES = len(legacy_cities.PLANES)    # 23
N_SCALARS = len(legacy_cities.SCALARS)  # 22
N_LEGAL = len(legacy_cities.LEGAL)      # 16


def _group_offsets(group: str):
    p = s = l = 0
    for m in _pbx.group_modules():
        if m.__name__.rsplit(".", 1)[-1] == group:
            return p, s, l
        p, s, l = p + len(m.PLANES), s + len(m.SCALARS), l + len(m.LEGAL)
    raise KeyError(group)  # pragma: no cover


_P0, _S0, _L0 = _group_offsets(GROUP)
NT = spec.NT
SIZE = spec.BOARD
# where the group lands in the learner interface
OBS_PLANES = slice(spec.PBX_OBS.start + _P0 * NT, spec.PBX_OBS.start + (_P0 + N_PLANES) * NT)
OBS_SCALARS = slice(spec.PBX_SCALARS.start + _S0, spec.PBX_SCALARS.start + _S0 + N_SCALARS)
FEAT_COLS = slice(spec.LEGAL_PBX.start + _L0, spec.LEGAL_PBX.start + _L0 + N_LEGAL)


def _obs_slices(side: int):
    """(OBS_PLANES, OBS_SCALARS) on a side x side board (veckernel); the module's are the 11x11 ones."""
    sp = spec.Spec(side)
    return (slice(sp.pbx_obs.start + _P0 * sp.nt, sp.pbx_obs.start + (_P0 + N_PLANES) * sp.nt),
            slice(sp.pbx_scalars.start + _S0, sp.pbx_scalars.start + _S0 + N_SCALARS))

LEVEL_SCALE = legacy_cities.LEVEL_SCALE
COUNT_SCALE = legacy_cities.COUNT_SCALE
CITY_COUNT_SCALE = legacy_cities.CITY_COUNT_SCALE
LEVEL_SUM_SCALE = legacy_cities.LEVEL_SUM_SCALE
INCOME_SCALE = legacy_cities.INCOME_SCALE
CAPACITY_SCALE = legacy_cities.CAPACITY_SCALE

_TILE_FIELDS = ("explored", "improvement", "owner", "ruling_city", "capital_of", "improvement_level", "city_wall",
                "city_progress", "city_connected", "city_parks", "city_super_units", "unit_kind", "unit_owner",
                "unit_home")

# board tables: see _board(side) below (the module constants are the 11x11 ones)

_UNIT_TO_OURS = np.zeros(256, dtype=bool)
_UNIT_TO_OURS[list(ab.UNIT_TO_OURS)] = True
_REWARD_TO_OURS = np.zeros(256, dtype=bool)
_REWARD_TO_OURS[list(ab.REWARD_TO_OURS)] = True
_CITY_BUILD = np.zeros(256, dtype=bool)   # Build options that become a city action when the target is ruled
_CITY_BUILD[list(ab.HARVEST_TO_RESOURCE) + list(ab.IMPROVEMENT_TO_BUILDING)] = True
_CITY_BUILD_MON = _CITY_BUILD.copy()      # POLYVISION_POLYBOTS_MONUMENTS=1: monument builds too (CHANGELOG 155)
_CITY_BUILD_MON[list(ab.MONUMENT_TO_BUILDING)] = True


class _Layout:
    """Plane / field / kind indices resolved from the engine names (cached per names content)."""

    _cache: dict = {}

    def __init__(self, names: dict):
        tp = list(names["tile_planes"])
        self.tile = {n: tp.index(n) for n in _TILE_FIELDS}
        self.plane_idx = np.array([self.tile[n] for n in _TILE_FIELDS], dtype=np.int64)
        self.sub = {n: i for i, n in enumerate(_TILE_FIELDS)}
        self.viewer = list(names["scalar_fields"]).index("viewer")
        mf = list(names["move_fields"])
        self.kind, self.source, self.target, self.option = (mf.index(n) for n in ("kind", "source", "target", "option"))
        kinds = {str(k): int(v) for k, v in dict(names["kinds"]).items()}
        self.k = {n: kinds.get(n, -999) for n in ("Move", "Attack", "Disband", "HealOthers", "Recover", "Promote",
                                                  "ExamineRuins", "Capture", "Train", "CityReward", "Build",
                                                  "Destroy")}

    _by_id: dict = {}

    @classmethod
    def of(cls, names: dict) -> "_Layout":
        hit = cls._by_id.get(id(names))
        if hit is not None and hit[0] is names:
            return hit[1]
        key = (tuple(names["tile_planes"]), tuple(names["scalar_fields"]), tuple(names["move_fields"]),
               tuple(sorted((str(k), int(v)) for k, v in dict(names["kinds"]).items())))
        lay = cls._cache.get(key)
        if lay is None:
            lay = cls._cache[key] = cls(names)
        cls._by_id[id(names)] = (names, lay)   # keeps `names` alive, so the id is never reused
        return lay


@dataclass
class CitiesBatch:
    planes: np.ndarray     # float32[g, 23, 11, 11] ([x][y], as polybots_extra)
    scalars: np.ndarray    # float32[g, 22]
    legal: np.ndarray      # float32[R, 16]: one row per requested engine move row
    legal_off: np.ndarray  # int64[g+1]: legal rows of selected slot j are legal_off[j]:legal_off[j+1]
    ok: np.ndarray         # bool[g]


_BOARDS = {}


def _board(side: int) -> SimpleNamespace:
    """The board tables of one side (veckernel), cached: Chebyshev distance between tiles in the engine order
    y * size + x, the 8-neighbour table, the proximity table. `_board(11)` holds the module constants below."""
    side = int(side)
    hit = _BOARDS.get(side)
    if hit is not None:
        return hit
    nt = side * side
    flat = np.arange(nt, dtype=np.int64)
    xs, ys = flat % side, flat // side
    cheb = np.maximum(np.abs(xs[:, None] - xs[None, :]), np.abs(ys[:, None] - ys[None, :])).astype(np.int64)
    cheb.setflags(write=False)
    span = float(max(1, side - 1))
    # 8-neighbour table: NB[t] = the (up to 8) neighbours of tile t, NT (a padding column) where off the board
    nb = np.full((nt, 8), nt, dtype=np.int64)
    for t in range(nt):
        x, y, j = t % side, t // side, 0
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                if 0 <= x + dx < side and 0 <= y + dy < side:
                    nb[t, j] = (y + dy) * side + x + dx
                j += 1
    nb.setflags(write=False)
    obs_cell = spec.Spec(side).transpose   # engine tile t -> obs cell (x * side + y); its own inverse
    # PROX[p, cell] = float32(1.0 - Chebyshev(p, tile of cell) / span): legacy's proximity value of a single point p,
    # in obs order. d -> float32(1 - d / span) is strictly decreasing on 0..side-1, so the max over points of PROX
    # equals legacy's float32(1 - min_p d / span) exactly.
    prox = (1.0 - cheb / span).astype(np.float32)[:, obs_cell]
    prox.setflags(write=False)
    hit = _BOARDS[side] = SimpleNamespace(SIZE=side, NT=nt, flat=flat, XS=xs, YS=ys, CHEB=cheb, SPAN=span, NB=nb,
                                          OBS_CELL=obs_cell, PROX=prox, CHEB16=cheb.astype(np.int16))
    return hit


_B11 = _board(SIZE)
_flat, _XS, _YS, CHEB, SPAN = _B11.flat, _B11.XS, _B11.YS, _B11.CHEB, _B11.SPAN
NB, OBS_CELL, PROX, CHEB16 = _B11.NB, _B11.OBS_CELL, _B11.PROX, _B11.CHEB16


def _groups(rows: np.ndarray, g: int):
    """(starts, uniq rows, has bool[g]) of points grouped by row (rows ascending)."""
    has = np.zeros(g, dtype=bool)
    if not len(rows):
        return np.zeros(0, np.int64), rows, has
    starts = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]])
    uniq = rows[starts]
    has[uniq] = True
    return starts, uniq, has


def _ranges(off: np.ndarray, sel: np.ndarray):
    """Concatenated index ranges off[s]:off[s+1] for s in sel, and the per-selection offsets."""
    a = off[sel]
    n = off[sel + 1] - a
    lo = np.zeros(len(sel) + 1, dtype=np.int64)
    np.cumsum(n, out=lo[1:])
    idx = np.arange(int(lo[-1]), dtype=np.int64) - np.repeat(lo[:-1] - a, n)
    return idx, lo, n


def compute_batch(tick, sel, names: dict, move_rows: Optional[np.ndarray] = None,
                  move_rows_off: Optional[np.ndarray] = None) -> CitiesBatch:
    """The cities group for slots `sel` of a tick (TickArrays-like: tiles int16[G,29,121], scalars [G,3],
    moves_off int64[G+1], moves int32[R,6]).

    Legal rows: by default every engine move row of each selected slot, in engine order. With `move_rows` (int,
    local engine row indices of each slot, e.g. LegalCSR.raw_row) and `move_rows_off` (int64[g+1], per selected
    slot), exactly those rows.

    Cities are handled sparsely (one entry per explored city, a handful per slot); the board-wide parts are the
    city / unit masks and the three proximity planes."""
    sel = np.asarray(sel, dtype=np.int64)
    g = len(sel)
    lay = _Layout.of(names)
    T = lay.sub
    # the board side (veckernel): its own tables; on the coach board the module's 11x11 ones
    bd = _board(spec.side_of(np.asarray(tick.tiles).shape[-1]))
    NT, SIZE, _flat, SPAN, NB, OBS_CELL, PROX, CHEB16 = (bd.NT, bd.SIZE, bd.flat, bd.SPAN, bd.NB, bd.OBS_CELL,
                                                        bd.PROX, bd.CHEB16)
    tiles = np.asarray(tick.tiles)[sel[:, None], lay.plane_idx[None, :]]      # int16 [g, 14, 121], engine order
    me = np.asarray(tick.scalars)[sel, lay.viewer].astype(np.int64)           # [g]
    ok = np.ones(g, dtype=bool)
    f64 = np.float64

    explored = tiles[:, T["explored"]] == 1
    ruling = tiles[:, T["ruling_city"]]
    owner = tiles[:, T["owner"]]
    city = (explored & (tiles[:, T["improvement"]] == ab.IMPROVEMENT_CITY) & (owner > 0)
            & ((ruling < 0) | (ruling == _flat[None, :])))
    # units: explored, unit_kind > 0, owner > 0 (the legacy `units` list); one extra False column for NB padding
    uown = tiles[:, T["unit_owner"]]
    unit = explored & (tiles[:, T["unit_kind"]] > 0) & (uown > 0)
    unit_me = np.zeros((g, NT + 1), dtype=bool)
    unit_me[:, :NT] = unit & (uown == me[:, None])
    unit_en = np.zeros((g, NT + 1), dtype=bool)
    unit_en[:, :NT] = unit & ~unit_me[:, :NT]

    # --- one entry per explored city (slot-major, ascending tile: the legacy visiting order) ---------------------
    cr, ct = np.nonzero(city)
    nc = len(cr)
    F = tiles[cr, :, ct].astype(np.int64)                                       # [nc, 14]
    me_c = me[cr]
    own = F[:, T["owner"]] == me_c
    enemy = ~own
    cap_of = F[:, T["capital_of"]]
    is_own_cap = cap_of == me_c
    is_enemy_cap = (cap_of > 0) & ~is_own_cap
    lvl_i = np.maximum(1, F[:, T["improvement_level"]])
    wall = F[:, T["city_wall"]] == 1
    prog = F[:, T["city_progress"]]
    conn = F[:, T["city_connected"]] > 0
    parks = np.maximum(0, F[:, T["city_parks"]])
    sup = np.maximum(0, F[:, T["city_super_units"]])
    occ_enemy = own & unit_en[cr, ct]       # an enemy unit stands on our city
    occ_us = enemy & unit_me[cr, ct]        # our unit stands on an enemy city
    nbs = NB[ct]
    adj_enemy = unit_en[cr[:, None], nbs].sum(axis=1)
    adj_own = unit_me[cr[:, None], nbs].sum(axis=1)
    # city index of every (slot, tile), -1 elsewhere (and at the extra last entry)
    cid = np.full(g * NT + 1, -1, dtype=np.int64)
    cid[cr * NT + ct] = np.arange(nc, dtype=np.int64)
    hm = unit_me[:, :NT] & (tiles[:, T["unit_home"]] >= 0) & (tiles[:, T["unit_home"]] < NT)
    hr, ht = np.nonzero(hm)
    hc = cid[hr * NT + tiles[hr, T["unit_home"], ht].astype(np.int64)]
    homed = np.bincount(hc[hc >= 0], minlength=nc)[:nc]   # own units homed in each city

    level = lvl_i.astype(f64)
    lv = np.minimum(2.0, level / LEVEL_SCALE)
    capacity = level + 1.0
    frac = np.maximum(-1.0, np.minimum(1.0, prog / capacity))
    near = prog == lvl_i                    # capacity - prog == 1
    units_frac = np.minimum(2.0, homed / capacity)
    adj = np.minimum(2.0, adj_enemy / COUNT_SCALE)
    parks_v = np.minimum(1.0, parks / COUNT_SCALE)
    sup_v = np.minimum(2.0, sup / COUNT_SCALE)
    adj_own_v = np.minimum(2.0, adj_own / COUNT_SCALE)

    n_own = np.bincount(cr[own], minlength=g)
    if (n_own > MAX_OWNED_CITIES).any():
        ok &= n_own <= MAX_OWNED_CITIES

    # --- move rows: re-translate the fields cities.py reads ---------------------------------------------------
    moves_off = np.asarray(tick.moves_off, dtype=np.int64)
    all_idx, all_lo, all_n = _ranges(moves_off, sel)
    mv = np.asarray(tick.moves)[all_idx].astype(np.int64) if len(all_idx) else np.zeros((0, 6), np.int64)
    rslot = np.repeat(np.arange(g, dtype=np.int64), all_n)
    kind, src, dst, opt = mv[:, lay.kind], mv[:, lay.source], mv[:, lay.target], mv[:, lay.option]
    k = lay.k
    if len(mv) and ((src >= NT).any() or (dst >= NT).any()):
        bad = np.unique(rslot[(src >= NT) | (dst >= NT)])
        ok[bad] = False
        src, dst = np.where(src < NT, src, -1), np.where(dst < NT, dst, -1)
    optc = np.clip(opt, 0, 255)
    opt_in = (opt >= 0) & (opt <= 255)
    s_ok, d_ok = src >= 0, dst >= 0
    rul_flat = ruling.reshape(-1)

    # unit actions (the dict has unit_id, src_x / src_y): target tile per kind
    is_mv = (kind == k["Move"]) & s_ok & d_ok
    is_atk = (kind == k["Attack"]) & s_ok & d_ok
    is_self = np.isin(kind, [k["Disband"], k["HealOthers"], k["Recover"], k["Promote"], k["ExamineRuins"]]) & s_ok
    is_cap = (kind == k["Capture"]) & s_ok
    unit_act = is_mv | is_atk | is_self | is_cap
    # city actions (the dict has city_x / city_y): SPAWN, LEVEL_UP, BURN_FOREST / DESTROY, gather / BUILD
    is_train = (kind == k["Train"]) & opt_in & _UNIT_TO_OURS[optc] & (s_ok | d_ok)
    rt = np.where(d_ok, dst, src)           # the reward city tile: target, else source
    is_reward = (kind == k["CityReward"]) & opt_in & _REWARD_TO_OURS[optc] & (rt >= 0)
    is_build = kind == k["Build"]
    is_road = is_build & d_ok & (opt == ab.IMPROVEMENT_ROAD)
    bt = np.where(d_ok, dst, np.where(s_ok, src, -1))   # (tx, ty): target, else source
    rul_bt = np.where(bt >= 0, rul_flat[rslot * NT + np.maximum(bt, 0)], -1)
    is_burn = ~is_road & ((is_build & (opt == ab.IMPROVEMENT_BURN_FOREST)) | (kind == k["Destroy"])) \
        & (bt >= 0) & (rul_bt >= 0)
    rul_dst = np.where(d_ok, rul_flat[rslot * NT + np.maximum(dst, 0)], -1)
    is_cbuild = ~is_road & ~is_burn & is_build & d_ok & opt_in & (_CITY_BUILD_MON if ab.monuments_enabled() else _CITY_BUILD)[optc] & (rul_dst >= 0)
    city_act = is_train | is_reward | is_burn | is_cbuild

    tgt = np.full(len(mv), -1, dtype=np.int64)
    tgt = np.where(is_mv | is_atk | is_road | is_cbuild, dst, tgt)
    tgt = np.where(is_self, src, tgt)
    tgt = np.where(is_cap, np.where(d_ok, dst, src), tgt)
    ctile = np.full(len(mv), -1, dtype=np.int64)
    ctile = np.where(is_train, np.where(s_ok, src, dst), ctile)
    ctile = np.where(is_reward, rt, ctile)
    ctile = np.where(is_burn, rul_bt, ctile)
    ctile = np.where(is_cbuild, rul_dst, ctile)
    tgt = np.where(is_train | is_reward, ctile, tgt)
    tgt = np.where(is_burn, bt, tgt)
    if len(mv) and (ctile >= NT).any():
        ok[np.unique(rslot[ctile >= NT])] = False
        ctile = np.where(ctile < NT, ctile, -1)

    can_train = np.zeros(nc + 1, dtype=bool)   # the last entry absorbs non-city tiles
    reward = np.zeros(nc + 1, dtype=bool)
    m = is_train & (ctile >= 0)
    can_train[cid[rslot[m] * NT + ctile[m]]] = True
    m = is_reward & (ctile >= 0)
    reward[cid[rslot[m] * NT + ctile[m]]] = True
    can_train, reward = can_train[:nc], reward[:nc]

    # --- planes 0..19 at the city tiles (float64 per city, cast once) -------------------------------------------
    P = np.zeros((g, N_PLANES, NT), dtype=np.float32)   # obs order: [x][y] flattened
    V = np.zeros((nc, 20), dtype=f64)
    V[:, 0] = own
    V[:, 1] = enemy
    V[:, 2] = is_own_cap
    V[:, 3] = is_enemy_cap
    V[:, 4] = np.where(own, lv, 0.0)
    V[:, 5] = np.where(enemy, lv, 0.0)
    V[:, 6] = own & wall
    V[:, 7] = enemy & wall
    V[:, 8] = np.where(own, frac, 0.0)
    V[:, 9] = own & near
    V[:, 10] = own & conn
    V[:, 11] = np.where(own, parks_v, -parks_v)       # enemy: -min(1, parks / 4), -0.0 without parks
    V[:, 12] = np.where(own, sup_v, 0.0)
    V[:, 13] = occ_enemy
    V[:, 14] = occ_us
    V[:, 15] = np.where(own, adj, 0.0)
    V[:, 16] = np.where(enemy, adj_own_v, 0.0)
    V[:, 17] = np.where(own, units_frac, 0.0)
    V[:, 18] = own & can_train
    V[:, 19] = own & reward
    cells = OBS_CELL[ct]
    P[cr[:, None], np.arange(20)[None, :], cells[:, None]] = V

    # --- planes 20..22: proximity to our capital, the enemy capital, the nearest enemy city ---------------------
    m_oc = is_own_cap
    m_ec = is_enemy_cap
    held = own & is_own_cap
    groups = {}
    for i, m in ((20, m_oc), (21, m_ec), (22, enemy)):
        starts, u, has = groups[i] = _groups(cr[m], g)
        if len(u):
            P[u, i] = np.maximum.reduceat(PROX[ct[m]], starts, axis=0)
    h_ec, h_en = groups[21][2], groups[22][2]
    # integer distances where legacy reads them: to the nearest enemy city (MOVE delta, enemy_city_d) everywhere,
    # to the nearest enemy capital at our capital points (capitals_d)
    D_en = np.zeros((g, NT), dtype=np.int64)
    if len(groups[22][1]):
        D_en[groups[22][1]] = np.minimum.reduceat(CHEB16[ct[enemy]], groups[22][0], axis=0)
    D_ec = np.zeros((g, NT), dtype=np.int64)
    if len(groups[21][1]):
        D_ec[groups[21][1]] = np.minimum.reduceat(CHEB16[ct[m_ec]], groups[21][0], axis=0)

    # --- scalars (integer sums per slot, then the legacy float64 expressions) ------------------------------------
    def count(mask):
        return np.bincount(cr[mask], minlength=g)

    def isum(vals, mask):
        return np.bincount(cr[mask], weights=vals[mask], minlength=g)   # sums of small integers: exact

    def fmax(vals, mask):
        out = np.zeros(g, dtype=f64)
        np.maximum.at(out, cr[mask], vals[mask])
        return out

    def imin_or(vals, mask, has):
        out = np.full(g, np.iinfo(np.int64).max, dtype=np.int64)
        np.minimum.at(out, cr[mask], vals[mask])
        res = np.zeros(g, dtype=f64)
        res[has] = out[has] / SPAN
        return res

    n_enemy = count(enemy)
    lvl5 = level / LEVEL_SCALE
    noncap = count(own & ~is_own_cap)
    noncap_conn = count(own & ~is_own_cap & conn)
    conn_frac = np.zeros(g, dtype=f64)
    nz = noncap > 0
    conn_frac[nz] = noncap_conn[nz] / noncap[nz]
    oc_any = count(m_oc) > 0
    held_any = count(held) > 0
    capitals_d = imin_or(D_ec[cr, ct], m_oc, h_ec & oc_any)
    enemy_city_d = imin_or(D_en[cr, ct], held, h_en & held_any)
    S = np.stack([
        n_own / CITY_COUNT_SCALE, n_enemy / CITY_COUNT_SCALE,
        isum(lvl_i, own) / LEVEL_SUM_SCALE, isum(lvl_i, enemy) / LEVEL_SUM_SCALE,
        fmax(lvl5, held), fmax(lvl5, m_ec),
        (count(m_ec) > 0).astype(f64), held_any.astype(f64), (count(enemy & is_own_cap) > 0).astype(f64),
        (count(own & is_enemy_cap) > 0).astype(f64),
        count(occ_enemy) / COUNT_SCALE, count(own & (occ_enemy | (adj_enemy > 0))) / COUNT_SCALE,
        count(occ_us) / COUNT_SCALE, count(own & wall) / COUNT_SCALE, count(enemy & wall) / COUNT_SCALE,
        count(own & near) / COUNT_SCALE, conn_frac, capitals_d, enemy_city_d,
        isum(lvl_i + is_own_cap, own & ~occ_enemy) / INCOME_SCALE,
        isum(np.maximum(0, lvl_i + 1 - homed), own) / CAPACITY_SCALE,
        isum(lvl_i + 1, enemy) / CAPACITY_SCALE], axis=1)
    scalars = np.minimum(2.0, np.maximum(-2.0, S)).astype(np.float32)

    # --- legal columns, per engine move row ----------------------------------------------------------------------
    # per-city lookups (float32, as legacy's assignment into its float32 array); row nc is the all-zero "no city"
    tgt_tab = np.zeros((nc + 1, 7), dtype=np.float32)
    tgt_tab[:nc, 0] = own
    tgt_tab[:nc, 1] = enemy
    tgt_tab[:nc, 2] = is_own_cap
    tgt_tab[:nc, 3] = is_enemy_cap
    tgt_tab[:nc, 4] = lv
    tgt_tab[:nc, 5] = wall
    tgt_tab[:nc, 6] = occ_enemy | occ_us
    act_tab = np.zeros((nc + 1, 6), dtype=np.float32)
    act_tab[:nc, 0] = np.where(own, lv, 0.0)
    act_tab[:nc, 1] = own & is_own_cap
    act_tab[:nc, 2] = np.where(own, frac, 0.0)
    act_tab[:nc, 3] = occ_enemy
    act_tab[:nc, 4] = np.where(own, adj, 0.0)
    act_tab[:nc, 5] = np.where(own, units_frac, 0.0)
    own_ext = np.r_[own, False]

    if move_rows is None:
        pick = None
        legal_off = all_lo
    else:
        move_rows = np.asarray(move_rows, dtype=np.int64)
        legal_off = np.asarray(move_rows_off, dtype=np.int64)
        per = np.diff(legal_off)
        if (move_rows < 0).any() or (move_rows >= np.repeat(all_n, per)).any():
            raise IndexError("cities kernel: a legal raw_row is outside its slot's move rows")
        pick = np.repeat(all_lo[:-1], per) + move_rows

    def at(a):
        return a if pick is None else a[pick]

    n_rows = len(mv) if pick is None else len(pick)
    L = np.zeros((n_rows, N_LEGAL), dtype=np.float32)
    if n_rows:
        base = at(rslot) * NT
        nowhere = g * NT                      # cid[nowhere] == -1
        t_ = at(tgt)
        L[:, 0:7] = tgt_tab[cid[np.where(t_ >= 0, base + t_, nowhere)]]
        ua = at(unit_act)
        s_ = at(src)
        c_src = cid[np.where(ua, base + np.maximum(s_, 0), nowhere)]
        L[:, 7:9] = tgt_tab[c_src, 0:2]
        m = ua & at(is_mv) & h_en[at(rslot)]
        if m.any():
            de = D_en.reshape(-1)
            diff = de[base[m] + s_[m]] - de[base[m] + t_[m]]
            L[m, 15] = np.maximum(-1.0, np.minimum(1.0, diff / 2.0))
        c_ = at(ctile)
        c_city = cid[np.where(~ua & at(city_act) & (c_ >= 0), base + np.maximum(c_, 0), nowhere)]
        c_city = np.where(own_ext[c_city], c_city, nc)
        L[:, 9:15] = act_tab[c_city]

    return CitiesBatch(planes=P.reshape(g, N_PLANES, SIZE, SIZE), scalars=scalars, legal=L, legal_off=legal_off,
                       ok=ok)


# --- kernels --------------------------------------------------------------------------------------------------------

def engine_names_of(ctx) -> dict:
    """The engine's names for a tick: ctx.extras["engine_names"], the tick's `names`, a SlotGame's, else the
    installed engine's (polybots_env.engine_names)."""
    names = (ctx.extras or {}).get("engine_names") if ctx is not None else None
    if names is None:
        names = getattr(getattr(ctx, "tick", None), "names", None)
    if names is None and getattr(ctx, "games", None) is not None:
        try:
            names = next(iter(ctx.games.values() if isinstance(ctx.games, dict) else ctx.games)).names
        except (StopIteration, AttributeError, TypeError):
            names = None
    if names is None:
        names = _installed_engine_names()
    return names


_INSTALLED_NAMES: Optional[dict] = None


def _installed_engine_names() -> dict:
    """The installed engine's names, computed once per process (a fresh dict per tick would also add one
    permanent _Layout._by_id entry per call)."""
    global _INSTALLED_NAMES
    if _INSTALLED_NAMES is None:
        from pol_env.Tribes.py import polybots_env as pe

        _INSTALLED_NAMES = pe.engine_names(pe.import_engine())
    return _INSTALLED_NAMES


def _csr_rows(ctx, out, sel):
    """(feats row indices, raw_row, per-selected-slot offsets) for the slots `sel`, or None without a LegalCSR."""
    legal = getattr(ctx, "legal", None)
    if legal is None or out.feats is None:
        return None
    r = out.rows(sel)
    idx, lo, _ = _ranges(np.asarray(legal.offsets, dtype=np.int64), r)
    return idx, np.asarray(legal.raw_row, dtype=np.int64)[idx], lo


def write_outputs(res: CitiesBatch, out, rows: np.ndarray, csr, mask: np.ndarray) -> None:
    """Write the slots of `mask` (bool over the selection) into the preallocated outputs."""
    if not mask.any():
        return
    r = rows[mask]
    OBS_PLANES, OBS_SCALARS = _obs_slices(res.planes.shape[-1])
    if out.obs is not None:
        out.obs[r, OBS_PLANES] = res.planes[mask].reshape(int(mask.sum()), -1)
        out.obs[r, OBS_SCALARS] = res.scalars[mask]
    if csr is not None and out.feats is not None:
        idx, _, lo = csr
        per = np.diff(lo)
        keep = np.repeat(mask, per)
        out.feats[idx[keep], FEAT_COLS] = res.legal[keep]


class CitiesVec:
    name = NAME
    impl = "vec"

    def __call__(self, ctx, sel, out) -> np.ndarray:
        sel = np.asarray(sel, dtype=np.int64)
        csr = _csr_rows(ctx, out, sel)
        if csr is None:
            res = compute_batch(ctx.tick, sel, engine_names_of(ctx))
        else:
            res = compute_batch(ctx.tick, sel, engine_names_of(ctx), move_rows=csr[1], move_rows_off=csr[2])
        write_outputs(res, out, out.rows(sel), csr, res.ok)
        return res.ok


def slot_turn(tick, i: int, names: dict, size=None):
    """The mover's turn of slot i as EngineGame.turn() builds it, from a TickArrays-like tick."""
    if size is None:
        size = spec.side_of(np.shape(tick.tiles)[-1])
    off = np.asarray(tick.moves_off)
    a, b = int(off[i]), int(off[i + 1])
    previews = getattr(tick, "previews", None)
    return SimpleNamespace(game=f"slot{i}", seat=int(np.asarray(tick.scalars)[i][0]), size=int(size),
                           tiles=np.asarray(tick.tiles)[i], scalars=np.asarray(tick.scalars)[i],
                           players=np.asarray(tick.players)[i], tech=np.asarray(tick.tech)[i],
                           moves=np.asarray(tick.moves)[a:b],
                           previews=(np.asarray(previews)[a:b] if previews is not None
                                     else np.zeros((b - a, 4), np.int16)),
                           names=names)


def legacy_slot(turn) -> tuple:
    """The oracle on one turn: (cities.compute output, Translation)."""
    tr = ab.translate(turn, 0)
    return legacy_cities.compute(_pbx.Ctx(turn=turn, tr=tr, turns_ended=0, memory=None)), tr


class CitiesLegacy:
    """The oracle per slot (translate + polybots_extra.cities.compute), written through the same outputs."""
    name = NAME
    impl = "legacy"

    def __call__(self, ctx, sel, out) -> np.ndarray:
        sel = np.asarray(sel, dtype=np.int64)
        names = engine_names_of(ctx)
        rows = out.rows(sel)
        legal = getattr(ctx, "legal", None)
        OBS_PLANES, OBS_SCALARS = _obs_slices(spec.side_of(np.shape(ctx.tick.tiles)[-1]))
        for j, s in enumerate(sel.tolist()):
            games = getattr(ctx, "games", None)
            turn = None
            if games is not None:
                try:
                    turn = games[s].turn()
                except (KeyError, IndexError, TypeError, AttributeError):
                    turn = None
            if turn is None:
                turn = slot_turn(ctx.tick, s, names)
            res, tr = legacy_slot(turn)
            r = int(rows[j])
            if out.obs is not None:
                out.obs[r, OBS_PLANES] = np.asarray(res["planes"], np.float32).reshape(-1)
                out.obs[r, OBS_SCALARS] = res["scalars"]
            if legal is not None and out.feats is not None:
                a, b = int(legal.offsets[r]), int(legal.offsets[r + 1])
                inv = {int(e): k for k, e in enumerate(tr.arena_index)}
                for q in range(a, b):
                    k = inv.get(int(legal.raw_row[q]))
                    if k is None:
                        # Precondition: the LegalCSR catalog is a subset of translate's legal rows. The vec kernel
                        # would still compute values for such a row; fail loudly here rather than disagree silently.
                        raise ValueError(f"pbx.cities legacy: slot {s} LegalCSR raw_row {int(legal.raw_row[q])} "
                                         "is not in translate's arena_index (catalog must be a subset of tr.legal)")
                    out.feats[q, FEAT_COLS] = res["legal"][k]
        return np.ones(len(sel), dtype=bool)


def register() -> None:
    K.register(NAME, "vec", CitiesVec)
    if not K.registered(NAME, "legacy"):
        K.register(NAME, "legacy", CitiesLegacy)


register()
