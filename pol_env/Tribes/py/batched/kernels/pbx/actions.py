"""Kernel M5e, polybots_extra group `actions`: a `vec` port of `polybots_extra/actions.py` (plan section 4, M5e).

The legacy group runs once per decision: `arena_bot.translate` builds the legal list as Python dicts, then
`actions.compute` walks it. This port computes the same planes, scalars and legal rows for many slots at once from
the engine arrays alone (`TickArrays.tiles / scalars / moves_off / moves`), with no translation:

1. Every engine move row of every selected slot is classified into our legal type with the same if/elif chain as
   `arena_bot.translate_moves` (one `np.select`), so the legal set and its order (ascending engine row) are those
   of `tr.legal` / `tr.arena_index`.
2. Board masks (explored, city / village / ruin, enemy units, roads) are built per slot as [g, 121] arrays in
   engine tile order (y * 11 + x); the outputs are written in the legacy [x][y] order through `spec.TRANSPOSE`.
3. Each feature uses the legacy dtype path: integers first (counts, gains, Chebyshev distances), then float64 where
   legacy divides Python numbers or numpy float64, then the cast to float32 at the same point; the float32
   expressions (star cost, stars after, tiles revealed) are evaluated in float32 with the same constants.
   The Chebyshev distance to the nearest member of a set is an exact integer transform (row distances by two
   sweeps, then the min over rows of max(|dy|, row distance)) evaluated only at the distinct (slot, tile) pairs the
   MOVE rows need, instead of the legacy [5, 2m, 121] min. The tiles a move reveals are a float32 product with the
   0/1 neighbourhood matrix, as legacy (`actions.py:331`): every partial sum is an integer <= 25, so the result is
   exact in any summation order. The "divide by zero encountered in matmul" warnings legacy shows there come from
   the BLAS's floating-point flags and never reach the values; legacy's and this kernel's outputs are finite on every
   golden-trace and fuzz state (the tests assert it).

`ok` is False only for a slot whose mover owns more than `MAX_OWNED_CITIES` visible cities: translate then drops the
actions of the hidden cities (`arena_bot._cap_owned_cities`), which this port does not model, so the dispatcher
reruns those slots with the legacy kernel (so does a translated row with a tile index past the board, which
legacy would wrap or fail on and which the engine never produces). With a LegalCSR, a CSR row whose engine row is not one of the slot's
translated rows also makes the slot not ok.

    planes, scalars, legal, ok = compute_batch(ctx, sel)          # legal rows: tr.legal order, see PbxActions
    res = compute_batch(ctx, sel); res.legal_off, res.legal_row  # offsets and engine row of each legal row

Importing this module registers `pbx.actions` = vec (and a per-slot legacy kernel when no other module registered
one), see docs/batched-pipeline/m5e-pbx-actions.md.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Optional

import numpy as np

from pol_env.Tribes.py import polybots_extra as _pbx
from pol_env.Tribes.py.batched import kernels as K
from pol_env.Tribes.py.batched import spec
from pol_env.Tribes.py.polybots_extra import actions as A
from tools import arena_bot as ab

NAME = "pbx.actions"
GROUP = "actions"
SIZE = spec.BOARD
AREA = SIZE * SIZE
N_PLANES, N_SCALARS, N_LEGAL = len(A.PLANES), len(A.SCALARS), len(A.LEGAL)

# --- where the group sits in the observation and the legal columns ------------------------------------------------


def _group_offsets():
    p = s = l = 0
    for m in _pbx.group_modules():
        if m.__name__.rsplit(".", 1)[-1] == GROUP:
            return p, s, l
        p, s, l = p + len(m.PLANES), s + len(m.SCALARS), l + len(m.LEGAL)
    raise KeyError(GROUP)  # pragma: no cover


_P0, _S0, _L0 = _group_offsets()
OBS_PLANES = slice(spec.PBX_OBS.start + _P0 * AREA, spec.PBX_OBS.start + (_P0 + N_PLANES) * AREA)
OBS_SCALARS = slice(spec.PBX_SCALARS.start + _S0, spec.PBX_SCALARS.start + _S0 + N_SCALARS)
LEGAL_COLS = slice(spec.LEGAL_PBX.start + _L0, spec.LEGAL_PBX.start + _L0 + N_LEGAL)


def _obs_slices(side: int):
    """(OBS_PLANES, OBS_SCALARS) on a side x side board (veckernel); the module's are the 11x11 ones."""
    sp = spec.Spec(side)
    return (slice(sp.pbx_obs.start + _P0 * sp.nt, sp.pbx_obs.start + (_P0 + N_PLANES) * sp.nt),
            slice(sp.pbx_scalars.start + _S0, sp.pbx_scalars.start + _S0 + N_SCALARS))

# --- our legal types, in translate_moves' branch order -------------------------------------------------------------

TYPES = ("END_TURN", "MOVE", "CONVERT", "ATTACK", "DISBAND", "HEAL_OTHERS", "BREAK_PEACE", "BUILD_ROAD", "DESTROY",
         "BURN_FOREST", "CAPTURE", "SPAWN", "RESEARCH_TECH", "RECOVER", "MAKE_VETERAN", "EXAMINE", "LEVEL_UP",
         "RESOURCE_GATHERING", "BUILD")
T = {t: i for i, t in enumerate(TYPES)}
N_TYPES = len(TYPES)
SKIP = -1
_PRICED = np.zeros(N_TYPES, bool)   # types whose star_cost is max(0, price); the others have 0
for _t in ("BUILD_ROAD", "BURN_FOREST", "SPAWN", "RESEARCH_TECH", "RESOURCE_GATHERING", "BUILD"):
    _PRICED[T[_t]] = True

_LI = {n: i for i, n in enumerate(A.LEGAL)}
_SI = {n: i for i, n in enumerate(A.SCALARS)}
_TOWARD = np.array([_LI[n] for n in ("move_toward_enemy", "move_toward_enemy_city", "move_toward_village",
                                     "move_toward_ruin", "move_toward_unexplored")])
_STAT_LO, _STAT_HI = _LI["new_unit_attack"], _LI["new_unit_hp"] + 1
# legal type index -> scalar column and scale of its count (TYPE_SCALE; END_TURN has none)
_TYPE_COUNT = [(T[t], _SI[f"n_{t.lower()}"], float(s)) for t, s in A.TYPE_SCALE]

# --- option tables (built from the oracle's own dicts) -------------------------------------------------------------

OPT_N = 256


def _table(d, fill, dtype):
    out = np.full(OPT_N, fill, dtype=dtype)
    for k, v in d.items():
        if 0 <= int(k) < OPT_N:
            out[int(k)] = v
    return out


_IN_UNIT = _table({k: True for k in ab.UNIT_TO_OURS}, False, bool)
_IN_TECH = _table({k: True for k, v in ab.TECH_TO_OURS.items() if v != "DIPLOMACY"}, False, bool)
_IN_TECH_DIPLO = _table({k: True for k in ab.TECH_TO_OURS}, False, bool)  # DIPLOMACY_TECH=1 (CHANGELOG 157)
_IN_REWARD = _table({k: True for k in ab.REWARD_TO_OURS}, False, bool)
_IN_HARVEST = _table({k: True for k in ab.HARVEST_TO_RESOURCE}, False, bool)
_IN_BUILDING = _table({k: True for k in ab.IMPROVEMENT_TO_BUILDING}, False, bool)
# POLYVISION_POLYBOTS_MONUMENTS=1: monument Build options are BUILD rows too (translate's buildings; CHANGELOG 155)
_IN_BUILDING_BY = {False: _IN_BUILDING,
                   True: _table({k: True for k in ab.IMPROVEMENT_TO_BUILDING_WITH_MONUMENTS}, False, bool)}
_POP_FLAT = _table(A.POP_FLAT, 0, np.int64)
_UP_BASE = _table({b: base for b, (base, per) in A.UPGRADES.items()}, -1, np.int64)
_UP_PER = _table({b: per for b, (base, per) in A.UPGRADES.items()}, 0, np.int64)
_FEED_BLD = _table({base: b for base, (b, per) in A.FEEDS.items()}, -9, np.int64)
_FEED_PER = _table({base: per for base, (b, per) in A.FEEDS.items()}, 0, np.int64)


def _spawn_stats():
    stats = np.zeros((OPT_N, _STAT_HI - _STAT_LO), np.float32)
    has = np.zeros(OPT_N, bool)
    for opt, name in ab.UNIT_TO_OURS.items():
        row = A._UNIT_STAT_ROWS.get(A.OUR_NAME_TO_KIND.get(name, -1))
        if row is not None and 0 <= opt < OPT_N:
            stats[opt] = np.asarray(row, dtype=np.float64).astype(np.float32)   # python floats -> float32
            has[opt] = True
    return stats, has


def _research_tables():
    tier = np.zeros(OPT_N, np.float32)
    unlocks = np.zeros(OPT_N, bool)
    stats = np.zeros((OPT_N, _STAT_HI - _STAT_LO), np.float32)
    for opt, name in ab.TECH_TO_OURS.items():
        if not 0 <= opt < OPT_N:
            continue
        tier[opt] = np.float32(A.TECH_TIER.get(name, 0) / 3.0)
        kind = A.TECH_UNLOCKS.get(name)
        if kind is not None:
            unlocks[opt] = True
            stats[opt] = np.asarray(A._UNIT_STAT_ROWS[kind], dtype=np.float64).astype(np.float32)
    return tier, unlocks, stats


_SPAWN_STATS, _SPAWN_HAS = _spawn_stats()
_TECH_TIER, _TECH_UNLOCKS, _TECH_STATS = _research_tables()

# n_legal_log with math.log1p (np.log1p may differ in the last bit)
_LOG_N = 4096
_LOG_TABLE = np.array([min(math.log1p(n) / A.LEGAL_LOG_SCALE, A.CLIP) for n in range(_LOG_N)], np.float64)

# --- board tables (engine tile order e = y * SIZE + x) --------------------------------------------------------------


def _neighbours(radius: int, SIZE: int = SIZE) -> np.ndarray:
    """[AREA, (2r+1)^2] engine tiles within Chebyshev `radius` of each tile (itself included), -1 off the board."""
    AREA = SIZE * SIZE
    out = np.full((AREA, (2 * radius + 1) ** 2), -1, np.int64)
    for e in range(AREA):
        y, x = divmod(e, SIZE)
        j = 0
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                if 0 <= x + dx < SIZE and 0 <= y + dy < SIZE:
                    out[e, j] = (y + dy) * SIZE + (x + dx)
                j += 1
    return out


_NB1 = _neighbours(1)
_ey, _ex = np.divmod(np.arange(AREA), SIZE)
_DIST = np.maximum(np.abs(_ex[:, None] - _ex[None, :]), np.abs(_ey[:, None] - _ey[None, :])).astype(np.int16)
_TR = np.asarray(spec.TRANSPOSE, dtype=np.int64)   # engine e -> obs k = x * SIZE + y (its own inverse)
_TILE = np.arange(AREA, dtype=np.int64)
_USED_PLANES = ("explored", "improvement", "owner", "ruling_city", "improvement_level", "city_progress", "capital_of",
                "unit_kind", "unit_owner", "terrain", "road")


@dataclass
class PbxActions:
    """The group's output for g slots. Legal rows are every slot's translated legal list (tr.legal order),
    concatenated: rows legal_off[i]:legal_off[i+1] belong to selected slot i and legal_row is each row's engine
    move row (tr.arena_index). Iterating gives the interface's 4-tuple (planes, scalars, legal, ok)."""
    planes: np.ndarray      # float32[g, 7, 11, 11]  ([x][y])
    scalars: np.ndarray     # float32[g, 26]
    legal: np.ndarray       # float32[R, 27]
    ok: np.ndarray          # bool[g]
    legal_off: np.ndarray   # int64[g + 1]
    legal_row: np.ndarray   # int64[R]
    legal_type: np.ndarray  # int8[R] index into TYPES

    def __iter__(self):
        return iter((self.planes, self.scalars, self.legal, self.ok))

    def gather(self, offsets: np.ndarray, raw_row: np.ndarray):
        """Legal rows in the order of a CSR over the same g slots (`offsets` int64[g+1], `raw_row` engine move
        rows): (float32[R', 27], found bool[g]); a slot with a CSR row that is not one of its translated rows is
        not found (its rows are zero)."""
        offsets = np.asarray(offsets, dtype=np.int64)
        raw_row = np.asarray(raw_row, dtype=np.int64)
        g = len(self.ok)
        cnt = np.diff(offsets)
        slot = np.repeat(np.arange(g, dtype=np.int64), cnt)
        my_slot = np.repeat(np.arange(g, dtype=np.int64), np.diff(self.legal_off))
        span = int(max(self.legal_row.max(initial=0), raw_row.max(initial=0))) + 1
        keys = my_slot * span + self.legal_row          # ascending: slots in order, rows ascending in a slot
        want = slot * span + raw_row
        pos = np.searchsorted(keys, want)
        pos_c = np.minimum(pos, max(len(keys) - 1, 0))
        hit = (pos < len(keys)) & (keys[pos_c] == want) if len(keys) else np.zeros(len(want), bool)
        out = np.zeros((len(want), N_LEGAL), np.float32)
        out[hit] = self.legal[pos_c[hit]]
        found = np.ones(g, bool)
        found[slot[~hit]] = False
        return out, found


_NAMES_CACHE: dict = {}


def default_names() -> dict:
    if "names" not in _NAMES_CACHE:
        from pol_env.Tribes.py import polybots_env as pe

        _NAMES_CACHE["names"] = pe.engine_names(pe.import_engine())
    return _NAMES_CACHE["names"]


def ctx_names(ctx) -> dict:
    names = (getattr(ctx, "extras", None) or {}).get("engine_names")
    if names is None:
        names = getattr(ctx.tick, "names", None)
    return names if names is not None else default_names()


def _box(mask: np.ndarray, radius: int) -> np.ndarray:
    """[g, AREA] 0/1 -> int64 count over each tile's Chebyshev `radius` neighbourhood (off-board tiles count 0).
    A float32 product with the 0/1 neighbourhood matrix: every partial sum is an integer <= 25, so it is exact in
    any summation order (the BLAS may raise spurious floating-point flags, as at actions.py:331; they are ignored)."""
    near = _board(spec.side_of(mask.shape[-1])).NEAR[radius]   # the board side's (veckernel)
    with np.errstate(all="ignore"):
        return (mask.astype(np.float32) @ near).astype(np.int64)


_AXIS = np.arange(SIZE)
_NEAR = {r: (_DIST <= r).astype(np.float32) for r in (1, 2)}       # symmetric 0/1 neighbourhood matrices
_AD8 = np.abs(_AXIS[:, None] - _AXIS[None, :]).astype(np.int8)   # |a - b| on one axis
_FAR8 = 100
_BOARDS = {}


def _board(side: int) -> SimpleNamespace:
    """The board tables above for one side (veckernel), cached; `_board(11)` holds the module's own arrays."""
    side = int(side)
    hit = _BOARDS.get(side)
    if hit is not None:
        return hit
    if side == SIZE:
        hit = SimpleNamespace(SIZE=SIZE, AREA=AREA, NB1=_NB1, DIST=_DIST, TR=_TR, TILE=_TILE, NEAR=_NEAR, AD8=_AD8)
    else:
        if side > 120:
            raise ValueError(f"pbx.actions: a {side}x{side} board (int8 row distances need side <= 120)")
        area = side * side
        ey, ex = np.divmod(np.arange(area), side)
        dist = np.maximum(np.abs(ex[:, None] - ex[None, :]), np.abs(ey[:, None] - ey[None, :])).astype(np.int16)
        axis = np.arange(side)
        hit = SimpleNamespace(SIZE=side, AREA=area, NB1=_neighbours(1, side), DIST=dist,
                              TR=np.asarray(spec.Spec(side).transpose, dtype=np.int64),
                              TILE=np.arange(area, dtype=np.int64),
                              NEAR={r: (dist <= r).astype(np.float32) for r in (1, 2)},
                              AD8=np.abs(axis[:, None] - axis[None, :]).astype(np.int8))
    _BOARDS[side] = hit
    return hit


def _row_distance(sets: np.ndarray) -> np.ndarray:
    """[n, S, AREA] bool -> int8[n, 11 (x), S, 11 (y)]: distance along each row y from x to the nearest member in
    that row (_FAR8 where the row has none); two exact sweeps. Board distances are <= 10, so int8 holds them and
    _FAR8 + 1; only differences of two distances of the same set are used, and an empty set gives _FAR8 at both
    ends (difference 0, as legacy's 1000 - 1000)."""
    n, s = sets.shape[:2]
    SIZE = spec.side_of(sets.shape[2])
    f = np.where(sets, np.int8(0), np.int8(_FAR8)).reshape(n, s, SIZE, SIZE)
    one = np.int8(1)
    for x in range(1, SIZE):
        np.minimum(f[..., x], f[..., x - 1] + one, out=f[..., x])
    for x in range(SIZE - 2, -1, -1):
        np.minimum(f[..., x], f[..., x + 1] + one, out=f[..., x])
    return np.ascontiguousarray(f.transpose(0, 3, 1, 2))


def _nearest_at(row: np.ndarray, which: np.ndarray, tile: np.ndarray) -> np.ndarray:
    """Chebyshev distance from engine `tile` to the nearest member of each set of slot `which` (int64[Q, S]), exact:
    min over rows qy of max(|py - qy|, the row distance at px); _FAR8 for an empty set."""
    bd = _board(row.shape[1])
    py, px = np.divmod(tile, bd.SIZE)
    vals = row[which, px]                                              # [Q, S, 11 (qy)]
    return np.maximum(bd.AD8[py][:, None, :], vals).min(axis=2).astype(np.int64)


def _distinct_per_slot(slot: np.ndarray, tile: np.ndarray, g: int, AREA: int = AREA) -> np.ndarray:
    """int64[g]: the number of distinct tiles per slot (AREA: the board's tile count)."""
    hit = np.zeros(g * AREA, bool)
    hit[slot * AREA + tile] = True
    return hit.reshape(g, AREA).sum(axis=1)


def compute_arrays(tiles, scalars, moves_off, moves, sel, names) -> PbxActions:
    sel = np.asarray(sel, dtype=np.int64).reshape(-1)
    g = len(sel)
    P = {n: i for i, n in enumerate(names["tile_planes"])}
    SF = list(names["scalar_fields"])
    MF = {n: i for i, n in enumerate(names["move_fields"])}
    KD = {str(k): int(v) for k, v in names["kinds"].items()}

    tiles = np.asarray(tiles)
    # the board side (veckernel): its own tables; on the coach board the module's 11x11 ones
    bd = _board(spec.side_of(tiles.shape[-1]))
    SIZE, AREA, _DIST, _NB1, _TILE, _TR = bd.SIZE, bd.AREA, bd.DIST, bd.NB1, bd.TILE, bd.TR
    if tiles.shape[1:] != (len(P), AREA):
        raise ValueError(f"tiles of shape {tiles.shape[1:]}, expected {(len(P), AREA)}")
    used = [P[n] for n in _USED_PLANES]
    tl = tiles[sel[:, None], np.asarray(used)]          # [g, len(_USED_PLANES), AREA], the tiles' own dtype
    U = {n: i for i, n in enumerate(_USED_PLANES)}
    sc = np.asarray(scalars)[sel].astype(np.int64)
    me = sc[:, SF.index("viewer")]
    stars = sc[:, SF.index("stars")]

    def pl(n):
        return tl[:, U[n]]                                # integer planes, compared or widened where summed

    explored = pl("explored") == 1
    imp, owner, ruling = pl("improvement"), pl("owner"), pl("ruling_city")
    level, progress, capital = pl("improvement_level"), pl("city_progress"), pl("capital_of")
    ukind, uowner = pl("unit_kind"), pl("unit_owner")
    cgm = (imp == ab.IMPROVEMENT_CITY) & (owner > 0) & ((ruling < 0) | (ruling == _TILE))
    city_mask = explored & cgm
    village = explored & (imp == ab.IMPROVEMENT_CITY) & ~city_mask
    ruin = explored & (imp == ab.IMPROVEMENT_RUIN)
    mine_owner = owner == me[:, None]
    enemy_units = explored & (ukind > 0) & (uowner > 0) & (uowner != me[:, None])
    enemy_city = city_mask & ~mine_owner
    imp_m = np.where(explored, imp, 0)
    rul_m = np.where(explored, ruling, -1)
    ok = (city_mask & mine_owner).sum(axis=1) <= ab.MAX_OWNED_CITIES

    # --- every move row of the selection ---
    off = np.asarray(moves_off, dtype=np.int64)
    mv = np.asarray(moves)
    starts = off[sel]
    cnt = off[sel + 1] - starts
    total = int(cnt.sum())
    slot_m = np.repeat(np.arange(g, dtype=np.int64), cnt)
    first = np.repeat(np.cumsum(cnt) - cnt, cnt)
    ridx = np.arange(total, dtype=np.int64) - first
    rows = mv[np.repeat(starts, cnt) + ridx].astype(np.int64) if total else np.zeros((0, len(MF)), np.int64)
    kind, src, dst = rows[:, MF["kind"]], rows[:, MF["source"]], rows[:, MF["target"]]
    opt, price = rows[:, MF["option"]], np.maximum(rows[:, MF["price"]], 0)
    src_ok, dst_ok = src >= 0, dst >= 0
    teff = np.where(dst_ok, dst, src)                     # translate's (tx, ty): dst, else src, else none
    teff_ok = teff >= 0
    oob = (src >= AREA) | (dst >= AREA)
    teff_c = np.clip(teff, 0, AREA - 1)
    src_c = np.clip(src, 0, AREA - 1)
    dst_c = np.clip(dst, 0, AREA - 1)
    rul_teff = np.where(teff_ok, ruling[slot_m, teff_c], -1)
    uk_src = np.where(src_ok, ukind[slot_m, src_c], 0)
    opt_ok = (opt >= 0) & (opt < OPT_N)
    opt_c = np.clip(opt, 0, OPT_N - 1)

    def k(name):
        return kind == KD[name] if name in KD else np.zeros(total, bool)

    build = k("Build")
    attack = k("Attack") & src_ok & dst_ok
    destroy = k("Destroy")
    conds = [
        (k("EndTurn"), T["END_TURN"]),
        (k("Move") & src_ok & dst_ok, T["MOVE"]),
        (attack & (uk_src == ab.UNIT_MIND_BENDER), T["CONVERT"]),
        (attack, T["ATTACK"]),
        (k("Disband") & src_ok, T["DISBAND"]),
        (k("HealOthers") & src_ok, T["HEAL_OTHERS"]),
        (k("BreakPeace"), T["BREAK_PEACE"]),
        (build & dst_ok & (opt == ab.IMPROVEMENT_ROAD), T["BUILD_ROAD"]),
        (destroy & teff_ok & (rul_teff >= 0), T["DESTROY"]),
        (build & (opt == ab.IMPROVEMENT_BURN_FOREST) & teff_ok & (rul_teff >= 0), T["BURN_FOREST"]),
        (k("Capture") & src_ok, T["CAPTURE"]),
        (k("Train") & opt_ok & _IN_UNIT[opt_c] & (src_ok | dst_ok), T["SPAWN"]),
        (k("Research") & opt_ok & (_IN_TECH_DIPLO if ab.diplomacy_tech_enabled() else _IN_TECH)[opt_c],
         T["RESEARCH_TECH"]),
        (k("Recover") & src_ok, T["RECOVER"]),
        (k("Promote") & src_ok, T["MAKE_VETERAN"]),
        (k("ExamineRuins") & src_ok, T["EXAMINE"]),
        (k("CityReward") & opt_ok & _IN_REWARD[opt_c] & teff_ok, T["LEVEL_UP"]),
        (build & dst_ok & opt_ok & _IN_HARVEST[opt_c] & (rul_teff >= 0), T["RESOURCE_GATHERING"]),
        (build & dst_ok & opt_ok & _IN_BUILDING_BY[ab.monuments_enabled()][opt_c] & (rul_teff >= 0),
         T["BUILD"]),
    ]
    typ_all = np.select([c for c, _ in conds], [v for _, v in conds], SKIP) if total else np.zeros(0, np.int64)
    keep = typ_all >= 0
    # a translated row with a tile off the board: legacy would fail or wrap; leave the slot to it
    bad = np.zeros(g, bool)
    np.logical_or.at(bad, slot_m[keep & oob], True)
    ok &= ~bad

    sl = slot_m[keep]
    typ = typ_all[keep]
    L = len(typ)
    s_e, d_e, t_e = src_c[keep], dst_c[keep], teff_c[keep]
    o_l, oc_l, ook_l = opt[keep], opt_c[keep], opt_ok[keep]
    cost = np.where(_PRICED[typ], price[keep], 0)
    n = np.bincount(sl, minlength=g)
    legal_off = np.zeros(g + 1, np.int64)
    np.cumsum(n, out=legal_off[1:])

    feats = np.zeros((L, N_LEGAL), np.float32)
    planes = np.zeros((g, N_PLANES, AREA), np.float32)
    S = np.zeros((g, N_SCALARS), np.float64)
    LI, SI = _LI, _SI

    # --- star cost (float32, as legacy) ---
    costs = cost.astype(np.float32)
    inv = (1.0 / np.maximum(stars, 1)).astype(np.float32)
    feats[:, LI["star_cost_frac"]] = np.minimum(costs * inv[sl], np.float32(1.0))
    feats[:, LI["stars_after"]] = np.maximum(np.minimum((stars.astype(np.float32)[sl] - costs)
                                                        * np.float32(1.0 / A.STAR_SCALE), np.float32(A.CLIP)),
                                             np.float32(-1.0))

    d_k = _TR[d_e]
    s_k = _TR[s_e]
    is_att = (typ == T["ATTACK"]) | (typ == T["CONVERT"])
    is_mv = typ == T["MOVE"]
    planes[:, 0] = np.minimum(np.bincount(sl[is_att] * AREA + d_k[is_att], minlength=g * AREA).reshape(g, AREA)
                              / A.TILE_COUNT_SCALE, A.CLIP)
    planes[:, 2] = np.minimum(np.bincount(sl[is_mv] * AREA + d_k[is_mv], minlength=g * AREA).reshape(g, AREA)
                              / A.TILE_COUNT_SCALE, A.CLIP)
    road = typ == T["BUILD_ROAD"]
    planes[sl[road], 6, d_k[road]] = 1.0

    # --- capture ---
    cap = typ == T["CAPTURE"]
    if cap.any():
        cs, ce = sl[cap], t_e[cap]
        planes[cs, 1, _TR[ce]] = 1.0
        enemy = cgm[cs, ce] & city_mask[cs, ce] & (owner[cs, ce] != me[cs])
        ci = np.flatnonzero(cap)
        feats[ci[enemy], LI["capture_enemy_city"]] = 1.0
        feats[ci[enemy & (capital[cs, ce] == owner[cs, ce])], LI["capture_enemy_capital"]] = 1.0
        feats[ci[~enemy & village[cs, ce]], LI["capture_village"]] = 1.0

    # --- spawn ---
    spawn = typ == T["SPAWN"]
    if spawn.any():
        si = np.flatnonzero(spawn)
        city = np.where(src_ok[keep][si], s_e[si], d_e[si])
        planes[sl[si], 5, _TR[city]] = 1.0
        has = _SPAWN_HAS[oc_l[si]] & ook_l[si]
        feats[si[has], _STAT_LO:_STAT_HI] = _SPAWN_STATS[oc_l[si[has]]]

    # --- research ---
    res = np.flatnonzero(typ == T["RESEARCH_TECH"])
    if len(res):
        feats[res, LI["research_tier"]] = _TECH_TIER[oc_l[res]]
        un = res[_TECH_UNLOCKS[oc_l[res]]]
        feats[un, LI["research_unlocks_unit"]] = 1.0
        feats[un, _STAT_LO:_STAT_HI] = _TECH_STATS[oc_l[un]]

    # --- growth: BUILD, RESOURCE_GATHERING, DESTROY, LEVEL_UP ---
    n_levelup = np.zeros(g, np.int64)
    max_gain = np.zeros(g, np.int64)
    gi = np.flatnonzero((typ == T["BUILD"]) | (typ == T["RESOURCE_GATHERING"]) | (typ == T["DESTROY"])
                        | (typ == T["LEVEL_UP"]))
    if len(gi):
        gs, gt, gty = sl[gi], t_e[gi], typ[gi]
        lvl_up = gty == T["LEVEL_UP"]
        city = np.where(lvl_up, gt, rul_teff[keep][gi])
        city_bad = (city < 0) | (city >= AREA)
        bad_g = np.zeros(g, bool)
        np.logical_or.at(bad_g, gs[city_bad], True)
        ok &= ~bad_g
        cc = np.clip(city, 0, AREA - 1)
        valid = ~city_bad & explored[gs, cc] & (owner[gs, cc] == me[gs])
        # improvement_pop(option at target, city): its own value plus what it adds to the buildings around it
        option = np.where(gty == T["DESTROY"], imp_m[gs, gt], o_l[gi])
        op_ok = (option >= 0) & (option < OPT_N)
        oc = np.clip(option, 0, OPT_N - 1)
        nb = _NB1[gt]                                                  # [m, 9]
        nbc = np.where(nb < 0, 0, nb)
        nb_imp = np.where(nb < 0, -1, imp_m[gs[:, None], nbc])
        same = (nb >= 0) & (rul_m[gs[:, None], nbc] == city[:, None])
        up_base = np.where(op_ok, _UP_BASE[oc], -1)
        is_up = up_base >= 0
        up_gain = np.where(op_ok, _UP_PER[oc], 0) * (same & (nb_imp == up_base[:, None])).sum(axis=1)
        feed = np.where(op_ok, _FEED_BLD[oc], -9)
        flat_gain = np.where(op_ok, _POP_FLAT[oc], 0) \
            + np.where(op_ok, _FEED_PER[oc], 0) * (same & (nb_imp == feed[:, None])).sum(axis=1)
        pop = np.where(is_up, up_gain, flat_gain)
        gain = np.where(lvl_up, np.where(o_l[gi] == A.POP_GROWTH_REWARD, A.POP_GROWTH_AMOUNT, 0),
                        np.where(gty == T["DESTROY"], -pop, pop))
        valid &= ~(lvl_up & (gain == 0))
        need = np.maximum(1, level[gs, cc].astype(np.int64)) + 1
        prog = progress[gs, cc].astype(np.int64)
        ups = valid & (gain > 0) & (prog + gain >= need)
        vi = gi[valid]
        gv, nv, pv = gain[valid], need[valid], prog[valid]
        feats[vi, LI["growth_pop_gain"]] = np.maximum(-1.0, np.minimum(gv / A.POP_SCALE, A.CLIP))
        feats[vi, LI["growth_progress_before"]] = np.maximum(-1.0, np.minimum(pv / nv, 1.0))
        feats[vi, LI["growth_progress_after"]] = np.maximum(-1.0, np.minimum(pv + gv, nv) / nv)
        feats[gi[ups], LI["growth_levels_up"]] = 1.0
        np.add.at(n_levelup, gs[ups], 1)
        np.maximum.at(max_gain, gs[valid], gain[valid])
        on_tile = valid & ~lvl_up & (gain > 0)
        if on_tile.any():
            p3 = np.zeros((g, AREA), np.float64)
            np.maximum.at(p3, (gs[on_tile], _TR[gt[on_tile]]), np.minimum(gain[on_tile] / A.POP_SCALE, A.CLIP))
            planes[:, 3] = p3
            u4 = on_tile & ups
            planes[gs[u4], 4, _TR[gt[u4]]] = 1.0

    # --- MOVE context ---
    move_srcs = np.zeros(g, np.int64)
    mi = np.flatnonzero(is_mv)
    if len(mi):
        ms, mse, mde = sl[mi], s_e[mi], d_e[mi]
        move_srcs = _distinct_per_slot(ms, mse, g, AREA)
        feats[mi, LI["move_dist"]] = _DIST[mse, mde] * (1.0 / A.DIST_SCALE)
        unexplored = ~explored
        sets = np.stack((enemy_units | enemy_city, enemy_city, village, ruin, unexplored), axis=1)   # [g, 5, AREA]
        present = sets.any(axis=2)
        has_mv = np.zeros(g, bool)
        has_mv[ms] = True
        row = _row_distance(sets[has_mv])
        rowmap = np.cumsum(has_mv) - 1
        q = np.concatenate((ms * AREA + mse, ms * AREA + mde))
        hit = np.zeros(g * AREA, bool)
        hit[q] = True
        keys = np.flatnonzero(hit)                                   # the distinct (slot, tile) queries
        pos = np.zeros(g * AREA, np.int64)
        pos[keys] = np.arange(len(keys))
        near = _nearest_at(row, rowmap[keys // AREA], keys % AREA)[pos[q]]     # [2m, 5]
        m2 = len(mi)
        delta = (near[:m2] - near[m2:]) * (present[ms] * (1.0 / A.DIST_SCALE))
        feats[mi[:, None], _TOWARD] = np.maximum(np.minimum(delta, 1.0), -1.0)
        p4 = present[ms, 4]
        if p4.any():
            terrain = pl("terrain")
            ue = unexplored
            b1, b2 = _box(ue, 1), _box(ue, 2)
            mountain = explored[ms, mde] & (terrain[ms, mde] == A.MOUNTAIN)
            seen = np.where(mountain, b2[ms, mde], b1[ms, mde]).astype(np.float32)
            rv = np.minimum(seen * np.float32(1.0 / A.REVEAL_SCALE), np.float32(A.CLIP))
            feats[mi[p4], LI["move_reveals"]] = rv[p4]
        roadish = explored & ((pl("road") > 0) | city_mask)
        on_dst = roadish[ms, mde]
        feats[mi, LI["move_onto_road"]] = on_dst
        feats[mi, LI["move_along_road"]] = on_dst & roadish[ms, mse]
        feats[mi, LI["move_onto_village"]] = village[ms, mde]
        feats[mi, LI["move_onto_ruin"]] = ruin[ms, mde]

    # --- summary scalars (float64 as the Python numbers legacy assigns, cast once) ---
    S[:, SI["n_legal_log"]] = np.where(n < _LOG_N, _LOG_TABLE[np.minimum(n, _LOG_N - 1)], 0.0)
    for big in np.flatnonzero(n >= _LOG_N):
        S[big, SI["n_legal_log"]] = min(math.log1p(int(n[big])) / A.LEGAL_LOG_SCALE, A.CLIP)
    counts = np.bincount(sl * N_TYPES + typ, minlength=g * N_TYPES).reshape(g, N_TYPES)
    for t, col, scale in _TYPE_COUNT:
        S[:, col] = np.minimum(counts[:, t] / scale, A.CLIP)
    S[:, SI["units_can_move"]] = np.minimum(move_srcs / A.UNIT_SCALE, A.CLIP)
    att_src = _distinct_per_slot(sl[is_att], s_e[is_att], g, AREA)
    S[:, SI["units_can_attack"]] = np.minimum(att_src / A.UNIT_SCALE, A.CLIP)
    cap_src = _distinct_per_slot(sl[cap], s_e[cap], g, AREA)
    S[:, SI["units_can_capture"]] = np.minimum(cap_src / A.UNIT_SCALE, A.CLIP)
    S[:, SI["n_levelup_growth"]] = np.minimum(n_levelup / A.TILE_COUNT_SCALE, A.CLIP)
    S[:, SI["max_growth_gain"]] = np.minimum(max_gain / A.POP_SCALE, A.CLIP)
    first_typ = np.full(g, SKIP, np.int64)
    first_typ[n > 0] = typ[legal_off[:-1][n > 0]]
    S[:, SI["only_end_turn"]] = ((n == 1) & (first_typ == T["END_TURN"])).astype(np.float64)
    if spawn.any():
        cheapest = np.full(g, np.iinfo(np.int64).max, np.int64)
        np.minimum.at(cheapest, sl[spawn], cost[spawn])
        hs = cheapest != np.iinfo(np.int64).max
        S[hs, SI["cheapest_spawn_frac"]] = np.minimum(cheapest[hs] / np.maximum(stars[hs], 1), 1.0)

    return PbxActions(planes=planes.reshape(g, N_PLANES, SIZE, SIZE), scalars=S.astype(np.float32), legal=feats,
                      ok=ok, legal_off=legal_off, legal_row=ridx[keep], legal_type=typ.astype(np.int8))


def compute_batch(ctx, sel, bank=None) -> PbxActions:
    """The plan's `compute_batch(ctx, sel, bank)` for the actions group (stateless: `bank` is unused)."""
    t = ctx.tick
    return compute_arrays(t.tiles, t.scalars, t.moves_off, t.moves, sel, ctx_names(ctx))


# --- the legacy group on one slot ----------------------------------------------------------------------------------

def slot_turn(ctx, slot: int):
    """The mover's turn of a slot: the SlotGame's when the context has games, else built from the tick arrays."""
    games = getattr(ctx, "games", None)
    if games is not None:
        return games[int(slot)].turn()
    t, names = ctx.tick, ctx_names(ctx)
    a, b = int(t.moves_off[slot]), int(t.moves_off[slot + 1])
    prev = getattr(t, "previews", None)
    return SimpleNamespace(game=f"slot{int(slot)}", seat=int(t.scalars[slot][0]),
                           size=spec.side_of(np.shape(t.tiles)[-1]),
                           tiles=np.asarray(t.tiles[slot]), scalars=np.asarray(t.scalars[slot]),
                           players=np.asarray(t.players[slot]) if getattr(t, "players", None) is not None else None,
                           tech=np.asarray(t.tech[slot]) if getattr(t, "tech", None) is not None else None,
                           moves=np.asarray(t.moves[a:b]),
                           previews=np.asarray(prev[a:b]) if prev is not None else np.zeros((b - a, 4), np.int16),
                           names=names)


def legacy_turn(turn, translation=None):
    """polybots_extra.actions.compute on one turn: (planes, scalars, legal, arena_index)."""
    from pol_env.Tribes.py.polybots_extra import Ctx

    tr = translation if translation is not None else ab.translate(turn, 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # the BLAS warnings of actions.py:331 (values are exact)
        out = A.compute(Ctx(turn=turn, tr=tr, turns_ended=0, memory=None))
    return out["planes"], out["scalars"], out["legal"], np.asarray(tr.arena_index, dtype=np.int64)


class VecKernel:
    name = NAME
    impl = "vec"

    def __call__(self, ctx, sel, out) -> np.ndarray:
        sel = np.asarray(sel, dtype=np.int64)
        res = compute_batch(ctx, sel)
        ok = res.ok.copy()
        rows = out.rows(sel)
        OBS_PLANES, OBS_SCALARS = _obs_slices(res.planes.shape[-1])
        if out.obs is not None:
            out.obs[rows, OBS_PLANES] = res.planes.reshape(len(sel), -1)
            out.obs[rows, OBS_SCALARS] = res.scalars
        if out.feats is not None and ctx.legal is not None:
            csr = ctx.legal
            a, b = csr.offsets[rows], csr.offsets[rows + 1]
            cnt = b - a
            idx = np.repeat(a, cnt) + (np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt))
            offs = np.zeros(len(sel) + 1, np.int64)
            np.cumsum(cnt, out=offs[1:])
            vals, found = res.gather(offs, csr.raw_row[idx])
            out.feats[idx, LEGAL_COLS] = vals
            ok &= found
        return ok


class LegacyKernel:
    """polybots_extra.actions.compute per slot (translate included), written like the vec kernel."""
    name = NAME
    impl = "legacy"

    def __call__(self, ctx, sel, out) -> np.ndarray:
        sel = np.asarray(sel, dtype=np.int64)
        rows = out.rows(sel)
        OBS_PLANES, OBS_SCALARS = _obs_slices(spec.side_of(np.shape(ctx.tick.tiles)[-1]))
        for slot, r in zip(sel.tolist(), rows.tolist()):
            planes, scalars, legal, arena = legacy_turn(slot_turn(ctx, slot))
            if out.obs is not None:
                out.obs[r, OBS_PLANES] = np.asarray(planes, np.float32).reshape(-1)
                out.obs[r, OBS_SCALARS] = scalars
            if out.feats is not None and ctx.legal is not None:
                a, b = int(ctx.legal.offsets[r]), int(ctx.legal.offsets[r + 1])
                pos = {int(e): i for i, e in enumerate(arena.tolist())}
                for j in range(a, b):
                    i = pos.get(int(ctx.legal.raw_row[j]))
                    if i is None:
                        raise KeyError(f"pbx.actions legacy: CSR row {j} (engine row {int(ctx.legal.raw_row[j])}) "
                                       f"of slot {slot} is not a translated legal action")
                    out.feats[j, LEGAL_COLS] = legal[i]
        return np.ones(len(sel), bool)


def register() -> None:
    K.register(NAME, "vec", VecKernel)
    if not K.registered(NAME, "legacy"):
        K.register(NAME, "legacy", LegacyKernel)


register()
