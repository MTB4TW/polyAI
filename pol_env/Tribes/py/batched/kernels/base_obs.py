"""Vectorised base observation kernel (batched-pipeline plan, milestone M5c).

`base_obs(ta, sel, out, turns)` writes the base observation of the selected slots: every observation value outside
the polybots_extra block. That is the 59 planes `[0, 7139)` (terrain, unit types, city territory, home city, road,
buildings, resource, Cloak/Dagger, unit status) and the 161 scalars `[22022, 22183)` (legacy, economy, tech, city
slots, diplomacy). It returns `ok bool[len(sel)]`. It writes nothing else: the pbx block `[7139, 22022)` and
`[22183, 22423)` belongs to the pbx kernels.

The oracle is the legacy per-game chain on the mover's own view:

    tr = tools.arena_bot.translate(turn, turns_ended)       # engine planes -> the Tribes observation dict
    vec = TribesGymWrapper._dict_to_array(tr.obs)           # (via WrapperEncoder.encode / .array)

This module computes the same values for many slots at once with numpy array operations. The engine tile planes
(`TickArrays.tiles`, int16 `[G,29,121]`, engine order y*11+x) are read in observation order (cell x*11+y,
`spec.TRANSPOSE`). The arithmetic follows the legacy order: integers first, then float64 with the legacy
expressions, then a single cast to float32 where the wrapper's `_ObservationChunks.array()` casts.

What translate + _dict_to_array reduce to in the coach-v1 configuration (combat, controlled tribe 0, fog memory off,
unit status on, 2.15 diplomacy blocks on). Every claim below is checked by the parity tests:

- fog is exactly "not explored". translate writes terrain 7 only where `explored != 1`, so the wrapper's
  `fog_mask = terrain == 7` is `~explored`, and every unit and city record lies on an explored tile.
- A unit's maxHP is `UNIT_STATS[kind][2] // 10` (10 for an unknown kind), plus 5 if it is a veteran, and at least 1.
  The engine's `max_health` output is never requested (spec.ENGINE_OUTPUTS), so translate always takes this branch.
- The owned cities are sorted by (x, y). That is ascending observation cell order, so a city's slot is its rank
  among the viewer's city cells.
- `hidden` is always False, so an own Cloak/Dagger is +1.0 and an enemy one -1.0. Only "peace" toward tribe 1 can be
  set among the relation flags.
- np.mean over the city levels is exact (small integers). np.mean over the upgrade progress of n < 8 cities is a
  left-to-right sum (numpy's pairwise sum below its block of 8). Rows with 8 or 9 cities call np.mean on the row
  itself.

Fallback (`ok=False`, the dispatcher reruns the slot with the legacy kernel):
- more than MAX_OWNED_CITIES (9) own cities, where translate's `_cap_owned_cities` hides some;
- a ruled tile whose ruling city index is outside the board (legacy raises IndexError there);
- a viewer seat that is not a player seat. translate then falls back to the first player row; this is never seen in
  play, and the case stays legacy so the score and peace lookups never have to reproduce it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Optional, Sequence, Tuple

import numpy as np

from pol_env.Tribes.py.batched import spec
from pol_env.Tribes.py.batched import kernels as K
from pol_env.Tribes.py.environment_contract import (
    CITY_SLOT_FEATURE_DIM, DIPLOMACY_MAX_TRIBES, DIPLOMACY_RELATION_FEATURES, DIPLOMACY_TECHNOLOGIES,
    DIPLOMACY_UNIT_TYPES, MAX_OWNED_CITIES, NUM_BUILDING_CHANNELS, NUM_UNIT_TYPE_CHANNELS, SUPPORTED_BUILDINGS,
    TECHNOLOGY_ORDER, UNIT_STATUS_CHANNELS, UNIT_STATUS_HP_SCALE,
)
from tools import arena_bot as ab

NT = spec.NT
BOARD = spec.BOARD
OBS_DIM = spec.OBS_DIM

# --- engine names (checked against polybots_env.engine_names(engine_fast) and every trace's meta) ---------------
TILE_PLANES: Tuple[str, ...] = (
    "explored", "terrain", "climate", "resource", "improvement", "improvement_level", "owner", "capital_of",
    "ruling_city", "road", "route", "effects", "ruin_hint", "unit_kind", "unit_owner", "unit_health", "unit_veteran",
    "unit_effects", "unit_passenger", "unit_moved", "unit_attacked", "unit_kills", "unit_home", "city_population",
    "city_connected", "city_progress", "city_wall", "city_parks", "city_super_units")
PLAYER_FIELDS: Tuple[str, ...] = ("seat", "tribe", "relation", "score")
SCALAR_FIELDS: Tuple[str, ...] = ("viewer", "turn", "stars")
_P = {n: i for i, n in enumerate(TILE_PLANES)}
UNIT_PLANES = tuple(i for i, n in enumerate(TILE_PLANES) if n.startswith("unit_"))   # merge_views' unit planes

# The planes the base observation reads, gathered once per call (index into this tuple below).
_READ = ("explored", "terrain", "resource", "improvement", "improvement_level", "owner", "capital_of", "ruling_city",
         "road", "unit_kind", "unit_owner", "unit_health", "unit_veteran", "unit_moved", "unit_attacked", "unit_kills",
         "unit_home", "city_population")
READ_PLANES = np.array([_P[n] for n in _READ], dtype=np.int64)
(R_EXPL, R_TERR, R_RES, R_IMP, R_LVL, R_OWN, R_CAP, R_RUL, R_ROAD, R_KIND, R_UOWN, R_HP, R_VET, R_MOVED, R_ATK,
 R_KILLS, R_HOME, R_POP) = range(len(_READ))


def check_names(names: dict) -> None:
    """Raise unless an engine names dict (turn.names / polybots_env.engine_names) has the layout this kernel reads."""
    for key, want in (("tile_planes", TILE_PLANES), ("player_fields", PLAYER_FIELDS),
                      ("scalar_fields", SCALAR_FIELDS)):
        got = tuple(str(n) for n in names[key])
        if got != want:
            raise ValueError(f"base_obs: engine {key} {got} differ from the kernel's {want}")


# --- id tables (from tools/arena_bot.py, the adapter translate uses) ----------------------------------------------

def _lut(mapping: dict, default: int, size: int = 256) -> np.ndarray:
    t = np.full(size, default, dtype=np.int64)
    for k, v in mapping.items():
        if 0 <= int(k) < size:
            t[int(k)] = int(v)
    return t


def _apply(table: np.ndarray, values: np.ndarray, default: int) -> np.ndarray:
    """table[values] where 0 <= values < len(table), else `default` (what translate's dict.get(.., default) gives)."""
    v = values.astype(np.int64)
    inside = (v >= 0) & (v < len(table))
    return np.where(inside, table[np.clip(v, 0, len(table) - 1)], default)


# All arena ids are below 256. A value outside the table takes the dict default, which is also the table default.
TERRAIN_LUT = _lut(ab.TERRAIN_TO_OURS, ab.OUR_PLAIN)
UNIT_KEY_LUT = _lut({k: ab.OUR_UNIT_KEYS[n] for k, n in ab.UNIT_TO_OURS.items()}, ab.OUR_UNIT_KEYS["WARRIOR"])
BUILDING_LUT = _lut({k: SUPPORTED_BUILDINGS.index(n) for k, n in ab.IMPROVEMENT_TO_BUILDING.items()}, -1)
# with POLYVISION_POLYBOTS_MONUMENTS=1 built monuments show in the building channels too (CHANGELOG 155)
BUILDING_LUTS = {False: BUILDING_LUT,
                 True: _lut({k: SUPPORTED_BUILDINGS.index(n)
                             for k, n in ab.IMPROVEMENT_TO_BUILDING_WITH_MONUMENTS.items()}, -1)}
RESOURCE_LUT = _lut({k: ab.OUR_RESOURCE_KEYS[n] for k, n in ab.RESOURCE_TO_OURS.items()}, -1)
TECH_LUT = _lut({k: ab.OUR_TECH_ORDER.index(n) for k, n in ab.TECH_TO_OURS.items()}, -1)
# max_health without the engine output: UNIT_STATS[kind][2] // 10, 10 for a kind without stats
MAXHP_LUT = _lut({k: s[2] // 10 for k, s in ab.UNIT_STATS.items()}, 10)

# The wrapper reads the obs techTree by index through _obs_idx_to_tech_name, the Java TECHNOLOGY vocabulary, which is
# translate's OUR_TECH_ORDER (test_batched_base_obs checks this against the wrapper).
TECH_ORDER_IDX = np.array([ab.OUR_TECH_ORDER.index(n) for n in TECHNOLOGY_ORDER], dtype=np.int64)
DIPLOMACY_TECH_IDX = np.array([ab.OUR_TECH_ORDER.index(n) for n in DIPLOMACY_TECHNOLOGIES], dtype=np.int64)
CLOAK_KEY, DAGGER_KEY = ab.OUR_UNIT_KEYS["CLOAK"], ab.OUR_UNIT_KEYS["DAGGER"]
assert tuple(DIPLOMACY_UNIT_TYPES) == ("CLOAK", "DAGGER")
assert tuple(UNIT_STATUS_CHANNELS) == ("unit_hp_fraction", "unit_hp_absolute", "unit_veteran", "unit_can_move",
                                       "unit_can_attack")

def _layout(side: int) -> SimpleNamespace:
    """The base block layout of one board side (veckernel): plane channel offsets inside [0, PLANES_END), scalar
    offsets inside the base scalars, the coordinate tables. `layout(11)` holds the module constants below."""
    sp = spec.Spec(side)
    nt = sp.nt
    B_ = sp.blocks
    scal = sp.base_scalars
    L = SimpleNamespace(
        BOARD=sp.board, NT=nt, TRANSPOSE=sp.transpose,                      # obs cell x*n+y -> engine tile y*n+x
        CELL_X=np.arange(nt, dtype=np.int64) // sp.board,                   # obs cell -> x
        CELL_Y=np.arange(nt, dtype=np.int64) % sp.board,                    # obs cell -> y
        PLANES_END=B_["unit_status"].stop, N_PLANES=B_["unit_status"].stop // nt,
        CH_TERRAIN=B_["terrain"].start // nt, CH_UNIT=B_["unit_types"].start // nt,
        CH_TERR=B_["city_territory"].start // nt, CH_HOME=B_["unit_home_city"].start // nt,
        CH_ROAD=B_["road"].start // nt, CH_BLD=B_["buildings"].start // nt, CH_RES=B_["resource"].start // nt,
        CH_DIP=B_["diplomacy_units"].start // nt, CH_STATUS=B_["unit_status"].start // nt,
        SCAL=scal, N_SCAL=scal.stop - scal.start,
        S_LEGACY=B_["legacy_scalars"].start - scal.start, S_ECON=B_["economy_scalars"].start - scal.start,
        S_TECH=B_["tech_vector"].start - scal.start, S_CITY=B_["city_block"].start - scal.start,
        S_DIPLO=B_["diplomacy_scalars"].start - scal.start, OBS_DIM=sp.obs_dim)
    L.PEACE_TRIBE1 = L.S_DIPLO + len(DIPLOMACY_TECHNOLOGIES) + 1 * len(DIPLOMACY_RELATION_FEATURES) \
        + DIPLOMACY_RELATION_FEATURES.index("peace")
    assert L.PLANES_END == sp.pbx_obs.start and L.N_PLANES == 59 and scal.stop == sp.pbx_scalars.start
    assert B_["diplomacy_scalars"].stop == scal.stop
    return L


_LAYOUTS = {}


def layout(side: int) -> SimpleNamespace:
    side = int(side)
    L = _LAYOUTS.get(side)
    if L is None:
        L = _LAYOUTS[side] = _layout(side)
    return L


# --- the base block layout of the 11x11 board (plane channel offsets inside [0, 7139), scalar offsets inside
# [22022, 22183)); any other side: layout(side)
_L11 = layout(BOARD)
TRANSPOSE = spec.TRANSPOSE           # obs cell x*11+y -> engine tile y*11+x (its own inverse)
CELL_X, CELL_Y = _L11.CELL_X, _L11.CELL_Y
_B = spec.OBS_BLOCKS
PLANES_END = _L11.PLANES_END                         # 7139
N_PLANES = _L11.N_PLANES                             # 59
CH_TERRAIN, CH_UNIT, CH_TERR, CH_HOME = _L11.CH_TERRAIN, _L11.CH_UNIT, _L11.CH_TERR, _L11.CH_HOME
CH_ROAD, CH_BLD, CH_RES, CH_DIP, CH_STATUS = _L11.CH_ROAD, _L11.CH_BLD, _L11.CH_RES, _L11.CH_DIP, _L11.CH_STATUS
SCAL = spec.BASE_SCALARS                             # slice(22022, 22183)
N_SCAL = _L11.N_SCAL                                 # 161
S_LEGACY, S_ECON, S_TECH, S_CITY, S_DIPLO = _L11.S_LEGACY, _L11.S_ECON, _L11.S_TECH, _L11.S_CITY, _L11.S_DIPLO
assert SCAL == _L11.SCAL and np.array_equal(TRANSPOSE, _L11.TRANSPOSE)
_PEACE_TRIBE1 = _L11.PEACE_TRIBE1
assert DIPLOMACY_MAX_TRIBES >= 2


@dataclass(frozen=True)
class BaseObsConfig:
    """The wrapper settings the base observation reads: `max(1, int(MAX_TURNS))` for the economy turn scalars and
    COMBAT_LEGACY_SCALAR_SCALES for the six legacy scalars."""
    max_turns: float = 20.0
    legacy_scales: Tuple[float, ...] = (50.0, 1000.0, 6.0, 10.0, 20.0, 1.0)
    monuments: bool = False  # POLYVISION_POLYBOTS_MONUMENTS (arena_bot.building_table; CHANGELOG 155)

    @classmethod
    def from_env(cls, environ=None) -> "BaseObsConfig":
        """What TribesGymWrapper.__init__ sets in combat: MAX_TURNS = POLYVISION_MAX_TURNS (default 20)."""
        e = os.environ if environ is None else environ
        mt = int(e.get("POLYVISION_MAX_TURNS", "20"))
        from pol_env.Tribes.py.environment_contract import resolve_monuments

        return cls(float(max(1, mt)), (50.0, 1000.0, 6.0, 10.0, float(mt), 1.0), bool(resolve_monuments(e)))

    @classmethod
    def from_wrapper(cls, w) -> "BaseObsConfig":
        return cls(float(max(1, int(getattr(w, "MAX_TURNS", 10)))),
                   tuple(float(s) for s in w.COMBAT_LEGACY_SCALAR_SCALES), bool(ab.monuments_enabled()))


_DEFAULT_CFG: Optional[BaseObsConfig] = None


def default_config() -> BaseObsConfig:
    global _DEFAULT_CFG
    if _DEFAULT_CFG is None or _DEFAULT_CFG.monuments != ab.monuments_enabled():
        _DEFAULT_CFG = BaseObsConfig.from_env()
    return _DEFAULT_CFG


# --- the computation ------------------------------------------------------------------------------------------------

def gather_planes(tiles: np.ndarray, sel: np.ndarray) -> np.ndarray:
    """int16 [g, len(_READ), 121] in observation cell order, from engine tiles [G,29,121]."""
    L = layout(spec.side_of(np.shape(tiles)[-1]))
    t = np.asarray(tiles)[sel][:, READ_PLANES]            # [g, R, 121] engine order (y*11+x)
    g, r = t.shape[:2]
    # [y][x] -> [x][y]: the same permutation as t[..., L.TRANSPOSE], as a strided copy
    return np.ascontiguousarray(t.reshape(g, r, L.BOARD, L.BOARD).swapaxes(2, 3)).reshape(g, r, L.NT)


def _rowsel(arr2d: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return np.take_along_axis(arr2d, idx, axis=1)


def _mean_progress(prog: np.ndarray, n: np.ndarray) -> np.ndarray:
    """float(np.mean(progress[:n])) per row (0.0 for n == 0). prog: float64 [g, 9], zero past n."""
    out = np.zeros(len(n), dtype=np.float64)
    s = np.zeros(len(n), dtype=np.float64)
    for i in range(prog.shape[1]):
        s = s + prog[:, i]          # left to right; adding the zero padding changes nothing (values >= 0)
    small = (n > 0) & (n < 8)
    out[small] = s[small] / n[small]
    for r in np.flatnonzero(n >= 8):      # numpy's 8-way pairwise sum: ask np.mean itself
        out[r] = float(np.mean(prog[r, :int(n[r])].tolist()))
    return out


def compute(T: np.ndarray, me: np.ndarray, stars: np.ndarray, players: np.ndarray, tech: np.ndarray,
            turns: np.ndarray, cfg: BaseObsConfig):
    """(planes float32 [g,59,121], scalars float32 [g,161], ok bool [g]) from gathered planes T (gather_planes).

    Board-wide masks are [g,121] arrays; units, cities and ruled tiles are handled as flat lists of (row, cell)
    from np.nonzero (row-major, so a row's cities come in ascending cell order: their slot order)."""
    L = layout(spec.side_of(T.shape[-1]))
    g = T.shape[0]
    ok = np.ones(g, dtype=bool)
    me64 = me.astype(np.int64)
    meC = me64[:, None]

    E = T[:, R_EXPL] == 1
    imp = T[:, R_IMP]
    owner = T[:, R_OWN]
    rul = T[:, R_RUL]

    # translate: terrain / city / village masks
    is_city_imp = E & (imp == ab.IMPROVEMENT_CITY)
    city = is_city_imp & (owner > 0) & ((rul < 0) | (rul == L.TRANSPOSE[None, :]))
    village = is_city_imp & ~city
    terr = np.where(E, _apply(TERRAIN_LUT, T[:, R_TERR], ab.OUR_PLAIN), ab.OUR_FOG)
    terr[village] = ab.OUR_VILLAGE
    terr[city] = ab.OUR_CITY
    rest = E & ~village
    r_raw = T[:, R_RES]
    res = np.where(rest & (imp == ab.IMPROVEMENT_RUIN), ab.OUR_RESOURCE_KEYS["RUINS"], -1)
    has_res = rest & (r_raw > 0) & (imp != ab.IMPROVEMENT_RUIN)
    if has_res.any():
        res = np.where(has_res, _apply(RESOURCE_LUT, r_raw, -1), res)

    P = np.zeros((g, L.N_PLANES, L.NT), dtype=np.float32)
    P[:, L.CH_TERRAIN] = terr
    P[:, L.CH_ROAD] = E & (T[:, R_ROAD] > 0)
    P[:, L.CH_RES] = np.clip((res + 1.0) / 8.0, 0.0, 1.0)      # float64, as exact as the wrapper's float32; fog -> 0
    other_imp = rest & (imp > 0) & (imp != ab.IMPROVEMENT_CITY) & (imp != ab.IMPROVEMENT_RUIN)
    gi, ci = np.nonzero(other_imp)
    if len(gi):
        lut = BUILDING_LUTS[bool(cfg.monuments)]
        b = lut[np.clip(imp[gi, ci].astype(np.int64), 0, len(lut) - 1)]
        b = np.where(imp[gi, ci] < len(lut), b, -1)
        k = b >= 0
        P[gi[k], L.CH_BLD + b[k], ci[k]] = 1.0

    # cities of the viewer: (row, cell) in slot order
    city_own = city & (owner == meC)
    cg, cc = np.nonzero(city_own)
    n_own = np.bincount(cg, minlength=g)
    ok &= n_own <= MAX_OWNED_CITIES
    starts = np.concatenate(([0], np.cumsum(n_own)[:-1]))
    cslot = np.arange(len(cg)) - starts[cg]
    slot_grid = np.full((g, L.NT), -1, dtype=np.int64)
    slot_grid[cg, cc] = cslot

    # territory (cityID board): explored owned tiles ruled by a known city
    gr, cr = np.nonzero(E & (owner > 0) & (rul >= 0))
    if len(gr):
        rv = rul[gr, cr].astype(np.int64)
        off = rv >= L.NT
        if off.any():
            ok[gr[off]] = False
        ro = L.TRANSPOSE[np.minimum(rv, L.NT - 1)]
        known = city[gr, ro]
        sl = slot_grid[gr, ro]
        mine = known & (sl >= 0)
        P[gr[mine], L.CH_TERR + np.minimum(sl[mine], MAX_OWNED_CITIES - 1), cr[mine]] = 1.0
        theirs = known & (sl < 0)
        P[gr[theirs], L.CH_TERR, cr[theirs]] = -1.0

    # units: (row, cell) of every visible unit
    ug, uc = np.nonzero(E & (T[:, R_KIND] > 0))
    supported = np.zeros((g, L.NT), dtype=np.int64)
    kills = np.zeros(g, dtype=np.int64)
    if len(ug):
        kind = T[ug, R_KIND, uc].astype(np.int64)
        inside = kind < len(UNIT_KEY_LUT)
        kc = np.minimum(kind, len(UNIT_KEY_LUT) - 1)
        ukey = np.where(inside, UNIT_KEY_LUT[kc], ab.OUR_UNIT_KEYS["WARRIOR"])
        own = T[ug, R_UOWN, uc].astype(np.int64) == me64[ug]
        sign = np.where(own, 1.0, -1.0)
        t = ukey < NUM_UNIT_TYPE_CHANNELS
        P[ug[t], L.CH_UNIT + ukey[t], uc[t]] = sign[t]
        for k, key in enumerate((CLOAK_KEY, DAGGER_KEY)):
            d = ukey == key
            P[ug[d], L.CH_DIP + k, uc[d]] = sign[d]
        vet = T[ug, R_VET, uc] == 1
        hp = np.maximum(1, T[ug, R_HP, uc].astype(np.int64)).astype(np.float64)
        maxhp = np.maximum(1, np.where(inside, MAXHP_LUT[kc], 10) + np.where(vet, ab.VETERAN_EXTRA_HEALTH, 0))
        attacked = own & (T[ug, R_ATK, uc] == 1)
        moved = own & (T[ug, R_MOVED, uc] == 1)
        P[ug, L.CH_STATUS + 0, uc] = np.minimum(hp / maxhp.astype(np.float64), 1.0)
        P[ug, L.CH_STATUS + 1, uc] = hp / UNIT_STATUS_HP_SCALE
        P[ug, L.CH_STATUS + 2, uc] = vet
        P[ug, L.CH_STATUS + 3, uc] = own & ~moved & ~attacked      # status FRESH
        P[ug, L.CH_STATUS + 4, uc] = own & ~attacked               # status FRESH or MOVED
        kills = np.bincount(ug, weights=np.where(own, np.maximum(0, T[ug, R_KILLS, uc].astype(np.int64)), 0),
                            minlength=g).astype(np.int64)
        home = T[ug, R_HOME, uc].astype(np.int64)
        hv = own & (home >= 0) & (home < L.NT)
        if hv.any():
            hg, hc = ug[hv], uc[hv]
            ho = L.TRANSPOSE[home[hv]]
            hs = slot_grid[hg, ho]
            k = hs >= 0
            P[hg[k], L.CH_HOME + np.minimum(hs[k], MAX_OWNED_CITIES - 1), hc[k]] = 1.0
            np.add.at(supported, (hg[k], ho[k]), 1)

    # --- scalars (float64, cast once) -------------------------------------------------------------------------
    S = np.zeros((g, L.N_SCAL), dtype=np.float64)
    seat = players[:, :, 0].astype(np.int64)
    is_me = seat == meC
    ok &= is_me.any(axis=1)
    my_row = np.argmax(is_me, axis=1)
    score = players[np.arange(g), my_row, 3].astype(np.float64)
    peace = (~is_me & (seat != -1) & (players[:, :, 2] == ab.RELATION_PEACE)).any(axis=1)

    stars_f = stars.astype(np.float64)
    tc = turns.astype(np.float64)
    n_f = n_own.astype(np.float64)
    sc = cfg.legacy_scales
    S[:, L.S_LEGACY + 0] = stars_f / sc[0]
    S[:, L.S_LEGACY + 1] = score / sc[1]
    S[:, L.S_LEGACY + 2] = n_f / sc[2]
    S[:, L.S_LEGACY + 3] = kills.astype(np.float64) / sc[3]
    S[:, L.S_LEGACY + 4] = tc / sc[4]
    S[:, L.S_LEGACY + 5] = 0.0 / sc[5]                      # activeTribeID is 0

    # per-city arrays [g, 9] in slot order (one spare column so a > 9 city row, ok False, does not index out)
    C = MAX_OWNED_CITIES + 1
    cs = np.minimum(cslot, C - 1)
    c_lvl = np.zeros((g, C), np.int64)
    c_pop = np.zeros((g, C), np.int64)
    c_cap = np.zeros((g, C), np.int64)
    c_units = np.zeros((g, C), np.int64)
    c_cell = np.zeros((g, C), np.int64)
    if len(cg):
        c_lvl[cg, cs] = np.maximum(1, T[cg, R_LVL, cc].astype(np.int64))
        c_pop[cg, cs] = np.maximum(0, T[cg, R_POP, cc].astype(np.int64))
        c_cap[cg, cs] = T[cg, R_CAP, cc] == owner[cg, cc]
        c_units[cg, cs] = supported[cg, cc]
        c_cell[cg, cs] = cc
    lvl_sum = c_lvl.sum(axis=1)       # every own city (also past 9: only rows that fall back have those)
    spt = (c_lvl + c_cap).sum(axis=1).astype(np.float64)
    c_lvl, c_pop, c_cap, c_units, c_cell = (a[:, :MAX_OWNED_CITIES] for a in (c_lvl, c_pop, c_cap, c_units, c_cell))
    n_c = np.minimum(n_own, MAX_OWNED_CITIES)
    present = np.arange(MAX_OWNED_CITIES)[None, :] < n_c[:, None]
    need = c_lvl + 1                                           # population_need (>= 2)
    prog = np.where(present, np.clip(c_pop / np.maximum(1, need), 0.0, 1.0), 0.0)
    n_ready = (present & (c_pop >= need)).sum(axis=1)
    nz = n_c > 0
    econ = np.empty((g, 12), dtype=np.float64)
    econ[:, 0] = stars_f / 50.0
    econ[:, 1] = spt / 30.0
    econ[:, 2] = tc / cfg.max_turns
    econ[:, 3] = (cfg.max_turns - tc) / cfg.max_turns
    econ[:, 4] = (cfg.max_turns - tc + 1.0) / cfg.max_turns
    econ[:, 5] = n_f / 6.0
    econ[:, 6] = np.where(nz, lvl_sum / np.maximum(n_c, 1), 0.0) / 5.0
    econ[:, 7] = c_lvl.max(axis=1) / 5.0                       # 0 when there is no city
    econ[:, 8] = _mean_progress(prog, n_c)
    econ[:, 9] = prog.max(axis=1)
    econ[:, 10] = n_ready / np.maximum(1, n_own)
    econ[:, 11] = n_ready > 0
    S[:, L.S_ECON:L.S_ECON + 12] = np.clip(econ, 0.0, 1.0)

    # techs: translate's researched flags (OUR_TECH_ORDER), read back through the wrapper's vocabulary
    tv = tech.astype(np.int64)
    tidx = np.where((tv >= 0) & (tv < len(TECH_LUT)), TECH_LUT[np.clip(tv, 0, len(TECH_LUT) - 1)], -1)
    researched = np.zeros((g, len(ab.OUR_TECH_ORDER) + 1), dtype=bool)
    researched[np.arange(g)[:, None], np.where(tidx >= 0, tidx, len(ab.OUR_TECH_ORDER))] = True
    S[:, L.S_TECH:L.S_TECH + len(TECHNOLOGY_ORDER)] = researched[:, TECH_ORDER_IDX]

    # city slots
    blk = np.zeros((g, MAX_OWNED_CITIES, CITY_SLOT_FEATURE_DIM), dtype=np.float64)
    blk[:, :, 0] = 1.0
    blk[:, :, 1] = L.CELL_X[c_cell] / float(max(1, L.BOARD - 1))
    blk[:, :, 2] = L.CELL_Y[c_cell] / float(max(1, L.BOARD - 1))
    blk[:, :, 3] = c_lvl
    blk[:, :, 4] = c_pop
    blk[:, :, 5] = need
    blk[:, :, 6] = c_lvl + c_cap                                # production
    blk[:, :, 7] = c_units
    blk[:, :, 8] = c_lvl + 1                                    # unit capacity
    blk[:, :, 9] = c_cap
    blk[~present] = 0.0
    S[:, L.S_CITY:L.S_CITY + MAX_OWNED_CITIES * CITY_SLOT_FEATURE_DIM] = blk.reshape(g, -1)

    # diplomacy: DIPLOMACY researched, then only (tribe 1, peace) can be set
    S[:, L.S_DIPLO:L.S_DIPLO + len(DIPLOMACY_TECHNOLOGIES)] = researched[:, DIPLOMACY_TECH_IDX]
    S[:, L.PEACE_TRIBE1] = peace

    return P, S.astype(np.float32), ok


def _write(out: np.ndarray, rows: np.ndarray, P: np.ndarray, S: np.ndarray) -> None:
    g = len(rows)
    if g == 0:
        return
    L = layout(spec.side_of(P.shape[-1]))
    PLANES_END, SCAL = L.PLANES_END, L.SCAL
    if g == 1 or (rows[-1] - rows[0] == g - 1 and np.all(np.diff(rows) == 1)):
        r = slice(int(rows[0]), int(rows[0]) + g)
        out[r, :PLANES_END] = P.reshape(g, -1)
        out[r, SCAL] = S
    else:
        out[rows, :PLANES_END] = P.reshape(g, -1)
        out[rows, SCAL] = S


def base_obs(ta, sel: np.ndarray, out: np.ndarray, turns: np.ndarray, rows: Optional[np.ndarray] = None,
             cfg: Optional[BaseObsConfig] = None, tiles: Optional[np.ndarray] = None) -> np.ndarray:
    """Write the base observation of slots `sel` into `out[rows]` (float32 [*, 22423]; rows default 0..g-1), on its
    own columns only. `ta`: anything with tiles [G,29,121], scalars [G,3], players [G,4,4] and tech [G,51] (a
    TickArrays). `turns`: int [len(sel)], the viewer's turns_ended (the obs tick). `tiles` overrides `ta.tiles`, as
    the privileged kernel does for the merged view. Returns ok bool [len(sel)]."""
    sel = np.asarray(sel, dtype=np.int64).reshape(-1)
    rows = np.arange(len(sel), dtype=np.int64) if rows is None else np.asarray(rows, dtype=np.int64).reshape(-1)
    turns = np.asarray(turns, dtype=np.int64).reshape(-1)
    if not (len(rows) == len(sel) == len(turns)):
        raise ValueError("base_obs: sel, rows and turns differ in length")
    if len(sel) == 0:
        return np.zeros(0, dtype=bool)
    cfg = cfg or default_config()
    T = gather_planes(ta.tiles if tiles is None else tiles, sel)
    sc = np.asarray(ta.scalars)[sel]
    P, S, ok = compute(T, sc[:, 0], sc[:, 2], np.asarray(ta.players)[sel], np.asarray(ta.tech)[sel], turns, cfg)
    _write(out, rows, P, S)
    return ok


# --- kernel-contract wrappers ---------------------------------------------------------------------------------------

def viewer_turns(ctx, sel: np.ndarray) -> np.ndarray:
    """The viewer's turns_ended per selected slot: ctx.extras["turns"] (int [G], indexed by slot) when given, else
    ctx.state.turns_ended[slot, viewer] (the mover's seat, ta.scalars[:, 0])."""
    t = ctx.extras.get("turns") if getattr(ctx, "extras", None) else None
    if t is not None:
        return np.asarray(t, dtype=np.int64)[sel]
    if ctx.state is None:
        raise ValueError("base_obs: the context has neither extras['turns'] nor a SlotState")
    viewer = np.asarray(ctx.tick.scalars, dtype=np.int64)[sel, 0]
    return np.asarray(ctx.state.turns_ended, dtype=np.int64)[sel, viewer]


def _check_ctx_names(ctx, seen: list) -> None:
    """Check the engine names once per kernel object (TickArrays from an EngineBatch, or ctx.extras['names'])."""
    if seen:
        return
    names = ctx.extras.get("names") if getattr(ctx, "extras", None) else None
    owner = getattr(ctx.tick, "_owner", None)
    if names is None and owner is not None and getattr(owner, "ef", None) is not None:
        from pol_env.Tribes.py.polybots_env import engine_names

        names = engine_names(owner.ef)
    if names is not None:
        check_names(names)
    seen.append(True)


class BaseObsVec:
    """Kernel("base_obs", "vec"): writes out.obs[out.rows(sel)] on the base columns only."""
    name = "base_obs"
    impl = "vec"

    def __init__(self, cfg: Optional[BaseObsConfig] = None):
        self.cfg = cfg
        self._names_ok: list = []

    def __call__(self, ctx, sel, out) -> np.ndarray:
        sel = np.asarray(sel, dtype=np.int64)
        _check_ctx_names(ctx, self._names_ok)
        cfg = self.cfg or ctx.extras.get("base_obs_config") or default_config()
        return base_obs(ctx.tick, sel, out.obs, viewer_turns(ctx, sel), rows=out.rows(sel), cfg=cfg)


# --- the legacy per-slot reference (translate + the wrapper's encoder) ------------------------------------------

def slot_turn(ta, i: int, names: dict, tiles: Optional[np.ndarray] = None):
    """The EngineGame.turn() look-alike of slot i (what translate reads; no moves)."""
    from types import SimpleNamespace

    tl = (ta.tiles if tiles is None else tiles)[i]
    return SimpleNamespace(game=f"slot{i}", seat=int(ta.scalars[i][0]), size=spec.side_of(np.shape(tl)[-1]),
                           tiles=tl, scalars=ta.scalars[i],
                           players=ta.players[i], tech=ta.tech[i],
                           moves=np.zeros((0, len(names["move_fields"])), dtype=np.int32),
                           previews=np.zeros((0, 4), dtype=np.int16), names=names)


def legacy_vector(encoder, turn, turns_ended: int) -> np.ndarray:
    """The legacy observation vector of one turn: translate + WrapperEncoder.array (the pbx block is zero: no
    polybots_extra.attach). Its base columns are what the env's encode() gives (the encode path only adds the pbx
    block and the legal arrays)."""
    tr = ab.translate(turn, int(turns_ended), with_moves=False)
    return np.asarray(encoder.array(tr.obs, int(turns_ended)), dtype=np.float32)


def base_columns(side: int = BOARD) -> np.ndarray:
    """Bool mask [22423] (at 11x11; the side's observation width otherwise) of the columns base_obs writes."""
    L = layout(side)
    m = np.zeros(L.OBS_DIM, dtype=bool)
    m[:L.PLANES_END] = True
    m[L.SCAL] = True
    return m


class BaseObsLegacy:
    """Kernel("base_obs", "legacy") on translate + the wrapper encoder, per slot. Needs ctx.extras["encoder"] (a
    polybots_env.WrapperEncoder) and ctx.extras["names"] (or an EngineBatch tick). M2's kernels/legacy.py may
    register its own; this one is registered only when none is."""
    name = "base_obs"
    impl = "legacy"

    def __call__(self, ctx, sel, out) -> np.ndarray:
        sel = np.asarray(sel, dtype=np.int64)
        enc = ctx.extras["encoder"]
        names = _names_of(ctx)
        turns = viewer_turns(ctx, sel)
        rows = out.rows(sel)
        L = layout(spec.side_of(np.shape(ctx.tick.tiles)[-1]))
        for k, i in enumerate(sel.tolist()):
            v = legacy_vector(enc, slot_turn(ctx.tick, i, names), int(turns[k]))
            out.obs[rows[k], :L.PLANES_END] = v[:L.PLANES_END]
            out.obs[rows[k], L.SCAL] = v[L.SCAL]
        return np.ones(len(sel), dtype=bool)


def _names_of(ctx) -> dict:
    names = ctx.extras.get("names")
    if names is None:
        from pol_env.Tribes.py.polybots_env import engine_names

        names = engine_names(ctx.tick._owner.ef)
    return names


K.register("base_obs", "vec", BaseObsVec)
if not K.registered("base_obs", "legacy"):
    K.register("base_obs", "legacy", BaseObsLegacy)
