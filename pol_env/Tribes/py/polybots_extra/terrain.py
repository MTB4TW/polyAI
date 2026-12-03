"""Terrain group: terrain and resources one-hot (raw engine ids), special improvements, structure levels.

B0 reads terrain as one ordinal (fog = 7, ice and wetland folded into plain, mangrove into forest) and resources as
another ((id + 1) / 8; none and fog both 0), and it never sees villages as such, ruins as structures, lighthouses,
monuments, bridges, or the level of a windmill, sawmill, forge, market or temple (b0-missing-features-handoff.md
S18, C1, C11, C15). This module encodes those from the mover's own view only (ctx.turn), masked by explored.

Raw ids (rules v28, as tools/arena_bot): terrain 1 water, 2 ocean, 3 field, 4 mountain, 5 forest, 6 ice, 7 wetland,
8 mangrove (unexplored tiles read -1); resource 1 game, 2 crop, 3 fish, 4 whale, 5 metal, 6 fruit, 7 spores,
8 starfish, 9 aquacrop; improvement 1 city or village, 2 ruin, 3 road, 5 farm, 6 windmill, 12 lumber hut,
13 sawmill, 17-20 temples, 21 mine, 22 forge, 23-29 monuments, 47 lighthouse, 48 bridge, 50 market.

The engine gives improvement_level for cities only. Structure levels follow the game (and the ported champion,
tools/kevinz_bot/champion.structure_levels): a windmill / sawmill / forge has one level per adjacent farm / lumber
hut / mine of the same owner; a market sums the levels (at least 1 each) of its adjacent same-owner windmills,
sawmills and forges, at most 8; a temple is level 1 + (turns since built) // 2, at most 5, which needs memory: the
game turn this seat first saw it (ctx.memory["terrain"], cleared if the game turn goes back, i.e. a new game
reusing the dict); with no memory the temple level plane is zero and nothing is written.
Level planes are signed by the tile's owner (+ own, - enemy).
"""

from __future__ import annotations

import numpy as np

from tools import arena_bot as ab

# --- ids ---------------------------------------------------------------------------------------------------------
TERRAIN_IDS = (1, 2, 3, 4, 5, 6, 7, 8)
TERRAIN_NAMES = ("water", "ocean", "field", "mountain", "forest", "ice", "wetland", "mangrove")
RESOURCE_IDS = (1, 2, 3, 4, 5, 6, 7, 8, 9)
RESOURCE_NAMES = ("game", "crop", "fish", "whale", "metal", "fruit", "spores", "starfish", "aquacrop")
WATER_IDS, FOREST_IDS, MOUNTAIN = (1, 2), (5, 8), 4

CITY, RUIN, ROAD = 1, 2, 3
FARM, WINDMILL, LUMBER_HUT, SAWMILL, MINE, FORGE, MARKET = 5, 6, 12, 13, 21, 22, 50
TEMPLES = (17, 18, 19, 20)
MONUMENTS = tuple(range(23, 30))
LIGHTHOUSE, BRIDGE = 47, 48
SUPPLY = {WINDMILL: FARM, SAWMILL: LUMBER_HUT, FORGE: MINE}  # supply building -> the producer it counts
PRODUCER = {v: k for k, v in SUPPLY.items()}                 # producer -> the supply building it feeds
# Structures this module or arena_bot's building channels already name; anything else is "unmapped" (C15).
KNOWN_STRUCTURES = ({CITY, RUIN, ROAD, LIGHTHOUSE, BRIDGE} | set(TEMPLES) | set(MONUMENTS)
                    | set(ab.IMPROVEMENT_TO_BUILDING))
_BUILD_TO_ID = {name: k for k, name in ab.IMPROVEMENT_TO_BUILDING.items()}

# --- scales ------------------------------------------------------------------------------------------------------
SUPPLY_SCALE = 4.0     # a windmill next to 4 farms reads 1.0 (8 neighbours at most: 2.0)
MARKET_SCALE = 8.0     # the market's cap
TEMPLE_SCALE = 5.0     # the temple's cap
COUNT_SCALE = 4.0      # villages, ruins, lighthouses, temples counted on the map
MONUMENT_SCALE = 7.0   # seven monuments exist
LEVEL_SUM_SCALE = 16.0
RESOURCE_SCALE = 8.0
BOOST_SCALE = 4.0
CLIP = 2.0

PLANES = (
    "terrain_unexplored",
    *(f"terrain_{n}" for n in TERRAIN_NAMES),
    "terrain_other",
    *(f"resource_{n}" for n in RESOURCE_NAMES),
    "resource_other",
    "village",
    "ruin",
    "lighthouse",
    "monument",
    "monument_kind",
    "bridge",
    "temple",
    "structure_unmapped",
    "supply_level",
    "market_level",
    "temple_level",
    "producer_linked",
)

SCALARS = (
    "explored_water_frac",
    "explored_mountain_frac",
    "explored_forest_frac",
    "villages_visible",
    "ruins_visible",
    "lighthouses_seen",
    "monuments_own",
    "monuments_enemy",
    "temples_own",
    "temples_enemy",
    "own_supply_levels",
    "own_market_levels",
    "own_temple_levels",
    "own_free_resources",
)

LEGAL = (
    "tgt_forest",
    "tgt_mountain",
    "tgt_water",
    "tgt_resource",
    "tgt_village",
    "tgt_ruin",
    "tgt_structure",
    "build_supply_level",
    "build_market_level",
    "build_boost",
)

_P = {n: i for i, n in enumerate(PLANES)}
_S = {n: i for i, n in enumerate(SCALARS)}
_L = {n: i for i, n in enumerate(LEGAL)}


# Lookup tables over raw ids (clipped to [0, _LUT)): numpy indexing is much cheaper than np.isin on small boards.
_LUT = 256
TERRAIN_CLASS = np.full(_LUT, len(TERRAIN_IDS) + 1, dtype=np.int16)  # 1..8 by id, 9 other (0 = unexplored)
TERRAIN_CLASS[list(TERRAIN_IDS)] = np.arange(1, len(TERRAIN_IDS) + 1)
RESOURCE_CLASS = np.full(_LUT, len(RESOURCE_IDS) + 1, dtype=np.int16)  # 0 none, 1..9 by id, 10 other
RESOURCE_CLASS[0] = 0
RESOURCE_CLASS[list(RESOURCE_IDS)] = np.arange(1, len(RESOURCE_IDS) + 1)
_TERRAIN_AR = np.arange(len(TERRAIN_IDS) + 2, dtype=np.int16)[:, None, None]
_RESOURCE_AR = np.arange(1, len(RESOURCE_IDS) + 2, dtype=np.int16)[:, None, None]
F_TEMPLE, F_MONUMENT, F_SUPPLY, F_PRODUCER, F_UNMAPPED, F_STRUCTURE, F_MARKET = 1, 2, 4, 8, 16, 32, 64
IMP_FLAGS = np.zeros(_LUT, dtype=np.int16)
IMP_FLAGS[list(TEMPLES)] |= F_TEMPLE
IMP_FLAGS[list(MONUMENTS)] |= F_MONUMENT
IMP_FLAGS[list(SUPPLY)] |= F_SUPPLY
IMP_FLAGS[list(PRODUCER)] |= F_PRODUCER
IMP_FLAGS[MARKET] |= F_MARKET
IMP_FLAGS[1:] |= F_UNMAPPED
IMP_FLAGS[[k for k in KNOWN_STRUCTURES if k < _LUT]] &= ~F_UNMAPPED
IMP_FLAGS[4:] |= F_STRUCTURE  # any structure but city / village, ruin and road
MONUMENT_KIND = np.zeros(_LUT, dtype=np.float32)
MONUMENT_KIND[list(MONUMENTS)] = np.arange(1, len(MONUMENTS) + 1) / float(len(MONUMENTS))

# The eight improvement planes (village .. structure_unmapped) in one table lookup; "village" starts as every
# city improvement and owned cities ruling their own tile are cleared after.
_N_T, _N_R = len(TERRAIN_IDS) + 2, len(RESOURCE_IDS) + 1
_I0 = _P["village"]
assert PLANES[_I0:_I0 + 8] == ("village", "ruin", "lighthouse", "monument", "monument_kind", "bridge", "temple",
                               "structure_unmapped")
IMP_PLANES = np.zeros((_LUT, 8), dtype=np.float32)
IMP_PLANES[CITY, 0] = IMP_PLANES[RUIN, 1] = IMP_PLANES[LIGHTHOUSE, 2] = IMP_PLANES[BRIDGE, 5] = 1
IMP_PLANES[list(MONUMENTS), 3] = 1
IMP_PLANES[:, 4] = MONUMENT_KIND
IMP_PLANES[list(TEMPLES), 6] = 1
IMP_PLANES[:, 7] = (IMP_FLAGS & F_UNMAPPED) > 0
IMP_PLANES_T = np.ascontiguousarray(IMP_PLANES.T)  # [plane, id]
_LUT_INDEX = np.arange(_LUT, dtype=np.int64)  # np.take(_LUT_INDEX, ids, mode="clip"): ids clipped to [0, _LUT)
_LV0 = _P["supply_level"]
assert PLANES[_LV0:_LV0 + 3] == ("supply_level", "market_level", "temple_level")
_LV_UNSCALE = np.array([SUPPLY_SCALE, MARKET_SCALE, TEMPLE_SCALE], dtype=np.float32)  # plane -> level
# per legal action: the first six target features as one linear map of the planes at the target tile
_TGT = np.zeros((6, len(PLANES)), dtype=np.float32)
_TGT[0, [_P["terrain_forest"], _P["terrain_mangrove"]]] = 1
_TGT[1, _P["terrain_mountain"]] = 1
_TGT[2, [_P["terrain_water"], _P["terrain_ocean"]]] = 1
_TGT[3, _N_T:_N_T + _N_R] = 1  # any resource (the resource planes are one-hot)
_TGT[4, _P["village"]] = 1
_TGT[5, _P["ruin"]] = 1
assert LEGAL[:7] == ("tgt_forest", "tgt_mountain", "tgt_water", "tgt_resource", "tgt_village", "tgt_ruin",
                     "tgt_structure")
_SC_SCALE = np.array([1, 1, 1, COUNT_SCALE, COUNT_SCALE, COUNT_SCALE, MONUMENT_SCALE, MONUMENT_SCALE, COUNT_SCALE,
                      COUNT_SCALE, LEVEL_SUM_SCALE, LEVEL_SUM_SCALE, LEVEL_SUM_SCALE, RESOURCE_SCALE], dtype=np.float32)
assert len(_SC_SCALE) == len(SCALARS)


def _ids(a: np.ndarray) -> np.ndarray:
    """Raw ids as lookup-table indices (np.clip is several times slower on small arrays)."""
    return np.minimum(np.maximum(a, 0), _LUT - 1)


def neighbour_sum(a: np.ndarray) -> np.ndarray:
    """Sum over the 8 neighbours of every tile (off-board neighbours count 0)."""
    a = np.asarray(a, dtype=np.float32)
    n0, n1 = a.shape
    pad = np.zeros((n0 + 2, n1 + 2), dtype=np.float32)
    pad[1:-1, 1:-1] = a
    rows = pad[:-2] + pad[1:-1] + pad[2:]           # 3-row sums, shape (n0, n1 + 2)
    return rows[:, :-2] + rows[:, 1:-1] + rows[:, 2:] - a


def _game_turn(ctx) -> int:
    names = list(ctx.turn.names["scalar_fields"])
    return int(ctx.turn.scalars[names.index("turn")]) if "turn" in names else int(ctx.turns_ended)


def structure_levels(imp: np.ndarray, owner: np.ndarray):
    """(supply level, market level) per tile, unscaled, from explored-masked improvement and owner planes."""
    supply = np.zeros(imp.shape, dtype=np.float32)
    market = np.zeros(imp.shape, dtype=np.float32)
    is_supply = (IMP_FLAGS[_ids(imp)] & F_SUPPLY) > 0
    is_market = imp == MARKET
    if not is_supply.any() and not is_market.any():
        return supply, market
    for o in np.unique(owner[(is_supply | is_market) & (owner > 0)]).tolist():
        mine = owner == o
        for s, prod in SUPPLY.items():
            at = mine & (imp == s)
            if at.any():
                supply[at] = neighbour_sum(mine & (imp == prod))[at]
        at = mine & is_market
        if at.any():
            contrib = np.where(mine & is_supply, np.maximum(supply, 1.0), 0.0)
            market[at] = np.minimum(neighbour_sum(contrib)[at], 8.0)
    return supply, market


def _temple_levels(ctx, temple: np.ndarray, explored: np.ndarray):
    """1 + (turns since this seat first saw the temple) // 2, at most 5, per tile; None (all zero) with no memory
    or no temple in view. Updates ctx.memory["terrain"] (never when ctx.memory is None)."""
    if ctx.memory is None:
        return None
    size = temple.shape[0]
    mem = ctx.memory.setdefault("terrain", {})
    seen = mem.setdefault("temple_seen", {})  # tile y*size+x -> game turn
    game_turn = _game_turn(ctx)
    if game_turn < mem.get("last_turn", game_turn):  # the turn went back: a new game reusing the dict
        seen.clear()
    mem["last_turn"] = game_turn
    any_temple = bool(temple.any())
    if not seen and not any_temple:
        return None
    grid = ab.tile_index_grid(size)
    now = set(grid[temple].tolist())
    for t in [t for t in seen if t not in now]:
        if explored[t % size, t // size]:  # explored and no temple any more: destroyed
            del seen[t]
    if not any_temple:
        return None
    xs, ys = np.nonzero(temple)
    ages = np.empty(len(xs), dtype=np.float32)
    for j, (x, y) in enumerate(zip(xs.tolist(), ys.tolist())):
        ages[j] = game_turn - seen.setdefault(int(grid[x, y]), game_turn)
    level = np.zeros(temple.shape, dtype=np.float32)
    level[xs, ys] = np.clip(1 + ages // 2, 1, 5)
    return level


def _producer_linked(imp: np.ndarray, owner: np.ndarray) -> np.ndarray:
    """Farms / lumber huts / mines next to a same-owner windmill / sawmill / forge (booleans)."""
    linked = np.zeros(imp.shape, dtype=bool)
    for prod, s in PRODUCER.items():
        at = imp == prod
        if at.any():
            for o in np.unique(owner[at & (owner > 0)]).tolist():
                linked |= at & (owner == o) & (neighbour_sum((imp == s) & (owner == o)) > 0)
    return linked


def compute(ctx) -> dict:
    p = ctx.p
    size = ctx.size
    me = ctx.me
    explored = ctx.explored
    hidden = ~explored
    imp = np.where(explored, p["improvement"], 0)
    owner = np.where(explored, p["owner"], 0)
    t_cls = np.take(TERRAIN_CLASS, p["terrain"], mode="clip")  # ids < 0 read as 0 ("other"), masked next
    t_cls[hidden] = 0
    r_cls = np.take(RESOURCE_CLASS, p["resource"], mode="clip")  # ids < 0 read as none
    r_cls[hidden] = 0
    imp_c = np.take(_LUT_INDEX, imp, mode="clip")
    flags = IMP_FLAGS[imp_c]
    own = owner == me
    oe = np.empty((2, size, size), dtype=np.float32)
    oe[0], oe[1] = own, (owner > 0) & ~own
    sign = oe[0] - oe[1]

    planes = np.zeros((len(PLANES), size, size), dtype=np.float32)
    planes[:_N_T] = t_cls[None] == _TERRAIN_AR
    planes[_N_T:_N_T + _N_R] = r_cls[None] == _RESOURCE_AR
    planes[_I0:_I0 + 8] = IMP_PLANES_T[:, imp_c]
    if planes[_I0].any():  # owned cities that rule their own tile are not villages (arena_bot.is_city)
        ruling = p["ruling_city"]  # read on explored owned city tiles only
        planes[_I0][(planes[_I0] > 0) & (owner > 0) & ((ruling < 0) | (ruling == ab.tile_index_grid(size)))] = 0

    supply = None
    if ((flags & (F_SUPPLY | F_MARKET)) > 0).any():
        supply, market = structure_levels(imp, owner)
        planes[_LV0] = sign * np.minimum(supply / SUPPLY_SCALE, CLIP)
        planes[_LV0 + 1] = sign * market / MARKET_SCALE
        if ((flags & F_PRODUCER) > 0).any():
            planes[_P["producer_linked"]] = sign * _producer_linked(imp, owner)
    temple_level = _temple_levels(ctx, planes[_P["temple"]] > 0, explored)
    if temple_level is not None:
        planes[_LV0 + 2] = sign * temple_level / TEMPLE_SCALE

    # --- scalars: counts and level sums read back from the planes ---
    tsum = planes[:_I0 + 3].sum(axis=(1, 2))  # tiles per terrain / resource class, villages, ruins, lighthouses
    n_explored = max(size * size - float(tsum[0]), 1.0)
    # [monument, temple] x [own, enemy] tile counts
    mt = planes[_P["monument"]:_P["temple"] + 1:_P["temple"] - _P["monument"]].reshape(2, -1) @ oe.reshape(2, -1).T
    lv = (np.maximum(planes[_LV0:_LV0 + 3], 0).sum(axis=(1, 2)) * _LV_UNSCALE).tolist()  # own levels
    free = np.count_nonzero(own & (r_cls > 0) & (imp <= 0))
    scalars = np.array([(tsum[1] + tsum[2]) / n_explored, tsum[4] / n_explored, (tsum[5] + tsum[8]) / n_explored,
                        tsum[_I0], tsum[_I0 + 1], tsum[_I0 + 2], mt[0, 0], mt[0, 1], mt[1, 0], mt[1, 1],
                        lv[0], lv[1], lv[2], free], dtype=np.float32) / _SC_SCALE
    np.minimum(scalars, CLIP, out=scalars)  # every scalar is a non-negative count or fraction

    # --- per legal action: rows with an on-board target_x / target_y ---
    legal = ctx.tr.legal
    out = np.zeros((len(legal), len(LEGAL)), dtype=np.float32)
    rows, xs, ys, builds = [], [], [], []
    for i, a in enumerate(legal):
        x, y = a.get("target_x", -1), a.get("target_y", -1)
        if 0 <= x < size and 0 <= y < size:
            rows.append(i), xs.append(x), ys.append(y)
            if a.get("type") == "BUILD":
                builds.append((i, x, y, _BUILD_TO_ID.get(a.get("building_type"))))
    if not rows:
        return {"planes": planes, "scalars": scalars, "legal": out}
    out[rows, :6] = (_TGT @ planes[:, xs, ys]).T
    out[rows, 6] = imp_c[xs, ys] >= 4  # any structure but city / village, ruin and road
    cache = {}

    def around(key, mask_fn):
        if key not in cache:
            cache[key] = neighbour_sum(mask_fn())
        return cache[key]

    for i, x, y, kind in builds:
        if kind in SUPPLY:  # the new windmill / sawmill / forge's level: adjacent own producers
            n = around(("prod", kind), lambda: own & (imp == SUPPLY[kind]))[x, y]
            out[i, _L["build_supply_level"]] = min(n / SUPPLY_SCALE, CLIP)
        elif kind == MARKET:  # the new market's level: adjacent own supply buildings' levels (each >= 1), cap 8
            n = around("market", lambda: np.where(own & ((flags & F_SUPPLY) > 0),
                                                  1.0 if supply is None else np.maximum(supply, 1.0), 0.0))[x, y]
            out[i, _L["build_market_level"]] = min(n, 8.0) / MARKET_SCALE
        elif kind in PRODUCER:  # a new farm / lumber hut / mine raises each adjacent own supply building by 1
            n = around(("supply", kind), lambda: own & (imp == PRODUCER[kind]))[x, y]
            out[i, _L["build_boost"]] = min(n / BOOST_SCALE, CLIP)
    return {"planes": planes, "scalars": scalars, "legal": out}
