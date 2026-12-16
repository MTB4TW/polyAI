"""Actions group: per-legal-action context the other groups do not cover, legal-list summary scalars, and planes of
where the legal actions point (b0-missing-features-handoff.md M6, S15, C7).

Growth (M6, the B0 bug): a city levels up when its `city_progress` (population gathered towards the next level; it
can be negative after a city changes hands) reaches level + 1. `city_population` is the running total and must not
be used. Population gained by an action (public Polytopia rules, checked against the engine on seeds 30150-30165):
fruit, hunting, fishing +1; farm +2; mine +2; lumber hut +1; port +1; temples +1; market 0; windmill +1 per
adjacent farm, forge +2 per adjacent mine, sawmill +1 per adjacent lumber hut (adjacent = the 8 neighbours inside
the same city's borders); a farm / mine / lumber hut next to a windmill / forge / sawmill of the same city also
raises that building (+1 / +2 / +1 each). Destroy removes what the improvement gave; the city reward "population
growth" gives +3. When a level is reached the engine shows progress 0 and holds the excess until the reward is
chosen, so for BUILD / RESOURCE_GATHERING `growth_levels_up` = progress + gain >= level + 1 is exact (and
`growth_progress_after` is capped at 1). For LEVEL_UP with population growth the held excess (0-2) is not in the
mover's view, so `growth_levels_up` and `growth_progress_after` are lower bounds there: never a false level-up, but
about 1 in 6 such choices levels the city although the feature says 0 (tools/tests checks both directions).

Fairness: only `ctx.turn` / `ctx.tr` (the mover's view). Villages, ruins, enemy units and cities are read only on
explored tiles; "unexplored" is the complement of the explored plane. No memory is used: `ctx.memory=None` gives
the same output. Legal features are zero for rows they do not apply to, and everything is zero when
`ctx.tr.legal` is empty.

Scales (stated once): action counts by type / TYPE_SCALE[type]; legal count log1p(n) / log1p(500); unit counts / 10;
population / 4; stars / 20; attack and defence in shown units / 5 (a warrior is 2 / 2); move and range / 3; max
HP / 40 (a giant); Chebyshev distance deltas / 3 (signed, + = closer); tiles revealed / 9. Clipped at 2 (signed
features at [-1, 1]).
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from tools import arena_bot as ab

CLIP = 2.0
POP_SCALE = 4.0
STAR_SCALE = 20.0
STAT_SCALE = 5.0
MOVE_SCALE = 3.0
HP_SCALE = 40.0
DIST_SCALE = 3.0
REVEAL_SCALE = 9.0
UNIT_SCALE = 10.0
LEGAL_LOG_SCALE = math.log1p(500.0)
TILE_COUNT_SCALE = 4.0

# Legal action types counted in the summary scalars, with the count that maps to 1.
TYPE_SCALE = (("MOVE", 50.0), ("ATTACK", 10.0), ("CONVERT", 5.0), ("CAPTURE", 3.0), ("SPAWN", 10.0),
              ("RESEARCH_TECH", 10.0), ("BUILD", 20.0), ("RESOURCE_GATHERING", 10.0), ("BUILD_ROAD", 20.0),
              ("LEVEL_UP", 4.0), ("RECOVER", 5.0), ("MAKE_VETERAN", 5.0), ("EXAMINE", 3.0), ("HEAL_OTHERS", 5.0),
              ("DISBAND", 10.0), ("DESTROY", 10.0), ("BURN_FOREST", 5.0), ("BREAK_PEACE", 1.0))

# Arena improvement ids (rules v28).
FARM, WINDMILL, PORT, LUMBER_HUT, SAWMILL, MINE, FORGE, MARKET = 5, 6, 8, 12, 13, 21, 22, 50
HUNTING, FISHING_HARVEST, FRUIT_HARVEST = 9, 7, 15
TEMPLES = (17, 18, 19, 20)
MONUMENTS = tuple(range(23, 30))
# Flat population an improvement gives its city.
POP_FLAT = {HUNTING: 1, FISHING_HARVEST: 1, FRUIT_HARVEST: 1, FARM: 2, MINE: 2, LUMBER_HUT: 1, PORT: 1, MARKET: 0,
            **{t: 1 for t in TEMPLES}, **{m: 3 for m in MONUMENTS}}
# Upgrade buildings: building -> (the improvement it counts, population per counted neighbour).
UPGRADES = {WINDMILL: (FARM, 1), FORGE: (MINE, 2), SAWMILL: (LUMBER_HUT, 1)}
FEEDS = {base: (building, per) for building, (base, per) in UPGRADES.items()}
POP_GROWTH_REWARD = 8          # REWARD_TO_OURS: POP_GROWTH
POP_GROWTH_AMOUNT = 3

# Our tech name -> the unit it unlocks (arena unit kind). Checked: every Train move of these kinds appears only
# after the tech is researched (tools/tests/test_polybots_extra_actions.py).
TECH_UNLOCKS = {"RIDING": 3, "ARCHERY": 9, "SHIELDS": 5, "SMITHERY": 11, "CHIVALRY": 4, "MATHEMATICS": 8,
                "PHILOSOPHY": 10, "DIPLOMACY": 38}
TECH_TIER = {**{t: 1 for t in ("CLIMBING", "FISHING", "HUNTING", "ORGANIZATION", "RIDING")},
             **{t: 2 for t in ("MEDITATION", "MINING", "SAILING", "ARCHERY", "FORESTRY", "FARMING", "SHIELDS",
                               "ROADS", "FREE_SPIRIT", "WHALING")},
             **{t: 3 for t in ("PHILOSOPHY", "SMITHERY", "NAVIGATION", "AQUATISM", "SPIRITUALISM", "MATHEMATICS",
                               "CONSTRUCTION", "DIPLOMACY", "TRADE", "CHIVALRY")}}
# Arena unit kind -> (movement, range), public Polytopia stats.
UNIT_MOVE_RANGE = {2: (1, 1), 3: (2, 1), 4: (3, 1), 5: (1, 1), 8: (1, 3), 9: (1, 2), 10: (1, 1), 11: (1, 1),
                   12: (1, 1), 37: (2, 1), 38: (2, 1)}
OUR_NAME_TO_KIND = {name: kind for kind, name in ab.UNIT_TO_OURS.items()}
MOUNTAIN = 4

PLANES = (
    "legal_attack_targets",   # ATTACK + CONVERT actions aimed at the tile / 4
    "legal_capture_tiles",    # 1 where a CAPTURE is legal (village or city tile)
    "legal_move_dest_count",  # MOVE actions ending on the tile / 4
    "legal_growth_gain",      # largest population a legal BUILD / RESOURCE_GATHERING on the tile gives / 4
    "legal_levelup_tiles",    # 1 where a legal BUILD / RESOURCE_GATHERING levels its city up
    "legal_spawn_cities",     # 1 on own city tiles with a legal SPAWN
    "legal_road_tiles",       # 1 where BUILD_ROAD is legal
)

SCALARS = (
    "n_legal_log",            # log1p(#legal) / log1p(500)
    *(f"n_{t.lower()}" for t, _ in TYPE_SCALE),  # count of each type / TYPE_SCALE
    "units_can_move",         # distinct units with a legal MOVE / 10
    "units_can_attack",       # distinct units with a legal ATTACK or CONVERT / 10
    "units_can_capture",      # distinct units with a legal CAPTURE / 10
    "n_levelup_growth",       # BUILD / RESOURCE_GATHERING / LEVEL_UP actions that level a city up / 4
    "max_growth_gain",        # largest population gain of a legal action / 4
    "only_end_turn",          # 1 if END_TURN is the only legal action
    "cheapest_spawn_frac",    # cheapest legal SPAWN cost / stars (0 if none), clipped at 1
)

LEGAL = (
    "star_cost_frac",         # star cost / max(stars, 1), clipped at 1
    "stars_after",            # (stars - cost) / 20, in [-1, 2]
    "growth_pop_gain",        # signed population the action gives its city / 4 (BUILD, GATHER, DESTROY, LEVEL_UP)
    "growth_progress_before", # city progress / (level + 1), in [-1, 1] (growth actions only)
    "growth_progress_after",  # min(progress + gain, level + 1) / (level + 1), in [-1, 1]
    "growth_levels_up",       # 1 if the action brings the city to its next level (LEVEL_UP: lower bound)
    "research_tier",          # tech tier / 3
    "research_unlocks_unit",  # 1 if the tech unlocks a unit
    "new_unit_attack",        # SPAWN: trained unit's attack / 5; RESEARCH: the unlocked unit's
    "new_unit_defence",       # same, defence / 5
    "new_unit_move",          # same, movement / 3
    "new_unit_range",         # same, range / 3
    "new_unit_hp",            # same, max HP / 40
    "capture_enemy_city",     # CAPTURE of a city the enemy owns
    "capture_enemy_capital",  # CAPTURE of the enemy capital
    "capture_village",        # CAPTURE of a village (not a city)
    "move_dist",              # MOVE: Chebyshev length / 3
    "move_toward_enemy",      # MOVE: (d(src) - d(dst)) / 3 to the nearest visible enemy unit or city
    "move_toward_enemy_city", # MOVE: same, nearest explored enemy city
    "move_toward_village",    # MOVE: same, nearest explored village
    "move_toward_ruin",       # MOVE: same, nearest explored ruin
    "move_toward_unexplored", # MOVE: same, nearest unexplored tile
    "move_reveals",           # MOVE: unexplored tiles in vision of dst (radius 2 on mountains) / 9
    "move_onto_road",         # MOVE: dst has a road or is a city
    "move_along_road",        # MOVE: src and dst both road or city
    "move_onto_village",      # MOVE: dst is a village
    "move_onto_ruin",         # MOVE: dst is a ruin
)

_SCALAR_INDEX = {n: i for i, n in enumerate(SCALARS)}
_LEGAL_INDEX = {n: i for i, n in enumerate(LEGAL)}
_TYPE_COL = {t: (_SCALAR_INDEX[f"n_{t.lower()}"], s) for t, s in TYPE_SCALE}
_GROWTH_TYPES = ("BUILD", "RESOURCE_GATHERING", "DESTROY", "LEVEL_UP")


def _unit_stats(kind: int) -> tuple:
    a, d, hp = ab.UNIT_STATS.get(kind, (0, 0, 0))
    mv, rg = UNIT_MOVE_RANGE.get(kind, (1, 1))
    return (min(a / 10.0 / STAT_SCALE, CLIP), min(d / 10.0 / STAT_SCALE, CLIP), mv / MOVE_SCALE, rg / MOVE_SCALE,
            min(hp / 10.0 / HP_SCALE, CLIP))


_UNIT_STAT_ROWS = {k: _unit_stats(k) for k in set(ab.UNIT_TO_OURS) | set(TECH_UNLOCKS.values())}


def improvement_pop(imp: np.ndarray, ruling: np.ndarray, tx: int, ty: int, option: int, city: int) -> int:
    """Population an improvement `option` on (tx, ty) gives city tile `city`: its own value plus what it adds to
    the upgrade buildings around it. `imp` / `ruling` are the explored-masked improvement and ruling-city planes."""
    size = imp.shape[0]
    x0, x1, y0, y1 = max(0, tx - 1), min(size, tx + 2), max(0, ty - 1), min(size, ty + 2)
    nb_imp = imp[x0:x1, y0:y1]
    same = ruling[x0:x1, y0:y1] == city
    if option in UPGRADES:
        base, per = UPGRADES[option]
        return per * int((same & (nb_imp == base)).sum())
    gain = POP_FLAT.get(option, 0)
    if option in FEEDS:
        building, per = FEEDS[option]
        gain += per * int((same & (nb_imp == building)).sum())
    return gain


_TABLES: dict = {}


def board_tables(size: int):
    """Per board size, cached: Chebyshev distance [k, k'] between tiles k = x * size + y (the flattened [x][y]
    layout), and the radius-1 / radius-2 neighbourhood matrices (float32, for counting with a mat-vec)."""
    t = _TABLES.get(size)
    if t is None:
        x, y = np.divmod(np.arange(size * size), size)
        dist = np.maximum(np.abs(x[:, None] - x[None, :]), np.abs(y[:, None] - y[None, :])).astype(np.int16)
        t = _TABLES[size] = (dist, (dist <= 1).astype(np.float32), (dist <= 2).astype(np.float32))
    return t


_FAR = 1000
_TOWARD_COLS = np.array([_LEGAL_INDEX[n] for n in ("move_toward_enemy", "move_toward_enemy_city", "move_toward_village",
                                                   "move_toward_ruin", "move_toward_unexplored")])
_DETAIL_TYPES = frozenset(("CAPTURE", "SPAWN", "RESEARCH_TECH") + _GROWTH_TYPES)


def compute(ctx):
    size = ctx.size
    legal = ctx.tr.legal
    n = len(legal)
    planes = np.zeros((len(PLANES), size, size), dtype=np.float32)
    scalars = np.zeros(len(SCALARS), dtype=np.float32)
    feats = np.zeros((n, len(LEGAL)), dtype=np.float32)
    if n == 0:
        return {"planes": planes, "scalars": scalars, "legal": feats}

    turn, p, me = ctx.turn, ctx.p, ctx.me
    stars = int(ctx.field("scalar_fields", turn.scalars, "stars"))
    explored = ctx.explored
    L = _LEGAL_INDEX
    area = size * size

    # The raw move row of every legal action: kind, source and target tiles (arena index y * size + x), option.
    fields = list(turn.names["move_fields"])
    kinds = turn.names["kinds"]
    rows = np.asarray(turn.moves)[np.asarray(ctx.tr.arena_index, dtype=np.int64)]
    kind = rows[:, fields.index("kind")]
    src_t, dst_t, opt = rows[:, fields.index("source")], rows[:, fields.index("target")], rows[:, fields.index("option")]
    sy, sx = np.divmod(src_t, size)
    dy, dx = np.divmod(dst_t, size)
    src_k, dst_k = sx * size + sy, dx * size + dy   # -> the flat index of the [x][y] planes

    types = [a["type"] for a in legal]
    counts = Counter(types)
    detail = [i for i, t in enumerate(types) if t in _DETAIL_TYPES]
    has_move = "MOVE" in counts

    # Board masks, built only when some action needs them.
    imp_raw, owner_g = p["improvement"], p["owner"]
    if has_move or "CAPTURE" in counts:
        city_mask = explored & ab.city_grid_mask(p)
        village_mask = explored & (imp_raw == ab.IMPROVEMENT_CITY) & ~city_mask
    if any(types[i] in _GROWTH_TYPES for i in detail):
        imp = np.where(explored, imp_raw, 0)
        ruling = np.where(explored, p["ruling_city"], -1)

    # --- star cost (every row) ---
    costs = np.fromiter((a["star_cost"] for a in legal), dtype=np.float32, count=n)
    feats[:, L["star_cost_frac"]] = np.minimum(costs * (1.0 / max(stars, 1)), 1.0)
    feats[:, L["stars_after"]] = np.maximum(np.minimum((stars - costs) * (1.0 / STAR_SCALE), CLIP), -1.0)

    # --- vectorised by raw move kind ---
    is_move = kind == kinds["Move"]
    is_attack = kind == kinds["Attack"]                       # ATTACK and CONVERT
    flat = planes.reshape(len(PLANES), area)
    if "ATTACK" in counts or "CONVERT" in counts:
        flat[0] = np.minimum(np.bincount(dst_k[is_attack], minlength=area) / TILE_COUNT_SCALE, CLIP)
    if has_move:
        flat[2] = np.minimum(np.bincount(dst_k[is_move], minlength=area) / TILE_COUNT_SCALE, CLIP)
    if "BUILD_ROAD" in counts:
        flat[6, dst_k[(kind == kinds["Build"]) & (opt == ab.IMPROVEMENT_ROAD)]] = 1.0

    capture_srcs, spawn_costs = set(), []
    n_levelup, max_gain = 0, 0
    if detail:
        level_g, progress_g, capital_g = p["improvement_level"], p["city_progress"], p["capital_of"]
        stat_lo, stat_hi = L["new_unit_attack"], L["new_unit_hp"] + 1
    for i in detail:
        a, t = legal[i], types[i]
        if t == "CAPTURE":
            capture_srcs.add(int(src_t[i]))
            cx, cy = a["target_x"], a["target_y"]
            planes[1, cx, cy] = 1.0
            if a.get("capture_type") == "CITY" and city_mask[cx, cy] and int(owner_g[cx, cy]) != me:
                feats[i, L["capture_enemy_city"]] = 1.0
                if int(capital_g[cx, cy]) == int(owner_g[cx, cy]):
                    feats[i, L["capture_enemy_capital"]] = 1.0
            elif village_mask[cx, cy]:
                feats[i, L["capture_village"]] = 1.0
            continue
        if t == "SPAWN":
            planes[5, a["city_x"], a["city_y"]] = 1.0
            spawn_costs.append(a["star_cost"])
            stats = _UNIT_STAT_ROWS.get(OUR_NAME_TO_KIND.get(a.get("unit_type"), -1))
            if stats is not None:
                feats[i, stat_lo:stat_hi] = stats
            continue
        if t == "RESEARCH_TECH":
            tech = a.get("tech_type")
            feats[i, L["research_tier"]] = TECH_TIER.get(tech, 0) / 3.0
            unlocked = TECH_UNLOCKS.get(tech)
            if unlocked is not None:
                feats[i, L["research_unlocks_unit"]] = 1.0
                feats[i, stat_lo:stat_hi] = _UNIT_STAT_ROWS[unlocked]
            continue
        # growth: BUILD, RESOURCE_GATHERING, DESTROY, LEVEL_UP
        cx, cy = a["city_x"], a["city_y"]
        if not (explored[cx, cy] and int(owner_g[cx, cy]) == me):
            continue
        tx, ty = a["target_x"], a["target_y"]
        option = int(opt[i])
        if t == "LEVEL_UP":
            gain = POP_GROWTH_AMOUNT if option == POP_GROWTH_REWARD else 0
            if gain == 0:
                continue
        elif t == "DESTROY":
            gain = -improvement_pop(imp, ruling, tx, ty, int(imp[tx, ty]), cy * size + cx)
        else:
            gain = improvement_pop(imp, ruling, tx, ty, option, cy * size + cx)
        need = max(1, int(level_g[cx, cy])) + 1
        prog = int(progress_g[cx, cy])
        ups = gain > 0 and prog + gain >= need
        feats[i, L["growth_pop_gain"]] = max(-1.0, min(gain / POP_SCALE, CLIP))
        feats[i, L["growth_progress_before"]] = max(-1.0, min(prog / need, 1.0))
        feats[i, L["growth_progress_after"]] = max(-1.0, min(prog + gain, need) / need)
        if ups:
            feats[i, L["growth_levels_up"]] = 1.0
            n_levelup += 1
        max_gain = max(max_gain, gain)
        if t != "LEVEL_UP" and gain > 0:
            planes[3, tx, ty] = max(planes[3, tx, ty], min(gain / POP_SCALE, CLIP))
            if ups:
                planes[4, tx, ty] = 1.0

    # --- MOVE context, vectorised over the move rows ---
    move_srcs = 0
    if has_move:
        idx = np.nonzero(is_move)[0]
        ruin_mask = explored & (imp_raw == ab.IMPROVEMENT_RUIN)
        s_k, d_k = src_k[idx], dst_k[idx]
        move_srcs = len(set(s_k.tolist()))
        dist, near1, near2 = board_tables(size)
        feats[idx, L["move_dist"]] = dist[s_k, d_k] * (1.0 / DIST_SCALE)
        explored_flat = explored.reshape(-1)
        unexplored = ~explored_flat
        enemy_city = city_mask & (owner_g != me)
        sets = np.stack((ctx.enemy_units | enemy_city, enemy_city, village_mask, ruin_mask)).reshape(4, area)
        sets = np.concatenate((sets, unexplored[None]))                       # [5, area], _TOWARD order
        present = sets.any(axis=1)
        if present.any():
            m = len(idx)
            far = np.where(sets, 0, _FAR).astype(np.int16)[:, None, :]          # [5, 1, area]
            near = (dist[np.concatenate((s_k, d_k))][None] + far).min(axis=2)   # [5, 2m]
            delta = (near[:, :m] - near[:, m:]) * (present[:, None] * (1.0 / DIST_SCALE))
            feats[idx[:, None], _TOWARD_COLS] = np.maximum(np.minimum(delta, 1.0), -1.0).T
        if present[4]:
            u = unexplored.astype(np.float32)
            mountain = explored_flat[d_k] & (p["terrain"].reshape(-1)[d_k] == MOUNTAIN)
            seen = np.where(mountain, near2[d_k] @ u, near1[d_k] @ u)
            feats[idx, L["move_reveals"]] = np.minimum(seen * (1.0 / REVEAL_SCALE), CLIP)
        roadish = (explored & ((p["road"] > 0) | city_mask)).reshape(-1)
        on_dst = roadish[d_k]
        feats[idx, L["move_onto_road"]] = on_dst
        feats[idx, L["move_along_road"]] = on_dst & roadish[s_k]
        feats[idx, L["move_onto_village"]] = village_mask.reshape(-1)[d_k]
        feats[idx, L["move_onto_ruin"]] = ruin_mask.reshape(-1)[d_k]

    # --- summary scalars ---
    S = _SCALAR_INDEX
    scalars[S["n_legal_log"]] = min(math.log1p(n) / LEGAL_LOG_SCALE, CLIP)
    for t, c in counts.items():
        col = _TYPE_COL.get(t)
        if col is not None:
            scalars[col[0]] = min(c / col[1], CLIP)
    scalars[S["units_can_move"]] = min(move_srcs / UNIT_SCALE, CLIP)
    if "ATTACK" in counts or "CONVERT" in counts:
        scalars[S["units_can_attack"]] = min(len(set(src_k[is_attack].tolist())) / UNIT_SCALE, CLIP)
    scalars[S["units_can_capture"]] = min(len(capture_srcs) / UNIT_SCALE, CLIP)
    scalars[S["n_levelup_growth"]] = min(n_levelup / TILE_COUNT_SCALE, CLIP)
    scalars[S["max_growth_gain"]] = min(max_gain / POP_SCALE, CLIP)
    scalars[S["only_end_turn"]] = float(n == 1 and types[0] == "END_TURN")
    if spawn_costs:
        scalars[S["cheapest_spawn_frac"]] = min(min(spawn_costs) / max(stars, 1), 1.0)
    return {"planes": planes, "scalars": scalars, "legal": feats}
