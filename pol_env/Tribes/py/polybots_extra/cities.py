"""Cities group: own and enemy cities, capitals, levels, walls, true growth, occupation, connection, parks,
capital distances, and the city context of each legal action.

Read only from the mover's own view (ctx.turn / ctx.tr), every tile masked by ctx.explored. Enemy population,
progress, connection and super units are never read, nor the home city of enemy units (the engine hides most of
these as -1; the test scrambles them on enemy tiles to check). Walls, parks, levels and capitals of explored
enemy cities are visible on the game's map. The ruling_city index of explored territory is
not used to locate unexplored cities. No memory is kept (Polytopia's explored tiles always show the current state).

Unit capacity of a city is level + 1 (checked against the engine: a city with level + 1 units homed is never
offered Train). Growth: the engine's `city_progress` is population minus the population spent on earlier levels;
the next level needs level + 1 (city_population is the running total and is not used).
"""

from __future__ import annotations

import numpy as np

from tools import arena_bot as ab

LEVEL_SCALE = 5.0      # city level / 5, clipped at 2
COUNT_SCALE = 4.0      # counts of cities / units / walls, / 4, clipped at 2
CITY_COUNT_SCALE = 8.0
LEVEL_SUM_SCALE = 20.0
INCOME_SCALE = 30.0
CAPACITY_SCALE = 16.0

PLANES = (
    "own_city",                 # 1 on own city tiles
    "enemy_city",               # 1 on explored enemy city tiles
    "own_capital",              # our original capital tile (capital_of == us), whoever holds it
    "enemy_capital",            # the enemy's original capital tile, whoever holds it (explored only)
    "own_city_level",           # level / 5 on own city tiles (clip 2)
    "enemy_city_level",         # level / 5 on explored enemy city tiles (clip 2)
    "own_city_wall",
    "enemy_city_wall",
    "own_city_progress",        # true progress / (level + 1), clip [-1, 1] (negative when population fell)
    "own_city_near_level",      # 1 if one more population levels the city up
    "own_city_connected",       # connected to the capital (engine city_connected > 0)
    "city_parks",               # parks / 4, signed: + own, - enemy (clip [-1, 1])
    "own_city_super_units",     # super-unit rewards taken / 4 (own only)
    "own_city_occupied",        # an explored enemy unit stands on our city (no income, capture next turn)
    "enemy_city_occupied",      # our unit stands on an enemy city
    "own_city_enemy_adjacent",  # enemy units in the 8 neighbours of our city / 4 (clip 2)
    "enemy_city_own_adjacent",  # our units in the 8 neighbours of an enemy city / 4 (clip 2)
    "own_city_units",           # own units homed in the city / capacity (level + 1)
    "own_city_can_train",       # a legal SPAWN exists for this city
    "own_city_reward_pending",  # a legal LEVEL_UP exists for this city
    "own_capital_proximity",    # 1 - Chebyshev distance to our capital / (size - 1); 0 everywhere if none
    "enemy_capital_proximity",  # same for the explored enemy capital
    "enemy_city_proximity",     # same for the nearest explored enemy city
)

SCALARS = (
    "own_city_count",           # / 8 (clip 2)
    "enemy_city_count",         # explored enemy cities / 8
    "own_level_sum",            # / 20
    "enemy_level_sum",          # explored enemy cities / 20
    "own_capital_level",        # / 5, 0 if we do not hold it
    "enemy_capital_level",      # / 5, 0 if unexplored
    "enemy_capital_known",
    "own_capital_held",
    "own_capital_lost",         # our capital is held by the enemy
    "enemy_capital_taken",      # we hold the enemy capital
    "own_cities_occupied",      # / 4
    "own_cities_threatened",    # own cities with an adjacent or occupying enemy unit / 4
    "enemy_cities_occupied",    # enemy cities we stand on / 4
    "own_walls",                # / 4
    "enemy_walls",              # / 4
    "own_cities_near_level",    # / 4
    "own_connected_fraction",   # connected non-capital cities / non-capital cities
    "capitals_distance",        # Chebyshev own capital <-> enemy capital / (size - 1); 0 if either unknown
    "enemy_city_distance",      # own capital -> nearest explored enemy city / (size - 1); 0 if unknown
    "own_income_estimate",      # sum over unoccupied own cities of level (+1 held own capital) / 30 (estimate)
    "own_free_unit_slots",      # sum of (level + 1 - homed units) / 16
    "enemy_unit_capacity",      # sum over explored enemy cities of (level + 1) / 16
)

LEGAL = (
    "tgt_own_city",             # target / destination tile is our city
    "tgt_enemy_city",
    "tgt_own_capital",
    "tgt_enemy_capital",
    "tgt_city_level",           # level / 5 of the city at the target tile (either side)
    "tgt_city_wall",
    "tgt_city_contested",       # the target city has a unit of the other side on it
    "src_own_city",             # the acting unit stands on our city (moving it leaves the city)
    "src_enemy_city",           # the acting unit stands on an enemy city (occupying it)
    "city_level",               # acting city (SPAWN, LEVEL_UP, BUILD, ...): level / 5
    "city_is_capital",
    "city_progress",            # acting city's true progress / (level + 1), clip [-1, 1]
    "city_occupied",            # acting city has an enemy unit on it
    "city_enemy_adjacent",      # enemy units adjacent to the acting city / 4
    "city_units",               # units homed in the acting city / capacity (level + 1)
    "enemy_city_delta",         # MOVE: Chebyshev distance to the nearest enemy city, src - dst, / 2 clip [-1, 1]
)

_GRIDS: dict[int, tuple] = {}
_PLANE_ROWS: dict[tuple, tuple] = {}
_CITY_FIELDS = ("owner", "capital_of", "improvement_level", "city_wall", "city_progress", "city_connected",
                "city_parks", "city_super_units")


def _grids(size: int):
    g = _GRIDS.get(size)
    if g is None:
        flat = np.arange(size * size)  # the engine's tile order, y * size + x
        g = _GRIDS[size] = (flat % size, flat // size, flat)
    return g


def _rows(names) -> tuple:
    key = tuple(names)
    r = _PLANE_ROWS.get(key)
    if r is None:
        ix = {n: i for i, n in enumerate(key)}
        r = _PLANE_ROWS[key] = (ix, [ix[n] for n in _CITY_FIELDS])
    return r


def _cheb_min(xs, ys, pts):
    """Chebyshev distance (flat tile order) from every tile to the nearest of pts [(x, y)], or None if none."""
    d = None
    for x, y in pts:
        di = np.maximum(np.abs(xs - x), np.abs(ys - y))
        d = di if d is None else np.minimum(d, di)
    return d


def compute(ctx) -> dict:
    turn = ctx.turn
    size, me = ctx.size, ctx.me
    legal = ctx.tr.legal
    span = float(max(1, size - 1))
    planes = np.zeros((len(PLANES), size, size), dtype=np.float32)
    scalars = np.zeros(len(SCALARS), dtype=np.float32)
    out = np.zeros((len(legal), len(LEGAL)), dtype=np.float32)

    # the raw tiles [plane, y * size + x] of the mover's own view; everything below is masked by explored
    tiles = np.asarray(turn.tiles)
    ix, city_rows = _rows(turn.names["tile_planes"])
    xs, ys, flat = _grids(size)
    explored = tiles[ix["explored"]] == 1
    ruling = tiles[ix["ruling_city"]]
    city_mask = (explored & (tiles[ix["improvement"]] == ab.IMPROVEMENT_CITY) & (tiles[ix["owner"]] > 0)
                 & ((ruling < 0) | (ruling == flat)))  # = arena_bot.city_grid_mask on explored tiles
    ci = np.flatnonzero(city_mask)
    if len(ci) == 0:
        return {"planes": planes, "scalars": scalars, "legal": out}
    ui = np.flatnonzero(explored & (tiles[ix["unit_kind"]] > 0))
    unit_owner = tiles[ix["unit_owner"], ui].tolist()
    unit_home = tiles[ix["unit_home"], ui].tolist()
    units = [(int(t) % size, int(t) // size, o, h) for t, o, h in zip(ui.tolist(), unit_owner, unit_home) if o > 0]
    homed: dict[int, int] = {}
    for _, _, o, h in units:
        if o == me and h >= 0:
            homed[h] = homed.get(h, 0) + 1
    occupant = {(x, y): o for x, y, o, _ in units}

    can_train, reward = set(), set()
    for a in legal:
        t = a["type"]
        if t == "SPAWN":
            can_train.add((a["city_x"], a["city_y"]))
        elif t == "LEVEL_UP":
            reward.add((a["city_x"], a["city_y"]))

    # --- per explored city, in Python (a handful of cities) ---------------------------------------------------
    cols = []          # per city: values of PLANES[0:20]
    cxs, cys = [], []
    tgt, src, acting = {}, {}, {}
    own_cap_pts, enemy_cap_pts, enemy_pts, held_pts = [], [], [], []
    s = dict(n_own=0, n_enemy=0, lvl_own=0.0, lvl_enemy=0.0, cap_lvl_own=0.0, cap_lvl_enemy=0.0, cap_known=0.0,
             cap_held=0.0, cap_lost=0.0, cap_taken=0.0, occ=0, threatened=0, occ_enemy=0, wall_own=0,
             wall_enemy=0, near=0, noncap=0, noncap_conn=0, income=0.0, free=0.0, enemy_capacity=0.0)
    city_vals = tiles[city_rows][:, ci].T.tolist()
    for t, (owner, cap_of, lvl_raw, wall, prog, conn, parks, sup) in zip(ci.tolist(), city_vals):
        x, y = t % size, t // size
        own = owner == me
        level = float(max(1, lvl_raw))
        lv = min(2.0, level / LEVEL_SCALE)
        capacity = level + 1.0
        wall = wall == 1
        is_own_cap = cap_of == me
        is_enemy_cap = cap_of > 0 and not is_own_cap
        occ = occupant.get((x, y), 0)
        occ_enemy = occ > 0 and occ != me
        occ_us = occ == me
        adj_enemy = adj_own = 0
        for ux, uy, uo, _ in units:
            if max(abs(ux - x), abs(uy - y)) == 1:
                if uo == me:
                    adj_own += 1
                else:
                    adj_enemy += 1
        if is_own_cap:
            own_cap_pts.append((x, y))
        if is_enemy_cap:
            enemy_cap_pts.append((x, y))
            s["cap_known"] = 1.0
            s["cap_lvl_enemy"] = max(s["cap_lvl_enemy"], level / LEVEL_SCALE)
        if own:
            frac = max(-1.0, min(1.0, prog / capacity))
            near = capacity - prog == 1
            connected = conn > 0
            units_frac = min(2.0, homed.get(t, 0) / capacity)
            adj = min(2.0, adj_enemy / COUNT_SCALE)
            cols.append((1, 0, is_own_cap, is_enemy_cap, lv, 0, wall, 0, frac, near, connected,
                         min(1.0, max(0, parks) / COUNT_SCALE), min(2.0, max(0, sup) / COUNT_SCALE), occ_enemy, 0,
                         adj, 0, units_frac, (x, y) in can_train, (x, y) in reward))
            tgt[(x, y)] = (1.0, 0.0, float(is_own_cap), float(is_enemy_cap), lv, float(wall), float(occ_enemy))
            src[(x, y)] = (1.0, 0.0)
            acting[(x, y)] = (lv, float(is_own_cap), frac, float(occ_enemy), adj, units_frac)
            s["n_own"] += 1
            s["lvl_own"] += level
            s["occ"] += occ_enemy
            s["threatened"] += occ_enemy or adj_enemy > 0
            s["wall_own"] += wall
            s["near"] += near
            if is_own_cap:
                held_pts.append((x, y))
                s["cap_held"] = 1.0
                s["cap_lvl_own"] = max(s["cap_lvl_own"], level / LEVEL_SCALE)
            else:
                s["noncap"] += 1
                s["noncap_conn"] += connected
            if is_enemy_cap:
                s["cap_taken"] = 1.0
            if not occ_enemy:
                s["income"] += level + is_own_cap
            s["free"] += max(0.0, capacity - homed.get(t, 0))
        else:
            enemy_pts.append((x, y))
            cols.append((0, 1, is_own_cap, is_enemy_cap, 0, lv, 0, wall, 0, 0, 0,
                         -min(1.0, max(0, parks) / COUNT_SCALE), 0, 0, occ_us,
                         0, min(2.0, adj_own / COUNT_SCALE), 0, 0, 0))
            tgt[(x, y)] = (0.0, 1.0, float(is_own_cap), float(is_enemy_cap), lv, float(wall), float(occ_us))
            src[(x, y)] = (0.0, 1.0)
            s["n_enemy"] += 1
            s["lvl_enemy"] += level
            s["occ_enemy"] += occ_us
            s["wall_enemy"] += wall
            s["enemy_capacity"] += capacity
            if is_own_cap:
                s["cap_lost"] = 1.0
        cxs.append(x)
        cys.append(y)
    planes[:20, cxs, cys] = np.asarray(cols, dtype=np.float32).T

    d_own_cap = _cheb_min(xs, ys, own_cap_pts)
    d_enemy_cap = _cheb_min(xs, ys, enemy_cap_pts)
    d_enemy_city = _cheb_min(xs, ys, enemy_pts)
    for k, d in ((20, d_own_cap), (21, d_enemy_cap), (22, d_enemy_city)):
        if d is not None:
            planes[k] = (1.0 - d / span).reshape(size, size).T  # flat [y][x] -> [x][y]

    capitals_d = enemy_city_d = 0.0
    if d_enemy_cap is not None and own_cap_pts:
        capitals_d = min(int(d_enemy_cap[y * size + x]) for x, y in own_cap_pts) / span
    if d_enemy_city is not None and held_pts:
        enemy_city_d = min(int(d_enemy_city[y * size + x]) for x, y in held_pts) / span
    vals = (s["n_own"] / CITY_COUNT_SCALE, s["n_enemy"] / CITY_COUNT_SCALE, s["lvl_own"] / LEVEL_SUM_SCALE,
            s["lvl_enemy"] / LEVEL_SUM_SCALE, s["cap_lvl_own"], s["cap_lvl_enemy"], s["cap_known"], s["cap_held"],
            s["cap_lost"], s["cap_taken"], s["occ"] / COUNT_SCALE, s["threatened"] / COUNT_SCALE,
            s["occ_enemy"] / COUNT_SCALE, s["wall_own"] / COUNT_SCALE, s["wall_enemy"] / COUNT_SCALE,
            s["near"] / COUNT_SCALE, s["noncap_conn"] / s["noncap"] if s["noncap"] else 0.0, capitals_d,
            enemy_city_d, s["income"] / INCOME_SCALE, s["free"] / CAPACITY_SCALE,
            s["enemy_capacity"] / CAPACITY_SCALE)
    scalars[:] = [min(2.0, max(-2.0, float(v))) for v in vals]

    # --- legal actions (a dict lookup per action: most actions touch no city) ---------------------------------
    de = d_enemy_city.tolist() if d_enemy_city is not None else None
    for i, a in enumerate(legal):
        tx, ty = a.get("target_x", -1), a.get("target_y", -1)  # every action with dst_x/y has target_x/y too
        v = tgt.get((tx, ty))
        if v is not None:
            out[i, 0:7] = v
        if "unit_id" in a:
            sx, sy = a["src_x"], a["src_y"]
            v = src.get((sx, sy))
            if v is not None:
                out[i, 7:9] = v
            if de is not None and a["type"] == "MOVE":
                out[i, 15] = max(-1.0, min(1.0, (de[sy * size + sx] - de[ty * size + tx]) / 2.0))
        elif "city_x" in a:
            v = acting.get((a["city_x"], a["city_y"]))
            if v is not None:
                out[i, 9:15] = v
    return {"planes": planes, "scalars": scalars, "legal": out}
