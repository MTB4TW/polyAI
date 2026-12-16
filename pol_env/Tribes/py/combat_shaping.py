"""Opt-in combat reward terms computed from the engine's true state (`PythonEnv.combatStateJson`).

All functions are pure: they take parsed state dicts and return numbers, so they can be unit-tested without
the JVM. A state dict has "size", "tick", "tribes" {id: {cities, score, kills}}, "units" [{id, tribe, type,
x, y, hp, maxHp, mov, range, cost}], "cities" [{id, tribe, x, y, capital, level, population, populationNeed}],
"tileCity" [x][y] -> city id or -1, and "road" [x][y] -> bool. None of this is part of the observation.

Distances are Chebyshev (king moves). Movement reach ignores terrain, roads and blocking units: it is a
cheap stand-in for the engine's pathfinder, used only for shaping.
"""
from __future__ import annotations


def cheb(ax, ay, bx, by):
    return max(abs(int(ax) - int(bx)), abs(int(ay) - int(by)))


def own_units(state, me):
    return [u for u in state.get("units", []) if int(u["tribe"]) == int(me)]


def enemy_units(state, me):
    return [u for u in state.get("units", []) if int(u["tribe"]) != int(me)]


def enemy_cities(state, me):
    return [c for c in state.get("cities", []) if int(c["tribe"]) != int(me)]


def enemy_capitals(state, me):
    return [c for c in enemy_cities(state, me) if c.get("capital")]


def proximity(d, size):
    """1 on the tile, falling linearly to 0 at the far side of the board."""
    return max(0.0, 1.0 - float(d) / max(1.0, float(size) - 1.0))


def totals(state, me):
    """Per-tribe totals used by the potential: cities, score, kills (engine) and units, unit value, giants,
    territory tiles and roads in territory (derived here)."""
    out = {}
    city_owner = {int(c["id"]): int(c["tribe"]) for c in state.get("cities", [])}
    for tid, t in (state.get("tribes") or {}).items():
        out[str(tid)] = {"numCities": int(t["cities"]), "score": int(t["score"]), "nKills": int(t["kills"]),
                         "units": 0, "unitValue": 0, "giants": 0, "riders": 0, "tiles": 0, "roads": 0}
    for u in state.get("units", []):
        t = out.get(str(int(u["tribe"])))
        if t is None:
            continue
        t["units"] += 1
        t["unitValue"] += int(u.get("cost", 0))
        t["giants"] += int(u.get("type") == "SUPERUNIT")
        t["riders"] += int(u.get("type") == "RIDER")
    tile_city, road = state.get("tileCity") or [], state.get("road") or []
    for x, column in enumerate(tile_city):
        for y, cid in enumerate(column):
            owner = city_owner.get(int(cid))
            if owner is None or str(owner) not in out:
                continue
            out[str(owner)]["tiles"] += 1
            if road and road[x][y]:
                out[str(owner)]["roads"] += 1
    return out


# --- potential terms (part of phi, so they telescope) ---------------------------------------------------

def capital_proximity(state, me, targets=None):
    """Sum over our units of proximity to the nearest enemy capital: grows with closeness and unit count.
    `targets` fixes the capital tiles (the env passes the enemy capitals at reset, so taking the capital does
    not make the term drop)."""
    caps = targets if targets is not None else [(c["x"], c["y"]) for c in enemy_capitals(state, me)]
    if not caps:
        return 0.0
    size = state.get("size", 11)
    return sum(proximity(min(cheb(u["x"], u["y"], cx, cy) for cx, cy in caps), size)
               for u in own_units(state, me))


def zone_of_control(state, me, radius=1):
    """Number of tiles in or within `radius` of enemy city territory that at least one of our units can reach
    this turn (Chebyshev distance <= its movement)."""
    size = int(state.get("size", 11))
    enemy_ids = {int(c["id"]) for c in enemy_cities(state, me)}
    tile_city = state.get("tileCity") or []
    if not enemy_ids or not tile_city:
        return 0.0
    near_enemy = set()
    for x in range(size):
        for y in range(size):
            if int(tile_city[x][y]) in enemy_ids:
                for dx in range(-radius, radius + 1):
                    for dy in range(-radius, radius + 1):
                        if 0 <= x + dx < size and 0 <= y + dy < size:
                            near_enemy.add((x + dx, y + dy))
    reach = set()
    for u in own_units(state, me):
        m = max(1, int(u.get("mov", 1)))
        for dx in range(-m, m + 1):
            for dy in range(-m, m + 1):
                reach.add((int(u["x"]) + dx, int(u["y"]) + dy))
    return float(len(near_enemy & reach))


# --- event terms ------------------------------------------------------------------------------------------

def _region_tiles(state, x, y, radius=2):
    """Tiles of the city/village territory containing (x, y), or a (2*radius+1)^2 window if unclaimed."""
    tile_city = state.get("tileCity") or []
    size = int(state.get("size", 11))
    cid = int(tile_city[x][y]) if tile_city else -1
    if cid >= 0:
        return {(i, j) for i in range(size) for j in range(size) if int(tile_city[i][j]) == cid}
    return {(i, j) for i in range(max(0, x - radius), min(size, x + radius + 1))
            for j in range(max(0, y - radius), min(size, y + radius + 1))}


def regional_superiority(state, me, x, y):
    """+1 if, in the region around (x, y), we have more units or more total unit value than the enemy."""
    region = _region_tiles(state, int(x), int(y))
    ours = [u for u in own_units(state, me) if (int(u["x"]), int(u["y"])) in region]
    theirs = [u for u in enemy_units(state, me) if (int(u["x"]), int(u["y"])) in region]
    more = len(ours) > len(theirs) or sum(u["cost"] for u in ours) > sum(u["cost"] for u in theirs)
    return 1.0 if more else 0.0


def _nearest(units, x, y):
    return min((cheb(x, y, u["x"], u["y"]) for u in units), default=None)


def end_turn_roles(state, me):
    """Positional role score for our units at the end of our turn (sum over units):
    warriors: mean proximity to the nearest enemy unit and nearest enemy city;
    riders: +1 at distance 3-4 from the nearest enemy unit;
    catapults: +1 at distance 3 from the nearest enemy unit, -1 if closer."""
    size = state.get("size", 11)
    foes, foe_cities = enemy_units(state, me), enemy_cities(state, me)
    score = 0.0
    for u in own_units(state, me):
        d_unit = _nearest(foes, u["x"], u["y"])
        if u["type"] == "WARRIOR":
            d_city = min((cheb(u["x"], u["y"], c["x"], c["y"]) for c in foe_cities), default=None)
            parts = [proximity(d, size) for d in (d_unit, d_city) if d is not None]
            score += sum(parts) / len(parts) if parts else 0.0
        elif u["type"] == "RIDER" and d_unit is not None:
            score += 1.0 if d_unit in (3, 4) else 0.0
        elif u["type"] == "CATAPULT" and d_unit is not None:
            score += 1.0 if d_unit == 3 else (-1.0 if d_unit < 3 else 0.0)
    return score


def action_roles(state, me, action):
    """Role score for one of our actions, judged on the state before it:
    archer attack from within the target's range (it can retaliate): -2;
    attacking a rider or archer: +1;
    moving onto a road tile: +0.5."""
    a_type = action.get("type")
    units = {int(u["id"]): u for u in state.get("units", [])}
    if a_type == "ATTACK":
        att, tgt = units.get(int(action.get("unit_id", -1))), units.get(int(action.get("target_unit_id", -1)))
        if att is None or tgt is None:
            return 0.0
        score = 0.0
        if att["type"] == "ARCHER" and cheb(att["x"], att["y"], tgt["x"], tgt["y"]) <= int(tgt.get("range", 1)):
            score -= 2.0
        if tgt["type"] in ("RIDER", "ARCHER"):
            score += 1.0
        return score
    if a_type == "MOVE" and action.get("dst_x") is not None:
        road = state.get("road") or []
        x, y = int(action["dst_x"]), int(action["dst_y"])
        return 0.5 if road and road[x][y] else 0.0
    return 0.0


def attacker_type(state, action):
    """Unit type of the attacker of an ATTACK action, judged on the state before it (None if unknown)."""
    units = {int(u["id"]): u for u in state.get("units", [])}
    att = units.get(int(action.get("unit_id", -1)))
    return None if att is None else str(att["type"])


def hp_lost(prev, cur):
    """HP lost per tribe between two states: drops for surviving units plus all HP of units that vanished
    (killed, or converted to the other side). Healing and new units are not counted."""
    now = {int(u["id"]): u for u in cur.get("units", [])}
    lost = {}
    for u in prev.get("units", []):
        tid = int(u["tribe"])
        v = now.get(int(u["id"]))
        drop = int(u["hp"]) if v is None or int(v["tribe"]) != tid else max(0, int(u["hp"]) - int(v["hp"]))
        lost[tid] = lost.get(tid, 0) + drop
    return lost


def hanging_population(turn_start, end_of_turn, me):
    """Population our cities gained this turn without levelling up (partial upgrades left hanging)."""
    start = {int(c["id"]): c for c in turn_start.get("cities", []) if int(c["tribe"]) == int(me)}
    added = 0
    for c in end_of_turn.get("cities", []):
        s = start.get(int(c["id"]))
        if int(c["tribe"]) != int(me) or s is None or int(c["level"]) != int(s["level"]):
            continue
        added += max(0, int(c["population"]) - int(s["population"]))
    return float(added)


# --- capital terms ---------------------------------------------------------------------------------------

def units_on_enemy_capital(state, me):
    """Our units standing on an enemy-owned capital tile (a capture needs a unit there at the start of our turn)."""
    caps = {(int(c["x"]), int(c["y"])) for c in enemy_capitals(state, me)}
    return float(sum(1 for u in own_units(state, me) if (int(u["x"]), int(u["y"])) in caps))


def kills_in_enemy_capital_region(prev, cur, me):
    """Enemy units that vanished (killed or converted) this step while inside an enemy capital's territory."""
    cap_ids = {int(c["id"]) for c in enemy_capitals(prev, me)}
    tile_city = prev.get("tileCity") or []
    alive = {int(u["id"]) for u in cur.get("units", []) if int(u["tribe"]) != int(me)}
    count = 0
    for u in enemy_units(prev, me):
        if int(u["id"]) not in alive and tile_city and int(tile_city[int(u["x"])][int(u["y"])]) in cap_ids:
            count += 1
    return float(count)


UNIT_TYPES = ("WARRIOR", "RIDER", "DEFENDER", "SWORDMAN", "ARCHER", "CATAPULT", "KNIGHT", "MIND_BENDER",
              "BOAT", "SHIP", "BATTLESHIP", "SUPERUNIT")


def unit_type_counts(state, me):
    """{type: (ours, theirs)} for every unit type."""
    out = {t: [0, 0] for t in UNIT_TYPES}
    for u in state.get("units", []):
        t = out.setdefault(str(u["type"]), [0, 0])
        t[0 if int(u["tribe"]) == int(me) else 1] += 1
    return out


# --- technology terms -------------------------------------------------------------------------------------

TECH_TIER = {t: 1 for t in ("CLIMBING", "FISHING", "HUNTING", "ORGANIZATION", "RIDING")}
TECH_TIER.update({t: 2 for t in ("ARCHERY", "FARMING", "FORESTRY", "FREE_SPIRIT", "MEDITATION", "MINING", "ROADS",
                                 "SAILING", "SHIELDS", "WHALING")})
TECH_TIER.update({t: 3 for t in ("AQUATISM", "CHIVALRY", "CONSTRUCTION", "MATHEMATICS", "NAVIGATION", "SMITHERY",
                                 "SPIRITUALISM", "TRADE", "PHILOSOPHY", "DIPLOMACY")})

# Engine TECHNOLOGY enum order (the observation's `technology.researched` list uses it).
TECH_ORDER = ("CLIMBING", "FISHING", "HUNTING", "ORGANIZATION", "RIDING", "ARCHERY", "FARMING", "FORESTRY",
              "FREE_SPIRIT", "MEDITATION", "MINING", "ROADS", "SAILING", "SHIELDS", "WHALING", "AQUATISM",
              "CHIVALRY", "CONSTRUCTION", "MATHEMATICS", "NAVIGATION", "SMITHERY", "SPIRITUALISM", "TRADE",
              "PHILOSOPHY")

# Population a tech unlocks per tile (engine constants): resource id or terrain id on the board.
RESOURCE_FISH, RESOURCE_FRUIT, RESOURCE_ANIMAL, RESOURCE_ORE, RESOURCE_CROPS = 0, 1, 2, 5, 6
TERRAIN_FOREST = 6
POP_TECHS = {
    "ORGANIZATION": ("resource", RESOURCE_FRUIT, 1),   # gather fruit
    "HUNTING": ("resource", RESOURCE_ANIMAL, 1),       # hunt animals
    "FISHING": ("resource", RESOURCE_FISH, 1),         # fish
    "FARMING": ("resource", RESOURCE_CROPS, 2),        # farm on crops
    "MINING": ("resource", RESOURCE_ORE, 2),           # mine on ore
    "FORESTRY": ("terrain", TERRAIN_FOREST, 1),        # lumber hut on forest
}

# Actions that count as using a tech (type, subtype); techs not listed (e.g. CLIMBING) are never "unused".
TECH_USES = {
    "ORGANIZATION": {("RESOURCE_GATHERING", "FRUIT")}, "HUNTING": {("RESOURCE_GATHERING", "ANIMAL")},
    "FISHING": {("RESOURCE_GATHERING", "FISH")}, "WHALING": {("RESOURCE_GATHERING", "WHALES")},
    "FARMING": {("BUILD", "FARM")}, "MINING": {("BUILD", "MINE")},
    "FORESTRY": {("BUILD", "LUMBER_HUT"), ("CLEAR_FOREST", None)},
    "RIDING": {("SPAWN", "RIDER")}, "ARCHERY": {("SPAWN", "ARCHER")}, "SHIELDS": {("SPAWN", "DEFENDER")},
    "SMITHERY": {("SPAWN", "SWORDMAN"), ("BUILD", "FORGE")}, "CHIVALRY": {("SPAWN", "KNIGHT")},
    "MATHEMATICS": {("SPAWN", "CATAPULT"), ("BUILD", "SAWMILL")}, "PHILOSOPHY": {("SPAWN", "MIND_BENDER")},
    "CONSTRUCTION": {("BUILD", "WINDMILL")}, "SAILING": {("BUILD", "PORT")}, "ROADS": {("BUILD_ROAD", None)},
    "TRADE": {("BUILD", "CUSTOMS_HOUSE")}, "FREE_SPIRIT": {("BUILD", "TEMPLE")},
    "MEDITATION": {("BUILD", "MOUNTAIN_TEMPLE")}, "AQUATISM": {("BUILD", "WATER_TEMPLE")},
    "SPIRITUALISM": {("BUILD", "FOREST_TEMPLE"), ("GROW_FOREST", None)},
}


def action_signature(action):
    """(type, subtype) of an action, matching TECH_USES."""
    a_type = action.get("type")
    sub = action.get("resource_type") or action.get("building_type") or action.get("unit_type")
    return a_type, (str(sub) if sub not in (None, "") else None)


def tech_used_by(tech, signatures):
    uses = TECH_USES.get(tech)
    if not uses:
        return True
    return any((t, s) in uses or (t, None) in uses for t, s in signatures)


def pop_unlocked(tech, state, board, me):
    """Population the tech would unlock on unused tiles inside our existing borders (0 for non-pop techs)."""
    spec = POP_TECHS.get(tech)
    if spec is None or not board:
        return 0.0
    kind, value, pop = spec
    ours = {int(c["id"]) for c in state.get("cities", []) if int(c["tribe"]) == int(me)}
    grid = board.get("resource") if kind == "resource" else board.get("terrain")
    building = board.get("building")
    tile_city = state.get("tileCity") or []
    count = 0
    for x, column in enumerate(tile_city):
        for y, cid in enumerate(column):
            if int(cid) in ours and grid[x][y] == value and (building is None or building[x][y] == -1):
                count += 1
    return float(count * pop)


def pop_tech_margin(chosen, alternatives, state, board, me):
    """For a population tech: its unlocked population minus the best other population tech on offer
    (positive if it is the best choice). Non-population techs score 0, so combat techs are not penalised."""
    if chosen not in POP_TECHS:
        return 0.0
    others = [pop_unlocked(t, state, board, me) for t in set(alternatives) if t in POP_TECHS and t != chosen]
    return pop_unlocked(chosen, state, board, me) - (max(others) if others else 0.0)


# --- coaching terms (CHANGELOG 120): exposed units, Organization timing, wasted harvests, city levels ------------

# Public Polytopia unit attack and defence (the in-game unit cards) by our unit name. Used only to judge, for the
# reward, whether visible enemies could kill a unit next turn; units not listed count as warriors.
UNIT_COMBAT = {"WARRIOR": (2.0, 2.0), "RIDER": (2.0, 1.0), "DEFENDER": (1.0, 3.0), "SWORDMAN": (3.0, 3.0),
               "ARCHER": (2.0, 1.0), "CATAPULT": (4.0, 0.0), "KNIGHT": (3.5, 1.0), "MIND_BENDER": (0.0, 1.0),
               "SUPERUNIT": (5.0, 4.0), "CLOAK": (0.0, 0.5), "DAGGER": (2.0, 2.0)}
CITY_DEFENCE_BONUS, CITY_WALL_DEFENCE_BONUS = 1.5, 4.0


def attack_damage(attacker, defender, defender_hp=None, defence_bonus=1.0):
    """Damage `attacker` deals to `defender` (unit dicts) with the game's formula:
    a = attack * hp/maxHp, d = defence * hp/maxHp * bonus, damage = round(a / (a + d) * attack * 4.5)."""
    att, _ = UNIT_COMBAT.get(str(attacker.get("type")), UNIT_COMBAT["WARRIOR"])
    _, dfn = UNIT_COMBAT.get(str(defender.get("type")), UNIT_COMBAT["WARRIOR"])
    if att <= 0:
        return 0
    hp_d = float(defender["hp"] if defender_hp is None else defender_hp)
    a = att * float(attacker["hp"]) / max(1.0, float(attacker.get("maxHp") or attacker["hp"] or 1))
    d = dfn * hp_d / max(1.0, float(defender.get("maxHp") or defender["hp"] or 1)) * float(defence_bonus)
    if a <= 0:
        return 0
    return int(a / (a + d) * att * 4.5 + 0.5)


def defence_bonus_at(state, me, x, y):
    """Defence multiplier of a unit of ours on (x, y): 1.5 in one of our cities (4 with a wall), else 1. Terrain
    bonuses (forest, mountain, water with their techs) are left out, so exposure is judged on the safe side."""
    for c in state.get("cities", []):
        if int(c["tribe"]) == int(me) and int(c["x"]) == int(x) and int(c["y"]) == int(y):
            return CITY_WALL_DEFENCE_BONUS if c.get("wall") else CITY_DEFENCE_BONUS
    return 1.0


def threat_reach(unit):
    """Chebyshev distance from which a unit can attack next turn: its movement plus its range (terrain, roads and
    blocking units ignored)."""
    return max(1, int(unit.get("mov", 1))) + max(1, int(unit.get("range", 1)))


def killable_next_turn(state, me, target, visible_tiles=None):
    """True if the enemy units in `state` (only those on `visible_tiles` when given) that can reach `target` next
    turn could kill it, attacking one after another, strongest first (no retaliation, splash or healing)."""
    attackers = [u for u in enemy_units(state, me)
                 if (visible_tiles is None or (int(u["x"]), int(u["y"])) in visible_tiles)
                 and cheb(u["x"], u["y"], target["x"], target["y"]) <= threat_reach(u)]
    if not attackers:
        return False
    bonus = defence_bonus_at(state, me, target["x"], target["y"])
    hp = float(target["hp"])
    pending = list(attackers)
    while pending and hp > 0:
        best = max(pending, key=lambda u: attack_damage(u, target, hp, bonus))
        dmg = attack_damage(best, target, hp, bonus)
        if dmg <= 0:
            break
        hp -= dmg
        pending.remove(best)
    return hp <= 0


def visible_enemy_tiles(obs, me=0):
    """Tiles of the enemy units in a fog-limited observation (`obs["unit"]`), or None if it lists no units at all
    (then every enemy in the true state counts as visible)."""
    units = (obs or {}).get("unit")
    if not isinstance(units, dict):
        return None
    return {(int(u["x"]), int(u["y"])) for u in units.values()
            if isinstance(u, dict) and int(u.get("tribeId", me)) != int(me)}


def exposed_units(state, me, visible_tiles=None):
    """Our units that visible enemy units could kill next turn."""
    return [u for u in own_units(state, me) if killable_next_turn(state, me, u, visible_tiles)]


def exposed_cost(state, me, visible_tiles=None):
    """Total unit cost (stars) of our units that visible enemies could kill next turn (rider 3, giant 10, ...)."""
    return float(sum(int(u.get("cost", 0)) for u in exposed_units(state, me, visible_tiles)))


def lost_cost(units, later_state, me):
    """Total cost of the given units of ours (by id) that are gone (killed or converted) in `later_state`."""
    alive = {int(u["id"]) for u in own_units(later_state, me)}
    return float(sum(int(u.get("cost", 0)) for u in units if int(u["id"]) not in alive))


# Population an action adds to the city that rules the tile: harvests (+1) and the population buildings.
POP_GATHER = {"FRUIT": 1, "ANIMAL": 1, "FISH": 1}
POP_BUILD = {"FARM": 2, "MINE": 2, "LUMBER_HUT": 1}


def pop_gain(action):
    """Population an action adds to its city (0 if it is not a harvest or population building)."""
    a_type = action.get("type")
    if a_type == "RESOURCE_GATHERING":
        return POP_GATHER.get(str(action.get("resource_type")), 0)
    if a_type == "BUILD":
        return POP_BUILD.get(str(action.get("building_type")), 0)
    return 0


def action_city(state, action):
    """The city (dict in `state`) an action names, by id, else by its city_x/city_y tile."""
    cid = action.get("city_id")
    cities = state.get("cities", [])
    if cid is not None:
        for c in cities:
            if int(c["id"]) == int(cid):
                return c
    cx, cy = action.get("city_x"), action.get("city_y")
    if cx is not None and cy is not None:
        for c in cities:
            if int(c["x"]) == int(cx) and int(c["y"]) == int(cy):
                return c
    return None


def completes_level(city, gain):
    """True if adding `gain` population levels the city up: progress + gain >= need. Progress is the city's
    `progress` (polybots-engine's city_progress) or else its `population`; need is `populationNeed` (level + 1)."""
    if city is None or gain <= 0:
        return False
    progress = int(city.get("progress", city.get("population", 0)))
    need = int(city.get("populationNeed") or int(city.get("level", 1)) + 1)
    return progress + int(gain) >= need


def wasted_harvest(state, action, legal_actions, stars, me=0):
    """1 if `action` adds population that does not level its city up, while a legal population action elsewhere
    would have levelled its own city and this action's cost leaves too few stars for it; else 0."""
    gain = pop_gain(action)
    if gain <= 0:
        return 0.0
    city = action_city(state, action)
    if city is None or int(city["tribe"]) != int(me) or completes_level(city, gain):
        return 0.0
    stars = float(stars)
    left = stars - float(action.get("star_cost", 0) or 0)
    here = (action.get("target_x"), action.get("target_y"))
    for alt in legal_actions or []:
        g = pop_gain(alt)
        if g <= 0 or (alt.get("target_x"), alt.get("target_y")) == here:
            continue
        cost = float(alt.get("star_cost", 0) or 0)
        if not (cost <= stars and cost > left):
            continue
        other = action_city(state, alt)
        if other is not None and int(other["tribe"]) == int(me) and completes_level(other, g):
            return 1.0
    return 0.0


def city_levels(state, me):
    """Sum of the levels of `me`'s cities."""
    return float(sum(int(c.get("level", 1)) for c in state.get("cities", []) if int(c["tribe"]) == int(me)))
