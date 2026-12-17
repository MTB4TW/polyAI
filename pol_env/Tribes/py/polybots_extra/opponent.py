"""Opponent group: our seat, the opponent's tribe and score once met, inferred enemy techs, own tech count, relation.

Everything comes from the mover's own view (`ctx.turn`): the players table (`seat, tribe, relation, score`; the
engine lists the other tribe only once the two have met), tiles masked by `explored` (Polytopia's fog is the
unexplored tiles), and our own tech list.

Inferred enemy techs are sticky (kept in ctx.memory["opponent"]) and come from public game knowledge:
- the tribe's starting tech (once the tribe is listed);
- enemy unit kinds seen (rider -> riding, knight -> chivalry, defender -> shields/strategy, catapult -> mathematics,
  archer -> archery, mind bender -> philosophy, swordsman -> smithery, cloak/dagger -> diplomacy, raft -> fishing,
  scout ship -> sailing, rammer -> ramming, bomber -> navigation), including passengers carried on boats;
- enemy units standing on mountains (climbing), water (fishing) or ocean (sailing);
- improvements on enemy-owned explored tiles (farm, windmill, port, lumber hut, sawmill, temples, mine, forge,
  market, the Meditation monument, bridge) and roads on enemy-owned tiles other than cities;
- each inferred tech implies its tree ancestors (riding -> free spirit -> chivalry, ...), but not past the tribe's
  starting tech, whose path to the root is cut (the engine offers a tech once a child is held: Ai-Mo starts with
  philosophy and may research meditation without climbing). The four special tribes use their own trees
  (TRIBE_PARENT_OVERRIDE), Aquarion's roads are its tech 48, and techs a tribe's tree lacks are never named
  (TRIBE_LACKS: e.g. Aquarion units swim without fishing).
The tables were checked against the engine: the same rules applied to our own side agree with our researched techs
(tools/tests/test_polybots_extra_opponent.py). Improvements on tiles that were ever ours (memory) are not credited
to the enemy (we may have built them before it captured the city), nor roads first seen while the tile was not
the enemy's (roads can be built on neutral tiles). Known noise: a unit converted by a mind bender,
or an improvement on a captured tile we never saw as ours, can credit the enemy with a tech it lacks.

Scales: scores log1p(score) / log1p(SCORE_SCALE); counts / TECH_SCALE; ages / AGE_SCALE turns; all clipped at 2.
"""

from __future__ import annotations

import math

import numpy as np

from tools import arena_bot as ab

SCORE_SCALE = 10000.0
SCORE_LEAD_SCALE = 1000.0
TECH_SCALE = 24.0
AGE_SCALE = 30.0

# Arena tribe ids 2..17 (Ai-Mo, Aquarion, Bardur, Elyrion, Hoodrick, Imperius, Kickoo, Luxidoor, Oumaji, Quetzali,
# Vengir, Xin-xi, Yadakk, Zebasi, Polaris, Cymanti).
TRIBE_IDS = tuple(range(2, 18))
TRIBE_NAMES = ("ai_mo", "aquarion", "bardur", "elyrion", "hoodrick", "imperius", "kickoo", "luxidoor", "oumaji",
               "quetzali", "vengir", "xin_xi", "yadakk", "zebasi", "polaris", "cymanti")

# Arena tech ids.
T_RIDING, T_FREE_SPIRIT, T_CHIVALRY, T_ROADS, T_TRADE, T_ORGANIZATION, T_SHIELDS, T_FARMING = 1, 2, 3, 4, 5, 6, 7, 8
T_CONSTRUCTION, T_FISHING, T_AQUATISM, T_SAILING, T_NAVIGATION, T_HUNTING, T_FORESTRY = 9, 10, 12, 13, 14, 15, 16
T_MATHEMATICS, T_ARCHERY, T_SPIRITUALISM, T_CLIMBING, T_MEDITATION, T_PHILOSOPHY = 17, 18, 19, 20, 21, 22
T_MINING, T_SMITHERY, T_DIPLOMACY, T_RAMMING = 23, 24, 38, 44

# Tech tree parents (a Research move is legal only once its parent is researched; checked in random games).
TECH_PARENT = {T_FREE_SPIRIT: T_RIDING, T_CHIVALRY: T_FREE_SPIRIT, T_ROADS: T_RIDING, T_TRADE: T_ROADS,
               T_SHIELDS: T_ORGANIZATION, T_FARMING: T_ORGANIZATION, T_CONSTRUCTION: T_FARMING,
               T_DIPLOMACY: T_SHIELDS, T_RAMMING: T_FISHING, T_AQUATISM: T_RAMMING, T_SAILING: T_FISHING,
               T_NAVIGATION: T_SAILING, T_FORESTRY: T_HUNTING, T_MATHEMATICS: T_FORESTRY, T_ARCHERY: T_HUNTING,
               T_SPIRITUALISM: T_ARCHERY, T_MEDITATION: T_CLIMBING, T_PHILOSOPHY: T_MEDITATION,
               T_MINING: T_CLIMBING, T_SMITHERY: T_MINING}

# Tribe -> starting tech (arena id; 0 none; the special tribes' own techs are outside our order and ignored).
TRIBE_START_TECH = {2: T_PHILOSOPHY, 3: 45, 4: T_HUNTING, 5: 28, 6: T_ARCHERY, 7: T_ORGANIZATION, 8: T_FISHING,
                    9: 0, 10: T_RIDING, 11: T_SHIELDS, 12: T_SMITHERY, 13: T_CLIMBING, 14: T_ROADS, 15: T_FARMING,
                    16: 30, 17: T_FARMING}

# Unit kind -> tech it needs (naval kinds: 41 bomber, 42 scout ship, 43 raft, 44 rammer, 45 juggernaut).
UNIT_TECH = {3: T_RIDING, 4: T_CHIVALRY, 5: T_SHIELDS, 8: T_MATHEMATICS, 9: T_ARCHERY, 10: T_PHILOSOPHY,
             11: T_SMITHERY, 37: T_DIPLOMACY, 38: T_DIPLOMACY, 41: T_NAVIGATION, 42: T_SAILING, 43: T_FISHING,
             44: T_RAMMING, 45: T_FISHING}
# Terrain a unit stands on -> tech it needs: 1 water (embarked), 2 ocean, 4 mountain.
TERRAIN_TECH = {1: T_FISHING, 2: T_SAILING, 4: T_CLIMBING}
# Improvement -> tech that builds it (23 is the Meditation monument, 48 bridge, 50 market).
IMPROVEMENT_TECH = {5: T_FARMING, 6: T_CONSTRUCTION, 8: T_FISHING, 12: T_FORESTRY, 13: T_MATHEMATICS,
                    17: T_FREE_SPIRIT, 18: T_SPIRITUALISM, 19: T_AQUATISM, 20: T_MEDITATION, 21: T_MINING,
                    22: T_SMITHERY, 23: T_MEDITATION, 48: T_ROADS, 50: T_TRADE}

# The 24 techs of our order (DIPLOMACY left out) as arena ids (WHALING has none: -1, always 0).
_OURS_TO_ARENA = {v: k for k, v in ab.TECH_TO_OURS.items()}
assert ab.OUR_TECH_ORDER[-1] == "DIPLOMACY"
ENEMY_TECH_ORDER = tuple(ab.OUR_TECH_ORDER[:-1])
_ENEMY_TECH_ARENA = tuple(_OURS_TO_ARENA.get(n, -1) for n in ENEMY_TECH_ORDER)

PLANES = ()
SCALARS = (("seat_first", "seat_second", "met", "opponent_listed", "contact_age")
           + tuple(f"own_tribe_{n}" for n in TRIBE_NAMES)
           + tuple(f"enemy_tribe_{n}" for n in TRIBE_NAMES)
           + ("own_score_log", "enemy_score_log", "score_diff_log", "score_lead", "own_tech_count",
              "enemy_tech_count")
           + tuple(f"enemy_tech_{n.lower()}" for n in ENEMY_TECH_ORDER)
           + ("own_tech_ramming", "enemy_tech_ramming", "relation_peace", "relation_other"))
LEGAL = ("research_enemy_has",)

_SI = {n: i for i, n in enumerate(SCALARS)}
_ENEMY_TECH_SLOT = _SI["enemy_tech_" + ENEMY_TECH_ORDER[0].lower()]
_TABLE = 64
_LOG_SCORE = math.log1p(SCORE_SCALE)


def _bits_table(mapping: dict) -> np.ndarray:
    out = np.zeros(_TABLE, dtype=np.uint64)
    for k, tech in mapping.items():
        if 0 <= k < _TABLE and 0 < tech < 64:
            out[k] = np.uint64(1) << np.uint64(tech)
    return out


UNIT_BITS = _bits_table(UNIT_TECH)
TERRAIN_BITS = _bits_table(TERRAIN_TECH)
IMPROVEMENT_BITS = _bits_table(IMPROVEMENT_TECH)


# The four special tribes' trees differ (Research legality in random games of each tribe, every tech reached):
# - Aquarion (3, starts with 45) has no chivalry, roads, fishing, sailing or ramming; its roads come from tech 48
#   (after riding), trade needs 48, aquatism needs 39 and navigation 46 (both after 47); its units swim, so a unit on
#   water or ocean says nothing.
# - Elyrion (5, starts with 28) has no hunting: forestry and archery hang off its starting tech.
# - Polaris (16, starts with 30) has none of fishing, aquatism, sailing, navigation, ramming (41, 42 instead).
# - Cymanti (17, starts with farming) has no chivalry, construction, meditation or philosophy.
TRIBE_PARENT_OVERRIDE = {3: {T_TRADE: 48, T_AQUATISM: 39, T_NAVIGATION: 46, 48: T_RIDING, 39: 47, 46: 47,
                             26: T_FREE_SPIRIT},
                         5: {T_FORESTRY: 28, T_ARCHERY: 28},
                         16: {31: 41, 32: 42},
                         17: {35: T_FREE_SPIRIT, 49: T_CLIMBING, 50: 49}}
TRIBE_LACKS = {3: (T_CHIVALRY, T_ROADS, T_FISHING, T_SAILING, T_RAMMING),
               5: (T_HUNTING,),
               16: (T_FISHING, T_AQUATISM, T_SAILING, T_NAVIGATION, T_RAMMING),
               17: (T_CHIVALRY, T_CONSTRUCTION, T_MEDITATION, T_PHILOSOPHY)}
# Evidence read with the standard tables that means another tech for a tribe (Aquarion's roads are tech 48).
TRIBE_EVIDENCE_SUBST = {3: {T_ROADS: 48}}


def _ancestors(tech: int, parent: dict) -> int:
    bits, t, seen = 1 << tech, tech, {tech}
    while t in parent:
        t = parent[t]
        if t in seen:
            break
        seen.add(t)
        bits |= 1 << t
    return bits


def _tree(tribe: int):
    parent = {**TECH_PARENT, **TRIBE_PARENT_OVERRIDE.get(tribe, {})}
    # The engine offers a tech once its parent or one of its children is researched, so the starting tech and every
    # tech on its path to the root can be held without their parents (Ai-Mo researches meditation without climbing,
    # Hoodrick's spiritualism does not imply hunting): cut those links.
    t = TRIBE_START_TECH.get(tribe, 0)
    while t in parent:
        t = parent.pop(t)
    lacks = 0
    for t in TRIBE_LACKS.get(tribe, ()):
        lacks |= 1 << t
    subst = tuple((1 << a, 1 << b) for a, b in TRIBE_EVIDENCE_SUBST.get(tribe, {}).items())
    return tuple(_ancestors(t, parent) for t in range(64)), lacks, subst


_TREES = {tribe: _tree(tribe) for tribe in (-1,) + TRIBE_IDS}


def _or(arr) -> int:
    return int(np.bitwise_or.reduce(arr)) if arr.size else 0


def evidence_bits(p, explored: np.ndarray, side: int, exclude=None, road_exclude=None) -> int:
    """Arena tech ids (a bitmask) that seat `side`'s visible units, the tiles they stand on, and its explored
    territory's improvements and roads need. Territory tiles in `exclude` (tiles that were ever ours, whose
    improvements we may have built ourselves) are left out, and roads on tiles in `road_exclude` (a road seen there
    while `side` did not own the tile: roads can be built on neutral tiles, by either side)."""
    kind = p["unit_kind"]
    units = explored & (kind > 0) & (p["unit_owner"] == side)
    bits = 0
    if units.any():
        bits |= _or(UNIT_BITS.take(kind[units], mode="clip") | UNIT_BITS.take(p["unit_passenger"][units], mode="clip")
                    | TERRAIN_BITS.take(p["terrain"][units], mode="clip"))
    owned = explored & (p["owner"] == side)
    if exclude is not None:
        owned &= ~exclude
    if owned.any():
        imp = p["improvement"]
        bits |= _or(IMPROVEMENT_BITS.take(imp[owned], mode="clip"))
        roads = owned & (p["road"] > 0) & (imp != ab.IMPROVEMENT_CITY)
        if road_exclude is not None:
            roads &= ~road_exclude
        if roads.any():
            bits |= 1 << T_ROADS
    return bits


def close_bits(evidence: int, tribe: int) -> int:
    """Evidence plus the tribe's starting tech plus tree ancestors (not those of the starting tech itself), with the
    tribe's own tree (special tribes) and without techs the tribe cannot have. tribe -1 (unknown): standard tree."""
    tribe = int(tribe)
    ancestors, lacks, subst = _TREES.get(tribe, _TREES[-1])
    e = int(evidence)
    for a, b in subst:
        if e & a:
            e = (e & ~a) | b
    start = TRIBE_START_TECH.get(tribe, 0)
    out = (1 << start) if 0 < start < 64 else 0
    t = 0
    while e:
        if e & 1:
            out |= (1 << t) if t == start else ancestors[t]
        e >>= 1
        t += 1
    return out & ~lacks


def _tribe_index(tribe: int) -> int:
    return int(tribe) - TRIBE_IDS[0] if TRIBE_IDS[0] <= int(tribe) <= TRIBE_IDS[-1] else -1


def compute(ctx):
    t = ctx.turn
    p = ctx.p
    me = ctx.me
    n_legal = len(ctx.tr.legal)
    sc = np.zeros(len(SCALARS), dtype=np.float32)
    legal = np.zeros((n_legal, len(LEGAL)), dtype=np.float32)

    pf = {n: i for i, n in enumerate(t.names["player_fields"])}
    rows = np.asarray(t.players).tolist()
    own_row = next((r for r in rows if int(r[pf["seat"]]) == me), None)
    enemy_row = next((r for r in rows if int(r[pf["seat"]]) > 0 and int(r[pf["seat"]]) != me), None)
    # Unmet: the next seat in turn order (3 - me in a 1v1). With more than two seats (N players, CHANGELOG 186) 3 - me
    # would name seat 0 (no owner: every unowned tile read as the enemy's) or -1 for seats 3 and 4.
    from pol_env.Tribes.py.full_game import seat_count  # 2 in every 1v1 view

    n_seats = seat_count(t)
    enemy_seat = int(enemy_row[pf["seat"]]) if enemy_row is not None else int(me) % max(2, n_seats) + 1

    explored = ctx.explored
    owner = p["owner"]
    contact_now = enemy_row is not None
    if not contact_now:
        uo = p["unit_owner"]
        contact_now = bool((explored & (((owner > 0) & (owner != me))
                                        | ((p["unit_kind"] > 0) & (uo > 0) & (uo != me)))).any())
    tribe = int(enemy_row[pf["tribe"]]) if enemy_row is not None else -1

    if isinstance(ctx.memory, dict):
        mem = ctx.memory.setdefault("opponent", {"contact": False, "contact_turn": -1, "tribe": -1, "evidence": 0,
                                                 "ours": np.zeros((ctx.size, ctx.size), dtype=bool),
                                                 "road_other": np.zeros((ctx.size, ctx.size), dtype=bool)})
        if mem["ours"].shape != (ctx.size, ctx.size):  # a memory dict reused for a game on another board size
            mem.clear()
            return compute(ctx)
        mem["ours"] |= explored & (owner == me)
        mem["road_other"] |= explored & (p["road"] > 0) & (owner != enemy_seat)
        evidence = evidence_bits(p, explored, enemy_seat, mem["ours"], mem["road_other"])
        if contact_now and not mem["contact"]:
            mem["contact"], mem["contact_turn"] = True, int(ctx.turns_ended)
        if tribe >= 0:
            mem["tribe"] = tribe
        mem["evidence"] = int(mem["evidence"]) | evidence
        met, tribe, evidence = bool(mem["contact"]), int(mem["tribe"]), int(mem["evidence"])
        if met:
            sc[_SI["contact_age"]] = min(2.0, max(0, int(ctx.turns_ended) - int(mem["contact_turn"])) / AGE_SCALE)
    else:
        met = contact_now
        evidence = evidence_bits(p, explored, enemy_seat)  # no history of our own tiles without memory

    sc[_SI["seat_first"]] = float(me == 1)
    sc[_SI["seat_second"]] = float(me == 2)
    sc[_SI["met"]] = float(met)
    sc[_SI["opponent_listed"]] = float(enemy_row is not None)

    if own_row is not None:
        i = _tribe_index(int(own_row[pf["tribe"]]))
        if i >= 0:
            sc[_SI["own_tribe_" + TRIBE_NAMES[i]]] = 1.0
    if met and tribe >= 0:
        i = _tribe_index(tribe)
        if i >= 0:
            sc[_SI["enemy_tribe_" + TRIBE_NAMES[i]]] = 1.0

    own_score = max(0, int(own_row[pf["score"]])) if own_row is not None else 0
    sc[_SI["own_score_log"]] = min(2.0, math.log1p(own_score) / _LOG_SCORE)
    if enemy_row is not None:
        enemy_score = max(0, int(enemy_row[pf["score"]]))
        sc[_SI["enemy_score_log"]] = min(2.0, math.log1p(enemy_score) / _LOG_SCORE)
        diff = (math.log1p(own_score) - math.log1p(enemy_score)) / math.log(10.0)
        sc[_SI["score_diff_log"]] = max(-1.0, min(1.0, diff))
        sc[_SI["score_lead"]] = math.tanh((own_score - enemy_score) / SCORE_LEAD_SCALE)
        rel = int(enemy_row[pf["relation"]])
        sc[_SI["relation_peace"]] = float(rel == ab.RELATION_PEACE)
        sc[_SI["relation_other"]] = float(rel not in (0, ab.RELATION_PEACE))

    own_techs = [x for x in np.asarray(t.tech).reshape(-1).tolist() if int(x) > ab.TECH_BASIC]
    sc[_SI["own_tech_count"]] = min(2.0, len(own_techs) / TECH_SCALE)
    sc[_SI["own_tech_ramming"]] = float(T_RAMMING in own_techs)

    known = close_bits(evidence, tribe) if met else 0
    n_known = 0
    if known:
        tech_bits = [(known >> aid) & 1 if aid > 0 else 0 for aid in _ENEMY_TECH_ARENA]
        sc[_ENEMY_TECH_SLOT:_ENEMY_TECH_SLOT + len(tech_bits)] = tech_bits
        n_known = sum(tech_bits)
    ram = (known >> T_RAMMING) & 1
    sc[_SI["enemy_tech_ramming"]] = float(ram)
    sc[_SI["enemy_tech_count"]] = min(2.0, (n_known + ram) / TECH_SCALE)

    if known and n_legal:
        for i, a in enumerate(ctx.tr.legal):
            if a.get("type") == "RESEARCH_TECH":
                aid = _OURS_TO_ARENA.get(a.get("tech_type"), -1)
                if aid > 0 and (known >> aid) & 1:
                    legal[i, 0] = 1.0
    return {"planes": np.zeros((0, ctx.size, ctx.size), dtype=np.float32), "scalars": sc, "legal": legal}
