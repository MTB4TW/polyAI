"""Opt-in combat reward terms from Kevin's winter-break list (monuments, explorer waste, unit diversity, giant use,
star spend, frontline roads). Every weight defaults to 0 (register_env.py COMBAT_REWARD_DEFAULTS), and a term with
weight 0 is never computed, so existing runs and checkpoints are unaffected.

Weights (POLYVISION_COMBAT_REWARD_<NAME>):
- monument:            per monument the learner builds (polybots only; needs the learner's view before and after),
                       each monument kind at most once per game (no build/destroy/rebuild farming).
- monument_city_level: per monument, times the level of the city whose territory holds it, read after the build.
                       A monument pays  monument + monument_city_level x level.
- explorer_waste:      penalty for taking an explorer (city reward EXPLORER, or a SPAWN of one) once the learner has
                       revealed at least explorer_waste_threshold (a parameter, default 0.85) of the map.
- unit_diversity:      per unit type other than Warrior / Rider / explorer, the first time the learner trains one in a
                       game (no train/disband farming).
- unit_types:          potential: per distinct unit type the learner owns (bounded by the number of types).
- giant_use:           per HP of enemy health a learner giant's attack removes (a kill counts the target's HP left).
- giant_kill:          per enemy unit a learner giant's attack kills.
- star_spend:          per star spent (the chosen action's star cost; income never counts).
- frontline_road:      per road built on a tile nearer the nearest enemy city than the learner's nearest city.

All functions are pure: states are combat_shaping.py state dicts, views are polybots turn objects (tools/arena_bot).
"""

from __future__ import annotations

# polybots improvement kinds of the seven monuments (polybots-engine; tools/arena_bot leaves them unmapped)
MONUMENT_IMPROVEMENTS = frozenset(range(23, 30))
# our Types.TERRAIN key for fog in the observation's board (tools/arena_bot OUR_FOG; the Tribes engine uses it too)
FOG_TERRAIN = 7
EXPLORER_NAMES = ("EXPLORER", "SCOUT")
BASIC_UNITS = ("WARRIOR", "RIDER")

EVENT_TERMS = ("monument", "explorer_waste", "unit_diversity", "giant_use", "star_spend", "frontline_road")
# Weights that are paid out under another term's name (monument_city_level under monument, giant_kill under
# giant_use): any of them turns its term on.
TERM_WEIGHTS = {"monument": ("monument", "monument_city_level"), "explorer_waste": ("explorer_waste",),
                "unit_diversity": ("unit_diversity",), "giant_use": ("giant_use", "giant_kill"),
                "star_spend": ("star_spend",), "frontline_road": ("frontline_road",)}
# Never negative: each term's sign is built in.
NON_NEGATIVE = ("monument", "monument_city_level", "explorer_waste", "explorer_waste_threshold", "unit_diversity",
                "unit_types", "giant_use", "giant_kill", "star_spend", "frontline_road")


def active(weights) -> bool:
    """True if any of this module's event terms is on."""
    return any(weights.get(k) for names in TERM_WEIGHTS.values() for k in names)


# --- monuments ---------------------------------------------------------------------------------------------------

def monument_tiles(view) -> dict:
    """{(x, y): (monument kind, level of the ruling city)} for every monument on a tile the viewer owns, from its own view."""
    if view is None:
        return {}
    import numpy as np
    from tools import arena_bot as ab

    p = ab.planes(view)
    me = int(ab._field(view, "scalar_fields", view.scalars, "viewer"))
    imp = p["improvement"]
    mask = (imp >= min(MONUMENT_IMPROVEMENTS)) & (imp <= max(MONUMENT_IMPROVEMENTS)) & (p["owner"] == me)
    if not mask.any():
        return {}
    ruling, level = p["ruling_city"], p["improvement_level"]
    out = {}
    for x, y in zip(*np.nonzero(mask)):
        x, y = int(x), int(y)
        r = int(ruling[x, y])
        out[(x, y)] = (int(imp[x, y]), max(1, int(level[r % p.size, r // p.size])) if r >= 0 else 1)
    return out


def monuments_built(pre_view, post_view) -> list:
    """(kind, ruling city level) of the monuments the viewer owns after the action but did not before."""
    if pre_view is None or post_view is None:
        return []
    before = monument_tiles(pre_view)
    return [kl for xy, kl in monument_tiles(post_view).items() if xy not in before]


# --- explorer waste ----------------------------------------------------------------------------------------------

def is_explorer(action, action_type) -> bool:
    if action_type == "LEVEL_UP":
        return str(action.get("levelup_choice")) in EXPLORER_NAMES
    if action_type == "SPAWN":
        return str(action.get("unit_type")) in EXPLORER_NAMES
    return False


def explored_fraction(view=None, obs=None) -> float:
    """Share of the map the learner has revealed: from its own polybots view, else from the observation's board
    (tiles that are not fog). 0 if neither is given."""
    if view is not None:
        from tools import arena_bot as ab

        explored = ab.planes(view)["explored"] == 1
        return float(explored.mean())
    terrain = ((obs or {}).get("board") or {}).get("terrain")
    if not terrain:
        return 0.0
    total = sum(len(row) for row in terrain)
    seen = sum(1 for row in terrain for t in row if int(t) != FOG_TERRAIN)
    return float(seen) / float(total) if total else 0.0


# --- units -------------------------------------------------------------------------------------------------------

def distinct_unit_types(state, me=0) -> float:
    return float(len({str(u["type"]) for u in (state or {}).get("units", []) if int(u["tribe"]) == int(me)}))


def giant_attack(pre, post, action, me=0):
    """(enemy HP removed, enemy units killed) by an ATTACK whose attacker is one of our giants; (0, 0) otherwise.
    Judged on this step's two states, so it counts only the attack itself."""
    units = {int(u["id"]): u for u in (pre or {}).get("units", [])}
    att = units.get(int(action.get("unit_id", -1)))
    if att is None or str(att["type"]) != "SUPERUNIT" or int(att["tribe"]) != int(me) or post is None:
        return 0.0, 0.0
    now = {int(u["id"]): u for u in post.get("units", [])}
    hp = kills = 0
    for uid, u in units.items():
        if int(u["tribe"]) == int(me):
            continue
        v = now.get(uid)
        if v is None or int(v["tribe"]) != int(u["tribe"]):
            hp += int(u["hp"])
            kills += 1
        else:
            hp += max(0, int(u["hp"]) - int(v["hp"]))
    return float(hp), float(kills)


# --- roads -------------------------------------------------------------------------------------------------------

def frontline_road(state, x, y, me=0) -> bool:
    """True if tile (x, y) is strictly nearer (Chebyshev) the nearest enemy city than the learner's nearest city."""
    ours, theirs = [], []
    for c in (state or {}).get("cities", []):
        d = max(abs(int(c["x"]) - int(x)), abs(int(c["y"]) - int(y)))
        (ours if int(c["tribe"]) == int(me) else theirs).append(d)
    return bool(ours and theirs and min(theirs) < min(ours))


# --- all event terms ---------------------------------------------------------------------------------------------

def event_rewards(w, pre, post, action, action_type, start_obs=None, pre_view=None, post_view=None, me=0,
                  paid=None) -> dict:
    """This module's event rewards for one learner step, by term name (only terms that are on; 0.0 when on but
    not fired, so each on term is logged every game). `paid`: a per-game set (the caller empties it at reset) of
    what was already paid once (monument kinds, unit types); None pays every time (tests)."""
    out = {k: 0.0 for k in EVENT_TERMS if any(w.get(n) for n in TERM_WEIGHTS[k])}
    if not out:
        return out
    if "monument" in out and action_type not in ("END_TURN", "CAPTURE"):
        # END_TURN and CAPTURE can hand us a monument by taking a city (a deferred capture runs at END_TURN).
        total = 0.0
        for kind, lvl in monuments_built(pre_view, post_view):
            if paid is not None:
                if ("monument", kind) in paid:
                    continue
                paid.add(("monument", kind))
            total += w.get("monument", 0.0) + w.get("monument_city_level", 0.0) * lvl
        out["monument"] = float(total)
    if "explorer_waste" in out and is_explorer(action, action_type):
        frac = explored_fraction(pre_view, start_obs)
        if frac >= w.get("explorer_waste_threshold", 0.85):
            out["explorer_waste"] = -w["explorer_waste"]
    if "unit_diversity" in out and action_type == "SPAWN" and str(action.get("unit_type")) not in BASIC_UNITS \
            and str(action.get("unit_type")) not in EXPLORER_NAMES \
            and (paid is None or ("unit", str(action.get("unit_type"))) not in paid):
        if paid is not None:
            paid.add(("unit", str(action.get("unit_type"))))
        out["unit_diversity"] = w["unit_diversity"]
    if "giant_use" in out and action_type == "ATTACK":
        hp, kills = giant_attack(pre, post, action, me)
        out["giant_use"] = w.get("giant_use", 0.0) * hp + w.get("giant_kill", 0.0) * kills
    if "star_spend" in out and action_type != "END_TURN":
        out["star_spend"] = w["star_spend"] * max(0.0, float(action.get("star_cost", 0) or 0))
    if "frontline_road" in out and action_type == "BUILD_ROAD":
        x, y = action.get("target_x"), action.get("target_y")
        if x is not None and y is not None and frontline_road(pre, x, y, me):
            out["frontline_road"] = w["frontline_road"]
    return out
