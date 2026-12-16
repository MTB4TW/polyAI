"""Opt-in combat reward terms from Devin's Dec 16 review of econ11's games (CHANGELOG 177): ruins, concentrating
growth in high-level cities (giants), and not bouncing off a village nobody threatens. Every weight defaults to 0
(register_env.py COMBAT_REWARD_DEFAULTS), and nothing here runs while all are 0, so existing runs and checkpoints
are unaffected.

Polybots only for the view-based terms (ruin_step, ruin_examine, focus_build, village_bounce: they read the learner's
own decision-time view, tools/arena_bot planes); city_level_focus reads the combat state and works on both engines.

Weights (POLYVISION_COMBAT_REWARD_<NAME>):
- ruin_step:        per learner unit MOVE onto a ruin tile (the decision-time view shows a ruin there), each ruin tile
                    at most once per game (no stepping on and off).
- ruin_examine:     per EXAMINE (examine ruins) action. A ruin disappears once examined, so it cannot be farmed.
- city_level_focus: at our END_TURN, per level an own city reached this turn (cities held at the turn's start, as
                    level_up), weight x (level - 2)^2: level 3 pays 1, 4 pays 4, 5 (a giant) pays 9, 6 pays 16. On
                    top of level_up's linear pay, so one city taken to level 5 earns far more than the same
                    population spread over several cities.
- focus_build:      on a BUILD or RESOURCE_GATHERING in one of our cities (farms, monuments, every building), while
                    we own at least 2 cities: weight x clip(level of that city - mean level of our cities, -2, 2).
                    Positive in our biggest cities, negative in our smallest, zero-sum across them on average.
- village_bounce:   penalty when a learner unit standing on a village that is not ours (a capture next turn, or now)
                    MOVEs off it while no enemy unit is visible, last seen (fog memory) or possibly hidden ("ghost"
                    tiles) within village_bounce_radius tiles of the village.

Parameter: village_bounce_radius (default 3, Chebyshev tiles; 0 = anywhere on the map). The fog memory is the
learner's polybots_extra memory group (POLYVISION_POLYBOTS_EXTRA=1: `memory.last_seen_enemy` and
`memory.enemy_ghost` planes in the start observation); without it only visible enemy units count.

All functions are pure apart from the per-game `paid` set (ruin tiles already paid).
"""

from __future__ import annotations

from typing import Optional

TERMS = ("ruin_step", "ruin_examine", "city_level_focus", "focus_build", "village_bounce")
TERM_WEIGHTS = {t: (t,) for t in TERMS}
DEFAULTS = {"ruin_step": 0.0, "ruin_examine": 0.0, "city_level_focus": 0.0, "focus_build": 0.0,
            "village_bounce": 0.0,
            # parameter (not a weight)
            "village_bounce_radius": 3.0}
PARAMETERS = ("village_bounce_radius",)
NON_NEGATIVE = tuple(DEFAULTS)
MEMORY_PLANES = ("memory.last_seen_enemy", "memory.enemy_ghost")
FOCUS_CLIP = 2.0


def active(w) -> bool:
    return any(w.get(k) for k in TERMS)


def level_focus(turn_start, end_of_turn, me) -> float:
    """sum over levels L our cities reached this turn of max(0, L - 2)^2 (cities held at the turn's start)."""
    start = {int(c["id"]): c for c in (turn_start or {}).get("cities", []) if int(c["tribe"]) == int(me)}
    total = 0
    for c in (end_of_turn or {}).get("cities", []):
        s = start.get(int(c["id"]))
        if int(c["tribe"]) != int(me) or s is None:
            continue
        total += sum(max(0, lv - 2) ** 2 for lv in range(int(s["level"]) + 1, int(c["level"]) + 1))
    return float(total)


def _view_bits(view):
    import numpy as np
    from tools import arena_bot as ab

    p = ab.planes(view)
    me = int(ab._field(view, "scalar_fields", view.scalars, "viewer"))
    return np, ab, p, me


def own_city_levels(view) -> dict:
    """{(x, y): level} of the viewer's cities."""
    np, ab, p, me = _view_bits(view)
    mask = ab.city_grid_mask(p) & (p["owner"] == me)
    return {(int(x), int(y)): int(p["improvement_level"][x, y]) for x, y in np.argwhere(mask)}


def focus_score(view, x: int, y: int) -> float:
    """clip(level of our city at (x, y) - mean level of our cities, -2, 2); 0 with fewer than 2 cities or when
    (x, y) is not one of our cities."""
    levels = own_city_levels(view)
    if len(levels) < 2 or (x, y) not in levels:
        return 0.0
    mean = sum(levels.values()) / len(levels)
    return float(max(-FOCUS_CLIP, min(FOCUS_CLIP, levels[(x, y)] - mean)))


def is_foreign_village(view, x: int, y: int) -> bool:
    """A village (a city improvement that does not rule its own tile) the viewer does not own."""
    np, ab, p, me = _view_bits(view)
    return int(p["improvement"][x, y]) == ab.IMPROVEMENT_CITY and not ab.is_city(p, x, y) and int(p["owner"][x, y]) != me


def enemy_near(view, x: int, y: int, radius: float, start_obs: Optional[dict] = None) -> bool:
    """Any enemy unit visible, last seen or possibly hidden (ghost) within `radius` tiles of (x, y) (0: anywhere)."""
    np, ab, p, me = _view_bits(view)
    owner = p["unit_owner"]
    mask = (owner > 0) & (owner != me)
    pbx = (start_obs or {}).get("_polybots_extra")
    if isinstance(pbx, dict) and "planes" in pbx:
        from pol_env.Tribes.py import polybots_extra

        names = polybots_extra.plane_names()
        planes = np.asarray(pbx["planes"])
        for n in MEMORY_PLANES:
            if n in names and planes.shape[0] == len(names):
                mask = mask | (planes[names.index(n)] > 0)
    if radius and radius > 0:
        size = p.size
        xs, ys = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
        mask = mask & (np.maximum(np.abs(xs - x), np.abs(ys - y)) <= radius)
    return bool(mask.any())


def event_rewards(w, pre, action, action_type, view, start_obs, turn_start_state, paid: set, me=0) -> dict:
    """This step's focus terms (only those with a nonzero weight)."""
    out = {}
    if w.get("city_level_focus") and action_type == "END_TURN" and turn_start_state is not None and pre is not None:
        out["city_level_focus"] = w["city_level_focus"] * level_focus(turn_start_state, pre, me)
    if w.get("ruin_examine") and action_type == "EXAMINE":
        out["ruin_examine"] = w["ruin_examine"]
    if view is None:
        return out
    if action_type == "MOVE" and action.get("dst_x") is not None:
        if w.get("ruin_step"):
            np, ab, p, _ = _view_bits(view)
            dst = (int(action["dst_x"]), int(action["dst_y"]))
            key = ("ruin", dst)
            if int(p["improvement"][dst]) == ab.IMPROVEMENT_RUIN and key not in paid:
                paid.add(key)
                out["ruin_step"] = w["ruin_step"]
        if w.get("village_bounce") and action.get("src_x") is not None:
            sx, sy = int(action["src_x"]), int(action["src_y"])
            if is_foreign_village(view, sx, sy) and not enemy_near(view, sx, sy, w.get("village_bounce_radius", 3.0),
                                                                    start_obs):
                out["village_bounce"] = -w["village_bounce"]
    if w.get("focus_build") and action_type in ("BUILD", "RESOURCE_GATHERING") and action.get("city_x") is not None:
        out["focus_build"] = w["focus_build"] * focus_score(view, int(action["city_x"]), int(action["city_y"]))
    return out
