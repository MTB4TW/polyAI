"""Opt-in mid-game economy reward terms: buy Roads / Farming when rich, connect cities to the capital, roads that
also serve the attack, farms that grow cities toward giants (CHANGELOG 167; Kevin's Dec 15 request on lever 3).
Every weight defaults to 0 (register_env.py COMBAT_REWARD_DEFAULTS), and nothing here runs while all are 0.

Polybots only: the terms read the learner's own engine view (tools/arena_bot planes: road, improvement, resource,
owner, capital_of, ruling_city, improvement_level, city_population, terrain), never the rule data. "Turn" is the
learner's turn number (1 = its first turn); the middle game is econ_window_start..econ_window_end (default 4..14).

Weights (POLYVISION_COMBAT_REWARD_<NAME>):
- econ_tech_first:      researching ROADS or FARMING, the first of the two, in the middle game while holding at least
                        econ_tech_bonus_multiple (default 2) x its price (stars before the purchase; 0 or 1: any
                        purchase in the window). Roads first always qualifies; Farming first only in
                        the farm case (>= econ_farm_case_crops unfarmed crops in our territory AND a road gap >=
                        econ_farm_case_gap tiles to connect our cities), else it pays econ_tech_farm_first instead.
- econ_tech_farm_first: Farming bought first outside the farm case (same conditions otherwise).
- econ_tech_second:     the second of the two, same conditions. Each tech pays at most once per game.
- econ_tech_missed:     penalty at each middle-game END_TURN while the tech due next (Roads, or Farming in the farm case
                        or once Roads is owned) is offered and we hold >= econ_tech_missed_multiple (default 2) x its
                        price; when that tech is not offered yet (Roads needs Riding, Farming needs Organization),
                        the other one, if it is offered and not owned.
- econ_connect:         per own city newly connected to the capital, once per city: paid on the BUILD_ROAD that
                        connects it (the board with that road added). A city found connected at a later decision
                        some other way (the engine's city_connected flag, else the road network) is paid then, if it
                        was already ours at the previous decision (a captured city that arrives connected is not paid).
- econ_connect_progress: on a BUILD_ROAD, the drop it makes in our cities' road gaps (each gap capped at
                        econ_gap_cap): sum over our non-capital cities of (gap before - gap with the road). Read
                        from one board at the action, so opponent moves, captures and fog reveals never enter it.
- econ_road_attack:     per road built on a frontline tile (nearer the nearest enemy city than our nearest city,
                        winter_rewards.frontline_road), doubled when the same road also shortens a connection; at
                        most econ_road_attack_cap paid roads per game.
- econ_farm:            per farm built, plus econ_farm_level x the level (capped at 4) of the city it feeds, plus
                        econ_farm_levelup when its +2 population makes that city's level-up available.
- econ_capital_level:   per capital level reached at level 3 or above (the giant comes at level 5), at END_TURN.

The road gap of a city: the fewest non-road land tiles (water, enemy territory and unexplored tiles excluded; roads
and our cities cost nothing) on an 8-neighbour path from the capital's road network to the city; 0 when connected.

Turns: `turns_ended` is the learner's turns ended before this action (the caller keeps it per game), so the turn of a
decision is turns_ended + 1. `turn_end` is True when this step ends the learner's turn (END_TURN, or the env ending
it after the action: the decision cap or no legal move left); the END_TURN terms then run.
"""
from __future__ import annotations

from collections import deque
from typing import Dict, Optional, Tuple

TERMS = ("econ_tech", "econ_tech_missed", "econ_connect", "econ_connect_progress", "econ_road_attack", "econ_farm",
         "econ_capital_level")
# term -> the weights that turn it on (econ_tech pays three weights)
TERM_WEIGHTS = {"econ_tech": ("econ_tech_first", "econ_tech_second", "econ_tech_farm_first"),
                "econ_tech_missed": ("econ_tech_missed",), "econ_connect": ("econ_connect",),
                "econ_connect_progress": ("econ_connect_progress",), "econ_road_attack": ("econ_road_attack",),
                "econ_farm": ("econ_farm", "econ_farm_level", "econ_farm_levelup"),
                "econ_capital_level": ("econ_capital_level",)}
DEFAULTS = {"econ_tech_first": 0.0, "econ_tech_second": 0.0, "econ_tech_farm_first": 0.0, "econ_tech_missed": 0.0,
            "econ_connect": 0.0, "econ_connect_progress": 0.0, "econ_road_attack": 0.0, "econ_farm": 0.0,
            "econ_farm_level": 0.0, "econ_farm_levelup": 0.0, "econ_capital_level": 0.0,
            # parameters (not weights)
            "econ_window_start": 4.0, "econ_window_end": 14.0, "econ_farm_case_crops": 4.0,
            "econ_farm_case_gap": 6.0, "econ_gap_cap": 8.0, "econ_road_attack_cap": 4.0,
            # stars needed, as a multiple of the price: for the purchase bonus, and for the missed-tech penalty
            "econ_tech_bonus_multiple": 2.0, "econ_tech_missed_multiple": 2.0}
PARAMETERS = ("econ_window_start", "econ_window_end", "econ_farm_case_crops", "econ_farm_case_gap", "econ_gap_cap",
              "econ_road_attack_cap", "econ_tech_bonus_multiple", "econ_tech_missed_multiple")
NON_NEGATIVE = tuple(DEFAULTS)
WATER_TERRAIN = (1, 2)  # arena terrain: 1 water, 2 ocean (tools/arena_bot TERRAIN_TO_OURS)
ROADS, FARMING = "ROADS", "FARMING"


def active(w) -> bool:
    return any(w.get(k) for names in TERM_WEIGHTS.values() for k in names)


# --- the board from the learner's own view ----------------------------------------------------------------------

class Board:
    """What the terms need from one learner view (tools/arena_bot planes), computed once."""

    def __init__(self, view):
        import numpy as np
        from tools import arena_bot as ab

        p = ab.planes(view)
        self.size = size = p.size
        self.me = me = int(ab._field(view, "scalar_fields", view.scalars, "viewer"))
        owner = p["owner"]
        self.own = owner == me
        self.enemy = (owner > 0) & (owner != me)
        self.city = ab.city_grid_mask(p) & self.own
        self.road = p["road"] > 0
        names = list(view.names["tile_planes"]) if isinstance(getattr(view, "names", None), dict) else []
        # unexplored tiles carry -1 everywhere: treat them as impassable, not as open neutral land
        explored = p["explored"] > 0 if "explored" in names else np.ones_like(p["terrain"], dtype=bool)
        self.land = ~np.isin(p["terrain"], WATER_TERRAIN) & explored
        self.level = p["improvement_level"]
        self.population = p["city_population"]
        self.ruling = p["ruling_city"]
        self.xy = p.xy
        crops = next((k for k, v in ab.RESOURCE_TO_OURS.items() if v == "CROPS"), None)
        farm = next((k for k, v in ab.IMPROVEMENT_TO_BUILDING.items() if v == "FARM"), None)
        unfarmed = self.own & (p["improvement"] != farm) if farm is not None else self.own
        self.crops_unfarmed = int((unfarmed & (p["resource"] == crops)).sum()) if crops is not None else 0
        caps = np.argwhere(self.city & (p["capital_of"] == me))
        self.capital: Optional[Tuple[int, int]] = (int(caps[0][0]), int(caps[0][1])) if len(caps) else None
        self.cities = [(int(x), int(y)) for x, y in np.argwhere(self.city)]
        # the engine's own connection flag when the view carries it (engine_fast's city_connected plane)
        self.engine_connected = p["city_connected"] > 0 if "city_connected" in names else None
        self._gaps = None

    def node(self, x, y) -> bool:
        return bool(self.road[x, y] or self.city[x, y])

    def connected(self) -> set:
        """Our cities (tiles) connected to the capital, the capital included: the engine's city_connected flag when
        the view has it, else the capital's road network (roads and our cities)."""
        if self.capital is None:
            return set()
        if self.engine_connected is not None:
            return {c for c in self.cities if c == self.capital or bool(self.engine_connected[c])}
        seen = {self.capital}
        q = deque([self.capital])
        while q:
            x, y = q.popleft()
            for nx, ny in self._neighbours(x, y):
                if (nx, ny) not in seen and self.node(nx, ny):
                    seen.add((nx, ny))
                    q.append((nx, ny))
        return {c for c in self.cities if c in seen}

    def gaps(self, extra_road: Optional[Tuple[int, int]] = None) -> Dict[Tuple[int, int], int]:
        """{city tile: road gap} for every own non-capital city (0-1 BFS from the capital's network)."""
        if extra_road is None and self._gaps is not None:
            return self._gaps
        if self.capital is None:
            return {}
        inf = 10 ** 6
        dist = {}
        dq = deque()
        net = self._network(extra_road)
        for t in net:
            dist[t] = 0
            dq.append(t)
        while dq:
            x, y = dq.popleft()
            d = dist[(x, y)]
            for nx, ny in self._neighbours(x, y):
                if not self.land[nx, ny] or (self.enemy[nx, ny] and not self.city[nx, ny]):
                    continue
                free = self.node(nx, ny) or (nx, ny) == extra_road
                nd = d + (0 if free else 1)
                if nd < dist.get((nx, ny), inf):
                    dist[(nx, ny)] = nd
                    (dq.appendleft if free else dq.append)((nx, ny))
        out = {c: int(dist.get(c, inf)) for c in self.cities if c != self.capital}
        if extra_road is None:
            self._gaps = out
        return out

    def _network(self, extra_road=None) -> set:
        seen = {self.capital}
        q = deque([self.capital])
        while q:
            x, y = q.popleft()
            for nx, ny in self._neighbours(x, y):
                if (nx, ny) not in seen and (self.node(nx, ny) or (nx, ny) == extra_road):
                    seen.add((nx, ny))
                    q.append((nx, ny))
        return seen

    def _neighbours(self, x, y):
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                nx, ny = x + dx, y + dy
                if (dx or dy) and 0 <= nx < self.size and 0 <= ny < self.size:
                    yield nx, ny

    def city_of(self, x, y) -> Optional[Tuple[int, int]]:
        r = int(self.ruling[x, y])
        return self.xy(r) if r >= 0 else None


def capped_gap_total(gaps: dict, cap: float) -> float:
    return float(sum(min(g, cap) for g in gaps.values()))


# --- the terms ---------------------------------------------------------------------------------------------------

def owned_techs(start_obs, view=None, me=0) -> set:
    from pol_env.Tribes.py import combat_shaping as cs

    researched = ((((start_obs or {}).get("tribes", {}).get(str(me), {}) or {}).get("technology", {}) or {})
                  .get("researched") or [])
    if researched:
        return {cs.TECH_ORDER[i] for i, v in enumerate(researched) if v and i < len(cs.TECH_ORDER)}
    if view is not None:
        import numpy as np
        from tools import arena_bot as ab
        return {ab.TECH_TO_OURS[int(t)] for t in np.asarray(view.tech).reshape(-1).tolist()
                if int(t) in ab.TECH_TO_OURS}
    return set()


def offered_prices(legal) -> dict:
    return {str(a.get("tech_type")): float(a.get("star_cost", 0) or 0) for a in (legal or [])
            if a.get("type") == "RESEARCH_TECH"}


def farm_case(w, board: Board) -> bool:
    return (board.crops_unfarmed >= w.get("econ_farm_case_crops", 4.0)
            and capped_gap_total(board.gaps(), w.get("econ_gap_cap", 8.0)) >= w.get("econ_farm_case_gap", 6.0))


def due_tech(w, owned: set, board: Optional[Board]) -> Optional[str]:
    if ROADS in owned and FARMING in owned:
        return None
    if ROADS in owned:
        return FARMING
    if FARMING in owned:
        return ROADS
    return FARMING if board is not None and farm_case(w, board) else ROADS


def in_window(w, turn: int) -> bool:
    return w.get("econ_window_start", 4.0) <= turn <= w.get("econ_window_end", 14.0)


def event_rewards(w, pre, action, action_type, legal, start_obs, view, turns_ended, stars, turn_start_state=None,
                  state=None, econ=None, me=0, turn_end=None) -> dict:
    """This module's rewards for one learner step, by term (each on term present, 0.0 when it did not fire).
    `pre`: the combat state at the decision; `view`: the learner's engine view at the decision (None: no term
    that needs it fires); `turns_ended`: the learner's turns ended before this action (its turn is that + 1);
    `stars`: stars held at the decision; `turn_start_state` / `state`: combat states at our turn's start and at this
    decision (capital levels); `econ`: the per-game dict (the caller empties it at reset); `turn_end`: this step
    ends our turn (default: the action is END_TURN)."""
    out = {t: 0.0 for t in TERMS if any(w.get(k) for k in TERM_WEIGHTS[t])}
    if not out:
        return out
    econ = {} if econ is None else econ
    board = Board(view) if view is not None else None
    turn = int(turns_ended) + 1
    turn_end = (action_type == "END_TURN") if turn_end is None else bool(turn_end)

    if board is not None and board.capital is not None and ("econ_connect" in out or "econ_connect_progress" in out):
        paid = econ.setdefault("connected_paid", set())
        prev_cities = econ.get("cities")
        connected = {c for c in board.connected() if c != board.capital}
        # a city connected the first time we see it (the start, or a capture that arrives connected) earns nothing
        paid.update(c for c in connected if prev_cities is None or c not in prev_cities)
        if "econ_connect" in out and prev_cities is not None:
            # connected some other way since the last decision: cities already ours at the previous decision
            late = {c for c in connected if c not in paid}
            paid.update(late)
            out["econ_connect"] += w["econ_connect"] * len(late)
        econ["cities"] = set(board.cities)
        x, y = action.get("target_x"), action.get("target_y")
        if action_type == "BUILD_ROAD" and x is not None and y is not None:
            before, after = board.gaps(), board.gaps((int(x), int(y)))
            if "econ_connect" in out:
                new = {c for c, g in after.items() if g == 0 and before.get(c, 1) > 0 and c not in paid}
                paid.update(new)
                out["econ_connect"] += w["econ_connect"] * len(new)
            if "econ_connect_progress" in out:
                cap = w.get("econ_gap_cap", 8.0)
                out["econ_connect_progress"] = w["econ_connect_progress"] * float(
                    sum(min(before[c], cap) - min(after[c], cap) for c in before))

    if action_type == "RESEARCH_TECH" and "econ_tech" in out:
        tech = str(action.get("tech_type"))
        price = float(action.get("star_cost", 0) or 0)
        paid = econ.setdefault("tech_paid", set())
        if tech in (ROADS, FARMING) and tech not in paid and in_window(w, turn) and price > 0 \
                and float(stars) >= w.get("econ_tech_bonus_multiple", 2.0) * price:
            paid.add(tech)
            owned = owned_techs(start_obs, view, me)
            other = FARMING if tech == ROADS else ROADS
            if other in owned:
                out["econ_tech"] = w.get("econ_tech_second", 0.0)
            elif tech == ROADS or (board is not None and farm_case(w, board)):
                out["econ_tech"] = w.get("econ_tech_first", 0.0)
            else:
                out["econ_tech"] = w.get("econ_tech_farm_first", 0.0)

    if turn_end and "econ_tech_missed" in out and in_window(w, turn):
        owned = owned_techs(start_obs, view, me)
        due = due_tech(w, owned, board)
        offers = offered_prices(legal)
        price = offers.get(due) if due else None
        if not price and due is not None:  # the due tech is not offered yet (Roads needs Riding): the other one
            other = FARMING if due == ROADS else ROADS
            price = offers.get(other) if other not in owned else None
        if price and float(stars) >= w.get("econ_tech_missed_multiple", 2.0) * price:
            out["econ_tech_missed"] = -w["econ_tech_missed"]

    if action_type == "BUILD_ROAD" and "econ_road_attack" in out:
        x, y = action.get("target_x"), action.get("target_y")
        count = econ.get("road_attack_paid", 0)
        if x is not None and y is not None and count < w.get("econ_road_attack_cap", 4.0):
            from pol_env.Tribes.py.winter_rewards import frontline_road
            if frontline_road(pre, x, y, me):
                both = False
                if board is not None:  # any city's (uncapped) gap shortened by this road
                    before, after = board.gaps(), board.gaps((int(x), int(y)))
                    both = any(after[c] < g for c, g in before.items())
                econ["road_attack_paid"] = count + 1
                out["econ_road_attack"] = w["econ_road_attack"] * (2.0 if both else 1.0)

    if action_type == "BUILD" and str(action.get("building_type")) == "FARM" and "econ_farm" in out \
            and board is not None:
        x, y = action.get("target_x"), action.get("target_y")
        city = board.city_of(int(x), int(y)) if x is not None and y is not None else None
        if city is not None:
            level = max(1, int(board.level[city]))
            pop = int(board.population[city])
            need = level + 1
            levelup = pop < need <= pop + 2
            out["econ_farm"] = (w.get("econ_farm", 0.0) + w.get("econ_farm_level", 0.0) * min(level, 4)
                                + (w.get("econ_farm_levelup", 0.0) if levelup else 0.0))

    if turn_end and "econ_capital_level" in out and turn_start_state is not None \
            and state is not None:
        start = {int(c["id"]): int(c["level"]) for c in turn_start_state.get("cities", [])
                 if int(c["tribe"]) == int(me) and c.get("capital")}
        gained = 0
        for c in state.get("cities", []):
            if int(c["tribe"]) != int(me) or not c.get("capital") or int(c["id"]) not in start:
                continue
            gained += sum(1 for lvl in range(start[int(c["id"])] + 1, int(c["level"]) + 1) if lvl >= 3)
        out["econ_capital_level"] = w["econ_capital_level"] * gained
    return out
