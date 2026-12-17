"""Coaching metrics of one evaluated game (plan section 6, "FOR DEVIN'S CLAUDE.md"; CHANGELOG 121), read from the
learner's own view only (an engine_fast / arena turn; never the other seat's view, never fog).

    m = GameMetrics()
    m.observe(turn, turns_ended)        # every learner decision, before its move is played (turn = learner's view)
    m.on_move(turn, index, kind)        # the learner's chosen move (kind = polybots_env.move_kind), before it is played
    row.update(m.finish(outcome))       # the per-game fields below

Per-game fields (all ints, or None where the game never reached the point):
    units_lost                    own units lost: gone between our END_TURN and our next turn (killed or converted
                                  in the opponent's turn) plus attackers that die to retaliation in our own turn
                                  (the engine's attack preview); disbanded units are not losses
    units_lost_enemy_turn         the first part alone
    threatened_moves              own units that made a Move this turn (followed through the moves; not the view's
                                  "moved" flag, which a freshly trained unit carries too) and stand, at our
                                  END_TURN, on a tile a visible enemy unit can attack next turn
                                  (tools/unit_safety.py's threat map)
    lost_after_threatened_move    those of them lost by our next turn ("units lost within one turn of moving onto a
                                  threatened tile")
    exposed_moves                 own units that made a Move this turn and stand, at END_TURN, where the visible
                                  enemy can kill them (lethal, not exempt: the unit_exposed reward's test)
    lost_after_exposed_move       those of them lost by our next turn (the exposed_loss reward's event)
    exposed_end_turn              sum over our END_TURNs of the own units the visible enemy could kill where they
                                  stand (lethal, not exempt), moved or not
    end_turns_measured            how many END_TURNs that sum covers (exposed per turn = the ratio)
    organization_turn             our turns ended when ORGANIZATION was first owned (0: owned at the start), else None
    cities_turn10                 own cities at our first decision after 10 own turns ended
    city_levels_turn15            sum of own city levels at our first decision after 15 own turns ended
        (a game over before then: 0 if lost, else the last observed value; `*_reached` says which)
    giants_gained                 Giants (SUPERUNIT) that appeared in our army (trained or from a city level-up)
    giants_max                    most Giants owned at once
    monuments                     most own-territory tiles with a monument (improvements 23-29) seen at once;
                                  0 while monuments are not in the action space
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import numpy as np

from tools import arena_bot as ab

MONUMENT_IMPROVEMENTS = frozenset(range(23, 30))  # engine improvements 23-29 are the seven monuments (plan 4.4)
CITIES_TURN, LEVELS_TURN = 10, 15
FIELDS = ("units_lost", "units_lost_enemy_turn", "threatened_moves", "lost_after_threatened_move", "exposed_moves",
          "lost_after_exposed_move", "exposed_end_turn", "end_turns_measured", "organization_turn",
          "cities_turn10", "cities_turn10_reached", "city_levels_turn15", "city_levels_turn15_reached",
          "giants_gained", "giants_max", "monuments")
# Devin's Dec 17 per-item stats (pol_env/Tribes/py/econ_rules.RuleStats, CHANGELOG 182): explorers taken after
# all four lighthouses (map corners) were explored, hanging-population city-turns (own cities with progress toward
# a level at our END_TURN; "stuck": also at the turn's start, same level), monuments by what their population did to
# the city, attacks that died to retaliation without killing (a kill handed to the enemy), kills of enemy units on
# 2+ kills that were not veterans yet.
from pol_env.Tribes.py.econ_rules import STAT_FIELDS as RULE_FIELDS  # noqa: E402
FIELDS = FIELDS + RULE_FIELDS


def _ids_named(table: Dict[int, str], name: str) -> frozenset:
    return frozenset(int(k) for k, v in table.items() if v == name)


def viewer(turn) -> int:
    return int(turn.scalars[list(turn.names["scalar_fields"]).index("viewer")])


def own_cities(turn, me: Optional[int] = None) -> List[int]:
    """Levels of the cities the viewer owns (villages excluded), from its own view."""
    me = viewer(turn) if me is None else int(me)
    p = ab.planes(turn)
    mask = ab.city_grid_mask(p) & (p["owner"] == me)
    return [max(1, int(v)) for v in p["improvement_level"][mask].tolist()]


def own_unit_tiles(turn, me: Optional[int] = None) -> set:
    me = viewer(turn) if me is None else int(me)
    p = ab.planes(turn)
    xs, ys = np.nonzero((p["unit_kind"] > 0) & (p["unit_owner"] == me))
    return {(int(x), int(y)) for x, y in zip(xs, ys)}


def count_units(turn, kinds: Iterable[int], me: Optional[int] = None) -> int:
    me = viewer(turn) if me is None else int(me)
    p = ab.planes(turn)
    return int((np.isin(p["unit_kind"], list(kinds)) & (p["unit_owner"] == me)).sum())


def count_monuments(turn, me: Optional[int] = None) -> int:
    me = viewer(turn) if me is None else int(me)
    p = ab.planes(turn)
    return int((np.isin(p["improvement"], sorted(MONUMENT_IMPROVEMENTS)) & (p["owner"] == me)).sum())


def has_tech(turn, tech_ids: Iterable[int]) -> bool:
    owned = {int(t) for t in np.asarray(turn.tech).reshape(-1).tolist()}
    return bool(owned & set(tech_ids))


class GameMetrics:
    """Accumulates one game's coaching metrics from the learner's decisions (see the module docstring)."""

    def __init__(self, threat_fn=None):
        # ids from the adapter's tables at the time of the game (polybots_env.use_rule_ids may rewrite them)
        self.org_ids = _ids_named(ab.TECH_TO_OURS, "ORGANIZATION")
        self.giant_ids = _ids_named(ab.UNIT_TO_OURS, "SUPERUNIT")
        self._threat_fn = threat_fn  # tests: (turn) -> list of exposed_units dicts; default tools.unit_safety
        self.v: Dict[str, Optional[int]] = {k: 0 for k in FIELDS}
        self.v.update(organization_turn=None, cities_turn10=None, city_levels_turn15=None)
        self._last_turns_ended: Optional[int] = None
        self._last_turn_start_te: Optional[int] = None
        self._pending: List[dict] = []  # own units recorded at our last END_TURN, checked at our next turn
        self._giants = 0
        self._last = None  # (cities, levels) at the last decision
        self._moved_to: set = set()  # tiles our units moved to this turn (by a Move), followed through later moves
        from pol_env.Tribes.py import econ_rules

        self._rules = econ_rules.RuleStats()
        self._cities = None       # own cities at the last decision (econ_rules.own_city_state)
        self._turn_start = None   # and at the first decision of this turn
        self._monument = None     # (city x, y, cities before) of a monument built at the last decision

    # -- hooks ---------------------------------------------------------------------------------------------

    def observe(self, turn, turns_ended: int) -> None:
        """Every learner decision, with the learner's own view, before its move is played."""
        te = int(turns_ended)
        if self._last_turns_ended is not None and te != self._last_turns_ended:
            self._resolve(turn)
        self._last_turns_ended = te
        if self.v["organization_turn"] is None and self.org_ids and has_tech(turn, self.org_ids):
            self.v["organization_turn"] = te
        levels = own_cities(turn)
        self._last = (len(levels), int(sum(levels)))
        if te >= CITIES_TURN and self.v["cities_turn10"] is None:
            self.v["cities_turn10"], self.v["cities_turn10_reached"] = len(levels), 1
        if te >= LEVELS_TURN and self.v["city_levels_turn15"] is None:
            self.v["city_levels_turn15"], self.v["city_levels_turn15_reached"] = int(sum(levels)), 1
        giants = count_units(turn, self.giant_ids) if self.giant_ids else 0
        self.v["giants_gained"] += max(0, giants - self._giants)
        self.v["giants_max"] = max(self.v["giants_max"], giants)
        self._giants = giants
        self.v["monuments"] = max(self.v["monuments"], count_monuments(turn))
        try:  # the econ_rules stats never stop a game (a view without city planes: no stats)
            self._observe_rules(turn, te)
        except (KeyError, ValueError, IndexError, AttributeError):
            pass

    def _observe_rules(self, turn, te: int) -> None:
        from pol_env.Tribes.py import econ_rules

        cities = econ_rules.own_city_state(turn)
        if self._monument is not None:
            x, y, before = self._monument
            self._rules.monument_result(econ_rules.levels_reached(before, cities, x, y))
            self._monument = None
        if self._turn_start is None or self._last_turn_start_te != te:
            self._turn_start, self._last_turn_start_te = cities, te
        self._cities = cities

    def on_move(self, turn, index: int, kind: str) -> None:
        """The learner's chosen move, before it is played (same view as the last `observe`)."""
        from pol_env.Tribes.py import econ_rules

        try:  # the econ_rules stats never stop a game
            action = econ_rules.raw_action(turn, index, kind)
            self._rules.on_action(turn, action, pre=self._cities, post=None, turn_start=self._turn_start)
            if econ_rules.is_monument(action):
                self._monument = (action["city_x"], action["city_y"], self._cities)
        except (KeyError, ValueError, IndexError, AttributeError):
            pass
        if kind == "Move":
            mv = np.asarray(turn.moves)[int(index)]
            src, dst, size = int(mv[1]), int(mv[2]), int(turn.size)
            if src >= 0 and dst >= 0:
                self._moved_to.discard((src % size, src // size))
                self._moved_to.add((dst % size, dst // size))
        elif kind == "Attack":
            prev = np.asarray(getattr(turn, "previews", ()))
            if len(prev) > int(index) and int(prev[int(index)][3]) & ab.PREVIEW_ATTACKER_DIES:
                self.v["units_lost"] += 1
        elif kind == "EndTurn":
            self._record_end_turn(turn)

    def finish(self, outcome: str) -> dict:
        out = dict(self.v)
        out.update(self._rules.v)
        cities, levels = self._last if self._last is not None else (0, 0)
        lost = outcome == "loss"
        if out["cities_turn10"] is None:
            out["cities_turn10"] = 0 if lost else cities
        if out["city_levels_turn15"] is None:
            out["city_levels_turn15"] = 0 if lost else levels
        return out

    # -- internals -----------------------------------------------------------------------------------------

    def _exposed(self, turn) -> List[dict]:
        if self._threat_fn is not None:
            return list(self._threat_fn(turn))
        from tools import unit_safety

        threat = unit_safety.threat_map(turn)
        out = unit_safety.exposed_units(turn, threat)
        for u in out:
            u["threatened"] = threat.threatened(u["x"], u["y"])
        return out

    def _record_end_turn(self, turn) -> None:
        units = self._exposed(turn)
        self.v["end_turns_measured"] += 1
        pending = []
        for u in units:
            lethal = bool(u["lethal"]) and not bool(u["exempt"])
            threatened = bool(u.get("threatened", u.get("damage", 0) > 0))
            self.v["exposed_end_turn"] += int(lethal)
            moved = (int(u["x"]), int(u["y"])) in self._moved_to
            self.v["threatened_moves"] += int(moved and threatened)
            self.v["exposed_moves"] += int(moved and lethal)
            pending.append({"x": int(u["x"]), "y": int(u["y"]), "moved_threatened": moved and threatened,
                            "moved_exposed": moved and lethal})
        self._pending = pending
        self._moved_to = set()

    def _resolve(self, turn) -> None:
        """Our next turn has started: our units do not move in the opponent's turn, so an own unit recorded at our
        END_TURN that no longer stands on its tile was killed or converted."""
        if not self._pending:
            return
        alive = own_unit_tiles(turn)
        for u in self._pending:
            if (u["x"], u["y"]) in alive:
                continue
            self.v["units_lost"] += 1
            self.v["units_lost_enemy_turn"] += 1
            self.v["lost_after_threatened_move"] += int(u["moved_threatened"])
            self.v["lost_after_exposed_move"] += int(u["moved_exposed"])
        self._pending = []


# --- summaries -----------------------------------------------------------------------------------------------

def summarize(rows: List[dict]) -> dict:
    """Per-opponent-style summary of the coaching fields over `rows` (rows without them are skipped)."""
    rows = [r for r in rows if "units_lost" in r]
    if not rows:
        return {}
    n = len(rows)

    def mean(key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    turns = sum(int(r["end_turns_measured"]) for r in rows)
    threatened = sum(int(r["threatened_moves"]) for r in rows)
    exposed = sum(int(r["exposed_moves"]) for r in rows)
    org = [r["organization_turn"] for r in rows if r.get("organization_turn") is not None]
    return {
        "coach_games": n,
        "units_lost_per_game": mean("units_lost"),
        "units_lost_enemy_turn_per_game": mean("units_lost_enemy_turn"),
        "lost_after_threatened_move_per_game": mean("lost_after_threatened_move"),
        "lost_after_exposed_move_per_game": mean("lost_after_exposed_move"),
        "threatened_moves_per_game": mean("threatened_moves"),
        "exposed_moves_per_game": mean("exposed_moves"),
        "threatened_move_loss_rate": (sum(int(r["lost_after_threatened_move"]) for r in rows) / threatened
                                      if threatened else None),
        "exposed_move_loss_rate": (sum(int(r["lost_after_exposed_move"]) for r in rows) / exposed
                                   if exposed else None),
        "exposed_units_per_end_turn": (sum(int(r["exposed_end_turn"]) for r in rows) / turns if turns else None),
        "organization_researched_rate": len(org) / n,
        "organization_turn_mean": float(np.mean(org)) if org else None,
        "cities_turn10_mean": mean("cities_turn10"),
        "city_levels_turn15_mean": mean("city_levels_turn15"),
        "giants_per_game": mean("giants_gained"),
        "giants_max_mean": mean("giants_max"),
        "monuments_per_game": mean("monuments"),
        **{f"{k}_per_game": mean(k) for k in RULE_FIELDS},
    }


# Per-game fields compared game by game against a baseline evaluation (paired).
PAIRED_FIELDS = ("units_lost", "lost_after_threatened_move", "lost_after_exposed_move", "exposed_end_turn",
                 "cities_turn10", "city_levels_turn15", "giants_gained", "monuments") + RULE_FIELDS


def paired(pairs) -> dict:
    """`pairs`: (candidate row, baseline row) of the same game. Mean paired difference (candidate - baseline) and
    its standard error for each PAIRED_FIELDS field both rows carry."""
    out = {}
    for key in PAIRED_FIELDS:
        d = np.array([float(a[key]) - float(b[key]) for a, b in pairs
                      if a.get(key) is not None and b.get(key) is not None], dtype=float)
        if not len(d):
            continue
        se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")
        out[key] = {"games": int(len(d)), "difference": float(d.mean()), "standard_error": se}
    return out
