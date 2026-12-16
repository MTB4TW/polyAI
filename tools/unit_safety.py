"""Unit safety: where the visible enemy can kill our units next turn (the threat map), and which moves walk a unit
onto such a tile for nothing (the play-time filter). Plan section 4.1 ("FOR DEVIN'S CLAUDE.md"), CHANGELOG 120.

Read only the learner's (the viewer's) own view: an engine_fast / arena turn (tile planes, scalars, players, tech;
no other seat's view, no fog). Only enemy units on explored tiles count.

Reused, not re-modelled:
  * movement and attack reach: pol_env/Tribes/py/polybots_extra/threat.py (`Board.reach(enemy_side=True)`): the
    enemy's next turn with full movement, terrain, roads (outside our territory), zone of control of our units,
    our units blocking, ranged units, dash (move then attack) versus attack-in-place units;
  * damage: polybots-engine's combat.rs `battle`, as tools/arena_bot.battle implements it (`attack_damage` below is
    that same arithmetic on plain numbers, tested equal to arena_bot.battle and to the engine's attack previews);
  * defence bonus of our unit: the engine's `defence` output when the turn carries it, else the rule the engine
    follows (checked against its defence output, tools/tests/test_unit_safety.py): 1.5 on forest / mountain /
    water with Archery / Climbing / Aquatism outside our cities; in our own city 1.5 (walls 4) for the units with
    Fortify (warrior, rider, knight, defender, archer), 1.0 for the others; 1.0 elsewhere.

Damage to a tile is the most the attackers that can reach it could deal in one enemy turn, one attack each,
strongest first, the defender's health falling after each hit (lower health defends worse, as in the game). A mind
bender next to the tile converts the unit: counted as lethal. It errs toward overestimating: two attackers may
need the same tile to stand on, and every hidden-from-us enemy tech (Climbing, roads) is assumed known.

API (other tasks call these):
    threat_map(turn, me=None) -> ThreatMap
    ThreatMap.damage(x, y, kind, hp, max_hp, bonus=None) -> int   most damage there against that defender
    ThreatMap.grid() -> int array [x][y]: damage against the own unit standing there, else a full-health warrior
    ThreatMap.attackers_at(x, y) -> list[Attacker]
    own_units(turn, me=None) -> list[OwnUnit]
    lethal_for(unit, threat, x=None, y=None) -> bool      (x, y): a destination instead of the unit's own tile
    exempt(threat, x, y) -> bool       in / next to an own city under attack, or standing on a village / enemy city
    exposed_units(turn, threat=None) -> list[dict]       own units with their damage, lethal and exempt flags
    unsafe_moves(turn, legal, threat=None) -> bool array over `legal` (translated legal actions, arena_bot format):
        True for a MOVE that ends its unit on a lethal tile for no gain (not a village or enemy city, not our
        city or next to one under attack) when its current tile is not lethal already
    safe_mask(turn, legal, threat=None) -> ~unsafe_moves
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import List, Optional, Sequence

import numpy as np

from tools import arena_bot as ab
from pol_env.Tribes.py.polybots_extra import threat as th

# Units whose Fortify skill gives them the city bonus (engine defence output: in an own city 1.5, walled 4).
FORTIFIERS = frozenset((2, 3, 4, 5, 9))  # warrior, rider, knight, defender, archer
BONUS_NONE, BONUS_TERRAIN, BONUS_CITY, BONUS_WALL = 10, 15, 15, 40  # the engine's defence output: tenths
DEFAULT_STATS = (20, 20, 100)  # an unknown kind fights as a warrior
WARRIOR = 2


def attack_damage(att_kind: int, att_hp: int, att_max: int, def_kind: int, def_hp: int, def_max: int,
                  bonus: int) -> int:
    """Damage one attack deals (shown-health scale, warrior 10), uncapped: polybots-engine combat.rs `battle` as
    tools/arena_bot.battle computes it, on plain numbers. `bonus` is the defender's defence bonus in tenths (10 =
    none, 15, 40). Boost and tentacle effects are ignored, as there."""
    a = ab.UNIT_STATS.get(int(att_kind), DEFAULT_STATS)
    d = ab.UNIT_STATS.get(int(def_kind), DEFAULT_STATS)
    if att_hp <= 0 or def_hp <= 0 or bonus <= 0 or a[0] <= 0:
        return 0
    ah, dh, amax, dmax = 10 * int(att_hp), 10 * int(def_hp), 10 * max(1, int(att_max)), 10 * max(1, int(def_max))
    atk, de = a[0] * 10, d[1] * int(bonus)
    af, df = ah * atk * 100 // amax, de * dh * 100 // dmax
    if af + df <= 0:
        return 0
    return ab._round_damage(atk * af * 450 // ((af + df) * 1000)) // 10


@dataclass(frozen=True)
class Attacker:
    x: int
    y: int
    kind: int
    hp: int
    max_hp: int
    converts: bool  # a mind bender: its attack converts the unit


@dataclass(frozen=True)
class OwnUnit:
    x: int
    y: int
    kind: int
    hp: int
    max_hp: int
    moved: bool
    attacked: bool


def _viewer(turn) -> int:
    return int(turn.scalars[list(turn.names["scalar_fields"]).index("viewer")])


class ThreatMap:
    """The visible enemy's attack reach next turn, from one seat's own view (see the module docstring)."""

    def __init__(self, turn, me: Optional[int] = None):
        self.turn = turn
        self.me = _viewer(turn) if me is None else int(me)
        self.p = ab.planes(turn)
        self.size = s = self.p.size
        b = self.board = th.Board(SimpleNamespace(turn=turn, me=self.me))
        g = b.g
        stands, covers = b.reach(enemy_side=True)
        self.attackers: List[Attacker] = []
        rows, reach_any = [], 0
        hp_g = self.p["unit_health"]
        for bit, kind, stand, cover in zip(b.enemy.bits, b.enemy.kinds, stands, covers):
            reach_any |= stand
            if not cover:
                continue
            t = g.tile(bit)
            x, y = t % s, t // s
            self.attackers.append(Attacker(x, y, int(kind), int(hp_g[x, y]), ab.max_health(turn, self.p, x, y),
                                           int(kind) in th.CONVERTERS))
            rows.append(cover)
        # cover[k, x, y]: attacker k can hit tile (x, y) next turn
        self.cover = (g.unpack(rows).reshape(len(rows), s, s).transpose(0, 2, 1).astype(bool) if rows
                      else np.zeros((0, s, s), bool))
        self.reach_any = reach_any
        dil = g.dil
        city_under_attack = b.own_city & (reach_any | dil(b.enemy.mask))
        self._own_city = g.unpack([b.own_city]).reshape(s, s).T.astype(bool)
        # a village or an enemy city (explored): a unit standing there captures it next turn
        capture = ((self.p["improvement"] == ab.IMPROVEMENT_CITY) & (self.p["explored"] == 1) & ~self._own_city)
        self._exempt = g.unpack([dil(city_under_attack)]).reshape(s, s).T.astype(bool) | capture
        self._terrain_own = g.unpack([b.terrain_own]).reshape(s, s).T.astype(bool)
        self._wall = g.unpack([b.wall]).reshape(s, s).T.astype(bool)
        defence = getattr(turn, "defence", None)
        self._engine_defence = None
        if defence is not None and np.asarray(defence).size == s * s:
            self._engine_defence = np.asarray(defence).reshape(s, s).T  # [x][y]

    # -- queries -------------------------------------------------------------------------------------------

    def attackers_at(self, x: int, y: int) -> List[Attacker]:
        return [a for k, a in enumerate(self.attackers) if self.cover[k, x, y]]

    def threatened(self, x: int, y: int) -> bool:
        return bool(self.cover[:, x, y].any()) if len(self.attackers) else False

    def bonus(self, x: int, y: int, kind: int, use_engine: bool = True) -> int:
        """Our unit's defence bonus (tenths) on tile (x, y): the engine's defence output for a unit standing there
        if the turn has it, else the rule (module docstring)."""
        if use_engine and self._engine_defence is not None and int(self.p["unit_kind"][x, y]) == int(kind) \
                and int(self.p["unit_owner"][x, y]) == self.me and int(self._engine_defence[x, y]) > 0:
            return int(self._engine_defence[x, y])
        if self._own_city[x, y]:
            if int(kind) not in FORTIFIERS:
                return BONUS_NONE
            return BONUS_WALL if self._wall[x, y] else BONUS_CITY
        return BONUS_TERRAIN if self._terrain_own[x, y] else BONUS_NONE

    def damage(self, x: int, y: int, kind: int, hp: int, max_hp: int, bonus: Optional[int] = None) -> int:
        """Most damage the attackers that reach (x, y) deal to that defender in one turn (strongest hit first, the
        defender's health falling after each); a converter in reach counts as the defender's whole health."""
        hp = int(hp)
        if hp <= 0 or not self.attackers:
            return 0
        att = self.attackers_at(x, y)
        if not att:
            return 0
        if any(a.converts for a in att):
            return hp
        bonus = self.bonus(x, y, kind) if bonus is None else int(bonus)
        left, total = hp, 0
        pool = list(att)
        while pool and left > 0:
            hits = [attack_damage(a.kind, a.hp, a.max_hp, kind, left, max_hp, bonus) for a in pool]
            i = int(np.argmax(hits))
            if hits[i] <= 0:
                break
            total += hits[i]
            left -= hits[i]
            pool.pop(i)
        return int(total)

    def grid(self) -> np.ndarray:
        """[x][y] damage: against the own unit standing on the tile, else against a full-health warrior there."""
        s, p = self.size, self.p
        out = np.zeros((s, s), np.int32)
        if not self.attackers:
            return out
        for x, y in zip(*np.nonzero(self.cover.any(axis=0))):
            x, y = int(x), int(y)
            k = int(p["unit_kind"][x, y])
            if k > 0 and int(p["unit_owner"][x, y]) == self.me:
                out[x, y] = self.damage(x, y, k, int(p["unit_health"][x, y]), ab.max_health(self.turn, p, x, y))
            else:
                out[x, y] = self.damage(x, y, WARRIOR, 10, 10)
        return out

    def exempt(self, x: int, y: int) -> bool:
        return bool(self._exempt[x, y])


def threat_map(turn, me: Optional[int] = None) -> ThreatMap:
    return ThreatMap(turn, me)


def own_units(turn, me: Optional[int] = None) -> List[OwnUnit]:
    me = _viewer(turn) if me is None else int(me)
    p = ab.planes(turn)
    ex = p["explored"] == 1
    out = []
    for x, y in zip(*np.nonzero(ex & (p["unit_kind"] > 0) & (p["unit_owner"] == me))):
        x, y = int(x), int(y)
        out.append(OwnUnit(x, y, int(p["unit_kind"][x, y]), int(p["unit_health"][x, y]),
                           ab.max_health(turn, p, x, y), int(p["unit_moved"][x, y]) == 1,
                           int(p["unit_attacked"][x, y]) == 1))
    return out


def lethal_for(unit, threat: ThreatMap, x: Optional[int] = None, y: Optional[int] = None) -> bool:
    """Whether the visible enemy could kill `unit` (an OwnUnit, or any object with kind, hp, max_hp, x, y) on its
    tile, or on (x, y) if given, next turn."""
    tx, ty = (unit.x, unit.y) if x is None else (int(x), int(y))
    if unit.hp <= 0:
        return False
    # a unit moving elsewhere loses the engine's defence reading of its current tile: use the rule there
    bonus = threat.bonus(tx, ty, unit.kind, use_engine=(tx, ty) == (unit.x, unit.y))
    return threat.damage(tx, ty, unit.kind, unit.hp, unit.max_hp, bonus) >= unit.hp


def exempt(threat: ThreatMap, x: int, y: int) -> bool:
    return threat.exempt(x, y)


def exposed_units(turn, threat: Optional[ThreatMap] = None) -> List[dict]:
    """Every own unit with the damage the visible enemy could deal it on its tile next turn: {x, y, kind, hp,
    max_hp, damage, lethal, exempt, moved}."""
    threat = threat_map(turn) if threat is None else threat
    out = []
    for u in own_units(turn, threat.me):
        dmg = threat.damage(u.x, u.y, u.kind, u.hp, u.max_hp)
        out.append({"x": u.x, "y": u.y, "kind": u.kind, "hp": u.hp, "max_hp": u.max_hp, "damage": int(dmg),
                    "lethal": bool(u.hp > 0 and dmg >= u.hp), "exempt": threat.exempt(u.x, u.y), "moved": u.moved})
    return out


def unsafe_moves(turn, legal: Sequence[dict], threat: Optional[ThreatMap] = None) -> np.ndarray:
    """Per translated legal action: True for a MOVE that ends its unit on a tile where the visible enemy could kill
    it next turn, for no gain: the destination is not a village or an enemy city (a capture next turn), not our
    city or next to one an enemy can reach (defending), and the unit's current tile is not lethal already (then
    moving is no worse). Every other action (attacks, captures, END_TURN, ...) is never flagged."""
    out = np.zeros(len(legal), bool)
    if not any(a.get("type") == "MOVE" for a in legal):
        return out
    threat = threat_map(turn) if threat is None else threat
    if not threat.attackers:
        return out
    units = {(u.x, u.y): u for u in own_units(turn, threat.me)}
    src_lethal: dict = {}
    for i, a in enumerate(legal):
        if a.get("type") != "MOVE":
            continue
        u = units.get((int(a.get("src_x", -1)), int(a.get("src_y", -1))))
        if u is None:
            continue
        dx, dy = int(a["dst_x"]), int(a["dst_y"])
        if not threat.threatened(dx, dy) or threat.exempt(dx, dy):
            continue
        key = (u.x, u.y)
        if key not in src_lethal:
            src_lethal[key] = lethal_for(u, threat)
        if src_lethal[key]:
            continue
        out[i] = lethal_for(u, threat, dx, dy)
    return out


def safe_mask(turn, legal: Sequence[dict], threat: Optional[ThreatMap] = None) -> np.ndarray:
    return ~unsafe_moves(turn, legal, threat)
