"""Play-time unit safety: veto our unit MOVEs onto tiles where the enemy units we can see could kill the unit next
turn, for no gain (CHANGELOG 122). No retraining and no contract change: nothing here runs unless a tool's
`--unit-safety` flag is given (tools/real_game_bot.py, tools/evaluate_polybots.py, tools/search_extras.py), so
existing behaviour and results are unchanged with it off.

FAIRNESS (a hard rule): everything is computed from the acting seat's own fogged view, the `turn` engine_fast gives
the player to move (its tile planes and its legal moves), and only from the tiles it has explored. Nothing reads the
other seat's view, the true state, the game's history or a saved state. An enemy unit under fog does not exist for
the filter (`SafetyView` takes the enemy units from threat.Board, which masks every plane with `explored`, and
asserts it). The per-game loss counter (`LethalMoveTracker`) reads the same seat's own views only.

The model is the existing one, not a new one:
  * where each visible enemy unit could attack next turn: polybots_extra/threat.py's movement model (Board.reach for
    the enemy side: full movement, terrain, roads, zone of control, our units blocking, dash then range); the enemy
    is assumed to know every tile and to have Climbing, so it errs toward more threat;
  * how much each hit does: combat_shaping.attack_damage (the game's formula on the public unit cards), with our
    unit's defence bonus at the tile (own city 1.5, walled 4, for units that get the city bonus; terrain 1.5 with its
    tech: threat.py's defence model), the hits applied one after another, strongest first, as
    combat_shaping.killable_next_turn does (no retaliation, splash, healing or poison).

A MOVE is lethal when that damage at its destination >= the unit's HP (a move does not change HP). A lethal MOVE is
vetoed unless it gains something or the unit has nothing better:
  * capture: it enters a village or an enemy city tile;
  * defence: it ends on one of our cities (the city tile itself) that a visible enemy unit could step onto or attack
    next turn (a unit next to a city does not stop its capture, so next to is no reason);
  * attack_setup: the unit can still attack after the move (a dash unit that has not attacked, and a fight can start
    this turn) and from the destination its own attack would kill a visible enemy unit, or reach a visible enemy
    unit standing in an enemy city (a push on a garrisoned city, the way capitals are taken);
  * no_worse / no_safe_option: the unit's own tile is lethal and none of its legal MOVEs is safe, so it is trapped
    whatever it does: the policy's choice is left ("no_worse" when the destination is no more dangerous than where
    it stands, "no_safe_option" when it is). A unit on a lethal tile with a safe MOVE is not trapped: its lethal
    MOVEs (no more dangerous or not) are vetoed. A unit on a safe tile always has a safe option, staying where it is
    (by any other action), so its lethal MOVEs are vetoed even when all of them are lethal.
Only MOVEs are vetoed: attacks, captures, builds, trains, research, END_TURN and every other kind are never touched.

When the policy's choice is vetoed, the policy is asked again with every vetoed legal action masked out:
  * if the vetoed unit stands on a lethal tile and has a safe MOVE, among that unit's safe MOVEs only (it escapes);
  * otherwise among all the rest: the highest-logit (argmax) or a fresh sample (sampled), which may be END_TURN or
    another unit's action.
The result is always one of the turn's legal moves (the policy's own choice if nothing else is left). The counts
say how each fallback went (`fallback_escape`, `fallback_next_best`, and `fallback_lethal` when the fallback is an
exempt lethal MOVE of another unit).

Known limits: the destination is judged on the view before the move, so enemy units the move itself would reveal
cannot count (fair, but a rider exploring forward can still walk into a unit it could not see); retaliation,
splash, healing, poison and combined kills by several of our units are not modelled; engine kinds missing from
arena_bot.UNIT_TO_OURS (naval units) count as warriors; only the engine kind "Move" is filtered (not "Disembark").
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Dict, Optional

import numpy as np

from pol_env.Tribes.py import combat_shaping as cs
from pol_env.Tribes.py.polybots_extra import threat as th
from tools import arena_bot as ab

MOVE = "Move"
# threat.py's defence model (checked there against the engine's defence output): these get no city bonus; the giant
# neither (checked here against the engine's attack previews), nor the catapult (no fortify on its public card)
NO_CITY_BONUS = frozenset({"SWORDMAN", "MIND_BENDER", "CLOAK", "SUPERUNIT", "CATAPULT"})
# combat_shaping.UNIT_COMBAT gives the cloak attack 0; the engine's is 2 (arena_bot.UNIT_STATS 38), the dagger's
ATTACK_AS = {"CLOAK": "DAGGER"}
TERRAIN_DEFENCE = 1.5


def _viewer(turn) -> int:
    return int(ab._field(turn, "scalar_fields", turn.scalars, "viewer"))


def _kind_names(turn) -> Dict[int, str]:
    return {int(v): str(k) for k, v in turn.names["kinds"].items()}


@dataclass(frozen=True)
class Verdict:
    """What the filter says about one legal move. `reason`: "" (not a MOVE or no unit), "safe", "veto", or the
    exemption of a lethal MOVE ("capture", "defence", "attack_setup", "no_worse", "no_safe_option")."""
    lethal: bool = False
    veto: bool = False
    reason: str = ""
    damage_dst: int = 0
    damage_src: int = 0
    hp: int = 0


NOT_A_MOVE = Verdict()


class SafetyView:
    """The filter's model of one decision, built from the mover's own view `turn` only (see the module docstring)."""

    def __init__(self, turn):
        self.turn = turn
        self.me = me = _viewer(turn)
        self.size = s = int(turn.size)
        self.p = p = ab.planes(turn)
        # threat.Board reads ctx.turn and ctx.me only, and masks every plane with `explored` (our own fog)
        self.board = b = th.Board(SimpleNamespace(turn=turn, me=me))
        self.g = b.g
        explored = p["explored"] == 1
        stands, covers = b.reach(enemy_side=True)
        self.attackers = []  # (enemy unit dict for combat_shaping.attack_damage, bitboard of tiles it could attack)
        self.threat_any = self.reach_any = 0
        for (x, y), kind, stand, cover in zip(b.enemy.xy, b.enemy.kinds, stands, covers):
            # FAIRNESS: only enemy units on tiles our own view has explored (the engine hides the rest anyway)
            assert explored[x, y], "unit_safety: an enemy unit outside our explored tiles"
            self.reach_any |= stand
            if not cover:
                continue
            self.threat_any |= cover
            name = ab.UNIT_TO_OURS.get(int(kind), "WARRIOR")
            self.attackers.append(({"type": ATTACK_AS.get(name, name), "hp": int(p["unit_health"][x, y]),
                                    "maxHp": ab.max_health(turn, p, x, y), "x": x, "y": y}, cover))
        fields = list(turn.names["move_fields"])
        self._src_i, self._dst_i = fields.index("source"), fields.index("target")
        self.moves = np.asarray(turn.moves)
        kinds = _kind_names(turn)
        self.kinds = [kinds.get(int(m[0]), "") for m in self.moves]
        self._verdicts: Dict[int, Verdict] = {}
        self._damage: Dict[tuple, int] = {}
        self._unit_moves: Dict[int, list] = {}
        self._explored = explored
        self._safe_out: Dict[int, bool] = {}
        # a fight can start this turn (an ATTACK or BREAK_PEACE is legal, or we are at war with a known rival)
        self.can_fight = not th._attacks_blocked(turn, me, any(k in ("Attack", "BreakPeace") for k in self.kinds))

    # --- the model ---------------------------------------------------------------------------------------------

    def _bit(self, x: int, y: int) -> int:
        return 1 << self.g.bit(y * self.size + x)

    def own_unit(self, x: int, y: int) -> Optional[dict]:
        p = self.p
        if not (self._explored[x, y] and int(p["unit_kind"][x, y]) > 0 and int(p["unit_owner"][x, y]) == self.me):
            return None
        return {"type": ab.UNIT_TO_OURS.get(int(p["unit_kind"][x, y]), "WARRIOR"), "kind": int(p["unit_kind"][x, y]),
                "hp": int(p["unit_health"][x, y]), "maxHp": ab.max_health(self.turn, self.p, x, y), "x": x, "y": y}

    def defence_bonus(self, unit: dict, x: int, y: int) -> float:
        bit, b = self._bit(x, y), self.board
        if b.own_city & bit:
            if unit["type"] in NO_CITY_BONUS:
                return 1.0
            return cs.CITY_WALL_DEFENCE_BONUS if b.wall & bit else cs.CITY_DEFENCE_BONUS
        return TERRAIN_DEFENCE if b.terrain_own & bit else 1.0

    def damage(self, unit: dict, x: int, y: int, without: Optional[tuple] = None) -> int:
        """The most damage the visible enemy units that could attack (x, y) next turn deal to `unit` standing there:
        their hits one after another, strongest first (combat_shaping.killable_next_turn's order), not stopping at
        the kill, so a larger number means more danger. `without`: the (x, y) of an enemy unit left out (killed)."""
        key = (unit["type"], unit["hp"], unit["maxHp"], x, y, without)
        hit = self._damage.get(key)
        if hit is not None:
            return hit
        bit = self._bit(x, y)
        pending = [a for a, cover in self.attackers if cover & bit and (a["x"], a["y"]) != without]
        bonus = self.defence_bonus(unit, x, y)
        hp, total = float(unit["hp"]), 0
        while pending:
            left = max(hp, 0.0)
            best = max(pending, key=lambda a: cs.attack_damage(a, unit, left, bonus))
            dmg = cs.attack_damage(best, unit, left, bonus)
            if dmg <= 0:
                break
            hp -= dmg
            total += dmg
            pending.remove(best)
        self._damage[key] = total
        return total

    def lethal_at(self, unit: dict, x: int, y: int) -> bool:
        return self.damage(unit, x, y) >= int(unit["hp"])

    def _xy(self, tile: int):
        return int(tile) % self.size, int(tile) // self.size

    def _moves_of(self, src: int) -> list:
        out = self._unit_moves.get(src)
        if out is None:
            out = self._unit_moves[src] = [i for i, k in enumerate(self.kinds)
                                           if k == MOVE and int(self.moves[i][self._src_i]) == src]
        return out

    def _enters_city(self, x: int, y: int) -> bool:
        """A village (a city improvement nobody rules) or an enemy city, on a tile we have explored."""
        if not self._explored[x, y] or int(self.p["improvement"][x, y]) != ab.IMPROVEMENT_CITY:
            return False
        return not (self.board.own_city & self._bit(x, y))

    def _defends(self, x: int, y: int) -> bool:
        """On one of our cities (the city tile itself) that a visible enemy unit could step onto or attack next
        turn."""
        bit = self._bit(x, y)
        return bool(bit & self.board.own_city & (self.threat_any | self.reach_any))

    def enemy_defence_bonus(self, enemy: dict, x: int, y: int) -> float:
        """A visible enemy unit's defence bonus at (x, y): its city (1.5, walled 4, as for ours), else terrain as if
        it had every tech (threat.Board.terrain_any), so our attack is judged on the weak side."""
        bit, b = self._bit(x, y), self.board
        if b.enemy_city & bit:
            if enemy["type"] in NO_CITY_BONUS:
                return 1.0
            return cs.CITY_WALL_DEFENCE_BONUS if b.wall & bit else cs.CITY_DEFENCE_BONUS
        return TERRAIN_DEFENCE if b.terrain_any & bit else 1.0

    def _attack_setup(self, unit: dict, sx: int, sy: int, dx: int, dy: int, hp: int) -> bool:
        """The unit can still attack after this move and its attack from (dx, dy) gains something: it would kill a
        visible enemy unit, or reach a visible enemy unit standing in an enemy city (see the module docstring)."""
        if not self.can_fight:
            return False
        _move, rng, dash = th.MOVE_RANGE.get(int(unit["kind"]), th.DEFAULT_MOVE_RANGE)
        if not dash or int(self.p["unit_attacked"][sx, sy]):
            return False
        name = unit["type"]
        att = {"type": ATTACK_AS.get(name, name), "hp": hp, "maxHp": unit["maxHp"]}
        b = self.board
        for (ex, ey) in b.enemy.xy:
            if max(abs(ex - dx), abs(ey - dy)) > rng:
                continue
            if b.enemy_city & self._bit(ex, ey):
                return True
            ename = ab.UNIT_TO_OURS.get(int(self.p["unit_kind"][ex, ey]), "WARRIOR")
            enemy = {"type": ename, "hp": int(self.p["unit_health"][ex, ey]),
                     "maxHp": ab.max_health(self.turn, self.p, ex, ey)}
            if cs.attack_damage(att, enemy, None, self.enemy_defence_bonus(enemy, ex, ey)) >= enemy["hp"]:
                return True
        return False

    def has_safe_move(self, src: int) -> bool:
        """Whether the unit on tile `src` has a legal MOVE onto a tile the model calls safe."""
        out = self._safe_out.get(src)
        if out is None:
            sx, sy = self._xy(src)
            unit = self.own_unit(sx, sy)
            out = unit is not None and any(
                self.damage(unit, *self._xy(int(self.moves[i][self._dst_i]))) < int(unit["hp"])
                for i in self._moves_of(src))
            self._safe_out[src] = out
        return out

    def source_of(self, index: int) -> int:
        return int(self.moves[int(index)][self._src_i])

    # --- verdicts ------------------------------------------------------------------------------------------------

    def verdict(self, index: int) -> Verdict:
        index = int(index)
        v = self._verdicts.get(index)
        if v is None:
            v = self._verdicts[index] = self._judge(index)
        return v

    def lethal_move(self, index: int) -> bool:
        """Whether legal move `index` is a MOVE onto a tile the model calls lethal (exemptions not applied)."""
        return self.verdict(index).lethal

    def _judge(self, index: int) -> Verdict:
        if not 0 <= index < len(self.kinds) or self.kinds[index] != MOVE:
            return NOT_A_MOVE
        src, dst = int(self.moves[index][self._src_i]), int(self.moves[index][self._dst_i])
        if src < 0 or dst < 0:
            return NOT_A_MOVE
        sx, sy = self._xy(src)
        dx, dy = self._xy(dst)
        unit = self.own_unit(sx, sy)
        if unit is None:
            return NOT_A_MOVE
        hp = int(unit["hp"])
        d_dst = self.damage(unit, dx, dy)
        if d_dst < hp:
            return Verdict(False, False, "safe", d_dst, 0, hp)
        d_src = self.damage(unit, sx, sy)

        def lethal(reason, veto=False):
            return Verdict(True, veto, reason, d_dst, d_src, hp)

        if self._enters_city(dx, dy):
            return lethal("capture")
        if self._defends(dx, dy):
            return lethal("defence")
        if self._attack_setup(unit, sx, sy, dx, dy, hp):
            return lethal("attack_setup")
        if d_src >= hp and not self.has_safe_move(src):  # trapped: every way it can go is lethal
            return lethal("no_worse" if d_dst <= d_src else "no_safe_option")
        return lethal("veto", veto=True)

    def vetoed(self, index: int) -> bool:
        return self.verdict(index).veto


def view_of(turn) -> SafetyView:
    """The SafetyView of a turn, built once per turn object (and again if its tiles or moves are replaced)."""
    cached = turn.__dict__.get("_unit_safety") if hasattr(turn, "__dict__") else None
    if cached is not None and cached[0] is turn.tiles and cached[1] is turn.moves:
        return cached[2]
    view = SafetyView(turn)
    if hasattr(turn, "__dict__"):
        turn.__dict__["_unit_safety"] = (turn.tiles, turn.moves, view)
    return view


def is_move(turn, index: int) -> bool:
    return _kind_names(turn).get(int(np.asarray(turn.moves)[int(index)][0]), "") == MOVE


class UnitSafety:
    """The filter for one seat. `filter_gid` is PolicySeat's hook (polybots_env.PolicySeat.guard); `veto_played` is the
    turn search's final check on a planned move (tools/search_polybots.py). Counts per game in `counts`."""

    KEYS = ("vetoes", "lethal_kept", "no_fallback", "fallback_escape", "fallback_next_best", "fallback_lethal")

    def __init__(self):
        self.counts = {k: 0 for k in self.KEYS}

    def take_counts(self) -> dict:
        out, self.counts = dict(self.counts), {k: 0 for k in self.KEYS}
        return out

    def verdict(self, turn, index: int) -> Verdict:
        if not is_move(turn, index):  # cheap: only a MOVE builds the model
            return NOT_A_MOVE
        return view_of(turn).verdict(index)

    def vetoed(self, turn, index: int) -> bool:
        return self.verdict(turn, index).veto

    def veto_played(self, turn, index: int) -> bool:
        """The final check on a move about to be played: True (counted) if it is vetoed."""
        v = self.verdict(turn, index)
        if v.veto:
            self.counts["vetoes"] += 1
        elif v.lethal:
            self.counts["lethal_kept"] += 1
        return v.veto

    def filter_gid(self, turn, tr, enc, gid: int, act) -> int:
        """PolicySeat's hook: the policy chose global action id `gid` (with `act` on the encoding `enc` of the
        translation `tr` of `turn`). Returns `gid` unless its arena move is a vetoed MOVE; then the policy's choice
        among the legal actions that are not vetoed (act called again with them masked out): among the vetoed
        unit's safe MOVEs if it stands on a lethal tile and has one (it escapes), else among all of them."""
        raw = enc.id_to_raw.get(int(gid))
        if raw is None:
            return gid
        chosen = int(tr.arena_index[int(raw)])
        if not self.veto_played(turn, chosen):
            return gid
        view = view_of(turn)
        src, v = view.source_of(chosen), view.verdict(chosen)
        ids = np.asarray(enc.ids)
        valid = np.array(enc.valid, dtype=bool, copy=True)
        escape = np.zeros_like(valid)
        for j in np.flatnonzero(valid):
            r = enc.id_to_raw.get(int(ids[j]))
            if r is None:
                continue
            i = int(tr.arena_index[int(r)])
            vj = self.verdict(turn, i)
            if vj.veto:
                valid[j] = False
            elif vj.reason == "safe" and view.source_of(i) == src:
                escape[j] = True
        tiers = []
        if v.damage_src >= v.hp and escape.any():
            tiers.append(("fallback_escape", escape))
        if valid.any():
            tiers.append(("fallback_next_best", valid))
        for key, mask in tiers:
            try:
                new = int(act(enc.vec, enc.ids, mask, enc.feats))
            except RuntimeError:  # e.g. a snapshot whose catalog lacks every slot left (combat_selfplay.Snapshot.act)
                continue
            r = enc.id_to_raw.get(new)
            if r is None:
                continue
            nv = self.verdict(turn, int(tr.arena_index[int(r)]))
            if nv.veto:  # never: act picks among the slots of `mask`
                continue
            self.counts[key] += 1
            if nv.lethal and key == "fallback_next_best":
                self.counts["fallback_lethal"] += 1
            return new
        self.counts["no_fallback"] += 1
        return gid


def guard_seat(seat, guard: Optional[UnitSafety] = None) -> UnitSafety:
    """Turn the filter on for a polybots_env.PolicySeat; returns its guard."""
    seat.guard = guard if guard is not None else UnitSafety()
    return seat.guard


class SearchSafety:
    """The filter on f3 (tools/search_polybots.TurnSearchSeat with --worlds, and its subclasses). The search reads it
    through two hooks: `candidate_guard()` for every PolicySeat it builds (the candidates' imagined turns in the
    sampled worlds, read from our seat's own view there, and the unplanned argmax moves in the real game), and
    `veto_planned(turn, index)` on each planned move before it is played: a vetoed move drops the rest of the plan,
    which is then planned again, as a planned move that is not legal is. `real` counts what was vetoed in the real
    game (planned moves dropped and unplanned argmax moves replaced), `imagined` what the candidates' filter vetoed.

    `real_only=True` leaves the candidates' imagined turns unfiltered (no guard while planning) and keeps only the
    real-game checks. Filtering the imagined turns made f3 weaker on dev seeds 5001-5100 (diagnostic, 200 games
    each: 25.5% vs 42.5% against champion argmax, 32.0% vs 48.0% against champion:sample): the candidates' rollouts
    stop playing the aggressive lines that the search's value relies on."""

    def __init__(self, real_only: bool = False):
        self.real, self.imagined = UnitSafety(), UnitSafety()
        self.planning = False
        self.real_only = real_only

    def candidate_guard(self) -> Optional[UnitSafety]:
        if self.planning:
            return None if self.real_only else self.imagined
        return self.real

    def veto_planned(self, turn, index: int) -> bool:
        return self.real.veto_played(turn, index)

    def take_counts(self) -> dict:
        real, imagined = self.real.take_counts(), self.imagined.take_counts()
        return {**real, **{f"imagined_{k}": v for k, v in imagined.items()}}


def guard_search(search, real_only: bool = False) -> SearchSafety:
    """Turn the filter on for a turn-search seat (its class's own hooks; see SearchSafety)."""
    if not getattr(search, "worlds", 0):
        raise ValueError("unit safety on the turn search needs --worlds (the fair search, f3)")
    safety = search.unit_safety = SearchSafety(real_only)
    plan = search._plan_worlds  # the bound method of the whole class chain

    def plan_worlds(view):
        safety.planning = True
        try:
            return plan(view)
        finally:
            safety.planning = False

    search._plan_worlds = plan_worlds
    return safety


def guard_of(seat):
    """The filter a seat carries (UnitSafety or SearchSafety), or None; looks through wrappers (WorldDiagnostics)."""
    for s in (seat, getattr(seat, "seat", None)):
        if s is None:
            continue
        g = getattr(s, "unit_safety", None) or getattr(s, "guard", None)
        if g is not None:
            return g
    return None


# --- the per-game count of units lost after a lethal move ----------------------------------------------------------

class LethalMoveTracker:
    """Per game, for one seat, from that seat's own views only: its MOVEs onto tiles the model calls lethal
    (`lethal_moves`, judged when the move is played), those units still on such a tile when the seat ends its turn
    and still lethal there in its end-of-turn view (`lethal_at_end_turn`), and how many of those are gone at the
    seat's next decision, i.e. lost within the enemy's one turn (`lost_after_lethal_move`). With the filter off this
    measures the problem; with it on it should drop. `lethal_<reason>` and `lost_<reason>` split the moves and the
    losses by the filter's verdict on the move (veto: a move the filter vetoes, played because it was off; capture,
    defence, no_worse, no_safe_option: the exemptions)."""

    REASONS = ("veto", "capture", "defence", "attack_setup", "no_worse", "no_safe_option")

    def __init__(self, seat: int):
        self.seat = int(seat)
        self.error = ""  # set when the model fails on a turn: the tracker stops for the game (it never stops play)
        self.marked: Dict[int, tuple] = {}  # tile -> (unit kind, reason): our units moved onto a lethal tile this turn
        self.watch: Optional[Dict[int, tuple]] = None  # the same, left on a lethal tile at our end of turn
        self.lethal_moves = self.lethal_at_end = self.lost = 0
        self.reasons = {r: 0 for r in self.REASONS}
        self.lost_by = {r: 0 for r in self.REASONS}

    def _guarded(self, fn, *a):
        if self.error:
            return
        try:
            fn(*a)
        except Exception as exc:  # noqa: BLE001  (a measurement must never abort an evaluation)
            self.error = f"{type(exc).__name__}: {exc}"[:200]

    def own_decision(self, turn):
        """At each decision of the seat (call before it moves): settle the units watched over the enemy's turn."""
        self._guarded(self._own_decision, turn)

    def played(self, turn, index: int, kind: str):
        """The seat plays legal move `index` (of kind `kind`) on `turn`, its own view."""
        self._guarded(self._played, turn, index, kind)

    def _own_decision(self, turn):
        if self.watch is None or _viewer(turn) != self.seat:
            return
        p = ab.planes(turn)
        size = int(turn.size)
        for tile, (kind, reason) in self.watch.items():
            x, y = tile % size, tile // size
            if not (int(p["unit_kind"][x, y]) == kind and int(p["unit_owner"][x, y]) == self.seat):
                self.lost += 1
                self.lost_by[reason] = self.lost_by.get(reason, 0) + 1
        self.watch = None

    def _played(self, turn, index: int, kind: str):
        if kind == MOVE:
            view = view_of(turn)
            src = int(view.moves[index][view._src_i])
            dst = int(view.moves[index][view._dst_i])
            self.marked.pop(src, None)
            if view.lethal_move(index):
                self.lethal_moves += 1
                reason = view.verdict(index).reason
                self.reasons[reason] = self.reasons.get(reason, 0) + 1
                ux, uy = src % view.size, src // view.size
                self.marked[dst] = (int(view.p["unit_kind"][ux, uy]), reason)
        elif kind == "EndTurn":
            watch = {}
            if self.marked:
                view = view_of(turn)
                for tile, (ukind, reason) in self.marked.items():
                    x, y = tile % view.size, tile // view.size
                    unit = view.own_unit(x, y)
                    if unit is not None and unit["kind"] == ukind and view.lethal_at(unit, x, y):
                        watch[tile] = (ukind, reason)
            self.lethal_at_end += len(watch)
            self.watch, self.marked = (watch or None), {}

    def finish(self, game):
        """At the end of the game: settle a watch still open, from the seat's own view if the engine still shows it."""
        if self.watch is None or self.error:
            return
        try:
            for t in (game.turn(), game.other_turn()):
                if _viewer(t) == self.seat:
                    self._own_decision(t)
                    return
        except Exception:  # noqa: BLE001  (no view after the end: the watch is left unsettled)
            pass
        self.watch = None

    def row(self) -> dict:
        """The per-game counts; all None (and `lethal_tracker_error` set) if the model failed during the game."""
        out = {"lethal_moves": self.lethal_moves, "lethal_at_end_turn": self.lethal_at_end,
               "lost_after_lethal_move": self.lost, **{f"lethal_{r}": self.reasons.get(r, 0) for r in self.REASONS},
               **{f"lost_{r}": self.lost_by.get(r, 0) for r in self.REASONS}}
        if self.error:
            out = {k: None for k in out}
            out["lethal_tracker_error"] = self.error
        return out
