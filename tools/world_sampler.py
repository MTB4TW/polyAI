"""Sampled worlds for the turn search (tools/search_polybots.py --worlds N): game states built from our own view.

The fair turn search used to play its candidate turns in forks of the true game, so the hidden half of the board
(terrain under the clouds, the opponent's units and cities there, its stars and techs) took part. Here each fork is
instead a world built from what we can see:

  - every tile we have explored is copied from our view (Polytopia's fog is the unexplored tiles only: on an
    explored tile the game shows units and cities live), and so are our own stars, techs, units and cities;
  - the unexplored tiles, the enemy's hidden units and cities, its stars, techs and explored area, and the city and
    unit internals the view keeps to their owner, come from the sampler below.

The world is written as polybots-engine's own JSON checkpoint (`Game::export` / `Game::import`) and put in a slot
with `Batch.import_state`, which needs the patched engine of tools/engine_patches/ (docs/polybots-engine.md). The
checkpoint's frame (settings, players' fixed fields, the lighthouses, the shape of every record) comes from a dummy
game: a fresh reset with the same tribes, map preset and mode and a seed drawn by the sampler, so it carries nothing
of the real game. Its map is also the prior for the unexplored tiles.

The sampler reads only `OwnView`: our view and our legal moves, the public settings (tribes, map preset, mode),
the turn counts, our own city incomes and what we remember from earlier views (`ViewMemory`). The real game's
seed, its history and the other seat's view are not reachable through it (tools/tests/test_world_search.py).

Priors (all from our own position or from the rules of map generation, never from the true hidden state):
  - Unexplored tiles: the dummy map's terrain, resources, villages and lighthouses (ruins only where the view's ruin
    hint shows one, when the hint is shown at all). Explored tiles carry only the resources the view shows (one our
    tech does not show yet is absent from the world).
  - The enemy capital, if we have not seen it: on 11x11 Drylands the capitals start on two of the four quadrant
    centres (3,3), (8,3), (3,8), (8,8) (checked over 200 map seeds: the diagonal one 49% of the time, each other one
    26%). A centre we have explored without a city there is ruled out. A city we know of only through its border
    (the ruling city of a tile we see) is placed where the border says.
  - Enemy cities: as many as ours (symmetric prior), at least the ones we know of; extra ones on unexplored dummy
    villages, nearest the enemy capital first.
  - Enemy units: the units we saw that walked into the clouds stay near the tile we last saw them on (within
    reach, by turns since), with the health we saw. On top, as many units as needed to match our own unit count
    (symmetric prior), near the enemy cities in the fog, of the kinds we have seen the enemy use (warriors if none).
  - Enemy stars: what we had left at the end of our last turn (symmetric); enemy techs: its starting techs plus ours.
  - Enemy explored area: everything within two tiles of its cities and units in the world.
  - Hidden internals: enemy city population uniform in 0..level, no progress, production 1; unit health as the view
    shows it (tens: the view rounds health up), no status effects.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from types import SimpleNamespace

CITY, RUIN, LIGHTHOUSE = 1, 2, 47
FIELD, MOUNTAIN, FOREST = 3, 4, 5
WARRIOR = 2
NATURE = 255
NO_UPGRADE = 65535  # a named city's `upgrade`
REWARD_WALL, REWARD_PARK, REWARD_SUPER_UNIT, REWARD_WORKSHOP = 1, 2, 6, 3
QUADRANT_CENTRES = ((3, 3), (8, 3), (3, 8), (8, 8))  # 11x11 Drylands capitals (see the module docstring)
DIAGONAL_WEIGHT, SIDE_WEIGHT = 0.49, 0.255


class LeakError(RuntimeError):
    """The search asked for something only the true game knows."""


HIDDEN_PREVIEW_READS = {"turns": 0}  # real-game turns whose hidden previews the searcher asked for (diagnostic)


class _PreviewlessTurn(SimpleNamespace):
    """A real-game turn as OwnView hands it out: every field of the engine's turn but `previews`, which reads as zeros
    (same shape: no preview present on any move)."""

    def __init__(self, turn):
        fields = {k: v for k, v in vars(turn).items() if k != "previews"}
        super().__init__(**fields)
        real = np.asarray(getattr(turn, "previews", np.zeros((0, 4), dtype=np.int16)))
        object.__setattr__(self, "_had_previews", bool(real.size and np.any(real[:, 0] != 0)) if real.ndim == 2 else False)
        object.__setattr__(self, "_zeros", np.zeros(real.shape if real.ndim == 2 else (0, 4), dtype=np.int16))
        object.__setattr__(self, "_counted", False)

    @property
    def previews(self):
        if self._had_previews and not self._counted:
            object.__setattr__(self, "_counted", True)
            HIDDEN_PREVIEW_READS["turns"] += 1
        return self._zeros


class OwnView:
    """What the searcher may read of the real game: its own view and legal moves, the public settings and turn
    counts, its own city incomes. Anything else (the other seat's view, the history, the seed, the batch) raises."""

    _allowed = ("turn", "mover", "kind", "playing", "own_city_work", "own_progression", "settings", "turns_ended",
                "kills", "size", "seats", "decisions")

    def __init__(self, game):
        object.__setattr__(self, "_game", game)

    def turn(self):
        """Our view and legal moves, without the attack previews: the engine computes those on the true state (the
        defence bonus reads the enemy's techs and poison status, which our view does not show), so the searcher gets
        a turn whose previews are all zero (no preview present); reading them on a move that had one is counted in
        HIDDEN_PREVIEW_READS. The worlds' own previews (forks built from our view) are untouched."""
        return _PreviewlessTurn(self._game.turn())

    def mover(self) -> int:
        return self._game.mover()

    def kind(self, index: int) -> str:
        return self._game.kind(index)

    def playing(self) -> bool:
        return self._game.playing()

    @property
    def turns_ended(self) -> dict:
        return dict(self._game.turns_ended)

    @property
    def kills(self) -> dict:
        return dict(self._game.kills)

    @property
    def size(self) -> int:
        return int(self._game.size)

    @property
    def seats(self) -> list:
        return list(self._game.seats)

    @property
    def decisions(self) -> int:
        return int(self._game.decisions)

    @property
    def settings(self) -> dict:
        """The game's public settings: tribes by seat, map preset, mode, action limit (not the map seed)."""
        _seed, tribes, map_preset, mode, limit = self._game.reset_args
        return {"tribes": list(tribes), "map": int(map_preset), "mode": int(mode), "action_limit": int(limit)}

    def own_city_work(self) -> Optional[np.ndarray]:
        """The stars per turn each city gives the player to move (the game shows it on our own cities)."""
        b = self._game.batch
        if not hasattr(b, "city_work"):
            return None
        return np.asarray(b.city_work())[self._game.slot]

    def own_progression(self) -> Optional[np.ndarray]:
        """The player to move's progression row (`engine_fast.PROGRESSION`: units lost, start tile, the resource
        kinds its tech shows, its monuments and tasks): its own screen."""
        b = self._game.batch
        if not hasattr(b, "progression"):
            return None
        return np.asarray(b.progression())[self._game.slot]

    def __getattr__(self, name):
        raise LeakError(f"the world search may not read {name!r} of the real game")

    def __setattr__(self, name, value):
        raise LeakError(f"the world search may not write {name!r} of the real game")


def planes(turn) -> Dict[str, np.ndarray]:
    names = list(turn.names["tile_planes"])
    tiles = np.asarray(turn.tiles)
    return {n: tiles[i] for i, n in enumerate(names)}


def _field(turn, table: str, row, name: str) -> int:
    return int(row[list(turn.names[table]).index(name)])


def _cheb(a: int, b: int, size: int) -> int:
    return max(abs(a % size - b % size), abs(a // size - b // size))


def _bits(value: int) -> List[int]:
    return [b for b in range(15) if int(value) >> b & 1]


@dataclass
class SeenUnit:
    tile: int
    kind: int
    health: int  # the view's tens
    veteran: int
    kills: int
    turn: int  # the game turn it was last seen on
    exact: bool = False  # we watched it stop on this tile (it moved there from a tile we see)


@dataclass
class ViewMemory:
    """What the searcher remembers of its own earlier views in one game (updated at every one of its decisions)."""

    me: int = 0
    turn: int = -1
    visible: List[SeenUnit] = field(default_factory=list)  # enemy units in view at our last decision
    hidden: List[SeenUnit] = field(default_factory=list)  # enemy units that walked into the clouds
    kinds_seen: Dict[int, int] = field(default_factory=dict)  # enemy unit kinds ever seen, counts of sightings
    stars_left: Optional[int] = None  # our stars when we last ended a turn
    city_rewards: Dict[int, List[int]] = field(default_factory=dict)  # our cities' chosen rewards, by tile
    watched: List[Tuple[int, SeenUnit]] = field(default_factory=list)  # (from, unit at its stop) since our last view

    def watch(self, ours, row, kinds: dict) -> None:
        """An opponent move, seen from our own view at that moment (`ours`, our view during the opponent's turn).
        A human sees where an enemy unit standing on a tile they can see stops, also when it walks into the clouds;
        only such moves are recorded (a unit moving in the clouds is not seen)."""
        kind = kinds.get(int(row[0]), "")
        src, dst = int(row[1]), int(row[2])
        if kind != "Move" or src < 0 or dst < 0:
            return
        p = planes(ours)
        me = _field(ours, "scalar_fields", ours.scalars, "viewer")
        owner, unit = int(p["unit_owner"][src]), int(p["unit_kind"][src])
        if p["explored"][src] != 1 or unit <= 0 or owner in (0, me, NATURE):
            return
        now_turn = _field(ours, "scalar_fields", ours.scalars, "turn")
        self.watched.append((src, SeenUnit(dst, unit, int(p["unit_health"][src]), int(p["unit_veteran"][src]),
                                           int(p["unit_kills"][src]), now_turn, True)))

    def observe(self, turn) -> None:
        """Update from our view at one of our decisions."""
        p = planes(turn)
        size = int(turn.size)
        me = _field(turn, "scalar_fields", turn.scalars, "viewer")
        now_turn = _field(turn, "scalar_fields", turn.scalars, "turn")
        owner, kind = p["unit_owner"], p["unit_kind"]
        units = [SeenUnit(int(i), int(kind[i]), int(p["unit_health"][i]), int(p["unit_veteran"][i]),
                          int(p["unit_kills"][i]), now_turn)
                 for i in np.flatnonzero((kind > 0) & (owner != me) & (owner > 0) & (owner != NATURE))]
        self.me = me
        left, appeared = _match(self.visible, units, size, reach=3 if now_turn != self.turn else 0)
        if now_turn != self.turn and self.turn >= 0:
            # the opponent moved since: units we saw that are gone from view walked into the clouds (or died). Those
            # we watched stop on an unexplored tile are placed there exactly (the last stop of each watched unit).
            explored = p["explored"] == 1
            stops = {}
            for src, u in self.watched:
                prior = next((k for k, v in stops.items() if v.tile == src and v.kind == u.kind), None)
                if prior is not None:
                    stops.pop(prior)  # the same unit moved on
                stops[(src, len(stops))] = u
            for (src, _), u in stops.items():
                if explored[u.tile]:
                    continue  # it stopped where we see: in view (or gone)
                j = next((j for j, v in enumerate(left) if v.kind == u.kind and v.tile == src), None)
                if j is None:
                    j = next((j for j, v in enumerate(left) if v.kind == u.kind), None)
                if j is not None:
                    left.pop(j)
                u.turn = now_turn  # exact as of this turn; spreads out from here on later turns
                self.hidden.append(u)
            self.hidden += left
        self.watched = []
        # (within our own turn a unit that leaves the view was killed by us)
        # units in view that were not in view before: if we had lost one of that kind, it is no longer hidden
        self.hidden = _match_remove(self.hidden, appeared, size)
        for u in units:
            self.kinds_seen[u.kind] = self.kinds_seen.get(u.kind, 0) + 1
        self.visible = units
        self.turn = now_turn

    def played(self, turn, index: int) -> None:
        """Record one of our own moves (city rewards we chose; our stars when we end the turn)."""
        row = np.asarray(turn.moves)[int(index)]
        kinds = {int(v): str(k) for k, v in turn.names["kinds"].items()}
        kind = kinds.get(int(row[0]), "")
        if kind == "EndTurn":
            self.stars_left = _field(turn, "scalar_fields", turn.scalars, "stars")
        elif kind == "CityReward":
            tile = int(row[2]) if int(row[2]) >= 0 else int(row[1])
            self.city_rewards.setdefault(tile, []).append(int(row[3]))


def _match(before: Sequence[SeenUnit], after: Sequence[SeenUnit], size: int, reach: int):
    """Greedy nearest same-kind matching; returns (unmatched before, unmatched after). reach=0: any distance."""
    left = list(before)
    unmatched_after = []
    for u in after:
        best, dist = None, None
        for j, v in enumerate(left):
            if v.kind != u.kind:
                continue
            d = _cheb(v.tile, u.tile, size)
            if (reach == 0 or d <= reach) and (dist is None or d < dist):
                best, dist = j, d
        if best is None:
            unmatched_after.append(u)
        else:
            left.pop(best)
    return left, unmatched_after


def _match_remove(hidden: Sequence[SeenUnit], appeared: Sequence[SeenUnit], size: int):
    """Remove from `hidden` one same-kind unit per unit that appeared (nearest first)."""
    rest = list(hidden)
    for u in appeared:
        cands = [(j, _cheb(v.tile, u.tile, size)) for j, v in enumerate(rest) if v.kind == u.kind]
        if cands:
            rest.pop(min(cands, key=lambda c: c[1])[0])
    return rest


@dataclass
class World:
    """One sampled world: the checkpoint text and what was guessed (for diagnostics against the truth)."""

    checkpoint: str
    hidden_units: List[int]  # tiles of enemy units the sampler placed out of our sight
    capital: Optional[int]  # the enemy capital tile in the world
    capital_seen: bool
    enemy_stars: int
    view_tiles: np.ndarray = None  # our view of the world, checked against the real view (`check`)


class WorldSampler:
    """Builds worlds from an OwnView and a ViewMemory (see the module docstring)."""

    def __init__(self, ef, size: int, rules: Optional[str] = None, belief=None):
        """`belief` (optional): a learned model with predict(turn, memory) -> {"unit", "city", "capital"}, per-tile
        arrays for unexplored tiles (expected enemy units, P(enemy city), P(enemy capital)), from our view and
        memory only; it replaces the hand-written priors for those three (see `_sample`)."""
        self.ef, self.size = ef, int(size)
        self.belief = belief
        self._belief_key, self._belief_out = None, None
        self.scratch = ef.Batch(games=1, size=self.size, rules=rules)
        if not hasattr(self.scratch, "export_state"):
            raise SystemExit("--worlds needs the patched polybots-engine (Batch.export_state/import_state): see "
                             "tools/engine_patches/README.md")

    def template(self, settings: dict, seed: int) -> dict:
        self.scratch.reset([0], seeds=[int(seed)], tribes=list(settings["tribes"]), map=settings["map"],
                           mode=settings["mode"], action_limit=settings["action_limit"])
        return json.loads(self.scratch.export_state(0))

    def sample(self, view: OwnView, memory: ViewMemory, rng: np.random.Generator, truth: Optional[dict] = None,
               oracle: Sequence[str] = ()) -> World:
        """One world. With `oracle` (ORACLE ablations only, never a fair agent): the named hidden components are
        copied from `truth`, the real game's checkpoint (see `apply_oracle`)."""
        world = self._sample(view, memory, rng)
        if not oracle:
            return world
        return apply_oracle(world, truth, planes(view.turn()), oracle, self.size)

    def _sample(self, view: OwnView, memory: ViewMemory, rng: np.random.Generator) -> World:
        turn = view.turn()
        size, n = self.size, self.size * self.size
        p = planes(turn)
        me = _field(turn, "scalar_fields", turn.scalars, "viewer")
        settings = view.settings
        seats = list(range(1, len(settings["tribes"]) + 1))
        enemy = next(s for s in seats if s != me)
        cp = self.template(settings, int(rng.integers(1, 2 ** 31 - 1)))
        st = cp["game"]["state"]
        dummy = st["board"]["tiles"]
        explored = p["explored"] == 1
        bel = self._predict(turn, memory)
        prog = _progression(view.own_progression())
        revealed = prog.get("revealed_resources")

        # --- tiles ------------------------------------------------------------------------------------------
        altitude = {}
        for t in dummy:
            altitude.setdefault(int(t["terrain"]), int(t["altitude"]))
        tiles = []
        for i in range(n):
            t = copy.deepcopy(dummy[i])
            t.update(owner=0, capital_of=0, ruling_city={"x": -1, "y": -1}, unit=None, has_road=False,
                     has_route=False, explorers=[], effects=[], had_route=False)
            if explored[i]:
                terrain = int(p["terrain"][i])
                if terrain != int(t["terrain"]):
                    t["altitude"] = altitude.get(terrain, 2 if terrain == MOUNTAIN else 1)
                t["terrain"], t["climate"] = terrain, int(p["climate"][i])
                # what the view shows; where it shows none, a kind our tech does not show yet may be there (the
                # dummy's, if it has one of those kinds on the same terrain)
                shown = int(p["resource"][i])
                hidden_kind = (t["resource"] is not None and revealed is not None and terrain == int(dummy[i]["terrain"])
                               and not (revealed >> int(t["resource"]) & 1) and int(p["improvement"][i]) == 0)
                t["resource"] = shown if shown > 0 else (t["resource"] if hidden_kind else None)
                t["owner"], t["capital_of"] = int(p["owner"][i]), int(p["capital_of"][i])
                r = int(p["ruling_city"][i])
                t["ruling_city"] = {"x": r % size, "y": r // size} if r >= 0 else {"x": -1, "y": -1}
                t["has_road"], t["has_route"] = bool(p["road"][i]), bool(p["route"][i])
                t["effects"] = _bits(int(p["effects"][i]))
                t["explorers"] = [me]
                t["improvement"] = self._seen_improvement(p, i, me, memory, view, dummy[i], rng)
            else:
                m = t["improvement"]
                if m is not None and int(m["kind"]) == CITY:  # a dummy city or village: a plain village here
                    t["improvement"] = _village(m)
                elif m is not None and int(m["kind"]) == RUIN and p["ruin_hint"].any():
                    t["improvement"] = None
                if p["ruin_hint"][i]:
                    t["improvement"] = _ruin_like(dummy, t)
            tiles.append(t)

        # --- enemy cities in the fog ------------------------------------------------------------------------
        own_cities = [i for i in range(n) if _is_city(tiles[i]) and tiles[i]["owner"] == me]
        enemy_cities = [i for i in range(n) if _is_city(tiles[i]) and tiles[i]["owner"] == enemy]
        known = {int(p["ruling_city"][i]) for i in range(n)
                 if explored[i] and int(p["owner"][i]) == enemy and int(p["ruling_city"][i]) >= 0
                 and not explored[int(p["ruling_city"][i])]}
        capital = next((i for i in range(n) if explored[i] and int(p["capital_of"][i]) == enemy), None)
        capital_seen = capital is not None
        if capital is None:
            capital = (self._draw(bel["capital"], ~explored, rng) if bel is not None
                       else self._sample_capital(p, me, known, size, rng))
            # a known-by-border city at the sampled spot is the capital itself
        own_capital = next((i for i in range(n) if int(p["capital_of"][i]) == me), None)
        cap_level = int(p["improvement_level"][own_capital]) if own_capital is not None else 1
        placed = []
        if not capital_seen and capital is not None:
            self._place_city(tiles, capital, enemy, max(cap_level, 1), True, explored, rng, size)
            placed.append(capital)
        for j in sorted(known):
            if j not in placed:
                self._place_city(tiles, j, enemy, 1 + int(rng.integers(0, 2)), False, explored, rng, size)
                placed.append(j)
        want = max(len(own_cities), 1) - len(enemy_cities) - len(placed)
        if want > 0:
            sites = [i for i in range(n) if not explored[i] and tiles[i]["improvement"] is not None
                     and int(tiles[i]["improvement"]["kind"]) == CITY and int(tiles[i]["owner"]) == 0
                     and all(_cheb(i, j, size) >= 2 for j in placed + enemy_cities + own_cities)]
            if bel is not None:  # learned: any free unexplored land tile, drawn by P(city)
                sites = [i for i in range(n) if not explored[i] and int(tiles[i]["owner"]) == 0
                         and int(tiles[i]["terrain"]) in (FIELD, FOREST)
                         and all(_cheb(i, j, size) >= 2 for j in placed + enemy_cities + own_cities)]
                w = np.array([max(float(bel["city"][i]), 0.0) for i in sites]) + 1e-9
                order = list(rng.choice(len(sites), size=len(sites), replace=False, p=w / w.sum())) if sites else []
                sites = [sites[i] for i in order]
                want = min(want, int(round(float(np.clip(bel["city"], 0, 1)[~explored].sum()))) or want)
            else:
                sites.sort(key=lambda i: (_cheb(i, capital, size) if capital is not None else 0, rng.random()))
            for j in sites[:want]:
                self._place_city(tiles, j, enemy, 1, False, explored, rng, size)
                placed.append(j)
        enemy_cities = [i for i in range(n) if _is_city(tiles[i]) and tiles[i]["owner"] == enemy]

        # --- units ------------------------------------------------------------------------------------------
        units, effect_lists = [], []

        def add_unit(tile: int, owner: int, kind: int, health: int, veteran: int, kills: int, moved=False,
                     attacked=False, home: Optional[int] = None, effects: Sequence[int] = (), passenger=None):
            u = {"id": len(units) + 1, "leader": 0, "follower": 0, "owner": int(owner), "kind": int(kind),
                 "previous_turn_end_coordinates": _xy(tile, size), "coordinates": _xy(tile, size),
                 "home": _xy(home, size) if home is not None and home >= 0 else {"x": -1, "y": -1},
                 "passenger": passenger, "health": int(health), "promotion_level": int(bool(veteran)),
                 "xp": int(kills), "moved": bool(moved), "attacked": bool(attacked), "direction": 0,
                 "flipped": False, "created_turn": 0, "effects": len(effect_lists),
                 "is_temporary_explorer": False, "birth_climate": 0, "birth_climate_skin": 0}
            effect_lists.append([int(e) for e in effects])
            units.append(u)
            return len(units) - 1

        def nearest_city(tile, cities):
            return min(cities, key=lambda c: _cheb(c, tile, size)) if cities else None

        for i in np.flatnonzero(explored & (p["unit_kind"] > 0)):
            i = int(i)
            owner = int(p["unit_owner"][i])
            if owner == me:
                passenger = None
                if int(p["unit_passenger"][i]) > 0:
                    passenger = add_unit(i, me, int(p["unit_passenger"][i]), 100, 0, 0)
                node = add_unit(i, me, int(p["unit_kind"][i]), 10 * int(p["unit_health"][i]),
                                int(p["unit_veteran"][i]), int(p["unit_kills"][i]), bool(p["unit_moved"][i]),
                                bool(p["unit_attacked"][i]), int(p["unit_home"][i]),
                                _bits(int(p["unit_effects"][i])), passenger)
            else:
                node = add_unit(i, owner, int(p["unit_kind"][i]), 10 * int(p["unit_health"][i]),
                                int(p["unit_veteran"][i]), int(p["unit_kills"][i]),
                                home=nearest_city(i, enemy_cities) if owner == enemy else None)
            tiles[i]["unit"] = node
        free = [i for i in range(n) if not explored[i] and tiles[i]["unit"] is None
                and int(tiles[i]["terrain"]) in (FIELD, FOREST)]
        hidden_tiles = []
        now_turn = _field(turn, "scalar_fields", turn.scalars, "turn")
        kinds = sorted(memory.kinds_seen) or [WARRIOR]
        weights = np.array([memory.kinds_seen.get(k, 1) for k in kinds], dtype=float)
        if bel is not None:
            # learned: units we watched stop stay exact; every other free unexplored tile holds an enemy unit with
            # probability p["unit"] (the kind of the nearest remembered unit within its reach, else by sightings)
            for u in [u for u in memory.hidden if u.exact and now_turn == u.turn]:
                if u.tile in free:
                    free.remove(u.tile)
                    tiles[u.tile]["unit"] = add_unit(u.tile, enemy, u.kind, 10 * max(u.health, 1), u.veteran,
                                                     u.kills, home=nearest_city(u.tile, enemy_cities))
                    hidden_tiles.append(u.tile)
            rest = [u for u in memory.hidden if not (u.exact and now_turn == u.turn)]
            for i in list(free):
                if rng.random() >= float(np.clip(bel["unit"][i], 0.0, 1.0)):
                    continue
                near = [u for u in rest if _cheb(u.tile, i, size) <= 2 + 2 * max(0, now_turn - u.turn)]
                if near:
                    u = min(near, key=lambda u: _cheb(u.tile, i, size))
                    rest.remove(u)
                    kind, health, vet, kills = u.kind, 10 * max(u.health, 1), u.veteran, u.kills
                else:
                    kind = int(rng.choice(kinds, p=weights / weights.sum()))
                    health, vet, kills = _max_health(kind), 0, 0
                free.remove(i)
                tiles[i]["unit"] = add_unit(i, enemy, kind, health, vet, kills, home=nearest_city(i, enemy_cities))
                hidden_tiles.append(i)
        for u in (memory.hidden if bel is None else []):
            reach = 0 if u.exact and now_turn == u.turn else 2 + 2 * max(0, now_turn - u.turn)
            spot = _pick_near(free, u.tile, reach, size, rng)
            if spot is None:
                continue
            free.remove(spot)
            tiles[spot]["unit"] = add_unit(spot, enemy, u.kind, 10 * max(u.health, 1), u.veteran, u.kills,
                                           home=nearest_city(spot, enemy_cities))
            hidden_tiles.append(spot)
        ours = int(((p["unit_kind"] > 0) & (p["unit_owner"] == me)).sum())
        theirs = int(((p["unit_kind"] > 0) & (p["unit_owner"] == enemy) & explored).sum()) + len(hidden_tiles)
        anchors = [c for c in enemy_cities if not explored[c]] or enemy_cities
        for _ in range(max(0, ours - theirs) if bel is None else 0):
            if not anchors:
                break
            # on a hidden city first (a city usually has a unit at home), then around one
            city = anchors[int(rng.integers(len(anchors)))]
            spot = city if city in free else _pick_near(free, city, 2, size, rng)
            if spot is None:
                break
            free.remove(spot)
            kind = int(rng.choice(kinds, p=weights / weights.sum()))
            tiles[spot]["unit"] = add_unit(spot, enemy, kind, _max_health(kind), 0, 0, home=city)
            hidden_tiles.append(spot)

        # --- players ----------------------------------------------------------------------------------------
        players = st["players"]
        by_id = {int(pl["action"]["id"]): pl for pl in players}
        mine, theirs_pl = by_id[me], by_id[enemy]
        stars = _field(turn, "scalar_fields", turn.scalars, "stars")
        tech = sorted(int(x) for x in np.asarray(turn.tech) if int(x) >= 0)
        mine["action"]["currency"] = int(stars)
        mine["available_tech"] = tech
        enemy_stars = int(memory.stars_left) if memory.stars_left is not None else int(theirs_pl["action"]["currency"])
        theirs_pl["action"]["currency"] = enemy_stars
        theirs_pl["available_tech"] = sorted(set(int(x) for x in theirs_pl["available_tech"]) | set(tech))
        for pl in (mine, theirs_pl):
            pl["unlocked_tech_cache"] = []
            pl["capital_count_cache"] = 0
        scores = {_field(turn, "player_fields", row, "seat"): _field(turn, "player_fields", row, "score")
                  for row in np.asarray(turn.players)}
        for pid, pl in ((me, mine), (enemy, theirs_pl)):
            if pid in scores:
                pl["score"] = int(scores[pid])
            pl["cities"] = sum(1 for t in tiles if _is_city(t) and int(t["owner"]) == pid)
        if prog.get("start_tile", -1) >= 0:
            mine["start_tile"] = _xy(prog["start_tile"], size)
        elif own_capital is not None:
            mine["start_tile"] = _xy(own_capital, size)
        if "tasks" in prog:
            mine["action"]["tasks"] = prog["tasks"]
            mine["built_unique_improvements"] = prog["monuments"]
            mine["casualties"] = prog["units_lost"]
        if capital is not None:
            theirs_pl["start_tile"] = _xy(capital, size)
        met = enemy in scores
        mine["known_players"] = [enemy] if met else []
        theirs_pl["known_players"] = [me] if met else []

        # the enemy's explored area: within two tiles of its cities and units
        anchors = [i for i in range(n) if (int(tiles[i]["owner"]) == enemy and _is_city(tiles[i]))
                   or (tiles[i]["unit"] is not None and units[tiles[i]["unit"]]["owner"] == enemy)]
        for i in range(n):
            if any(_cheb(i, a, size) <= 2 for a in anchors):
                tiles[i]["explorers"] = sorted(set(tiles[i]["explorers"]) | {enemy})

        # a pending choice (a city's level-up reward) shows as legal moves that are all CityReward at one tile
        # (and Resign, which every menu offers)
        moves = np.asarray(turn.moves)
        reward, resign = int(turn.names["kinds"]["CityReward"]), int(turn.names["kinds"]["Resign"])
        st["pending_triggers"] = {"entries": []}
        rewards = moves[moves[:, 0] == reward] if len(moves) else moves
        if len(rewards) and np.isin(moves[:, 0], (reward, resign)).all():
            tile = int(rewards[0, 2]) if int(rewards[0, 2]) >= 0 else int(rewards[0, 1])
            st["pending_triggers"]["entries"] = [{"player": me, "opponent": 0, "kind": 1,
                                                   "coordinates": _xy(tile, size)}]

        st["board"]["tiles"] = tiles
        st["unit_graph"] = {"units": units, "effect_lists": effect_lists}
        st["current_turn"] = int(now_turn)
        st["current_player_index"] = next(k for k, pl in enumerate(players) if int(pl["action"]["id"]) == me)
        st["current_unit_id"] = len(units) + 1
        st["seeds"]["gameplay_seed"] = int(rng.integers(0, 2 ** 31 - 1))
        cp["decisions"] = 0
        cp["sightings"] = {str(s): [] for s in seats}
        cp["history"] = {str(s): {"ruins_seen": [], "snapshot_turn": 0, "scores": {}} for s in seats}
        return World(json.dumps(cp), hidden_tiles, capital, capital_seen, enemy_stars)

    # --- pieces -------------------------------------------------------------------------------------------------

    def _predict(self, turn, memory):
        """The belief model's prediction for this decision (computed once, shared by the worlds of one plan)."""
        if self.belief is None:
            return None
        key = (id(memory), np.asarray(turn.tiles).tobytes(), np.asarray(turn.scalars).tobytes(), len(memory.hidden))
        if key != self._belief_key:
            out = self.belief.predict(turn, memory)
            n = self.size * self.size
            self._belief_out = {k: np.asarray(out[k], dtype=float).reshape(n) for k in ("unit", "city", "capital")}
            self._belief_key = key
        return self._belief_out

    @staticmethod
    def _draw(p, mask, rng) -> Optional[int]:
        w = np.where(mask, np.clip(np.asarray(p, dtype=float), 0.0, None), 0.0)
        if w.sum() <= 0:
            w = mask.astype(float)
        if w.sum() <= 0:
            return None
        return int(rng.choice(len(w), p=w / w.sum()))

    def _seen_improvement(self, p, i, me, memory, view, dummy_tile, rng):
        kind = int(p["improvement"][i])
        if kind == 0:
            return None
        base = dummy_tile["improvement"] if dummy_tile["improvement"] is not None else _blank_improvement()
        m = copy.deepcopy(base)
        m.update(kind=kind, owner=0, founder=0)
        if kind != CITY:
            m.update(level=max(1, int(m.get("level", 1)) if int(base.get("kind", -1)) == kind else 1), name=None,
                     rewards=[], effects=[], upgrade=0, population=0, xp=0, border_size=0, production=0)
            if int(base.get("kind", -1)) != kind:
                m["production"] = 1 if kind == RUIN else 0
            return m
        owner = int(p["owner"][i])
        level = int(p["improvement_level"][i])
        if owner <= 0:  # a village
            return _village(m)
        rewards = []
        rewards += [REWARD_WALL] * int(p["city_wall"][i])
        rewards += [REWARD_PARK] * int(p["city_parks"][i])
        rewards += [REWARD_SUPER_UNIT] * int(p["city_super_units"][i])
        border = 1
        ruled = [j for j in range(len(p["ruling_city"])) if int(p["ruling_city"][j]) == i]
        if ruled:
            border = max(1, max(_cheb(i, j, self.size) for j in ruled))
        m.update(level=level, founded=0, base_score=0, border_size=border, upgrade=NO_UPGRADE,
                 name=f"City{i}", effects=[], connected_to_capital_of_player=0)
        if owner == me:
            chosen = [r for r in memory.city_rewards.get(i, []) if r not in (REWARD_WALL, REWARD_PARK,
                                                                             REWARD_SUPER_UNIT)]
            m["rewards"] = chosen + rewards
            m["population"] = int(p["city_population"][i])
            m["xp"] = int(p["city_progress"][i])
            m["connected_to_capital_of_player"] = int(p["city_connected"][i])
            work = view.own_city_work()
            capital = int(p["capital_of"][i]) == me
            production = 1 + chosen.count(REWARD_WORKSHOP)
            if work is not None and int(work[i]) > 0:
                # work = level + production - 1 (+1, the handicap, at the capital): turns.rs city_work
                production = int(work[i]) - level + 1 - int(capital)
            m["production"] = max(0, production)
        else:
            m["rewards"] = rewards
            m["population"] = int(rng.integers(0, max(level, 1)))
            m["xp"] = 0
            m["production"] = 1
        return m

    @staticmethod
    def _sample_capital(p, me, known, size, rng) -> Optional[int]:
        explored = p["explored"] == 1
        own = next((i for i in range(len(explored)) if int(p["capital_of"][i]) == me), None)
        centres = [y * size + x for x, y in QUADRANT_CENTRES if y * size + x < len(explored)]
        if size != 11 or own is None:
            centres = []
        cands, weights = [], []
        for c in centres:
            if c == own or explored[c]:
                continue
            cands.append(c)
            ox, oy = own % size, own // size
            diagonal = (c % size != ox) and (c // size != oy)
            weights.append(DIAGONAL_WEIGHT if diagonal else SIDE_WEIGHT)
        hinted = [c for c in cands if c in known]
        if hinted:  # a city we know of by its border at a capital site: that is the capital
            return hinted[int(rng.integers(len(hinted)))]
        if known and not cands:
            return sorted(known)[0]
        if not cands:
            fog = np.flatnonzero(~explored)
            if len(fog) == 0:
                return None
            if own is None:
                return int(rng.choice(fog))
            far = max(fog, key=lambda i: (_cheb(i, own, size), rng.random()))
            return int(far)
        w = np.asarray(weights, dtype=float)
        return int(cands[int(rng.choice(len(cands), p=w / w.sum()))])

    @staticmethod
    def _place_city(tiles, j, owner, level, capital, explored, rng, size):
        t = tiles[j]
        m = _blank_improvement()
        m.update(kind=CITY, level=int(level), population=int(rng.integers(0, max(int(level), 1))), production=1,
                 border_size=1, upgrade=NO_UPGRADE, name=f"City{j}")
        if capital and int(level) >= 2:
            m["rewards"] = [REWARD_WORKSHOP]
            m["production"] = 2
        t.update(terrain=FIELD, altitude=1, resource=None, improvement=m, owner=int(owner),
                 capital_of=int(owner) if capital else 0, ruling_city=_xy(j, size))
        for i in range(len(tiles)):
            if _cheb(i, j, size) <= 1 and not explored[i] and int(tiles[i]["owner"]) == 0:
                tiles[i]["owner"] = int(owner)
                tiles[i]["ruling_city"] = _xy(j, size)


TASK_KINDS = {1: ("Pacifist", "peaceful_turns"), 2: ("Genius", None), 3: ("Network", None), 4: ("Wealth", None),
              5: ("Killer", "kills"), 6: ("Metropolis", None), 7: ("Explorer", "explored_tiles"),
              8: ("ExploreLighthouses", None), 9: ("Convert", "conversions")}  # engine src/wire.rs TASKS


def _progression(row) -> dict:
    """Our progression row (engine_fast.PROGRESSION) as checkpoint fields; {} without the output."""
    if row is None:
        return {}
    row = [int(x) for x in row]
    out = {"units_lost": max(row[0], 0), "start_tile": row[1], "revealed_resources": row[2] if row[2] >= 0 else None,
           "monuments": [m for m in row[3:11] if m >= 0], "tasks": []}
    for k in range(10):
        kind, completed, counter = row[11 + 3 * k: 14 + 3 * k]
        if kind not in TASK_KINDS:
            continue
        name, key = TASK_KINDS[kind]
        task = {"type": name, "flags": {"started": True, "completed": bool(completed)}}
        if key is not None:
            task[key] = int(max(counter, 0))
        out["tasks"].append(task)
    return out


def _xy(tile: Optional[int], size: int) -> dict:
    if tile is None or tile < 0:
        return {"x": -1, "y": -1}
    return {"x": int(tile) % size, "y": int(tile) // size}


def _is_city(t) -> bool:
    m = t["improvement"]
    if m is None or int(m["kind"]) != CITY or int(t["owner"]) <= 0:
        return False
    r = t["ruling_city"]
    c = t["coordinates"]
    return r["x"] < 0 or (r["x"] == c["x"] and r["y"] == c["y"])


def _blank_improvement() -> dict:
    return {"kind": CITY, "owner": 0, "founder": 0, "level": 1, "founded": 0, "xp": 0, "population": 0,
            "production": 1, "base_score": 0, "border_size": 1, "upgrade": 0, "connected_to_capital_of_player": 0,
            "rewards": [], "effects": [], "name": None}


def _village(m) -> dict:
    v = _blank_improvement()
    v.update({k: m[k] for k in ("founder",) if k in m})
    return v


def _ruin_like(dummy, t) -> dict:
    for d in dummy:
        if d["improvement"] is not None and int(d["improvement"]["kind"]) == RUIN:
            return copy.deepcopy(d["improvement"])
    m = _blank_improvement()
    m.update(kind=RUIN, production=1, border_size=0)
    return m


def _pick_near(free: Sequence[int], centre: int, reach: int, size: int, rng) -> Optional[int]:
    """A free tile near `centre`: within `reach` if any (nearer ones likelier), else the nearest free tile."""
    if not free:
        return None
    d = np.array([_cheb(i, centre, size) for i in free])
    inside = np.flatnonzero(d <= reach)
    if len(inside):
        w = 1.0 / (1.0 + d[inside])
        return int(free[int(inside[int(rng.choice(len(inside), p=w / w.sum()))])])
    return int(free[int(np.argmin(d))])


# Max health in the rule data's tenths, for units the sampler invents (tools/arena_bot.UNIT_STATS has the rest).
def _max_health(kind: int) -> int:
    try:
        from tools import arena_bot as ab

        return int(ab.UNIT_STATS.get(int(kind), (0, 0, 100))[2])
    except Exception:  # pragma: no cover
        return 100


ORACLE_COMPONENTS = ("units", "cities", "terrain", "economy")


def apply_oracle(world: World, truth: dict, p: Dict[str, np.ndarray], components: Sequence[str], size: int) -> World:
    """ORACLE ablation: replace hidden components of a sampled world by the truth (the real game's checkpoint).

    units:   the enemy units on tiles we have not explored (the sampled ones there are removed), and the hidden
             internals of the ones we see (home city, effects, exact health)
    cities:  owner, capital and ruling city of unexplored tiles, cities there (with their territory), and the
             internals of every enemy city (population, progress, production, rewards); the enemy's start tile
    terrain: terrain, climate, altitude, roads, resources, villages and ruins of unexplored tiles, and resources on explored
             tiles that our tech does not show
    economy: the enemy's stars, techs, tasks, score and explored area"""
    bad = set(components) - set(ORACLE_COMPONENTS)
    if bad:
        raise ValueError(f"unknown oracle components {sorted(bad)}")
    cp = json.loads(world.checkpoint)
    st, ts = cp["game"]["state"], truth["game"]["state"]
    tiles, ttiles = st["board"]["tiles"], ts["board"]["tiles"]
    explored = p["explored"] == 1
    me = int(st["players"][st["current_player_index"]]["action"]["id"])
    enemy = next(int(pl["action"]["id"]) for pl in st["players"] if int(pl["action"]["id"]) not in (me, NATURE))
    units, effects = st["unit_graph"]["units"], st["unit_graph"]["effect_lists"]
    tunits, teffects = ts["unit_graph"]["units"], ts["unit_graph"]["effect_lists"]
    hidden = list(world.hidden_units)
    capital, capital_seen, stars = world.capital, world.capital_seen, world.enemy_stars

    def city(m):
        return m is not None and int(m["kind"]) == CITY

    if "terrain" in components:
        for i in range(len(tiles)):
            t, u = tiles[i], ttiles[i]
            if not explored[i]:
                for k in ("terrain", "climate", "altitude", "resource", "has_road", "has_route"):
                    t[k] = copy.deepcopy(u[k])
                if not city(t["improvement"]) and not city(u["improvement"]):
                    t["improvement"] = copy.deepcopy(u["improvement"])
            elif int(p["resource"][i]) == 0 and int(p["improvement"][i]) == 0:
                t["resource"] = copy.deepcopy(u["resource"])
    if "cities" in components:
        for i in range(len(tiles)):
            t, u = tiles[i], ttiles[i]
            if not explored[i]:
                for k in ("owner", "capital_of", "ruling_city"):
                    t[k] = copy.deepcopy(u[k])
                if city(t["improvement"]) or city(u["improvement"]):
                    t["improvement"] = copy.deepcopy(u["improvement"])
                    if city(u["improvement"]):
                        t["terrain"], t["altitude"] = u["terrain"], u["altitude"]
            elif city(u["improvement"]) and int(u["owner"]) == enemy and city(t["improvement"]):
                t["improvement"] = copy.deepcopy(u["improvement"])
        tp = next(pl for pl in ts["players"] if int(pl["action"]["id"]) == enemy)
        wp = next(pl for pl in st["players"] if int(pl["action"]["id"]) == enemy)
        wp["start_tile"] = copy.deepcopy(tp["start_tile"])
        wp["cities"] = sum(1 for t in tiles if city(t["improvement"]) and int(t["owner"]) == enemy
                           and (t["ruling_city"] == t["coordinates"] or t["ruling_city"]["x"] < 0))
        caps = [i for i, t in enumerate(ttiles) if int(t["capital_of"]) == enemy]
        capital = caps[0] if caps else None
        capital_seen = capital_seen or capital is None
    if "units" in components:
        for i in range(len(tiles)):
            if explored[i]:
                continue
            node = tiles[i]["unit"]
            if node is not None and int(units[node]["owner"]) != me:
                units[node]["health"] = 0  # the record stays in the arena as a dead unit (as the engine keeps them)
                tiles[i]["unit"] = None
        hidden = []
        next_id = max([int(u["id"]) for u in units] + [0]) + 1

        def copy_unit(node):
            nonlocal next_id
            u = copy.deepcopy(tunits[node])
            if u["passenger"] is not None:
                u["passenger"] = copy_unit(int(u["passenger"]))
            u["id"], next_id = next_id, next_id + 1
            effects.append(copy.deepcopy(teffects[int(u["effects"])]))
            u["effects"] = len(effects) - 1
            units.append(u)
            return len(units) - 1

        for i in range(len(tiles)):
            node = ttiles[i]["unit"]
            if node is None or int(tunits[node]["owner"]) != enemy:
                continue
            if explored[i]:  # a seen enemy unit: its hidden internals (home city, effects, exact health)
                w = tiles[i]["unit"]
                if w is not None and int(units[w]["kind"]) == int(tunits[node]["kind"]):
                    for k in ("home", "health", "moved", "attacked"):
                        units[w][k] = copy.deepcopy(tunits[node][k])
                    effects[int(units[w]["effects"])] = copy.deepcopy(teffects[int(tunits[node]["effects"])])
                continue
            tiles[i]["unit"] = copy_unit(int(node))
            hidden.append(i)
        st["current_unit_id"] = next_id
    if "economy" in components:
        tp = next(pl for pl in ts["players"] if int(pl["action"]["id"]) == enemy)
        wp = next(pl for pl in st["players"] if int(pl["action"]["id"]) == enemy)
        wp["action"]["currency"] = int(tp["action"]["currency"])
        wp["action"]["tasks"] = copy.deepcopy(tp["action"]["tasks"])
        wp["available_tech"] = copy.deepcopy(tp["available_tech"])
        wp["score"] = int(tp["score"])
        stars = int(tp["action"]["currency"])
        for t, u in zip(tiles, ttiles):
            mine = [e for e in t["explorers"] if int(e) != enemy]
            t["explorers"] = sorted(set(mine) | ({enemy} if enemy in u["explorers"] else set()))
    return World(json.dumps(cp), hidden, capital, capital_seen, stars)


def view_differences(a, b) -> Dict[str, int]:
    """Planes (and scalars, tech, players) where two views differ: name -> number of differing entries."""
    out = {}
    pa, pb = planes(a), planes(b)
    for k in pa:
        d = int((pa[k] != pb[k]).sum())
        if d:
            out[k] = d
    for k in ("scalars", "tech", "players"):
        x, y = np.asarray(getattr(a, k)), np.asarray(getattr(b, k))
        if x.shape != y.shape or not np.array_equal(x, y):
            out[k] = int(x.size)
    return out
