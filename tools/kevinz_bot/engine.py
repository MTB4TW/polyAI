"""kevinz917/superhuman-polytopia-bot's Rust engine behind the `engine_fast` interface (polybots-engine's Python API).

Their engine (`polytopia_engine_rs.GameBatch`, built from their engine-rs/ with maturin) plays the game's own rules,
Steam 2.17.3 = game version 123, for Bardur only, on 11x11, 14x14 or 18x18 boards. This module presents one of its
games the way polybots-engine's `engine_fast.Batch` does (tile planes, scalars, players, techs, legal moves as rows,
attack previews, the other seat's view), so that everything written for polybots-engine runs on it unchanged:
`tools/arena_bot.translate` (our combat observation and legal actions), `pol_env/Tribes/py/polybots_env.py`
(training, with POLYVISION_POLYBOTS_ENGINE_MODULE=tools.kevinz_bot.engine) and its scripted bots.

What the view contains comes from their own fog-of-war observation (`GameBatch.observe`, what their policy sees),
plus the ruling-city plane (public: borders are drawn on every explored tile), which their observation lacks.

Moves: every legal entry of their action catalog (17 families, `polytopia_bot/rl/actions.py`) becomes one row
[kind, source, target, option, opponent, price] with polybots-engine's kind names; `move_triples()` gives the
(family, source, target) each row stands for, which is what their policy plays.

Limits: one game per Batch; map preset 1 (drylands, their port of the game's Drylands generator, which their
README calls "classic") only; both seats are Bardur whatever tribes are asked for (their engine has no other tribe).
Prices are recomputed from their rule table (units, structures, 4 + cities x tier for techs).

Settings: KEVINZ_BOT_SRC (their clone, default ~/repos/kevinz-bot/src) for the rule table; KEVINZ_BOT_MAX_ROUNDS
(default 200, their harness limit) truncates a game after that many rounds.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import warnings
from pathlib import Path

import numpy as np

RULES = 123  # the game version their engine implements (Steam 2.17.3)
FAKE_ENGINE = False
KEVINZ_ENGINE = True
SKIP = -1

TILE_PLANES = ["explored", "terrain", "climate", "resource", "improvement", "improvement_level", "owner",
               "capital_of", "ruling_city", "road", "route", "effects", "ruin_hint", "unit_kind", "unit_owner",
               "unit_health", "unit_veteran", "unit_effects", "unit_passenger", "unit_moved", "unit_attacked",
               "unit_kills", "unit_home", "city_population", "city_connected", "city_progress", "city_wall",
               "city_parks", "city_super_units"]
SCALAR_FIELDS = ["viewer", "turn", "stars"]
PLAYER_FIELDS = ["seat", "tribe", "relation", "score"]
MOVE_FIELDS = ["kind", "source", "target", "option", "opponent", "price"]
PREVIEW_FIELDS = ["present", "damage_dealt", "damage_taken", "flags"]
# polybots-engine's kind ids (batch/src/lib.rs KINDS), plus names for their engine's own entries (100+).
KINDS = {"Build": 1, "Attack": 2, "Recover": 3, "HealOthers": 4, "Train": 5, "Move": 6, "Capture": 7,
         "Research": 8, "Destroy": 9, "Disband": 10, "CityReward": 11, "Promote": 13, "ExamineRuins": 14,
         "EndTurn": 15, "Upgrade": 16, "EndMatch": 22, "Decompose": 26, "PeaceTreaty": 27,
         "PeaceRequestResponse": 28, "BreakPeace": 29, "EstablishEmbassy": 30, "Resign": 35, "Disembark": 36,
         "FreezeArea": 17, "BreakIce": 18, "Explode": 24, "Boost": 25, "Swarm": 38, "ClearTileEffect": 39,
         "BurnForest": 101, "ClearForest": 102, "GrowForest": 103, "Starfish": 104, "Diplomacy": 105}

STATUS_EMPTY, STATUS_PLAYING, STATUS_ENDED, STATUS_TRUNCATED, STATUS_REFUSED, STATUS_FAILED = range(6)
APPLIED_SKIPPED, APPLIED_TAKEN, APPLIED_REJECTED = 0, 1, 2
PREVIEW_KILLS, PREVIEW_ATTACKER_DIES, PREVIEW_RETALIATION = 1, 2, 4

TRIBE_BARDUR = 4  # the game's tribe id (arena / polybots-engine numbering)
MAP_DRYLANDS = 1
ATTACK, END = 1, 15
# Their action catalog, version 2 (rl/actions.py `shapes`): (rows, columns) per family, in family order.
FAMILY_NAMES = ("move", "attack", "summon", "build", "research", "harvest", "forest", "reward", "capture",
                "recover", "promote", "disband", "heal", "destroy", "diplomatic", "end", "resign")
# Harvest (family 5) by the tile's resource -> the game's improvement id polybots-engine puts in `option`
# (tools/arena_bot.HARVEST_TO_RESOURCE): 1 game -> 9 hunting, 3 fish -> 7 fishing, 6 fruit -> 15 harvest fruit.
HARVEST_OPTION = {1: 9, 3: 7, 6: 15}
FOREST_KINDS = (("BurnForest", 3), ("ClearForest", 0), ("GrowForest", 5))  # economy.rs forest(): ability 1, 2, 3
# Burn forest is a Build of this improvement in polybots-engine's moves (tools/arena_bot.IMPROVEMENT_BURN_FOREST).
IMPROVEMENT_BURN_FOREST = 11
# Diplomatic block (one per other seat): abilities 18 offer peace, 19 reject / accept a peace offer, 20 embassy,
# 21 and 22 (break peace, the other relation ability) (gpu/actions.py legal_masks).
DIPLOMACY_KINDS = (("PeaceTreaty", -1), ("PeaceRequestResponse", 0), ("PeaceRequestResponse", 1),
                   ("EstablishEmbassy", -1), ("BreakPeace", -1), ("Diplomacy", -1))
STRUCTURE_RUIN, STRUCTURE_CITY, RESOURCE_STARFISH = 2, 1, 8
LITERACY = 22  # tech id of Philosophy, which makes research cheaper (kernels.rs research_cost_with)


def source_dir() -> Path:
    return Path(os.environ.get("KEVINZ_BOT_SRC", str(Path.home() / "repos/kevinz-bot/src"))).expanduser()


def _read_rules():
    root = source_dir() / "src/polytopia_bot/gpu"
    try:
        text = (root / "rules.json").read_text()
        revision = re.search(r'ENGINE_REVISION\s*=\s*"([0-9a-f]+)"', (root / "__init__.py").read_text()).group(1)
    except (OSError, AttributeError) as exc:
        raise SystemExit(f"their rule table is not at {root}: clone kevinz917/superhuman-polytopia-bot there or set "
                         "KEVINZ_BOT_SRC (docs/kevinz-bot.md)") from exc
    return text, revision


_RULES_CACHE = None


def rule_table():
    """(rules json text, engine revision, parsed rules, sha256) of their gpu/rules.json."""
    global _RULES_CACHE
    if _RULES_CACHE is None:
        text, revision = _read_rules()
        _RULES_CACHE = (text, revision, json.loads(text), hashlib.sha256(text.encode()).hexdigest())
    return _RULES_CACHE


def family_shapes(size: int):
    n = size * size
    return ((n, n), (n, n), (n, 128), (n, 128), (1, 128), (n, 1), (n, 3), (n, 9), (n, 1), (n, 2),
            (n, 1), (n, 1), (n, 1), (n, 1), (1, 18), (1, 1), (1, 1))


def view_layout(size: int, players: int = 2):
    """(name, shape) of their packed view (rl/cpu_engine.view_layout), in packing order (sorted names)."""
    n = size * size
    shapes = {name: (n,) for name in (
        "capital", "detect", "explored", "hist_enemy_built", "hist_enemy_trained", "own_city_connected",
        "own_city_level", "own_city_population", "own_city_production", "own_city_progress", "own_city_riot",
        "own_unit_attacked", "own_unit_boosted", "own_unit_frozen", "own_unit_home", "own_unit_invisible",
        "own_unit_kills", "own_unit_moved", "own_unit_passenger", "own_unit_poison", "owner", "resource", "road",
        "structure", "structure_level", "terrain", "unit_direction", "unit_health", "unit_owner", "unit_type",
        "unit_veteran")}
    shapes.update({k: (players,) for k in ("embassies_received", "embassies_sent", "known_players", "peace",
                                           "peace_offers")})
    shapes.update({k: (128,) for k in ("enemy_tech", "own_built", "own_monuments", "tech")})
    shapes.update({"hist_enemy_unit": (3, n), "own_city_rewards": (n, 9), "player": (), "stars": (), "turn": ()})
    return tuple(sorted(shapes.items()))


def unpack_view(packed: np.ndarray, layout) -> dict:
    out, at = {}, 0
    for name, shape in layout:
        k = int(np.prod(shape)) if shape else 1
        out[name] = np.asarray(packed[at:at + k], dtype=np.int32).reshape(shape)
        at += k
    if at != len(packed):
        raise RuntimeError(f"their packed view has {len(packed)} entries, the layout {at}")
    return out


class Batch:
    """One game of their engine with engine_fast.Batch's calls (see the module docstring)."""

    def __init__(self, games=1, size=11, workers=1, backend="cpu", outputs=(), rules=None, max_turns=None,
                 no_peace=False):
        if int(games) != 1:
            raise ValueError("tools.kevinz_bot.engine.Batch holds one game")
        from polytopia_engine_rs import GameBatch

        text, revision, self.rules, self.rules_sha256 = rule_table()
        self.size, self.games, self.n = int(size), 1, int(size) * int(size)
        if max_turns is None:
            max_turns = int(os.environ.get("KEVINZ_BOT_MAX_ROUNDS", "200"))
        self.max_turns, self.no_peace = int(max_turns), bool(no_peace)
        self._new = lambda k: GameBatch(self.size, k, text, revision, self.max_turns, True, 100_000, 2, self.no_peace)
        self.batch = self._new(1)
        self._scratch, self._scratch_k = None, 0
        self.layout = view_layout(self.size)
        widths = [a * b for a, b in family_shapes(self.size)]
        if sum(widths) != int(self.batch.mask_width):
            raise RuntimeError(f"their action catalog has {self.batch.mask_width} entries, expected {sum(widths)}")
        self._offsets = np.cumsum([0] + widths)
        self.unit_cost = {int(u["id"]): int(u.get("cost") or 0) for u in self.rules["units"]}
        self.structure_cost = {int(s["id"]): int(s.get("cost") or 0) for s in self.rules["structures"]}
        self.tech_tier = {int(t["id"]): int(t.get("tier") or 0) for t in self.rules["technologies"]}
        self._version = 0
        self._cache: dict = {}
        self._status = STATUS_EMPTY
        self._decisions, self.action_limit = 0, 3000
        self.seed, self.tribes_asked = None, None
        self.history: list = []  # (seat, family, source, target) of every move played

    def __len__(self):
        return 1

    # -- engine_fast.Batch calls ---------------------------------------------------------------------------------

    def reset(self, slots=(0,), seeds=(0,), tribes=(TRIBE_BARDUR, TRIBE_BARDUR), map=MAP_DRYLANDS, mode=4,
              action_limit=3000):
        if int(map) != MAP_DRYLANDS:
            raise ValueError(f"map preset {map}: their engine's own generator is the game's Drylands (preset 1); "
                             "their other map types need their Python package")
        if any(int(t) != TRIBE_BARDUR for t in tribes):
            warnings.warn("their engine plays Bardur only: both seats are Bardur", stacklevel=2)
        self.seed, self.tribes_asked = int(seeds[0]), [int(t) for t in tribes]
        self.batch.reset(np.asarray([self.seed], dtype=np.int32))
        self.action_limit, self._decisions = int(action_limit), 0
        self.history = []
        self._touch()
        self._status = STATUS_PLAYING

    def status(self):
        if self._status == STATUS_PLAYING:
            sc = self._scalars()
            if bool(sc["terminated"]):
                self._status = STATUS_ENDED
            elif bool(sc["truncated"]) or self._decisions >= self.action_limit:
                self._status = STATUS_TRUNCATED
        return np.array([self._status], dtype=np.uint8)

    def winner(self):
        if self.status()[0] != STATUS_ENDED:
            return np.zeros(1, dtype=np.int32)
        r = np.asarray(self.batch.terminal_rewards())[0]
        return np.array([int(np.argmax(r)) + 1 if r.max() > 0 else 0], dtype=np.int32)

    def reason(self, slot=0):
        return ""

    def moves(self):
        rows = self._moves()[0]
        return np.array([0, len(rows)], dtype=np.int64), rows

    def move_triples(self):
        """(family, source, target) of each row of `moves()`: their engine's own action."""
        return self._moves()[1]

    def previews(self):
        return self._cached("previews", self._previews)

    def views(self):
        return self._stack(self.mover())

    def other_views(self):
        return self._stack(3 - self.mover())

    def step(self, choice):
        idx = int(np.asarray(choice).reshape(-1)[0])
        if idx < 0:
            return np.zeros(1, dtype=np.uint8)
        rows, triples = self._moves()
        if self.status()[0] != STATUS_PLAYING or idx >= len(rows):
            return np.array([APPLIED_REJECTED], dtype=np.uint8)
        return np.array([APPLIED_TAKEN if self.step_triple(*triples[idx]) else APPLIED_REJECTED], dtype=np.uint8)

    # -- extras --------------------------------------------------------------------------------------------------

    def mover(self) -> int:
        return int(self._scalars()["current_player"])

    def turn_number(self) -> int:
        return int(self._scalars()["turn"])

    def step_triple(self, family: int, source: int, target: int) -> bool:
        """Play their action (family, source, target); False if the engine rejects it."""
        seat = self.mover()
        status = np.asarray(self.batch.step(*(np.asarray([v], dtype=np.int32) for v in (family, source, target))))
        self._touch()
        if int(status[0]) != 0:
            return False
        self._decisions += 1
        self.history.append((seat, int(family), int(source), int(target)))
        return True

    def export_state(self) -> dict:
        """Every field of the game (their State layout, leading game axis of 1), for their policy server."""
        return self._cached("export", lambda: {k: np.asarray(v) for k, v in self.batch.export().items()})

    def scores(self):
        return np.asarray(self.export_state()["players.score"])[0]

    def city_counts(self):
        owner = np.asarray(self.export_state()["cities.owner"])[0]
        return int((owner == 1).sum()), int((owner == 2).sum())

    def capitals_held(self):
        """{seat: seat holding that seat's original capital tile} (capital plane = original owner)."""
        ex = self.export_state()
        cap, owner = np.asarray(ex["tiles.capital"])[0], np.asarray(ex["cities.owner"])[0]
        return {int(s): int(owner[t]) for t in np.flatnonzero(cap > 0) for s in [cap[t]]}

    # -- internals -------------------------------------------------------------------------------------------------

    def _touch(self):
        self._version += 1
        self._cache = {}

    def _cached(self, key, fn):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    def _scalars(self):
        return self._cached("scalars", lambda: {k: np.asarray(v)[0] for k, v in self.batch.scalars().items()})

    def _view(self, viewer: int) -> dict:
        return self._cached(f"view{viewer}", lambda: unpack_view(np.asarray(self.batch.observe(viewer))[0],
                                                                 self.layout))

    def _stack(self, viewer: int):
        t, s, p, h = self._cached(f"planes{viewer}", lambda: self._planes(viewer))
        return t[None], s[None], p[None], h[None]

    def _planes(self, viewer: int):
        v, ex, n = self._view(viewer), self.export_state(), self.n
        vis = v["explored"] == 1
        planes = {name: np.full(n, -1, dtype=np.int32) for name in TILE_PLANES}
        planes["explored"] = vis.astype(np.int32)
        for ours, theirs in (("terrain", "terrain"), ("resource", "resource"), ("improvement", "structure"),
                             ("improvement_level", "structure_level"), ("owner", "owner"), ("capital_of", "capital"),
                             ("road", "road"), ("unit_kind", "unit_type"), ("unit_owner", "unit_owner"),
                             ("unit_health", "unit_health"), ("unit_veteran", "unit_veteran")):
            planes[ours] = np.asarray(v[theirs], dtype=np.int32).copy()
        planes["ruling_city"] = np.where(vis, np.asarray(ex["tiles.city"])[0], -1)
        own_unit = (planes["unit_kind"] > 0) & (planes["unit_owner"] == viewer)
        for ours, theirs in (("unit_moved", "own_unit_moved"), ("unit_attacked", "own_unit_attacked"),
                             ("unit_passenger", "own_unit_passenger")):
            planes[ours] = np.where(own_unit, v[theirs], -1)
        planes["unit_kills"] = np.where(own_unit, v["own_unit_kills"], 0)
        planes["unit_home"] = np.where(own_unit, v["own_unit_home"] - 1, -1)  # theirs: tile + 1, 0 = none
        city_owner = np.asarray(ex["cities.owner"])[0]
        own_city = city_owner == viewer
        planes["city_population"] = np.where(own_city, v["own_city_population"], -1)
        planes["city_progress"] = np.where(own_city, v["own_city_progress"], -1)
        planes["city_connected"] = np.where(own_city, v["own_city_connected"], -1)
        rewards = np.asarray(ex["cities.rewards"])[0]  # walls and parks are visible on the map
        seen_city = vis & (city_owner > 0)
        planes["city_wall"] = np.where(seen_city, (rewards[:, 1] > 0).astype(np.int32), -1)
        planes["city_parks"] = np.where(seen_city, rewards[:, 2], -1)
        planes["city_super_units"] = np.where(own_city, rewards[:, 6], -1)
        tiles = np.stack([planes[name] for name in TILE_PLANES]).astype(np.int16)
        scalars = np.array([viewer, int(v["turn"]), int(v["stars"])], dtype=np.int32)
        score = np.asarray(ex["players.score"])[0]
        peace = np.asarray(ex["players.peace"])[0]
        players = np.full((4, len(PLAYER_FIELDS)), -1, dtype=np.int64)
        for row, seat in enumerate((viewer, 3 - viewer)):
            players[row] = [seat, TRIBE_BARDUR, int(bool(peace[viewer - 1][seat - 1])) if seat != viewer else 0,
                            int(score[seat - 1])]
        tech = np.full(64, -1, dtype=np.int16)
        have = np.flatnonzero(np.asarray(v["tech"]) > 0)[:64]
        tech[:len(have)] = have
        return tiles, scalars, players, tech

    def _moves(self):
        return self._cached("moves", self._build_moves)

    def _build_moves(self):
        if self.status()[0] != STATUS_PLAYING:
            return np.zeros((0, len(MOVE_FIELDS)), dtype=np.int32), []
        flat = np.asarray(self.batch.legal_masks())[0].astype(bool)
        ex = self.export_state()
        resource = np.asarray(ex["tiles.resource"])[0]
        structure = np.asarray(ex["tiles.structure"])[0]
        mover = self.mover()
        other = 3 - mover
        cities = int((np.asarray(ex["cities.owner"])[0] == mover).sum())
        philosophy = bool(np.asarray(ex["players.tech"])[0][mover - 1][LITERACY])
        k = KINDS
        rows, triples = [], []
        for f, (r, c) in enumerate(family_shapes(self.size)):
            block = flat[self._offsets[f]:self._offsets[f + 1]].reshape(r, c)
            for a, b in zip(*np.nonzero(block)):
                a, b = int(a), int(b)
                name = FAMILY_NAMES[f]
                if name == "move":
                    row = [k["Move"], a, b, -1, -1, -1]
                elif name == "attack":
                    row = [k["Attack"], a, b, -1, -1, -1]
                elif name == "summon":
                    row = [k["Train"], a, -1, b, -1, self.unit_cost.get(b, 0)]
                elif name == "build":
                    row = [k["Build"], -1, a, b, -1, self.structure_cost.get(b, 0)]
                elif name == "research":
                    cost = 4 + cities * self.tech_tier.get(b, 0)
                    row = [k["Research"], -1, -1, b, -1, int(np.ceil(cost * 0.66666)) if philosophy else cost]
                elif name == "harvest":
                    row = [k["Build"], -1, a, HARVEST_OPTION.get(int(resource[a]), -1), -1, 2]
                elif name == "forest":
                    kind, price = FOREST_KINDS[b]
                    row = ([k["Build"], -1, a, IMPROVEMENT_BURN_FOREST, -1, price] if kind == "BurnForest"
                           else [k[kind], -1, a, -1, -1, price])
                elif name == "reward":
                    row = [k["CityReward"], -1, a, b, -1, 0]
                elif name == "capture":
                    kind = ("ExamineRuins" if structure[a] == STRUCTURE_RUIN else
                            "Starfish" if structure[a] != STRUCTURE_CITY and resource[a] == RESOURCE_STARFISH
                            else "Capture")
                    row = [k[kind], a, a, -1, -1, -1]
                elif name == "recover":
                    row = [k["Recover" if b == 0 else "Disembark"], a, -1, -1, -1, -1]
                elif name == "destroy":  # a building: the tile is the target (polybots-engine's Destroy)
                    row = [k["Destroy"], -1, a, -1, -1, -1]
                elif name in ("promote", "disband", "heal"):
                    kind = {"promote": "Promote", "disband": "Disband", "heal": "HealOthers"}[name]
                    row = [k[kind], a, -1, -1, -1, -1]
                elif name == "diplomatic":
                    kind, option = DIPLOMACY_KINDS[b % 6]
                    row = [k[kind], -1, -1, option, other, -1]
                elif name == "end":
                    row = [k["EndTurn"], -1, -1, -1, -1, -1]
                else:
                    row = [k["Resign"], -1, -1, -1, -1, -1]
                rows.append(row)
                triples.append((f, a, b))
        return np.asarray(rows, dtype=np.int32).reshape(-1, len(MOVE_FIELDS)), triples

    def _previews(self):
        """[present, damage dealt, damage taken, flags] per move row: each attack played on a copy of the game."""
        rows, triples = self._moves()
        out = np.zeros((len(rows), len(PREVIEW_FIELDS)), dtype=np.int16)
        attacks = [i for i, (f, _, _) in enumerate(triples) if f == ATTACK]
        if not attacks:
            return out
        kk = len(attacks)
        if self._scratch is None or self._scratch_k != kk:
            self._scratch, self._scratch_k = self._new(kk), kk
        state = self.export_state()
        self._scratch.import_({key: np.repeat(np.asarray(v), kk, axis=0) for key, v in state.items()})
        fam = np.array([triples[i][0] for i in attacks], dtype=np.int32)
        src = np.array([triples[i][1] for i in attacks], dtype=np.int32)
        tgt = np.array([triples[i][2] for i in attacks], dtype=np.int32)
        status = np.asarray(self._scratch.step(fam, src, tgt))
        after = self._scratch.export()
        hp0 = np.asarray(state["units.health"])[0]
        own0 = np.asarray(state["units.owner"])[0]
        hp1, own1 = np.asarray(after["units.health"]), np.asarray(after["units.owner"])
        me = self.mover()
        for lane, i in enumerate(attacks):
            if int(status[lane]) != 0:
                continue
            s, t = int(src[lane]), int(tgt[lane])
            victim = int(own0[t])
            target_alive = int(own1[lane, t]) == victim and victim != me
            moved_in = int(own1[lane, t]) == me
            attacker_hp = hp1[lane, t] if moved_in else (hp1[lane, s] if int(own1[lane, s]) == me else 0.0)
            dealt = float(hp0[t]) - (float(hp1[lane, t]) if target_alive else 0.0)
            taken = float(hp0[s]) - float(attacker_hp)
            flags = (PREVIEW_KILLS if not target_alive else 0) | (PREVIEW_ATTACKER_DIES if attacker_hp <= 0 else 0)
            flags |= PREVIEW_RETALIATION if taken > 0 else 0
            out[i] = [1, int(round(dealt)), int(round(taken)), flags]
        return out
