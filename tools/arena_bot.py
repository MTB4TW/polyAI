#!/usr/bin/env python
"""Play a PolyAI combat (Phase 2) checkpoint on PolyBot Arena, the rated bot leaderboard.

    export POLYBOTS_ARENA_TOKEN=...            # from /arena register in the PolyBots Discord; never in a file
    python tools/arena_bot.py --model-path runs/.../NAME.cleanrl_model --version league4m-v1

The arena (https://github.com/polybots-dev/polybots-arena, `pip install` it first) runs every game on the real
rules (version 124) and calls `decide(turn)` with our seat's view. This adapter rebuilds our combat observation and
legal-action list from `turn`, encodes them with the wrapper's own code (the path `combat_selfplay.OpponentView`
uses), and plays the policy's highest-logit action among the arena moves it can express. Moves it cannot express
are never offered to the policy; when encoding fails, a small heuristic plays (capture, a killing attack, end turn).

The rules, observation and actions differ from our Tribes engine, so expect poor transfer: see docs/arena.md for the
gap list. The game's numeric ids come from the game's rule data (GameLogicData28, the asset polybots-engine reads);
the tables below are taken from it and checked against the turns the arena sent us. `--record DIR` saves every
turn.

The wrapper takes the checkpoint's interface from its .action_interface.json, as tools/evaluate_combat.py does:
unit status (planes and attack-outcome features, filled from the arena's unit planes, max_health output and
attack previews), the wrapper rules it trained without, and its extra action families (roads, disband, ...).

The JVM is started once at start-up (the wrapper's catalog and settings come from a real reset), and is not used
again while playing.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pol_env.Tribes.py.environment_contract import (MAX_OWNED_CITIES, SUPPORTED_BUILDINGS,  # noqa: E402
                                                    UNCAPPED_CITIES_TOTAL_FIELD)
from pol_env.Tribes.py.environment_contract import FULL_GAME_OBS_KEY, N_PLAYERS_OBS_KEY  # noqa: E402

ARENA_URL = "wss://polybot-arena.taild6d50c.ts.net/"
ARENA_SIZES = (11, 14, 16, 18, 20, 30)  # polybots_arena.protocol.SIZES
ARENA_MAPS = (1, 2, 3, 4, 5, 6)         # polybots_arena.protocol.MAPS
TOKEN_ENV_VAR = "POLYBOTS_ARENA_TOKEN"
ADAPTER_VERSION = "arena_adapter_v4"

# ---------------------------------------------------------------------------------------------------------------
# Id tables: the real game's ids to our Tribes engine's names and keys. Every id is the `idx` of the game's rule
# data for rules version 28 (GameLogicData28, game build 2.18 / arena rules 124), read from the copy bundled with
# Kenzim/polytopia-sim (data/rules/v28.json, commit a272e23). They agree with every constant polybots-engine's
# source names (city 1, ruin 2, road 3, ice bank 34, fungi 37, lighthouse 47, bridge 48; warrior 2, giant 12,
# dagger 37, cloak 38, pirate 40, transport ship 43, juggernaut 45; whale 4, starfish 8), and with 215 arena games
# we recorded (every tribe's starting techs and unit, train prices, the resource under each harvest build).
# tools/tests/test_arena_bot.py pins them.
# ---------------------------------------------------------------------------------------------------------------

# Arena terrain -> our Types.TERRAIN key: 1 water, 2 ocean, 3 field, 4 mountain, 5 forest, 6 ice, 7 wetland,
# 8 mangrove. Our engine has no ice, wetland or mangrove: ice and wetland become plain, mangrove forest.
OUR_PLAIN, OUR_SHALLOW, OUR_DEEP, OUR_MOUNTAIN, OUR_VILLAGE, OUR_CITY, OUR_FOREST, OUR_FOG = range(8)
TERRAIN_TO_OURS = {1: OUR_SHALLOW, 2: OUR_DEEP, 3: OUR_PLAIN, 4: OUR_MOUNTAIN, 5: OUR_FOREST, 6: OUR_PLAIN,
                   7: OUR_PLAIN, 8: OUR_FOREST}

# Arena unit kind -> our unit name (SUPPORTED_UNIT_TYPES plus CLOAK/DAGGER). Real-game units we do not have (the
# naval units 41-45, scout 1, and the special tribes' units) have no entry: they are drawn as warriors so the
# policy still sees a unit there, and cannot be trained.
UNIT_TO_OURS = {2: "WARRIOR", 3: "RIDER", 4: "KNIGHT", 5: "DEFENDER", 8: "CATAPULT", 9: "ARCHER",
                10: "MIND_BENDER", 11: "SWORDMAN", 12: "SUPERUNIT", 37: "DAGGER", 38: "CLOAK"}
# Our Types.UNIT keys (the obs "type" field): SUPPORTED_UNIT_TYPES order, then CLOAK 12, DAGGER 13.
OUR_UNIT_KEYS = {"WARRIOR": 0, "RIDER": 1, "DEFENDER": 2, "SWORDMAN": 3, "ARCHER": 4, "CATAPULT": 5, "KNIGHT": 6,
                 "MIND_BENDER": 7, "BOAT": 8, "SHIP": 9, "BATTLESHIP": 10, "SUPERUNIT": 11, "CLOAK": 12, "DAGGER": 13}

# Arena improvement kinds: 1 city (a village is a city that does not rule its own tile), 2 ruin.
IMPROVEMENT_CITY, IMPROVEMENT_RUIN = 1, 2
# Arena improvement -> our building (SUPPORTED_BUILDINGS), shown in the building channels and offered as BUILD.
# The market (50) replaced our Customs House in 2.8 and stands in for it. Monuments (23-29) are in
# MONUMENT_TO_BUILDING, used only with POLYVISION_POLYBOTS_MONUMENTS=1.
IMPROVEMENT_TO_BUILDING = {8: "PORT", 21: "MINE", 22: "FORGE", 5: "FARM", 6: "WINDMILL", 50: "CUSTOMS_HOUSE",
                           12: "LUMBER_HUT", 13: "SAWMILL", 17: "TEMPLE", 19: "WATER_TEMPLE", 18: "FOREST_TEMPLE",
                           20: "MOUNTAIN_TEMPLE"}
# Monument improvements -> our monument buildings (CHANGELOG 123; translated only with POLYVISION_POLYBOTS_MONUMENTS=1,
# environment_contract.MONUMENTS_ENV_VAR, which the checkpoint's version records). The rule data is not read for
# this. The order follows the unlock conditions engine_fast's own outputs show (champion games on dev seeds 1-100,
# its progression tasks at the first offer): 27 is first offered when the task whose counter counts to 10 completes
# (kills: Gate of Power), 28 when a city reaches level 5 (Park of Fortune), 29 when all four map corners are explored
# (Eye of God). 23-26 (23 seen 3 times in 200 seat-games, 24-26 never, within 20 turns) take the order of kevinz917's
# engine conditions: 23 meditation + peace (Altar of Peace), 24 every tech (Tower of Wisdom), 25 roads + 5 connected
# cities (Grand Bazaar), 26 trade + 100 stars (Emperor's Tomb). A fresh fine-tune would learn any fixed one-to-one
# order; this one keeps each catalog id on the monument it names. tools/tests/test_arena_bot.py checks 27-29.
# Engine checks, no rule data (tools/tests/test_full_game_coverage.py, TempleAndMonumentNamingTest, dev seeds 1-4,
# diagnostic): 24 is offered only once no Research move is left and first right after the last one; 25 only with 5+
# cities connected to the capital; 26 only with 100+ stars; 23 only with Meditation researched (its peace condition is
# not isolated). The temples 17 / 18 / 19 / 20 are offered only on field / forest / water or ocean / mountain. The
# names stay labels of catalog rows: the full game's own families and the reward terms decide by raw id.
MONUMENT_TO_BUILDING = {23: "ALTAR_OF_PEACE", 24: "TOWER_OF_WISDOM", 25: "GRAND_BAZAR", 26: "EMPERORS_TOMB",
                        27: "GATE_OF_POWER", 28: "PARK_OF_FORTUNE", 29: "EYE_OF_GOD"}
IMPROVEMENT_TO_BUILDING_WITH_MONUMENTS = {**IMPROVEMENT_TO_BUILDING, **MONUMENT_TO_BUILDING}


def monuments_enabled(environ=None) -> bool:
    """POLYVISION_POLYBOTS_MONUMENTS=1 (environment_contract.resolve_monuments). Set from the checkpoint's version by
    polybots_env.use_checkpoint_interface, so the bot and the evaluators follow the checkpoint."""
    raw = str((os.environ if environ is None else environ).get("POLYVISION_POLYBOTS_MONUMENTS", "") or "").strip()
    if raw in ("", "0"):
        return False
    from pol_env.Tribes.py.environment_contract import resolve_monuments

    return resolve_monuments(environ)


def building_table(monuments: bool) -> dict:
    return IMPROVEMENT_TO_BUILDING_WITH_MONUMENTS if monuments else IMPROVEMENT_TO_BUILDING


def diplomacy_tech_enabled(environ=None) -> bool:
    """POLYVISION_POLYBOTS_DIPLOMACY_TECH=1 (environment_contract.resolve_diplomacy_tech; CHANGELOG 157): the Research
    move for DIPLOMACY is a legal RESEARCH_TECH. Set from the checkpoint's version like the monuments flag."""
    raw = str((os.environ if environ is None else environ).get("POLYVISION_POLYBOTS_DIPLOMACY_TECH", "") or "").strip()
    if raw in ("", "0"):
        return False
    from pol_env.Tribes.py.environment_contract import resolve_diplomacy_tech

    return resolve_diplomacy_tech(environ)


def research_options(diplomacy_tech: bool) -> dict:
    """Research options translated as RESEARCH_TECH: TECH_TO_OURS without DIPLOMACY unless the flag is on."""
    return dict(TECH_TO_OURS) if diplomacy_tech else {k: v for k, v in TECH_TO_OURS.items() if v != "DIPLOMACY"}


# Arena harvest improvements -> the resource our RESOURCE_GATHERING takes: 9 hunting, 15 harvest fruit, 7 fishing.
HARVEST_TO_RESOURCE = {9: "ANIMAL", 15: "FRUIT", 7: "FISH"}
# Build moves that are actions of their own in our engine: road (our BUILD_ROAD) and burn forest (BURN_FOREST).
IMPROVEMENT_ROAD, IMPROVEMENT_BURN_FOREST = 3, 11
# The mind bender's attack converts the target in the real game: our CONVERT.
UNIT_MIND_BENDER = 10

# Arena unit kind -> (attack, defence, max health) in the rule data's tenths (a warrior is 20, 20, 100). Used for
# the attack outcome when the preview hides the number (a kill, or a retaliation that kills the attacker) and for
# max health when the max_health output has none.
UNIT_STATS = {1: (0, 0, 1), 2: (20, 20, 100), 3: (20, 10, 100), 4: (35, 10, 100), 5: (10, 30, 150),
              8: (40, 0, 100), 9: (20, 10, 100), 10: (0, 10, 100), 11: (30, 30, 150), 12: (50, 40, 400),
              13: (50, 10, 200), 15: (30, 10, 150), 17: (0, 20, 100), 18: (30, 30, 150), 19: (40, 30, 200),
              20: (20, 10, 100), 21: (25, 10, 100), 22: (0, 10, 100), 23: (30, 20, 150), 24: (40, 30, 200),
              25: (10, 10, 100), 26: (40, 40, 400), 27: (40, 30, 300), 28: (30, 10, 50), 29: (35, 20, 200),
              30: (7, 10, 50), 31: (10, 30, 150), 32: (30, 10, 100), 33: (40, 30, 200), 34: (20, 20, 100),
              35: (30, 20, 100), 36: (10, 10, 100), 37: (20, 20, 100), 38: (20, 5, 50), 39: (20, 5, 100),
              40: (20, 20, 150), 41: (30, 20, 100), 42: (20, 10, 100), 43: (0, 10, 100), 44: (30, 30, 100),
              45: (40, 40, 100), 46: (20, 20, 100), 47: (20, 10, 100), 48: (30, 30, 150), 49: (10, 30, 150),
              50: (20, 5, 50), 51: (20, 20, 100), 52: (20, 20, 200), 53: (35, 20, 100), 54: (0, 10, 100),
              55: (40, 0, 100), 56: (30, 30, 100), 57: (40, 40, 200), 58: (10, 10, 50), 59: (30, 30, 150),
              60: (20, 30, 100), 61: (20, 1, 100), 62: (20, 20, 100)}
VETERAN_EXTRA_HEALTH = 5
# Attack preview flags (polybots-engine batch/src/outputs.rs).
PREVIEW_KILLS, PREVIEW_ATTACKER_DIES, PREVIEW_RETALIATION = 1, 2, 4

# Arena resource kind -> our Types.RESOURCE name: 1 game, 2 crop, 3 fish, 4 whale, 5 metal, 6 fruit. Spores (7),
# starfish (8) and aquacrop (9) have no counterpart. Our RUINS resource (7) marks a ruin tile.
RESOURCE_TO_OURS = {1: "ANIMAL", 2: "CROPS", 3: "FISH", 4: "WHALES", 5: "ORE", 6: "FRUIT"}
OUR_RESOURCE_KEYS = {"FISH": 0, "FRUIT": 1, "ANIMAL": 2, "WHALES": 3, "ORE": 5, "CROPS": 6, "RUINS": 7}

# Arena tech id -> our TECHNOLOGY name. 0 is "basic", which every tribe has. Real-game techs we lack (ramming 44,
# free diving 25, spearing 26, the special tribes' techs) have no entry and are not offered.
TECH_TO_OURS = {1: "RIDING", 2: "FREE_SPIRIT", 3: "CHIVALRY", 4: "ROADS", 5: "TRADE", 6: "ORGANIZATION",
                7: "SHIELDS", 8: "FARMING", 9: "CONSTRUCTION", 10: "FISHING", 12: "AQUATISM", 13: "SAILING",
                14: "NAVIGATION", 15: "HUNTING", 16: "FORESTRY", 17: "MATHEMATICS", 18: "ARCHERY",
                19: "SPIRITUALISM", 20: "CLIMBING", 21: "MEDITATION", 22: "PHILOSOPHY", 23: "MINING",
                24: "SMITHERY", 38: "DIPLOMACY"}
TECH_BASIC = 0
# Our Types.TECHNOLOGY order (the obs techTree index), DIPLOMACY last.
OUR_TECH_ORDER = ("CLIMBING", "FISHING", "HUNTING", "ORGANIZATION", "RIDING", "ARCHERY", "FARMING", "FORESTRY",
                  "FREE_SPIRIT", "MEDITATION", "MINING", "ROADS", "SAILING", "SHIELDS", "WHALING", "AQUATISM",
                  "CHIVALRY", "CONSTRUCTION", "MATHEMATICS", "NAVIGATION", "SMITHERY", "SPIRITUALISM", "TRADE",
                  "PHILOSOPHY", "DIPLOMACY")

# Arena city reward option -> our CITY_LEVEL_UP name: polybots-engine src/menu.rs offers the pairs [3 workshop,
# 4 explorer], [1 city wall, 7 resources], [8 population growth, 5 border growth], [2 park, 6 super unit] at city
# levels 2, 3, 4 and 5+.
REWARD_TO_OURS = {1: "CITY_WALL", 2: "PARK", 3: "WORKSHOP", 4: "EXPLORER", 5: "BORDER_GROWTH", 6: "SUPERUNIT",
                  7: "RESOURCES", 8: "POP_GROWTH"}

# Arena tribe id -> our Types.TRIBE key. The arena's four special tribes (3 Aquarion, 5 Elyrion, 16 Polaris,
# 17 Cymanti) do not exist in our engine; they are shown to the policy as Bardur.
TRIBE_TO_OURS = {2: 9, 4: 2, 6: 5, 7: 1, 8: 4, 9: 6, 10: 3, 11: 10, 12: 7, 13: 0, 14: 11, 15: 8}
OUR_BARDUR = 2

# Relation state the arena's players table uses for peace (polybots-engine state::PEACE).
RELATION_PEACE = 1
# Unit and city actor ids we give the rebuilt observation (our engine only needs them to be distinct).
UNIT_ID_BASE, CITY_ID_BASE = 1000, 1
# Moves our policy can never be offered (they would end the game or have no counterpart).
NEVER = ("Resign", "EndMatch")
# A turn that has not ended after this many of our decisions is ended (guards against a policy loop); scaled by
# the board's area above 11x11.
MAX_DECISIONS_PER_TURN = 200
# With less thinking time left than this (seconds) in a game, the heuristic plays: it answers in about a
# millisecond, and each move adds 0.5 s to the bank, so the bot cannot run out of time.
LOW_TIME_SECONDS = 90.0
# Under the arena's open tribe rule the bot picks its tribe: the first of these it may pick. Bardur is the
# learner's tribe in every training game (seat swap added Imperius, Xin-xi and Oumaji as the other seat) and
# the riders 8M checkpoint's best or near-best tribe in every head-to-head we recorded (docs/arena.md).
TRIBE_PREFERENCE = (4, 7, 13, 10)  # Bardur, Imperius, Xin-xi, Oumaji


class Planes:
    """Per-tile planes of a turn, by name, as [x][y] arrays (our engine's board layout)."""

    def __init__(self, turn):
        self.size = int(turn.size)
        names = list(turn.names["tile_planes"])
        tiles = np.asarray(turn.tiles)
        if tiles.shape != (len(names), self.size * self.size):
            raise ValueError(f"tiles has shape {tiles.shape}, expected {(len(names), self.size * self.size)}")
        self._grids = {n: tiles[i].reshape(self.size, self.size).T for i, n in enumerate(names)}  # [y][x] -> [x][y]

    def __getitem__(self, name) -> np.ndarray:
        return self._grids[name]

    def xy(self, tile: int) -> tuple[int, int]:
        return int(tile) % self.size, int(tile) // self.size


def planes(turn) -> Planes:
    """The turn's Planes, built once per turn object (and rebuilt if its tiles array is replaced)."""
    cached = turn.__dict__.get("_planes") if hasattr(turn, "__dict__") else None
    if cached is not None and cached[0] is turn.tiles:
        return cached[1]
    p = Planes(turn)
    if hasattr(turn, "__dict__"):
        turn.__dict__["_planes"] = (turn.tiles, p)
    return p


@dataclass
class Translation:
    """Our engine's view of one arena turn: the observation dict, the legal actions in our format, and for each
    legal action the arena move it stands for. `unmapped` counts the arena moves (by kind name) left out."""

    obs: dict
    legal: list[dict]
    arena_index: list[int]
    unmapped: dict[str, int] = field(default_factory=dict)
    notes: dict[str, int] = field(default_factory=dict)


def _field(turn, table: str, row, name: str):
    return row[list(turn.names[table]).index(name)]


def _kind_names(turn) -> dict[int, str]:
    return {int(v): str(k) for k, v in turn.names["kinds"].items()}


def is_city(p: Planes, x: int, y: int) -> bool:
    """Whether a city improvement is an owned city rather than a village. A village inside someone's borders has an
    owner too, but the city ruling its tile is another one."""
    if int(p["improvement"][x, y]) != IMPROVEMENT_CITY or int(p["owner"][x, y]) <= 0:
        return False
    ruling = int(p["ruling_city"][x, y])
    return ruling < 0 or ruling == y * p.size + x


def unit_id_at(x: int, y: int, size: int) -> int:
    return UNIT_ID_BASE + y * size + x


def city_id_at(x: int, y: int, size: int) -> int:
    return CITY_ID_BASE + y * size + x


def _tile_output(turn, name: str, x: int, y: int, size: int) -> int:
    """An optional per-tile output (`max_health`, `defence`) at (x, y), or -1 where the arena gives none."""
    values = getattr(turn, name, None)
    if values is None:
        return -1
    values = np.asarray(values).reshape(-1)
    return int(values[y * size + x]) if len(values) == size * size else -1


def max_health(turn, p: Planes, x: int, y: int) -> int:
    """The unit's max health (10 per warrior), as the game's unit panel shows it; from the rule data if absent."""
    shown = _tile_output(turn, "max_health", x, y, p.size)
    if shown > 0:
        return shown
    stats = UNIT_STATS.get(int(p["unit_kind"][x, y]))
    base = stats[2] // 10 if stats else 10
    return max(1, base + (VETERAN_EXTRA_HEALTH if int(p["unit_veteran"][x, y]) == 1 else 0))


def _round_damage(v: int) -> int:
    """polybots-engine combat.rs round_damage: to the nearest 10, a tie going up."""
    base = (v // 10) * 10
    return base + 10 if v % 10 >= 10 - v % 10 else base


def battle(turn, p: Planes, src: tuple[int, int], dst: tuple[int, int]) -> tuple[int, int] | None:
    """(damage dealt, retaliation), uncapped, on the 10-per-warrior scale, as polybots-engine's combat.rs `battle`
    computes them (the game's health is 10 x the shown health, and every hit is a multiple of 10). None if a
    stat is unknown. Ignores the boost and tentacle effects; checked against every attack preview recorded."""
    (sx, sy), (tx, ty) = src, dst
    a, d = UNIT_STATS.get(int(p["unit_kind"][sx, sy])), UNIT_STATS.get(int(p["unit_kind"][tx, ty]))
    bonus = _tile_output(turn, "defence", tx, ty, p.size)
    if a is None or d is None or bonus <= 0:
        return None
    ah, dh = 10 * int(p["unit_health"][sx, sy]), 10 * int(p["unit_health"][tx, ty])
    amax, dmax = 10 * max_health(turn, p, sx, sy), 10 * max_health(turn, p, tx, ty)
    atk, de = a[0] * 10, d[1] * bonus
    af, df = ah * atk * 100 // amax, de * dh * 100 // dmax
    if af + df <= 0:
        return None
    den = (af + df) * 1000
    return _round_damage(atk * af * 450 // den) // 10, _round_damage(df * de * 4500 // (den * bonus)) // 10


def attack_outcome(turn, p: Planes, row: int, src: tuple[int, int], dst: tuple[int, int]) -> dict:
    """Our engine's attack-outcome fields (PythonEnv with setCombatDetail: damage and retaliation uncapped, no
    retaliation after a kill) from the arena's preview of move `row`. The preview hides the number when it
    kills; the battle formula supplies it then. Empty if the arena gave no preview."""
    previews = np.asarray(getattr(turn, "previews", np.zeros((0, 4))))
    fields = list(turn.names.get("preview_fields", []))
    if previews.ndim != 2 or row >= len(previews) or "present" not in fields:
        return {}
    pv = {name: int(previews[row, i]) for i, name in enumerate(fields)}
    if pv["present"] != 1:
        return {}
    flags = pv.get("flags", 0)
    kills = bool(flags & PREVIEW_KILLS)
    retaliates = bool(flags & PREVIEW_RETALIATION) and not kills
    computed = battle(turn, p, src, dst)
    target_hp, attacker_hp = int(p["unit_health"][dst]), int(p["unit_health"][src])
    if not kills:
        dealt = pv["damage_dealt"]
    else:
        dealt = computed[0] if computed and computed[0] >= target_hp else target_hp
    if not retaliates:
        back = 0
    elif pv["damage_taken"] >= 0:
        back = pv["damage_taken"]
    else:
        back = computed[1] if computed and computed[1] >= attacker_hp else attacker_hp
    return {"attack_damage": int(dealt), "attack_retaliation": int(back), "attack_kills": kills,
            "attack_attacker_dies": bool(retaliates and flags & PREVIEW_ATTACKER_DIES)}


def tile_index_grid(size: int) -> np.ndarray:
    """[x][y] -> the arena's tile index y * size + x."""
    grid = _TILE_INDEX.get(size)
    if grid is None:
        grid = _TILE_INDEX[size] = np.arange(size * size, dtype=np.int64).reshape(size, size).T.copy()
    return grid


_TILE_INDEX: dict[int, np.ndarray] = {}


def city_grid_mask(p: Planes) -> np.ndarray:
    """`is_city` for every tile at once ([x][y] booleans)."""
    ruling = p["ruling_city"]
    return ((p["improvement"] == IMPROVEMENT_CITY) & (p["owner"] > 0)
            & ((ruling < 0) | (ruling == tile_index_grid(p.size))))


def full_game_enabled(environ=None) -> bool:
    """POLYVISION_FULL_GAME=1 (environment_contract.resolve_full_game; CHANGELOG 185)."""
    raw = str((os.environ if environ is None else environ).get("POLYVISION_FULL_GAME", "") or "").strip()
    if raw in ("", "0"):
        return False
    from pol_env.Tribes.py.environment_contract import resolve_full_game

    return resolve_full_game(environ)


def n_players_enabled(environ=None) -> bool:
    """POLYVISION_N_PLAYERS=1 (environment_contract.resolve_n_players; CHANGELOG 186)."""
    raw = str((os.environ if environ is None else environ).get("POLYVISION_N_PLAYERS", "") or "").strip()
    if raw in ("", "0"):
        return False
    from pol_env.Tribes.py.environment_contract import resolve_n_players

    return resolve_n_players(environ)


def uncapped_cities_enabled(environ=None) -> bool:
    """POLYVISION_UNCAPPED_CITIES=1 (environment_contract.resolve_uncapped_cities; pol_env/Tribes/py/map_scaling.py)."""
    raw = str((os.environ if environ is None else environ).get("POLYVISION_UNCAPPED_CITIES", "") or "").strip()
    if raw in ("", "0"):
        return False
    from pol_env.Tribes.py.environment_contract import resolve_uncapped_cities

    return resolve_uncapped_cities(environ)


def translate(turn, turn_count: int = 0, with_moves: bool = True, monuments: bool | None = None,
              diplomacy_tech: bool | None = None, game_tribes=None, full_game: bool | None = None,
              n_players: bool | None = None, uncapped_cities: bool | None = None) -> Translation:
    """Rebuild our combat observation dict and legal actions from an arena `turn` (see the module docstring).

    Our tribe is always 0 and the opponent 1, as in our engine's observation of the learner. `with_moves=False`
    skips the legal actions (the privileged critic's input needs only the observation). `monuments` (default:
    POLYVISION_POLYBOTS_MONUMENTS, `monuments_enabled`) adds the monuments to the building channels and their Build
    moves to the legal actions (MONUMENT_TO_BUILDING). `uncapped_cities` (default: POLYVISION_UNCAPPED_CITIES): our
    cities beyond MAX_OWNED_CITIES keep their actions outside the full game too, and our true city count is recorded
    as tribes["0"][UNCAPPED_CITIES_TOTAL_FIELD] (only then: the dict without it stays exactly as before).

    Board-wide work is done with numpy; units and cities are visited in x-major order (x outer, y inner), so the
    dicts are built in the same order as a tile-by-tile loop would build them."""
    p = planes(turn)
    size = p.size
    full_game = full_game_enabled() if full_game is None else bool(full_game)
    n_players = n_players_enabled() if n_players is None else bool(n_players)
    uncapped_cities = uncapped_cities_enabled() if uncapped_cities is None else bool(uncapped_cities)
    if full_game:  # the full game (CHANGELOG 185) translates the monuments and DIPLOMACY research always
        monuments, diplomacy_tech = True, True
    buildings = building_table(monuments_enabled() if monuments is None else bool(monuments))
    me = int(_field(turn, "scalar_fields", turn.scalars, "viewer"))
    stars = int(_field(turn, "scalar_fields", turn.scalars, "stars"))
    notes: dict[str, int] = {}

    def note(key: str, n: int = 1):
        notes[key] = notes.get(key, 0) + n

    def side(owner: int) -> int:
        return 0 if int(owner) == me else 1

    explored = p["explored"] == 1
    imp = p["improvement"]
    owner_g = p["owner"]
    ruling_g = p["ruling_city"]
    city_mask = explored & city_grid_mask(p)
    village_mask = explored & (imp == IMPROVEMENT_CITY) & ~city_mask

    terrain = np.full((size, size), OUR_FOG, dtype=np.int64)
    t_raw = p["terrain"]
    for t in np.unique(t_raw[explored]).tolist():
        at = explored & (t_raw == t)
        if t not in TERRAIN_TO_OURS:
            note(f"terrain_{t}", int(at.sum()))
        terrain[at] = TERRAIN_TO_OURS.get(t, OUR_PLAIN)
    road = (explored & (p["road"] > 0)).astype(np.int64)
    terrain[village_mask] = OUR_VILLAGE
    terrain[city_mask] = OUR_CITY

    resource = np.full((size, size), -1, dtype=np.int64)
    building = np.full((size, size), -1, dtype=np.int64)
    rest = explored & ~village_mask  # villages carry nothing else (a tile-by-tile loop skips them)
    resource[rest & (imp == IMPROVEMENT_RUIN)] = OUR_RESOURCE_KEYS["RUINS"]
    other_imp = rest & (imp > 0) & (imp != IMPROVEMENT_CITY) & (imp != IMPROVEMENT_RUIN)
    for v in np.unique(imp[other_imp]).tolist():
        at = other_imp & (imp == v)
        if v in buildings:
            building[at] = SUPPORTED_BUILDINGS.index(buildings[v])
        else:
            note(f"improvement_{v}", int(at.sum()))
    r_raw = p["resource"]
    has_res = rest & (r_raw > 0) & (imp != IMPROVEMENT_RUIN)
    for r in np.unique(r_raw[has_res]).tolist():
        at = has_res & (r_raw == r)
        name = RESOURCE_TO_OURS.get(r)
        if name is None:
            note(f"resource_{r}", int(at.sum()))
        else:
            resource[at] = OUR_RESOURCE_KEYS[name]

    cities: dict[str, dict] = {}
    level_g, capital_g, pop_g, wall_g = p["improvement_level"], p["capital_of"], p["city_population"], p["city_wall"]
    for x, y in zip(*np.nonzero(city_mask)):
        x, y = int(x), int(y)
        owner = int(owner_g[x, y])
        level = max(1, int(level_g[x, y]))
        capital = int(capital_g[x, y]) == owner
        own = owner == me
        pop = int(pop_g[x, y]) if own else 0
        cities[str(city_id_at(x, y, size))] = {
            "x": x, "y": y, "tribeID": side(owner), "level": level, "population": max(0, pop),
            "population_need": level + 1, "production": level + (1 if capital else 0),
            "isCapital": bool(capital), "hasWalls": int(wall_g[x, y]) == 1,
            "units": [], "buildings": [], "bound": 1, "pointsWorth": 0,
        }

    # Territory: each explored owned tile belongs to the city that rules it (city id = CITY_ID_BASE + its tile).
    city_grid = np.full((size, size), -1, dtype=np.int64)
    ruled = explored & (owner_g > 0) & (ruling_g >= 0)
    if ruled.any():
        known = np.zeros(size * size, dtype=bool)
        for c in cities.values():
            known[c["y"] * size + c["x"]] = True
        ruler = np.where(ruled, ruling_g, 0)
        attributed = ruled & known[ruler]
        city_grid[attributed] = CITY_ID_BASE + ruling_g[attributed]
        unattributed = int((ruled & ~attributed).sum())
        if unattributed:  # the ruling city's tile is unexplored: territory we cannot attribute
            note("territory_without_city", unattributed)

    kills = 0
    units: dict[str, dict] = {}
    unit_grid = np.zeros((size, size), dtype=np.int64)
    kind_g, uowner_g = p["unit_kind"], p["unit_owner"]
    moved_g, attacked_g, home_g = p["unit_moved"], p["unit_attacked"], p["unit_home"]
    kills_g, health_g, vet_g = p["unit_kills"], p["unit_health"], p["unit_veteran"]
    for x, y in zip(*np.nonzero(explored & (kind_g > 0))):
        x, y = int(x), int(y)
        kind = int(kind_g[x, y])
        owner = int(uowner_g[x, y])
        name = UNIT_TO_OURS.get(kind)
        if name is None:
            note(f"unit_{kind}")
            name = "WARRIOR"
        own = owner == me
        uid = unit_id_at(x, y, size)
        moved = own and int(moved_g[x, y]) == 1
        attacked = own and int(attacked_g[x, y]) == 1
        status = ("MOVED_AND_ATTACKED" if moved and attacked else "MOVED" if moved
                  else "ATTACKED" if attacked else "FRESH")
        home = int(home_g[x, y]) if own else -1
        home_id = -1
        if home >= 0:
            hx, hy = p.xy(home)
            home_city = cities.get(str(city_id_at(hx, hy, size)))
            if home_city is not None and home_city["tribeID"] == 0:  # a captured home city is not ours
                home_id = city_id_at(hx, hy, size)
                cities[str(home_id)]["units"].append(uid)
        k = max(0, int(kills_g[x, y]))
        if own:
            kills += k
        units[str(uid)] = {
            "x": x, "y": y, "tribeId": side(owner), "type": OUR_UNIT_KEYS[name],
            "currentHP": max(1, int(health_g[x, y])), "maxHP": max_health(turn, p, x, y),
            "isVeteran": int(vet_g[x, y]) == 1,
            "cityID": home_id, "kill": k, "status": status, "hidden": False,
        }
        unit_grid[x, y] = uid

    researched = [False] * len(OUR_TECH_ORDER)
    for t in np.asarray(turn.tech).reshape(-1).tolist():
        name = TECH_TO_OURS.get(int(t))
        if name is not None:
            researched[OUR_TECH_ORDER.index(name)] = True
        elif int(t) > TECH_BASIC:
            note(f"tech_{int(t)}")

    tribe_rows = np.asarray(turn.players)
    my_row = next((r for r in tribe_rows if int(_field(turn, "player_fields", r, "seat")) == me), tribe_rows[0])
    others = [r for r in tribe_rows if int(_field(turn, "player_fields", r, "seat")) not in (me, -1)]

    def tribe_type(row) -> int:
        tribe = int(_field(turn, "player_fields", row, "tribe"))
        if tribe not in TRIBE_TO_OURS:
            note(f"tribe_{tribe}")
        return TRIBE_TO_OURS.get(tribe, OUR_BARDUR)

    def game_tribe(row) -> int:
        # The game's own tribe id (2..17), special tribes included: the tribe inputs read it (POLYVISION_TRIBE_INPUTS).
        return int(_field(turn, "player_fields", row, "tribe"))

    peace = [False, any(int(_field(turn, "player_fields", r, "relation")) == RELATION_PEACE for r in others)]
    my_cities = sorted(int(k) for k, c in cities.items() if c["tribeID"] == 0)
    enemy_cities = sorted(int(k) for k, c in cities.items() if c["tribeID"] == 1)
    capital = next((int(k) for k, c in cities.items() if c["tribeID"] == 0 and c["isCapital"]), -1)
    diplomacy = {k: [False, False] for k in ("offer_from", "embassy_in", "war", "embassy_from", "offer_to",
                                              "broke_peace")}
    diplomacy["peace"] = peace
    obs = {
        "unit": units, "city": cities, "activeTribeID": 0, "tick": int(turn_count), "gameIsOver": False,
        "gameMode": 0,
        "tribes": {
            "0": {"star": stars, "score": int(_field(turn, "player_fields", my_row, "score")), "nKills": kills,
                  "citiesID": my_cities, "capitalID": capital, "type": tribe_type(my_row), "winner": 2,
                  "nPacifistCount": 0, "extraUnits": [], "diplomacy": diplomacy,
                  "techTree": {"researched": list(researched), "everythingResearched": False},
                  "technology": {"researched": list(researched), "everythingResearched": False}},
            "1": {"star": 0, "score": int(_field(turn, "player_fields", others[0], "score")) if others else 0,
                  "nKills": 0, "citiesID": enemy_cities, "capitalID": -1,
                  "type": tribe_type(others[0]) if others else OUR_BARDUR, "winner": 2, "nPacifistCount": 0,
                  "extraUnits": [], "diplomacy": {k: [False, False] for k in diplomacy},
                  "techTree": {"researched": [False] * len(OUR_TECH_ORDER), "everythingResearched": False},
                  "technology": {"researched": [False] * len(OUR_TECH_ORDER), "everythingResearched": False}},
        },
        "board": {"terrain": terrain.tolist(), "resource": resource.tolist(), "building": building.tolist(),
                  "cityID": city_grid.tolist(), "unitID": unit_grid.tolist(), "road": road.tolist(),
                  "network": (road > 0).tolist(), "actorIDcounter": UNIT_ID_BASE + size * size},
    }
    if os.environ.get("POLYVISION_TRIBE_INPUTS", "").strip() == "1":
        # Only with tribe inputs on, so the translated dict without them stays exactly as before (golden traces).
        # The view lists only the players we have met (polybots-engine viewer.rs `known_players`), so "met" is the
        # opponent's row being there; the encoder hides its tribe and score until then. `game_tribes` (ours,
        # theirs), from the game's setup, gives the tribe for the privileged view, which shows it regardless.
        ours, theirs = game_tribes if game_tribes is not None else (None, None)
        obs["tribes"]["0"]["gameTribe"] = int(ours) if ours is not None else game_tribe(my_row)
        obs["tribes"]["1"]["gameTribe"] = (int(theirs) if theirs is not None
                                           else game_tribe(others[0]) if others else None)
        obs["tribes"]["1"]["met"] = bool(others)
        # Climate (the tribe whose land a tile is) of the explored tiles, counted per game tribe id 2..17.
        climate = p._grids.get("climate")
        if climate is not None:
            seen = np.asarray(climate)[explored]
            obs["climateSeen"] = [int((seen == t).sum()) for t in range(2, 18)]
    n_own_cities = len(obs["tribes"]["0"]["citiesID"])
    if full_game:
        # Our cities beyond the slots keep their actions; their territory and home units go on the overflow planes.
        from pol_env.Tribes.py import full_game as FG
        before_grid = np.asarray(obs["board"]["cityID"], dtype=np.int64)
        homes = {(u["x"], u["y"]): u["cityID"] for u in obs["unit"].values() if u["tribeId"] == 0}
    hidden = _cap_owned_cities(obs)
    if hidden:
        note("owned_city_over_cap", len(hidden))
    if uncapped_cities:  # the true count, for the any-size cities_per_area scalar (map_scaling)
        obs["tribes"]["0"][UNCAPPED_CITIES_TOTAL_FIELD] = n_own_cities
    if full_game:
        hid = np.asarray(sorted(hidden), dtype=np.int64)
        home_grid = np.zeros((size, size), dtype=bool)
        for (x, y), cid in homes.items():
            home_grid[x, y] = cid in hidden
        obs[FULL_GAME_OBS_KEY] = FG.observation_block(
            turn, p, me, overflow_territory=np.isin(before_grid, hid) if len(hid) else None,
            overflow_home=home_grid, overflow_cities=len(hidden), own_cities=n_own_cities)
    if n_players:
        # N players (CHANGELOG 186): the per-opponent planes and slot vectors, and each unit's / city's owner as its
        # seat offset from ours (0 = us, 1..3 = the next seats in turn order). tribeID / tribeId stay 0 / 1 (econ11's
        # encoder reads every other seat as the enemy).
        from pol_env.Tribes.py import n_players as NP
        from pol_env.Tribes.py.full_game import seat_count
        n_seats_np = seat_count(turn)
        uowner, cowner = p["unit_owner"], p["owner"]
        for u in obs["unit"].values():
            u["seatOffset"] = NP.offset_of(me, int(uowner[u["x"], u["y"]]), n_seats_np)
        for c in obs["city"].values():
            c["seatOffset"] = NP.offset_of(me, int(cowner[c["x"], c["y"]]), n_seats_np)
        obs[N_PLAYERS_OBS_KEY] = NP.observation_block(turn, p, me, n_seats_np, getattr(turn, "eliminated", ()) or (),
                                                      city_mask=city_mask)
    if not with_moves:
        return Translation(obs=obs, legal=[], arena_index=[], unmapped={}, notes=notes)
    legal, arena_index, unmapped = translate_moves(
        turn, p, obs, buildings, diplomacy_tech_enabled() if diplomacy_tech is None else bool(diplomacy_tech),
        full_game=full_game, me=me, n_players=n_players)
    if hidden and not full_game and not uncapped_cities:  # the policy cannot see these cities: not offered their actions
        keep = [i for i, a in enumerate(legal) if a.get("city_id") not in hidden]
        legal, arena_index = [legal[i] for i in keep], [arena_index[i] for i in keep]
        for i, a in enumerate(legal):
            a["idx"] = i
    return Translation(obs=obs, legal=legal, arena_index=arena_index, unmapped=unmapped, notes=notes)


def _reward_city_tile(turn, row) -> int:
    """The city tile of a CityReward move: polybots-engine puts it in `target` (src/menu.rs), source -1."""
    target = int(_field(turn, "move_fields", row, "target"))
    return target if target >= 0 else int(_field(turn, "move_fields", row, "source"))


def _cap_owned_cities(obs: dict) -> set[int]:
    """Our observation has slots for MAX_OWNED_CITIES (9) of our cities; on a large board we can own more. Keep
    the capital, then the highest-level cities (ties: nearest the capital); take the others out of the city
    records, the territory plane and their units' home city. Returns the ids taken out."""
    mine = {int(k): c for k, c in obs["city"].items() if c["tribeID"] == 0}
    if len(mine) <= MAX_OWNED_CITIES:
        return set()
    cap = next((c for c in mine.values() if c["isCapital"]), next(iter(mine.values())))
    order = sorted(mine, key=lambda k: (not mine[k]["isCapital"], -mine[k]["level"],
                                        max(abs(mine[k]["x"] - cap["x"]), abs(mine[k]["y"] - cap["y"])), k))
    hidden = set(order[MAX_OWNED_CITIES:])
    for k in hidden:
        del obs["city"][str(k)]
    t0 = obs["tribes"]["0"]
    t0["citiesID"] = [k for k in t0["citiesID"] if k not in hidden]
    obs["board"]["cityID"] = [[-1 if v in hidden else v for v in row] for row in obs["board"]["cityID"]]
    for u in obs["unit"].values():
        if u["cityID"] in hidden:
            u["cityID"] = -1
    return hidden


def _city_reward_names(turn, p: Planes, rows: list[int]) -> dict[int, str]:
    """Our CITY_LEVEL_UP name for each CityReward move (by row) with a known option."""
    moves = np.asarray(turn.moves)
    out = {}
    for i in rows:
        name = REWARD_TO_OURS.get(int(_field(turn, "move_fields", moves[i], "option")))
        if name is not None:
            out[i] = name
    return out


def translate_moves(turn, p: Planes, obs: dict, buildings: dict | None = None,
                    diplomacy_tech: bool = False, full_game: bool = False,
                    me: int | None = None, n_players: bool = False) -> tuple[list[dict], list[int], dict[str, int]]:
    """Our legal-action dicts (Java PythonEnv format) for the arena moves we can express, and their move indices.
    `buildings`: the Build options offered as BUILD (default IMPROVEMENT_TO_BUILDING; `building_table(True)` adds the
    monuments). `full_game` (CHANGELOG 185): every move kind but Resign / EndMatch gets an action (full_game_move);
    `me`: our seat (default: the view's viewer)."""
    buildings = IMPROVEMENT_TO_BUILDING if buildings is None else buildings
    size = p.size
    kinds = _kind_names(turn)
    moves = np.asarray(turn.moves).tolist()  # rows of Python ints: cheaper to index than numpy rows
    cols = {n: i for i, n in enumerate(turn.names["move_fields"])}
    legal: list[dict] = []
    index: list[int] = []
    unmapped: dict[str, int] = {}

    def f(row, name):
        return int(row[cols[name]])

    def skip(kind):
        unmapped[kind] = unmapped.get(kind, 0) + 1

    def add(i, action):
        action["idx"] = len(legal)
        action["schema_version"] = 1
        action.setdefault("star_cost", 0)
        legal.append(action)
        index.append(int(i))

    def city_fields(cx, cy):
        cid = city_id_at(cx, cy, size)
        return {"city_id": cid, "city_x": cx, "city_y": cy, "city_tile": cx * size + cy, "src_x": cx, "src_y": cy}

    rewards = _city_reward_names(turn, p, [i for i, m in enumerate(moves) if kinds.get(f(m, "kind")) == "CityReward"])
    me_seat = int(_field(turn, "scalar_fields", turn.scalars, "viewer")) if me is None else int(me)
    n_seats = 2
    if full_game or n_players:
        from pol_env.Tribes.py.full_game import seat_count
        n_seats = seat_count(turn)
    for i, m in enumerate(moves):
        kind = kinds.get(f(m, "kind"), f"kind_{f(m, 'kind')}")
        src, dst, option, price = f(m, "source"), f(m, "target"), f(m, "option"), max(0, f(m, "price"))
        sx, sy = p.xy(src) if src >= 0 else (-1, -1)
        tx, ty = p.xy(dst) if dst >= 0 else (sx, sy)
        if kind == "EndTurn":
            add(i, {"type": "END_TURN", "repr": "END_TURN by tribe 0"})
        elif kind == "Move" and src >= 0 and dst >= 0:
            uid = unit_id_at(sx, sy, size)
            add(i, {"type": "MOVE", "repr": f"MOVE by unit {uid} to {tx} : {ty}", "unit_id": uid, "src_x": sx,
                    "src_y": sy, "dst_x": tx, "dst_y": ty, "target_x": tx, "target_y": ty})
        elif kind == "Attack" and src >= 0 and dst >= 0 and int(p["unit_kind"][sx, sy]) == UNIT_MIND_BENDER:
            uid, vid = unit_id_at(sx, sy, size), unit_id_at(tx, ty, size)
            add(i, {"type": "CONVERT", "repr": f"CONVERT by unit {uid} to unit {vid}", "unit_id": uid,
                    "target_unit_id": vid, "src_x": sx, "src_y": sy, "target_x": tx, "target_y": ty})
        elif kind == "Attack" and src >= 0 and dst >= 0:
            uid, vid = unit_id_at(sx, sy, size), unit_id_at(tx, ty, size)
            add(i, {"type": "ATTACK", "repr": f"ATTACK by unit {uid} to unit {vid}", "unit_id": uid,
                    "target_unit_id": vid, "src_x": sx, "src_y": sy, "dst_x": tx, "dst_y": ty, "target_x": tx,
                    "target_y": ty, **attack_outcome(turn, p, i, (sx, sy), (tx, ty))})
        elif kind in ("Disband", "HealOthers") and src >= 0:
            uid = unit_id_at(sx, sy, size)
            our, text = ("DISBAND", f"DISBAND of unit {uid}") if kind == "Disband" else \
                ("HEAL_OTHERS", f"HEAL by unit {uid}")
            add(i, {"type": our, "repr": text, "unit_id": uid, "src_x": sx, "src_y": sy, "target_x": sx,
                    "target_y": sy})
        elif full_game and (fg := full_game_move(kind, src, dst, option, f(m, "opponent") if "opponent" in cols else -1,
                                                  price, p, me_seat, n_seats, size)) is not None:
            if fg is _NO_FAMILY:
                skip(kind)
            else:
                add(i, fg)
        elif kind == "BreakPeace" and n_players:
            # N players (CHANGELOG 186): toward the move's seat, as its offset from ours (1 in a 1v1)
            opp = f(m, "opponent") if "opponent" in cols else -1
            k = (opp - me_seat) % max(2, n_seats) if opp > 0 else 1
            add(i, {"type": "BREAK_PEACE", "repr": f"BREAK_PEACE by tribe 0 toward tribe {k}", "tribe_id": 0,
                    "target_tribe_id": int(k)})
        elif kind == "BreakPeace":
            add(i, {"type": "BREAK_PEACE", "repr": "BREAK_PEACE by tribe 0 toward tribe 1", "tribe_id": 0,
                    "target_tribe_id": 1})
        elif kind == "Build" and dst >= 0 and option == IMPROVEMENT_ROAD:
            add(i, {"type": "BUILD_ROAD", "repr": f"BUILD_ROAD by tribe 0 at location {tx} : {ty}", "star_cost": price,
                    "src_x": tx, "src_y": ty, "target_x": tx, "target_y": ty})
        elif ((kind == "Build" and option == IMPROVEMENT_BURN_FOREST) or kind == "Destroy") and tx >= 0 \
                and int(p["ruling_city"][tx, ty]) >= 0:
            cx, cy = p.xy(int(p["ruling_city"][tx, ty]))
            our = "DESTROY" if kind == "Destroy" else "BURN_FOREST"
            add(i, {"type": our, "repr": f"{our} by city {city_id_at(cx, cy, size)} at {tx} : {ty}",
                    "star_cost": price if our == "BURN_FOREST" else 0, "target_x": tx, "target_y": ty,
                    "target_tile": tx * size + ty, **city_fields(cx, cy)})
        elif kind == "Capture" and src >= 0:
            uid = unit_id_at(sx, sy, size)
            cx, cy = (tx, ty) if dst >= 0 else (sx, sy)
            village = not is_city(p, cx, cy)
            cid = -1 if village else city_id_at(cx, cy, size)
            ctype = "VILLAGE" if village else "CITY"
            add(i, {"type": "CAPTURE", "repr": f"CAPTURE by unit {uid} of target {ctype}: {cid}", "unit_id": uid,
                    "capture_type": ctype, "target_city_id": cid, "src_x": sx, "src_y": sy, "target_x": cx,
                    "target_y": cy, "target_city_tile": cx * size + cy})
        elif kind == "Train" and option in UNIT_TO_OURS and (src >= 0 or dst >= 0):
            cx, cy = (sx, sy) if src >= 0 else (tx, ty)
            name = UNIT_TO_OURS[option]
            add(i, {"type": "SPAWN", "repr": f"SPAWN by city {city_id_at(cx, cy, size)} : {name}", "unit_type": name,
                    "star_cost": price, "target_x": cx, "target_y": cy, **city_fields(cx, cy)})
        elif kind == "Research" and option in TECH_TO_OURS and (diplomacy_tech or TECH_TO_OURS[option] != "DIPLOMACY"):
            name = TECH_TO_OURS[option]
            add(i, {"type": "RESEARCH_TECH", "repr": f"RESEARCH_TECH by tribe 0 : {name}", "tribe_id": 0,
                    "tech_type": name, "star_cost": price})
        elif kind == "Recover" and src >= 0:
            uid = unit_id_at(sx, sy, size)
            add(i, {"type": "RECOVER", "repr": f"RECOVER by unit {uid}", "unit_id": uid, "src_x": sx, "src_y": sy,
                    "target_x": sx, "target_y": sy})
        elif kind == "Promote" and src >= 0:
            uid = unit_id_at(sx, sy, size)
            add(i, {"type": "MAKE_VETERAN", "repr": f"MAKE_VETERAN by unit {uid}", "unit_id": uid, "src_x": sx,
                    "src_y": sy, "target_x": sx, "target_y": sy})
        elif kind == "ExamineRuins" and src >= 0:
            uid = unit_id_at(sx, sy, size)
            add(i, {"type": "EXAMINE", "repr": f"EXAMINE by unit {uid} of ruins.", "unit_id": uid, "src_x": sx,
                    "src_y": sy, "target_x": sx, "target_y": sy})
        elif kind == "CityReward" and i in rewards and _reward_city_tile(turn, m) >= 0:
            name = rewards[i]
            sx, sy = p.xy(_reward_city_tile(turn, m))
            add(i, {"type": "LEVEL_UP", "repr": f"LEVEL_UP by city {city_id_at(sx, sy, size)} with bonus {name}",
                    "levelup_choice": name, "target_x": sx, "target_y": sy, "target_tile": sx * size + sy,
                    **city_fields(sx, sy)})
        elif kind == "Build" and dst >= 0 and option in HARVEST_TO_RESOURCE and int(p["ruling_city"][tx, ty]) >= 0:
            cx, cy = p.xy(int(p["ruling_city"][tx, ty]))
            name = HARVEST_TO_RESOURCE[option]
            add(i, {"type": "RESOURCE_GATHERING", "repr": f"RESOURCE_GATHERED by city {city_id_at(cx, cy, size)} : {name}",
                    "resource_type": name, "star_cost": price, "target_x": tx, "target_y": ty,
                    "target_tile": tx * size + ty, **city_fields(cx, cy)})
        elif kind == "Build" and dst >= 0 and option in buildings and int(p["ruling_city"][tx, ty]) >= 0:
            cx, cy = p.xy(int(p["ruling_city"][tx, ty]))
            name = buildings[option]
            add(i, {"type": "BUILD", "repr": f"BUILD by city {city_id_at(cx, cy, size)} at {tx} : {ty} : {name}",
                    "building_type": name, "star_cost": price, "target_x": tx, "target_y": ty,
                    "target_tile": tx * size + ty, **city_fields(cx, cy)})
        else:
            skip(kind)
    return legal, index, unmapped


_NO_FAMILY = object()  # full_game_move: a kind of the full game whose raw id no family carries (noted, left out)


def full_game_move(kind: str, src: int, dst: int, option: int, opponent: int, price: int, p: Planes, me: int,
                   n_seats: int, size: int):
    """The full game's action dict for one engine move (CHANGELOG 185), None when an ordinary translate_moves branch
    takes it (its family exists already), or _NO_FAMILY when its raw id is outside what the families carry. New
    families carry the raw id in "game_id" and their tile in target_x / target_y (environment_contract
    FULL_GAME_FAMILIES); per-seat diplomacy carries the seat offset from us in "target_tribe_id"."""
    from pol_env.Tribes.py import environment_contract as EC
    from pol_env.Tribes.py.full_game import seat_offset

    def tile_of(*cands):
        for t in cands:
            if t >= 0:
                return p.xy(t)
        return None

    def tile_action(family: str, xy, variant=None, star_cost=0, ruling=None):
        if xy is None:
            return _NO_FAMILY
        if variant is not None:
            ids = EC.FULL_GAME_FAMILIES[family][1]
            if int(variant) not in ids:
                return _NO_FAMILY
        x, y = xy
        a = {"type": family, "repr": f"{family} {'' if variant is None else int(variant)} at {x} : {y}",
             "star_cost": max(0, int(star_cost)), "src_x": x, "src_y": y, "target_x": x, "target_y": y}
        if variant is not None:
            a["game_id"] = int(variant)
        return a

    def seat_action(family: str, extra=None):
        k = seat_offset(me, opponent, n_seats) if opponent > 0 else -1
        if not 1 <= k < EC.DIPLOMACY_MAX_TRIBES:
            return _NO_FAMILY
        return {"type": family, "repr": f"{family} by tribe 0 toward tribe {k}", "tribe_id": 0,
                "target_tribe_id": int(k), **(extra or {})}

    if kind == "BreakPeace":
        return seat_action("BREAK_PEACE")
    if kind == "PeaceTreaty":
        return seat_action("OFFER_PEACE")
    if kind == "PeaceRequestResponse":
        return seat_action("ACCEPT_PEACE" if option == 1 else "DECLINE_PEACE")
    if kind == "EstablishEmbassy":
        return seat_action("BUILD_EMBASSY", {"star_cost": max(0, int(price))})
    if kind == "Upgrade":
        return tile_action("UPGRADE", tile_of(src, dst), option, price)
    if kind in EC.FULL_GAME_KIND_FAMILIES:
        return tile_action(EC.FULL_GAME_KIND_FAMILIES[kind], tile_of(src, dst), None, price)
    if kind == "ClearTileEffect":
        return tile_action("CLEAR_TILE_EFFECT", tile_of(src, dst), option, price)
    if kind == "Train" and option not in EC.FULL_GAME_TRAINABLE_UNIT_IDS:
        return tile_action("GAME_TRAIN", tile_of(dst, src), option, price)
    if kind == "Research" and option not in TECH_TO_OURS and option > TECH_BASIC:
        if option not in EC.GAME_RESEARCH_IDS:
            return _NO_FAMILY
        return {"type": "GAME_RESEARCH", "repr": f"GAME_RESEARCH by tribe 0 : {int(option)}", "tribe_id": 0,
                "game_id": int(option), "star_cost": max(0, int(price))}
    if kind == "Build" and dst >= 0 and option in (EC.FULL_GAME_CLEAR_FOREST_BUILD, EC.FULL_GAME_GROW_FOREST_BUILD):
        # engine-checked (tools/tests/test_full_game.py): Build 10 turns forest into field, Build 14 field into forest
        tx, ty = p.xy(dst)
        our = "CLEAR_FOREST" if option == EC.FULL_GAME_CLEAR_FOREST_BUILD else "GROW_FOREST"
        a = {"type": our, "repr": f"{our} at {tx} : {ty}", "star_cost": max(0, int(price)), "target_x": tx,
             "target_y": ty, "target_tile": tx * size + ty}
        ruling = int(p["ruling_city"][tx, ty])
        if ruling >= 0:
            cx, cy = p.xy(ruling)
            a.update({"city_id": city_id_at(cx, cy, size), "city_x": cx, "city_y": cy, "city_tile": cx * size + cy,
                      "src_x": cx, "src_y": cy, "repr": f"{our} by city {city_id_at(cx, cy, size)} at {tx} : {ty}"})
        return a
    if kind == "Build" and dst >= 0 and option not in EC.FULL_GAME_MAPPED_BUILD_IDS:
        return tile_action("GAME_BUILD", p.xy(dst), option, price)
    return None


def heuristic_move(turn) -> int:
    """A fallback that needs no policy: capture, else an attack the preview says kills, else end the turn.
    Never resigns."""
    kinds = _kind_names(turn)
    moves = np.asarray(turn.moves)
    names = [kinds.get(int(_field(turn, "move_fields", m, "kind")), "") for m in moves]
    for i, n in enumerate(names):
        if n == "Capture":
            return i
    previews = np.asarray(getattr(turn, "previews", np.zeros((0, 4))))
    if previews.ndim == 2 and len(previews) == len(moves) and "flags" in turn.names.get("preview_fields", []):
        flags_col = list(turn.names["preview_fields"]).index("flags")
        for i, n in enumerate(names):
            if n == "Attack" and int(previews[i, flags_col]) & 1 and not int(previews[i, flags_col]) & 2:
                return i
    if "EndTurn" in names:
        return names.index("EndTurn")
    for i, (n, m) in enumerate(zip(names, moves)):  # decline a peace request: capture-the-capital needs the war
        if n == "PeaceRequestResponse" and int(_field(turn, "move_fields", m, "option")) == 0:
            return i
    safe = [i for i, n in enumerate(names) if n not in NEVER]
    if safe:
        return safe[0]
    # Only EndMatch and Resign left (the game is over): confirm with EndMatch, never Resign.
    return names.index("EndMatch") if "EndMatch" in names else 0


class PolicyEncoder:
    """Runs a combat checkpoint on translated turns with the wrapper's own encoding code.

    Built once: sets the combat environment variables from the checkpoint (as tools/evaluate_combat.py does),
    starts the wrapper, resets it on a validation map (for its catalog and settings), and loads the agent."""

    def __init__(self, model_path: Path | None, device: str = "cpu", agent=None, max_turns: int | None = None,
                 meta: dict | None = None):
        """`meta` (a checkpoint's .action_interface.json contents) stands in for `model_path`'s, for tests."""
        import torch

        from pol_env.Tribes.py.environment_contract import (
            COMBAT_RULES_OFF_ENV_VAR, environment_compatibility_metadata, extra_actions_of_version,
            fog_memory_of_version, read_checkpoint_metadata, rules_off_of_version, unit_status_of_version,
            validate_checkpoint_compatibility, monuments_of_version, diplomacy_tech_of_version, tribe_inputs_of_version,
        )
        from tools.evaluate_combat import clear_training_only_environment, environment_settings

        self.torch = torch
        self.device = torch.device(device)
        if meta is None and model_path:
            meta = read_checkpoint_metadata(str(model_path))
        rules, turns, max_legal = environment_settings(meta, "polytopia_2_15", max_turns or 20)
        version = meta.get("phase1_environment_version") if meta else None
        if meta is not None:
            if fog_memory_of_version(version):
                raise SystemExit("Fog-memory checkpoints are not supported on the arena (its memory is not rebuilt)")
            if (int(meta.get("map_width", 11)), int(meta.get("map_height", 11))) != (11, 11):
                raise SystemExit("Only 11x11 checkpoints are supported")
        # The checkpoint's interface, as tools/evaluate_combat.py sets it: unit status (observation planes and
        # attack-outcome features), the wrapper rules it trained without, and its extra action families.
        self.unit_status = bool(unit_status_of_version(version)) if version else False
        self.tribe_inputs = bool(tribe_inputs_of_version(version)) if version else False
        self.rules_off = sorted(rules_off_of_version(version)) if version else []
        self.extra_actions = list(extra_actions_of_version(version)) if version else []
        clear_training_only_environment(os.environ)
        _use_bundled_jdk()
        self._env = {
            "POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1", "POLYVISION_SOLO_NO_OPPONENT_MODE": "0",
            "POLYVISION_LEVEL_POOL_GLOB": "levels/phase2_pool_1v1/validation/*.csv",
            "POLYVISION_LEVEL_SELECTION_MODE": "round_robin", "POLYVISION_INFO_MODE": "fast",
            "POLYVISION_MAX_TURNS": str(turns), "POLYVISION_RULES": rules, "POLYVISION_FOG_MEMORY": "0",
            "POLYVISION_MAX_LEGAL_ACTIONS": str(max_legal),
            "POLYVISION_UNIT_STATUS": "1" if self.unit_status else "0",
            "POLYVISION_TRIBE_INPUTS": "1" if self.tribe_inputs else "0",
            COMBAT_RULES_OFF_ENV_VAR: ",".join(self.rules_off),
            "POLYVISION_COMBAT_EXTRA_ACTIONS": ",".join(self.extra_actions),
            # monuments only for a checkpoint that trained with them (translate reads this; CHANGELOG 123)
            "POLYVISION_POLYBOTS_MONUMENTS": "1" if monuments_of_version(version or "") else "0",
            # DIPLOMACY research likewise (CHANGELOG 157)
            "POLYVISION_POLYBOTS_DIPLOMACY_TECH": "1" if diplomacy_tech_of_version(version or "") else "0",
        }
        os.environ.update(self._env)
        from pol_env.Tribes.py.register_env import TribesGymWrapper

        cwd = os.getcwd()
        os.chdir(REPO_ROOT)  # the level pool glob is relative to the repository
        try:
            self.wrapper = TribesGymWrapper()
            self.wrapper.reset(seed=0)
        finally:
            os.chdir(cwd)
        self.wrapper._controlled_tribe_id = 0
        self.max_legal = int(max_legal)
        self.meta = meta
        self.agent = agent
        # Boards above 11x11 (see `SizedPolicy`): one more wrapper per size, built on first use.
        self.wrappers = {BOARD_SIZE: self.wrapper}
        self.sized: dict[int, SizedPolicy] = {}
        self._last_wrapper = self.wrapper
        if meta is not None:  # the wrapper must give exactly the interface the checkpoint was trained on
            env_meta = environment_compatibility_metadata(self.wrapper, actor_mode=meta["actor_mode"],
                                                          max_legal_actions=meta["max_legal_actions"])
            validate_checkpoint_compatibility(meta, env_meta)
        if meta is not None and agent is None:
            from py_rl.cleanrl.cleanrl.agent_factory import make_agent
            from py_rl.cleanrl.cleanrl.obs_normalization import observation_normalization_from_metadata

            adapter = SimpleNamespace(single_observation_space=self.wrapper.observation_space,
                                      single_action_space=self.wrapper.action_space)
            self.agent = make_agent(adapter, network_arch=meta.get("network_arch", "mlp"), actor_mode=meta["actor_mode"],
                                    max_legal_actions=meta["max_legal_actions"],
                                    legal_action_feature_dim=meta["legal_action_feature_dim"],
                                    observation_normalization=observation_normalization_from_metadata(meta)).to(self.device)
            self.agent.load_state_dict(torch.load(model_path, map_location=self.device))
            self.agent.eval()

    def supports_size(self, size: int) -> bool:
        """Whether the policy can play an n x n board: 11 always; larger ones need the composed spatial network
        (convolutions, a pooled embedding and per-tile action features: no layer depends on the board size)."""
        if int(size) == BOARD_SIZE:
            return True
        meta = self.meta or {}
        return (meta.get("network_arch") == "spatial_resnet_composed" and not meta.get("observation_normalization")
                and getattr(self.agent, "composed_actions", False))

    def wrapper_for(self, size: int):
        """The wrapper that encodes an n x n board: the checkpoint's own for 11, else one reset on a plain n x n
        level with the same settings (its catalog and observation follow the board), checked to differ from the
        checkpoint's interface in geometry only."""
        size = int(size)
        if size in self.wrappers:
            return self.wrappers[size]
        from pol_env.Tribes.py.environment_contract import (
            environment_compatibility_metadata, validate_checkpoint_compatibility,
        )
        from pol_env.Tribes.py.register_env import TribesGymWrapper

        level_dir = Path(tempfile.mkdtemp(prefix=f"arena_level_{size}_"))
        level = level_dir / f"plain_{size}.csv"
        level.write_text(plain_level(size))
        env = {**self._env, "POLYVISION_LEVEL_POOL_GLOB": str(level), "POLYVISION_MAX_LEGAL_ACTIONS": str(LARGE_MAX_LEGAL)}
        saved = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            w = TribesGymWrapper()
            w.reset(seed=0)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        w._controlled_tribe_id = 0
        if self.meta is not None:
            env_meta = environment_compatibility_metadata(w, actor_mode=self.meta["actor_mode"],
                                                          max_legal_actions=LARGE_MAX_LEGAL)
            geometry = {k: env_meta[k] for k in GEOMETRY_KEYS if k in env_meta}
            validate_checkpoint_compatibility({**self.meta, **geometry}, env_meta)
        self.wrappers[size] = w
        return w

    def encode(self, obs: dict, legal: list[dict], turn_count: int):
        """(obs vector, legal ids, valid mask, features, global id -> index into `legal`), as the env builds them."""
        w = self.wrapper_for(board_size_of(obs))
        self._last_wrapper = w
        w._turn_count = int(turn_count)
        action_mask, id_to_raw, _diag = w._build_action_mask_and_mapping(legal, obs=obs)
        ids, valid, _n = w._build_legal_slot_tensors(action_mask)
        feats = w._build_legal_action_features_padded(ids, valid, id_to_raw, legal, obs)
        vec = w._dict_to_array(obs)
        return vec, np.asarray(ids), np.asarray(valid, dtype=bool), np.asarray(feats, dtype=np.float32), id_to_raw

    def logits(self, size: int, vec, ids, valid, feats) -> np.ndarray:
        """The policy's logit per legal slot (-inf where not valid)."""
        torch = self.torch
        args = (torch.as_tensor(vec, dtype=torch.float32, device=self.device).reshape(1, -1),
                torch.as_tensor(ids, dtype=torch.long, device=self.device).reshape(1, -1),
                torch.as_tensor(valid, dtype=torch.bool, device=self.device).reshape(1, -1),
                torch.as_tensor(feats, dtype=torch.float32, device=self.device).unsqueeze(0))
        with torch.inference_mode():
            if int(size) == BOARD_SIZE:
                out = self.agent.get_action_distribution(args[0], legal_global_ids=args[1],
                                                         legal_action_valid_mask=args[2],
                                                         legal_action_features=args[3]).logits[0]
            else:
                if size not in self.sized:
                    self.sized[size] = SizedPolicy(self.agent, size, int(self.wrapper_for(size).action_space.n),
                                                   self.extra_actions, self.device)
                out = self.sized[size].logits(*args)[0]
        logits = out.detach().cpu().numpy().astype(np.float64)
        logits[~np.asarray(valid, dtype=bool)] = -np.inf
        return logits

    def choose(self, obs: dict, legal: list[dict], turn_count: int) -> int | None:
        """The index into `legal` of the policy's highest-logit action, or None if no action survived encoding or
        the board is one the policy cannot play."""
        size = board_size_of(obs)
        if not self.supports_size(size):
            return None
        vec, ids, valid, feats, id_to_raw = self.encode(obs, legal, turn_count)
        if not valid.any():
            return None
        slot = int(np.argmax(self.logits(size, vec, ids, valid, feats)))
        return int(id_to_raw[int(ids[slot])])

    def queued_village_captures(self) -> set[int]:
        """The units the last `encode` held back for a village capture. With fewer than 2 cities the env takes
        village captures out of the policy's choice and plays them when the policy ends its turn; the bot does
        the same (`ArenaBot`)."""
        return {int(u) for u in getattr(self._last_wrapper, "_queued_village_capture_unit_ids", set())}

    def close(self):
        for w in self.wrappers.values():
            w.close()


BOARD_SIZE = 11  # what our checkpoints were trained on
# Legal moves per decision on a board above 11x11 (the network takes any number; the 11x11 wrapper keeps the
# checkpoint's own limit). A turn with more is played by the heuristic.
LARGE_MAX_LEGAL = 4096
# The interface fields that follow the board, so may differ from the checkpoint's on a larger board.
GEOMETRY_KEYS = ("map_width", "map_height", "observation_dim", "action_space_n", "global_action_space_n",
                 "action_catalog_fingerprint", "action_offset_table_hash", "max_legal_actions")


def board_size_of(obs: dict) -> int:
    return len(obs["board"]["terrain"])


def plain_level(size: int) -> str:
    """A Tribes level CSV: an n x n field with two capitals. Only its size matters (the wrapper's catalog and
    observation geometry); the arena's own board is what the policy sees."""
    rows = [[".:"] * size for _ in range(size)]
    rows[2][2], rows[size - 3][size - 3] = "c:1", "c:2"
    return "\n".join(",".join(r) for r in rows) + "\n"


class SizedPolicy:
    """The composed spatial network (`spatial_resnet_composed`) on an n x n board. Its weights do not depend on the
    board: 3x3 convolutions pooled to one embedding, an embedding per action type, and per-tile features read
    from the convolution grid at an action's tiles. Only three things in SpatialResNetAgent assume 11x11, and
    this redoes them for n: the reshape of the spatial planes, the tile a normalised coordinate falls on, and
    the action-type table of the n x n catalog. On 11x11 it gives the agent's own logits (tested)."""

    def __init__(self, agent, size: int, n_actions: int, extra_actions, device):
        import torch

        from py_rl.cleanrl.cleanrl.action_types import action_type_table_for_action_space

        table = action_type_table_for_action_space(int(n_actions), int(size), int(size),
                                                   extra_actions=tuple(extra_actions))
        if [name for name, _, _ in table] != list(agent.action_type_names):
            raise ValueError(f"the {size}x{size} catalog's action types differ from the checkpoint's")
        self.agent, self.size, self.torch = agent, int(size), torch
        self.starts = torch.tensor([s for _, s, _ in table], dtype=torch.long, device=device)
        self.has_tile = torch.tensor([t for _, _, t in table], dtype=torch.bool, device=device)

    def logits(self, x, legal_ids, valid, features):
        torch, a, n = self.torch, self.agent, self.size
        c = a.spatial_channels
        spatial = x[:, :c * n * n].contiguous().view(-1, c, n, n)
        spatial_emb, grid = a.spatial_backbone(spatial, return_grid=True)
        # scalar_embedding: the agent's own scalar branch, with the opponent-tribe guess fed back (+tribe_guess)
        h = a.state_fusion(torch.cat([spatial_emb, a.scalar_embedding(spatial_emb, x[:, c * n * n:].contiguous())],
                                     dim=-1))
        ids = legal_ids.long()
        types = torch.bucketize(ids.clamp(min=0).contiguous(), self.starts, right=True) - 1
        features = features.float()
        xy = (features[..., 43:47].clamp(0, 1) * (n - 1)).round().long()
        flat = grid.flatten(2).transpose(1, 2)  # planes are flattened [x, y]
        local = torch.cat([flat.gather(1, (xy[..., o] * n + xy[..., o + 1]).unsqueeze(-1).expand(-1, -1, flat.shape[-1]))
                           for o in (0, 2)], dim=-1)
        parts = [h.unsqueeze(1).expand(-1, ids.shape[1], -1), a.action_type_embedding(types),
                 a.action_feature_encoder(features), local * self.has_tile[types].unsqueeze(-1).to(local.dtype)]
        return a.action_scorer(torch.cat(parts, dim=-1)).squeeze(-1).masked_fill(~valid.bool(), -1e8)


def _use_bundled_jdk():
    runtimes = [REPO_ROOT / ".runtime"] + ([REPO_ROOT.parents[2] / ".runtime"] if REPO_ROOT.parent.name == "worktrees" else [])
    jdks = [j for r in runtimes for j in sorted(r.glob("jdk-*/Contents/Home"))]
    if jdks:
        os.environ["JAVA_HOME"] = str(jdks[-1])
        os.environ["PATH"] = str(jdks[-1] / "bin") + os.pathsep + os.environ.get("PATH", "")


@dataclass
class GameState:
    turns_ended: int = 0
    decisions_this_turn: int = 0
    decisions: int = 0
    policy_moves: int = 0
    fallback_moves: int = 0
    deferred_captures: int = 0
    low_time_moves: int = 0
    # units whose village capture is played before the END_TURN the policy chose (None: not ending a turn)
    pending_captures: set | None = None
    unmapped: dict = field(default_factory=dict)
    notes: dict = field(default_factory=dict)


class ArenaBot:
    """`decide(turn)` for polybots_arena.client: per game, translate, ask the policy, fall back if needed."""

    def __init__(self, choose: Callable[[dict, list, int], int | None] | None, record_dir: Path | None = None,
                 log: Callable[[str], None] = print, queued_captures: Callable[[], set] | None = None):
        self.choose, self.record_dir, self.log = choose, record_dir, log
        self.queued_captures = queued_captures
        self.games: dict[str, GameState] = {}

    def decide(self, turn) -> int:
        g = self.games.setdefault(str(getattr(turn, "game", "")), GameState())
        index, source = self._pick(turn, g)
        g.decisions += 1
        kinds = _kind_names(turn)
        kind = kinds.get(int(_field(turn, "move_fields", np.asarray(turn.moves)[index], "kind")), "")
        if kind == "EndTurn":
            g.turns_ended += 1
            g.decisions_this_turn = 0
            g.pending_captures = None
        else:
            g.decisions_this_turn += 1
        if source == "policy":
            g.policy_moves += 1
        elif source == "deferred_capture":
            g.deferred_captures += 1
        elif source == "low_time":
            g.low_time_moves += 1
        else:
            g.fallback_moves += 1
        if self.record_dir is not None:
            record_turn(turn, self.record_dir, index, source)
        return int(index)

    def _pick(self, turn, g: GameState) -> tuple[int, str]:
        kinds = _kind_names(turn)
        names = [kinds.get(int(_field(turn, "move_fields", m, "kind")), "") for m in np.asarray(turn.moves)]
        if g.decisions_this_turn >= turn_cap(int(turn.size)) and "EndTurn" in names:
            return names.index("EndTurn"), "turn_cap"
        if self.choose is None:
            return heuristic_move(turn), "heuristic"
        time_left = getattr(turn, "time_left", None)
        if time_left is not None and float(time_left) < LOW_TIME_SECONDS:
            return heuristic_move(turn), "low_time"
        if g.pending_captures is not None:
            return self._end_turn(turn, g, names)
        try:
            tr = translate(turn, g.turns_ended)
            for k, v in tr.unmapped.items():
                g.unmapped[k] = g.unmapped.get(k, 0) + v
            for k, v in tr.notes.items():
                g.notes[k] = g.notes.get(k, 0) + v
            raw = self.choose(tr.obs, tr.legal, g.turns_ended) if tr.legal else None
        except Exception as e:  # a turn we cannot encode is played by the heuristic, not lost to an error
            self.log(json.dumps({"event": "encode_failed", "error": repr(e)[:300]}))
            return heuristic_move(turn), "heuristic"
        if raw is None:
            return heuristic_move(turn), "heuristic"
        index = tr.arena_index[raw]
        if names[index] in NEVER:  # cannot happen (never translated); kept as a guard
            return heuristic_move(turn), "heuristic"
        if names[index] == "EndTurn" and self.queued_captures is not None:
            queued = set(self.queued_captures())
            if queued:
                g.pending_captures = queued
                return self._end_turn(turn, g, names, tr)
        return index, "policy"

    def _end_turn(self, turn, g: GameState, names: list[str], tr: Translation | None = None) -> tuple[int, str]:
        """The policy's END_TURN, as the env plays it: first each held-back village capture (while we own fewer
        than 2 cities), then the end of the turn."""
        try:
            tr = tr or translate(turn, g.turns_ended)
            cities = sum(1 for c in tr.obs["city"].values() if c["tribeID"] == 0)
            for raw, a in enumerate(tr.legal):
                if (cities < 2 and a["type"] == "CAPTURE" and a["capture_type"] == "VILLAGE"
                        and a["unit_id"] in g.pending_captures):
                    g.pending_captures.discard(a["unit_id"])
                    return tr.arena_index[raw], "deferred_capture"
        except Exception as e:
            self.log(json.dumps({"event": "encode_failed", "error": repr(e)[:300]}))
        g.pending_captures = None
        return (names.index("EndTurn"), "policy") if "EndTurn" in names else (heuristic_move(turn), "heuristic")

    def summary(self) -> dict:
        return {gid: vars(g) for gid, g in self.games.items()}


def turn_cap(size: int) -> int:
    return int(MAX_DECISIONS_PER_TURN * max(1.0, (int(size) / BOARD_SIZE) ** 2))


def pick_tribe(pick) -> int:
    """`choose` for polybots_arena's open tribe rule: our preferred tribe among those offered."""
    offered = [int(t) for t in pick.tribes]
    return next((t for t in TRIBE_PREFERENCE if t in offered), offered[0])


TURN_ARRAYS = ("tiles", "scalars", "players", "tech", "moves", "previews", "defence", "max_health")


def record_turn(turn, out_dir: Path, chosen: int, source: str) -> Path:
    """Save one turn (its arrays, names and our choice) as an .npz that `load_turn` reads back."""
    out_dir.mkdir(parents=True, exist_ok=True)
    game = str(getattr(turn, "game", "game"))
    n = len(list(out_dir.glob(f"{game}_*.npz")))
    path = out_dir / f"{game}_{n:05d}.npz"
    arrays = {k: np.asarray(getattr(turn, k)) for k in TURN_ARRAYS if getattr(turn, k, None) is not None}
    meta = {"game": game, "seat": getattr(turn, "seat", None), "size": int(turn.size),
            "time_left": getattr(turn, "time_left", None), "income": getattr(turn, "income", None),
            "names": turn.names, "chosen": int(chosen), "source": source, "adapter": ADAPTER_VERSION}
    np.savez_compressed(path, meta=np.array(json.dumps(meta, default=str)), **arrays)
    return path


def load_turn(path: Path) -> SimpleNamespace:
    """A turn saved by `record_turn`, with the attributes `decide` reads."""
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        arrays = {k: data[k] for k in data.files if k != "meta"}
    return SimpleNamespace(**arrays, **{k: meta[k] for k in ("game", "seat", "size", "time_left", "income", "names")},
                           chosen=meta["chosen"], source=meta["source"])


def parse_args(argv=None):
    a = argparse.ArgumentParser(description="Play a PolyAI combat checkpoint on PolyBot Arena")
    a.add_argument("--model-path", type=Path, help="X.cleanrl_model (its .action_interface.json must sit beside it)")
    a.add_argument("--heuristic-only", action="store_true", help="play the fallback heuristic only (no checkpoint)")
    a.add_argument("--version", required=True, help="version label shown on the arena table (new label = fresh rating)")
    a.add_argument("--url", default=ARENA_URL)
    a.add_argument("--sizes", type=int, nargs="+", default=list(ARENA_SIZES), choices=ARENA_SIZES,
                   help="board sizes to accept (default all: the open table needs every size)")
    a.add_argument("--maps", type=int, nargs="+", default=list(ARENA_MAPS), choices=ARENA_MAPS,
                   help="map types to accept: 1 dryland (all our combat training maps), 2 lakes, 3 continents, "
                        "4 archipelago, 5 water world, 6 pangea (default all: the open table needs every type)")
    a.add_argument("--tribe-rules", nargs="+", default=["open"], choices=["open", "mirror", "random"],
                   help="open: the bot picks its tribe (TRIBE_PREFERENCE); mirror, random: drawn by the arena")
    a.add_argument("--games", type=int, default=1, help="games at once (1 to 4)")
    a.add_argument("--record", type=Path, help="save every turn here as .npz (to check the id tables)")
    a.add_argument("--device", default="cpu")
    args = a.parse_args(argv)
    if not args.heuristic_only and args.model_path is None:
        a.error("--model-path is required unless --heuristic-only")
    return args


def main(argv=None):
    args = parse_args(argv)
    token = os.environ.get(TOKEN_ENV_VAR, "").strip()
    if not token:
        raise SystemExit(f"Set {TOKEN_ENV_VAR} to the bot's token (from /arena register); it is never read from a file")
    try:
        from polybots_arena import client, protocol
    except ImportError:
        raise SystemExit("pip install polybots-arena first (https://github.com/polybots-dev/polybots-arena)")
    if int(getattr(protocol, "VERSION", 0)) < 3 or "open" not in getattr(protocol, "TRIBE_RULES", ()):
        raise SystemExit("polybots-arena is older than 0.3.0 (protocol 3, the open tribe rule), and the arena "
                         "refuses it: pip install -U git+https://github.com/polybots-dev/polybots-arena")
    encoder = None if args.heuristic_only else PolicyEncoder(args.model_path.resolve(), device=args.device)
    bot = ArenaBot(encoder.choose if encoder else None, record_dir=args.record,
                   queued_captures=encoder.queued_village_captures if encoder else None)
    started = time.time()
    try:
        client.play(bot.decide, args.url, token=token, version=args.version, games=args.games,
                    sizes=args.sizes, maps=args.maps, tribe_rules=args.tribe_rules, choose=pick_tribe)
    finally:
        print(json.dumps({"event": "stopped", "seconds": round(time.time() - started), "games": bot.summary()},
                         default=str))
        if encoder:
            encoder.close()


if __name__ == "__main__":
    main()
