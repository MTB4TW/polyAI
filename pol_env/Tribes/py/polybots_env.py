"""Combat (Phase 2) training on polybots-engine: the real Polytopia rules (rules version 124) instead of Tribes.

polybots-engine (https://github.com/polybots-dev/polybots-engine, Apache-2.0) is a Rust simulator of the real game,
exposed as the numpy package `engine_fast`. Since 0.2.0 the package carries the rules of version 124 (Midjiwan's
rule values, in the engine's format), so no copy of the game is needed; `ENGINE_FAST_RULES` may name another rule
file. See docs/polybots-engine.md.

How a decision is made
- `engine_fast.Batch` holds the game. For the player to move it gives a view (tile planes, scalars, players, techs)
  and the legal moves; the same arrays the PolyBot Arena sends a bot, because the arena runs this engine.
- `tools/arena_bot.translate` turns that view into our combat observation dict and legal-action dicts (Tribes
  format), and the Tribes wrapper's own code encodes them (`WrapperEncoder`), so a policy sees exactly the inputs
  it was trained with on Tribes: same observation layout, action catalog and legal-action features. That is what
  lets `--init-from` fine-tune a Tribes-trained combat checkpoint on the real rules.
- The Tribes wrapper is started once per process, on a Tribes level, only for its catalog and settings; the JVM
  plays no game.
- The learner is one seat; the other seat is a scripted bot (`rush`, the default, or the adapter's fallback
  `heuristic`) or, with the self-play league (POLYVISION_COMBAT_LEAGUE=1), a checkpoint snapshot.

Reward: the Tribes combat reward (win/loss/timeout outcome + the "who is ahead" potential + opt-in events), with the
true per-side totals rebuilt from the learner's view and the opponent's own view (`other_view`). See
`combat_state_from_views` for what is exact and what is approximate.

Switch: POLYVISION_ENGINE=polybots together with combat mode (POLYVISION_COMBAT_MODE=1 / POLYVISION_PHASE=2).
The default engine stays Tribes; Phase 1 never imports this module.

Settings (environment variables; defaults in brackets):
  POLYVISION_POLYBOTS_SIZE [11]            board side (the network and the Tribes catalog must have the same size)
  POLYVISION_POLYBOTS_MAP [1]              map preset: 1 drylands, 2 lakes, 3 continents, 4 archipelago,
                                           5 water world, 6 pangea; several with commas (drawn per game)
  POLYVISION_POLYBOTS_MODE [4]             game mode: 4 might (win by capturing the capitals, our CAPITALS mode)
  POLYVISION_POLYBOTS_LEARNER_TRIBES [4]   game tribe ids for the learner (4 Bardur), drawn per game
  POLYVISION_POLYBOTS_OPPONENT_TRIBES [7,13,10]  the opponent's (Imperius, Xin-xi, Oumaji: our training mix)
  POLYVISION_POLYBOTS_OPPONENT [rush]      rush | heuristic | random | champion_polybots[:sample] | kevinz:BOT[+search]
                                           (league games replace it by snapshots). champion_polybots is kevinz917's
                                           frozen champion (raw policy) ported onto this engine (tools/kevinz_bot/
                                           champion.py: numpy, in-process); it always plays Bardur. kevinz:champion
                                           is the same bot on its own policy server; it needs
                                           POLYVISION_POLYBOTS_ENGINE_MODULE=tools.kevinz_bot.engine (their engine,
                                           rules 123). docs/kevinz-bot.md
  POLYVISION_COMBAT_LEAGUE_SCRIPTED []     with the league: champion_polybots or kevinz:BOT takes the snapshot's place
                                           in a share
  POLYVISION_COMBAT_LEAGUE_SCRIPTED_PROB [0.25]  of the games (an exploiter's mix of league and frozen champion)
                                           (with POLYVISION_COMBAT_LEAGUE_MIX the champion is a PFSP member of the
                                           league instead, no fixed share; SCRIPTED_PROB 0 leaves it out)
  POLYVISION_POLYBOTS_SWAP_PROB [0]        share of games where the learner is seat 2 (without the league; with
                                           it, POLYVISION_COMBAT_LEAGUE_SWAP_PROB decides)
  POLYVISION_POLYBOTS_ACTION_LIMIT [3000]  engine decisions (both seats) before a game is truncated
  POLYVISION_POLYBOTS_MAX_DECISIONS [1000] learner decisions per game before it is truncated (Tribes: 1000)
  POLYVISION_POLYBOTS_IDS [rules]          rules: derive unit/tech/resource/tribe ids from the rule data's names
                                           (fixes the adapter's assumed ids); adapter: keep the adapter's tables
  POLYVISION_MAX_TURNS [20]                learner turns per game (each side plays at most this many)
  POLYVISION_POLYBOTS_MONUMENTS [0]        1: monument Build moves are legal BUILD actions and built monuments are
                                           shown (version +monuments_v1; set from the checkpoint; CHANGELOG 123)
  POLYVISION_POLYBOTS_ENGINE_MODULE [engine_fast]  the engine module (tools.tests.polybots_fakes: a scripted fake
                                           game, to smoke-test the trainer without rule data)
"""

from __future__ import annotations

import copy
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import arena_bot as ab  # noqa: E402
from pol_env.Tribes.py import polybots_fast_encoder as fast_encoder  # noqa: E402

ENGINE_ENV_VAR = "POLYVISION_ENGINE"
ENV_ID = "PolybotsCombat-v0"
GYM_MAKE_ID = f"pol_env.Tribes.py.polybots_env:{ENV_ID}"  # importable from spawned vector-env workers
RULES_ENV_VAR = "ENGINE_FAST_RULES"  # optional since engine_fast 0.2.0, which carries rules version 124
RULES_JSON_ENV_VAR = "POLYVISION_POLYBOTS_RULES_JSON"  # a rule file read only for ids (never passed to the engine)
# Inserted into the Tribes environment version (before "+rules_..."): checkpoints trained here are refused by the
# Tribes tools, and the Tribes checkpoint with the same version minus this marker is accepted here on purpose.
VERSION_MARKER = "+polybots_r124_v1"
# The same for kevinz917's engine (tools/kevinz_bot.engine: the game's rules 2.17.3 = version 123, Bardur only).
KEVINZ_VERSION_MARKER = "+kevinz_r123_v1"
KEVINZ_ENGINE_MODULE = "tools.kevinz_bot.engine"
ENGINE_RULES_VERSION = 124

# Game ids (polybots-engine src/mapgen.rs, src/reset.rs, arena README).
MAP_PRESETS = {1: "drylands", 2: "lakes", 3: "continents", 4: "archipelago", 5: "water_world", 6: "pangea"}
MODE_MIGHT = 4
TRIBE_BARDUR, TRIBE_IMPERIUS, TRIBE_XIN_XI, TRIBE_OUMAJI = 4, 7, 13, 10
# Training seeds start here; evaluation uses seeds below it (tools/evaluate_polybots.py), so they never overlap.
TRAINING_SEED_BASE = 1_000_000
_REFUSAL_WARNED: set = set()  # refusal reasons already printed by reset (CHANGELOG 224): once per process per reason
STATUS_EMPTY, STATUS_PLAYING, STATUS_ENDED, STATUS_TRUNCATED, STATUS_REFUSED, STATUS_FAILED = range(6)
APPLIED_TAKEN = 1
PREVIEW_KILLS, PREVIEW_ATTACKER_DIES, PREVIEW_RETALIATION = 1, 2, 4

# Real-game unit statistics by our unit name: (cost, max health, movement, range). Used for the reward's unit
# value and the opt-in shaping terms; replaced by the rule data's own numbers when it is loaded (`apply_rule_ids`).
UNIT_STATS = {"WARRIOR": (2, 10, 1, 1), "RIDER": (3, 10, 2, 1), "DEFENDER": (3, 15, 1, 1),
              "SWORDMAN": (5, 15, 1, 1), "ARCHER": (3, 10, 1, 2), "CATAPULT": (8, 10, 1, 3),
              "KNIGHT": (8, 10, 3, 1), "MIND_BENDER": (5, 10, 1, 1), "SUPERUNIT": (10, 40, 1, 1),
              "CLOAK": (8, 5, 2, 1), "DAGGER": (2, 10, 1, 1)}
VETERAN_HEALTH = 5


def polybots_enabled(environ=None) -> bool:
    """POLYVISION_ENGINE: "tribes" (default) or "polybots"."""
    environ = os.environ if environ is None else environ
    raw = str(environ.get(ENGINE_ENV_VAR, "") or "").strip().lower()
    if raw in ("", "tribes"):
        return False
    if raw == "polybots":
        return True
    raise ValueError(f"{ENGINE_ENV_VAR}={raw!r}: expected tribes or polybots")


UNIT_SAFETY_ENV_VAR = "POLYVISION_POLYBOTS_UNIT_SAFETY"  # the PolicySeat play-time unit-safety filter (default 0)
UNIT_SAFETY_LEVELS = {"0": 0, "off": 0, "": 0, "1": 1, "basic": 1, "on": 1, "true": 1, "2": 2, "strict": 2}
UNIT_SAFETY_NAMES = {0: "off", 1: "basic", 2: "strict"}


def unit_safety_level(raw) -> int:
    """0 off, 1 basic (tools/unit_safety.unsafe_moves), 2 strict (see `unsafe_moves_strict`), from a flag or env
    value (0/off, 1/basic/on, 2/strict; an int or bool passes through)."""
    if isinstance(raw, bool) or isinstance(raw, int):
        level = int(raw)
    else:
        key = str(raw if raw is not None else "").strip().lower()
        if key not in UNIT_SAFETY_LEVELS:
            raise ValueError(f"{UNIT_SAFETY_ENV_VAR}={raw!r}: expected 0/off, 1/basic or 2/strict")
        level = UNIT_SAFETY_LEVELS[key]
    if level not in UNIT_SAFETY_NAMES:
        raise ValueError(f"unit safety level {raw!r}: expected 0, 1 or 2")
    return level


def unit_safety_enabled(environ=None) -> int:
    """POLYVISION_POLYBOTS_UNIT_SAFETY (default 0: off): the filter level of every PolicySeat built without an
    explicit unit_safety= (tools/unit_safety.py; 1 basic, 2 strict). Truthy when on."""
    environ = os.environ if environ is None else environ
    return unit_safety_level(environ.get(UNIT_SAFETY_ENV_VAR, "0"))


def unsafe_moves_strict(turn, legal, threat=None) -> np.ndarray:
    """tools/unit_safety.unsafe_moves, and also a MOVE from a tile that is lethal already onto another lethal tile
    (not exempt) when the same unit has a MOVE to a tile that is not lethal, or exempt: the basic rule lets a unit
    the enemy can already reach walk anywhere in reach ("moving is no worse than staying"), which is how a rider
    bounces along the front; strict sends it to the safe tile instead. A unit with no safe destination is not
    restricted."""
    from tools import unit_safety

    threat = unit_safety.threat_map(turn) if threat is None else threat
    out = unit_safety.unsafe_moves(turn, legal, threat)
    if not threat.attackers:
        return out
    units = {(u.x, u.y): u for u in unit_safety.own_units(turn, threat.me)}
    rows: Dict[tuple, List[tuple]] = {}  # unit tile -> [(row, destination lethal and not exempt)]
    for i, a in enumerate(legal):
        if a.get("type") != "MOVE":
            continue
        u = units.get((int(a.get("src_x", -1)), int(a.get("src_y", -1))))
        if u is None:
            continue
        dx, dy = int(a["dst_x"]), int(a["dst_y"])
        bad = (threat.threatened(dx, dy) and not threat.exempt(dx, dy) and unit_safety.lethal_for(u, threat, dx, dy))
        rows.setdefault((u.x, u.y), []).append((i, bad))
    for key, moves in rows.items():
        if not any(bad for _, bad in moves) or all(bad for _, bad in moves):
            continue
        if not unit_safety.lethal_for(units[key], threat):
            continue  # the basic rule already flags these
        for i, bad in moves:
            if bad:
                out[i] = True
    return out


def combat_mode_enabled(environ=None) -> bool:
    environ = os.environ if environ is None else environ
    return (str(environ.get("POLYVISION_PHASE", "1")).strip() == "2"
            or str(environ.get("POLYVISION_COMBAT_MODE", "0")).strip().lower() in ("1", "true"))


# --- versions and checkpoints ---------------------------------------------------------------------------------

def version_marker(environ=None) -> str:
    """VERSION_MARKER on polybots-engine; KEVINZ_VERSION_MARKER when the engine is kevinz917's (another rules
    version, 123), so checkpoints trained on one engine are labelled with it."""
    environ = os.environ if environ is None else environ
    module = str(environ.get("POLYVISION_POLYBOTS_ENGINE_MODULE", "") or "").strip()
    return KEVINZ_VERSION_MARKER if module == KEVINZ_ENGINE_MODULE else VERSION_MARKER


def polybots_environment_version(tribes_version: str, marker: Optional[str] = None,
                                 monuments: Optional[bool] = None, diplomacy_tech: Optional[bool] = None) -> str:
    """The polybots environment version for a Tribes combat environment version: the engine's marker
    (`version_marker`) goes before the wrapper-rules-off part if there is one, else before "+rules_".
    environment_contract.with_rules_off (used when a snapshot is loaded) re-inserts the rules-off part just before
    "+rules_", so only this place keeps the string the same when a polybots checkpoint is loaded back.
    With monuments (default: POLYVISION_POLYBOTS_MONUMENTS) MONUMENTS_VERSION_SUFFIX follows the marker (CHANGELOG 123),
    then with DIPLOMACY research (POLYVISION_POLYBOTS_DIPLOMACY_TECH) DIPLOMACY_TECH_VERSION_SUFFIX (CHANGELOG 157)."""
    from pol_env.Tribes.py.environment_contract import (
        COMBAT_RULES_OFF_PREFIX, DIPLOMACY_TECH_VERSION_SUFFIX, MONUMENTS_VERSION_SUFFIX, resolve_diplomacy_tech,
        resolve_monuments,
    )

    from pol_env.Tribes.py.environment_contract import full_game_of_version

    marker = marker or version_marker()
    if resolve_monuments() if monuments is None else bool(monuments):
        marker = marker + MONUMENTS_VERSION_SUFFIX
    # The full game (CHANGELOG 185) always offers DIPLOMACY research (tools/arena_bot.translate), so its version says
    # so: a snapshot without it is then masked as in a DIPLOMACY_TECH run, and the checkpoint's interface sets it.
    if diplomacy_tech is None and full_game_of_version(tribes_version):
        diplomacy_tech = True
    if resolve_diplomacy_tech() if diplomacy_tech is None else bool(diplomacy_tech):
        marker = marker + DIPLOMACY_TECH_VERSION_SUFFIX
    v = str(tribes_version).replace(MONUMENTS_VERSION_SUFFIX, "").replace(DIPLOMACY_TECH_VERSION_SUFFIX, "")
    for m in (VERSION_MARKER, KEVINZ_VERSION_MARKER):
        v = v.replace(m, "")
    cut = [i for i in (v.find(COMBAT_RULES_OFF_PREFIX), v.find("+rules_")) if i >= 0]
    i = min(cut) if cut else len(v)
    return v[:i] + marker + v[i:]


def tribes_base_version(version: str) -> str:
    return str(version).replace(VERSION_MARKER, "").replace(KEVINZ_VERSION_MARKER, "")


def without_monuments_version(version: str) -> str:
    """`version` as a checkpoint trained without monuments expects it (load_snapshot in a monuments run)."""
    from pol_env.Tribes.py.environment_contract import MONUMENTS_VERSION_SUFFIX

    return str(version).replace(MONUMENTS_VERSION_SUFFIX, "")


def without_diplomacy_tech_version(version: str) -> str:
    """`version` as a checkpoint trained without DIPLOMACY research expects it (load_snapshot; CHANGELOG 157)."""
    from pol_env.Tribes.py.environment_contract import DIPLOMACY_TECH_VERSION_SUFFIX

    return str(version).replace(DIPLOMACY_TECH_VERSION_SUFFIX, "")


def checkpoint_origin(meta: dict, env_meta: dict) -> str:
    """"polybots" (or "kevinz") for a checkpoint trained on this engine, "tribes" for the Tribes checkpoint of the
    same interface (the transfer case), "polybots" / "kevinz" for one trained on the other engine; raises
    CheckpointCompatibilityError otherwise."""
    from pol_env.Tribes.py.environment_contract import validate_checkpoint_compatibility

    def engine_of(version: str) -> str:
        return "kevinz" if KEVINZ_VERSION_MARKER in version else "polybots" if VERSION_MARKER in version else "tribes"

    try:
        validate_checkpoint_compatibility(meta, env_meta)
        return engine_of(str(env_meta["phase1_environment_version"]))
    except Exception:
        base = lambda m: dict(m, phase1_environment_version=tribes_base_version(m["phase1_environment_version"]))  # noqa: E731
        validate_checkpoint_compatibility(base(meta), base(env_meta))
        return engine_of(str(meta["phase1_environment_version"]))


def checkpoint_interface(meta: Optional[dict]) -> dict:
    """The wrapper settings a checkpoint was trained with, read from its environment version: unit status
    (observation planes and attack-outcome features), tribe inputs, the optional wrapper rules it trained without,
    and its extra action families (environment_contract). Empty strings / "0" for a checkpoint with the default
    interface."""
    from pol_env.Tribes.py.environment_contract import (
        FULL_GAME_ENV_VAR, N_PLAYERS_ENV_VAR, full_game_of_version, n_players_of_version,
    )

    version = str((meta or {}).get("phase1_environment_version", "") or "")
    out = _checkpoint_interface_base(version)
    if full_game_of_version(version):  # CHANGELOG 185 (absent for every other checkpoint: its interface is unchanged)
        out[FULL_GAME_ENV_VAR] = "1"
    if n_players_of_version(version):  # CHANGELOG 186 (likewise)
        out[N_PLAYERS_ENV_VAR] = "1"
    from pol_env.Tribes.py import environment_contract as EC
    # map-scaled settings (map_scaling.py; likewise only when the version carries them). POLYVISION_GAME_TURNS has a
    # value the version does not record (its suffix only says it was on): it must be given by hand.
    for suffix, flag in ((EC.EPISODE_CAPS_VERSION_SUFFIX, EC.SCALE_EPISODE_CAPS_ENV_VAR),
                         (EC.UNCAPPED_CITIES_VERSION_SUFFIX, EC.UNCAPPED_CITIES_ENV_VAR),
                         (EC.RELATIVE_FEATURES_VERSION_SUFFIX, EC.RELATIVE_FEATURES_ENV_VAR)):
        if suffix in version:
            out[flag] = "1"
    return out


def _checkpoint_interface_base(version: str) -> dict:
    from pol_env.Tribes.py.environment_contract import (
        COMBAT_EXTRA_ACTIONS_ENV_VAR, COMBAT_RULES_OFF_ENV_VAR, DIPLOMACY_TECH_ENV_VAR, MONUMENTS_ENV_VAR,
        POLYBOTS_EXTRA_ENV_VAR, TRIBE_INPUTS_ENV_VAR, UNIT_STATUS_ENV_VAR, diplomacy_tech_of_version,
        extra_actions_of_version, monuments_of_version, polybots_extra_of_version, rules_off_of_version,
        tribe_inputs_of_version, unit_status_of_version,
    )

    return {UNIT_STATUS_ENV_VAR: "1" if unit_status_of_version(version) else "0",
            TRIBE_INPUTS_ENV_VAR: "1" if tribe_inputs_of_version(version) else "0",
            POLYBOTS_EXTRA_ENV_VAR: "1" if polybots_extra_of_version(version) else "0",
            COMBAT_RULES_OFF_ENV_VAR: ",".join(sorted(rules_off_of_version(version))),
            COMBAT_EXTRA_ACTIONS_ENV_VAR: ",".join(extra_actions_of_version(version)),
            MONUMENTS_ENV_VAR: "1" if monuments_of_version(version) else "0",
            DIPLOMACY_TECH_ENV_VAR: "1" if diplomacy_tech_of_version(version) else "0"}


def _check_map_scaled_interface(wanted: dict, environ, source: str, growable, version: str) -> None:
    """The map-scaled settings (map_scaling.py, CHANGELOG 205-210) that fold a suffix into the environment version,
    checked like the full game and N players: one given on (any value but "", 0, false, off) over a checkpoint
    without its suffix is refused unless `growable` lists it (a warm start), so a resume or an evaluation cannot
    silently run a checkpoint on settings it never trained with. POLYVISION_GAME_TURNS has a value the version does
    not record: a checkpoint with +game_turns_v1 needs it given by hand (a warm start may drop it)."""
    from pol_env.Tribes.py import environment_contract as EC

    off = ("", "0", "false", "off")
    for flag, suffix in ((EC.SCALE_EPISODE_CAPS_ENV_VAR, EC.EPISODE_CAPS_VERSION_SUFFIX),
                         (EC.UNCAPPED_CITIES_ENV_VAR, EC.UNCAPPED_CITIES_VERSION_SUFFIX),
                         (EC.RELATIVE_FEATURES_ENV_VAR, EC.RELATIVE_FEATURES_VERSION_SUFFIX),
                         (EC.GAME_TURNS_ENV_VAR, EC.GAME_TURNS_VERSION_SUFFIX)):
        given = str(environ.get(flag, "") or "").strip()
        if flag in wanted or suffix in version:
            if flag == EC.GAME_TURNS_ENV_VAR and given.lower() in off and not growable:
                raise SystemExit(f"the {source} was trained with {flag} ({suffix}), whose value its sidecar does not "
                                 f"record: set {flag} to the run's value")
            continue
        if given.lower() not in off:
            if flag not in growable:
                raise SystemExit(f"{flag}={given!r} differs from the {source}'s interface (no {suffix}); unset it")
            print(f"[POLYBOTS] {flag}={given} added to the {source}'s interface")


def use_checkpoint_interface(meta: Optional[dict], environ=None, source: str = "checkpoint", growable=()) -> dict:
    """Set the checkpoint's interface (`checkpoint_interface`) in `environ` (default os.environ), so the wrapper
    every worker starts encodes exactly what the checkpoint saw. A setting given explicitly with another value is
    refused: the checkpoint's own interface is the only one it can be loaded into. `growable` (a warm start only,
    ppo.py --init-from): settings that may be given as "1" over a checkpoint without them, because init_from gives
    the new inputs zero weight; evaluators and league snapshots pass none."""
    environ = os.environ if environ is None else environ
    wanted = checkpoint_interface(meta)
    from pol_env.Tribes.py.environment_contract import FULL_GAME_ENV_VAR, N_PLAYERS_ENV_VAR
    # the full game (CHANGELOG 185) changes the catalog and the observation, N players (CHANGELOG 186) the
    # observation: a checkpoint without them is refused, except by a warm start that lists them as growable (new
    # inputs and families start at zero weight)
    for flag, what in ((FULL_GAME_ENV_VAR, "no full game"), (N_PLAYERS_ENV_VAR, "no N players")):
        if flag in wanted:
            continue
        given = str(environ.get(flag, "") or "").strip()
        if given not in ("", "0"):
            if flag not in growable:
                raise SystemExit(f"{flag}={given!r} differs from the {source}'s interface ({what}); unset it")
            print(f"[POLYBOTS] {flag}=1 added to the {source}'s interface (new inputs start at zero weight)")
    _check_map_scaled_interface(wanted, environ, source, growable,
                                str((meta or {}).get("phase1_environment_version", "") or ""))
    for key, value in wanted.items():
        given = str(environ.get(key, "") or "").strip()
        same = given == value or (given in ("", "0", "none") and value in ("", "0"))
        if key in growable and given == "1" and value in ("", "0"):
            # A warm start may add these inputs (init_from gives them zero weight) or monuments (catalog ids that
            # exist already become legal); it never removes them.
            wanted[key] = given
            print(f"[POLYBOTS] {key}=1 added to the {source}'s interface (new inputs start at zero weight; "
                  "new legal actions start untrained)")
            continue
        if key in growable and given not in ("", "0", "none") and value == "" and "," in given + ",":
            # A list setting (wrapper rules off, extra action families) a warm start may set over a checkpoint
            # that had none (CHANGELOG 117): rules off only widen what is legal; extra families grow the catalog.
            wanted[key] = given
            print(f"[POLYBOTS] {key}={given} added to the {source}'s interface")
            continue
        if given and not same:
            raise SystemExit(f"{key}={given!r} differs from the {source}'s interface ({value!r}); unset it")
        environ[key] = value
    print(f"[POLYBOTS] interface from the {source}: " + ", ".join(f"{k}={v or '(none)'}" for k, v in wanted.items()))
    return wanted


# --- the engine ---------------------------------------------------------------------------------------------

def import_engine():
    """engine_fast, or the module POLYVISION_POLYBOTS_ENGINE_MODULE names (an engine_fast-compatible module: another
    build, or tools.tests.polybots_fakes for a trainer smoke test without rule data)."""
    import importlib

    name = str(os.environ.get("POLYVISION_POLYBOTS_ENGINE_MODULE", "") or "engine_fast").strip()
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise SystemExit(f"{name} is not installed: build polybots-engine into this venv "
                         "(docs/polybots-engine.md, 'Build')") from exc


def engine_names(ef) -> dict:
    """The names a turn carries (the arena's welcome message): plane, field and move-kind names."""
    return {"tile_planes": list(ef.TILE_PLANES), "scalar_fields": list(ef.SCALAR_FIELDS),
            "player_fields": list(ef.PLAYER_FIELDS), "move_fields": list(ef.MOVE_FIELDS),
            "preview_fields": list(ef.PREVIEW_FIELDS), "kinds": {str(k): int(v) for k, v in dict(ef.KINDS).items()}}


def make_batch(ef, size: int, games: int = 1, workers: int = 1, rules: Optional[str] = None):
    """A Batch with the outputs the env reads: attack previews (kills, the rush bot), the other seat's view (the
    reward's true totals and the privileged critic's input), and the mover's progression row and city incomes (the
    ported champion's observation, tools/kevinz_bot/champion.py: embassies, monuments, workshops)."""
    return ef.Batch(games=games, size=size, workers=workers,
                    outputs=("previews", "other_view", "progression", "city_work"), rules=rules)


class EngineGame:
    """One game in slot `slot` of an engine_fast.Batch: its turn (the view and moves of the player to move, as the
    arena's `turn`), the other seat's view, and the moves played (kills from the attack previews, turns ended)."""

    def __init__(self, batch, ef, slot: int = 0):
        self.batch, self.ef, self.slot = batch, ef, int(slot)
        self.names = engine_names(ef)
        self.size = int(batch.size)
        self.seats: List[int] = []
        self.kills: Dict[int, int] = {}
        self.turns_ended: Dict[int, int] = {}
        self.decisions = 0
        self._turn = None
        self._other = None
        self._ids: Dict[int, int] = {}   # tile -> id of the unit there, where it differs from the tile's own id
        self._fresh = 0
        self.eliminated: List[int] = []  # seats in elimination order (N players, CHANGELOG 186)
        self.eliminated_turns: Dict[int, int] = {}
        # POLYVISION_ALL_OPPONENT_VIEWS=1 (nplayers): every seat's own view as last fetched (seat -> turn), for the
        # further opponents the engine's other_views does not give; off (the default): nothing is kept
        from pol_env.Tribes.py.environment_contract import resolve_all_opponent_views
        self.all_views = bool(resolve_all_opponent_views())
        self._seat_views: Dict[int, SimpleNamespace] = {}
        self._engine_seat_views: Optional[bool] = None  # whether the engine has Batch.seat_views (asked once)

    def reset(self, seed: int, tribes: Sequence[int], map_preset: int = 1, mode: int = MODE_MIGHT,
              action_limit: int = 3000):
        self.batch.reset([self.slot], seeds=[int(seed)], tribes=[int(t) for t in tribes], map=int(map_preset),
                         mode=int(mode), action_limit=int(action_limit))
        self.seats = list(range(1, len(tribes) + 1))
        self.tribes = {s: int(t) for s, t in zip(self.seats, tribes)}  # seat -> game tribe id
        self.kills = {s: 0 for s in self.seats}
        self.turns_ended = {s: 0 for s in self.seats}
        self.decisions = 0
        self._turn = self._other = None
        self.eliminated = []
        self.eliminated_turns = {}
        self._seat_views = {}
        self.snapshot_ids()

    def tribe_pair(self, seat: int):
        """(game tribe of `seat`, of the other seat) from the game's setup, for the tribe inputs. With more than two
        seats the other seat is the next one in turn order (opponent slot 0 of the N-player inputs, CHANGELOG 186)."""
        tribes = getattr(self, "tribes", None) or {}
        if len(tribes) > 2 and seat in tribes:
            order = list(tribes)
            other = order[(order.index(seat) + 1) % len(order)]
        else:
            other = next((s for s in tribes if s != seat), None)
        return (tribes.get(seat), tribes.get(other) if other is not None else None)

    def note_turn_passed(self, mover: int):
        """After `mover` ended its turn (N players, CHANGELOG 186): the seats the turn passed over are eliminated
        (polybots-engine skips an eliminated seat's turns). Two seats: nothing to do (the game ends instead)."""
        if len(self.seats) <= 2 or not self.playing():
            return
        from pol_env.Tribes.py.n_players import skipped_seats

        for s in skipped_seats(int(mover), self.mover(), self.seats, self.eliminated):
            self.eliminated.append(int(s))
            self.eliminated_turns[int(s)] = int(self.turns_ended.get(int(s), 0))

    def alive_seats(self) -> List[int]:
        return [s for s in self.seats if s not in self.eliminated]

    # Unit identity. The view has no unit ids, so a unit's id is its tile's (as in tools/arena_bot, whose legal
    # actions name units by tile). Between two snapshots the game follows each unit through the moves played (a Move,
    # and an Attack whose attacker steps into the target's tile), so reward terms that compare two states by unit id
    # (damage_trade, capital_region_kill) see a unit that moved as the same unit, and a unit that appears on a tile
    # another one left as a new one.

    def snapshot_ids(self):
        """Every unit's id is its tile's id again (call at each decision: the legal actions refer to these)."""
        self._ids = {}

    def unit_id(self, x: int, y: int) -> int:
        return self._ids.get(y * self.size + x, ab.unit_id_at(x, y, self.size))

    def _carry_id(self, src: int, dst: int):
        uid = self._ids.pop(src, ab.unit_id_at(src % self.size, src // self.size, self.size))
        self._ids[dst] = uid
        self._fresh += 1
        self._ids[src] = 10 * self.size * self.size + ab.UNIT_ID_BASE + self._fresh  # whoever arrives here later

    @property
    def status(self) -> int:
        return int(np.asarray(self.batch.status())[self.slot])

    def playing(self) -> bool:
        return self.status == STATUS_PLAYING

    def winner(self) -> int:
        return int(np.asarray(self.batch.winner())[self.slot])

    def reason(self) -> str:
        return str(self.batch.reason(self.slot))

    def turn(self) -> SimpleNamespace:
        """The player to move's view and legal moves, as tools/arena_bot reads them."""
        if self._turn is None:
            offsets, moves = self.batch.moves()
            a, b = int(offsets[self.slot]), int(offsets[self.slot + 1])
            previews = np.asarray(self.batch.previews())[a:b]
            tiles, scalars, players, tech = self.batch.views()
            self._turn = SimpleNamespace(
                game=f"slot{self.slot}", seat=int(scalars[self.slot][0]), size=self.size,
                tiles=np.asarray(tiles[self.slot]), scalars=np.asarray(scalars[self.slot]),
                players=np.asarray(players[self.slot]), tech=np.asarray(tech[self.slot]),
                moves=np.asarray(moves[a:b]), previews=previews, names=self.names)
            if len(self.seats) > 2:  # the seat count, for the full game's per-seat actions (CHANGELOG 185)
                self._turn.n_seats = len(self.seats)
                self._turn.eliminated = self.eliminated  # N players: the alive flags (CHANGELOG 186), a live list
            if self.all_views and len(self.seats) > 2:
                self._seat_views[int(self._turn.seat)] = self._turn
        return self._turn

    def other_turn(self) -> SimpleNamespace:
        """The other seat's own view (no moves): for the reward and the privileged critic only, never the actor."""
        if self._other is None:
            tiles, scalars, players, tech = self.batch.other_views()
            self._other = SimpleNamespace(
                game=f"slot{self.slot}", seat=int(scalars[self.slot][0]), size=self.size,
                tiles=np.asarray(tiles[self.slot]), scalars=np.asarray(scalars[self.slot]),
                players=np.asarray(players[self.slot]), tech=np.asarray(tech[self.slot]),
                moves=np.zeros((0, len(self.names["move_fields"])), dtype=np.int32),
                previews=np.zeros((0, 4), dtype=np.int16), names=self.names)
            if self.all_views and len(self.seats) > 2:
                self._seat_views[int(self._other.seat)] = self._other
                # the further opponents (neither the mover nor this seat), for merge_views and the reward; the
                # seat -> tribe map lets the privileged view name every seat's tribe (nplayers)
                self._other.extra_views = self.further_views(int(self._other.seat))
                self._other.seat_tribes = dict(getattr(self, "tribes", {}) or {})
        return self._other

    def further_views(self, other_seat: int) -> List[SimpleNamespace]:
        """POLYVISION_ALL_OPPONENT_VIEWS=1: the own view of every live seat other than the mover and `other_seat`,
        in turn order after `other_seat`. Live (`.live = True`) from the engine's Batch.seat_views when it has it,
        else the seat's view as last fetched (`.live = False`; a seat never seen yet is left out)."""
        mover = self.mover()
        seats = [s for s in self.seats if s not in (mover, int(other_seat)) and s not in self.eliminated]
        if not seats:
            return []
        i = self.seats.index(int(other_seat)) if int(other_seat) in self.seats else 0
        order = {s: (self.seats.index(s) - i) % len(self.seats) for s in seats}
        seats.sort(key=lambda s: order[s])
        out = []
        for s in seats:
            v = self._live_seat_view(s)
            if v is None:
                cached = self._seat_views.get(s)
                if cached is None:
                    continue
                v = SimpleNamespace(**{k: x for k, x in vars(cached).items() if k not in ("extra_views", "seat_tribes")})
                v.live = False
            out.append(v)
        return out

    def _live_seat_view(self, seat: int) -> Optional[SimpleNamespace]:
        """Seat `seat`'s own view now, from the engine's Batch.seat_views(seats) (one seat per slot, -1 = none;
        laid out as other_views); None when the engine has no such call (polybots-engine 0.2.0)."""
        if self._engine_seat_views is False:
            return None
        fn = getattr(self.batch, "seat_views", None)
        if fn is None:
            self._engine_seat_views = False
            return None
        want = np.full(len(self.batch), -1, dtype=np.int32)
        want[self.slot] = int(seat)
        try:
            tiles, scalars, players, tech = fn(want)
        except NotImplementedError:
            self._engine_seat_views = False
            return None
        self._engine_seat_views = True
        if int(np.asarray(scalars)[self.slot][0]) != int(seat):
            return None
        return SimpleNamespace(
            game=f"slot{self.slot}", seat=int(seat), size=self.size,
            tiles=np.asarray(tiles[self.slot]), scalars=np.asarray(scalars[self.slot]),
            players=np.asarray(players[self.slot]), tech=np.asarray(tech[self.slot]),
            moves=np.zeros((0, len(self.names["move_fields"])), dtype=np.int32),
            previews=np.zeros((0, 4), dtype=np.int16), names=self.names, live=True)

    def mover(self) -> int:
        return int(self.turn().scalars[self.names["scalar_fields"].index("viewer")])

    def kind(self, index: int) -> str:
        return move_kind(self.turn(), index)

    def play(self, index: int) -> str:
        """Play legal move `index` for the player to move; returns its kind."""
        t = self.turn()
        if not 0 <= int(index) < len(t.moves):
            raise RuntimeError(f"move {index} is not among the {len(t.moves)} legal moves")
        mover = self.mover()
        kind = move_kind(t, index)
        if kind == "Attack" and len(t.previews) > index and int(t.previews[index][3]) & PREVIEW_KILLS:
            self.kills[mover] = self.kills.get(mover, 0) + 1
        choice = np.full(len(self.batch), self.ef.SKIP, dtype=np.int32)
        choice[self.slot] = int(index)
        applied = np.asarray(self.batch.step(choice))
        if int(applied[self.slot]) != APPLIED_TAKEN:
            raise RuntimeError(f"engine rejected move {index} ({kind}) of {len(t.moves)}")
        if kind == "EndTurn":
            self.turns_ended[mover] = self.turns_ended.get(mover, 0) + 1
        self.decisions += 1
        self._turn = self._other = None
        src, dst = int(t.moves[index][1]), int(t.moves[index][2])
        if kind == "Move" and src >= 0 and dst >= 0:
            self._carry_id(src, dst)
        elif kind == "Attack" and src >= 0 and dst >= 0 and self.playing() and self.mover() == mover:
            p = ab.planes(self.turn())  # did the attacker step into the target's tile?
            sx, sy, dx, dy = src % self.size, src // self.size, dst % self.size, dst // self.size
            if int(p["unit_owner"][dx, dy]) == mover and int(p["unit_owner"][sx, sy]) != mover:
                self._carry_id(src, dst)
        if kind == "EndTurn" and len(self.seats) > 2:
            self.note_turn_passed(mover)
        return kind


def move_kind(turn, index: int) -> str:
    kinds = {int(v): str(k) for k, v in turn.names["kinds"].items()}
    return kinds.get(int(turn.moves[index][0]), "")


def move_kinds(turn) -> List[str]:
    kinds = {int(v): str(k) for k, v in turn.names["kinds"].items()}
    return [kinds.get(int(m[0]), "") for m in turn.moves]


def end_turn_index(turn) -> int:
    names = move_kinds(turn)
    if "EndTurn" in names:
        return names.index("EndTurn")
    return ab.heuristic_move(turn)


# --- scripted opponents ---------------------------------------------------------------------------------------

def _cheb(a, b, size):
    ax, ay = a % size, a // size
    bx, by = b % size, b // size
    return max(abs(ax - bx), abs(ay - by))


def rush_move(turn, rng: Optional[np.random.Generator] = None) -> int:
    """A scripted attacker, stronger than the adapter's fallback and never resigning: capture; a killing attack it
    survives; an attack that deals at least what it takes; train the cheapest unit; move toward the nearest known
    village, enemy city or enemy unit (else toward unexplored tiles); end the turn."""
    p = ab.planes(turn)
    size = p.size
    names = move_kinds(turn)
    moves = np.asarray(turn.moves)
    previews = np.asarray(turn.previews) if getattr(turn, "previews", None) is not None else np.zeros((0, 4))
    me = int(ab._field(turn, "scalar_fields", turn.scalars, "viewer"))
    order = list(range(len(names)))
    if rng is not None:
        rng.shuffle(order)  # ties broken at random, reproducibly per game

    for i in order:
        if names[i] == "Capture":
            return i
    has_preview = previews.ndim == 2 and len(previews) == len(names)
    if has_preview:
        for i in order:
            f = int(previews[i][3]) if names[i] == "Attack" else 0
            if names[i] == "Attack" and f & PREVIEW_KILLS and not f & PREVIEW_ATTACKER_DIES:
                return i
        for i in order:
            if names[i] != "Attack":
                continue
            f, dealt, taken = int(previews[i][3]), int(previews[i][1]), int(previews[i][2])
            if not f & PREVIEW_ATTACKER_DIES and (not f & PREVIEW_RETALIATION or dealt >= taken):
                return i
    trains = [i for i in order if names[i] == "Train" and int(moves[i][3]) in ab.UNIT_TO_OURS]
    if trains:
        return min(trains, key=lambda i: int(moves[i][5]))

    explored = p["explored"].T.reshape(-1) == 1          # tile index y * size + x
    imp = p["improvement"].T.reshape(-1)
    owner = p["owner"].T.reshape(-1)
    ukind = p["unit_kind"].T.reshape(-1)
    uowner = p["unit_owner"].T.reshape(-1)
    targets = [t for t in range(size * size) if explored[t] and (
        (imp[t] == ab.IMPROVEMENT_CITY and owner[t] != me) or (ukind[t] > 0 and uowner[t] not in (me, -1)))]
    frontier = [t for t in range(size * size) if not explored[t]]
    goal = targets or frontier
    best, best_gain = None, 0
    for i in order:
        if names[i] != "Move":
            continue
        src, dst = int(moves[i][1]), int(moves[i][2])
        if src < 0 or dst < 0 or not goal:
            continue
        gain = min(_cheb(src, g, size) for g in goal) - min(_cheb(dst, g, size) for g in goal)
        if gain > best_gain:
            best, best_gain = i, gain
    if best is not None:
        return best
    return end_turn_index(turn)


def random_move(turn, rng: np.random.Generator) -> int:
    """A random legal move other than Resign / EndMatch (a floor for evaluations)."""
    names = move_kinds(turn)
    ok = [i for i, n in enumerate(names) if n not in ab.NEVER]
    return int(rng.choice(ok)) if ok else 0


SCRIPTED = {"rush": lambda turn, rng: rush_move(turn, rng),
            "heuristic": lambda turn, rng: ab.heuristic_move(turn),
            "random": lambda turn, rng: random_move(turn, rng)}


# --- policies on a seat ---------------------------------------------------------------------------------------

class Encoded(NamedTuple):
    vec: np.ndarray
    ids: np.ndarray
    valid: np.ndarray
    feats: np.ndarray
    id_to_raw: dict
    queued: set


def deferred_capture_index(turn, turns_ended: int, pending: set) -> Optional[int]:
    """The Tribes env's END_TURN with village captures held back (fewer than 2 cities): the arena index of the
    next held-back capture still legal, or None."""
    tr = ab.translate(turn, turns_ended)
    cities = sum(1 for c in tr.obs["city"].values() if c["tribeID"] == 0)
    if cities >= 2:
        return None
    for raw, a in enumerate(tr.legal):
        if a["type"] == "CAPTURE" and a.get("capture_type") == "VILLAGE" and int(a["unit_id"]) in pending:
            pending.discard(int(a["unit_id"]))
            return int(tr.arena_index[raw])
    return None


def attach_extra(encoder, tr, turn, turns_ended: int, memory: Optional[dict]) -> None:
    """With POLYVISION_POLYBOTS_EXTRA=1 in the encoder's wrapper: the extra inputs of this turn, computed from the
    mover's own view, put in tr.obs for the encoder (pol_env/Tribes/py/polybots_extra). `memory`: the seat's memory
    for this game (None for the privileged critic's merged view). Nothing otherwise."""
    wrapper = getattr(encoder, "wrapper", None)
    if wrapper is not None and getattr(wrapper, "POLYBOTS_EXTRA", False):
        from pol_env.Tribes.py import polybots_extra

        polybots_extra.attach(tr, turn, turns_ended, memory)


def encoder_reads_extra(encoder) -> bool:
    """Whether this encoder's wrapper computes the extra polybots inputs (POLYVISION_POLYBOTS_EXTRA=1)."""
    return bool(getattr(getattr(encoder, "wrapper", None), "POLYBOTS_EXTRA", False))


def encoder_reads_tribes(encoder, game_tribes) -> bool:
    """Whether this encoder's wrapper encodes the tribe inputs (POLYVISION_TRIBE_INPUTS=1) and the game's tribes are
    given: the translation then depends on them, not on the turn alone."""
    return game_tribes is not None and bool(getattr(getattr(encoder, "wrapper", None), "TRIBE_INPUTS", False))


def seat_move(seat, turn, turns_ended: int, game_tribes=None) -> int:
    """`seat.move(turn, turns_ended)`, giving the game's tribes (ours, theirs) to a PolicySeat, which takes them for
    a checkpoint with tribe inputs. Other seats (the search's candidate seats, tools/search_polybots) take the turn
    alone."""
    if isinstance(seat, PolicySeat):
        return seat.move(turn, turns_ended, game_tribes=game_tribes)
    return seat.move(turn, turns_ended)


def snapshot_reads_extra(snapshot) -> bool:
    """Whether a SnapshotOpponent reads the extra polybots inputs (False for B0 and other older snapshots)."""
    from pol_env.Tribes.py.environment_contract import polybots_extra_of_version

    meta = getattr(snapshot, "meta", None)
    version = (meta or {}).get("phase1_environment_version") if isinstance(meta, dict) else None
    if version is None:
        from pol_env.Tribes.py.environment_contract import read_checkpoint_metadata
        version = read_checkpoint_metadata(snapshot.path).get("phase1_environment_version")
        snapshot.meta = {"phase1_environment_version": version}
    return polybots_extra_of_version(version)


class PolicySeat:
    """A checkpoint playing one seat: translate the turn, encode it with the wrapper's code, ask `act` for a global
    action id, and play the arena move it stands for (with the env's deferred village captures).

    unit_safety (default: POLYVISION_POLYBOTS_UNIT_SAFETY, off; 1/"basic" or 2/"strict"): the play-time filter of
    plan 4.1. When the policy picks a MOVE that tools/unit_safety.unsafe_moves flags (it ends the unit where the
    visible enemy can kill it next turn, for no gain; strict: `unsafe_moves_strict`), the flagged moves are masked
    out of the legal slots and `act` chooses again: its best safe move (argmax), or a sample from the safe moves
    renormalised (sampled; the same distribution as masking before the first draw). A choice that is not flagged
    is played as before, so the filter changes nothing until it vetoes. END_TURN and non-MOVE rows are never
    flagged, so a safe choice always remains."""

    def __init__(self, encoder, act: Callable, needs_extra: bool = True, unit_safety=None):
        self.encoder, self.act = encoder, act
        self.needs_extra = bool(needs_extra)  # False: the snapshot drops the extra inputs, so they are not computed
        self.pending: Optional[set] = None
        self.counts = {"policy": 0, "deferred_capture": 0, "heuristic": 0}
        self.memory: dict = {}  # the extra polybots inputs' memory of this seat's game (POLYVISION_POLYBOTS_EXTRA)
        self.unit_safety = unit_safety_enabled() if unit_safety is None else unit_safety_level(unit_safety)
        self.safety_counts = {"unit_safety_vetoes": 0}  # policy choices the filter replaced

    def reset(self):
        self.pending = None
        self.memory = {}

    def move(self, turn, turns_ended: int, game_tribes=None) -> int:
        """`game_tribes`: (this seat's game tribe, the other's), for a checkpoint with tribe inputs."""
        index, source = self._move(turn, turns_ended, game_tribes)
        self.counts[source] = self.counts.get(source, 0) + 1
        return index

    def _move(self, turn, turns_ended, game_tribes=None):
        if self.pending is not None:
            i = deferred_capture_index(turn, turns_ended, self.pending)
            if i is not None:
                return i, "deferred_capture"
            self.pending = None
            return end_turn_index(turn), "policy"
        reads_extra = self.needs_extra and encoder_reads_extra(self.encoder)
        if reads_extra or encoder_reads_tribes(self.encoder, game_tribes):
            # the extra inputs depend on this seat's memory and the tribe inputs on the game's setup, so the turn
            # memo (keyed by the turn alone) is bypassed
            tr = ab.translate(turn, turns_ended, game_tribes=game_tribes)
            if reads_extra:
                attach_extra(self.encoder, tr, turn, turns_ended, self.memory)  # before the heuristic: memory in order
            enc = self.encoder.encode(tr.obs, tr.legal, turns_ended) if tr.legal else None
        elif hasattr(self.encoder, "translate_encode"):
            tr, enc = self.encoder.translate_encode(turn, turns_ended)
        else:
            tr = ab.translate(turn, turns_ended, game_tribes=game_tribes)
            enc = self.encoder.encode(tr.obs, tr.legal, turns_ended) if tr.legal else None
        if not tr.legal:
            return ab.heuristic_move(turn), "heuristic"
        if not enc.valid.any():
            return ab.heuristic_move(turn), "heuristic"
        gid = int(self.act(enc.vec, enc.ids, enc.valid, enc.feats))
        raw = enc.id_to_raw.get(gid)
        if raw is None:
            raise RuntimeError(f"policy chose global id {gid} with no legal action")
        if self.unit_safety and tr.legal[int(raw)].get("type") == "MOVE":
            gid, raw = self._safe_choice(turn, tr, enc, gid, int(raw))
        index = int(tr.arena_index[int(raw)])
        if move_kind(turn, index) == "EndTurn" and enc.queued:
            self.pending = set(enc.queued)
            i = deferred_capture_index(turn, turns_ended, self.pending)
            if i is not None:
                return i, "deferred_capture"
            self.pending = None
        return index, "policy"

    def _safe_choice(self, turn, tr, enc, gid: int, raw: int):
        """(gid, raw) of the policy's choice, or of its choice among the safe moves when unit_safety flags it."""
        from tools import unit_safety

        unsafe = (unsafe_moves_strict(turn, tr.legal) if self.unit_safety >= 2
                  else unit_safety.unsafe_moves(turn, tr.legal))
        if not unsafe[raw]:
            return gid, raw
        valid = np.array(enc.valid, dtype=bool, copy=True)  # the Encoded may be shared through the turn memo
        for slot in np.flatnonzero(valid):
            r = enc.id_to_raw.get(int(enc.ids[slot]))
            if r is not None and unsafe[int(r)]:
                valid[slot] = False
        if not valid.any():  # cannot happen (END_TURN is never flagged); keep the policy's move
            return gid, raw
        gid = int(self.act(enc.vec, enc.ids, valid, enc.feats))
        raw = enc.id_to_raw.get(gid)
        if raw is None:
            raise RuntimeError(f"policy chose global id {gid} with no legal action")
        self.safety_counts["unit_safety_vetoes"] = self.safety_counts.get("unit_safety_vetoes", 0) + 1
        return gid, int(raw)


# --- the true per-side state, from the two views ------------------------------------------------------------

def _side_records(turn, side: int, stats: dict, unit_id=None) -> dict:
    """One seat's own units, cities, territory and score from its own view (all exact: a player sees its own).
    Units and cities are listed in x-major order (x outer, y inner), as a tile-by-tile loop lists them."""
    p = ab.planes(turn)
    size = p.size
    me = int(ab._field(turn, "scalar_fields", turn.scalars, "viewer"))
    units, cities, tiles = [], [], []
    kind_g, health_g, vet_g = p["unit_kind"], p["unit_health"], p["unit_veteran"]
    for x, y in zip(*np.nonzero((kind_g > 0) & (p["unit_owner"] == me))):
        x, y = int(x), int(y)
        name = ab.UNIT_TO_OURS.get(int(kind_g[x, y]), "WARRIOR")
        cost, hp, mov, rng = stats.get(name, UNIT_STATS["WARRIOR"])
        vet = int(vet_g[x, y]) == 1
        uid = unit_id(x, y) if unit_id is not None else ab.unit_id_at(x, y, size)
        units.append({"id": uid, "tribe": side, "type": name, "x": x, "y": y,
                      "hp": int(health_g[x, y]), "maxHp": hp + (VETERAN_HEALTH if vet else 0),
                      "mov": mov, "range": rng, "cost": cost})
    level_g, capital_g, pop_g = p["improvement_level"], p["capital_of"], p["city_population"]
    owned = p["owner"] == me
    for x, y in zip(*np.nonzero(ab.city_grid_mask(p) & owned)):
        x, y = int(x), int(y)
        level = max(1, int(level_g[x, y]))
        cities.append({"id": ab.city_id_at(x, y, size), "tribe": side, "x": x, "y": y,
                       "capital": int(capital_g[x, y]) == me, "level": level,
                       "population": max(0, int(pop_g[x, y])), "populationNeed": level + 1})
    if cities:
        ruling_g = p["ruling_city"]
        mine = np.zeros(size * size, dtype=bool)
        for c in cities:
            mine[c["y"] * size + c["x"]] = True
        ruled = owned & (ruling_g >= 0)
        ruled &= mine[np.where(ruled, ruling_g, 0)]
        road_g = p["road"]
        for x, y in zip(*np.nonzero(ruled)):
            x, y = int(x), int(y)
            tiles.append((x, y, ab.CITY_ID_BASE + int(ruling_g[x, y]), int(road_g[x, y]) > 0))
    rows = np.asarray(turn.players)
    score = next((int(ab._field(turn, "player_fields", r, "score")) for r in rows
                  if int(ab._field(turn, "player_fields", r, "seat")) == me), 0)
    return {"units": units, "cities": cities, "tiles": tiles, "score": max(0, score), "seat": me}


def _with_unit_ids(side: dict, unit_id) -> dict:
    """`side` (from _side_records) with its units' ids taken from `unit_id(x, y)`; fresh unit and city dicts."""
    return {**side, "units": [{**u, "id": unit_id(u["x"], u["y"])} for u in side["units"]],
            "cities": [dict(c) for c in side["cities"]]}


def combat_state_from_views(learner_turn, opponent_turn, kills: Dict[int, int], tick: int = 0,
                            stats: Optional[dict] = None, unit_id=None) -> dict:
    """The combat state dict of combat_shaping.py (`PythonEnv.combatStateJson` on Tribes), learner = tribe 0.

    Exact from the engine: each side's cities, units (kind, tile, health), territory, roads in territory and
    score, read from that side's own view (the opponent's through `other_view`). Kills are counted by the env
    from the attack previews of the moves played (exact for ordinary attacks; splash, explosions and conversions
    are not counted). Unit cost, max health, movement and range come from the rule data (or UNIT_STATS). Unit ids
    come from `unit_id(x, y)` (EngineGame.unit_id: tile ids at a decision, followed through the moves since), else
    tile ids."""
    return combat_states_from_views(learner_turn, opponent_turn, kills, tick, stats, (unit_id,))[0]


def combat_states_from_views(learner_turn, opponent_turn, kills: Dict[int, int], tick: int = 0,
                             stats: Optional[dict] = None, unit_ids: Sequence = (None,)) -> List[dict]:
    """`combat_state_from_views` for each unit-id function in `unit_ids`, reading the views once: the states differ
    only in their units' ids (the env needs one with ids followed through the moves and one with tile ids)."""
    stats = stats or UNIT_STATS
    me = _side_records(learner_turn, 0, stats)
    them = _side_records(opponent_turn, 1, stats) if opponent_turn is not None else {
        "units": [], "cities": [], "tiles": [], "score": 0, "seat": -1}
    size = int(learner_turn.size)
    out = []
    for i, unit_id in enumerate(unit_ids):
        if unit_id is None and i == 0:  # the records already carry tile ids
            a, b = me, them
        else:
            ids = unit_id or (lambda x, y: ab.unit_id_at(x, y, size))
            a, b = _with_unit_ids(me, ids), _with_unit_ids(them, ids)
        out.append(_assemble_state(a, b, kills, tick, size))
    return out


def patch_stale_view(stale_turn, learner_turn) -> SimpleNamespace:
    """A further opponent's own view from its last decision (POLYVISION_ALL_OPPONENT_VIEWS=1 without the engine's
    Batch.seat_views) with every tile the learner has explored taken from the learner's current view: there the
    learner sees what is on the board now (units killed or damaged since, cities taken), elsewhere the stale view
    is the best we have. Only the tile planes change; the seat's scalars and player rows stand."""
    names = list(learner_turn.names["tile_planes"])
    ex = names.index("explored")
    tiles = np.array(stale_turn.tiles, copy=True)
    mine = np.asarray(learner_turn.tiles)
    seen = mine[ex] == 1
    keep = tiles[ex].copy()
    tiles[:, seen] = mine[:, seen]
    tiles[ex] = keep
    return SimpleNamespace(**{**vars(stale_turn), "tiles": tiles})


def combat_states_from_seat_views(learner_turn, opponent_turns: Sequence, kills: Dict[int, int], tick: int = 0,
                                  stats: Optional[dict] = None, unit_ids: Sequence = (None,)) -> List[dict]:
    """POLYVISION_ALL_OPPONENT_VIEWS=1: combat_states_from_views with every opponent as the enemy side (tribe 1):
    each opponent's units, cities and territory from its own view (a stale one patched with the learner's on the
    tiles the learner has explored, patch_stale_view), kills summed over the opponents, the best opponent score.
    With one opponent view this is combat_states_from_views."""
    if len(opponent_turns) <= 1:
        return combat_states_from_views(learner_turn, opponent_turns[0] if opponent_turns else None, kills, tick,
                                        stats, unit_ids)
    stats = stats or UNIT_STATS
    me = _side_records(learner_turn, 0, stats)
    sides = []
    for t in opponent_turns:
        if getattr(t, "live", True) is False:
            t = patch_stale_view(t, learner_turn)
        sides.append(_side_records(t, 1, stats))
    them = {"units": [u for sd in sides for u in sd["units"]], "cities": [c for sd in sides for c in sd["cities"]],
            "tiles": [x for sd in sides for x in sd["tiles"]], "score": max(sd["score"] for sd in sides),
            "seat": sides[0]["seat"], "kills_total": sum(int(kills.get(sd["seat"], 0)) for sd in sides)}
    size = int(learner_turn.size)
    out = []
    for i, unit_id in enumerate(unit_ids):
        if unit_id is None and i == 0:
            a, b = me, them
        else:
            ids = unit_id or (lambda x, y: ab.unit_id_at(x, y, size))
            a, b = _with_unit_ids(me, ids), _with_unit_ids(them, ids)
        out.append(_assemble_state(a, b, kills, tick, size))
    return out


def _assemble_state(me: dict, them: dict, kills: Dict[int, int], tick: int, size: int) -> dict:
    tile_city = [[-1] * size for _ in range(size)]
    road = [[False] * size for _ in range(size)]
    for side in (me, them):
        for x, y, cid, has_road in side["tiles"]:
            tile_city[x][y] = cid
            road[x][y] = bool(has_road)
    return {
        "size": size, "tick": int(tick),
        "tribes": {"0": {"cities": len(me["cities"]), "score": me["score"], "kills": int(kills.get(me["seat"], 0))},
                   "1": {"cities": len(them["cities"]), "score": them["score"],
                         "kills": int(them["kills_total"]) if "kills_total" in them
                         else int(kills.get(them["seat"], 0))}},
        "units": me["units"] + them["units"], "cities": me["cities"] + them["cities"],
        "tileCity": tile_city, "road": road,
    }


def merge_views(learner_turn, opponent_turn) -> SimpleNamespace:
    """The learner's turn with the opponent's own view filled in where the learner cannot see (tiles it has not
    explored, units hidden from it): the privileged critic's input. Never given to the actor.

    POLYVISION_ALL_OPPONENT_VIEWS=1 (nplayers): EngineGame.other_turn attaches the further opponents' views
    (`extra_views`) and every seat's tribe (`seat_tribes`); each further view is merged in turn after the next seat's
    (a tile the merged view already shows keeps what it shows), and the merged turn carries `reveal_seat_tribes`
    (n_players.observation_block then names every opponent slot's tribe). Without them: exactly as before."""
    merged = _merge_one_view(learner_turn, opponent_turn)
    extra = getattr(opponent_turn, "extra_views", None)
    tribes = getattr(opponent_turn, "seat_tribes", None)
    if extra is None and tribes is None:
        return merged
    for v in extra or ():
        merged = _merge_one_view(merged, v)
    if tribes is not None:
        merged.reveal_seat_tribes = dict(tribes)
    return merged


def _merge_one_view(learner_turn, opponent_turn) -> SimpleNamespace:
    """merge_views for one opponent view (the function merge_views was before nplayers)."""
    names = list(learner_turn.names["tile_planes"])
    tiles = np.array(learner_turn.tiles, copy=True)
    other = np.asarray(opponent_turn.tiles)
    ex = names.index("explored")
    unit_planes = [i for i, n in enumerate(names) if n.startswith("unit_")]
    hidden = (tiles[ex] != 1) & (other[ex] == 1)
    tiles[:, hidden] = other[:, hidden]
    tiles[ex, hidden] = 1
    kind, owner = names.index("unit_kind"), names.index("unit_owner")
    their_seat = int(opponent_turn.scalars[0])
    unseen_units = (other[kind] > 0) & (other[owner] == their_seat) & (tiles[kind] <= 0)
    for i in unit_planes:
        tiles[i, unseen_units] = other[i, unseen_units]
    return SimpleNamespace(**{**vars(learner_turn), "tiles": tiles})


# --- reward ----------------------------------------------------------------------------------------------------

def _reward_host_class():
    """A small object carrying the Tribes wrapper's own reward methods (pure functions of states and actions)."""
    from pol_env.Tribes.py.register_env import TribesGymWrapper as W

    class RewardHost:
        _combat_phi_terms = W._combat_phi_terms
        _combat_event_rewards = W._combat_event_rewards
        _combat_reset_turn_trackers = W._combat_reset_turn_trackers
        _get_tribe_stars = W._get_tribe_stars

        def __init__(self, weights, max_turns):
            self._combat_reward_weights = dict(weights)
            self.MAX_TURNS = int(max_turns)
            self._turn_count = 0
            self._combat_ep_research_turn = {}
            self._combat_turn_start_state = None
            self._combat_enemy_capital_tiles = None
            self._combat_learner_view = None  # the learner's own view at the decision (unit_exposed, exposed_loss)
            self._combat_learner_post_view = None  # and after the action (winter_rewards monument; CHANGELOG 158)
            self._winter_paid = set()  # winter_rewards: monument kinds / unit types already paid this game
            self._econ_state = {}  # econ_rewards: per-game record (CHANGELOG 167)
            self._focus_paid = set()  # focus_rewards: ruin tiles already paid this game (CHANGELOG 177)
            self._combat_reset_turn_trackers()

    return RewardHost


def load_combat_reward_weights(environ=None) -> dict:
    from pol_env.Tribes.py.register_env import TribesGymWrapper

    return TribesGymWrapper._load_combat_reward_weights(environ)


STRATZ_TURN_ENV_VAR = "POLYVISION_STRATZ_TURN"


def stratz_turn_of_environ(environ=None) -> int:
    """POLYVISION_STRATZ_TURN (strategy z, stratz_v1): the learner turn at which the fingerprint takes its counts;
    0 (default) records nothing new."""
    environ = os.environ if environ is None else environ
    raw = str(environ.get(STRATZ_TURN_ENV_VAR, "") or "").strip()
    return max(0, int(float(raw))) if raw else 0


def stratz_counts(state: dict, turn: int) -> dict:
    """Strategy z's game statistics (league_fp_byturn_* info fields): our roads in territory, giants and cities in
    `state` (learner = tribe 0), and the learner turn they were taken at."""
    from pol_env.Tribes.py import combat_shaping

    mine = combat_shaping.totals(state or {}, "0").get("0", {})
    return {"league_fp_byturn_roads": float(mine.get("roads", 0)), "league_fp_byturn_giants": float(mine.get("giants", 0)),
            "league_fp_byturn_cities": float(mine.get("numCities", 0)), "league_fp_byturn_turn": float(turn)}


def econ_end_stats(state: dict, view=None, counts: Optional[dict] = None) -> dict:
    """Per-game economy stats for W&B (CHANGELOG 178), as combat_end_raw_* keys, so CombatMetrics logs each as
    combat_end_raw/<key>_last100 and _ema. From the end state (learner = tribe 0): cities, roads in territory,
    giants, city levels (mean, max, sum, cities at level >= 5). From the learner's last own view: cities connected
    to the capital (the capital not counted; 0 if we have no view or no capital). From `counts`: ruins examined."""
    from pol_env.Tribes.py import combat_shaping

    mine = combat_shaping.totals(state, "0").get("0", {})
    levels = [int(c.get("level", 1)) for c in state.get("cities", []) if int(c["tribe"]) == 0]
    out = {"combat_end_raw_numCities_ours": float(len(levels)),
           "combat_end_raw_roads_ours": float(mine.get("roads", 0)),
           "combat_end_raw_giants_ours": float(mine.get("giants", 0)),
           "combat_end_raw_city_level_mean_ours": float(np.mean(levels)) if levels else 0.0,
           "combat_end_raw_city_level_max_ours": float(max(levels, default=0)),
           "combat_end_raw_city_level_sum_ours": float(sum(levels)),
           "combat_end_raw_cities_level5plus_ours": float(sum(lv >= 5 for lv in levels)),
           "combat_end_raw_ruins_examined_ours": float((counts or {}).get("ruins_examined", 0))}
    connected = 0
    if view is not None:
        try:
            from pol_env.Tribes.py import econ_rewards

            b = econ_rewards.Board(view)
            c = b.connected()
            connected = max(0, len(c) - (1 if b.capital in c else 0))
        except Exception:  # a stat must never end a game
            connected = 0
    out["combat_end_raw_connected_ours"] = float(connected)
    return out


class CombatReward:
    """The Tribes combat reward (register_env.py, step): outcome + early win + change in the weighted potential
    (paid out at `terminal_potential` at game end) + opt-in per-step events, on states from the two views."""

    def __init__(self, weights: dict, max_turns: int):
        self.weights = dict(weights)
        self.host = _reward_host_class()(weights, max_turns)
        self.prev_terms: dict = {}
        self.prev_state: Optional[dict] = None
        self.components: Dict[str, float] = {}
        # Dynamic shaping scale (ppo_batched --shaping-scale-schedule, CHANGELOG 159): multiplies the shaping part
        # of each step's reward (potential shaping incl. its terminal payout, and every event except turn_penalty),
        # on top of any static POLYVISION_COMBAT_REWARD_SHAPING_SCALE already folded into the weights. The outcome
        # terms of register_env.COMBAT_OUTCOME_TERMS (win / loss / timeout, early_win, turn_penalty) are never
        # scaled. 1.0 (default) returns the reward bit for bit. Logged components and info fields stay unscaled.
        self.shaping_scale = 1.0
        self.game_counts: Dict[str, int] = {"ruins_examined": 0}  # econ_end_stats (CHANGELOG 178)
        self.last_view = None
        # N players (CHANGELOG 186): the env's _outcome sets the learner's placement reward (+1 first .. -1 last) for
        # the step that ends a game of more than two seats; the next step() pays it instead of win / loss. None: the
        # existing outcome terms, bit for bit.
        self.pending_placement: Optional[float] = None

    def reset(self, state: dict):
        h = self.host
        self.game_counts = {"ruins_examined": 0}
        self.last_view = None
        h._turn_count = 0
        h._combat_ep_research_turn = {}
        h._winter_paid = set()
        h._econ_state = {}
        h._focus_paid = set()
        h._combat_reset_turn_trackers()
        h._combat_turn_start_state = state
        self.prev_terms = h._combat_phi_terms(state)
        self.prev_state = state
        # the coaching terms (CHANGELOG 120) are logged every game they are on, even when they never fire
        self.components = {k: 0.0 for k in self.LOGGED_TERMS if self.weights.get(k)}

    LOGGED_TERMS = ("unit_exposed", "exposed_loss", "organization_first")

    def step(self, post: dict, action: dict, legal: List[dict], start_obs: dict, outcome: str, terminated: bool,
             truncated: bool, turns_ended: int, next_pre: Optional[dict] = None, view=None) -> dict:
        """`post`: the state after the action (and the opponent's reply), unit ids followed from the decision state;
        `next_pre`: the same state with the ids the next decision's actions use (default `post`); `view`: the
        learner's own engine view at the decision (the threat of unit_exposed / exposed_loss reads only it)."""
        w, h = self.weights, self.host
        h._combat_learner_view = view
        if view is not None:
            self.last_view = view
        if str(action.get("type")) == "EXAMINE":
            self.game_counts["ruins_examined"] = self.game_counts.get("ruins_examined", 0) + 1
        placement, self.pending_placement = self.pending_placement, None
        if placement is not None:
            # 1st: the win weight, last: the loss weight, linear in between (a timeout adds the timeout weight)
            v = float(placement)
            outcome_reward = v * w["win"] if v >= 0 else -v * w["loss"]
            if truncated and not terminated:
                outcome_reward += w["timeout"]
        elif outcome == "win":
            outcome_reward = w["win"]
        elif outcome == "loss":
            outcome_reward = w["loss"]
        else:
            outcome_reward = w["timeout"] if truncated else 0.0
        game_over = bool(terminated or truncated)
        h._turn_count = int(turns_ended)
        early_win = w["early_win"] * max(0.0, 1.0 - float(turns_ended) / float(h.MAX_TURNS)) if outcome == "win" else 0.0
        terms = h._combat_phi_terms(post)
        tp = w["terminal_potential"] if game_over else 1.0
        shaping_terms = {k: tp * v - self.prev_terms.get(k, 0.0) for k, v in terms.items()}
        action_type = str(action.get("type"))
        events = h._combat_event_rewards(self.prev_state, post, action, action_type, legal, start_obs)
        self.prev_terms, self.prev_state = terms, (next_pre if next_pre is not None else post)
        if action_type == "END_TURN":
            h._combat_turn_start_state = self.prev_state
            h._combat_reset_turn_trackers()
        parts = {"outcome": float(outcome_reward), "early_win": float(early_win)}
        parts.update({f"phi_{k}": float(v) for k, v in shaping_terms.items()})
        parts.update({k: float(v) for k, v in events.items()})
        for k, v in parts.items():
            self.components[k] = self.components.get(k, 0.0) + v
        if self.shaping_scale == 1.0:
            reward = float(outcome_reward + early_win + sum(shaping_terms.values()) + sum(events.values()))
        else:
            kept = float(events.get("turn_penalty", 0.0))
            scaled = sum(shaping_terms.values()) + sum(v for k, v in events.items() if k != "turn_penalty")
            reward = float(outcome_reward + early_win + kept + float(self.shaping_scale) * scaled)
        return {"reward": reward,
                "outcome_reward": float(outcome_reward), "shaping": float(sum(shaping_terms.values())),
                "events": float(sum(events.values())), "potential": float(sum(terms.values()))}


# --- the rule data's ids --------------------------------------------------------------------------------------

def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


# Our names -> the rule data's names (normalised), where they differ from our name lowercased.
UNIT_RULE_NAMES = {"SWORDMAN": ("swordsman",), "SUPERUNIT": ("giant",), "MIND_BENDER": ("mindbender",)}
TECH_RULE_NAMES = {"FREE_SPIRIT": ("freespirit",)}
RESOURCE_RULE_NAMES = {"ANIMAL": ("game",), "CROPS": ("crop",), "ORE": ("metal",), "FISH": ("fish",), "WHALES": ("whale", "whales"),
                       "FRUIT": ("fruit",)}
TRIBE_RULE_NAMES = {0: ("xinxi",), 1: ("imperius",), 2: ("bardur",), 3: ("oumaji",), 4: ("kickoo",),
                    5: ("hoodrick",), 6: ("luxidoor",), 7: ("vengir",), 8: ("zebasi",), 9: ("aimo",),
                    10: ("quetzali",), 11: ("yadakk",)}


def rules_json_path(path: Optional[str] = None) -> Optional[str]:
    """The rule file to read ids from: `path`, else ENGINE_FAST_RULES, else POLYVISION_POLYBOTS_RULES_JSON (e.g. the
    engine clone's rules/rules-124.json), else None. engine_fast 0.2+ carries the rules itself but does not hand
    the text to Python, so without a file the adapter's tables (checked against rules-124.json) are used."""
    return path or os.environ.get(RULES_ENV_VAR) or os.environ.get(RULES_JSON_ENV_VAR) or None


def load_rules(path: Optional[str] = None) -> dict:
    path = rules_json_path(path)
    if not path:
        raise FileNotFoundError(f"no rule file: set {RULES_ENV_VAR} or {RULES_JSON_ENV_VAR}")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# Section names in the game's asset (extract_rules.py input) and in the engine's own format (rules-124.json).
_RULE_SECTIONS = {"units": ("unitData", "units"), "techs": ("techData", "techs"),
                  "resources": ("resourceData", "resources"), "tribes": ("tribeData", "tribes")}


def rule_section(rules: dict, section: str) -> Dict[str, dict]:
    """{name: entry} of one section in either format; each entry gets "idx" (the game id) and, for tribes,
    "startingUnit" / "startingTech"."""
    game, engine = _RULE_SECTIONS[section]
    raw = rules.get(game) if isinstance(rules.get(game), dict) else rules.get(engine)
    out = {}
    for name, v in (raw or {}).items():
        if not isinstance(v, dict) or ("idx" not in v and "id" not in v):
            continue
        e = dict(v)
        e["idx"] = int(v.get("idx", v.get("id")))
        if "starting_unit" in v:
            e.setdefault("startingUnit", v["starting_unit"])
        if "starting_tech" in v:
            e.setdefault("startingTech", v["starting_tech"])
        out[name] = e
    return out


def _ids_by_name(section: dict) -> Dict[str, int]:
    return {_norm(k): int(v["idx"]) for k, v in (section or {}).items()}


def ids_from_rules(rules: dict) -> dict:
    """The adapter's id tables rebuilt from the rule data's names: {table: {game id: our name or key}}, plus
    unit statistics by our unit name."""
    sections = {k: rule_section(rules, k) for k in _RULE_SECTIONS}
    units, techs = _ids_by_name(sections["units"]), _ids_by_name(sections["techs"])
    resources, tribes = _ids_by_name(sections["resources"]), _ids_by_name(sections["tribes"])

    def find(table, ours, aliases):
        for n in aliases.get(ours, (_norm(ours),)):
            if n in table:
                return table[n]
        return None

    out = {"units": {}, "techs": {}, "resources": {}, "tribes": {}, "unit_stats": {}}
    unit_entries = {int(v["idx"]): v for v in sections["units"].values()}
    # Health may be stored in tenths (a warrior 100) while the view shows 10 per warrior: scale to the view's units.
    warrior = unit_entries.get(units.get("warrior", -1), {})
    hp_scale = 10 if int(warrior.get("health", 10)) >= 50 else 1
    for ours in ab.OUR_UNIT_KEYS:
        if ours in ("BOAT", "SHIP", "BATTLESHIP"):  # our pre-2.8 naval units are not the game's
            continue
        gid = find(units, ours, UNIT_RULE_NAMES)
        if gid is not None:
            out["units"][gid] = ours
            raw = unit_entries[gid]
            out["unit_stats"][ours] = (int(raw.get("cost", 0)), int(raw.get("health", 10 * hp_scale)) // hp_scale,
                                       int(raw.get("movement", 1)), int(raw.get("range", 1)))
    for ours in ab.OUR_TECH_ORDER:
        gid = find(techs, ours, TECH_RULE_NAMES)
        if gid is not None:
            out["techs"][gid] = ours
    for ours in ab.OUR_RESOURCE_KEYS:
        gid = find(resources, ours, RESOURCE_RULE_NAMES)
        if gid is not None:
            out["resources"][gid] = ours
    for key, aliases in TRIBE_RULE_NAMES.items():
        gid = next((tribes[a] for a in aliases if a in tribes), None)
        if gid is not None:
            out["tribes"][gid] = key
    return out


ADAPTER_TABLES = {"units": "UNIT_TO_OURS", "techs": "TECH_TO_OURS", "resources": "RESOURCE_TO_OURS",
                  "tribes": "TRIBE_TO_OURS"}


def compare_ids(derived: dict) -> Dict[str, List[str]]:
    """Differences between the adapter's tables and the ids derived from the rule data, by table."""
    out = {}
    for table, attr in ADAPTER_TABLES.items():
        have = getattr(ab, attr)
        want = derived[table]
        rows = []
        for gid in sorted(set(have) | set(want)):
            a, b = have.get(gid), want.get(gid)
            if a != b:
                rows.append(f"{gid}: adapter {a!r}, rule data {b!r}")
        if rows:
            out[table] = rows
    return out


def apply_rule_ids(rules: dict) -> Dict[str, List[str]]:
    """Replace the adapter's id tables (in this process) by the ids derived from the rule data; returns what
    changed. Resource ids keep only the resources the adapter maps (HARVESTABLE etc. use our names)."""
    derived = ids_from_rules(rules)
    diff = compare_ids(derived)
    for table, attr in ADAPTER_TABLES.items():
        if derived[table]:
            have = getattr(ab, attr)
            keep = {k: v for k, v in derived[table].items() if table != "resources" or v in ab.RESOURCE_TO_OURS.values()}
            have.clear()
            have.update(keep)
    UNIT_STATS.update(derived["unit_stats"])
    return diff


def use_rule_ids(engine_rules: Optional[str] = None) -> Dict[str, List[str]]:
    """Apply the ids of the rule file `rules_json_path` finds; without one, keep the adapter's tables, which
    tools/check_polybots_ids.py found identical to rules-124.json (engine_fast 0.2.0's carried rules)."""
    path = rules_json_path(engine_rules)
    if not path:
        print(f"[POLYBOTS] no rule file ({RULES_ENV_VAR} / {RULES_JSON_ENV_VAR} unset): the adapter's ids, "
              "which match rules version 124")
        return {}
    return apply_rule_ids(load_rules(path))


# --- the encoder ------------------------------------------------------------------------------------------------

# evaluation only: 1 lets a position with more legal actions than the checkpoint's max_legal_actions widen its arrays
# instead of raising (tools/evaluate_polybots.py sets it; training never does, its batches need the fixed width)
LEGAL_OVERFLOW_ENV_VAR = "POLYVISION_EVAL_LEGAL_OVERFLOW"

# spatial_resnet_any training (ppo_ragged, CHANGELOG 183): a position with more legal actions than max_legal widens its
# arrays up to this safety ceiling instead of raising; unset or 0 (the default) keeps the max_legal error.
LEGAL_CEILING_ENV_VAR = "POLYVISION_LEGAL_CEILING"


def legal_ceiling(environ=None) -> int:
    environ = os.environ if environ is None else environ
    raw = str(environ.get(LEGAL_CEILING_ENV_VAR, "") or "").strip()
    return int(raw) if raw else 0


def legal_slot_tensors(id_to_raw: dict, action_n: int, max_legal: int):
    """`TribesGymWrapper._build_legal_slot_tensors(mask)` from the mask's own source, the legal ids (`id_to_raw`
    keys): the ids in ascending order, padded to `max_legal`, and the valid mask. Same arrays, without scanning the
    93,454-entry mask (tools/tests/test_polybots_speed.py checks they agree)."""
    legal_ids = np.array(sorted(g for g in map(int, id_to_raw) if 0 <= g < action_n), dtype=np.int32)
    if legal_ids.size > max_legal:
        ceiling = legal_ceiling()
        if ceiling:
            # spatial_resnet_any training (CHANGELOG 183): max_legal is only the arrays' usual width; a position above
            # it widens up to the safety ceiling, and one above the ceiling is an error (a bug must not hide)
            if legal_ids.size > ceiling:
                raise RuntimeError(f"legal_action_count={int(legal_ids.size)} exceeded the safety ceiling "
                                   f"{LEGAL_CEILING_ENV_VAR}={ceiling} (first ids {legal_ids[:8].tolist()})")
        elif os.environ.get(LEGAL_OVERFLOW_ENV_VAR, "") != "1":
            raise RuntimeError(f"legal_action_count={int(legal_ids.size)} exceeded max_legal_actions={max_legal}")
        # evaluation only (CHANGELOG 181): widen this position's arrays; the legal_features actor scores each
        # candidate on its own, so the width does not change its choice among them
        max_legal = int(legal_ids.size)
    padded = np.zeros((max_legal,), dtype=np.int32)
    valid = np.zeros((max_legal,), dtype=np.bool_)
    padded[:legal_ids.size] = legal_ids
    valid[:legal_ids.size] = True
    return padded, valid


# --- exact-input memo of translate + encode for PolicySeat (POLYVISION_FAST_TURN_MEMO, default on) --------------
# The turn search's candidate seats (each with its own encoder copy) are asked to move from the same position again
# and again. PolicySeat translates and encodes that turn each time; with the memo, an encoder and its copies share
# a small LRU of (Translation, Encoded) keyed by a BLAKE2b digest of everything translate reads from the turn (seat,
# size, tiles, scalars, players, tech, moves, previews, defence, max_health, names) and the turn count. encode is a function of those
# inputs and the wrapper's fixed settings; on a hit, the wrapper fields encode writes are written the same way.
# The memo's objects are handed out shared: PolicySeat only reads them. POLYVISION_FAST_TURN_MEMO=0: the original.

TURN_MEMO_ENV_VAR = "POLYVISION_FAST_TURN_MEMO"
TURN_MEMO_CAPACITY = 256
TURN_MEMO_STATS = {"calls": 0, "hits": 0, "unkeyable": 0}
_TURN_FIELDS = ("tiles", "scalars", "players", "tech", "moves", "previews", "defence", "max_health")
_NAMES_DIGEST: Dict[int, tuple] = {}


def turn_memo_on() -> bool:
    return str(os.environ.get(TURN_MEMO_ENV_VAR, "1")).strip().lower() not in ("0", "false", "off", "no")


def _turn_key(turn, turns_ended: int) -> bytes:
    import hashlib

    m = hashlib.blake2b(digest_size=32)
    m.update(f"{int(turns_ended)};{int(getattr(turn, 'seat', -1))};{int(turn.size)};".encode())
    if ab.monuments_enabled():  # the translation differs with monuments (CHANGELOG 123); key unchanged without
        m.update(b"monuments;")
    if ab.diplomacy_tech_enabled():  # and with DIPLOMACY research (CHANGELOG 157)
        m.update(b"diplomacy_tech;")
    # and with POLYVISION_TRIBE_INPUTS (tools/arena_bot.translate adds the tribe fields); key unchanged without
    if os.environ.get("POLYVISION_TRIBE_INPUTS", "").strip() == "1":
        m.update(b"tribe_inputs;")
    if ab.full_game_enabled():  # the full game's translation (CHANGELOG 185); key unchanged without
        m.update(f"full_game;{getattr(turn, 'n_seats', 0)};".encode())
    for name in _TURN_FIELDS:
        v = getattr(turn, name, None)
        if v is None:
            m.update(f"{name}=None;".encode())
            continue
        a = np.ascontiguousarray(np.asarray(v))
        if a.dtype.hasobject:
            raise TypeError(f"turn.{name} holds Python objects")
        m.update(f"{name}{a.dtype.str}{a.shape};".encode())
        m.update(memoryview(a).cast("B"))
    names = turn.names
    entry = _NAMES_DIGEST.get(id(names))
    if entry is None or entry[0] is not names:
        entry = (names, hashlib.blake2b(repr(names).encode(), digest_size=16).digest())
        if len(_NAMES_DIGEST) > 64:
            _NAMES_DIGEST.clear()
        _NAMES_DIGEST[id(names)] = entry
    m.update(entry[1])
    return m.digest()


class WrapperEncoder:
    """Encodes translated turns with a TribesGymWrapper's own code (tools/arena_bot.PolicyEncoder.encode)."""

    def __init__(self, wrapper, turn_memo="new"):
        self.wrapper = wrapper
        from collections import OrderedDict

        # shared with this encoder's copies; None: no memo for this family (the training env)
        self._turn_memo = OrderedDict() if isinstance(turn_memo, str) else turn_memo

    def translate_encode(self, turn, turns_ended: int):
        """(ab.translate(turn, turns_ended), self.encode(...) or None when the translation has no legal action),
        from the memo when this family of encoders has seen the same turn (see TURN_MEMO_ENV_VAR)."""
        def compute():
            tr = ab.translate(turn, turns_ended)
            return tr, (self.encode(tr.obs, tr.legal, turns_ended) if tr.legal else None)

        if self._turn_memo is None or not turn_memo_on():
            return compute()
        try:
            key = _turn_key(turn, turns_ended)
        except Exception:
            TURN_MEMO_STATS["unkeyable"] += 1
            return compute()
        TURN_MEMO_STATS["calls"] += 1
        memo = self._turn_memo
        hit = memo.get(key)
        if hit is not None:
            TURN_MEMO_STATS["hits"] += 1
            memo.move_to_end(key)
            tr, enc = hit
            if enc is not None:  # the wrapper fields encode writes
                w = self.wrapper
                w._turn_count = int(turns_ended)
                w._controlled_tribe_id = 0
                w._queued_village_capture_unit_ids = set(enc.queued)
            return tr, enc
        out = compute()
        memo[key] = out
        if len(memo) > TURN_MEMO_CAPACITY:
            memo.popitem(last=False)
        return out

    @property
    def observation_space(self):
        return self.wrapper.observation_space

    @property
    def action_space(self):
        return self.wrapper.action_space

    def encode(self, obs: dict, legal: List[dict], turns_ended: int) -> Encoded:
        """POLYVISION_FAST_ENCODER=1 (default): the same arrays from polybots_fast_encoder (bit-exact; it hands
        anything it does not reproduce back to this slow path)."""
        w = self.wrapper
        w._turn_count = int(turns_ended)
        w._controlled_tribe_id = 0
        fast = fast_encoder.fast_encoder_enabled() and fast_encoder.wrapper_supported(w)
        mapping = board = None
        if fast:
            try:
                board = fast_encoder.Board(w, obs)
                mapping = fast_encoder.legal_mapping(w, legal, obs, board)
            except Exception:  # the slow path below decides (and raises its own errors)
                mapping = None
            fast_encoder.count("mapping", mapping is not None)
        if mapping is not None:
            id_to_raw, queued = mapping
            w._queued_village_capture_unit_ids = set(queued)  # as the wrapper's filter leaves it
        else:
            _mask, id_to_raw, _diag = w._build_action_mask_and_mapping(legal, obs=obs)
        ids, valid = legal_slot_tensors(id_to_raw, int(w.action_space.n), int(w._max_legal_actions))
        cap = int(w._max_legal_actions)
        if len(ids) > cap:  # an evaluation overflow (CHANGELOG 181): build this position's features at its width
            w._max_legal_actions = len(ids)
        try:
            feats, vec = self._features(w, fast, board, ids, valid, id_to_raw, legal, obs)
        finally:
            w._max_legal_actions = cap
        if len(feats) != len(ids):
            raise RuntimeError(f"legal features for {len(feats)} slots, {len(ids)} legal slots")
        queued = {int(u) for u in getattr(w, "_queued_village_capture_unit_ids", set()) or set()}
        return Encoded(np.asarray(vec, dtype=np.float32), np.asarray(ids, dtype=np.int64),
                       np.asarray(valid, dtype=bool), np.asarray(feats, dtype=np.float32),
                       {int(k): int(v) for k, v in dict(id_to_raw).items()}, queued)

    @staticmethod
    def _features(w, fast, board, ids, valid, id_to_raw, legal, obs):
        feats = vec = None
        if fast:
            try:
                board = board if board is not None and board.ok else fast_encoder.Board(w, obs)
                feats = fast_encoder.legal_features(w, ids, valid, id_to_raw, legal, obs, board)
                vec = fast_encoder.obs_vector(w, obs, board)
            except Exception:
                feats = vec = None
            fast_encoder.count("features", feats is not None)
            fast_encoder.count("obs", vec is not None)
        if feats is None:
            feats = w._build_legal_action_features_padded(ids, valid, id_to_raw, legal, obs)
        if vec is None:
            vec = w._dict_to_array(obs)
        return feats, vec

    def array(self, obs: dict, turns_ended: int) -> np.ndarray:
        self.wrapper._turn_count = int(turns_ended)
        if fast_encoder.fast_encoder_enabled() and fast_encoder.wrapper_supported(self.wrapper):
            try:
                vec = fast_encoder.obs_vector(self.wrapper, obs)
            except Exception:
                vec = None
            fast_encoder.count("array", vec is not None)
            if vec is not None:
                return vec
        return np.asarray(self.wrapper._dict_to_array(obs), dtype=np.float32)

    def copy(self) -> "WrapperEncoder":
        """An encoder with its own per-game state (for the other seat), sharing the catalog. With
        POLYVISION_FAST_ENCODER=1 the copy also shares the wrapper's memo caches of legal-action feature rows
        (`fast_encoder.SHARED_MEMO_ATTRS`: each entry is reused only when its full input signature matches, so
        sharing changes no output); deep-copying them made one copy cost ~10-50 ms once they had grown."""
        from pol_env.Tribes.py.combat_selfplay import OpponentView

        if fast_encoder.fast_encoder_enabled():
            return WrapperEncoder(fast_encoder.opponent_view(self.wrapper), turn_memo=self._turn_memo)
        return WrapperEncoder(OpponentView(self.wrapper).view, turn_memo=self._turn_memo)

    def metadata(self, actor_mode: str = "legal_features", max_legal_actions: Optional[int] = None) -> dict:
        from pol_env.Tribes.py.environment_contract import environment_compatibility_metadata

        meta = environment_compatibility_metadata(self.wrapper, actor_mode=actor_mode,
                                                  max_legal_actions=max_legal_actions)
        meta["phase1_environment_version"] = polybots_environment_version(meta["phase1_environment_version"])
        return meta

    def info_metadata(self) -> dict:
        """The contract fields the env reports in every info (ppo.py records them in the checkpoint sidecar)."""
        w = self.wrapper
        return {"catalog_version": w.CATALOG_VERSION, "canonicalizer_version": w.CANONICALIZER_VERSION,
                "phase1_opening_version": w.PHASE1_OPENING_VERSION,
                "phase1_environment_version": polybots_environment_version(w.PHASE1_ENVIRONMENT_VERSION),
                "map_width": int(w._catalog.width), "map_height": int(w._catalog.height),
                "observation_dim": int(w.observation_space.shape[0]), "global_action_space_n": int(w.action_space.n),
                "action_space_n": int(w.action_space.n), "action_offset_table_hash": w._catalog_fingerprint,
                "action_catalog_fingerprint": w._catalog_fingerprint, "max_legal_actions": int(w._max_legal_actions),
                "legal_action_feature_dim": int(w.ACTION_FEATURE_DIM),
                "legal_action_feature_version": str(w.LEGAL_ACTION_FEATURE_VERSION)}


# Settings the encoder's one Tribes reset must not see: it plays no game, so no league, teacher or privileged obs.
_ENCODER_SUPPRESSED = ("POLYVISION_COMBAT_LEAGUE", "POLYVISION_TEACHER", "POLYVISION_PRIVILEGED_OBS")


def start_tribes_wrapper(rules: Optional[str] = None, max_turns: Optional[int] = None,
                         max_legal_actions: Optional[int] = None, meta: Optional[dict] = None):
    """Start the Tribes wrapper once (JVM), in combat mode, for its catalog and encoding code. With `meta` (a
    checkpoint's .action_interface.json contents) the wrapper takes that checkpoint's interface."""
    ab._use_bundled_jdk()
    if meta is not None:
        use_checkpoint_interface(meta)
    saved = {k: os.environ.get(k) for k in _ENCODER_SUPPRESSED}
    for k in _ENCODER_SUPPRESSED:
        os.environ.pop(k, None)
    os.environ["POLYVISION_COMBAT_LEAGUE"] = "0"
    os.environ.setdefault("POLYVISION_RULES", "polytopia_2_15")  # the real game has 2.15's units and diplomacy
    if rules:
        os.environ["POLYVISION_RULES"] = rules
    if max_turns:
        os.environ["POLYVISION_MAX_TURNS"] = str(int(max_turns))
    if max_legal_actions:
        os.environ["POLYVISION_MAX_LEGAL_ACTIONS"] = str(int(max_legal_actions))
    os.environ.setdefault("POLYVISION_LEVEL_POOL_GLOB", "levels/phase2_pool_1v1/validation/*.csv")
    os.environ.setdefault("POLYVISION_SOLO_NO_OPPONENT_MODE", "0")
    if str(os.environ.get("POLYVISION_FOG_MEMORY", "0")).strip() not in ("", "0"):
        raise SystemExit("polybots-engine does not support POLYVISION_FOG_MEMORY=1 (the fog memory is not rebuilt)")
    from pol_env.Tribes.py.register_env import TribesGymWrapper

    cwd = os.getcwd()
    os.chdir(REPO_ROOT)  # the level pool glob is relative to the repository
    try:
        wrapper = TribesGymWrapper()
        wrapper.reset(seed=0)
    finally:
        os.chdir(cwd)
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    wrapper._controlled_tribe_id = 0
    return wrapper


def load_snapshot(path: str, encoder: WrapperEncoder, memo: bool = True):
    """A SnapshotOpponent for a checkpoint trained here or on Tribes (same interface; see checkpoint_origin). In a
    unit-status run a snapshot without unit status (B0 as a league opponent, CHANGELOG 115) is checked against the
    interface it expects and plays with those inputs dropped (combat_selfplay.without_unit_status), as on Tribes.

    memo=True (evaluation and search) adds the bit-exact exact-input memo of polybots_fast_policy to its policy
    forward (POLYVISION_FAST_POLICY, default on, checked on every call); the training league passes memo=False."""
    from pol_env.Tribes.py.combat_selfplay import (
        SnapshotOpponent, fewer_extra_actions, without_tribe_inputs, without_unit_status,
    )
    from pol_env.Tribes.py.environment_contract import (
        diplomacy_tech_of_version, monuments_of_version, read_checkpoint_metadata, rules_off_of_version, with_rules_off,
    )

    meta = read_checkpoint_metadata(path)
    env_meta = encoder.metadata(actor_mode=meta["actor_mode"], max_legal_actions=meta["max_legal_actions"])
    # A snapshot trained without monuments in a monuments run (CHANGELOG 123): checked against the version it
    # expects, and never offered a monument BUILD (`hide_monument_builds`). It still sees built monuments in the
    # building channels, which it never saw set in training (an opponent only; evaluate it without the flag).
    hide_monuments = (monuments_of_version(env_meta["phase1_environment_version"])
                      and not monuments_of_version(meta.get("phase1_environment_version")))
    if hide_monuments:
        env_meta = dict(env_meta, phase1_environment_version=without_monuments_version(
            env_meta["phase1_environment_version"]))
    # likewise a snapshot trained without DIPLOMACY research in a run with it (CHANGELOG 157)
    hide_diplomacy = (diplomacy_tech_of_version(env_meta["phase1_environment_version"])
                      and not diplomacy_tech_of_version(meta.get("phase1_environment_version")))
    if hide_diplomacy:
        env_meta = dict(env_meta, phase1_environment_version=without_diplomacy_tech_version(
            env_meta["phase1_environment_version"]))
    older = without_unit_status(encoder.wrapper, meta, env_meta)
    base = older[0] if older is not None else env_meta
    no_tribes = without_tribe_inputs(encoder.wrapper, meta, base)  # a snapshot without tribe inputs plays here too
    base = no_tribes[0] if no_tribes is not None else base
    fewer = fewer_extra_actions(encoder.wrapper, meta, base)  # a snapshot with fewer extra families (CHANGELOG 117)
    base = dict(fewer[0] if fewer is not None else base)
    # wrapper rules switched off change what is legal, not what the snapshot reads (as SnapshotOpponent)
    base["phase1_environment_version"] = with_rules_off(base["phase1_environment_version"],
                                                        rules_off_of_version(meta.get("phase1_environment_version")))
    checkpoint_origin(meta, base)
    view = copy.copy(encoder.wrapper)  # metadata only: SnapshotOpponent validates against the checkpoint's version
    view.PHASE1_ENVIRONMENT_VERSION = str(meta["phase1_environment_version"])
    # POLYVISION_ANY_SIZE=1 (CHANGELOG 191): an any-size snapshot is checked and built against the run's any-size
    # interface (the plain wrapper view is 11x11 without the integer legal columns)
    any_enc = encoder if getattr(encoder, "is_any_size", False) else None
    snapshot = SnapshotOpponent(path, view, any_size_encoder=any_enc) if any_enc is not None else \
        SnapshotOpponent(path, view)
    if hide_monuments:
        hide_monument_builds(snapshot, encoder.wrapper)
    if hide_diplomacy:
        hide_ids(snapshot, diplomacy_research_mask(encoder.wrapper))
    if memo:
        from pol_env.Tribes.py import polybots_fast_policy

        polybots_fast_policy.install(snapshot)
    return snapshot


def monument_build_mask(wrapper) -> np.ndarray:
    """Per global action id of the wrapper's catalog: True for a BUILD of a monument (arena_bot.MONUMENT_TO_BUILDING)."""
    cat = wrapper._catalog
    mask = np.zeros(int(cat.total_size), dtype=bool)
    start, n = int(cat.offsets["BUILD"]), int(cat.n_tiles)
    for name in ab.MONUMENT_TO_BUILDING.values():
        b = cat.building_to_idx.get(name)
        if b is not None:
            mask[start + b * n:start + (b + 1) * n] = True
    return mask


def diplomacy_research_mask(wrapper) -> np.ndarray:
    """Per global action id of the wrapper's catalog: True for RESEARCH_TECH DIPLOMACY (CHANGELOG 157)."""
    cat = wrapper._catalog
    mask = np.zeros(int(cat.total_size), dtype=bool)
    gid = cat.id_research("DIPLOMACY")
    if gid is not None:
        mask[int(gid)] = True
    return mask


def hide_monument_builds(snapshot, wrapper):
    """Take monument BUILD ids out of what `snapshot` (a SnapshotOpponent) may choose, on top of its own id map."""
    return hide_ids(snapshot, monument_build_mask(wrapper))


def hide_ids(snapshot, mask: np.ndarray):
    """Take the ids where `mask` is True out of what `snapshot` may choose, on top of its own id map."""
    inner = snapshot.id_map

    def id_map(run_ids):
        run_ids = np.asarray(run_ids, dtype=np.int64)
        ids, keep = inner(run_ids) if inner is not None else (run_ids, np.ones(run_ids.shape, dtype=bool))
        return ids, np.asarray(keep, dtype=bool) & ~mask[np.clip(run_ids, 0, len(mask) - 1)]

    snapshot.id_map = id_map
    return snapshot


# --- configuration ----------------------------------------------------------------------------------------------

def _ints(raw, default):
    raw = str(raw if raw is not None else "").strip()
    return tuple(int(x) for x in raw.split(",") if x.strip()) if raw else tuple(default)


@dataclass
class PolybotsConfig:
    size: int = 11
    maps: tuple = (1,)
    mode: int = MODE_MIGHT
    learner_tribes: tuple = (TRIBE_BARDUR,)
    opponent_tribes: tuple = (TRIBE_IMPERIUS, TRIBE_XIN_XI, TRIBE_OUMAJI)
    opponent: str = "rush"
    swap_prob: float = 0.0
    max_turns: int = 20
    action_limit: int = 3000
    max_decisions: int = 1000
    max_decisions_per_turn: int = ab.MAX_DECISIONS_PER_TURN
    ids: str = "rules"
    rules_path: Optional[str] = None
    # N players (POLYVISION_N_PLAYERS=1, CHANGELOG 186): the seat-count mix [(seats, weight)] and one tribe list per
    # opponent in turn order after the learner (empty: opponent_tribes). Unused without the flag.
    seats: tuple = ((2, 1.0),)
    seat_tribes: tuple = ()
    # Map-scaled settings (pol_env/Tribes/py/map_scaling.py; all off by default, unused then): the game length in
    # learner turns when POLYVISION_GAME_TURNS decouples it from the horizon max_turns (None: max_turns), and the
    # configured (11x11) (max_decisions, action_limit) once POLYVISION_SCALE_EPISODE_CAPS has scaled them (() otherwise).
    game_turns: Optional[int] = None
    cap_base: tuple = ()

    @property
    def turn_limit(self) -> int:
        """Learner turns before the game is truncated: game_turns, else the horizon max_turns."""
        return int(self.game_turns) if self.game_turns else int(self.max_turns)

    @classmethod
    def from_environ(cls, environ=None) -> "PolybotsConfig":
        e = os.environ if environ is None else environ
        g = lambda k, d=None: e.get(f"POLYVISION_POLYBOTS_{k}", d)  # noqa: E731
        from pol_env.Tribes.py.environment_contract import resolve_any_size

        any_size = resolve_any_size(e)
        size = int(g("SIZE", 11))
        if any_size and g("SIZE") is None:
            # POLYVISION_ANY_SIZE=1 (CHANGELOG 184): one board size per engine Batch; the batched shards set
            # POLYVISION_POLYBOTS_SIZE to theirs, a legacy env without it takes the mix's smallest size
            from pol_env.Tribes.py import any_size as AS
            size = AS.supported_sizes(AS.size_mix(e))[0]
        c = cls(size=size, maps=_ints(g("MAP"), (1,)), mode=int(g("MODE", MODE_MIGHT)),
                learner_tribes=_ints(g("LEARNER_TRIBES"), cls.learner_tribes),
                opponent_tribes=_ints(g("OPPONENT_TRIBES"), cls.opponent_tribes),
                opponent=str(g("OPPONENT", "rush")).strip().lower(), swap_prob=float(g("SWAP_PROB", 0.0)),
                max_turns=int(e.get("POLYVISION_MAX_TURNS", 20)), action_limit=int(g("ACTION_LIMIT", 3000)),
                max_decisions=int(g("MAX_DECISIONS", 1000)), ids=str(g("IDS", "rules")).strip().lower(),
                rules_path=e.get(RULES_ENV_VAR) or None)
        if any_size:  # the per-turn decision cap follows the board (tools/arena_bot.turn_cap; CHANGELOG 184)
            from pol_env.Tribes.py import any_size as AS
            c.max_decisions_per_turn = AS.decisions_per_turn(c.size)
        from pol_env.Tribes.py.environment_contract import resolve_n_players
        if resolve_n_players(e):  # CHANGELOG 186
            from pol_env.Tribes.py import n_players as NP
            c.seats = tuple(NP.seat_mix(e))
            c.seat_tribes = NP.seat_tribes(e)
            if c.seat_tribes and c.seat_tribes[0]:
                # opponent 1 (the next seat) is the env's existing opponent-tribe draw: its list is
                # POLYVISION_POLYBOTS_OPPONENT_TRIBES, so the first SEAT_TRIBES list sets it (never silently ignored)
                first = tuple(int(t) for t in c.seat_tribes[0])
                if g("OPPONENT_TRIBES") is not None and tuple(c.opponent_tribes) != first:
                    raise ValueError(f"{NP.EC.N_PLAYERS_SEAT_TRIBES_ENV_VAR}: opponent 1's list {first} differs from "
                                     f"POLYVISION_POLYBOTS_OPPONENT_TRIBES {tuple(c.opponent_tribes)}; leave it empty")
                c.opponent_tribes = first
        if any_size:  # map-scaled caps, game length (pol_env/Tribes/py/map_scaling.py; each opt-in, no-op when off)
            from pol_env.Tribes.py import map_scaling as MS
            MS.apply_to_config(c, e)
        c.validate()
        return c

    def validate(self):
        if not (self.size == 8 or 11 <= self.size <= 30):
            raise ValueError(f"POLYVISION_POLYBOTS_SIZE={self.size}: the engine takes 8 or 11 to 30")
        if any(m not in MAP_PRESETS for m in self.maps):
            raise ValueError(f"POLYVISION_POLYBOTS_MAP={self.maps}: presets are 1 to 6")
        for t in self.learner_tribes + self.opponent_tribes:
            if not 2 <= t <= 17:
                raise ValueError(f"tribe id {t}: the game's tribe ids are 2 to 17")
        if self.opponent not in SCRIPTED and not is_frozen_bot(self.opponent):
            raise ValueError(f"POLYVISION_POLYBOTS_OPPONENT={self.opponent!r}: expected one of {sorted(SCRIPTED)}, "
                             f"{CHAMPION_SPEC}[:sample] or {KEVINZ_PREFIX}BOT")
        if not 0.0 <= self.swap_prob <= 1.0:
            raise ValueError("POLYVISION_POLYBOTS_SWAP_PROB must be between 0 and 1")
        if self.ids not in ("rules", "adapter"):
            raise ValueError("POLYVISION_POLYBOTS_IDS must be rules or adapter")
        if self.max_turns <= 0 or self.max_decisions <= 0:
            raise ValueError("POLYVISION_MAX_TURNS and POLYVISION_POLYBOTS_MAX_DECISIONS must be positive")
        if self.game_turns is not None and not 1 <= int(self.game_turns) <= 200:
            raise ValueError(f"game_turns={self.game_turns}: expected 1 to 200 (engine_fast's round cap)")
        if any(int(n) not in (2, 3, 4) for n, _ in self.seats):
            raise ValueError(f"seat counts {self.seats}: the engine plays 2 to 4 seats")


# --- kevinz917's bots as opponents (tools/kevinz_bot) -------------------------------------------------------------

KEVINZ_PREFIX = "kevinz:"
CHAMPION_SPEC = "champion_polybots"  # kevinz917's champion ported onto engine_fast (tools/kevinz_bot/champion.py)
LEAGUE_SCRIPTED_ENV_VAR = "POLYVISION_COMBAT_LEAGUE_SCRIPTED"
LEAGUE_SCRIPTED_PROB_ENV_VAR = "POLYVISION_COMBAT_LEAGUE_SCRIPTED_PROB"


def is_champion_spec(spec: Optional[str]) -> bool:
    return bool(spec) and str(spec).strip().lower().split(":")[0] == CHAMPION_SPEC


def is_frozen_bot(spec: Optional[str]) -> bool:
    """A kevinz917 bot the env plays itself: champion_polybots[:sample] or kevinz:BOT[+search]."""
    return is_champion_spec(spec) or str(spec or "").strip().startswith(KEVINZ_PREFIX)


def league_environ(environ=None) -> dict:
    """The settings for the league (combat_selfplay.CombatLeague) of a polybots env. A kevinz917 bot in
    POLYVISION_COMBAT_LEAGUE_SCRIPTED is played by the env itself, not by the league, whose scripted opponents are
    Tribes Java agents (polyfish, which it would refuse the kevinz spec for): the league does not see it."""
    environ = dict(os.environ if environ is None else environ)
    if is_frozen_bot(environ.get(LEAGUE_SCRIPTED_ENV_VAR)):
        environ.pop(LEAGUE_SCRIPTED_ENV_VAR)
    return environ


def make_kevinz_seat(spec: str, ef, size: int, max_rounds: int = 200):
    """One of kevinz917's bots: `champion_polybots[:sample]` (the champion ported onto engine_fast, in-process) or
    `kevinz:champion`, `kevinz:champion+search`, ... on its own policy server; their policy plays their engine's
    actions, so the engine must then be tools.kevinz_bot.engine."""
    if is_champion_spec(spec):
        if getattr(ef, "KEVINZ_ENGINE", False):
            raise SystemExit(f"{spec} plays on engine_fast; on kevinz917's own engine use kevinz:champion")
        from tools.kevinz_bot.champion import ChampionSeat, parse_spec as parse_champion

        return ChampionSeat(sample=parse_champion(spec.strip().lower())["sample"])
    if not getattr(ef, "KEVINZ_ENGINE", False):
        raise SystemExit(f"{spec} plays on kevinz917's engine: set POLYVISION_POLYBOTS_ENGINE_MODULE="
                         "tools.kevinz_bot.engine (docs/kevinz-bot.md)")
    from tools.kevinz_bot.client import KevinzClient, KevinzSeat, parse_spec

    opts = parse_spec(spec[len(KEVINZ_PREFIX):])
    client = KevinzClient(opts.pop("bot"), size=size, search=opts.pop("search"), max_turns=max_rounds,
                          lanes=opts.get("lanes"), replies=opts.get("replies"), sample=bool(opts.get("sample")))
    return KevinzSeat(client)


# --- the gym env --------------------------------------------------------------------------------------------------

try:
    import gymnasium as gym
    from gymnasium.envs.registration import register
except ImportError:  # pragma: no cover
    gym = None


class PolybotsCombatEnv(gym.Env if gym is not None else object):
    """Combat on polybots-engine with the Tribes combat env's observation, legal-action info and reward.

    `engine` (an engine_fast-like module), `batch`, `encoder` and `config` can be injected (tests); by default the
    real package, a one-game Batch, a Tribes wrapper started once, and settings from the environment."""

    metadata = {"render_modes": []}

    def __init__(self, engine=None, batch=None, encoder=None, config: Optional[PolybotsConfig] = None,
                 league=None, reward_weights: Optional[dict] = None, privileged_obs: Optional[bool] = None):
        from pol_env.Tribes.py.environment_contract import PRIVILEGED_OBS_ENV_VAR

        if engine is None and not combat_mode_enabled():
            raise SystemExit("polybots-engine is combat-only: set POLYVISION_COMBAT_MODE=1 / POLYVISION_PHASE=2")
        self.config = config or PolybotsConfig.from_environ()
        self.ef = engine or import_engine()
        if getattr(self.ef, "FAKE_ENGINE", False):
            print("[POLYBOTS] WARNING: the scripted fake engine (tools.tests.polybots_fakes) plays, not the real game")
            self.config.ids = "adapter"
        if self.config.ids == "rules" and engine is None:
            changed = use_rule_ids(self.config.rules_path)
            if changed:
                print(f"[POLYBOTS] ids from the rule data replace the adapter's: {json.dumps(changed)}")
        self.encoder = encoder or WrapperEncoder(start_tribes_wrapper(max_turns=self.config.max_turns))
        from pol_env.Tribes.py.environment_contract import resolve_any_size

        self.any_size = bool(resolve_any_size()) and not getattr(self.ef, "FAKE_ENGINE", False)
        from pol_env.Tribes.py.environment_contract import resolve_n_players

        # POLYVISION_N_PLAYERS=1 (CHANGELOG 186): games of 2-4 seats, one opponent policy per seat, placement reward
        self.n_players = bool(resolve_n_players()) and self.any_size
        self.seat_policies = None   # {seat: policy or None (scripted)} in games of more than two seats
        self.seat_snapshots = None  # {seat: league snapshot or None}
        self.placements = None      # {seat: place} once a game of more than two seats is over
        if self.any_size:
            # POLYVISION_ANY_SIZE=1 (CHANGELOG 184): this env's board size (its engine Batch's) encoded by the shared
            # wrapper's catalog rebuilt at that size (no JVM level), padded to the run's largest size P
            from pol_env.Tribes.py.any_size import wrap_encoder

            self.encoder = wrap_encoder(self.encoder, self.config.size, context=self)
        self.opponent_encoder = self.encoder.copy()
        self.opponent_encoder._turn_memo = None  # the turn memo is for search and evaluation; training runs the original code
        width = int(self.encoder.info_metadata()["map_width"])
        if self.any_size:
            width = self.config.size
        if width != self.config.size:
            raise SystemExit(f"POLYVISION_POLYBOTS_SIZE={self.config.size} but the Tribes catalog is {width}x{width}: "
                             "point POLYVISION_LEVEL_POOL_GLOB at Tribes levels of that size (and train a network "
                             "of that size)")
        self.observation_space = self.encoder.observation_space
        self.action_space = self.encoder.action_space
        self.batch = batch or make_batch(self.ef, self.config.size, rules=self.config.rules_path)
        self.game = EngineGame(self.batch, self.ef)
        weights = reward_weights or load_combat_reward_weights()
        if self.any_size:  # POLYVISION_AREA_SHAPING (map_scaling.area_scaled_weights): the same dict when off
            from pol_env.Tribes.py import map_scaling as MS
            weights = MS.area_scaled_weights(weights, self.config.size)
        self.reward = CombatReward(weights, self.config.max_turns)
        if privileged_obs is None:
            privileged_obs = str(os.environ.get(PRIVILEGED_OBS_ENV_VAR, "0")).strip() not in ("", "0")
        self.privileged_obs = bool(privileged_obs)
        if league is None and engine is None and str(os.environ.get("POLYVISION_COMBAT_LEAGUE", "0")).strip() in ("1", "true"):
            from pol_env.Tribes.py.combat_selfplay import CombatLeague

            league = CombatLeague(environ=league_environ(), loader=lambda path, _w: load_snapshot(path, self.encoder, memo=False))
        if league is not None and getattr(league, "scripted", None) is not None:
            # POLYVISION_COMBAT_LEAGUE_SCRIPTED names a Tribes Java opponent (PythonEnv.setOpponentAgent).
            raise ValueError("POLYVISION_COMBAT_LEAGUE_SCRIPTED is a Tribes-engine opponent; "
                             "it is not available with POLYVISION_ENGINE=polybots")
        self.league = league
        # kevinz917's frozen bot: the fixed opponent (POLYVISION_POLYBOTS_OPPONENT=kevinz:...) or, with the league,
        # the opponent of a POLYVISION_COMBAT_LEAGUE_SCRIPTED_PROB share of the games. Started on first use.
        self.kevinz_spec = self.config.opponent if is_frozen_bot(self.config.opponent) else None
        self.league_scripted_prob = 0.0
        scripted = str(os.environ.get(LEAGUE_SCRIPTED_ENV_VAR, "") or "").strip()
        if scripted and self.league is not None:
            if not is_frozen_bot(scripted):
                raise ValueError(f"{LEAGUE_SCRIPTED_ENV_VAR}={scripted!r}: the polybots env takes {CHAMPION_SPEC} "
                                 f"or {KEVINZ_PREFIX}BOT")
            self.kevinz_spec = scripted
            scripted_prob = float(os.environ.get(LEAGUE_SCRIPTED_PROB_ENV_VAR, "0.25"))
            if getattr(self.league, "mix", None) is not None or getattr(self.league, "role", None) is not None:
                # POLYVISION_COMBAT_LEAGUE_MIX (or a league role, CHANGELOG 190): the champion is a PFSP member of
                # the league (no fixed share);
                # SCRIPTED_PROB 0 leaves it out.
                if scripted_prob > 0.0:
                    from pol_env.Tribes.py.combat_selfplay import CHAMPION, CHAMPION_KEY

                    self.league.add_fixed_bot(CHAMPION_KEY, CHAMPION)
            else:
                self.league_scripted_prob = scripted_prob
        self._kevinz = None
        if is_champion_spec(self.kevinz_spec):  # in-process and cheap: load it now, so missing weights fail here
            self._kevinz = make_kevinz_seat(self.kevinz_spec, self.ef, self.config.size)
        self.kevinz_game = False
        self._meta = self.encoder.info_metadata()
        if self.any_size:  # the true board and the run's sizes (the sidecar's supported_sizes)
            self._meta.update({"polybots_board_size": int(self.config.size),
                               "any_size_supported_sizes": ",".join(str(s) for s in self.encoder.sizes)})
        self._rng = np.random.default_rng()
        self._episode = 0
        self.league_branch = None
        # league roles (CHANGELOG 190): behaviour fingerprint fields in the end info (info only, never the
        # observation); on with POLYVISION_LEAGUE_FINGERPRINT=1 or any POLYVISION_LEAGUE_ROLE
        self.league_fingerprint = (str(os.environ.get("POLYVISION_LEAGUE_FINGERPRINT", "0")).strip() not in ("", "0")
                                   or bool(str(os.environ.get("POLYVISION_LEAGUE_ROLE", "") or "").strip()))
        self._fp = None
        # strategy z (stratz_v1): with POLYVISION_STRATZ_TURN=N > 0 the fingerprint also records our roads, giants
        # and cities when the learner's turn N starts (info only; 0 / unset: no new fields)
        self.stratz_turn = stratz_turn_of_environ()

    def any_size_context(self):
        """(seats in this game, map preset) for the any-size scalars (AnySizeEncoder; CHANGELOG 184)."""
        seats = len(getattr(self.game, "seats", ()) or ()) or 2
        return int(seats), (getattr(self, "episode_info", None) or {}).get("polybots_map")

    # -- episode setup ----------------------------------------------------------------------------------------

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))
        options = dict(options or {})
        cfg = self.config
        self._episode += 1
        self.snapshot = None
        self.kevinz_game = self.kevinz_spec is not None and self.league is None
        if self.league is not None:
            pick = self.league.choose(getattr(self.encoder, "wrapper", None))
            if getattr(pick, "is_champion", False) and self.kevinz_spec is not None:  # league mix: the champion
                self.snapshot, self.kevinz_game = None, True
            else:
                self.snapshot = pick
            learner_seat = 1 + int(self.league.choose_seat())
            if self.league_scripted_prob > 0 and self._rng.random() < self.league_scripted_prob:  # 0 with a mix
                self.snapshot, self.kevinz_game = None, True
            self.league_branch = getattr(self.league, "last_branch", None)  # reported with a mix only
        else:
            learner_seat = 2 if self._rng.random() < cfg.swap_prob else 1
        learner_seat = int(options.get("learner_seat", learner_seat))
        for attempt in range(1 if "map_seed" in options else self.RESET_ATTEMPTS):
            map_seed = int(options.get("map_seed", TRAINING_SEED_BASE + int(self._rng.integers(0, 2**30))))
            if self._start_game(map_seed, learner_seat, options):
                break
            self._note_refused_start(map_seed, attempt)
        else:
            raise RuntimeError(f"polybots game did not start for the learner: {self.stop_reason} "
                               f"({self.episode_info})")
        self.episode_info["polybots_reset_attempts"] = attempt + 1
        self._observe()
        self.game.snapshot_ids()
        self._state = self._combat_state()
        self.reward.reset(self._state)
        return self._obs_vec, self._info(reset=True)

    # CHANGELOG 224: each attempt redraws the whole game configuration (map seed, then in _start_game the map preset,
    # the tribes or league pairing pick, and from seat_rng(map_seed) the seat count, the learner's seat and the extra
    # tribes). Attempts after the first run only when the engine refused the game, so a game that starts consumes
    # exactly the draws it did with 5 attempts; only what used to raise after 5 refusals now keeps redrawing.
    RESET_ATTEMPTS = 25

    def _note_refused_start(self, map_seed: int, attempt: int) -> None:
        """A refused game at reset (CHANGELOG 224): count it and warn once per process per refusal reason."""
        reason = str(self.stop_reason)
        counts = self.__dict__.setdefault("reset_refusals", {})
        counts[reason] = counts.get(reason, 0) + 1
        if reason not in _REFUSAL_WARNED:
            _REFUSAL_WARNED.add(reason)
            print(f"[POLYBOTS] WARNING: game refused at the start ({reason}): seed {map_seed}, attempt {attempt + 1}, "
                  f"{json.dumps(self.episode_info, default=str)}; redrawing the configuration (up to "
                  f"{self.RESET_ATTEMPTS} attempts; further refusals for this reason are not printed)")

    def _start_game(self, map_seed: int, learner_seat: int, options: dict) -> bool:
        """Start one game and play the opponent up to the learner's first decision; False if it stopped first."""
        cfg = self.config
        map_preset = int(options.get("map", cfg.maps[int(self._rng.integers(0, len(cfg.maps)))]))
        pick = self._pairing_pick(options)
        if pick is not None:  # POLYVISION_LEAGUE_PAIRING (CHANGELOG 190, 191): tribes and seat count
            mine, theirs, options = pick
        else:
            mine = int(options.get("learner_tribe",
                                   cfg.learner_tribes[int(self._rng.integers(0, len(cfg.learner_tribes)))]))
            theirs = int(options.get("opponent_tribe",
                                     cfg.opponent_tribes[int(self._rng.integers(0, len(cfg.opponent_tribes)))]))
        if self.kevinz_game and is_champion_spec(self.kevinz_spec) and "opponent_tribe" not in options:
            theirs = TRIBE_BARDUR  # the champion trained as Bardur only (their engine has no other tribe)
        tribes = self._setup_seats(learner_seat, mine, theirs, map_seed, options)  # sets learner_seat, opponent_seat
        self.episode_info = {"polybots_map_seed": map_seed, "polybots_map": map_preset, "polybots_learner_tribe": mine,
                             "polybots_opponent_tribe": theirs, "polybots_learner_seat": self.learner_seat}
        self.game.reset(map_seed, tribes, map_preset, cfg.mode, self._game_action_limit(tribes))
        if self.snapshot is not None:
            self.snapshot.reseed(map_seed * 31 + 7)
            self.opponent_seat_policy = PolicySeat(self.opponent_encoder, self.snapshot.act,
                                                   needs_extra=snapshot_reads_extra(self.snapshot))
        elif self.kevinz_game:
            if self._kevinz is None:
                self._kevinz = make_kevinz_seat(self.kevinz_spec, self.ef, cfg.size,
                                                int(getattr(self.batch, "max_turns", 200)))
            self._kevinz.reset(map_seed)
            self.opponent_seat_policy = self._kevinz
        else:
            self.opponent_seat_policy = None
        self._setup_seat_policies(map_seed)  # N players: one policy per other seat (no-op otherwise)
        if self.kevinz_game:  # only then: every other game's info stays as it was (tools/tests polybots golden traces)
            self.episode_info["polybots_opponent"] = self.kevinz_spec
        self._opp_rng = np.random.default_rng(map_seed)
        self.decisions = 0
        self.decisions_this_turn = 0
        self.counts = {"auto_end_turn": 0, "deferred_capture": 0, "opponent_moves": 0}
        self.unmapped: Dict[str, int] = {}
        self.stop_reason = ""
        self._first_contact = -1
        self._fp = {"trained": {}, "first_attack": -1, "tech_turn": {}, "tech_order": []} if self.league_fingerprint else None
        self._pbx_memory = {}  # the learner's memory of this game for the extra polybots inputs
        self._play_opponent()
        if not self.game.playing():  # refused at the start (a rule or setting outside the engine), or failed
            self.stop_reason = self.game.reason() or f"status {self.game.status}"
            return False
        return True

    # -- one learner decision ---------------------------------------------------------------------------------

    def step(self, action):
        gid = int(action)
        raw = self._enc.id_to_raw.get(gid)
        if raw is None:
            raise RuntimeError(f"global action id {gid} is not legal in this state")
        chosen = dict(self._tr.legal[raw])
        index = int(self._tr.arena_index[raw])
        start_obs, legal = self._tr.obs, self._tr.legal
        view = self._turn  # the learner's own view at this decision (the reward's threat map reads only this)
        learner_turns = self.game.turns_ended[self.learner_seat]
        if self._fp is not None:
            self._fingerprint_action(chosen, learner_turns)
        if chosen["type"] == "END_TURN" and self._enc.queued:
            pending = set(self._enc.queued)
            while self.game.playing() and self.game.mover() == self.learner_seat:
                i = deferred_capture_index(self.game.turn(), learner_turns, pending)
                if i is None:
                    break
                self.game.play(i)
                self.counts["deferred_capture"] += 1
            index = end_turn_index(self.game.turn()) if self.game.playing() else None
        if index is not None and self.game.playing():
            self.game.play(index)
        self.decisions += 1
        self.decisions_this_turn = 0 if chosen["type"] == "END_TURN" else self.decisions_this_turn + 1
        if (self.game.playing() and self.game.mover() == self.learner_seat
                and self.decisions_this_turn >= self.config.max_decisions_per_turn):
            self.game.play(end_turn_index(self.game.turn()))  # a policy loop: end the turn for it
            self.counts["auto_end_turn"] += 1
            self.decisions_this_turn = 0
        self._play_opponent()
        while self.game.playing() and self.game.mover() == self.learner_seat:
            self._observe()
            if self._enc.valid.any() or self._turn_limit_reached():
                break
            self.game.play(end_turn_index(self.game.turn()))  # nothing the policy can express: end the turn
            self.counts["auto_end_turn"] += 1
            self._play_opponent()

        status = self.game.status
        terminated = status == STATUS_ENDED or self._learner_out()
        truncated = not terminated and (status != STATUS_PLAYING or self._turn_limit_reached()
                                        or self.decisions >= self.config.max_decisions)
        if status in (STATUS_REFUSED, STATUS_FAILED):
            self.stop_reason = self.game.reason() or f"status {status}"
        outcome = self._outcome(terminated)
        post = self._state  # an ended game has no views: the last state stands
        if self.game.playing():
            # unit ids followed since the decision, and tile ids (what the next decision's actions refer to)
            post, self._state = self._combat_states(self.game.unit_id, None)
            self.game.snapshot_ids()
        # the learner's own view after the action, for winter_rewards.py (monument); None when it is not to move
        self.reward.host._combat_learner_post_view = (
            self._turn if self.game.playing() and self.game.mover() == self.learner_seat else None)
        r = self.reward.step(post, chosen, legal, start_obs, outcome, terminated, truncated,
                             self.game.turns_ended[self.learner_seat], next_pre=self._state, view=view)
        info = self._info()
        info.update({"combat_event_reward": r["events"], "combat_outcome_reward": r["outcome_reward"],
                     "combat_shaping_reward": r["shaping"], "combat_potential": r["potential"],
                     "combat_outcome": outcome if terminated else ("timeout" if truncated else "ongoing"),
                     "combat_win": int(outcome == "win"), "combat_loss": int(outcome == "loss")})
        if terminated or truncated:
            info.update(self._end_info(outcome))
        return self._obs_vec, float(r["reward"]), bool(terminated), bool(truncated), info

    def _pairing_pick(self, options: dict):
        """POLYVISION_LEAGUE_PAIRING (CHANGELOG 190, 191): (learner tribe, first opponent tribe, options) from the
        league's pairing sampler, or None (no sampler, or the caller fixed a tribe). The sampler leans toward the weak
        (main) or 20-60% (exploiters) cells of the 16 x 16 tribe table and, with POLYVISION_N_PLAYERS, also picks the
        seat count (from the configured mix's counts) and every extra opponent's tribe (its own SEAT_TRIBES list),
        which reach _setup_seats as options n_seats / seat_tribes. The board size is the shard's (one engine Batch
        holds one size), so the sampler is conditioned on it. Without a sampler nothing here runs."""
        pairing = getattr(self.league, "pairing", None) if self.league is not None else None
        if pairing is None or "learner_tribe" in options or "opponent_tribe" in options:
            return None
        cfg = self.config
        seats, lists = (2,), None
        if getattr(self, "n_players", False) and not self.kevinz_game and "n_seats" not in options \
                and "seat_tribes" not in options:
            from pol_env.Tribes.py import n_players as NP
            seats = tuple(sorted({int(n) for n, w in cfg.seats if float(w) > 0})) or (2,)
            # opponent k >= 2's list (opponent 1 draws from opponent_tribes, as in _setup_seats)
            lists = NP.opponent_tribe_lists(max(seats), 0, cfg.seat_tribes, cfg.opponent_tribes)[1:]
        pick = pairing.sample(cfg.learner_tribes, cfg.opponent_tribes, sizes=(int(cfg.size),), seats=seats,
                              seat_lists=lists)
        mine, opp = int(pick["learner_tribe"]), [int(t) for t in pick["opponent_tribes"]]
        options = dict(options)
        if lists is not None:
            options["n_seats"] = int(pick["seats"])
            if int(pick["seats"]) > 2:
                options["seat_tribes"] = opp
        return mine, opp[0], options

    def _fingerprint_action(self, chosen: dict, turn: int) -> None:
        """League fingerprint (CHANGELOG 190): units trained by type, first attack turn, techs' first-research turns."""
        fp, kind = self._fp, str(chosen.get("type"))
        if kind == "SPAWN":
            u = str(chosen.get("unit_type", "OTHER"))
            fp["trained"][u] = fp["trained"].get(u, 0) + 1
        elif kind == "ATTACK" and fp["first_attack"] < 0:
            fp["first_attack"] = int(turn)
        elif kind == "RESEARCH_TECH":
            t = str(chosen.get("tech_type", "OTHER"))
            if t not in fp["tech_turn"]:
                fp["tech_turn"][t] = int(turn)
                fp["tech_order"].append(t)
        if getattr(self, "stratz_turn", 0) > 0 and "byturn" not in fp and int(turn) >= self.stratz_turn:
            fp["byturn"] = stratz_counts(self._state, int(turn))  # strategy z: the counts as turn N starts

    def _fingerprint_info(self, mine: list) -> dict:
        """Info-only fields for league_roles.fingerprint: the full unit mix alive at the end, units trained, first
        attack turn, each tech's first-research turn and the research order, the end turn."""
        out = {}
        for name in sorted({str(u["type"]) for u in mine}):
            out[f"combat_end_raw_units_{name}_ours"] = float(sum(str(u["type"]) == name for u in mine))
        fp = self._fp or {"trained": {}, "first_attack": -1, "tech_turn": {}, "tech_order": []}
        for u, n in fp["trained"].items():
            out[f"league_fp_trained_{u}"] = float(n)
        out["league_fp_first_attack_turn"] = float(fp["first_attack"])
        for t, turn in fp["tech_turn"].items():
            out[f"league_fp_tech_turn_{t}"] = float(turn)
        out["league_fp_tech_order"] = ",".join(fp["tech_order"])
        out["league_fp_end_turn"] = float(self.game.turns_ended.get(self.learner_seat, 0))
        if getattr(self, "stratz_turn", 0) > 0:  # a game over before turn N: its end counts
            out.update(fp.get("byturn") or stratz_counts(self._state, int(out["league_fp_end_turn"])))
        return out

    def set_shaping_scale(self, scale: float) -> float:
        """ppo_batched --shaping-scale-schedule (CHANGELOG 159): the shaping part of every later step's reward is
        multiplied by `scale` (CombatReward.shaping_scale; outcome terms unscaled). 1.0 = the reward unchanged."""
        scale = float(scale)
        if not (np.isfinite(scale) and scale >= 0.0):
            raise ValueError(f"shaping scale must be finite and >= 0, got {scale!r}")
        self.reward.shaping_scale = scale
        return scale

    # -- internals -------------------------------------------------------------------------------------------

    # -- N players (CHANGELOG 186) --------------------------------------------------------------------------------

    def _setup_seats(self, learner_seat: int, mine: int, theirs: int, map_seed: int, options: dict) -> list:
        """The tribe of every seat, and self.learner_seat / self.opponent_seat (the next seat in turn order). Without
        POLYVISION_N_PLAYERS, or in a 2-seat game, exactly the 1v1 setup. With more seats the seat count, the
        learner's seat (uniform when the env would swap seats: a league or swap_prob > 0) and the extra opponents'
        tribes come from n_players.seat_rng(map_seed), never from the env's own stream. options: n_seats,
        learner_seat, seat_tribes (the opponents' tribes in turn order after the learner)."""
        n = 2
        if self.n_players:
            from pol_env.Tribes.py import n_players as NP
            rng = NP.seat_rng(map_seed)
            n = int(options.get("n_seats", NP.draw_seat_count(self.config.seats, rng)))
            if self.kevinz_game:
                n = 2  # kevinz917's bots play 1v1 only
        if n <= 2:
            self.learner_seat, self.opponent_seat = learner_seat, 3 - learner_seat
            return [mine, theirs] if learner_seat == 1 else [theirs, mine]
        if not 2 < n <= 4:
            raise ValueError(f"{n} seats: the engine plays 2 to 4")
        if "learner_seat" in options:
            seat = int(options["learner_seat"])
        elif self.league is not None or self.config.swap_prob > 0:
            seat = 1 + int(rng.integers(0, n))
        else:
            seat = 1
        if not 1 <= seat <= n:
            raise ValueError(f"learner seat {seat} in a {n}-seat game")
        if "seat_tribes" in options:
            opp = [int(t) for t in options["seat_tribes"]]
            if len(opp) != n - 1:
                raise ValueError(f"seat_tribes {opp}: {n - 1} opponent tribes needed")
        else:
            lists = NP.opponent_tribe_lists(n, theirs, self.config.seat_tribes, self.config.opponent_tribes)
            opp = [int(theirs)] + [int(lst[int(rng.integers(0, len(lst)))]) for lst in lists[1:]]
        order = NP.seat_order(seat, n)
        tribes = [0] * n
        tribes[seat - 1] = int(mine)
        for s, t in zip(order, opp):
            tribes[s - 1] = int(t)
        self.learner_seat, self.opponent_seat = seat, order[0]
        return tribes

    def _setup_seat_policies(self, map_seed: int):
        """N players: a policy for every other seat. The next seat keeps the opponent the env picked (league
        snapshot, champion or scripted); each further seat draws its own from the league (a champion pick plays the
        scripted opponent: kevinz917's bots are 1v1 only), else plays the scripted opponent."""
        self.seat_policies = self.seat_snapshots = self.placements = None
        if not self.n_players:
            return
        seats = list(self.game.seats)
        self.episode_info["polybots_n_seats"] = len(seats)
        if len(seats) <= 2:
            return
        from pol_env.Tribes.py import n_players as NP

        self.episode_info["polybots_seat_tribes"] = ",".join(str(self.game.tribes[s]) for s in seats)
        order = NP.seat_order(self.learner_seat, len(seats))
        policies = {order[0]: self.opponent_seat_policy}
        snaps = {order[0]: self.snapshot}
        for k, seat in enumerate(order[1:], start=2):
            snap = None
            if self.league is not None:
                pick = self.league.choose(getattr(self.encoder, "wrapper", None))
                snap = None if getattr(pick, "is_champion", False) else pick
            if snap is not None:
                snap.reseed(map_seed * 31 + 7 + 1009 * k)
                policies[seat] = PolicySeat(self.opponent_encoder, snap.act, needs_extra=snapshot_reads_extra(snap))
            else:
                policies[seat] = None
            snaps[seat] = snap
        self.seat_policies, self.seat_snapshots = policies, snaps

    def _seat_policy(self, seat: int):
        """The policy of a non-learner seat: the opponent's (1v1), or that seat's (N players)."""
        policies = self.seat_policies
        return self.opponent_seat_policy if policies is None else policies.get(int(seat))

    def _learner_out(self) -> bool:
        """N players: the learner's seat was eliminated while the game goes on (its episode ends there)."""
        return self.learner_seat in self.game.eliminated if self.seat_policies is not None else False

    def _multi_seat(self) -> bool:
        return self.seat_policies is not None

    def _game_over_placement(self, terminated: bool):
        """N players, more than two seats: when the learner's game is over, every seat's place (self.placements) and
        the learner's placement reward for CombatReward.step (reward.pending_placement)."""
        from pol_env.Tribes.py import n_players as NP

        status = self.game.status
        truncated = not terminated and (status != STATUS_PLAYING or self._turn_limit_reached()
                                        or self.decisions >= self.config.max_decisions)
        if not (terminated or truncated):
            self.reward.pending_placement = None
            return
        winner = self.game.winner() if status == STATUS_ENDED else 0
        self.placements = NP.placements(self.game.seats, self.game.eliminated, winner)
        self.reward.pending_placement = NP.placement_reward(self.placements[self.learner_seat], len(self.game.seats))

    def _game_action_limit(self, tribes) -> int:
        """The engine action limit of a game of len(tribes) seats: config.action_limit, scaled by seats only under
        POLYVISION_SCALE_EPISODE_CAPS=1 (map_scaling.game_action_limit)."""
        if not self.config.cap_base:
            return self.config.action_limit
        from pol_env.Tribes.py import map_scaling as MS
        return MS.game_action_limit(self.config, len(tribes))

    def _turn_limit_reached(self) -> bool:
        return self.game.turns_ended.get(self.learner_seat, 0) >= self.config.turn_limit

    def _outcome(self, terminated: bool) -> str:
        if self._multi_seat():  # N players (CHANGELOG 186): the placement reward, and a loss when we are out
            self._game_over_placement(terminated)
            if terminated and self._learner_out():
                return "loss"
        if not terminated:
            return "ongoing"
        w = self.game.winner()
        return "win" if w == self.learner_seat else ("loss" if w > 0 else "ongoing")

    def _play_opponent(self):
        """Every decision of the other seat until the learner is to move, the game stops, or both sides have played
        their turns."""
        decisions_this_turn = 0
        while self.game.playing() and self.game.mover() != self.learner_seat and not self._learner_out():
            seat = self.game.mover()
            if self.game.turns_ended.get(seat, 0) >= self.config.turn_limit:
                return  # each side plays at most turn_limit turns; the learner's turn limit ends the game
            turn = self.game.turn()
            policy = self._seat_policy(seat)  # the opponent's policy; N players: this seat's
            if decisions_this_turn >= self.config.max_decisions_per_turn:
                index = end_turn_index(turn)
            elif hasattr(policy, "move_game"):  # kevinz917's bot: plays the engine's own actions
                index = policy.move_game(self.game)
            elif policy is not None:
                index = seat_move(policy, turn, self.game.turns_ended.get(seat, 0), self.game.tribe_pair(seat))
            else:
                index = SCRIPTED[self.config.opponent](turn, self._opp_rng)
            kind = self.game.play(index)
            self.counts["opponent_moves"] += 1
            decisions_this_turn = 0 if kind == "EndTurn" else decisions_this_turn + 1

    def _observe(self):
        """Translate and encode the learner's turn (the learner is to move)."""
        turns = self.game.turns_ended[self.learner_seat]
        self._turn = self.game.turn()
        self._tr = ab.translate(self._turn, turns, game_tribes=self.game.tribe_pair(self.learner_seat))
        attach_extra(self.encoder, self._tr, self._turn, turns, self._pbx_memory)
        for k, v in self._tr.unmapped.items():
            self.unmapped[k] = self.unmapped.get(k, 0) + v
        self._enc = self.encoder.encode(self._tr.obs, self._tr.legal, turns)
        self._obs_vec = self._enc.vec
        if self._first_contact < 0 and any(u["tribeId"] == 1 for u in self._tr.obs["unit"].values()):
            self._first_contact = turns

    def _combat_state(self) -> dict:
        """From the mover's view and the other seat's (with two seats, one of them is the learner's)."""
        return self._combat_states(self.game.unit_id)[0]

    def _combat_states(self, *unit_ids) -> List[dict]:
        """`_combat_state` for each unit-id function (None: tile ids), reading the two views once."""
        mover, other = self.game.turn(), self.game.other_turn()
        if self._multi_seat() and self.learner_seat not in (self.game.mover(), int(other.seat)):
            # N players: neither view is the learner's (it is out, or a seat further on stopped at the turn limit);
            # the views give only the mover and the next seat, so the last state stands
            prev = getattr(self, "_state", None)
            if prev is not None:
                return [prev for _ in unit_ids]
        mine, theirs = (mover, other) if self.game.mover() == self.learner_seat else (other, mover)
        extra = getattr(other, "extra_views", None)
        if extra:  # POLYVISION_ALL_OPPONENT_VIEWS=1 (nplayers): every opponent is the enemy side
            return combat_states_from_seat_views(mine, [theirs] + list(extra), self.game.kills,
                                                 self.game.turns_ended[self.learner_seat], unit_ids=unit_ids)
        return combat_states_from_views(mine, theirs, self.game.kills, self.game.turns_ended[self.learner_seat],
                                        unit_ids=unit_ids)

    def _info(self, reset: bool = False) -> dict:
        e = self._enc
        n = int(e.valid.sum())
        info = dict(self._meta)
        info.update({"legal_global_ids_padded": e.ids, "legal_action_valid_mask": e.valid, "legal_action_count": n,
                     "legal_action_features_padded": e.feats, "turn_count": int(self.game.turns_ended[self.learner_seat]),
                     "stars": int(self._tr.obs["tribes"]["0"]["star"]),
                     "city_count": sum(1 for c in self._tr.obs["city"].values() if c["tribeID"] == 0),
                     "unit_count": sum(1 for u in self._tr.obs["unit"].values() if u["tribeId"] == 0),
                     "engine": "polybots"})
        if self.privileged_obs:
            from pol_env.Tribes.py.environment_contract import PRIVILEGED_OBS_INFO_KEY

            if self.game.playing() and self.game.mover() == self.learner_seat:
                merged = merge_views(self._turn, self.game.other_turn())
                full_tr = ab.translate(merged, self.game.turns_ended[self.learner_seat], with_moves=False,
                                       game_tribes=self.game.tribe_pair(self.learner_seat))
                # The privileged critic's extra inputs stay zero (it sees the whole board; saves ~1/3 of a step).
                full = full_tr.obs
                full["revealOpponentTribe"] = True  # tribe inputs: the critic sees the opponent's tribe (and score)
                self._priv_vec = self.encoder.array(full, self.game.turns_ended[self.learner_seat])
            info[PRIVILEGED_OBS_INFO_KEY] = getattr(self, "_priv_vec", self._obs_vec)
        if reset:
            info.update(self.episode_info)
        return info

    def _end_info(self, outcome: str) -> dict:
        s = self._state
        mine = [u for u in s["units"] if u["tribe"] == 0]
        theirs = [u for u in s["units"] if u["tribe"] == 1]
        enemy_capitals = [c for c in s["cities"] if c["tribe"] == 1 and c["capital"]]
        dist = min((max(abs(u["x"] - c["x"]), abs(u["y"] - c["y"])) for u in mine for c in enemy_capitals), default=-1)
        info = dict(self.episode_info)
        info.update({
            "combat_end_own_cities": int(s["tribes"]["0"]["cities"]), "combat_end_enemy_cities": int(s["tribes"]["1"]["cities"]),
            "combat_end_enemy_capitals_held": len(enemy_capitals), "combat_end_min_unit_dist_to_enemy_capital": int(dist),
            "combat_first_contact_tick": int(self._first_contact),
            "combat_end_raw_units_ours": float(len(mine)), "combat_end_raw_units_theirs": float(len(theirs)),
            "combat_end_raw_nKills_ours": float(s["tribes"]["0"]["kills"]),
            "combat_end_raw_nKills_theirs": float(s["tribes"]["1"]["kills"]),
            "combat_end_raw_score_ours": float(s["tribes"]["0"]["score"]),
            "combat_end_raw_score_theirs": float(s["tribes"]["1"]["score"]),
            "polybots_engine_stopped": int(bool(self.stop_reason)), "polybots_stop_reason": self.stop_reason[:200],
            "polybots_decisions": int(self.game.decisions), "polybots_auto_end_turns": int(self.counts["auto_end_turn"]),
            "polybots_deferred_captures": int(self.counts["deferred_capture"]),
            "polybots_unmapped_moves": int(sum(self.unmapped.values())),
        })
        for name in ("RIDER", "WARRIOR", "SWORDMAN"):
            info[f"combat_end_raw_units_{name}_ours"] = float(sum(u["type"] == name for u in mine))
        if self.league_fingerprint:
            info.update(self._fingerprint_info(mine))
        info.update(econ_end_stats(s, self.reward.last_view, self.reward.game_counts))
        for k, v in self.reward.components.items():
            info[f"combat_end_component_{k}"] = float(v)
        if self.n_players:  # CHANGELOG 186: seats, eliminations and the learner's place
            info.update(self._n_players_end_info(outcome))
        if self.kevinz_game:
            info["combat_end_raw_win_vs_kevinz"] = float(outcome == "win")
            info.update({f"kevinz_{k}": int(v) for k, v in self._kevinz.counts.items()})
            self._kevinz.counts = {k: 0 for k in self._kevinz.counts}
        if self.league is not None:
            path = self.snapshot.path if self.snapshot is not None else None
            won = float(outcome == "win")
            seat = self.learner_seat - 1  # 0: moves first, as the Tribes league's learner_seat
            kind = "snapshot" if path else ("kevinz" if self.kevinz_game else "simple")
            role = getattr(self.league, "role", None)
            mixing = getattr(self.league, "mix", None) is not None or role is not None  # scores (CHANGELOG 190)
            # league mix: AlphaStar's payoff scores a draw 0.5; a game that ends without a winner (a timeout or
            # truncation) is our draw. Without a mix the league keeps its win/not-win bool (bit-identical).
            result = (1.0 if outcome == "win" else 0.0 if outcome == "loss" else 0.5) if mixing else outcome == "win"
            if self._multi_seat():  # N players: a result against every seat's snapshot, by place
                mine_place = self.placements[self.learner_seat]
                for seat, snap in (self.seat_snapshots or {}).items():
                    theirs_place = self.placements[seat]
                    r = 1.0 if mine_place < theirs_place else 0.0 if mine_place > theirs_place else 0.5
                    self.league.record(snap.path if snap is not None else None, r if mixing else r == 1.0)
            elif not self.kevinz_game:
                self.league.record(path, result)
            elif mixing:  # league mix: PFSP needs the results against the champion
                from pol_env.Tribes.py.combat_selfplay import CHAMPION_KEY

                self.league.record(CHAMPION_KEY, result)
            info.update({"combat_end_raw_opponent_snapshot": float(path is not None),
                         "combat_end_raw_league_pool_size": float(len(self.league.pool)),
                         "combat_end_raw_learner_seat": float(seat), f"combat_end_raw_win_vs_{kind}": won,
                         f"combat_end_raw_win_seat{seat}": won, "combat_league_opponent": self.kevinz_spec if self.kevinz_game else self.league.label(path),
                         "combat_league_learner_won": won})
            if mixing:  # POLYVISION_COMBAT_LEAGUE_MIX: which branch picked the opponent
                info["combat_league_branch"] = str(self.league_branch)
            score = 1.0 if outcome == "win" else 0.0 if outcome == "loss" else 0.5
            if role is not None:
                info["combat_league_score"] = score
            pairing = getattr(self.league, "pairing", None)
            if pairing is not None:  # POLYVISION_LEAGUE_PAIRING: the pairing table this process samples from
                mine_t, theirs_t = int(self.episode_info["polybots_learner_tribe"]), int(self.episode_info["polybots_opponent_tribe"])
                n_seats, opps, pair_score = 2, [theirs_t], score
                if self._multi_seat() and self.placements is not None:  # N players (CHANGELOG 191): by place
                    n_seats = len(self.game.seats)
                    opps = [int(self.game.tribes[s_]) for s_ in self.game.seats if s_ != self.learner_seat]
                    place = float(self.placements[self.learner_seat])
                    pair_score = (n_seats - place) / float(n_seats - 1)  # 1st 1.0, last 0.0
                pairing.table.record(mine_t, opps, pair_score, size=int(self.config.size), seats=n_seats)
                info.update({"league_pair_size": int(self.config.size), "league_pair_seats": n_seats})
                if n_seats > 2:
                    info.update({"league_pair_score": float(pair_score),
                                 "league_pair_opponent_tribes": ",".join(str(t) for t in opps)})
        return info

    def _n_players_end_info(self, outcome: str) -> dict:
        from pol_env.Tribes.py import n_players as NP

        seats = list(self.game.seats)
        n = len(seats)
        if self._multi_seat() and self.placements is not None:
            place = float(self.placements[self.learner_seat])
        else:
            place = 1.0 if outcome == "win" else float(n) if outcome == "loss" else (1.0 + n) / 2.0
        # every seat's place by its offset after the learner in turn order (0 = the learner): the seat heads'
        # placement labels (nplayers, py_rl/cleanrl/cleanrl/seat_placement.py); info only, nothing reads it otherwise
        if self._multi_seat() and self.placements is not None:
            order = [self.learner_seat] + NP.seat_order(self.learner_seat, n)
            by_offset = [float(self.placements[s]) for s in order]
        else:  # two seats: the other seat holds the remaining place
            by_offset = [place, float(n + 1) - place] if n == 2 else [place]
        places = {f"polybots_place_off{k}": (by_offset[k] if k < len(by_offset) else 0.0) for k in range(4)}
        return {**places, "polybots_n_seats": n,
                "polybots_eliminated_seats": ",".join(str(s) for s in self.game.eliminated),
                "polybots_eliminated_turns": ",".join(str(self.game.eliminated_turns.get(s, -1))
                                                      for s in self.game.eliminated),
                "combat_end_eliminated_count": float(len(self.game.eliminated)),
                "combat_end_learner_eliminated": float(self.learner_seat in self.game.eliminated),
                "combat_end_placement": place, "combat_end_placement_reward": NP.placement_reward(place, n)}

    def close(self):
        if getattr(self, "_kevinz", None) is not None:
            self._kevinz.client.close()
        enc = getattr(self, "encoder", None)
        if enc is not None and hasattr(enc, "wrapper") and hasattr(enc.wrapper, "close"):
            enc.wrapper.close()


if gym is not None:
    try:
        register(id=ENV_ID, entry_point="pol_env.Tribes.py.polybots_env:PolybotsCombatEnv")
    except Exception:  # already registered (module imported twice under different names)
        pass
