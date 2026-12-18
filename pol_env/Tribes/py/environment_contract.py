"""Dimension and checkpoint contracts shared by the Tribes environment tooling."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence


class MapGeometryError(RuntimeError):
    """Raised when a level cannot satisfy an environment's fixed geometry."""


class CheckpointCompatibilityError(RuntimeError):
    """Raised before loading model tensors when interface metadata is incompatible."""


class ObservationContractError(RuntimeError):
    """Raised when an observation violates the environment interface contract."""


PHASE1_ENVIRONMENT_VERSION = "v5_human_information_parity"

# Game-rules version played by the Java engine (core.RulesVersion), selected with POLYVISION_RULES.
# "tribes_2020" is the original Tribes rule set and leaves every version string unchanged, so existing
# checkpoints stay valid. Any other rule set is folded into the environment version, so a checkpoint trained
# under one rule set is rejected under another. See docs/rules-parity.md.
RULES_ENV_VAR = "POLYVISION_RULES"
DEFAULT_RULES_VERSION = "tribes_2020"
SUPPORTED_RULES_VERSIONS = ("tribes_2020", "polytopia_2_15")


def resolve_rules_version(environ: Mapping[str, str] | None = None) -> str:
    """Return the validated rules version requested by the environment (default ``tribes_2020``)."""
    environ = os.environ if environ is None else environ
    raw = str(environ.get(RULES_ENV_VAR, "") or "").strip().lower()
    if not raw:
        return DEFAULT_RULES_VERSION
    if raw not in SUPPORTED_RULES_VERSIONS:
        raise ValueError(
            f"Unknown {RULES_ENV_VAR}={raw!r}; expected one of {', '.join(SUPPORTED_RULES_VERSIONS)}"
        )
    return raw


# Revision of each non-default rule set. Bump it whenever what the rule set plays, shows or allows changes, so
# checkpoints trained under an earlier revision are rejected. Revision 1 carries no suffix.
#   polytopia_2_15 r1: Step 1 and combat basics (CHANGELOG 059).
#   polytopia_2_15 r2: Step 2, Diplomacy, starting stars, backwards research (CHANGELOG 060).
RULES_REVISIONS = {"polytopia_2_15": 2}


def versioned_for_rules(environment_version: str, rules_version: str) -> str:
    """Fold a non-default rules version (and its revision) into an environment version string."""
    if rules_version not in SUPPORTED_RULES_VERSIONS:
        raise ValueError(f"Unsupported rules version {rules_version!r}")
    if rules_version == DEFAULT_RULES_VERSION:
        return str(environment_version)
    revision = int(RULES_REVISIONS.get(rules_version, 1))
    suffix = f"_r{revision}" if revision > 1 else ""
    return f"{environment_version}+rules_{rules_version}{suffix}"

# Enum constants the Java engine defines only for the 2.15 rules (core.Types ... isActive()). They are appended
# to their enums, so dropping them under other rule sets leaves every older index and catalog unchanged.
RULES_ONLY_VOCAB = {
    "polytopia_2_15": {
        "TECHNOLOGY": ("DIPLOMACY",),
        "UNIT": ("CLOAK", "DAGGER"),
    },
}


def filter_vocab_for_rules(vocab: Mapping[str, Sequence[str]], rules_version: str) -> dict:
    """Drop enum names that do not exist under ``rules_version`` from a Types.java vocabulary."""
    excluded: dict[str, set[str]] = {}
    for rules, per_enum in RULES_ONLY_VOCAB.items():
        if rules == rules_version:
            continue
        for enum_name, names in per_enum.items():
            excluded.setdefault(enum_name, set()).update(names)
    return {k: [n for n in v if n not in excluded.get(k, set())] for k, v in vocab.items()}


ACTION_STAR_COST_SCALE = 50.0

MAX_OWNED_CITIES = 9
CITY_SLOT_FEATURE_DIM = 10
CITY_SLOT_FEATURE_NAMES = (
    "city_present",
    "city_x",
    "city_y",
    "city_level",
    "city_population",
    "city_population_need",
    "city_production",
    "city_supported_unit_count",
    "city_unit_capacity",
    "city_is_capital",
)
CITY_BLOCK_DIM = MAX_OWNED_CITIES * CITY_SLOT_FEATURE_DIM  # 90

SUPPORTED_UNIT_TYPES = (
    "WARRIOR",
    "RIDER",
    "DEFENDER",
    "SWORDMAN",
    "ARCHER",
    "CATAPULT",
    "KNIGHT",
    "MIND_BENDER",
    "BOAT",
    "SHIP",
    "BATTLESHIP",
    "SUPERUNIT",
)
NUM_UNIT_TYPE_CHANNELS = len(SUPPORTED_UNIT_TYPES)  # 12

SUPPORTED_BUILDINGS = (
    "PORT",
    "MINE",
    "FORGE",
    "FARM",
    "WINDMILL",
    "CUSTOMS_HOUSE",
    "LUMBER_HUT",
    "SAWMILL",
    "TEMPLE",
    "WATER_TEMPLE",
    "FOREST_TEMPLE",
    "MOUNTAIN_TEMPLE",
    "ALTAR_OF_PEACE",
    "EMPERORS_TOMB",
    "EYE_OF_GOD",
    "GATE_OF_POWER",
    "GRAND_BAZAR",
    "PARK_OF_FORTUNE",
    "TOWER_OF_WISDOM",
)
NUM_BUILDING_CHANNELS = len(SUPPORTED_BUILDINGS)  # 19

TECHNOLOGY_ORDER = (
    "CLIMBING",
    "FISHING",
    "HUNTING",
    "ORGANIZATION",
    "RIDING",
    "ARCHERY",
    "FARMING",
    "FORESTRY",
    "FREE_SPIRIT",
    "MEDITATION",
    "MINING",
    "ROADS",
    "SAILING",
    "SHIELDS",
    "WHALING",
    "AQUATISM",
    "CHIVALRY",
    "CONSTRUCTION",
    "MATHEMATICS",
    "NAVIGATION",
    "SMITHERY",
    "SPIRITUALISM",
    "TRADE",
    "PHILOSOPHY",
)
NUM_TECHNOLOGIES = len(TECHNOLOGY_ORDER)  # 24

# 2.15 rules only (Diplomacy): extra observation blocks, appended so the 2020 layout is unchanged.
# - DIPLOMACY_UNIT_TYPES: one spatial channel each, placed after the resource channel (still inside the spatial
#   part). Own units are +1 (an own hidden Cloak is +0.5), visible enemy units -1.
# - Diplomacy scalars, placed after the city block: DIPLOMACY researched, then for each tribe id below
#   DIPLOMACY_MAX_TRIBES the controlled tribe's relation flags DIPLOMACY_RELATION_FEATURES (0 for itself).
DIPLOMACY_UNIT_TYPES = ("CLOAK", "DAGGER")
DIPLOMACY_TECHNOLOGIES = ("DIPLOMACY",)
DIPLOMACY_MAX_TRIBES = 4
DIPLOMACY_RELATION_FEATURES = ("peace", "war", "offer_to", "offer_from", "embassy_in", "embassy_from", "broke_peace")
DIPLOMACY_SCALAR_DIM = len(DIPLOMACY_TECHNOLOGIES) + DIPLOMACY_MAX_TRIBES * len(DIPLOMACY_RELATION_FEATURES)  # 29
# Action families the 2.15 rules add to the combat catalog (after RECOVER).
DIPLOMACY_TRIBE_ACTION_TYPES = ("OFFER_PEACE", "ACCEPT_PEACE", "BREAK_PEACE", "BUILD_EMBASSY")
DIPLOMACY_ACTION_TYPES = ("INFILTRATE",) + DIPLOMACY_TRIBE_ACTION_TYPES


def rules_have_diplomacy(rules_version: str | None = None) -> bool:
    rules_version = resolve_rules_version() if rules_version is None else rules_version
    return rules_version == "polytopia_2_15"


# Combat fog memory (opt-in, POLYVISION_FOG_MEMORY=1; core.game.FogMemory): what the controlled tribe remembers and
# infers about enemy units it cannot see. Adds spatial channels after the Diplomacy unit channels and scalars at the
# very end, and folds FOG_MEMORY_VERSION_SUFFIX into the environment version (before any rules suffix), so
# checkpoints trained with and without it are told apart.
FOG_MEMORY_ENV_VAR = "POLYVISION_FOG_MEMORY"
FOG_MEMORY_SEE_MOVES_ENV_VAR = "POLYVISION_FOG_MEMORY_SEE_MOVES"
FOG_MEMORY_VERSION_SUFFIX = "+fog_memory_v1"
FOG_MEMORY_CHANNELS = ("fog_presence", "fog_attack", "fog_last_seen", "fog_unseen")
FOG_MEMORY_SCALARS = ("fog_tracked_hidden", "fog_unseen_estimate", "fog_known_enemy_capacity")
FOG_MEMORY_SCALAR_DIM = len(FOG_MEMORY_SCALARS)


def resolve_fog_memory(environ: Mapping[str, str] | None = None) -> bool:
    """Whether the combat fog memory is on. It is combat-only: asking for it outside combat is an error."""
    environ = os.environ if environ is None else environ
    raw = str(environ.get(FOG_MEMORY_ENV_VAR, "") or "").strip()
    if raw in ("", "0"):
        return False
    if raw != "1":
        raise ValueError(f"{FOG_MEMORY_ENV_VAR}={raw!r}: expected 0 or 1")
    combat = str(environ.get("POLYVISION_COMBAT_MODE", "")).strip() == "1" or \
        str(environ.get("POLYVISION_PHASE", "")).strip() == "2"
    if not combat:
        raise ValueError(f"{FOG_MEMORY_ENV_VAR}=1 is combat-only (set POLYVISION_COMBAT_MODE=1 / POLYVISION_PHASE=2)")
    return True


def fog_memory_sees_moves(environ: Mapping[str, str] | None = None) -> bool:
    """Follow a watched enemy move into the fog (default on; POLYVISION_FOG_MEMORY_SEE_MOVES=0 turns it off)."""
    environ = os.environ if environ is None else environ
    return str(environ.get(FOG_MEMORY_SEE_MOVES_ENV_VAR, "1") or "1").strip() != "0"


def versioned_for_fog_memory(environment_version: str, fog_memory: bool) -> str:
    return f"{environment_version}{FOG_MEMORY_VERSION_SUFFIX}" if fog_memory else str(environment_version)


def fog_memory_of_version(environment_version) -> bool:
    return FOG_MEMORY_VERSION_SUFFIX in str(environment_version or "")


# Combat unit status (opt-in, POLYVISION_UNIT_STATUS=1, combat only). Without it the policy sees each unit's type and
# owner but not its health, veteran status or whether it has already acted, so it cannot tell whether an attack kills.
# Adds spatial channels after the fog-memory channels and, for ATTACK actions, the engine's deterministic outcome as
# extra legal-action features (UNIT_STATUS_ACTION_FEATURES). The version gains UNIT_STATUS_VERSION_SUFFIX.
UNIT_STATUS_ENV_VAR = "POLYVISION_UNIT_STATUS"
UNIT_STATUS_VERSION_SUFFIX = "+unit_status_v1"
UNIT_STATUS_CHANNELS = ("unit_hp_fraction", "unit_hp_absolute", "unit_veteran", "unit_can_move", "unit_can_attack")
UNIT_STATUS_HP_SCALE = 40.0  # a Giant's max HP: absolute HP / 40 stays in [0, 1.1]
UNIT_STATUS_ACTION_FEATURES = ("attack_damage", "attack_retaliation", "attack_kills", "attack_attacker_dies")
UNIT_STATUS_DAMAGE_SCALE = 10.0
UNIT_STATUS_FEATURE_VERSION_SUFFIX = "+attack_outcome_v1"


def resolve_unit_status(environ: Mapping[str, str] | None = None) -> bool:
    """Whether the combat unit-status inputs are on. Combat-only: asking for them outside combat is an error."""
    environ = os.environ if environ is None else environ
    raw = str(environ.get(UNIT_STATUS_ENV_VAR, "") or "").strip()
    if raw in ("", "0"):
        return False
    if raw != "1":
        raise ValueError(f"{UNIT_STATUS_ENV_VAR}={raw!r}: expected 0 or 1")
    combat = str(environ.get("POLYVISION_COMBAT_MODE", "")).strip() == "1" or \
        str(environ.get("POLYVISION_PHASE", "")).strip() == "2"
    if not combat:
        raise ValueError(f"{UNIT_STATUS_ENV_VAR}=1 is combat-only (set POLYVISION_COMBAT_MODE=1 / POLYVISION_PHASE=2)")
    return True


def versioned_for_unit_status(environment_version: str, unit_status: bool) -> str:
    return f"{environment_version}{UNIT_STATUS_VERSION_SUFFIX}" if unit_status else str(environment_version)


def unit_status_of_version(environment_version) -> bool:
    return UNIT_STATUS_VERSION_SUFFIX in str(environment_version or "")


# Combat tribe inputs (opt-in, POLYVISION_TRIBE_INPUTS=1, combat only), appended at the very end of the scalars:
# a one-hot of the tribe the policy plays, a one-hot of the opponent's tribe, whether we have met the opponent, and
# the opponent's score. As in the real game (polybots-engine viewer.rs: only `known_players` are shown), the
# opponent's tribe and score stay hidden (zeros) until first contact: the first sight of one of its units or of its
# territory on our own turn, or a diplomatic message / embassy (Tribes engine: Tribe.tribesMet, the same rule under
# the 2.15 rules). The one-hots are over the real game's 16 tribe ids (2..17, the rule data's and the arena's ids),
# so the same inputs work on the Tribes engine (its 12 tribes, mapped through TRIBES_ENGINE_TO_GAME_TRIBE), on
# polybots-engine, in the arena and for the special tribes. The version gains TRIBE_INPUTS_VERSION_SUFFIX (after
# the unit-status suffix). Last, the climate seen: for each tribe, 1 if we have explored a tile whose climate (the
# tribe whose land it is, polybots-engine's per-tile "climate") is that tribe's. Climate is
# visible on every explored tile in the real game, so the opponent's land can show before contact. The Tribes
# engine has no climate: zeros there. v1 and v2 (smoke tests only) lacked the contact rule / the climate.
# With the extra polybots inputs on too (POLYVISION_POLYBOTS_EXTRA), the tribe inputs follow their scalars and the
# tribe suffix follows the polybots-extra suffix, so the tribe inputs stay the last values of the observation.
TRIBE_INPUTS_ENV_VAR = "POLYVISION_TRIBE_INPUTS"
TRIBE_INPUTS_VERSION_SUFFIX = "+tribe_inputs_v3"
# The real game's tribe ids in one-hot order (polybots-engine rules-124 / the arena: 2 Ai-Mo, 3 Aquarion, 4 Bardur,
# 5 Elyrion, 6 Hoodrick, 7 Imperius, 8 Kickoo, 9 Luxidoor, 10 Oumaji, 11 Quetzali, 12 Vengir, 13 Xin-xi, 14 Yadakk,
# 15 Zebasi, 16 Polaris, 17 Cymanti).
GAME_TRIBE_IDS = tuple(range(2, 18))
GAME_TRIBE_NAMES = {2: "Ai-Mo", 3: "Aquarion", 4: "Bardur", 5: "Elyrion", 6: "Hoodrick", 7: "Imperius", 8: "Kickoo",
                    9: "Luxidoor", 10: "Oumaji", 11: "Quetzali", 12: "Vengir", 13: "Xin-xi", 14: "Yadakk",
                    15: "Zebasi", 16: "Polaris", 17: "Cymanti"}
# Tribes engine Types.TRIBE key -> game tribe id (the inverse of tools/arena_bot.TRIBE_TO_OURS; a test checks it).
TRIBES_ENGINE_TO_GAME_TRIBE = {0: 13, 1: 7, 2: 4, 3: 10, 4: 8, 5: 6, 6: 9, 7: 12, 8: 15, 9: 2, 10: 11, 11: 14}
# An observation's tribe record may carry the game id directly (tools/arena_bot.translate sets it, which covers
# polybots-engine, the arena and the special tribes the Tribes engine lacks); otherwise its "type" is mapped.
GAME_TRIBE_FIELD = "gameTribe"
# Whether we have met the opponent: the arena translation sets MET_FIELD on the opponent's record (its row is in the
# view's player table); the Tribes engine lists the met tribes in our own record's TRIBES_MET_FIELD
# (PythonEnv.setTribesMetDetail).
MET_FIELD = "met"
TRIBES_MET_FIELD = "tribesMet"
# An observation dict with this key set (the privileged critic's full-information view) shows the opponent's tribe
# and score whether or not we have met it.
REVEAL_OPPONENT_FIELD = "revealOpponentTribe"
# Explored tiles per climate, in GAME_TRIBE_IDS order (tools/arena_bot.translate), at the observation's top level.
CLIMATE_FIELD = "climateSeen"
TRIBE_INPUTS_SCORE_SCALE = 1000.0  # as our own score in the combat legacy scalars
TRIBE_INPUTS_SCALARS = tuple(f"own_tribe_{GAME_TRIBE_NAMES[t]}" for t in GAME_TRIBE_IDS) + \
    tuple(f"opponent_tribe_{GAME_TRIBE_NAMES[t]}" for t in GAME_TRIBE_IDS) + ("opponent_met", "opponent_score") + \
    tuple(f"climate_seen_{GAME_TRIBE_NAMES[t]}" for t in GAME_TRIBE_IDS)
TRIBE_INPUTS_SCALAR_DIM = len(TRIBE_INPUTS_SCALARS)  # 50
N_GAME_TRIBES = len(GAME_TRIBE_IDS)  # 16
# Offsets inside the tribe-input block (layout.tribe_scalar_start + ...).
TRIBE_OWN_OFFSET, TRIBE_OPPONENT_OFFSET, TRIBE_MET_OFFSET, TRIBE_SCORE_OFFSET, TRIBE_CLIMATE_OFFSET = 0, 16, 32, 33, 34
# Opt-in learned guess of the opponent's tribe (ppo.py --opponent-tribe-aux-coef): the network gains a 16-way head
# whose detached softmax feeds its scalar branch. Recorded as this suffix of network_arch, so every loader rebuilds
# the head and older code refuses the checkpoint.
TRIBE_GUESS_ARCH_SUFFIX = "+tribe_guess"

# Opponent slot vectors o_k read by network_arch spatial_resnet_any's opponent set encoder (CHANGELOG 183, DESIGN
# section 1). Constants only: no observation carries them yet (the N-player stage appends a block of
# OPPONENT_SLOTS x OPPONENT_SLOT_DIM scalars; until then the network derives slot 0 from the tribe inputs above).
# Field offsets inside one slot: tribe one-hot (16, zero until met), met flag, score / 1000 (zero until met), seen
# cities / 10, relation (1 = peace), seat offset from us one-hot (3: next seat, the one after, the one after that),
# alive flag, climate evidence (16, in GAME_TRIBE_IDS order). A slot is present when its seat one-hot is set.
OPPONENT_SLOTS = 3
OPP_TRIBE_OFFSET, OPP_MET_OFFSET, OPP_SCORE_OFFSET, OPP_CITIES_OFFSET, OPP_RELATION_OFFSET = 0, 16, 17, 18, 19
OPP_SEAT_OFFSET, OPP_ALIVE_OFFSET, OPP_CLIMATE_OFFSET = 20, 23, 24
OPPONENT_SLOT_DIM = 40


# Any board size (CHANGELOG 184, docs/tribes-maps/DESIGN.md section 2; opt-in POLYVISION_ANY_SIZE=1, combat on
# polybots-engine only). The env (pol_env/Tribes/py/any_size.py) pads every observation to the run's largest board P
# (planes x-major, cell x * P + y, zeros on padding), adds one mask plane after every other plane (1 on board tiles)
# and appends ANY_SIZE_SCALARS after every other scalar; each legal row gets LEGAL_INT_COLUMNS integer columns
# (type_id, src = x * H + y or -1, tgt or -1) after its features. Geometry keys (map size, observation_dim, catalog)
# are then exempt from checkpoint compatibility (the network is size-free) and the sidecar lists supported_sizes.
ANY_SIZE_ENV_VAR = "POLYVISION_ANY_SIZE"
ANY_SIZE_VERSION_SUFFIX = "+any_size_v1"
ANY_SIZE_SIZES_ENV_VAR = "POLYVISION_POLYBOTS_SIZES"
ANY_SIZE_SCALE = 30.0           # W / 30, H / 30, turn / 30
ANY_SIZE_AREA_SCALE = 900.0     # area / 900
ANY_SIZE_MAX_SEATS = 4.0        # n_seats / 4
ANY_SIZE_TURN_LOG_HORIZON = 60  # log1p(turn) / log(61)
ANY_SIZE_MAP_PRESETS = 6        # one-hot of the engine's map preset 1..6
ANY_SIZE_SCALARS = (("board_width", "board_height", "board_area", "n_seats")
                    + tuple(f"map_preset_{i}" for i in range(1, ANY_SIZE_MAP_PRESETS + 1))
                    + ("turn_linear", "turn_log",
                       # size-normalised copies of the scalars that saturate on big boards (cities / 6, score / 1000,
                       # kills / 10, the legacy ones are kept): the same scales times area / 121
                       "cities_per_area", "score_per_area", "kills_per_area"))
ANY_SIZE_SCALAR_DIM = len(ANY_SIZE_SCALARS)  # 15
ANY_SIZE_N_SEATS_OFFSET = ANY_SIZE_SCALARS.index("n_seats")
ANY_SIZE_LEGAL_INT_COLUMNS = ("legal_type_id", "legal_src_tile", "legal_tgt_tile")
ANY_SIZE_GEOMETRY_KEYS = ("map_width", "map_height", "observation_dim", "action_space_n", "global_action_space_n",
                          "action_catalog_fingerprint", "action_offset_table_hash")


def resolve_any_size(environ: Mapping[str, str] | None = None) -> bool:
    """Whether POLYVISION_ANY_SIZE=1 is set (combat only: asking for it outside combat is an error)."""
    environ = os.environ if environ is None else environ
    raw = str(environ.get(ANY_SIZE_ENV_VAR, "") or "").strip().lower()
    if raw in ("", "0", "false"):
        return False
    if raw not in ("1", "true"):
        raise ValueError(f"{ANY_SIZE_ENV_VAR}={raw!r}: expected 0 or 1")
    combat = str(environ.get("POLYVISION_COMBAT_MODE", "")).strip() == "1" or \
        str(environ.get("POLYVISION_PHASE", "")).strip() == "2"
    if not combat:
        raise ValueError(f"{ANY_SIZE_ENV_VAR}=1 is combat-only (set POLYVISION_COMBAT_MODE=1 / POLYVISION_PHASE=2)")
    return True


def any_size_of_version(environment_version) -> bool:
    return ANY_SIZE_VERSION_SUFFIX in str(environment_version or "")


# The full game (CHANGELOG 185, docs/tribes-maps/DESIGN.md section 3; opt-in POLYVISION_FULL_GAME=1, combat on
# polybots-engine with POLYVISION_ANY_SIZE=1 and the 2.15 rules). Everything the real game has that the econ line
# could not see or do, carried by the game's own raw ids (no names are read from or invented for rule data):
# - observation: FULL_GAME_PLANES after every other plane (before the any-size mask plane) and FULL_GAME_SCALARS after
#   the tribe inputs (before the any-size scalars), computed by tools/arena_bot.translate into the obs dict
#   (FULL_GAME_OBS_KEY) and inserted by pol_env/Tribes/py/full_game.py; the econ line's own planes are unchanged;
# - city overflow: our cities beyond MAX_OWNED_CITIES stay hidden from the city slots and territory planes as before,
#   but their actions stay legal and their territory / home units are drawn on two overflow planes;
# - actions: FULL_GAME_FAMILIES appended after the extra families, each keyed by raw game id, plus moves mapped onto
#   families that exist already (Build 10 / 14 -> CLEAR_FOREST / GROW_FOREST, an engine-checked terrain change;
#   PeaceTreaty / PeaceRequestResponse / EstablishEmbassy -> OFFER_PEACE / ACCEPT_PEACE / BUILD_EMBASSY per seat
#   offset; BreakPeace per the move's opponent seat); monuments and DIPLOMACY research are always translated;
#   Resign and EndMatch stay excluded;
# - the Fishing research mask is off (polybots maps are never "Drylands" to the wrapper; CHANGELOG 185).
FULL_GAME_ENV_VAR = "POLYVISION_FULL_GAME"
FULL_GAME_VERSION_SUFFIX = "+full_game_v1"
FULL_GAME_OBS_KEY = "fullGame"
FULL_GAME_MAX_ID = 64  # raw game ids 1 .. 63 are carried; anything else is noted and left out
# The raw ids that already have a family (tools/arena_bot tables; tools/tests/test_full_game.py checks them).
FULL_GAME_TRAINABLE_UNIT_IDS = (2, 3, 4, 5, 8, 9, 10, 11, 38)  # TRAIN/<name> in the 2.15 catalog
FULL_GAME_MAPPED_UNIT_IDS = (2, 3, 4, 5, 8, 9, 10, 11, 12, 37, 38)  # arena_bot.UNIT_TO_OURS (drawn in the unit planes)
FULL_GAME_MAPPED_TECH_IDS = tuple(range(1, 11)) + tuple(range(12, 25)) + (38,)  # arena_bot.TECH_TO_OURS
# Build options with a family already: road 3, harvests 7 / 9 / 15, burn forest 11, clear / grow forest 10 / 14, the
# buildings (arena_bot.IMPROVEMENT_TO_BUILDING) and the monuments 23-29 (arena_bot.MONUMENT_TO_BUILDING).
FULL_GAME_MAPPED_BUILD_IDS = (3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
                              29, 50)
FULL_GAME_CLEAR_FOREST_BUILD, FULL_GAME_GROW_FOREST_BUILD = 10, 14
GAME_TRAIN_IDS = tuple(i for i in range(1, FULL_GAME_MAX_ID) if i not in FULL_GAME_TRAINABLE_UNIT_IDS)
GAME_BUILD_IDS = tuple(i for i in range(4, FULL_GAME_MAX_ID) if i not in FULL_GAME_MAPPED_BUILD_IDS)
GAME_RESEARCH_IDS = tuple(i for i in range(1, FULL_GAME_MAX_ID) if i not in FULL_GAME_MAPPED_TECH_IDS)
UPGRADE_IDS = tuple(range(39, 47))   # the naval units (the engine offers 41, 42, 44)
TILE_EFFECT_OPTIONS = tuple(range(8))  # ClearTileEffect options (the engine offers 1 flood, 4 algae)
# family -> (kind, variant ids or None). Kinds: "tile" (one id per tile and variant: the unit's or the target's tile),
# "none" (one id per variant), "tribe" (one id per seat offset < DIPLOMACY_MAX_TRIBES). Appended to the catalog in
# this order, after every other block.
FULL_GAME_FAMILIES = {
    "GAME_TRAIN": ("tile", GAME_TRAIN_IDS),
    "GAME_BUILD": ("tile", GAME_BUILD_IDS),
    "GAME_RESEARCH": ("none", GAME_RESEARCH_IDS),
    "UPGRADE": ("tile", UPGRADE_IDS),
    "DISEMBARK": ("tile", None),
    "FREEZE_AREA": ("tile", None),
    "BREAK_ICE": ("tile", None),
    "EXPLODE": ("tile", None),
    "BOOST": ("tile", None),
    "DECOMPOSE": ("tile", None),
    "SWARM": ("tile", None),
    "CLEAR_TILE_EFFECT": ("tile", TILE_EFFECT_OPTIONS),
    "DECLINE_PEACE": ("tribe", None),
}
# engine move kind -> full-game family, for the kinds that are one family each (a tile from the move's source, else
# its target)
FULL_GAME_KIND_FAMILIES = {"Disembark": "DISEMBARK", "FreezeArea": "FREEZE_AREA", "BreakIce": "BREAK_ICE",
                           "Explode": "EXPLODE", "Boost": "BOOST", "Decompose": "DECOMPOSE", "Swarm": "SWARM"}
# The 2.15 Diplomacy families the full game makes legal, and the extra families it needs (the econ line's).
FULL_GAME_REQUIRED_EXTRA_ACTIONS = ("BUILD_ROAD", "DISBAND", "BURN_FOREST", "DESTROY", "MAKE_VETERAN", "HEAL_OTHERS",
                                    "CONVERT")


def full_game_variant_label(family: str, variant) -> str:
    """The action-type row name of one variant: GAME_TRAIN/U20, GAME_BUILD/B51, GAME_RESEARCH/T26, UPGRADE/U41,
    CLEAR_TILE_EFFECT/E1, DECLINE_PEACE/T1 (raw ids, no names)."""
    prefix = {"GAME_TRAIN": "U", "UPGRADE": "U", "GAME_BUILD": "B", "GAME_RESEARCH": "T", "CLEAR_TILE_EFFECT": "E",
              "DECLINE_PEACE": "T"}[family]
    return f"{prefix}{int(variant)}"


def full_game_block_size(family: str, n_tiles: int) -> int:
    kind, variants = FULL_GAME_FAMILIES[family]
    per = int(n_tiles) if kind == "tile" else 1
    if kind == "tribe":
        return DIPLOMACY_MAX_TRIBES
    return per * (len(variants) if variants is not None else 1)


# Observation planes (one per name, x-major like every plane). Unit planes are +1 own, -1 enemy (explored tiles);
# the others 0/1 unless noted.
FULL_GAME_UNIT_IDS = (1, 13, 15) + tuple(range(17, 37)) + tuple(range(39, 63))  # unit kinds without a unit channel
FULL_GAME_IMPROVEMENT_IDS = (30, 32, 33, 34, 35, 37, 38, 39, 41, 46, 47, 48, 49, 51, 52, 53)  # standing, unmapped
FULL_GAME_TERRAIN_IDS = (6, 7, 8)        # ice, wetland, mangrove
FULL_GAME_RESOURCE_IDS = (7, 8, 9)       # resources without a counterpart
FULL_GAME_PASSENGER_IDS = FULL_GAME_MAPPED_UNIT_IDS  # an embarked unit's passenger kind (others: the "other" plane)
FULL_GAME_EFFECT_BITS = 8
FULL_GAME_PLANES = (tuple(f"fg_unit_{u}" for u in FULL_GAME_UNIT_IDS) + ("fg_unit_other",)
                    + tuple(f"fg_terrain_{t}" for t in FULL_GAME_TERRAIN_IDS)
                    + tuple(f"fg_climate_{t}" for t in GAME_TRIBE_IDS)
                    + tuple(f"fg_resource_{r}" for r in FULL_GAME_RESOURCE_IDS)
                    + tuple(f"fg_improvement_{i}" for i in FULL_GAME_IMPROVEMENT_IDS) + ("fg_improvement_other",)
                    + tuple(f"fg_tile_effect_bit{b}" for b in range(FULL_GAME_EFFECT_BITS))
                    + tuple(f"fg_unit_effect_bit{b}" for b in range(FULL_GAME_EFFECT_BITS))
                    + ("fg_embarked",)
                    + tuple(f"fg_passenger_{u}" for u in FULL_GAME_PASSENGER_IDS) + ("fg_passenger_other",)
                    + ("fg_overflow_city_territory", "fg_overflow_city_home"))
FULL_GAME_PLANE_DIM = len(FULL_GAME_PLANES)
# Scalars: our cities beyond the slots / 10, all our cities / 20, the researched techs without a tech slot (in
# GAME_RESEARCH_IDS order), and per seat offset 1..3: met, at peace.
FULL_GAME_SEAT_OFFSETS = 3
FULL_GAME_SCALARS = (("fg_overflow_cities", "fg_own_cities")
                     + tuple(f"fg_tech_{t}" for t in GAME_RESEARCH_IDS)
                     + tuple(f"fg_seat{k}_{f}" for k in range(1, FULL_GAME_SEAT_OFFSETS + 1) for f in ("met", "peace")))
FULL_GAME_SCALAR_DIM = len(FULL_GAME_SCALARS)


def resolve_full_game(environ: Mapping[str, str] | None = None) -> bool:
    """Whether POLYVISION_FULL_GAME=1 is set. It needs combat on polybots-engine and POLYVISION_ANY_SIZE=1 (the full
    game's actions reach the network through the integer legal columns of spatial_resnet_any); otherwise an error."""
    environ = os.environ if environ is None else environ
    raw = str(environ.get(FULL_GAME_ENV_VAR, "") or "").strip().lower()
    if raw in ("", "0", "false"):
        return False
    if raw not in ("1", "true"):
        raise ValueError(f"{FULL_GAME_ENV_VAR}={raw!r}: expected 0 or 1")
    combat = str(environ.get("POLYVISION_COMBAT_MODE", "")).strip() == "1" or \
        str(environ.get("POLYVISION_PHASE", "")).strip() == "2"
    if not combat:
        raise ValueError(f"{FULL_GAME_ENV_VAR}=1 is combat-only (set POLYVISION_COMBAT_MODE=1 / POLYVISION_PHASE=2)")
    if str(environ.get("POLYVISION_ENGINE", "polybots") or "polybots").strip().lower() != "polybots":
        raise ValueError(f"{FULL_GAME_ENV_VAR}=1 needs POLYVISION_ENGINE=polybots (the Tribes engine is unchanged)")
    if not resolve_any_size(environ):
        raise ValueError(f"{FULL_GAME_ENV_VAR}=1 needs {ANY_SIZE_ENV_VAR}=1 (spatial_resnet_any reads each legal "
                         "action's type and tiles from the integer legal columns)")
    return True


def full_game_of_version(environment_version) -> bool:
    return FULL_GAME_VERSION_SUFFIX in str(environment_version or "")


def full_game_version(version: str) -> str:
    """An environment version with FULL_GAME_VERSION_SUFFIX, before the wrapper-rules-off part or "+rules_"."""
    v = str(version)
    if FULL_GAME_VERSION_SUFFIX in v:
        return v
    cut = [i for i in (v.find(COMBAT_RULES_OFF_PREFIX), v.find("+rules_")) if i >= 0]
    i = min(cut) if cut else len(v)
    return v[:i] + FULL_GAME_VERSION_SUFFIX + v[i:]


# N players (CHANGELOG 186, docs/tribes-maps/DESIGN.md section 4; opt-in POLYVISION_N_PLAYERS=1, combat on
# polybots-engine with POLYVISION_ANY_SIZE=1). Games of 2, 3 or 4 seats (POLYVISION_POLYBOTS_SEATS="2,3:2,4"), one
# opponent policy per non-learner seat, a placement reward, and per-opponent inputs:
# - observation: N_PLAYERS_PLANES after every other plane (after the full game's, before the any-size mask plane):
#   per opponent slot k (the seat k places after ours in turn order) its units and its territory on explored tiles;
#   OPPONENT_SLOTS x OPPONENT_SLOT_DIM opponent slot scalars (layout `opponent_slot_scalar_*`, read by
#   spatial_resnet_any's opponent set encoder) after the full game's scalars, before the any-size scalars. Computed
#   by tools/arena_bot.translate into obs[N_PLAYERS_OBS_KEY] and inserted by pol_env/Tribes/py/n_players.py.
# - the econ line's aggregate enemy planes are unchanged (every other seat stays "enemy", tribe 1).
N_PLAYERS_ENV_VAR = "POLYVISION_N_PLAYERS"
N_PLAYERS_VERSION_SUFFIX = "+n_players_v1"
N_PLAYERS_OBS_KEY = "nPlayers"
N_PLAYERS_SEATS_ENV_VAR = "POLYVISION_POLYBOTS_SEATS"
N_PLAYERS_SEAT_TRIBES_ENV_VAR = "POLYVISION_POLYBOTS_SEAT_TRIBES"
N_PLAYERS_MAX_SEATS = 4
N_PLAYERS_PLANES = tuple(f"np_opp{k}_{f}" for k in range(1, OPPONENT_SLOTS + 1) for f in ("units", "territory"))
N_PLAYERS_PLANE_DIM = len(N_PLAYERS_PLANES)  # 6
N_PLAYERS_SCALAR_DIM = OPPONENT_SLOTS * OPPONENT_SLOT_DIM  # 120
OPP_CITIES_SCALE = 10.0


def resolve_n_players(environ: Mapping[str, str] | None = None) -> bool:
    """Whether POLYVISION_N_PLAYERS=1 is set. It needs combat on polybots-engine and POLYVISION_ANY_SIZE=1 (the
    seat count reaches the network through the any-size n_seats scalar); otherwise an error."""
    environ = os.environ if environ is None else environ
    raw = str(environ.get(N_PLAYERS_ENV_VAR, "") or "").strip().lower()
    if raw in ("", "0", "false"):
        return False
    if raw not in ("1", "true"):
        raise ValueError(f"{N_PLAYERS_ENV_VAR}={raw!r}: expected 0 or 1")
    combat = str(environ.get("POLYVISION_COMBAT_MODE", "")).strip() == "1" or \
        str(environ.get("POLYVISION_PHASE", "")).strip() == "2"
    if not combat:
        raise ValueError(f"{N_PLAYERS_ENV_VAR}=1 is combat-only (set POLYVISION_COMBAT_MODE=1 / POLYVISION_PHASE=2)")
    if str(environ.get("POLYVISION_ENGINE", "polybots") or "polybots").strip().lower() != "polybots":
        raise ValueError(f"{N_PLAYERS_ENV_VAR}=1 needs POLYVISION_ENGINE=polybots (the Tribes engine is unchanged)")
    if not resolve_any_size(environ):
        raise ValueError(f"{N_PLAYERS_ENV_VAR}=1 needs {ANY_SIZE_ENV_VAR}=1 (the seat count is the any-size n_seats "
                         "scalar; spatial_resnet_any reads the opponent slots)")
    return True


# All opponents on the training side (nplayers; opt-in POLYVISION_ALL_OPPONENT_VIEWS=1, needs POLYVISION_N_PLAYERS=1).
# The engine's other_views gives the view of the next seat after the mover only, so with three or four seats the
# privileged critic's merged view and the reward's per-side state described one opponent. With this flag:
# - every further opponent's own view is merged into the privileged view as well (polybots_env.merge_views), and the
#   privileged observation's opponent slots show every seat's tribe (the opponent-tribe guess's labels for slots 1-2);
# - the reward's enemy side is every opponent: units, cities and territory of all of them, kills summed, the best
#   opponent score (polybots_env._combat_states);
# - a further seat's view is live when the engine can give any seat's view (Batch.seat_views, docs/tribes-maps/
#   engine-seat-views.md; not in polybots-engine 0.2.0), else the seat's own view from its last decision, patched
#   with the learner's own view on every tile the learner has explored (where the learner's view is current).
# The actor's observation is unchanged (nothing here reaches it); the privileged critic's version gains the suffix,
# so a critic trained on one-opponent views is not silently resumed on all-opponent views.
ALL_OPPONENT_VIEWS_ENV_VAR = "POLYVISION_ALL_OPPONENT_VIEWS"
ALL_OPPONENT_VIEWS_CRITIC_SUFFIX = "+all_opp_views_v1"


def resolve_all_opponent_views(environ: Mapping[str, str] | None = None) -> bool:
    """Whether POLYVISION_ALL_OPPONENT_VIEWS=1 is set; it needs POLYVISION_N_PLAYERS=1 (otherwise an error)."""
    environ = os.environ if environ is None else environ
    raw = str(environ.get(ALL_OPPONENT_VIEWS_ENV_VAR, "") or "").strip().lower()
    if raw in ("", "0", "false"):
        return False
    if raw not in ("1", "true"):
        raise ValueError(f"{ALL_OPPONENT_VIEWS_ENV_VAR}={raw!r}: expected 0 or 1")
    if not resolve_n_players(environ):
        raise ValueError(f"{ALL_OPPONENT_VIEWS_ENV_VAR}=1 needs {N_PLAYERS_ENV_VAR}=1 (it concerns games of more "
                         "than two seats)")
    return True


def n_players_of_version(environment_version) -> bool:
    return N_PLAYERS_VERSION_SUFFIX in str(environment_version or "")


def n_players_version(version: str) -> str:
    """An environment version with N_PLAYERS_VERSION_SUFFIX, before the wrapper-rules-off part or "+rules_"."""
    v = str(version)
    if N_PLAYERS_VERSION_SUFFIX in v:
        return v
    cut = [i for i in (v.find(COMBAT_RULES_OFF_PREFIX), v.find("+rules_")) if i >= 0]
    i = min(cut) if cut else len(v)
    return v[:i] + N_PLAYERS_VERSION_SUFFIX + v[i:]


# Map-scaled environment settings (docs/tribes-maps/changelog/mapsenv.md; pol_env/Tribes/py/map_scaling.py). Each is
# opt-in, combat on polybots-engine with POLYVISION_ANY_SIZE=1 only, and off by default; with all of them off nothing
# changes. Those that change what a checkpoint sees or does fold a suffix into the environment version (before the
# wrapper-rules-off part or "+rules_"), so a checkpoint trained without them is rejected rather than mis-evaluated.
# - POLYVISION_SCALE_EPISODE_CAPS=1 (+episode_caps_v1): the episode caps (POLYVISION_POLYBOTS_MAX_DECISIONS learner
#   decisions, POLYVISION_POLYBOTS_ACTION_LIMIT engine actions) are the 11x11 / 2-seat / horizon values and scale
#   with board area (never below them), the engine action limit also with the game's seat count, both with the game
#   length (POLYVISION_GAME_TURNS) over the horizon.
# - POLYVISION_AREA_SHAPING=1 or an exponent a in (0, 2] (reward only, no version suffix): the count-based potential
#   weights (MAP_SCALED_SHAPING_TERMS) are multiplied by (121 / (W * H)) ** a.
# - POLYVISION_UNCAPPED_CITIES=1 (+uncapped_cities_v1): outside the full game too, our cities beyond MAX_OWNED_CITIES
#   keep their actions (as POLYVISION_FULL_GAME=1 does) and the any-size cities_per_area scalar counts all of them.
# - POLYVISION_GAME_TURNS=N | side | "11:20,16:30" (+game_turns_v1): the game length in learner turns, decoupled from
#   the observation and reward horizon POLYVISION_MAX_TURNS (which stays in the version string and keeps scaling the
#   turn scalars and early_win): a fixed N, "side" = max(horizon, round(horizon * side / 11)), or a per-size table.
# - POLYVISION_RELATIVE_FEATURES=1 (+relative_features_v1, legal feature version +relative_features_v1): every legal
#   row gains RELATIVE_FEATURE_NAMES (Chebyshev distances of its source / target tile to our capital and to the
#   nearest seen enemy city, over side - 1), after the wrapper's features and before the any-size integer columns.
SCALE_EPISODE_CAPS_ENV_VAR = "POLYVISION_SCALE_EPISODE_CAPS"
EPISODE_CAPS_VERSION_SUFFIX = "+episode_caps_v1"
AREA_SHAPING_ENV_VAR = "POLYVISION_AREA_SHAPING"
UNCAPPED_CITIES_ENV_VAR = "POLYVISION_UNCAPPED_CITIES"
UNCAPPED_CITIES_VERSION_SUFFIX = "+uncapped_cities_v1"
UNCAPPED_CITIES_TOTAL_FIELD = "ownCitiesTotal"  # obs["tribes"]["0"][...]: all our cities, before the slot cap
GAME_TURNS_ENV_VAR = "POLYVISION_GAME_TURNS"
GAME_TURNS_VERSION_SUFFIX = "+game_turns_v1"
GAME_TURNS_MAX = 200  # engine_fast's own round cap (Batch max_turns)
RELATIVE_FEATURES_ENV_VAR = "POLYVISION_RELATIVE_FEATURES"
RELATIVE_FEATURES_VERSION_SUFFIX = "+relative_features_v1"
RELATIVE_FEATURE_NAMES = ("rel_has_tile", "rel_has_capital", "rel_has_enemy_city", "rel_src_capital_dist",
                          "rel_tgt_capital_dist", "rel_src_enemy_city_dist", "rel_tgt_enemy_city_dist")
RELATIVE_FEATURE_DIM = len(RELATIVE_FEATURE_NAMES)  # 7
# Potential terms that count things over the whole board (so their typical size grows with the board), the ones
# POLYVISION_AREA_SHAPING scales: cities, score, kills, units, unit value, giants, territory tiles, roads, riders, the
# per-unit capital proximity and zone of control tiles. Events and unit_types (bounded by the unit kinds) are not.
MAP_SCALED_SHAPING_TERMS = ("city", "score_per_1000", "kill", "unit", "unit_value", "giant", "tile", "road", "rider",
                            "capital_proximity", "capital_proximity_late", "zone_of_control")


def _map_flag(environ, name: str) -> str:
    """The raw value of a map-scaled setting ("" when off), checked to be on an any-size combat run."""
    environ = os.environ if environ is None else environ
    raw = str(environ.get(name, "") or "").strip().lower()
    if raw in ("", "0", "false", "off"):
        return ""
    if not resolve_any_size(environ):
        raise ValueError(f"{name}={raw!r} needs {ANY_SIZE_ENV_VAR}=1 (combat on polybots-engine)")
    if str(environ.get("POLYVISION_ENGINE", "polybots") or "polybots").strip().lower() != "polybots":
        raise ValueError(f"{name}=1 needs POLYVISION_ENGINE=polybots")
    return raw


def _bool_flag(environ, name: str) -> bool:
    raw = _map_flag(environ, name)
    if raw and raw not in ("1", "true", "on"):
        raise ValueError(f"{name}={raw!r}: expected 0 or 1")
    return bool(raw)


def resolve_scale_episode_caps(environ: Mapping[str, str] | None = None) -> bool:
    return _bool_flag(environ, SCALE_EPISODE_CAPS_ENV_VAR)


def resolve_uncapped_cities(environ: Mapping[str, str] | None = None) -> bool:
    return _bool_flag(environ, UNCAPPED_CITIES_ENV_VAR)


def resolve_relative_features(environ: Mapping[str, str] | None = None) -> bool:
    return _bool_flag(environ, RELATIVE_FEATURES_ENV_VAR)


def resolve_area_shaping(environ: Mapping[str, str] | None = None) -> float:
    """The exponent a of POLYVISION_AREA_SHAPING (0.0 when off; "1" / "true" -> 1.0)."""
    raw = _map_flag(environ, AREA_SHAPING_ENV_VAR)
    if not raw:
        return 0.0
    a = 1.0 if raw in ("true", "on") else float(raw)
    if not (0.0 < a <= 2.0):
        raise ValueError(f"{AREA_SHAPING_ENV_VAR}={raw!r}: the exponent must be in (0, 2]")
    return a


def resolve_game_turns(environ: Mapping[str, str] | None = None) -> str:
    """The raw POLYVISION_GAME_TURNS setting ("" when off; parsed by map_scaling.game_turns_for)."""
    return _map_flag(environ, GAME_TURNS_ENV_VAR)


def with_version_suffix(version: str, suffix: str) -> str:
    """`version` with `suffix`, before the wrapper-rules-off part or "+rules_" (idempotent)."""
    v = str(version)
    if suffix in v:
        return v
    cut = [i for i in (v.find(COMBAT_RULES_OFF_PREFIX), v.find("+rules_")) if i >= 0]
    i = min(cut) if cut else len(v)
    return v[:i] + suffix + v[i:]


def resolve_tribe_inputs(environ: Mapping[str, str] | None = None) -> bool:
    """Whether the combat tribe one-hots are on. Combat-only: asking for them outside combat is an error."""
    environ = os.environ if environ is None else environ
    raw = str(environ.get(TRIBE_INPUTS_ENV_VAR, "") or "").strip()
    if raw in ("", "0"):
        return False
    if raw != "1":
        raise ValueError(f"{TRIBE_INPUTS_ENV_VAR}={raw!r}: expected 0 or 1")
    combat = str(environ.get("POLYVISION_COMBAT_MODE", "")).strip() == "1" or \
        str(environ.get("POLYVISION_PHASE", "")).strip() == "2"
    if not combat:
        raise ValueError(f"{TRIBE_INPUTS_ENV_VAR}=1 is combat-only (set POLYVISION_COMBAT_MODE=1 / POLYVISION_PHASE=2)")
    return True


def versioned_for_tribe_inputs(environment_version: str, tribe_inputs: bool) -> str:
    return f"{environment_version}{TRIBE_INPUTS_VERSION_SUFFIX}" if tribe_inputs else str(environment_version)


def tribe_inputs_of_version(environment_version) -> bool:
    return TRIBE_INPUTS_VERSION_SUFFIX in str(environment_version or "")


def game_tribe_of(tribe_record) -> int | None:
    """The game tribe id (2..17) of one observation tribe record, or None if it has none we know."""
    if not isinstance(tribe_record, Mapping):
        return None
    gid = tribe_record.get(GAME_TRIBE_FIELD)
    if gid is not None:
        gid = int(gid)
        return gid if gid in GAME_TRIBE_IDS else None
    key = tribe_record.get("type")
    return None if key is None else TRIBES_ENGINE_TO_GAME_TRIBE.get(int(key))


def tribe_one_hot(game_tribe) -> list:
    """16 values: 1 at the game tribe's position, all zero for an unknown tribe."""
    out = [0.0] * len(GAME_TRIBE_IDS)
    if game_tribe is not None and int(game_tribe) in GAME_TRIBE_IDS:
        out[GAME_TRIBE_IDS.index(int(game_tribe))] = 1.0
    return out
# Extra polybots inputs (opt-in, POLYVISION_POLYBOTS_EXTRA=1, combat on POLYVISION_ENGINE=polybots only; CHANGELOG
# 117): per-tile planes after the unit-status block, scalars at the very end, and legal-action features after the
# unit-status ones, computed from the mover's own view by pol_env/Tribes/py/polybots_extra (its GROUPS and name
# tuples are the layout). The version gains POLYBOTS_EXTRA_VERSION_SUFFIX, the features ..._FEATURE_VERSION_SUFFIX.
POLYBOTS_EXTRA_ENV_VAR = "POLYVISION_POLYBOTS_EXTRA"
POLYBOTS_EXTRA_VERSION_SUFFIX = "+polybots_extra_v1"
POLYBOTS_EXTRA_FEATURE_VERSION_SUFFIX = "+polybots_extra_features_v1"


def resolve_polybots_extra(environ: Mapping[str, str] | None = None) -> bool:
    import os

    environ = os.environ if environ is None else environ
    raw = str(environ.get(POLYBOTS_EXTRA_ENV_VAR, "") or "").strip()
    if raw in ("", "0"):
        return False
    if raw != "1":
        raise ValueError(f"{POLYBOTS_EXTRA_ENV_VAR}={raw!r}: expected 0 or 1")
    # Refused on an explicit other engine (the Tribes env never gives these inputs). Unset is allowed: the
    # polybots tools (evaluate_polybots, start_tribes_wrapper) start the encoder's wrapper without the variable.
    if str(environ.get("POLYVISION_ENGINE", "polybots") or "polybots").strip().lower() != "polybots":
        raise ValueError(f"{POLYBOTS_EXTRA_ENV_VAR}=1 needs POLYVISION_ENGINE=polybots (its inputs come from that engine)")
    return True


def versioned_for_polybots_extra(environment_version: str, extra: bool) -> str:
    return f"{environment_version}{POLYBOTS_EXTRA_VERSION_SUFFIX}" if extra else str(environment_version)


def polybots_extra_of_version(environment_version) -> bool:
    return POLYBOTS_EXTRA_VERSION_SUFFIX in str(environment_version or "")


# Monuments on polybots-engine (opt-in, POLYVISION_POLYBOTS_MONUMENTS=1, combat on POLYVISION_ENGINE=polybots only;
# CHANGELOG 123). Without it tools/arena_bot.translate leaves the game's monument Build moves (improvements 23-29) out
# of the legal actions and the building channels. With it they become BUILD actions on catalog ids that already exist
# (ALTAR_OF_PEACE .. TOWER_OF_WISDOM, arena_bot.MONUMENT_TO_BUILDING) and show in the building channels. Neither the
# catalog nor the observation size changes, only what is legal and seen, so the version gains MONUMENTS_VERSION_SUFFIX
# (polybots_env puts it right after the engine marker): a checkpoint without it is never offered monuments silently.
MONUMENTS_ENV_VAR = "POLYVISION_POLYBOTS_MONUMENTS"
MONUMENTS_VERSION_SUFFIX = "+monuments_v1"


def resolve_monuments(environ: Mapping[str, str] | None = None) -> bool:
    environ = os.environ if environ is None else environ
    raw = str(environ.get(MONUMENTS_ENV_VAR, "") or "").strip()
    if raw in ("", "0"):
        return False
    if raw != "1":
        raise ValueError(f"{MONUMENTS_ENV_VAR}={raw!r}: expected 0 or 1")
    if str(environ.get("POLYVISION_ENGINE", "polybots") or "polybots").strip().lower() != "polybots":
        raise ValueError(f"{MONUMENTS_ENV_VAR}=1 needs POLYVISION_ENGINE=polybots (the Tribes engine is unchanged)")
    return True


def monuments_of_version(environment_version) -> bool:
    return MONUMENTS_VERSION_SUFFIX in str(environment_version or "")


# DIPLOMACY research on polybots-engine (opt-in, POLYVISION_POLYBOTS_DIPLOMACY_TECH=1, combat on
# POLYVISION_ENGINE=polybots only; CHANGELOG 157). Without it tools/arena_bot.translate leaves the game's Research move
# for Diplomacy (tech 38) out of the legal actions, so the learner can never train cloaks (Train 38 is mapped but
# locked behind it). With it the move becomes RESEARCH_TECH DIPLOMACY, a catalog id that already exists. The
# catalog and observation are unchanged, only what is legal, so the version gains DIPLOMACY_TECH_VERSION_SUFFIX
# (polybots_env puts it after the engine marker and any monuments suffix).
DIPLOMACY_TECH_ENV_VAR = "POLYVISION_POLYBOTS_DIPLOMACY_TECH"
DIPLOMACY_TECH_VERSION_SUFFIX = "+diplomacy_tech_v1"


def resolve_diplomacy_tech(environ: Mapping[str, str] | None = None) -> bool:
    environ = os.environ if environ is None else environ
    raw = str(environ.get(DIPLOMACY_TECH_ENV_VAR, "") or "").strip()
    if raw in ("", "0"):
        return False
    if raw != "1":
        raise ValueError(f"{DIPLOMACY_TECH_ENV_VAR}={raw!r}: expected 0 or 1")
    if str(environ.get("POLYVISION_ENGINE", "polybots") or "polybots").strip().lower() != "polybots":
        raise ValueError(f"{DIPLOMACY_TECH_ENV_VAR}=1 needs POLYVISION_ENGINE=polybots (the Tribes engine is unchanged)")
    return True


def diplomacy_tech_of_version(environment_version) -> bool:
    return DIPLOMACY_TECH_VERSION_SUFFIX in str(environment_version or "")


_POLYBOTS_EXTRA_SIZES: tuple = ()


def polybots_extra_sizes() -> tuple:
    """(planes, scalars, legal features) of the extra polybots inputs (read once per process)."""
    global _POLYBOTS_EXTRA_SIZES
    if not _POLYBOTS_EXTRA_SIZES:
        from pol_env.Tribes.py import polybots_extra

        _POLYBOTS_EXTRA_SIZES = (len(polybots_extra.plane_names()), len(polybots_extra.scalar_names()),
                                 len(polybots_extra.legal_names()))
    return _POLYBOTS_EXTRA_SIZES


# Optional wrapper rules (combat only). The wrapper hard-codes some rules on the learner's choices; each can be
# switched off with POLYVISION_COMBAT_RULES_OFF (comma-separated names, or "all"). Switching any off changes what a
# checkpoint may do, so the environment version gains "+wrapper_rules_off_<names>" (sorted). Observations are unchanged.
COMBAT_RULES_OFF_ENV_VAR = "POLYVISION_COMBAT_RULES_OFF"
COMBAT_OPTIONAL_RULES = {
    # With fewer than 2 cities, a unit standing on a capturable village is frozen (no move, no capture) and the
    # wrapper captures it when the turn ends.
    "village_capture_freeze": "units on a capturable village are frozen and auto-capture at END_TURN (<2 cities)",
    # With fewer than 2 cities and no capture available: if some unit can move onto a visible village, only such
    # moves are legal (no attack, spawn, research or END_TURN).
    "village_forced_moves": "only moves onto a visible village are legal when one exists (<2 cities)",
    # Otherwise, with villages visible: only moves of the unit closest to one that get closer are legal.
    "village_progress_moves": "only the closest unit's moves towards visible villages are legal (<2 cities)",
    # Phase 1 opening relic: on turns 1-2, unit id 2 may not step back to its previous tile.
    "unit2_backtrack": "unit 2 may not move back to its previous tile on turns 1-2",
    # LEVEL_UP to CITY_WALL is never offered.
    "city_wall_mask": "the CITY_WALL level-up choice is masked",
    # RESEARCH FISHING is masked on Drylands.
    "fishing_mask": "researching Fishing is masked on Drylands",
}
COMBAT_RULES_OFF_PREFIX = "+wrapper_rules_off_"  # not "+rules_...": that is the game-rules suffix


def resolve_combat_rules_off(environ: Mapping[str, str] | None = None) -> frozenset:
    """The optional wrapper rules switched off. Combat-only: switching rules off in Phase 1 is an error."""
    environ = os.environ if environ is None else environ
    raw = str(environ.get(COMBAT_RULES_OFF_ENV_VAR, "") or "").strip()
    if not raw or raw.lower() == "none":
        return frozenset()
    names = set(COMBAT_OPTIONAL_RULES) if raw.lower() == "all" else {n.strip() for n in raw.split(",") if n.strip()}
    unknown = sorted(names - set(COMBAT_OPTIONAL_RULES))
    if unknown:
        raise ValueError(f"{COMBAT_RULES_OFF_ENV_VAR}: unknown rule(s) {unknown}; known: {sorted(COMBAT_OPTIONAL_RULES)}")
    combat = str(environ.get("POLYVISION_COMBAT_MODE", "")).strip() == "1" or \
        str(environ.get("POLYVISION_PHASE", "")).strip() == "2"
    if not combat:
        raise ValueError(f"{COMBAT_RULES_OFF_ENV_VAR} is combat-only (Phase 1 behaviour stays unchanged)")
    return frozenset(names)


def versioned_for_rules_off(environment_version: str, rules_off) -> str:
    if not rules_off:
        return str(environment_version)
    return f"{environment_version}{COMBAT_RULES_OFF_PREFIX}{'-'.join(sorted(rules_off))}"


def rules_off_of_version(environment_version) -> frozenset:
    """The rules a checkpoint was trained with switched off (empty for every older checkpoint)."""
    v = str(environment_version or "")
    if COMBAT_RULES_OFF_PREFIX not in v:
        return frozenset()
    tail = v.split(COMBAT_RULES_OFF_PREFIX, 1)[1].split("+", 1)[0]
    return frozenset(n for n in tail.split("-") if n)


def with_rules_off(environment_version, rules_off) -> str:
    """`environment_version` with its rules-off part replaced (placed where versioned_for_rules_off puts it)."""
    v = str(environment_version or "")
    if COMBAT_RULES_OFF_PREFIX in v:
        head, tail = v.split(COMBAT_RULES_OFF_PREFIX, 1)
        rest = tail.split("+", 1)[1] if "+" in tail else ""
        v = head + ("+" + rest if rest else "")
    if not rules_off:
        return v
    # Before the rules suffix, as in the wrapper (unit status, then rules off, then rules).
    marker = "+rules_"
    i = v.find(marker)
    suffix = f"{COMBAT_RULES_OFF_PREFIX}{'-'.join(sorted(rules_off))}"
    return v[:i] + suffix + v[i:] if i >= 0 else v + suffix


# Optional extra action families (combat only): engine actions the wrapper never offers by default. Each one asked
# for with POLYVISION_COMBAT_EXTRA_ACTIONS (comma-separated names, or "all") gets a block of global ids appended
# to the catalog, after every existing block, in this order. The catalog grows, so the environment version gains
# "+extra_actions_<names>" and action_space_n grows; observations are unchanged. Kinds: "tile" (one id per tile:
# the unit's, the city action's or the road's tile), "pair" (source tile x target tile) and "tribe" (one id per
# target tribe; SEND_STARS: per target tribe and star amount 1..SEND_STARS_MAX).
COMBAT_EXTRA_ACTIONS_ENV_VAR = "POLYVISION_COMBAT_EXTRA_ACTIONS"
COMBAT_EXTRA_ACTION_FAMILIES = {
    "BUILD_ROAD": "tile",     # Roads tech; roads are rewarded but were never offered
    "DISBAND": "tile",        # Free Spirit
    "BURN_FOREST": "tile",    # Chivalry: forest -> field (city action, its target tile)
    "DESTROY": "tile",        # Construction: remove a building (city action, its target tile)
    "MAKE_VETERAN": "tile",   # a unit with 3 kills becomes a veteran: the only promotion the engine has
    "HEAL_OTHERS": "tile",    # Mind bender
    "CONVERT": "pair",        # Mind bender: source unit tile x target unit tile
    "DECLARE_WAR": "tribe",
    "SEND_STARS": "tribe_stars",
}
SEND_STARS_MAX = 14  # the engine offers 1 .. min(stars, 15) - 1
COMBAT_EXTRA_ACTIONS_PREFIX = "+extra_actions_"


def resolve_combat_extra_actions(environ: Mapping[str, str] | None = None) -> tuple:
    """The extra action families asked for, in catalog order. Combat-only."""
    environ = os.environ if environ is None else environ
    raw = str(environ.get(COMBAT_EXTRA_ACTIONS_ENV_VAR, "") or "").strip()
    if not raw or raw.lower() == "none":
        return ()
    names = set(COMBAT_EXTRA_ACTION_FAMILIES) if raw.lower() == "all" else {n.strip().upper() for n in raw.split(",") if n.strip()}
    unknown = sorted(names - set(COMBAT_EXTRA_ACTION_FAMILIES))
    if unknown:
        raise ValueError(f"{COMBAT_EXTRA_ACTIONS_ENV_VAR}: unknown action(s) {unknown}; known: {list(COMBAT_EXTRA_ACTION_FAMILIES)}")
    combat = str(environ.get("POLYVISION_COMBAT_MODE", "")).strip() == "1" or \
        str(environ.get("POLYVISION_PHASE", "")).strip() == "2"
    if not combat:
        raise ValueError(f"{COMBAT_EXTRA_ACTIONS_ENV_VAR} is combat-only (Phase 1 behaviour stays unchanged)")
    return tuple(n for n in COMBAT_EXTRA_ACTION_FAMILIES if n in names)


def versioned_for_extra_actions(environment_version: str, extra_actions) -> str:
    if not extra_actions:
        return str(environment_version)
    return f"{environment_version}{COMBAT_EXTRA_ACTIONS_PREFIX}{'-'.join(n.lower() for n in extra_actions)}"


def extra_actions_of_version(environment_version) -> tuple:
    v = str(environment_version or "")
    if COMBAT_EXTRA_ACTIONS_PREFIX not in v:
        return ()
    names = {n.upper() for n in v.split(COMBAT_EXTRA_ACTIONS_PREFIX, 1)[1].split("+", 1)[0].split("-") if n}
    return tuple(n for n in COMBAT_EXTRA_ACTION_FAMILIES if n in names)


def extra_action_block_size(family: str, n_tiles: int) -> int:
    kind = COMBAT_EXTRA_ACTION_FAMILIES[family]
    return {"tile": n_tiles, "pair": n_tiles * n_tiles, "tribe": DIPLOMACY_MAX_TRIBES,
            "tribe_stars": DIPLOMACY_MAX_TRIBES * SEND_STARS_MAX}[kind]


def with_extra_actions(environment_version, extra_actions) -> str:
    """`environment_version` with its extra-actions part replaced, where the wrapper puts it: after unit status and
    before the rules-off part and the game-rules suffix."""
    v = str(environment_version or "")
    if COMBAT_EXTRA_ACTIONS_PREFIX in v:
        head, tail = v.split(COMBAT_EXTRA_ACTIONS_PREFIX, 1)
        v = head + ("+" + tail.split("+", 1)[1] if "+" in tail else "")
    if not extra_actions:
        return v
    suffix = f"{COMBAT_EXTRA_ACTIONS_PREFIX}{'-'.join(n.lower() for n in extra_actions)}"
    cut = [i for i in (v.find(COMBAT_RULES_OFF_PREFIX), v.find("+rules_")) if i >= 0]
    i = min(cut) if cut else len(v)
    return v[:i] + suffix + v[i:]


# Privileged critic observation (opt-in, POLYVISION_PRIVILEGED_OBS=1, combat only): the env also returns the same
# observation layout built from the true, unfogged game state in info["privileged_obs"]. Training-time only (the
# PPO critic reads it; the policy never does), so it changes neither the observation nor any version string.
PRIVILEGED_OBS_ENV_VAR = "POLYVISION_PRIVILEGED_OBS"
PRIVILEGED_OBS_INFO_KEY = "privileged_obs"


def resolve_privileged_obs(environ: Mapping[str, str] | None = None) -> bool:
    """Whether the env attaches info["privileged_obs"]. Combat-only: asking for it outside combat is an error."""
    environ = os.environ if environ is None else environ
    raw = str(environ.get(PRIVILEGED_OBS_ENV_VAR, "") or "").strip()
    if raw in ("", "0"):
        return False
    if raw != "1":
        raise ValueError(f"{PRIVILEGED_OBS_ENV_VAR}={raw!r}: expected 0 or 1")
    combat = str(environ.get("POLYVISION_COMBAT_MODE", "")).strip() == "1" or \
        str(environ.get("POLYVISION_PHASE", "")).strip() == "2"
    if not combat:
        raise ValueError(f"{PRIVILEGED_OBS_ENV_VAR}=1 is combat-only (set POLYVISION_COMBAT_MODE=1 / POLYVISION_PHASE=2)")
    return True


NUM_CITY_TERRITORY_CHANNELS = MAX_OWNED_CITIES  # 9
NUM_UNIT_HOME_CITY_CHANNELS = MAX_OWNED_CITIES  # 9
LEGACY_SCALAR_DIM = 6
ECONOMY_SCALAR_DIM = 12


@dataclass(frozen=True)
class OwnedCityState:
    x: int
    y: int
    level: int
    population: int
    population_need: int
    production: int
    supported_unit_count: int
    unit_capacity: int
    is_capital: bool


def extract_owned_cities(
    obs_dict: Mapping,
    tribe_id: int,
) -> list[OwnedCityState]:
    """Extract canonical owned-city states from fog-respecting POV observation dictionary.

    Cities are deterministically sorted by spatial coordinates (x, y) ascending.
    """
    controlled_tribe_id = int(tribe_id)
    cities_map = obs_dict.get("city", {})
    if not isinstance(cities_map, dict):
        return []

    collected: list[OwnedCityState] = []
    for _key, city_data in cities_map.items():
        if not isinstance(city_data, dict):
            continue
        try:
            city_tribe_id = int(city_data.get("tribeID", -1))
        except (TypeError, ValueError):
            continue
        if city_tribe_id != controlled_tribe_id:
            continue

        try:
            x = int(city_data["x"])
            y = int(city_data["y"])
            level = int(city_data["level"])
            population = int(city_data["population"])
            population_need = int(city_data["population_need"])
            production = int(city_data["production"])
            units_list = city_data.get("units", [])
            supported_unit_count = len(units_list) if isinstance(units_list, (list, tuple)) else 0
            unit_capacity = level + 1
            is_capital = bool(city_data.get("isCapital", False))
        except (KeyError, TypeError, ValueError) as exc:
            raise ObservationContractError(f"Malformed city payload in observation: {city_data}") from exc

        collected.append(
            OwnedCityState(
                x=x,
                y=y,
                level=level,
                population=population,
                population_need=population_need,
                production=production,
                supported_unit_count=supported_unit_count,
                unit_capacity=unit_capacity,
                is_capital=is_capital,
            )
        )

    # Sort strictly by (x, y) ascending for deterministic, actor-ID-independent slot mapping
    collected.sort(key=lambda c: (c.x, c.y))
    return collected


def encode_owned_city_slots(
    owned_cities: Sequence[OwnedCityState],
    *,
    width: int,
    height: int,
    max_cities: int = MAX_OWNED_CITIES,
) -> list[float]:
    """Encode owned cities into a fixed-size normalized flat float vector of length max_cities * CITY_SLOT_FEATURE_DIM."""
    if len(owned_cities) > max_cities:
        raise ObservationContractError(
            f"Observed {len(owned_cities)} owned cities, exceeding maximum slot capacity of {max_cities}"
        )

    max_x = float(max(1, width - 1))
    max_y = float(max(1, height - 1))
    encoded: list[float] = []

    for i in range(max_cities):
        if i < len(owned_cities):
            c = owned_cities[i]
            encoded.extend(
                [
                    1.0,  # city_present
                    float(c.x) / max_x,  # city_x
                    float(c.y) / max_y,  # city_y
                    float(c.level),  # city_level
                    float(c.population),  # city_population
                    float(c.population_need),  # city_population_need
                    float(c.production),  # city_production
                    float(c.supported_unit_count),  # city_supported_unit_count
                    float(c.unit_capacity),  # city_unit_capacity
                    1.0 if c.is_capital else 0.0,  # city_is_capital
                ]
            )
        else:
            encoded.extend([0.0] * CITY_SLOT_FEATURE_DIM)

    return encoded


def decode_owned_city_slots(
    city_block: Sequence[float],
    *,
    width: int,
    height: int,
    max_cities: int = MAX_OWNED_CITIES,
) -> list[dict]:
    """Decode a fixed-size city slot tensor back into human-interpretable city dictionaries."""
    expected_dim = max_cities * CITY_SLOT_FEATURE_DIM
    if len(city_block) != expected_dim:
        raise ValueError(f"Expected city block of length {expected_dim}, got {len(city_block)}")

    max_x = float(max(1, width - 1))
    max_y = float(max(1, height - 1))
    cities: list[dict] = []

    for i in range(max_cities):
        offset = i * CITY_SLOT_FEATURE_DIM
        block = city_block
        present = bool(block[offset + 0] >= 0.5)
        if not present:
            continue
        x = int(round(float(block[offset + 1]) * max_x))
        y = int(round(float(block[offset + 2]) * max_y))
        level = int(round(float(block[offset + 3])))
        population = int(round(float(block[offset + 4])))
        population_need = int(round(float(block[offset + 5])))
        production = int(round(float(block[offset + 6])))
        supported_unit_count = int(round(float(block[offset + 7])))
        unit_capacity = int(round(float(block[offset + 8])))
        is_capital = bool(block[offset + 9] >= 0.5)
        cities.append(
            {
                "slot": i,
                "x": x,
                "y": y,
                "level": level,
                "population": population,
                "population_need": population_need,
                "production": production,
                "supported_unit_count": supported_unit_count,
                "unit_capacity": unit_capacity,
                "is_capital": is_capital,
            }
        )
    return cities


@dataclass(frozen=True)
class ObservationLayout:
    width: int
    height: int
    n_tiles: int
    terrain_start: int
    terrain_end: int
    unit_types_start: int
    unit_types_end: int
    city_territory_start: int
    city_territory_end: int
    unit_home_city_start: int
    unit_home_city_end: int
    road_start: int
    road_end: int
    buildings_start: int
    buildings_end: int
    resource_start: int
    resource_end: int
    legacy_scalar_start: int
    legacy_scalar_end: int
    economy_scalar_start: int
    economy_scalar_end: int
    tech_vector_start: int
    tech_vector_end: int
    city_block_start: int
    city_block_end: int
    expected_obs_dim: int
    city_slots: int = MAX_OWNED_CITIES
    city_slot_dim: int = CITY_SLOT_FEATURE_DIM
    # 2.15 rules only; empty ranges (start == end) under the 2020 rules.
    diplomacy_units_start: int = 0
    diplomacy_units_end: int = 0
    diplomacy_scalar_start: int = 0
    diplomacy_scalar_end: int = 0
    # Combat fog memory only; empty ranges when it is off.
    fog_memory_start: int = 0
    fog_memory_end: int = 0
    # Combat unit status only; empty range when it is off.
    unit_status_start: int = 0
    unit_status_end: int = 0
    fog_scalar_start: int = 0
    fog_scalar_end: int = 0
    # Extra polybots inputs only; empty ranges when they are off.
    polybots_extra_start: int = 0
    polybots_extra_end: int = 0
    polybots_extra_scalar_start: int = 0
    polybots_extra_scalar_end: int = 0
    # Combat tribe inputs only; empty range when they are off.
    tribe_scalar_start: int = 0
    tribe_scalar_end: int = 0
    # Any board size only (CHANGELOG 184); empty ranges when it is off. The mask plane is the last plane.
    board_mask_start: int = 0
    board_mask_end: int = 0
    any_size_scalar_start: int = 0
    any_size_scalar_end: int = 0
    # The full game only (CHANGELOG 185); empty ranges when it is off.
    full_game_start: int = 0
    full_game_end: int = 0
    full_game_scalar_start: int = 0
    full_game_scalar_end: int = 0
    # N players only (CHANGELOG 186); empty ranges when it is off.
    n_players_start: int = 0
    n_players_end: int = 0
    opponent_slot_scalar_start: int = 0
    opponent_slot_scalar_end: int = 0

    @property
    def n_players(self) -> bool:
        return self.n_players_end > self.n_players_start

    @property
    def full_game(self) -> bool:
        return self.full_game_end > self.full_game_start

    @property
    def any_size(self) -> bool:
        return self.any_size_scalar_end > self.any_size_scalar_start

    @property
    def n_seats_scalar(self):
        """Absolute index of the n_seats / 4 scalar (any-size layouts), None otherwise."""
        return self.any_size_scalar_start + ANY_SIZE_N_SEATS_OFFSET if self.any_size else None

    @property
    def spatial_channels(self) -> int:
        """Number of per-tile channels, which form one contiguous block at the start of the vector."""
        return self.legacy_scalar_start // self.n_tiles

    @property
    def scalar_dim(self) -> int:
        return self.expected_obs_dim - self.legacy_scalar_start


def observation_layout(width: int, height: int, rules_version: str | None = None,
                       fog_memory: bool | None = None, unit_status: bool | None = None,
                       polybots_extra: bool | None = None, tribe_inputs: bool | None = None,
                       any_size: bool = False, full_game: bool | None = None,
                       n_players: bool | None = None) -> ObservationLayout:
    """Observation layout for a board; ``rules_version`` defaults to the POLYVISION_RULES setting, ``fog_memory`` to
    POLYVISION_FOG_MEMORY, ``unit_status`` to POLYVISION_UNIT_STATUS, ``polybots_extra`` to POLYVISION_POLYBOTS_EXTRA
    and ``tribe_inputs`` to POLYVISION_TRIBE_INPUTS. With both of the last two, the tribe inputs come after the extra
    polybots scalars (they are the very last values).

    ``any_size`` (explicit only, never read from the environment: the Tribes wrapper's own encoding never has it) adds
    the any-size board mask plane after every other plane and ANY_SIZE_SCALARS after every other scalar (CHANGELOG
    184); width and height are then the padded size P.

    ``full_game`` (CHANGELOG 185) adds FULL_GAME_PLANES after the other planes (before the mask plane) and
    FULL_GAME_SCALARS after the tribe inputs (before the any-size scalars). None: POLYVISION_FULL_GAME for an any-size
    layout, off otherwise (the wrapper's own encoding never has it).

    ``n_players`` (CHANGELOG 186) adds N_PLAYERS_PLANES after the full game's planes (before the mask plane) and the
    opponent slot scalars after the full game's scalars (before the any-size scalars). None: POLYVISION_N_PLAYERS for
    an any-size layout, off otherwise."""
    if full_game is None:
        full_game = resolve_full_game() if any_size else False
    if n_players is None:
        n_players = resolve_n_players() if any_size else False
    diplomacy = rules_have_diplomacy(rules_version)
    fog_memory = resolve_fog_memory() if fog_memory is None else bool(fog_memory)
    unit_status = resolve_unit_status() if unit_status is None else bool(unit_status)
    polybots_extra = resolve_polybots_extra() if polybots_extra is None else bool(polybots_extra)
    extra_planes, extra_scalars, _ = polybots_extra_sizes() if polybots_extra else (0, 0, 0)
    tribe_inputs = resolve_tribe_inputs() if tribe_inputs is None else bool(tribe_inputs)
    width = int(width)
    height = int(height)
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid observation geometry: {width}x{height}")
    n_tiles = width * height

    cur = 0
    terrain_start = cur
    cur += n_tiles
    terrain_end = cur

    unit_types_start = cur
    cur += NUM_UNIT_TYPE_CHANNELS * n_tiles
    unit_types_end = cur

    city_territory_start = cur
    cur += NUM_CITY_TERRITORY_CHANNELS * n_tiles
    city_territory_end = cur

    unit_home_city_start = cur
    cur += NUM_UNIT_HOME_CITY_CHANNELS * n_tiles
    unit_home_city_end = cur

    road_start = cur
    cur += n_tiles
    road_end = cur

    buildings_start = cur
    cur += NUM_BUILDING_CHANNELS * n_tiles
    buildings_end = cur

    resource_start = cur
    cur += n_tiles
    resource_end = cur

    diplomacy_units_start = cur
    if diplomacy:
        cur += len(DIPLOMACY_UNIT_TYPES) * n_tiles
    diplomacy_units_end = cur

    fog_memory_start = cur
    if fog_memory:
        cur += len(FOG_MEMORY_CHANNELS) * n_tiles
    fog_memory_end = cur

    unit_status_start = cur
    if unit_status:
        cur += len(UNIT_STATUS_CHANNELS) * n_tiles
    unit_status_end = cur

    polybots_extra_start = cur
    cur += extra_planes * n_tiles
    polybots_extra_end = cur

    full_game_start = cur
    if full_game:
        cur += FULL_GAME_PLANE_DIM * n_tiles
    full_game_end = cur

    n_players_start = cur
    if n_players:
        cur += N_PLAYERS_PLANE_DIM * n_tiles
    n_players_end = cur

    board_mask_start = cur
    if any_size:
        cur += n_tiles
    board_mask_end = cur

    legacy_scalar_start = cur
    cur += LEGACY_SCALAR_DIM
    legacy_scalar_end = cur

    economy_scalar_start = cur
    cur += ECONOMY_SCALAR_DIM
    economy_scalar_end = cur

    tech_vector_start = cur
    cur += NUM_TECHNOLOGIES
    tech_vector_end = cur

    city_block_start = cur
    cur += MAX_OWNED_CITIES * CITY_SLOT_FEATURE_DIM
    city_block_end = cur

    diplomacy_scalar_start = cur
    if diplomacy:
        cur += DIPLOMACY_SCALAR_DIM
    diplomacy_scalar_end = cur

    fog_scalar_start = cur
    if fog_memory:
        cur += FOG_MEMORY_SCALAR_DIM
    fog_scalar_end = cur

    polybots_extra_scalar_start = cur
    cur += extra_scalars
    polybots_extra_scalar_end = cur

    tribe_scalar_start = cur
    if tribe_inputs:
        cur += TRIBE_INPUTS_SCALAR_DIM
    tribe_scalar_end = cur

    full_game_scalar_start = cur
    if full_game:
        cur += FULL_GAME_SCALAR_DIM
    full_game_scalar_end = cur

    opponent_slot_scalar_start = cur
    if n_players:
        cur += N_PLAYERS_SCALAR_DIM
    opponent_slot_scalar_end = cur

    any_size_scalar_start = cur
    if any_size:
        cur += ANY_SIZE_SCALAR_DIM
    any_size_scalar_end = cur

    expected_obs_dim = cur

    return ObservationLayout(
        width=width,
        height=height,
        n_tiles=n_tiles,
        terrain_start=terrain_start,
        terrain_end=terrain_end,
        unit_types_start=unit_types_start,
        unit_types_end=unit_types_end,
        city_territory_start=city_territory_start,
        city_territory_end=city_territory_end,
        unit_home_city_start=unit_home_city_start,
        unit_home_city_end=unit_home_city_end,
        road_start=road_start,
        road_end=road_end,
        buildings_start=buildings_start,
        buildings_end=buildings_end,
        resource_start=resource_start,
        resource_end=resource_end,
        legacy_scalar_start=legacy_scalar_start,
        legacy_scalar_end=legacy_scalar_end,
        economy_scalar_start=economy_scalar_start,
        economy_scalar_end=economy_scalar_end,
        tech_vector_start=tech_vector_start,
        tech_vector_end=tech_vector_end,
        city_block_start=city_block_start,
        city_block_end=city_block_end,
        expected_obs_dim=expected_obs_dim,
        city_slots=MAX_OWNED_CITIES,
        city_slot_dim=CITY_SLOT_FEATURE_DIM,
        diplomacy_units_start=diplomacy_units_start,
        diplomacy_units_end=diplomacy_units_end,
        diplomacy_scalar_start=diplomacy_scalar_start,
        diplomacy_scalar_end=diplomacy_scalar_end,
        fog_memory_start=fog_memory_start,
        fog_memory_end=fog_memory_end,
        unit_status_start=unit_status_start,
        unit_status_end=unit_status_end,
        fog_scalar_start=fog_scalar_start,
        fog_scalar_end=fog_scalar_end,
        polybots_extra_start=polybots_extra_start,
        polybots_extra_end=polybots_extra_end,
        polybots_extra_scalar_start=polybots_extra_scalar_start,
        polybots_extra_scalar_end=polybots_extra_scalar_end,
        tribe_scalar_start=tribe_scalar_start,
        tribe_scalar_end=tribe_scalar_end,
        board_mask_start=board_mask_start,
        board_mask_end=board_mask_end,
        any_size_scalar_start=any_size_scalar_start,
        any_size_scalar_end=any_size_scalar_end,
        full_game_start=full_game_start,
        full_game_end=full_game_end,
        full_game_scalar_start=full_game_scalar_start,
        full_game_scalar_end=full_game_scalar_end,
        n_players_start=n_players_start,
        n_players_end=n_players_end,
        opponent_slot_scalar_start=opponent_slot_scalar_start,
        opponent_slot_scalar_end=opponent_slot_scalar_end,
    )


def validate_fixed_square_geometry(
    loaded_width: int,
    loaded_height: int,
    expected_width: int | None = None,
    expected_height: int | None = None,
    *,
    level_path: str | None = None,
) -> tuple[int, int]:
    loaded_width = int(loaded_width)
    loaded_height = int(loaded_height)
    where = f"\n  level: {level_path}" if level_path else ""
    if loaded_width <= 0 or loaded_height <= 0:
        raise MapGeometryError(
            f"Invalid map geometry: {loaded_width}x{loaded_height}.{where}"
        )
    if loaded_width != loaded_height:
        raise MapGeometryError(
            "Rectangular maps are unsupported.\n"
            f"  loaded map geometry: {loaded_width}x{loaded_height}{where}\n\n"
            "Use a square, dimension-homogeneous level pool."
        )
    if expected_width is not None and expected_height is not None:
        expected_width = int(expected_width)
        expected_height = int(expected_height)
        if loaded_width != expected_width or loaded_height != expected_height:
            raise MapGeometryError(
                "Map geometry mismatch:\n"
                f"  environment geometry: {expected_width}x{expected_height}\n"
                f"  loaded map geometry: {loaded_width}x{loaded_height}{where}\n\n"
                "Mixed-dimension level pools are unsupported."
            )
    return loaded_width, loaded_height


CHECKPOINT_REQUIRED_FIELDS = (
    "map_width",
    "map_height",
    "observation_dim",
    "action_space_n",
    "action_catalog_fingerprint",
    "actor_mode",
    "legal_action_feature_version",
    "legal_action_feature_dim",
    "catalog_version",
    "canonicalizer_version",
    "phase1_opening_version",
    "phase1_environment_version",
    "max_legal_actions",
)

_INTEGER_FIELDS = {
    "map_width",
    "map_height",
    "observation_dim",
    "action_space_n",
    "legal_action_feature_dim",
    "max_legal_actions",
}


def environment_compatibility_metadata(
    wrapper,
    *,
    actor_mode: str,
    max_legal_actions: int | None = None,
) -> dict:
    catalog = getattr(wrapper, "_catalog", None)
    if catalog is None:
        raise RuntimeError("Environment action catalog is not initialized.")
    obs_shape = tuple(int(v) for v in wrapper.observation_space.shape)
    if len(obs_shape) != 1:
        raise RuntimeError(f"Expected a flat observation space, got shape={obs_shape}")
    metadata = {
        "map_width": int(catalog.width),
        "map_height": int(catalog.height),
        "observation_dim": int(obs_shape[0]),
        "action_space_n": int(wrapper.action_space.n),
        "action_catalog_fingerprint": str(wrapper._catalog_fingerprint),
        "actor_mode": str(actor_mode).strip().lower(),
        "legal_action_feature_version": str(wrapper.LEGAL_ACTION_FEATURE_VERSION),
        "legal_action_feature_dim": int(wrapper.ACTION_FEATURE_DIM),
        "catalog_version": str(wrapper.CATALOG_VERSION),
        "canonicalizer_version": str(wrapper.CANONICALIZER_VERSION),
        "phase1_opening_version": str(wrapper.PHASE1_OPENING_VERSION),
        "phase1_environment_version": str(getattr(wrapper, "PHASE1_ENVIRONMENT_VERSION", PHASE1_ENVIRONMENT_VERSION)),
    }
    actual_max_legal_actions = getattr(wrapper, "_max_legal_actions", max_legal_actions)
    if actual_max_legal_actions is not None:
        metadata["max_legal_actions"] = int(actual_max_legal_actions)
    return metadata


def read_checkpoint_metadata(model_path: str) -> dict:
    meta_path = model_path + ".action_interface.json"
    if not os.path.isfile(meta_path):
        raise CheckpointCompatibilityError(
            "Checkpoint metadata is insufficient to establish compatibility.\n"
            f"Missing metadata file: {meta_path}"
        )
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as exc:
        raise CheckpointCompatibilityError(
            "Checkpoint metadata is insufficient to establish compatibility.\n"
            f"Could not read {meta_path}: {exc}"
        ) from exc
    if not isinstance(data, dict):
        raise CheckpointCompatibilityError(
            "Checkpoint metadata is insufficient to establish compatibility.\n"
            f"Expected a JSON object in: {meta_path}"
        )
    return data


def _normalized_value(field: str, value):
    if field in _INTEGER_FIELDS:
        try:
            return int(value)
        except (TypeError, ValueError):
            return value
    return str(value).strip().lower() if field == "actor_mode" else str(value)


def validate_checkpoint_compatibility(
    checkpoint: Mapping,
    environment: Mapping,
) -> None:
    missing_checkpoint = [k for k in CHECKPOINT_REQUIRED_FIELDS if checkpoint.get(k) is None]
    missing_environment = [k for k in CHECKPOINT_REQUIRED_FIELDS if environment.get(k) is None]
    if missing_checkpoint or missing_environment:
        details = []
        if missing_checkpoint:
            details.append("checkpoint missing: " + ", ".join(missing_checkpoint))
        if missing_environment:
            details.append("environment missing: " + ", ".join(missing_environment))
        raise CheckpointCompatibilityError(
            "Checkpoint metadata is insufficient to establish compatibility.\n"
            + "\n".join(f"  {line}" for line in details)
        )

    fields = list(CHECKPOINT_REQUIRED_FIELDS)
    if any_size_of_version(checkpoint.get("phase1_environment_version")) and \
            any_size_of_version(environment.get("phase1_environment_version")):
        # CHANGELOG 184: the any-size network is size-free (it reads the true board from the observation and each
        # legal action's type and tiles from the integer legal columns), so the padded geometry, the per-size catalog
        # and the legal width may differ; everything else (features, versions, actor mode) must still match
        fields = [f for f in fields if f not in ANY_SIZE_GEOMETRY_KEYS and f != "max_legal_actions"]
    differences = []
    for field in fields:
        checkpoint_value = _normalized_value(field, checkpoint.get(field))
        environment_value = _normalized_value(field, environment.get(field))
        if checkpoint_value != environment_value:
            differences.append((field, checkpoint_value, environment_value))
    if differences:
        rows = "\n".join(
            f"  {field}: checkpoint={checkpoint_value!r}, environment={environment_value!r}"
            for field, checkpoint_value, environment_value in differences
        )
        raise CheckpointCompatibilityError(
            "Checkpoint is incompatible with the current environment.\n\n"
            f"Differences:\n{rows}\n\n"
            "Use a checkpoint trained for the same environment geometry/action interface."
        )


def compute_level_pool_identity(
    level_paths: Iterable[str],
    *,
    relative_to: str | None = None,
) -> tuple[str, list[dict]]:
    root = os.path.abspath(relative_to) if relative_to else None
    rows = []
    for path in sorted({os.path.abspath(p) for p in level_paths}):
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        label = os.path.relpath(path, root) if root else os.path.basename(path)
        rows.append(
            {
                "path": label.replace("\\", "/"),
                "size_bytes": int(os.path.getsize(path)),
                "sha256": h.hexdigest(),
            }
        )
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest(), rows
