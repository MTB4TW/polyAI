"""The coach-v1 learner interface as constants (frozen in M0b; plan section 3.1).

Everything here is derived from the legacy code (environment_contract.observation_layout, polybots_extra's name
tuples, the Tribes wrapper's legal-feature names) or copied from the allfeat 1M / coach s11 sidecars, and
`pol_env/Tribes/py/tests/test_batched_spec.py` checks both. A batched component that writes an observation range
or a legal column names it through this module, so a parity failure can be reported as (block, channel, x, y) or
a feature name instead of a flat index.

Coordinates: the engine numbers tiles y*11+x; the observation's planes are flattened [x][y] (cell x*11+y).
`TRANSPOSE[x*11+y] == y*11+x`, so `tiles[..., TRANSPOSE]` puts engine planes in observation order (the permutation
is its own inverse).

The engine pin (`ENGINE_FAST_VERSION`, `RULES_SHA256`) is read as an opaque string: the rule data itself is never
opened.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from pol_env.Tribes.py import environment_contract as _ec
from pol_env.Tribes.py import polybots_extra as _pbx

OBS_DIM = 22423
LEGAL_FEAT_DIM = 161
MAX_LEGAL = 512
BOARD = 11
NT = BOARD * BOARD

PBX_OBS = slice(7139, 22022)
BASE_SCALARS = slice(22022, 22183)
PBX_SCALARS = slice(22183, 22423)

# Combat tribe inputs (opt-in, POLYVISION_TRIBE_INPUTS=1, CHANGELOG 182): 50 scalars appended after the extra polybots
# scalars (environment_contract.TRIBE_INPUTS_SCALAR_DIM), so every range above is unchanged and the observation grows
# to OBS_DIM_TRIBE. The batched path writes them with kernels/tribe.py (vectorised) and sizes its rows by `obs_dim`.
TRIBE_DIM = int(_ec.TRIBE_INPUTS_SCALAR_DIM)
TRIBE_SCALARS = slice(OBS_DIM, OBS_DIM + TRIBE_DIM)
OBS_DIM_TRIBE = OBS_DIM + TRIBE_DIM


def side_of(n_tiles: int) -> int:
    """The board side of a flat tile axis of n_tiles = side * side values (raises otherwise)."""
    n = int(n_tiles)
    side = int(round(n ** 0.5))
    if side * side != n or side < 1:
        raise ValueError(f"a board of {n} tiles is not square")
    return side


def obs_dim(tribe_inputs: bool = False) -> int:
    """The batched observation width without / with the tribe inputs."""
    return OBS_DIM_TRIBE if tribe_inputs else OBS_DIM


def obs_dim_from_env(environ=None) -> int:
    """`obs_dim` for this process's POLYVISION_TRIBE_INPUTS (the shards inherit it). With POLYVISION_ANY_SIZE=1
    (CHANGELOG 184): the any-size observation padded to the run's largest board (`Spec(P).any_obs_dim`)."""
    tribe = _ec.resolve_tribe_inputs(environ)
    if _ec.resolve_any_size(environ):
        from pol_env.Tribes.py import any_size as _as
        return Spec(_as.pad_size(_as.size_mix(environ))).any_obs_dim(tribe)
    return obs_dim(tribe)


class Spec:
    """The size-dependent constants of the coach-v1 interface for one board side (CHANGELOG 184, any board size).
    `Spec(11)` equals the module constants (BOARD, NT, OBS_DIM, TRANSPOSE, the block slices). The vec kernels run
    at 11x11 by default; at another side they run only with POLYVISION_BATCHED_ANY_SIZE_VEC=1 (veckernel), else the
    slots take the legacy path (batched/wiring.py logs it)."""

    _CACHE: Dict[int, "Spec"] = {}

    def __new__(cls, size: int = BOARD):
        size = int(size)
        hit = cls._CACHE.get(size)
        if hit is not None:
            return hit
        self = super().__new__(cls)
        self.board = size
        self.nt = size * size
        # tribe inputs explicit (off): the cached layout must not depend on the process env at first use
        self.layout = _ec.observation_layout(size, size, "polytopia_2_15", False, True, True, tribe_inputs=False)
        self.obs_dim = int(self.layout.expected_obs_dim)
        xy = np.arange(self.nt, dtype=np.int64)
        self.transpose = (xy % size) * size + xy // size   # obs cell x*n+y -> engine tile y*n+x
        self.transpose.setflags(write=False)
        self.coord_scale = float(max(1, size - 1))         # legal feature coordinates: x / (side - 1)
        # the observation blocks of this side's wrapper layout (veckernel: the vec kernels at any side); Spec(11)'s
        # equal the module constants OBS_BLOCKS / PBX_OBS / BASE_SCALARS / PBX_SCALARS / TRIBE_SCALARS
        self.blocks = {}
        for name, fld, _is_spatial in _BLOCK_FIELDS:
            a, b = int(getattr(self.layout, f"{fld}_start")), int(getattr(self.layout, f"{fld}_end"))
            if b > a:
                self.blocks[name] = slice(a, b)
        self.pbx_obs = self.blocks["pbx_planes"]
        self.base_scalars = slice(self.blocks["legacy_scalars"].start, self.blocks["diplomacy_scalars"].stop)
        self.pbx_scalars = self.blocks["pbx_scalars"]
        self.tribe_scalars = slice(self.obs_dim, self.obs_dim + TRIBE_DIM)
        self.base_planes = slice(0, self.pbx_obs.start)
        cls._CACHE[size] = self
        return self

    def obs_dim_tribe(self, tribe_inputs: bool = False) -> int:
        return self.obs_dim + (TRIBE_DIM if tribe_inputs else 0)

    def any_obs_dim(self, tribe_inputs: bool = False) -> int:
        """The any-size observation width padded to this side (mask plane + ANY_SIZE_SCALARS)."""
        return int(_ec.observation_layout(self.board, self.board, "polytopia_2_15", False, True, True,
                                          tribe_inputs=bool(tribe_inputs), any_size=True).expected_obs_dim)

# The outputs the legacy env's Batch is made with (polybots_env.make_batch). Never add `defence` / `max_health`:
# with them `arena_bot.battle()` stops taking its None path and the attack-outcome features change (gaps B2).
ENGINE_OUTPUTS = ("previews", "other_view", "progression", "city_work")

# engine_fast pinned by version and rule digest (both opaque strings; the rules are never read).
ENGINE_FAST_VERSION = "0.2.0"
RULES_SHA256 = "35588a5fe3de6a893f71f443954717bb0cf7ccdfaf0607ea5c82154e772c2516"

# Re-export of py_rl/cleanrl/cleanrl/anchor_kl.py INTERFACE_KEYS (copied so this module does not import torch;
# test_batched_spec checks they are equal).
INTERFACE_KEYS: Tuple[str, ...] = ("action_catalog_fingerprint", "legal_action_feature_version",
                                   "legal_action_feature_dim", "observation_dim", "action_space_n", "actor_mode",
                                   "phase1_environment_version")

# The interface strings of the allfeat 1M checkpoint (runs/init/allfeat_1m) and every coach-v1 save. The batched
# path may only write these for a kernel configuration whose parity tests are green (plan section 0, rule 1).
EXPECTED_INTERFACE: Dict[str, object] = {
    "action_catalog_fingerprint": "95ed4800df64cfc4240aacfd9b8797a1b0b9024898a9a9fe354c3bead46b7d79",
    "legal_action_feature_version": "v1_4_parity_spatial_and_cost+attack_outcome_v1+polybots_extra_features_v1",
    "legal_action_feature_dim": 161,
    "observation_dim": 22423,
    "action_space_n": 108821,
    "actor_mode": "legal_features",
    "phase1_environment_version": (
        "combat_v5_scaled_scalars_horizon_20+unit_status_v1+polybots_extra_v1"
        "+extra_actions_build_road-disband-burn_forest-destroy-make_veteran-heal_others-convert"
        "+polybots_r124_v1"
        "+wrapper_rules_off_city_wall_mask-unit2_backtrack-village_capture_freeze-village_forced_moves"
        "-village_progress_moves"
        "+rules_polytopia_2_15_r2"),
}

# --- observation blocks -----------------------------------------------------------------------------------------

_LAYOUT = _ec.observation_layout(BOARD, BOARD, "polytopia_2_15", False, True, True)

# block name -> (layout field prefix, is spatial, channel names or None)
_BLOCK_FIELDS = (
    ("terrain", "terrain", True),
    ("unit_types", "unit_types", True),
    ("city_territory", "city_territory", True),
    ("unit_home_city", "unit_home_city", True),
    ("road", "road", True),
    ("buildings", "buildings", True),
    ("resource", "resource", True),
    ("diplomacy_units", "diplomacy_units", True),
    ("fog_memory", "fog_memory", True),
    ("unit_status", "unit_status", True),
    ("pbx_planes", "polybots_extra", True),
    ("legacy_scalars", "legacy_scalar", False),
    ("economy_scalars", "economy_scalar", False),
    ("tech_vector", "tech_vector", False),
    ("city_block", "city_block", False),
    ("diplomacy_scalars", "diplomacy_scalar", False),
    ("fog_scalars", "fog_scalar", False),
    ("pbx_scalars", "polybots_extra_scalar", False),
)


def _blocks():
    out, spatial = {}, {}
    for name, field, is_spatial in _BLOCK_FIELDS:
        a, b = int(getattr(_LAYOUT, f"{field}_start")), int(getattr(_LAYOUT, f"{field}_end"))
        if b > a:
            out[name] = slice(a, b)
            spatial[name] = is_spatial
    return out, spatial


OBS_BLOCKS: Dict[str, slice]
OBS_BLOCKS, _SPATIAL = _blocks()

_CHANNEL_NAMES: Dict[str, Tuple[str, ...]] = {
    "unit_types": tuple(_ec.SUPPORTED_UNIT_TYPES),
    "buildings": tuple(_ec.SUPPORTED_BUILDINGS),
    "diplomacy_units": tuple(_ec.DIPLOMACY_UNIT_TYPES),
    "unit_status": tuple(_ec.UNIT_STATUS_CHANNELS),
    "pbx_planes": tuple(_pbx.plane_names()),
    "pbx_scalars": tuple(_pbx.scalar_names()),
    "tech_vector": tuple(_ec.TECHNOLOGY_ORDER),
}

# --- legal-action feature columns -------------------------------------------------------------------------------

_BASE_LEGAL = (
    "is_move", "newly_revealed_tiles_if_move_norm", "adjacent_fog_count_after_move_norm", "adjacent_fog_delta_norm",
    "is_zero_reveal_move", "target_contains_visible_uncaptured_village", "has_visible_uncaptured_village",
    "distance_delta_to_nearest_visible_uncaptured_village_norm", "is_immediate_backtrack",
    "target_inside_owned_city_bounds", "distance_from_capital_delta_norm", "unit_type_warrior", "is_end_turn",
    "is_capture", "is_train_or_spawn", "is_research", "is_resource_gathering", "is_level_up", "is_build",
    "is_clear_forest", "is_grow_forest", "is_other", "research_tech_id_norm", "research_is_organization",
    "research_is_forestry", "resource_id_norm", "resource_is_animal", "resource_is_fruit", "resource_is_fish",
    "resource_is_crop", "resource_is_metal", "build_id_norm", "build_is_lumber_hut", "build_is_sawmill",
    "levelup_choice_id_norm", "levelup_is_workshop", "expected_population_delta_norm",
    "expected_immediate_spt_delta_norm", "makes_level_up_available", "is_level_up_claim",
    "action_city_upgrade_progress_before_norm", "action_city_upgrade_ready_before", "action_star_cost_norm",
    "action_source_x_norm", "action_source_y_norm", "action_target_x_norm", "action_target_y_norm",
)
LEGAL_COLS: Tuple[str, ...] = (_BASE_LEGAL + tuple(_ec.UNIT_STATUS_ACTION_FEATURES)
                               + tuple(f"pbx.{n}" for n in _pbx.legal_names()))
LEGAL_BASE = slice(0, len(_BASE_LEGAL))
LEGAL_ATTACK = slice(len(_BASE_LEGAL), len(_BASE_LEGAL) + len(_ec.UNIT_STATUS_ACTION_FEATURES))
LEGAL_PBX = slice(LEGAL_ATTACK.stop, len(LEGAL_COLS))

# --- coordinates ------------------------------------------------------------------------------------------------

_xy = np.arange(NT, dtype=np.int64)
TRANSPOSE: np.ndarray = (_xy % BOARD) * BOARD + _xy // BOARD   # obs cell x*11+y -> engine tile y*11+x
TRANSPOSE.setflags(write=False)
del _xy


def expected_interface(monuments: bool = False, diplomacy_tech: bool = False) -> Dict[str, object]:
    """EXPECTED_INTERFACE, or with POLYVISION_POLYBOTS_MONUMENTS=1 (CHANGELOG 155) / POLYVISION_POLYBOTS_DIPLOMACY_TECH=1
    (CHANGELOG 157) its version with "+monuments_v1" / "+diplomacy_tech_v1" right after the engine marker
    (polybots_env.polybots_environment_version). Catalog, observation and legal features are the same."""
    marker = "+polybots_r124_v1"
    add = ("+monuments_v1" if monuments else "") + ("+diplomacy_tech_v1" if diplomacy_tech else "")
    v = str(EXPECTED_INTERFACE["phase1_environment_version"])
    return dict(EXPECTED_INTERFACE, phase1_environment_version=v.replace(marker, marker + add))


def assert_interface(sidecar: dict, monuments: Optional[bool] = None, diplomacy_tech: Optional[bool] = None) -> None:
    """Raise unless a checkpoint sidecar (.action_interface.json contents) carries the coach-v1 interface
    (monuments / diplomacy_tech: default from the sidecar's version)."""
    version = str(sidecar.get("phase1_environment_version", ""))
    if monuments is None:
        monuments = "+monuments_v1" in version
    if diplomacy_tech is None:
        diplomacy_tech = "+diplomacy_tech_v1" in version
    want = expected_interface(monuments, diplomacy_tech)
    bad = {k: (sidecar.get(k), v) for k, v in want.items() if str(sidecar.get(k)) != str(v)}
    if bad:
        lines = "; ".join(f"{k}: {a!r} != {b!r}" for k, (a, b) in bad.items())
        raise ValueError(f"checkpoint interface differs from the batched pipeline's: {lines}")


def decode_obs_index(i: int) -> Tuple[str, int, int, int]:
    """Flat observation index -> (block, channel, x, y); x = y = -1 for scalar blocks (channel = index in block)."""
    i = int(i)
    if not 0 <= i < OBS_DIM:
        raise IndexError(f"observation index {i} outside [0, {OBS_DIM})")
    for name, sl in OBS_BLOCKS.items():
        if sl.start <= i < sl.stop:
            k = i - sl.start
            if _SPATIAL[name]:
                ch, cell = divmod(k, NT)
                return name, int(ch), int(cell // BOARD), int(cell % BOARD)
            return name, int(k), -1, -1
    raise IndexError(f"observation index {i} is in no block")  # pragma: no cover (blocks tile the range)


def obs_channel_name(block: str, channel: int) -> str:
    names = _CHANNEL_NAMES.get(block)
    if names is not None and 0 <= channel < len(names):
        return f"{block}.{names[channel]}"
    return f"{block}[{channel}]"


def describe_obs_index(i: int) -> str:
    block, ch, x, y = decode_obs_index(i)
    where = f" (x={x}, y={y})" if x >= 0 else ""
    return f"obs[{int(i)}] {obs_channel_name(block, ch)}{where}"


def decode_legal_col(j: int) -> str:
    j = int(j)
    if not 0 <= j < LEGAL_FEAT_DIM:
        raise IndexError(f"legal feature column {j} outside [0, {LEGAL_FEAT_DIM})")
    return LEGAL_COLS[j]


def engine_pin() -> Dict[str, str]:
    """The installed engine's version and rule digest (opaque strings)."""
    from importlib import metadata

    import engine_fast

    try:
        version = metadata.version("engine-fast")
    except metadata.PackageNotFoundError:  # pragma: no cover
        version = str(getattr(engine_fast, "__version__", "unknown"))
    return {"engine_fast_version": str(version), "rules_sha256": str(engine_fast.RULES_SHA256)}


def check_engine_pin(meta: dict) -> None:
    """Refuse a trace (or a run) recorded on another engine build or rule set than the installed one."""
    have = engine_pin()
    for k in ("engine_fast_version", "rules_sha256"):
        if str(meta.get(k)) != have[k]:
            raise RuntimeError(f"engine pin mismatch: {k} recorded {meta.get(k)!r}, installed {have[k]!r}")
