"""Initialise a fresh PPO agent from an existing checkpoint (`ppo.py --init-from PATH`).

This is a warm start, not a resume: it copies network weights only. The optimizer, learning-rate
schedule and step counter start fresh. Typical use is starting a combat (Phase 2) run from a trained
Phase 1 economy policy.

What is copied (target keys are matched to source keys by name):
- same shape: copied as is;
- action-indexed tensors that grew (the per-id `action_embedding`, a dense actor head, or a composed
  `action_type_embedding`): the source rows are copied into the first rows and the new rows keep their
  fresh initialisation. Allowed only when the target action catalog extends the source catalog, i.e. every
  source global id names the same action in the target (checked by rebuilding both catalogs);
- anything else that differs in shape, or exists on one side only, is left at its fresh initialisation
  and reported.

Reset: `reset="auto"` re-initialises the critic when the environment version differs between the
checkpoint and this run (for example Phase 1 -> combat), because the value of a state is measured in
different rewards there. Adding unit status (`+unit_status_v1`, inputs only) does not count as a difference.
A comma list of key prefixes resets exactly those; "none" resets nothing.

Rules change (POLYVISION_RULES, e.g. tribes_2020 -> polytopia_2_15): the 2.15 observation appends Diplomacy
channels and scalars. Input layers that read the observation (the ResNet's first convolution and scalar
layer, MLP first layers, observation-normalisation statistics) are remapped block by block; weights for the
new inputs start at zero, so the copied network initially ignores them and computes what it computed before.

Architecture change from spatial_resnet_local to spatial_resnet_composed is allowed: the shared trunk and
scorer are copied by name. Moving to the composed network, each action-type embedding starts as the mean of the
source's per-id embeddings of that type (same type name in both catalogs); types new to the target stay fresh.

Combat tribe inputs (POLYVISION_TRIBE_INPUTS=1) append 50 scalars at the end of the observation: the same block
remapping gives them zero weight, so a warm-started model chooses exactly as its source, and `reset="auto"` keeps
the critic (the inputs are new, the game and reward are not).

Combat scalar scaling: combat divides six legacy observation scalars (stars, score, cities, kills, tick,
active tribe; flat indices 6292..6297) by fixed scales, while Phase 1 keeps the raw values. When the two
sides differ, the scale is folded into the copied weights (first-layer columns that read those inputs), or
into the observation-normalisation statistics when the checkpoint uses them, so the copied network computes
the same function of the game state as before.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Dict, Iterable, List, Optional, Tuple

import torch

OBS_DIM = 6424
SCALAR_OFFSET = 6292  # 52 spatial channels x 11 x 11; the scalar block starts here
N_LEGACY_SCALARS = 6
# Must match TribesGymWrapper.COMBAT_LEGACY_SCALAR_SCALES (the tick scale is the combat horizon);
# tools/tests/test_init_from.py checks this against register_env.py.
COMBAT_LEGACY_SCALAR_BASE_SCALES = (50.0, 1000.0, 6.0, 10.0, None, 1.0)
# A rules suffix such as "+rules_polytopia_2_15" (POLYVISION_RULES) may follow the horizon.
SCALED_COMBAT_VERSION_RE = re.compile(r"^combat_v\d+_scaled_scalars_horizon_(\d+)(\+.*)?$")
WRAPPER_PREFIX = "policy."  # ObsNormalizedAgent (--norm-obs) nests the network under `policy.`
NORMALIZER_PREFIX = "obs_normalizer."
ACTION_TYPE_TABLE_SUFFIX = "action_type_embedding.weight"
_COMBAT_ONLY_FAMILIES = ("ATTACK", "RECOVER")
# Architecture changes allowed by name-matched copying: the composed network has the local network's trunk and
# scorer shapes, and replaces only its per-id action embedding.
ALLOWED_ARCH_CHANGES = {("spatial_resnet_local", "spatial_resnet_composed"),
                        # CHANGELOG 183: econ11's trunk, heads and scorer copy by name into spatial_resnet_any; its new
                        # parameters start at zero where they feed an existing path (spatial_any.py)
                        ("spatial_resnet_composed", "spatial_resnet_any")}
ANY_ARCH = "spatial_resnet_any"
NSEAT_VALUE_ARCH_SUFFIX = "+nseat_value"
# Never copied into spatial_resnet_any: the per-size catalog block starts of the composed network (DESIGN section 1).
_ACTION_TYPE_BUFFERS = ("action_type_starts", "action_type_has_tile")
_LAYOUT_BLOCKS = ("terrain", "unit_types", "city_territory", "unit_home_city", "road", "buildings", "resource",
                  "diplomacy_units", "fog_memory", "unit_status", "polybots_extra", "full_game", "n_players",
                  "board_mask", "legacy_scalar", "economy_scalar", "tech_vector", "city_block", "diplomacy_scalar",
                  "fog_scalar", "polybots_extra_scalar", "tribe_scalar", "full_game_scalar", "opponent_slot_scalar",
                  "any_size_scalar")
_RULES_SUFFIX_RE = re.compile(r"\+rules_([a-z0-9_]+?)(?:_r\d+)?$")


def rules_of_version(environment_version) -> str:
    """POLYVISION_RULES value encoded in an environment version ("tribes_2020" when there is no suffix)."""
    m = _RULES_SUFFIX_RE.search(str(environment_version or ""))
    return m.group(1) if m else "tribes_2020"


def observation_layout_for(meta: dict):
    """Observation layout of a checkpoint/run sidecar, checked against its recorded observation_dim."""
    from pol_env.Tribes.py.environment_contract import observation_layout

    width = _int_or_none(meta.get("map_width")) or 11
    height = _int_or_none(meta.get("map_height")) or 11
    from pol_env.Tribes.py.environment_contract import (
        any_size_of_version, fog_memory_of_version, full_game_of_version, n_players_of_version,
        polybots_extra_of_version,
        tribe_inputs_of_version, unit_status_of_version,
    )

    version = meta.get("phase1_environment_version")
    layout = observation_layout(width, height, rules_of_version(version), fog_memory_of_version(version),
                                unit_status_of_version(version), polybots_extra_of_version(version),
                                tribe_inputs=tribe_inputs_of_version(version),
                                any_size=any_size_of_version(version),  # CHANGELOG 184: padded to P, mask plane
                                full_game=full_game_of_version(version),  # CHANGELOG 185: the full game's block
                                n_players=n_players_of_version(version))  # CHANGELOG 186: opponent slots
    dim = _int_or_none(meta.get("observation_dim"))
    if dim is not None and dim != layout.expected_obs_dim:
        raise InitFromError(f"--init-from: observation_dim={dim} does not match the "
                            f"{rules_of_version(meta.get('phase1_environment_version'))} layout ({layout.expected_obs_dim})")
    return layout


# the per-tile blocks (planes, full_game / n_players / the any-size mask plane included); the rest scalars
_SPATIAL_BLOCKS = frozenset(_LAYOUT_BLOCKS[:14])


def observation_index_map(src, tgt) -> Optional[List[int]]:
    """Target flat index of every source observation index, or None if a source block is missing in the target.

    A target on a larger board (the any-size layout padded to P, CHANGELOG 184) holds each source plane in the top-left
    W x H corner of its P x P plane (cell x * P + y), as any_size.pad_observation writes it."""
    out: List[int] = []
    sw, sh, tw, th = int(src.width), int(src.height), int(tgt.width), int(tgt.height)
    resized = (sw, sh) != (tw, th)
    if resized and (sw > tw or sh > th):
        return None
    for block in _LAYOUT_BLOCKS:
        s0, s1 = getattr(src, block + "_start", 0), getattr(src, block + "_end", 0)
        t0, t1 = getattr(tgt, block + "_start", 0), getattr(tgt, block + "_end", 0)
        if s1 - s0 == 0:
            continue
        if resized and block in _SPATIAL_BLOCKS:
            channels = (s1 - s0) // (sw * sh)
            if channels * sw * sh != s1 - s0 or channels * tw * th != t1 - t0:
                return None
            for c in range(channels):
                for x in range(sw):
                    base = t0 + c * tw * th + x * th
                    out.extend(range(base, base + sh))
            continue
        if s1 - s0 != t1 - t0:
            return None
        out.extend(range(t0, t1))
    return out if len(out) == src.expected_obs_dim else None


class InitFromError(RuntimeError):
    pass


def _int_or_none(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def load_checkpoint(path: str) -> Tuple[Dict[str, torch.Tensor], dict]:
    """Return (state_dict, sidecar) for a `.cleanrl_model` checkpoint and its `.action_interface.json`."""
    if not os.path.isfile(path):
        raise InitFromError(f"--init-from checkpoint not found: {path}")
    meta_path = path + ".action_interface.json"
    if not os.path.isfile(meta_path):
        raise InitFromError(
            f"--init-from needs the checkpoint sidecar {meta_path}; checkpoints are two files and must stay together")
    with open(meta_path, encoding="utf-8") as fh:
        meta = json.load(fh)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise InitFromError(f"{path} does not contain a state_dict")
    return state, meta


def legacy_scalar_scales(environment_version) -> Optional[Tuple[float, ...]]:
    """Scales applied to the six legacy scalars for this environment version, or None if unscaled."""
    m = SCALED_COMBAT_VERSION_RE.match(str(environment_version or ""))
    if not m:
        return None
    horizon = float(int(m.group(1)))
    return tuple(horizon if s is None else float(s) for s in COMBAT_LEGACY_SCALAR_BASE_SCALES)


def scalar_conversion(source_version, target_version) -> Optional[Tuple[float, ...]]:
    """Per-scalar factor c with x_target = c * x_source for the six legacy scalars (None if identical)."""
    src = legacy_scalar_scales(source_version) or (1.0,) * N_LEGACY_SCALARS
    tgt = legacy_scalar_scales(target_version) or (1.0,) * N_LEGACY_SCALARS
    conv = tuple(s / t for s, t in zip(src, tgt))
    return None if all(abs(c - 1.0) < 1e-12 for c in conv) else conv


def catalog_extends(source_n: int, target_n: int, width: int, height: int, rules_version: str = "tribes_2020") -> bool:
    """True if every global id of the `source_n`-sized catalog names the same action in the `target_n` one.

    Rebuilds the environment's GlobalActionCatalog (vocabulary parsed from Types.java, no Java needed) for
    Phase 1 and combat and checks that the larger one only appends families after the smaller one's.
    """
    if int(source_n) == int(target_n):
        return True
    from pol_env.Tribes.py.register_env import GlobalActionCatalog, TribesGymWrapper

    shell = TribesGymWrapper.__new__(TribesGymWrapper)
    shell.RULES_VERSION = rules_version
    vocab = TribesGymWrapper._load_action_vocab(shell)
    catalogs = {}
    for combat in (False, True):
        cat = GlobalActionCatalog(
            width=int(width), height=int(height),
            tech_types=vocab["TECHNOLOGY"],
            train_unit_types=[u for u in vocab["UNIT"] if u not in ("BOAT", "SHIP", "BATTLESHIP", "SUPERUNIT", "DAGGER")],
            resource_types=[r for r in vocab["RESOURCE"] if r in ("ANIMAL", "FISH", "WHALES", "FRUIT", "CROPS", "ORE")],
            building_types=vocab["BUILDING"],
            levelup_choices=vocab["CITY_LEVEL_UP"],
            enable_combat=combat,
        )
        catalogs[int(cat.total_size)] = cat
    src, tgt = catalogs.get(int(source_n)), catalogs.get(int(target_n))
    if src is None or tgt is None:
        return False
    if src.enable_combat or not tgt.enable_combat:
        return False
    shared = {k: v for k, v in src.offsets.items()}
    if any(tgt.offsets.get(k) != v for k, v in shared.items()):
        return False
    # The appended combat families must start at or after the end of the source catalog.
    return all(tgt.offsets[f] >= int(source_n) for f in _COMBAT_ONLY_FAMILIES if f in tgt.offsets)


def _strip_wrapper(key: str) -> str:
    return key[len(WRAPPER_PREFIX):] if key.startswith(WRAPPER_PREFIX) else key


def _reward_version(environment_version) -> str:
    """The environment version without the unit-status suffix: unit status adds inputs only (planes and features
    that start at zero weight), not a reward, so the value of a state is the same and "auto" keeps the critic."""
    import re

    from pol_env.Tribes.py.environment_contract import (
        COMBAT_EXTRA_ACTIONS_PREFIX, COMBAT_RULES_OFF_PREFIX, DIPLOMACY_TECH_VERSION_SUFFIX, MONUMENTS_VERSION_SUFFIX,
        POLYBOTS_EXTRA_VERSION_SUFFIX, TRIBE_INPUTS_VERSION_SUFFIX, UNIT_STATUS_VERSION_SUFFIX,
    )
    # The extra polybots inputs (inputs only), the wrapper rules switched off and the extra action families (what is
    # legal, not the reward) keep the critic too (CHANGELOG 117), as do monuments (what is legal, CHANGELOG 123).
    out = str(environment_version).replace(UNIT_STATUS_VERSION_SUFFIX, "").replace(POLYBOTS_EXTRA_VERSION_SUFFIX, "")
    out = out.replace(MONUMENTS_VERSION_SUFFIX, "").replace(DIPLOMACY_TECH_VERSION_SUFFIX, "")  # and CHANGELOG 157
    # Tribe inputs add observation values only (the reward and game are the same), so gaining them keeps the critic.
    out = out.replace(TRIBE_INPUTS_VERSION_SUFFIX, "")
    # Any board size (CHANGELOG 184) pads the inputs and adds size scalars; the game and reward are the same.
    from pol_env.Tribes.py.environment_contract import ANY_SIZE_VERSION_SUFFIX, FULL_GAME_VERSION_SUFFIX
    out = out.replace(ANY_SIZE_VERSION_SUFFIX, "")
    # The full game (CHANGELOG 185) adds inputs and legal actions on the same game and reward.
    out = out.replace(FULL_GAME_VERSION_SUFFIX, "")
    # N players (CHANGELOG 186): a 2-seat game keeps its game and reward (the placement reward of 2 seats is the win /
    # loss); games of more seats are valued by the +nseat_value head, so the 2-seat critic is kept (DESIGN invariant 2).
    from pol_env.Tribes.py.environment_contract import N_PLAYERS_VERSION_SUFFIX
    out = out.replace(N_PLAYERS_VERSION_SUFFIX, "")
    for prefix in (COMBAT_RULES_OFF_PREFIX, COMBAT_EXTRA_ACTIONS_PREFIX):
        out = re.sub(re.escape(prefix) + r"[a-z0-9_\-]+", "", out)
    return out


def _resolve_reset(reset: str, source_version, target_version) -> List[str]:
    value = str(reset or "auto").strip()
    if value.lower() == "none":
        return []
    if value.lower() == "auto":
        return ["critic."] if _reward_version(source_version) != _reward_version(target_version) else []
    return [p.strip() for p in value.split(",") if p.strip()]


def _reads_raw_obs(key: str, tensor: torch.Tensor, layout=None) -> Optional[int]:
    """Column offset of the legacy scalars if this weight reads raw observations, else None."""
    obs_dim = layout.expected_obs_dim if layout is not None else OBS_DIM
    scalar_offset = layout.legacy_scalar_start if layout is not None else SCALAR_OFFSET
    if tensor.dim() != 2:
        return None
    if tensor.shape[1] == obs_dim and key.endswith(".weight"):
        return scalar_offset  # MLP first layers (critic.0, actor.0, state_encoder.0)
    if key == "scalar_backbone.0.weight" and tensor.shape[1] == obs_dim - scalar_offset:
        return 0  # spatial ResNet scalar branch
    return None


def _remap_input_layer(key, sval, tval, src, tgt, index_map) -> bool:
    """Copy an observation-reading tensor into a grown observation layout; new inputs get zero weight.
    Returns True if `key` was such a tensor and has been written into `tval`."""
    n_src, n_tgt = src.n_tiles, tgt.n_tiles
    if key == "spatial_backbone.stem.0.weight" and sval.dim() == 4 and tval.dim() == 4 \
            and sval.shape[1] == src.spatial_channels and tval.shape[1] == tgt.spatial_channels:
        channels = [index_map[c * n_src] // n_tgt for c in range(src.spatial_channels)]
        tval.zero_()
        tval[:, channels] = sval
        return True
    if key == "scalar_backbone.0.weight" and sval.dim() == 2 and sval.shape[1] == src.scalar_dim \
            and tval.shape[1] == tgt.scalar_dim:
        cols = [index_map[src.legacy_scalar_start + j] - tgt.legacy_scalar_start for j in range(src.scalar_dim)]
        tval.zero_()
        tval[:, cols] = sval
        return True
    if sval.dim() == 2 and key.endswith(".weight") and sval.shape[1] == src.expected_obs_dim \
            and tval.shape[1] == tgt.expected_obs_dim and sval.shape[0] == tval.shape[0]:
        tval.zero_()
        tval[:, index_map] = sval
        return True
    if key in (NORMALIZER_PREFIX + "mean", NORMALIZER_PREFIX + "var") and sval.dim() == 1 \
            and sval.shape[0] == src.expected_obs_dim and tval.shape[0] == tgt.expected_obs_dim:
        tval[index_map] = sval  # new entries keep their fresh statistics
        return True
    return False


def extra_actions_of_meta(meta) -> tuple:
    """Optional extra action families a checkpoint's catalog has (environment_contract, CHANGELOG 090)."""
    from pol_env.Tribes.py.environment_contract import extra_actions_of_version
    return extra_actions_of_version((meta or {}).get("phase1_environment_version"))


def _type_row_pairs(source_n, source_meta, target_n, target_meta, width, height) -> List[Tuple[int, int]]:
    """(source row, target row) of each action type present, by name, in both composed type tables. Each table is
    built at its own board size (an any-size target is padded to P; names do not depend on the size)."""
    from py_rl.cleanrl.cleanrl.action_types import action_type_table_for_action_space

    src = action_type_table_for_action_space(int(source_n), _int_or_none(source_meta.get("map_width")) or width,
                                             _int_or_none(source_meta.get("map_height")) or height,
                                             rules_of_version(source_meta.get("phase1_environment_version")),
                                             extra_actions_of_meta(source_meta))
    tgt = action_type_table_for_action_space(int(target_n), width, height,
                                             rules_of_version(target_meta.get("phase1_environment_version")),
                                             extra_actions_of_meta(target_meta))
    src_index = {name: i for i, (name, _, _) in enumerate(src)}
    return [(src_index[name], t) for t, (name, _, _) in enumerate(tgt) if name in src_index]


def _type_embedding_from_ids(source_ids: torch.Tensor, source_n, source_meta, target_n, target_meta, width, height):
    """Rows for a composed action_type_embedding: the mean source per-id embedding of each same-named type."""
    from py_rl.cleanrl.cleanrl.action_types import action_type_table_for_action_space

    src_rules = rules_of_version(source_meta.get("phase1_environment_version"))
    tgt_rules = rules_of_version(target_meta.get("phase1_environment_version"))
    src_table = action_type_table_for_action_space(int(source_n), width, height, src_rules, extra_actions_of_meta(source_meta))
    tgt_table = action_type_table_for_action_space(int(target_n), width, height, tgt_rules, extra_actions_of_meta(target_meta))
    ranges = {}
    for i, (name, start, _) in enumerate(src_table):
        end = src_table[i + 1][1] if i + 1 < len(src_table) else int(source_n)
        ranges[name] = (start, end)
    rows = {}
    for t, (name, _, _) in enumerate(tgt_table):
        if name in ranges:
            a, b = ranges[name]
            rows[t] = source_ids[a:b].mean(dim=0)
    return rows


def _grow_any_columns(key: str, sval: torch.Tensor, tval: torch.Tensor) -> bool:
    """spatial_resnet_any's grown input layers (CHANGELOG 183), written into `tval` with the new columns at zero:
    - spatial_backbone.head.0.weight (S, C) -> (S, 3C): the source reads the mean pool, the target reads
      [mean | size-scaled mean | max]; the source weights go on the mean third;
    - tribe_guess_head.0.weight (64, S+64+50) -> (64, S+64+50+32): CHANGELOG 182's head, the per-opponent phi
      columns appended at zero.
    Returns True if `key` was one of these and has been written."""
    if sval.dim() != 2 or tval.dim() != 2 or sval.shape[0] != tval.shape[0] or sval.shape[1] >= tval.shape[1]:
        return False
    if key.endswith("spatial_backbone.head.0.weight") and tval.shape[1] == 3 * sval.shape[1]:
        pass
    elif key.endswith("tribe_guess_head.0.weight") and tval.shape[1] == sval.shape[1] + 32:
        pass
    else:
        return False
    tval.zero_()
    tval[:, : sval.shape[1]] = sval
    return True


def apply_init_from(agent: torch.nn.Module, path: str, *, target_meta: dict, network_arch: str,
                    reset: str = "auto", fold_scalars: bool = True) -> dict:
    """Copy compatible weights from `path` into `agent` in place and return a report.

    `target_meta` is this run's action-interface sidecar (built from the training envs).
    """
    state, source_meta = load_checkpoint(path)

    def check_equal(field, src, tgt):
        if src is not None and tgt is not None and str(src) != str(tgt):
            raise InitFromError(f"--init-from: checkpoint {field}={src} but this run has {field}={tgt}")

    from py_rl.cleanrl.cleanrl.agent_factory import split_network_arch

    source_arch = str(source_meta.get("network_arch", "mlp"))
    # strategy z (+stratz_v1, strategy_z.py) may be added: its input layer starts at zero. Never removed.
    from py_rl.cleanrl.cleanrl.strategy_z import has_stratz_suffix, without_stratz_suffix
    if has_stratz_suffix(source_arch) and not has_stratz_suffix(network_arch):
        raise InitFromError(f"--init-from: checkpoint network_arch={source_arch} reads a strategy z; this run "
                            f"({network_arch}) would drop it")
    source_arch_cmp, network_arch_cmp = without_stratz_suffix(source_arch), without_stratz_suffix(network_arch)
    # The opponent-tribe guess head (+tribe_guess) may be added: it starts at zero and changes nothing. Never removed.
    (source_base, source_guess), (target_base, target_guess) = (split_network_arch(source_arch_cmp),
                                                                split_network_arch(network_arch_cmp))
    if source_guess and not target_guess:
        raise InitFromError(f"--init-from: checkpoint network_arch={source_arch} has the opponent-tribe guess head; "
                            f"this run ({network_arch}) would drop it")
    # "+factored_scorer" (netobs) may be added: the per-action scorer is copied and becomes the within-source scorer,
    # the source scorer starts fresh (so the distribution changes: not function-preserving). Never dropped.
    from py_rl.cleanrl.cleanrl.agent_factory import FACTORED_SCORER_ARCH_SUFFIX as _FS
    source_fs, target_fs = _FS in source_base, _FS in target_base
    if source_fs and not target_fs:
        raise InitFromError(f"--init-from: checkpoint network_arch={source_arch} has the {_FS} head; "
                            f"this run ({network_arch}) would drop it")
    source_base, target_base = source_base.replace(_FS, "", 1), target_base.replace(_FS, "", 1)
    # spatial_resnet_any's "+coord_planes_v1" (sizecurr) may be added (its stem conv starts at zero), never dropped
    from py_rl.cleanrl.cleanrl.spatial_any import COORD_PLANES_ARCH_SUFFIX, has_coord_planes
    source_coord, target_coord = has_coord_planes(source_base), has_coord_planes(target_base)
    if source_coord and not target_coord:
        raise InitFromError(f"--init-from: checkpoint network_arch={source_arch} has {COORD_PLANES_ARCH_SUFFIX}; "
                            f"this run ({network_arch}) would drop it")
    source_base = source_base.replace(COORD_PLANES_ARCH_SUFFIX, "")
    target_base = target_base.replace(COORD_PLANES_ARCH_SUFFIX, "")
    # "+seat_rank" (nplayers, the per-seat ranking head; used only with more than two seats) likewise: added, never
    # dropped; stripped wherever it stands before the "+nseat_value" check below
    from py_rl.cleanrl.cleanrl.spatial_any import SEAT_RANK_ARCH_SUFFIX, strip_arch_suffix
    (source_base, source_rank), (target_base, target_rank) = (strip_arch_suffix(source_base, SEAT_RANK_ARCH_SUFFIX),
                                                              strip_arch_suffix(target_base, SEAT_RANK_ARCH_SUFFIX))
    if source_rank and not target_rank:
        raise InitFromError(f"--init-from: checkpoint network_arch={source_arch} has the {SEAT_RANK_ARCH_SUFFIX} head; "
                            f"this run ({network_arch}) would drop it")
    # spatial_resnet_any's "+nseat_value" head may be added (it is used only with more than two seats), never dropped
    source_nseat, target_nseat = source_base.endswith(NSEAT_VALUE_ARCH_SUFFIX), target_base.endswith(NSEAT_VALUE_ARCH_SUFFIX)
    if source_nseat and not target_nseat:
        raise InitFromError(f"--init-from: checkpoint network_arch={source_arch} has the {NSEAT_VALUE_ARCH_SUFFIX} head; "
                            f"this run ({network_arch}) would drop it")
    source_base = source_base[: -len(NSEAT_VALUE_ARCH_SUFFIX)] if source_nseat else source_base
    target_base = target_base[: -len(NSEAT_VALUE_ARCH_SUFFIX)] if target_nseat else target_base
    target_any = target_base == ANY_ARCH
    if (source_base, target_base) not in ALLOWED_ARCH_CHANGES:
        check_equal("network_arch", source_base, target_base)
    from pol_env.Tribes.py.environment_contract import any_size_of_version

    target_any_size = any_size_of_version(target_meta.get("phase1_environment_version"))
    if target_any_size and not target_any:
        raise InitFromError(f"--init-from: the any-size interface (POLYVISION_ANY_SIZE=1) needs --network-arch {ANY_ARCH}")
    # CHANGELOG 184: an any-size run pads every board to its largest size; a smaller-board checkpoint's planes map to
    # the top-left corner of the padded planes (observation_index_map), so the board size may differ
    for field in ("actor_mode",) + (() if target_any_size else ("map_width", "map_height")):
        check_equal(field, source_meta.get(field), target_meta.get(field))
    # Legal-action features: identical, or the target appends columns to the source's (e.g. the unit-status attack
    # outcome, whose feature version extends the source's): the feature encoder's new input columns start at zero.
    src_fdim, tgt_fdim = _int_or_none(source_meta.get("legal_action_feature_dim")), _int_or_none(target_meta.get("legal_action_feature_dim"))
    src_fver, tgt_fver = str(source_meta.get("legal_action_feature_version")), str(target_meta.get("legal_action_feature_version"))
    feature_grows = (src_fdim is not None and tgt_fdim is not None and tgt_fdim > src_fdim and tgt_fver.startswith(src_fver))
    if not feature_grows:
        check_equal("legal_action_feature_dim", src_fdim, tgt_fdim)
        check_equal("legal_action_feature_version", src_fver, tgt_fver)

    # Observation: identical, or the target layout extends the source's (a rules change such as 2020 -> 2.15).
    src_layout, tgt_layout = observation_layout_for(source_meta), observation_layout_for(target_meta)
    index_map = None
    if src_layout.expected_obs_dim != tgt_layout.expected_obs_dim:
        index_map = observation_index_map(src_layout, tgt_layout)
        if index_map is None:
            raise InitFromError(
                f"--init-from: checkpoint observation ({src_layout.expected_obs_dim}) is not contained in this "
                f"run's ({tgt_layout.expected_obs_dim})")

    source_n = _int_or_none(source_meta.get("action_space_n"))
    target_n = _int_or_none(target_meta.get("action_space_n"))
    width = _int_or_none(target_meta.get("map_width")) or 11
    height = _int_or_none(target_meta.get("map_height")) or 11
    grows = source_n is not None and target_n is not None and source_n != target_n
    # Per-id tensors (an action_embedding or dense actor head with one row per global id) need the target
    # catalog to extend the source's. The composed network has none: its action types are matched by name.
    id_indexed = not any(_strip_wrapper(k).endswith(ACTION_TYPE_TABLE_SUFFIX) for k in agent.state_dict())
    same_rules = rules_of_version(source_meta.get("phase1_environment_version")) == \
        rules_of_version(target_meta.get("phase1_environment_version"))
    if grows and id_indexed:
        if source_n > target_n or not same_rules or not catalog_extends(
                source_n, target_n, width, height, rules_of_version(target_meta.get("phase1_environment_version"))):
            raise InitFromError(
                f"--init-from: checkpoint action catalog ({source_n} ids) is not a prefix of this run's "
                f"({target_n} ids), so action-indexed weights cannot be transferred")

    source_version = source_meta.get("phase1_environment_version")
    target_version = target_meta.get("phase1_environment_version")
    reset_prefixes = _resolve_reset(reset, source_version, target_version)
    conversion = scalar_conversion(source_version, target_version) if fold_scalars else None

    source = {_strip_wrapper(k): v for k, v in state.items()}
    target_state = agent.state_dict()
    source_normalized = any(k.startswith(NORMALIZER_PREFIX) for k in source)
    target_normalized = any(k.startswith(NORMALIZER_PREFIX) for k in target_state)
    if source_normalized != target_normalized:
        raise InitFromError(
            "--init-from: the checkpoint and this run must both use --norm-obs or both not use it "
            f"(checkpoint normalised={source_normalized}, this run normalised={target_normalized})")

    copied, extended, reset_keys, kept_fresh, folded, remapped = [], [], [], [], [], []
    type_rows_from_ids = 0
    used_source = set()
    with torch.no_grad():
        for tkey, tval in target_state.items():
            key = _strip_wrapper(tkey)
            if any(key.startswith(p) for p in reset_prefixes):
                reset_keys.append(tkey)
                continue
            if target_any and key.split(".")[-1] in _ACTION_TYPE_BUFFERS:
                continue  # never copy a size-specific catalog table into the size-free network
            sval = source.get(key)
            if sval is None:
                kept_fresh.append(tkey)
                continue
            used_source.add(key)
            sval = sval.detach().clone().to(device=tval.device, dtype=tval.dtype)  # the agent may be on a GPU
            if conversion is not None:
                if source_normalized and key in (NORMALIZER_PREFIX + "mean", NORMALIZER_PREFIX + "var"):
                    for j, c in enumerate(conversion):
                        sval[src_layout.legacy_scalar_start + j] *= c if key.endswith("mean") else c * c
                    folded.append(tkey)
                elif not source_normalized:
                    col = _reads_raw_obs(key, sval, src_layout)
                    if col is not None:
                        for j, c in enumerate(conversion):
                            sval[:, col + j] /= c
                        folded.append(tkey)
            if tuple(sval.shape) == tuple(tval.shape):
                tval.copy_(sval)
                copied.append(tkey)
            elif target_any and _grow_any_columns(key, sval, tval):
                extended.append(tkey)
            elif index_map is not None and _remap_input_layer(key, sval, tval, src_layout, tgt_layout, index_map):
                remapped.append(tkey)
            elif (feature_grows and key.endswith("action_feature_encoder.0.weight") and sval.dim() == 2
                  and sval.shape[0] == tval.shape[0]
                  and ((sval.shape[1], tval.shape[1]) == (src_fdim, tgt_fdim)
                       # spatial_resnet_any's encoder reads the features before the 3 integer columns, so its width
                       # is the legal width minus 3 (e.g. POLYVISION_RELATIVE_FEATURES appended before them)
                       or (target_any and sval.shape[1] < tval.shape[1] <= tgt_fdim
                           and tval.shape[1] - sval.shape[1] <= tgt_fdim - src_fdim))):
                tval.zero_()
                tval[:, :sval.shape[1]] = sval  # the appended features start with zero weight
                extended.append(tkey)
            elif (key.endswith(ACTION_TYPE_TABLE_SUFFIX) and grows and sval.dim() == 2
                  and sval.shape[1] == tval.shape[1]):
                # Composed -> composed: match action types by name (a rules change can insert types mid-table).
                if target_any:  # DESIGN invariant 2 (CHANGELOG 185): types new to the source start at zero
                    tval.zero_()
                for si, ti in _type_row_pairs(source_n, source_meta, target_n, target_meta, width, height):
                    if si < sval.shape[0] and ti < tval.shape[0]:
                        tval[ti].copy_(sval[si])
                extended.append(tkey)
            elif (grows and sval.dim() == tval.dim() and tuple(sval.shape[1:]) == tuple(tval.shape[1:])
                  and sval.shape[0] < tval.shape[0]
                  and (sval.shape[0], tval.shape[0]) == (source_n, target_n)):
                tval[: sval.shape[0]].copy_(sval)
                extended.append(tkey)
            else:
                kept_fresh.append(tkey)
        # Composed target from a per-id source: seed each action type with its mean per-id embedding.
        id_table = source.get("action_embedding.weight")
        for tkey, tval in target_state.items():
            if _strip_wrapper(tkey) != ACTION_TYPE_TABLE_SUFFIX or id_table is None or source_n is None:
                continue
            if any(_strip_wrapper(tkey).startswith(p) for p in reset_prefixes):
                continue
            rows = _type_embedding_from_ids(id_table.to(device=tval.device, dtype=tval.dtype), source_n, source_meta, target_n,
                                            target_meta, width, height)
            for t, row in rows.items():
                tval[t].copy_(row)
            type_rows_from_ids = len(rows)
            if tkey in kept_fresh:
                kept_fresh.remove(tkey)
            used_source.add("action_embedding.weight")
    if target_any:
        # DESIGN invariant 2: an input layer whose source exists must be copied, remapped or grown with zero columns,
        # never left at its orthogonal fresh init (that would change what the warm start computes)
        inputs = ("spatial_backbone.stem.0.weight", "scalar_backbone.0.weight", "action_feature_encoder.0.weight",
                  "spatial_backbone.head.0.weight")
        bad = [k for k in kept_fresh if _strip_wrapper(k) in inputs and _strip_wrapper(k) in source]
        if bad:
            raise InitFromError(f"--init-from into {ANY_ARCH}: input layer(s) {bad} could not be mapped from the "
                                "checkpoint (observation or feature layout not contained in this run's)")
    agent.load_state_dict(target_state)

    with open(path, "rb") as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()
    return {
        "path": os.path.abspath(path),
        "sha256": sha,
        "source_network_arch": source_meta.get("network_arch", "mlp"),
        "source_environment_version": source_version,
        "target_environment_version": target_version,
        "source_action_space_n": source_n,
        "target_action_space_n": target_n,
        "reset_prefixes": reset_prefixes,
        "scalar_conversion": list(conversion) if conversion else None,
        "copied": len(copied),
        "extended": extended,
        "target_any": bool(target_any),
        "reset": reset_keys,
        "kept_fresh": kept_fresh,
        "folded": folded,
        "remapped": remapped,
        "type_rows_from_ids": type_rows_from_ids,
        "source_observation_dim": src_layout.expected_obs_dim,
        "target_observation_dim": tgt_layout.expected_obs_dim,
        "unused_source_keys": sorted(set(source) - used_source),
    }


def format_report(report: dict) -> Iterable[str]:
    yield (f"[INIT_FROM] {report['path']} (sha256 {report['sha256'][:12]}...) "
           f"{report['source_environment_version']} -> {report['target_environment_version']}")
    yield (f"[INIT_FROM] copied={report['copied']} extended={len(report['extended'])} "
           f"reset={len(report['reset'])} kept_fresh={len(report['kept_fresh'])} "
           f"unused_source={len(report['unused_source_keys'])}")
    features = [k for k in report["extended"] if k.endswith("action_feature_encoder.0.weight")]
    grown = [k for k in report["extended"] if k.endswith(("spatial_backbone.head.0.weight", "tribe_guess_head.0.weight"))
             and report.get("target_any")]
    ids = [k for k in report["extended"] if k not in features and k not in grown]
    if grown:
        yield f"[INIT_FROM] {ANY_ARCH}: input columns grown (new ones start at zero weight): {grown}"
    if ids:
        yield (f"[INIT_FROM] action ids {report['source_action_space_n']} -> {report['target_action_space_n']}: "
               f"first rows copied for {ids}")
    if features:
        yield f"[INIT_FROM] legal-action features grown (new ones start at zero weight): {features}"
    if report.get("remapped"):
        yield (f"[INIT_FROM] observation {report['source_observation_dim']} -> {report['target_observation_dim']}: "
               f"input layers remapped (new inputs start at zero weight): {report['remapped']}")
    if report.get("type_rows_from_ids"):
        yield f"[INIT_FROM] composed action types seeded from per-id embeddings: {report['type_rows_from_ids']}"
    if report["scalar_conversion"]:
        yield f"[INIT_FROM] folded legacy-scalar scaling {report['scalar_conversion']} into {report['folded']}"
    for name in ("reset", "kept_fresh", "unused_source_keys"):
        if report[name]:
            yield f"[INIT_FROM] {name}: {report[name]}"
