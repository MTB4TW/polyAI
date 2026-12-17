"""A faster, bit-exact encoder for translated polybots turns (POLYVISION_FAST_ENCODER, default on).

`WrapperEncoder.encode` / `.array` (polybots_env.py) run the Tribes wrapper's own code on the observation and
legal-action dicts that tools/arena_bot.translate builds: `_build_action_mask_and_mapping`,
`_build_legal_action_features_padded` and `_dict_to_array`. That code is written for any Java observation; for the
search's rollouts it is the main Python cost after the network. This module computes the same arrays with fewer
numpy temporaries, one pass over the units, board arrays read once per observation and shared between the
observation vector and the legal-action features, and the per-action feature rows without the wrapper's generic
helper chain.

Exactness. Every output is the slow path's, value for value (np.array_equal; tools/check_fast_paths.py
check-encoder and tools/tests/test_fast_encoder.py check it): the same floating-point operations in the same order
(each observation value is rounded to float32 once, from the same float64 value), and the wrapper's own methods
wherever an action or observation leaves the shape translate produces. Anything this module does not handle --
another observation layout (fog memory, unit status), a malformed board, the wrapper's debug / equivalence /
profiling modes -- returns None and the caller runs the slow path, which also raises the slow path's own errors.

The slow path stays as it was: POLYVISION_FAST_ENCODER=0 runs it alone.

The coach-v1 interface (the extra polybots inputs, POLYVISION_POLYBOTS_EXTRA=1, and the extra action families,
POLYVISION_COMBAT_EXTRA_ACTIONS) is opt-in on top of that: POLYVISION_FAST_ENCODER_EXTRA=1 (default off) lets this
module encode such a wrapper too. It places the extra block that polybots_extra.attach put in the obs dict (planes,
scalars and the 110 legal columns) exactly where the wrapper's `_dict_to_array` / `_append_polybots_extra_features`
put it; the extra families take the wrapper's own canonicalizer and feature methods. Unset, such a wrapper takes the
slow path as before. tools/tests/test_fast_encoder_coach.py checks parity on coach-v1 games.
"""

from __future__ import annotations

import os
import re
from typing import Optional

import numpy as np

from pol_env.Tribes.py.environment_contract import (
    MAX_OWNED_CITIES,
    NUM_BUILDING_CHANNELS,
    NUM_UNIT_TYPE_CHANNELS,
    TECHNOLOGY_ORDER,
    encode_owned_city_slots,
    extract_owned_cities,
    observation_layout,
)

FAST_ENCODER_ENV_VAR = "POLYVISION_FAST_ENCODER"
# Opt-in (default off): the fast path also for a wrapper with the extra polybots inputs / extra action families.
FAST_ENCODER_EXTRA_ENV_VAR = "POLYVISION_FAST_ENCODER_EXTRA"

_CITY_RE = re.compile(r"by city\s+(-?\d+)")
_INT = int


# How often each fast part ran, and how often it handed back to the slow path (tools/check_fast_paths.py reports
# them, so an equivalence check cannot pass by falling back everywhere).
STATS = {"mapping": [0, 0], "features": [0, 0], "obs": [0, 0], "array": [0, 0]}


def count(part: str, ok: bool):
    STATS[part][0 if ok else 1] += 1


def fast_encoder_enabled(environ=None) -> bool:
    environ = os.environ if environ is None else environ
    return str(environ.get(FAST_ENCODER_ENV_VAR, "1")).strip().lower() not in ("0", "false", "off", "no")


def fast_encoder_extra_enabled(environ=None) -> bool:
    """POLYVISION_FAST_ENCODER_EXTRA=1: the fast path also encodes the coach-v1 interface (default off)."""
    environ = os.environ if environ is None else environ
    return str(environ.get(FAST_ENCODER_EXTRA_ENV_VAR, "0")).strip().lower() in ("1", "true", "on", "yes")


def wrapper_supported(w) -> bool:
    """The wrapper settings the fast path reproduces (others: the slow path)."""
    if getattr(w, "_profile_sps_enabled", False) or getattr(w, "_feature_equiv_check_enabled", False):
        return False
    # the extra polybots inputs (CHANGELOG 117: their planes, scalars and legal columns) and extra action families:
    # only with POLYVISION_FAST_ENCODER_EXTRA=1 (opt-in); otherwise an extras checkpoint takes the slow path
    if (getattr(w, "POLYBOTS_EXTRA", False) or getattr(w, "EXTRA_ACTIONS", ()) or getattr(w, "FULL_GAME", False)) \
            and not fast_encoder_extra_enabled():
        return False
    # the combat tribe inputs (CHANGELOG 123) are not written here either: a tribe-input checkpoint takes the slow path
    if getattr(w, "TRIBE_INPUTS", False):
        return False
    if getattr(w, "_filter_equiv_check_enabled", False):
        return False
    # the slow path's village-coordinate validation can print (debug info mode) or raise (strict)
    if os.environ.get("POLYVISION_STRICT_COORD_ASSERT", "0").lower() in ("1", "true", "yes", "on"):
        return False
    if getattr(w, "_info_mode", None) == "debug":
        return False
    # Outside those modes the validation only collects issues, over the obs and the wrapper's
    # _current_legal_actions (plain dicts: nothing in it can fail), unless that list is empty: then it asks
    # tribes_env.list_actions() over Py4J, which could raise where the fast path would not. Leave that to the slow path.
    legal = getattr(w, "_current_legal_actions", None)
    if not (isinstance(legal, list) and len(legal) > 0 and all(isinstance(a, dict) for a in legal)):
        return False
    return True


# --- encoder copies ----------------------------------------------------------------------------------------------

# Pure memo caches of the wrapper (TribesGymWrapper._static_legal_action_feature_entry and
# _get_cached_move_action_meta): an entry is used only when the action's full signature (values and types) and the
# catalog match, and the cached rows are copied before use, so a copy may share them.
SHARED_MEMO_ATTRS = frozenset({"_feature_static_row_cache", "_feature_action_meta_cache"})


def opponent_view(wrapper):
    """combat_selfplay.OpponentView(wrapper).view, sharing SHARED_MEMO_ATTRS instead of deep-copying them."""
    import copy

    from pol_env.Tribes.py.combat_selfplay import _SHARED_ATTRS

    view = copy.copy(wrapper)
    for name, value in vars(wrapper).items():
        if name in _SHARED_ATTRS or name in SHARED_MEMO_ATTRS:
            continue
        if isinstance(value, (dict, list, set)):
            setattr(view, name, copy.deepcopy(value))
        elif isinstance(value, np.ndarray):
            setattr(view, name, value.copy())
    view._controlled_tribe_id = 0
    return view


# --- board arrays, read once per observation ---------------------------------------------------------------------

class Board:
    """The observation's board arrays (as the slow path reads them) and per-observation lookups."""

    __slots__ = ("obs", "width", "height", "n", "terrain", "fog", "city_id", "units", "unit_rows", "ok", "_villages")

    def __init__(self, w, obs):
        self.obs = obs
        self.ok = False
        if not isinstance(obs, dict):
            return
        board = obs.get("board", {})
        dims = w._board_dimensions_from_obs(obs)
        if dims is None or not isinstance(board, dict):
            return
        self.width, self.height = int(dims[0]), int(dims[1])
        self.n = self.width * self.height
        terrain = np.asarray(board.get("terrain", []), dtype=np.int16)
        city_id = np.asarray(board.get("cityID", []), dtype=np.int64)
        if terrain.shape != (self.width, self.height) or city_id.shape != (self.width, self.height):
            return
        self.terrain, self.city_id = terrain, city_id
        self.fog = terrain == 7
        units = obs.get("unit", {})
        if not isinstance(units, dict):
            return
        rows = []
        for key, u in units.items():
            if type(u) is not dict:
                return
            g = u.get
            x, y, t, tribe, home = g("x", -1), g("y", -1), g("type", -1), g("tribeId", -1), g("cityID", -1)
            if type(x) is not int or type(y) is not int or type(t) is not int or type(tribe) is not int \
                    or type(home) is not int:
                return  # the slow path's int() conversions decide; let it run
            rows.append((key, x, y, t, tribe, home, u))
        self.units = units
        self.unit_rows = rows
        self._villages = None
        self.ok = True

    def villages(self) -> set:
        """TribesGymWrapper._scan_visible_uncaptured_villages: village terrain (4), no city id, no city actor there.
        (Its _validate_visible_uncaptured_villages only prints in debug info mode or raises in strict mode, which
        wrapper_supported sends to the slow path.)"""
        if self._villages is not None:
            return self._villages
        cand = (self.terrain == 4) & (self.city_id == -1)
        villages = set()
        if cand.any():
            occupied = set()
            city_map = self.obs.get("city", {})
            if isinstance(city_map, dict):
                for c in city_map.values():
                    if not isinstance(c, dict):
                        continue
                    try:
                        cx = int(c.get("x", -1))
                        cy = int(c.get("y", -1))
                    except Exception:
                        continue
                    if cx >= 0 and cy >= 0:
                        occupied.add((cx, cy))
            for x, y in zip(*np.nonzero(cand)):
                xy = (int(x), int(y))
                if xy not in occupied:
                    villages.add(xy)
        self._villages = villages
        return villages


# --- legal ids (TribesGymWrapper._build_action_mask_and_mapping) --------------------------------------------------

_MOVE_RE = re.compile(r"by unit\s+(-?\d+).*?\bto\s+(-?\d+)\s*:\s*(-?\d+)", flags=re.IGNORECASE)
_UNIT_RE = re.compile(r"by unit\s+(-?\d+)", flags=re.IGNORECASE)


def _parse_move(w, repr_s: str):
    """w._parse_move_unit_and_dest_from_action_repr (its fallback when the main pattern does not match)."""
    m = _MOVE_RE.search(repr_s)
    if m is not None:
        return int(m.group(1)), int(m.group(2)), int(m.group(3))
    return w._parse_move_unit_and_dest_from_action_repr(repr_s)


def _parse_unit(repr_s: str):
    m = _UNIT_RE.search(repr_s)
    return int(m.group(1)) if m is not None else None


def _lean_gid(cat, a, t):
    """The catalog id of the commonest actions when every field the canonicalizer reads is an int (then it reads
    nothing else); None: let w._canonicalize_action_to_global_id decide."""
    if t == "END_TURN":
        return cat.id_end_turn()
    if t == "MOVE" or t == "ATTACK":
        g = a.get
        sx, sy, dx, dy = g("src_x"), g("src_y"), g("dst_x"), g("dst_y")
        if type(sx) is int and type(sy) is int and type(dx) is int and type(dy) is int:
            src, dst = cat.tile_id(sx, sy), cat.tile_id(dx, dy)
            return cat.id_move(src, dst) if t == "MOVE" else cat.id_attack(src, dst)
    return None


def legal_mapping(w, legal, obs, board: Board):
    """(id_to_raw, queued village-capture unit ids) as `w._build_action_mask_and_mapping(legal, obs=obs)` and the
    filter it runs leave them (the 93,454-entry mask and the diagnostics, which the encoder does not use, are not
    built), or None for the slow path (which also raises on a collision or an action it cannot canonicalize)."""
    if w._catalog is None or not isinstance(legal, list) or not board.ok:
        return None
    width, height = board.width, board.height
    rules_off = getattr(w, "RULES_OFF", frozenset())
    allowed_types = w.ALLOWED_ACTION_TYPES
    wall_mask = "city_wall_mask" not in rules_off
    fishing_mask = getattr(w, "_current_map_type", "DRYLANDS") == "DRYLANDS" and "fishing_mask" not in rules_off \
        and not getattr(w, "FULL_GAME", False)  # the full game has no Fishing mask (CHANGELOG 185)
    rg_filter = bool(w._resource_gather_upgrade_filter_enabled)
    allowed, types = [], {}
    for idx, a in enumerate(legal):
        a_type = str(a.get("type", "")).upper()
        if a_type not in allowed_types:
            continue
        if a_type == "LEVEL_UP" and wall_mask and w._resolve_action_levelup_choice(a) == "CITY_WALL":
            continue
        if fishing_mask and a_type == "RESEARCH_TECH" and w._resolve_action_tech_type(a) == "FISHING":
            continue
        if a_type == "MOVE":
            parsed = _parse_move(w, str(a.get("repr", "")))
            if parsed is None or not (0 <= int(parsed[1]) < width and 0 <= int(parsed[2]) < height):
                continue
        if a_type == "RESOURCE_GATHERING" and rg_filter and not w._is_resource_gather_legal_for_upgrade(a, legal, obs):
            continue
        allowed.append(idx)

    village_rules = {"village_capture_freeze", "village_forced_moves", "village_progress_moves"} - rules_off
    queued = set()
    if w._get_city_count(obs) < 2 and allowed and village_rules:
        villages = board.villages()
        units = board.units

        def own_unit(uid):
            u = units.get(str(uid), None)
            return u if isinstance(u, dict) and int(u.get("tribeId", -1)) == 0 else None

        def capture_of_village(a):  # _is_capture_of_village
            try:
                r = str(a.get("repr", ""))
                if "VILLAGE" not in r.upper():
                    return False
                uid = _parse_unit(r)
                if uid is None:
                    return False
                u = own_unit(uid)
                if u is None:
                    return False
                ux, uy = int(u.get("x", -1)), int(u.get("y", -1))
                if ux < 0 or uy < 0:
                    return False
                return (ux, uy) in villages
            except Exception:
                return False

        forced_caps = [i for i in allowed if legal[i].get("type") == "CAPTURE" and capture_of_village(legal[i])]
        if forced_caps and "village_capture_freeze" in village_rules:
            frozen = set()
            for i in forced_caps:
                u = _parse_unit(str(legal[i].get("repr", "")))
                if u is not None:
                    frozen.add(int(u))
            queued = set(frozen)
            kept = []
            for i in allowed:
                a = legal[i]
                if a.get("type") not in ("MOVE", "CAPTURE"):
                    kept.append(i)
                    continue
                u = _parse_unit(str(a.get("repr", "")))
                if u is None or int(u) not in frozen:
                    kept.append(i)
            if kept:
                allowed = kept
            else:
                end = next((i for i, a in enumerate(legal) if a.get("type") == "END_TURN"), None)
                allowed = [end] if end is not None else []
        if not forced_caps:
            forced_moves = []
            if villages:
                for i in allowed:
                    a = legal[i]
                    if a.get("type") != "MOVE":
                        continue
                    parsed = _parse_move(w, str(a.get("repr", "")))  # _is_move_to_visible_uncaptured_village
                    if parsed is None:
                        continue
                    uid, dx, dy = parsed
                    u = units.get(str(uid), None)
                    if not isinstance(u, dict) or int(u.get("tribeId", -1)) != 0:
                        continue
                    if 0 <= int(dx) < width and 0 <= int(dy) < height and (int(dx), int(dy)) in villages:
                        forced_moves.append(i)
            if forced_moves:
                if "village_forced_moves" in village_rules:
                    allowed = forced_moves
            elif villages and "village_progress_moves" in village_rules:
                closest, _pos, _dist = w._closest_owned_unit_to_targets(obs, set(villages))
                progress = []
                if closest is not None:
                    for i in allowed:
                        a = legal[i]
                        if str(a.get("type", "")).upper() != "MOVE":
                            continue
                        if w._is_move_reducing_distance_to_targets(a, obs, closest, set(villages)):
                            progress.append(i)
                if progress:
                    allowed = progress
    if "unit2_backtrack" not in rules_off:
        allowed = w._apply_t1_t2_unit2_backtrack_mask(allowed, legal, obs)

    cat = w._catalog
    id_to_raw = {}
    for raw in allowed:
        a = legal[raw]
        t = str(a.get("type", "UNKNOWN")).upper()
        gid = _lean_gid(cat, a, t)
        if gid is None:
            gid, _reason = w._canonicalize_action_to_global_id(a, obs)
            if gid is None:
                return None  # the slow path raises (uncanonicalized legal action)
        if gid in id_to_raw and id_to_raw[gid] != raw:
            return None  # the slow path raises (global-id collision)
        id_to_raw[int(gid)] = int(raw)
    return id_to_raw, queued


# --- the observation vector (TribesGymWrapper._dict_to_array) -----------------------------------------------------

_LAYOUTS = {}


def _layout(w, width, height):
    # the arguments of the wrapper's own observation_layout call in _dict_to_array
    key = (width, height, getattr(w, "RULES_VERSION", None), getattr(w, "FOG_MEMORY", None),
           getattr(w, "UNIT_STATUS", None), bool(getattr(w, "POLYBOTS_EXTRA", False)))
    lay = _LAYOUTS.get(key)
    if lay is None:
        lay = _LAYOUTS[key] = observation_layout(*key)
    return lay


def _unit_status_cells(w, b: Board, start: int, controlled: int, fog_flat):
    """(flat index, value) of TribesGymWrapper._unit_status_channels, in its order (planes HP fraction, HP / 40,
    veteran, can move, can attack; units in dict order, a later unit overwriting an earlier one), or None for the
    slow path (a unit field it would convert differently, or the maxHP error it raises)."""
    from pol_env.Tribes.py.environment_contract import UNIT_STATUS_CHANNELS, UNIT_STATUS_HP_SCALE

    if tuple(UNIT_STATUS_CHANNELS) != ("unit_hp_fraction", "unit_hp_absolute", "unit_veteran", "unit_can_move",
                                       "unit_can_attack"):
        return None
    width, height, n = b.width, b.height, b.n
    can_move, can_attack = w.UNIT_CAN_MOVE_STATUSES, w.UNIT_CAN_ATTACK_STATUSES
    out = []
    for _key, x, y, _t, tribe, _home, u in b.unit_rows:
        hp_raw, max_raw = u.get("currentHP", 0), u.get("maxHP", 0) or 0
        if type(hp_raw) not in (int, float) or type(max_raw) not in (int, float):
            return None
        if not (0 <= x < width and 0 <= y < height) or fog_flat[x * height + y]:
            continue
        hp, max_hp = float(hp_raw), float(max_raw)
        if max_hp <= 0:
            return None  # the slow path raises ObservationContractError
        cell = start + x * height + y
        out.append((cell, min(hp / max_hp, 1.0)))
        out.append((cell + n, hp / UNIT_STATUS_HP_SCALE))
        out.append((cell + 2 * n, 1.0 if u.get("isVeteran") else 0.0))
        if tribe == controlled:
            st = str(u.get("status", "FRESH"))
            out.append((cell + 3 * n, 1.0 if st in can_move else 0.0))
            out.append((cell + 4 * n, 1.0 if st in can_attack else 0.0))
    return out


def _np_mean(values) -> float:
    """float(np.mean(values)) for a short list of Python numbers: numpy's pairwise sum adds fewer than 8 values one
    by one from the left (then divides by the count), so a left-to-right sum is the same number; 8 or more use 8
    partial sums, so those go to np.mean itself."""
    n = len(values)
    if n >= 8:
        return float(np.mean(values))
    total = 0.0
    for v in values:
        total += float(v)
    return total / n


def _pbx_block(obs, key, n):
    """TribesGymWrapper._polybots_extra_block(obs, key, n): the extra polybots values polybots_extra.attach put in the
    obs dict (as float32, flat), None when the obs has none (the slow path's zeros: `out` is already zero), or
    False where the slow path raises (a block of another size)."""
    from pol_env.Tribes.py.polybots_extra import PBX_OBS_KEY

    block = obs.get(PBX_OBS_KEY) if isinstance(obs, dict) else None
    if block is None:
        return None
    arr = np.asarray(block[key], dtype=np.float32).reshape(-1)
    if arr.shape[0] != int(n):
        return False
    return arr


def _diplomacy_scalars(obs, controlled_tribe, effective_techs):
    """TribesGymWrapper._diplomacy_scalars (the same code without the method lookups)."""
    from pol_env.Tribes.py.environment_contract import (
        DIPLOMACY_MAX_TRIBES, DIPLOMACY_RELATION_FEATURES, DIPLOMACY_TECHNOLOGIES,
    )

    out = [1.0 if t in effective_techs else 0.0 for t in DIPLOMACY_TECHNOLOGIES]
    tribes_info = obs.get("tribes", {}) if isinstance(obs, dict) else {}
    me = tribes_info.get(str(int(controlled_tribe)), {}) if isinstance(tribes_info, dict) else {}
    rel = me.get("diplomacy", {}) if isinstance(me, dict) else {}
    rel_ok = isinstance(rel, dict)
    controlled = int(controlled_tribe)
    for tribe_id in range(DIPLOMACY_MAX_TRIBES):
        for feature in DIPLOMACY_RELATION_FEATURES:
            values = rel.get(feature, []) if rel_ok else []
            flag = bool(values[tribe_id]) if tribe_id < len(values) and tribe_id != controlled else False
            out.append(1.0 if flag else 0.0)
    return out


def obs_vector(w, obs, board: Optional[Board] = None) -> Optional[np.ndarray]:
    """`w._dict_to_array(obs)` as float32 (what WrapperEncoder returns), or None for the slow path."""
    b = board if board is not None else Board(w, obs)
    if not b.ok:
        return None
    width, height, n = b.width, b.height, b.n
    lay = _layout(w, width, height)
    if lay.fog_memory_end > lay.fog_memory_start:
        return None
    board = obs.get("board", {})
    road_raw = np.asarray(board.get("road", []), dtype=np.float32)
    building_raw = np.asarray(board.get("building", []), dtype=np.int16)
    resource_raw = np.asarray(board.get("resource", []), dtype=np.int16)
    if road_raw.shape != (width, height) or building_raw.shape != (width, height) \
            or resource_raw.shape != (width, height):
        return None
    fog = b.fog
    combat = bool(getattr(w, "_is_combat_mode", False))
    controlled = int(getattr(w, "_controlled_tribe_id", 0))
    out = np.zeros(lay.expected_obs_dim, dtype=np.float32)

    # 1. terrain
    out[lay.terrain_start:lay.terrain_end] = b.terrain.reshape(-1)
    fog_flat = fog.reshape(-1).tolist()

    # 2. unit types (+1 own / -1 enemy in combat), 4. home cities, 6b. Cloak / Dagger: one pass over the units
    us = lay.unit_types_start
    hs = lay.unit_home_city_start
    diplomacy = lay.diplomacy_units_end > lay.diplomacy_units_start
    ds = lay.diplomacy_units_start
    dip_keys = {}
    if diplomacy:
        from pol_env.Tribes.py.environment_contract import DIPLOMACY_UNIT_TYPES

        dip_keys = {int(w.DIPLOMACY_UNIT_TYPE_KEYS[name]): i for i, name in enumerate(DIPLOMACY_UNIT_TYPES)}

    # 3. owned cities and their slots (extract_owned_cities raises on a malformed city: the slow path would too)
    canonical = extract_owned_cities(obs, tribe_id=controlled)
    slot_of_xy = {}
    for i, c in enumerate(canonical):
        slot_of_xy.setdefault((c.x, c.y), i)
    city_dict = obs.get("city", {})
    city_actor_to_slot = {}
    if isinstance(city_dict, dict):
        for raw_id, c_info in city_dict.items():
            if not isinstance(c_info, dict):
                continue
            try:
                if int(c_info.get("tribeID", -1)) != controlled:
                    continue
                cx = int(c_info.get("x", -1))
                cy = int(c_info.get("y", -1))
                slot = slot_of_xy.get((cx, cy))
                if slot is not None:
                    city_actor_to_slot[int(raw_id)] = slot
            except Exception:
                continue

    unit_assign = []   # (flat index, value), in the slow path's order per plane block
    home_assign = []
    dip_assign = []
    for _key, x, y, t, tribe, home, u in b.unit_rows:
        if not (0 <= x < width and 0 <= y < height):
            continue
        cell = x * height + y
        if fog_flat[cell]:
            continue
        if 0 <= t < NUM_UNIT_TYPE_CHANNELS:
            enemy = combat and tribe != controlled
            unit_assign.append((us + t * n + cell, -1.0 if enemy else 1.0))
        if tribe == controlled and home != -1:
            slot = city_actor_to_slot.get(home)
            if slot is None:
                return None  # the slow path raises ObservationContractError
            if slot < MAX_OWNED_CITIES:
                home_assign.append((hs + slot * n + cell, 1.0))
        if diplomacy:
            k = dip_keys.get(t)
            if k is not None:
                if tribe == controlled:
                    v = 0.5 if bool(u.get("hidden", False)) else 1.0
                else:
                    v = -1.0
                dip_assign.append((ds + k * n + cell, v))
    # 6d. unit status (POLYVISION_UNIT_STATUS=1): _unit_status_channels
    if lay.unit_status_end > lay.unit_status_start:
        status = _unit_status_cells(w, b, lay.unit_status_start, controlled, fog_flat)
        if status is None:
            return None
        dip_assign.extend(status)

    cells = {}  # later units overwrite earlier ones on a tile, as the slow path's loops do
    for idx, v in unit_assign:
        cells[idx] = v
    for idx, v in home_assign:
        cells[idx] = v
    for idx, v in dip_assign:
        cells[idx] = v
    if cells:
        out[list(cells)] = list(cells.values())

    # 3. territory: own city slots +1, (combat) enemy territory -1 in the first plane
    ts = lay.city_territory_start
    visible_cid = np.where(fog, -1, b.city_id)
    territory = out[ts:ts + MAX_OWNED_CITIES * n].reshape(MAX_OWNED_CITIES, width, height)
    seen = visible_cid[visible_cid != -1]
    if seen.size:
        for cid in np.unique(seen).tolist():
            if cid in city_actor_to_slot:
                slot = city_actor_to_slot[cid]
                if slot < MAX_OWNED_CITIES:
                    territory[slot][visible_cid == cid] = 1.0
                continue
            owner = (city_dict.get(str(cid), {}) or {}).get("tribeID", -1)
            if combat and int(owner) != controlled:
                territory[0][visible_cid == cid] = -1.0
                continue
            return None  # unmapped territory: the slow path raises

    # 6e. the extra polybots planes (POLYVISION_POLYBOTS_EXTRA=1), copied as the slow path copies them
    if lay.polybots_extra_end > lay.polybots_extra_start:
        planes = _pbx_block(obs, "planes", lay.polybots_extra_end - lay.polybots_extra_start)
        if planes is False:
            return None
        if planes is not None:
            out[lay.polybots_extra_start:lay.polybots_extra_end] = planes

    # 5. roads
    road = (road_raw > 0.5)
    road[fog] = False
    out[lay.road_start:lay.road_end] = road.reshape(-1)

    # 6. buildings (one-hot, visible tiles)
    visible_b = np.where(fog, -1, building_raw).reshape(-1)
    cells = np.flatnonzero((visible_b >= 0) & (visible_b < NUM_BUILDING_CHANNELS))
    if cells.size:
        bplanes = out[lay.buildings_start:lay.buildings_end].reshape(NUM_BUILDING_CHANNELS, n)
        bplanes[visible_b[cells].astype(np.int64), cells] = 1.0

    # 6. resources
    resource_arr = np.array(resource_raw, copy=True)
    resource_arr[fog] = -1
    resource_norm = np.clip((resource_arr.astype(np.float32) + 1.0) / 8.0, 0.0, 1.0)
    resource_norm[fog] = 0.0
    out[lay.resource_start:lay.resource_end] = resource_norm.reshape(-1)

    # 7.-11. scalars: the slow path's expressions, rounded to float32 once
    tribes_info = obs.get("tribes", {})
    tribe0 = tribes_info.get(str(controlled), {}) if isinstance(tribes_info, dict) else {}
    legacy = [
        float(tribe0.get("star", 0)),
        float(tribe0.get("score", 0)),
        float(len(tribe0.get("citiesID", []))),
        float(tribe0.get("nKills", 0)),
        float(obs.get("tick", 0)),
        float(obs.get("activeTribeID", 0)),
    ]
    if combat:
        legacy = [v / s for v, s in zip(legacy, w.COMBAT_LEGACY_SCALAR_SCALES)]
    scal = legacy

    def clip(v, lo, hi):
        return min(max(v, lo), hi)

    current_stars = float(w._get_bardur_stars(obs))
    current_spt = float(w._compute_bardur_spt(obs))
    turn_count = float(getattr(w, "_turn_count", 0))
    max_turns = float(max(1, int(getattr(w, "MAX_TURNS", 10))))
    city_count = len(canonical)
    city_levels = [c.level for c in canonical]
    city_progress = []
    ready_count = 0
    for c in canonical:
        denom = max(1, c.population_need)
        city_progress.append(clip(float(c.population) / float(denom), 0.0, 1.0))
        if c.population >= c.population_need:
            ready_count += 1
    avg_city_level = _np_mean(city_levels) if city_levels else 0.0
    max_city_level = float(max(city_levels)) if city_levels else 0.0
    mean_upgrade_progress = _np_mean(city_progress) if city_progress else 0.0
    max_upgrade_progress = float(max(city_progress)) if city_progress else 0.0
    upgrade_ready_frac = float(ready_count / max(1, city_count))
    scal.extend([
        clip(current_stars / 50.0, 0.0, 1.0),
        clip(current_spt / 30.0, 0.0, 1.0),
        clip(turn_count / max_turns, 0.0, 1.0),
        clip((max_turns - turn_count) / max_turns, 0.0, 1.0),
        clip((max_turns - turn_count + 1.0) / max_turns, 0.0, 1.0),
        clip(float(city_count) / 6.0, 0.0, 1.0),
        clip(avg_city_level / 5.0, 0.0, 1.0),
        clip(max_city_level / 5.0, 0.0, 1.0),
        clip(mean_upgrade_progress, 0.0, 1.0),
        clip(max_upgrade_progress, 0.0, 1.0),
        clip(upgrade_ready_frac, 0.0, 1.0),
        1.0 if ready_count > 0 else 0.0,
    ])
    effective_techs = w._get_effective_researched_techs(obs, tribe_id=controlled)
    scal.extend([1.0 if t in effective_techs else 0.0 for t in TECHNOLOGY_ORDER])
    scal.extend(encode_owned_city_slots(canonical, width=width, height=height))
    if lay.diplomacy_scalar_end > lay.diplomacy_scalar_start:
        scal.extend(_diplomacy_scalars(obs, controlled, effective_techs))
    if lay.fog_scalar_end > lay.fog_scalar_start:
        return None
    scal_end = lay.polybots_extra_scalar_start  # == expected_obs_dim without the extra inputs
    if lay.legacy_scalar_start + len(scal) != scal_end:
        return None
    out[lay.legacy_scalar_start:scal_end] = scal
    # 13. the extra polybots scalars
    if lay.polybots_extra_scalar_end > lay.polybots_extra_scalar_start:
        pbx = _pbx_block(obs, "scalars", lay.polybots_extra_scalar_end - lay.polybots_extra_scalar_start)
        if pbx is False:
            return None
        if pbx is not None:
            out[lay.polybots_extra_scalar_start:lay.polybots_extra_scalar_end] = pbx
    if lay.polybots_extra_scalar_end != lay.expected_obs_dim:
        return None
    return out


# --- legal-action features (TribesGymWrapper._build_legal_action_features_padded) --------------------------------

class FeatureContext:
    """`w._build_feature_step_context(obs)`, from the shared board arrays; the arrays as nested lists (cheaper to
    index one cell at a time)."""

    __slots__ = ("dims", "width", "height", "reveal1", "reveal2", "mountain", "adj", "has_village", "village",
                 "dist", "bounds", "capital", "dist_norm", "unit_info", "ok")

    def __init__(self, w, obs, b: Board):
        self.ok = False
        if not b.ok:
            return
        width, height = b.width, b.height
        if width <= 0 or height <= 0:
            return
        self.dims = (width, height)
        self.width, self.height = width, height
        terrain = b.terrain
        fog = b.fog
        self.mountain = (terrain == 3).tolist()
        self.dist_norm = float(max(width, height)) if max(width, height) > 0 else 1.0
        fog_i16 = fog.astype(np.int16)
        r1, r2 = w._window_counts_r1_r2(fog_i16)
        self.adj = (r1 - fog_i16).tolist()
        self.reveal1, self.reveal2 = r1.tolist(), r2.tolist()

        villages = b.villages()
        self.has_village = len(villages) > 0
        vm = np.zeros((width, height), dtype=np.bool_)
        for vx, vy in villages:
            vm[vx, vy] = True
        self.village = vm.tolist()
        self.dist = None
        if self.has_village:
            vv = np.asarray(list(villages), dtype=np.int64).reshape(-1, 2)
            xs = np.arange(width, dtype=np.int64)[:, None, None]
            ys = np.arange(height, dtype=np.int64)[None, :, None]
            self.dist = (np.abs(xs - vv[:, 0]) + np.abs(ys - vv[:, 1])).min(axis=2).astype(np.int16).tolist()

        bounds = np.zeros((width, height), dtype=np.bool_)
        city_map = obs.get("city", {})
        if isinstance(city_map, dict):
            for city in city_map.values():
                if not isinstance(city, dict):
                    continue
                try:
                    if int(city.get("tribeID", -1)) != 0:
                        continue
                    cx = int(city.get("x", -1))
                    cy = int(city.get("y", -1))
                    bound = int(city.get("bound", -1))
                except Exception:
                    continue
                if cx < 0 or cy < 0 or bound < 0:
                    continue
                bounds[max(0, cx - bound):min(width, cx + bound + 1), max(0, cy - bound):min(height, cy + bound + 1)] = True
        self.bounds = bounds.tolist()
        self.capital = w._get_capital_position(obs, tribe_id=0)

        info = {}
        for key, x, y, t, _tribe, _home, _u in b.unit_rows:
            try:
                uid = int(key)
            except Exception:
                continue
            info[uid] = (x, y, t)
        self.unit_info = info
        self.ok = True


_MISSING = object()
_STATIC_ROWS: dict = {}  # (gid, field values, field types) -> (catalog, dim, a_type, row as float32)


def _static_row(w, gid: int, action):
    """(a_type, float32 row) of w._static_legal_action_feature_entry(gid, action), memoised on the same inputs (the
    action's TribesGymWrapper._STATIC_FEATURE_SIG_KEYS fields with their types, the catalog, the feature width)."""
    g = action.get
    m = _MISSING
    vals = (g("type", m), g("tech_type", m), g("resource_type", m), g("building_type", m), g("levelup_choice", m),
            g("repr", m), g("star_cost", m))
    key = (gid, vals, tuple(map(type, vals)))
    entry = _STATIC_ROWS.get(key)
    if entry is not None and entry[0] is w._catalog and entry[1] == w.ACTION_FEATURE_DIM:
        return entry[2], entry[3]
    a_type, row = w._static_legal_action_feature_entry(int(gid), action)
    row32 = np.asarray(row, dtype=np.float32)
    if len(_STATIC_ROWS) > 200_000:
        _STATIC_ROWS.clear()
    _STATIC_ROWS[key] = (w._catalog, w.ACTION_FEATURE_DIM, a_type, row32)
    return a_type, row32


def legal_features(w, ids, valid, id_to_raw, legal, obs, board: Optional[Board] = None) -> Optional[np.ndarray]:
    """`w._build_legal_action_features_padded(ids, valid, id_to_raw, legal, obs)`, or None for the slow path.

    Each row starts from the action's observation-independent columns (the wrapper's cached static row) and the
    other columns get the values `w._legal_action_feature_row` computes (Python floats, the same expressions),
    written into the float32 row (one rounding per value, as the slow path's np.asarray(rows, float32)). A column the
    slow path leaves at the static row's 0.0 may be written as 0.0 here."""
    if not wrapper_supported(w):
        return None
    if ids is None or valid is None or not isinstance(id_to_raw, dict) or not isinstance(legal, list):
        return None
    if tuple(type(w).LEGAL_ACTION_FEATURE_NAMES[i] for i in _DYNAMIC_CHECK) != _DYNAMIC_NAMES:
        return None  # another feature layout than the one written below
    b = board if board is not None else Board(w, obs)
    ctx = FeatureContext(w, obs, b)
    if not ctx.ok:
        return None
    dim = int(w.ACTION_FEATURE_DIM)
    features = np.zeros((int(w._max_legal_actions), dim), dtype=np.float32)
    ids_a = np.asarray(ids, dtype=np.int64).reshape(-1)
    valid_a = np.asarray(valid, dtype=bool).reshape(-1)
    max_slots = min(ids_a.shape[0], valid_a.shape[0], int(w._max_legal_actions))
    valid_slots = np.flatnonzero(valid_a[:max_slots]).tolist()
    slot_gids = ids_a[valid_slots].tolist() if valid_slots else []
    n_actions = len(legal)
    rb = _RowBuilder(w, obs, ctx)
    out_slots, statics = [], []
    for slot, gid in zip(valid_slots, slot_gids):
        raw = id_to_raw.get(gid, None)
        if raw is None or int(raw) < 0 or int(raw) >= n_actions:
            continue
        a_type, row32 = _static_row(w, gid, legal[int(raw)])
        out_slots.append(slot)
        statics.append(row32)
        rb(legal[int(raw)], gid, a_type, slot * dim)
    if out_slots:
        features[out_slots] = statics
        if rb.idx:
            flat = features.reshape(-1)
            flat[rb.idx] = np.asarray(rb.vals, dtype=np.float64)  # float64 -> float32: one rounding per value
    if getattr(w, "UNIT_STATUS", False):
        features = w._append_attack_outcome_features(features, ids, valid, id_to_raw, legal)
    if getattr(w, "POLYBOTS_EXTRA", False):
        features = _append_pbx_legal(w, features, ids_a, valid_a, id_to_raw, legal, obs)
    return features


def _append_pbx_legal(w, features, ids_a, valid_a, id_to_raw, legal, obs):
    """w._append_polybots_extra_features(features, ids, valid, id_to_raw, legal, obs): each valid slot's extra
    polybots legal columns (the last ones) are the row polybots_extra.attach gave its raw action; None where the slow
    path raises (rows of another shape)."""
    from pol_env.Tribes.py.environment_contract import UNIT_STATUS_ACTION_FEATURES
    from pol_env.Tribes.py.polybots_extra import PBX_OBS_KEY

    n_extra = len(w.LEGAL_ACTION_FEATURE_NAMES) - len(type(w).LEGAL_ACTION_FEATURE_NAMES) \
        - (len(UNIT_STATUS_ACTION_FEATURES) if getattr(w, "UNIT_STATUS", False) else 0)
    base = int(features.shape[1]) - n_extra
    block = obs.get(PBX_OBS_KEY) if isinstance(obs, dict) else None
    rows = None if block is None else np.asarray(block["legal"], dtype=np.float32)
    if rows is None or n_extra <= 0:
        return features
    if rows.ndim != 2 or rows.shape[1] != n_extra or rows.shape[0] != len(legal):
        return None  # the slow path raises ObservationContractError
    slots, raws = [], []
    for slot in np.flatnonzero(valid_a[: features.shape[0]]).tolist():
        raw = id_to_raw.get(int(ids_a[slot]))
        if raw is not None and 0 <= int(raw) < rows.shape[0]:
            slots.append(slot)
            raws.append(int(raw))
    if slots:
        features[slots, base:] = rows[raws]
    return features


# The columns _RowBuilder writes, by name (checked against the wrapper's LEGAL_ACTION_FEATURE_NAMES).
_DYNAMIC_CHECK = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 36, 41, 43, 46)
_DYNAMIC_NAMES = ("newly_revealed_tiles_if_move_norm", "adjacent_fog_count_after_move_norm", "adjacent_fog_delta_norm",
                  "is_zero_reveal_move", "target_contains_visible_uncaptured_village",
                  "has_visible_uncaptured_village", "distance_delta_to_nearest_visible_uncaptured_village_norm",
                  "is_immediate_backtrack", "target_inside_owned_city_bounds", "distance_from_capital_delta_norm",
                  "unit_type_warrior", "expected_population_delta_norm", "action_city_upgrade_ready_before",
                  "action_source_x_norm", "action_target_y_norm")


class _RowBuilder:
    """The observation-dependent columns of `w._legal_action_feature_row(action, obs, ctx, gid)`."""

    def __init__(self, w, obs, ctx: FeatureContext):
        self.w, self.obs, self.ctx = w, obs, ctx
        self.idx, self.vals = [], []  # flat feature index -> value (Python float)
        self.city_map = obs.get("city", {}) or {}
        self.reveal_clip = float(w.REVEAL_CLIP)
        self.adj_max = float(w.ADJ_FOG_MAX)
        self.max_x = max(1.0, float(ctx.dims[0] - 1))
        self.max_y = max(1.0, float(ctx.dims[1] - 1))
        self.prev_tiles = w._unit_previous_tiles

    def _city_id(self, action):
        """_resolve_action_city_id."""
        if "city_id" in action:
            v = action["city_id"]
            if type(v) is int:
                return v
            return self.w._resolve_action_city_id(action, self.obs)
        if "city_x" in action or "city_y" in action:
            return self.w._resolve_action_city_id(action, self.obs)
        r = str(action.get("repr", ""))
        if "by city" not in r:
            return None
        m = _CITY_RE.search(r)
        if m is None:
            return None
        try:
            return int(m.group(1))
        except Exception:
            return None

    def __call__(self, action, gid, a_type, base):
        """Queue the row's observation-dependent columns (flat indices base + column) and their values."""
        w, ctx = self.w, self.ctx
        I, V = self.idx, self.vals
        coords = None
        if a_type == "MOVE":
            g = action.get
            unit_id, src_x, src_y, dst_x, dst_y = g("unit_id"), g("src_x"), g("src_y"), g("dst_x"), g("dst_y")
            if type(unit_id) is int and type(src_x) is int and type(src_y) is int and type(dst_x) is int \
                    and type(dst_y) is int:
                # what _get_cached_move_action_meta and _extract_move_components return for these fields
                coords = (src_x, src_y, dst_x, dst_y)
            else:
                meta = w._get_cached_move_action_meta(gid, action)
                unit_id = meta.get("unit_id", None)
                src_x = meta.get("src_x", None)
                src_y = meta.get("src_y", None)
                dst_x = meta.get("dst_x", None)
                dst_y = meta.get("dst_y", None)
            uinfo = ctx.unit_info.get(int(unit_id), None) if unit_id is not None else None
            if (src_x is None or src_y is None) and uinfo is not None:
                sx, sy = int(uinfo[0]), int(uinfo[1])
                if sx >= 0 and sy >= 0:
                    src_x, src_y = sx, sy
            if dst_x is not None and dst_y is not None:
                width, height = ctx.width, ctx.height
                dx, dy = int(dst_x), int(dst_y)
                if 0 <= dx < width and 0 <= dy < height:
                    unit_type = int(uinfo[2]) if uinfo is not None else -1
                    if unit_type == 10:
                        revealed = int(ctx.reveal2[dx][dy])
                    else:
                        revealed = int(ctx.reveal2[dx][dy]) if ctx.mountain[dx][dy] else int(ctx.reveal1[dx][dy])
                    rc = self.reveal_clip
                    f1 = float(min(rc, max(0.0, float(revealed))) / max(1.0, rc))
                    am = self.adj_max
                    adj_after = int(ctx.adj[dx][dy])
                    f2 = float(min(am, max(0.0, float(adj_after))) / max(1.0, am))
                    adj_before = 0
                    src_in_bounds = False
                    if src_x is not None and src_y is not None:
                        sx, sy = int(src_x), int(src_y)
                        src_in_bounds = 0 <= sx < width and 0 <= sy < height
                        if src_in_bounds:
                            adj_before = int(ctx.adj[sx][sy])
                    f3 = float(min(max(float(adj_after - adj_before) / max(1.0, am), -1.0), 1.0))
                    f4 = 1.0 if revealed == 0 else 0.0
                    f5 = f7 = f8 = f9 = f10 = f11 = 0.0
                    f6 = 1.0 if ctx.has_village else 0.0
                    if ctx.has_village:
                        if ctx.village[dx][dy]:
                            f5 = 1.0
                        if src_in_bounds and ctx.dist is not None:
                            dist_before = int(ctx.dist[sx][sy])
                            dist_after = int(ctx.dist[dx][dy])
                            if dist_before >= 0 and dist_after >= 0:
                                dn = ctx.dist_norm if ctx.dist_norm > 0 else 1.0
                                f7 = float(min(max((float(dist_before) - float(dist_after)) / dn, -1.0), 1.0))
                    if unit_id is not None:
                        prev_tile = self.prev_tiles.get(int(unit_id), None)
                        if prev_tile is not None and (dx, dy) == (int(prev_tile[0]), int(prev_tile[1])):
                            f8 = 1.0
                        if uinfo is not None:
                            f11 = 1.0 if int(uinfo[2]) == 0 else 0.0
                    if ctx.bounds[dx][dy]:
                        f9 = 1.0
                    cap = ctx.capital
                    if cap is not None and src_x is not None and src_y is not None:
                        sx, sy = int(src_x), int(src_y)
                        cx, cy = int(cap[0]), int(cap[1])
                        before = abs(sx - cx) + abs(sy - cy)
                        after = abs(dx - cx) + abs(dy - cy)
                        dn = ctx.dist_norm if ctx.dist_norm > 0 else 1.0
                        f10 = float(min(max((float(after) - float(before)) / dn, -1.0), 1.0))
                    I.extend((base + 1, base + 2, base + 3, base + 4, base + 5, base + 6, base + 7, base + 8,
                              base + 9, base + 10, base + 11))
                    V.extend((f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11))

        # economy (_summarize_action_economy_expectation); all zero for an action of no city that is neither a
        # gathering nor a level-up (the static row's zeros stand)
        city_id = self._city_id(action)
        city_info = None
        if city_id is not None:
            ci = self.city_map.get(str(int(city_id)), None)
            city_info = ci if isinstance(ci, dict) else None
        if city_info is not None or a_type == "RESOURCE_GATHERING" or a_type == "LEVEL_UP":
            if city_info is not None:
                progress, ready, pop, pop_need = w._city_upgrade_progress_from_city_info(city_info)
            else:
                progress, ready, pop, pop_need = 0.0, False, 0, 0
            pop_delta = int(w._expected_population_delta_from_action(action)) if a_type == "RESOURCE_GATHERING" else 0
            spt_delta = float(w._expected_immediate_spt_delta_from_action(action)) if a_type == "LEVEL_UP" else 0.0
            makes = False
            if city_info is not None and not bool(ready):
                makes = int(int(pop) + int(pop_delta)) >= int(pop_need)
            is_claim = a_type == "LEVEL_UP"
            if is_claim:
                makes = False
            I.extend((base + 36, base + 37, base + 38, base + 39, base + 40, base + 41))
            V.extend((float(min(max(float(pop_delta) / 2.0, -1.0), 1.0)),
                      float(min(max(float(spt_delta) / 5.0, -1.0), 1.0)),
                      1.0 if makes else 0.0, 1.0 if is_claim else 0.0,
                      float(min(max(float(progress), 0.0), 1.0)), 1.0 if bool(ready) else 0.0))

        src_x, src_y, target_x, target_y = coords if coords is not None else w._extract_action_coordinates(action, self.obs)
        I.extend((base + 43, base + 44, base + 45, base + 46))
        V.extend((float(src_x / self.max_x) if src_x is not None else 0.0,
                  float(src_y / self.max_y) if src_y is not None else 0.0,
                  float(target_x / self.max_x) if target_x is not None else 0.0,
                  float(target_y / self.max_y) if target_y is not None else 0.0))
