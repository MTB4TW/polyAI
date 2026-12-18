"""Any board size for combat on polybots-engine (CHANGELOG 184; docs/tribes-maps/DESIGN.md section 2).

Opt-in: POLYVISION_ANY_SIZE=1 (combat only). With it off nothing here runs and nothing changes.

What it does
- Board sizes come from a configured mix, POLYVISION_POLYBOTS_SIZES="11,14:2,16" (size[:weight], weight 1 by default).
  The run's padded size P is the largest size of the mix. engine_fast holds one board size per Batch, so every engine
  Batch (a legacy env, or a slot-machine shard) owns one size: `assign_shard_sizes` splits the shards over the mix
  by weight (largest remainder, every size at least one shard).
- Catalog and layout per size without a JVM level: `sized_catalog` rebuilds the Tribes wrapper's GlobalActionCatalog
  at (W, H) with the same vocabulary and flags (it needs only W and H), and `sized_wrapper` is a copy of the one
  JVM-started 11x11 wrapper with that catalog, its action and observation spaces and fresh per-catalog caches; the
  JVM plays no game, so no level of that size is needed. `SizeSpec` (cached per catalog) holds the per-size action
  type table used for the integer legal columns and the global-id decode.
- `AnySizeEncoder` wraps the size's WrapperEncoder (the Tribes wrapper's own encoding, unchanged) and finishes every
  observation the any-size way:
  - the planes padded to P x P (x-major, cell x * P + y, zeros on padding), then one mask plane (1 on board tiles),
    then the wrapper's scalars unchanged, then ANY_SIZE_SCALARS (W/30, H/30, area/900, n_seats/4, map preset
    one-hot 6, turn/30, log1p(turn)/log(61) never clipped, and size-normalised copies of cities/6, score/1000,
    kills/10 that saturate on big boards; the old ones are kept);
  - each legal row gets three integer columns after its features: type_id (the action-type row, by name the same
    table at every size), src = x * H + y or -1, tgt or -1, from the same feature columns 43:47 and type table
    econ11's scorer read (so at 11x11 they equal spatial_any.derive_legal_columns exactly); padding rows get
    (0, -1, -1).
- Decisions per turn scale with the board: max(200, round(200 * area / 121)), as tools/arena_bot.turn_cap.

Unknown game ids are untouched here (the translation decides them); no rule data is read.
"""

from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from pol_env.Tribes.py import environment_contract as EC

ENGINE_SIZES = (8,) + tuple(range(11, 31))  # engine_fast: side 11 to 30, or 8 (nano)
BASE_DECISIONS_PER_TURN = 200
_COORDS = slice(43, 47)  # legal feature columns: source x, y, target x, y, each / (side - 1)


def any_size_enabled(environ=None) -> bool:
    return EC.resolve_any_size(environ)


# --- the size mix ---------------------------------------------------------------------------------------------------

def parse_sizes(raw) -> List[Tuple[int, float]]:
    """"11,14:2,16" -> [(11, 1.0), (14, 2.0), (16, 1.0)] (sorted by size, duplicates refused)."""
    out: Dict[int, float] = {}
    for part in str(raw or "").split(","):
        part = part.strip()
        if not part:
            continue
        size_s, _, weight_s = part.partition(":")
        size = int(size_s)
        weight = float(weight_s) if weight_s.strip() else 1.0
        if size not in ENGINE_SIZES:
            raise ValueError(f"{EC.ANY_SIZE_SIZES_ENV_VAR}: board side {size}; the engine takes 8 or 11 to 30")
        if not (weight > 0 and math.isfinite(weight)):
            raise ValueError(f"{EC.ANY_SIZE_SIZES_ENV_VAR}: weight of size {size} must be positive, got {weight_s!r}")
        if size in out:
            raise ValueError(f"{EC.ANY_SIZE_SIZES_ENV_VAR}: size {size} listed twice")
        out[size] = weight
    return sorted(out.items())


def size_mix(environ=None, default_size: int = 11) -> List[Tuple[int, float]]:
    """The run's size mix: POLYVISION_POLYBOTS_SIZES, else the one POLYVISION_POLYBOTS_SIZE (default 11)."""
    environ = os.environ if environ is None else environ
    mix = parse_sizes(environ.get(EC.ANY_SIZE_SIZES_ENV_VAR, ""))
    if mix:
        return mix
    return [(int(environ.get("POLYVISION_POLYBOTS_SIZE", default_size) or default_size), 1.0)]


def pad_size(mix) -> int:
    return max(int(s) for s, _ in mix)


def supported_sizes(mix) -> List[int]:
    return [int(s) for s, _ in mix]


def assign_shard_sizes(mix, shards: int) -> List[int]:
    """Board size of each of `shards` engine Batches: every size of the mix gets at least one, the rest go by weight
    (largest remainder, ties to the smaller size). Deterministic."""
    shards = int(shards)
    sizes = [int(s) for s, _ in mix]
    if shards < len(sizes):
        raise ValueError(f"a mix of {len(sizes)} board sizes {sizes} needs at least {len(sizes)} engine batches "
                         f"(shards); got {shards}")
    weights = np.array([float(w) for _, w in mix], dtype=np.float64)
    extra = shards - len(sizes)
    quota = weights / weights.sum() * extra
    counts = np.floor(quota).astype(int)
    rest = extra - int(counts.sum())
    order = sorted(range(len(sizes)), key=lambda i: (-(quota[i] - counts[i]), sizes[i]))
    for i in order[:rest]:
        counts[i] += 1
    out: List[int] = []
    for s, c in zip(sizes, counts):
        out += [s] * (1 + int(c))
    return out


def decisions_per_turn(width: int, height: Optional[int] = None, base: int = BASE_DECISIONS_PER_TURN) -> int:
    """The per-turn decision cap for a board: max(200, round(200 * area / 121)) (tools/arena_bot.turn_cap)."""
    height = int(width if height is None else height)
    return max(int(base), int(round(int(base) * int(width) * height / 121.0)))


def config_for_size(config, size: int):
    """A PolybotsConfig for one board side: that size and its per-turn decision cap (decisions_per_turn)."""
    import dataclasses

    c = dataclasses.replace(config, size=int(size), max_decisions_per_turn=decisions_per_turn(int(size)))
    from pol_env.Tribes.py import map_scaling as MS  # the map-scaled caps / game length of that size (opt-in)
    MS.apply_to_config(c)
    c.validate()
    return c


# --- per-size catalog and action types --------------------------------------------------------------------------------

def sized_catalog(base_catalog, width: int, height: Optional[int] = None):
    """The wrapper's GlobalActionCatalog rebuilt at (width, height): same vocabulary, combat/diplomacy flags and extra
    families (no JVM, no level)."""
    from pol_env.Tribes.py.register_env import GlobalActionCatalog

    height = int(width if height is None else height)
    return GlobalActionCatalog(width=int(width), height=height, tech_types=list(base_catalog.tech_types),
                               train_unit_types=list(base_catalog.train_unit_types),
                               resource_types=list(base_catalog.resource_types),
                               building_types=list(base_catalog.building_types),
                               levelup_choices=list(base_catalog.levelup_choices),
                               enable_combat=bool(base_catalog.enable_combat),
                               enable_diplomacy=bool(getattr(base_catalog, "enable_diplomacy", False)),
                               extra_actions=tuple(getattr(base_catalog, "extra_actions", ()) or ()),
                               full_game=bool(getattr(base_catalog, "full_game", False)))


class SizeSpec:
    """One board size's catalog as the env-side index: the action-type table (names in the same order at every size),
    block starts, has-tile flags, and the global-id decode / encode."""

    def __init__(self, catalog):
        from py_rl.cleanrl.cleanrl.action_types import action_type_table

        self.catalog = catalog
        self.width, self.height = int(catalog.width), int(catalog.height)
        self.n_tiles = int(catalog.n_tiles)
        self.n_actions = int(catalog.total_size)
        self.table = action_type_table(catalog)
        self.type_names = [n for n, _, _ in self.table]
        self.starts = np.array([s for _, s, _ in self.table], dtype=np.int64)
        self.has_tile = np.array([t for _, _, t in self.table], dtype=bool)
        ends = np.append(self.starts[1:], self.n_actions)
        self.block = ends - self.starts
        # a has-tile block is a tile block (n ids) or a pair block (n * n ids: MOVE, CAPTURE/*, ATTACK, pair extras)
        self.pair = self.has_tile & (self.block == self.n_tiles * self.n_tiles)
        fams = set(getattr(catalog, "full_game_families", ()) or ())
        self.full_game_tile = np.array([t and n.split("/")[0] in fams for n, t in zip(self.type_names, self.has_tile)],
                                       dtype=bool)
        bad = self.has_tile & ~self.pair & (self.block != self.n_tiles)
        if bad.any():
            raise RuntimeError(f"{self.width}x{self.height} catalog: tile types of unexpected size "
                               f"{[self.type_names[i] for i in np.flatnonzero(bad)]}")

    def type_of(self, gids) -> np.ndarray:
        g = np.asarray(gids, dtype=np.int64)
        return np.searchsorted(self.starts, g, side="right") - 1

    def decode(self, gid: int) -> Tuple[int, int, int]:
        """(type index, a, b): a pair action's (source tile, target tile), a tile action's (tile, -1), a tile-less
        action's (index inside its block, -1). Tiles are x * H + y."""
        gid = int(gid)
        if not 0 <= gid < self.n_actions:
            raise ValueError(f"global id {gid} outside the {self.width}x{self.height} catalog ({self.n_actions})")
        t = int(self.type_of(gid))
        local = gid - int(self.starts[t])
        if self.pair[t]:
            return t, local // self.n_tiles, local % self.n_tiles
        return t, local, -1

    def encode(self, type_index: int, a: int, b: int = -1) -> int:
        t = int(type_index)
        if self.pair[t]:
            if not (0 <= a < self.n_tiles and 0 <= b < self.n_tiles):
                raise ValueError(f"{self.type_names[t]}: tiles ({a}, {b}) outside the board")
            return int(self.starts[t]) + int(a) * self.n_tiles + int(b)
        if not 0 <= a < int(self.block[t]):
            raise ValueError(f"{self.type_names[t]}: index {a} outside its block of {int(self.block[t])}")
        return int(self.starts[t]) + int(a)


_SPECS: Dict[int, SizeSpec] = {}


def size_spec(catalog) -> SizeSpec:
    spec = _SPECS.get(id(catalog))
    if spec is None or spec.catalog is not catalog:
        if len(_SPECS) > 64:
            _SPECS.clear()
        spec = _SPECS[id(catalog)] = SizeSpec(catalog)
    return spec


def legal_int_columns(spec: SizeSpec, ids, valid, feats) -> np.ndarray:
    """float32 [K, 3]: (type_id, src, tgt) of each legal slot (exact as floats). The type is the catalog block holding
    the global id; the tiles come from feature columns 43:47 (coordinate / (side - 1), rounded half to even as torch),
    flat index x * H + y; tile-less types get -1; padding rows (0, -1, -1). At 11x11 this equals
    py_rl/cleanrl/cleanrl/spatial_any.derive_legal_columns (the econ11 scorer's input)."""
    ids = np.asarray(ids, dtype=np.int64).reshape(-1)
    valid = np.asarray(valid, dtype=bool).reshape(-1)
    feats = np.asarray(feats, dtype=np.float32)
    K = ids.shape[0]
    out = np.empty((K, 3), dtype=np.float32)
    out[:, 0] = 0.0
    out[:, 1:] = -1.0
    if K == 0 or not valid.any():
        return out
    t = spec.type_of(np.clip(ids, 0, None))
    c = np.clip(feats[:, _COORDS], np.float32(0), np.float32(1))
    sx = np.rint(c[:, 0] * np.float32(spec.width - 1)).astype(np.int64)
    sy = np.rint(c[:, 1] * np.float32(spec.height - 1)).astype(np.int64)
    tx = np.rint(c[:, 2] * np.float32(spec.width - 1)).astype(np.int64)
    ty = np.rint(c[:, 3] * np.float32(spec.height - 1)).astype(np.int64)
    has = spec.has_tile[np.clip(t, 0, len(spec.has_tile) - 1)]
    src = np.where(has, sx * spec.height + sy, -1)
    tgt = np.where(has, tx * spec.height + ty, -1)
    out[valid, 0] = t[valid]
    out[valid, 1] = src[valid]
    out[valid, 2] = tgt[valid]
    return out


def full_game_tiles(spec: SizeSpec, ids, valid, ints) -> None:
    """The full game's tile families (CHANGELOG 185): their integer columns' src = tgt = the family's tile, decoded
    from the global id (the wrapper's feature coordinates are 0 for types it does not know). In place."""
    fg = spec.full_game_tile
    if not fg.any():
        return
    ids = np.asarray(ids, dtype=np.int64).reshape(-1)
    valid = np.asarray(valid, dtype=bool).reshape(-1)
    t = spec.type_of(np.clip(ids, 0, None))
    rows = valid & fg[np.clip(t, 0, len(fg) - 1)]
    if rows.any():
        tile = ids[rows] - spec.starts[t[rows]]
        ints[rows, 1] = tile
        ints[rows, 2] = tile


# --- the sized wrapper (no JVM level) ---------------------------------------------------------------------------------

def sized_wrapper(wrapper, width: int, height: Optional[int] = None):
    """A copy of a started Tribes wrapper that encodes a (width x height) board: its catalog rebuilt at that size,
    action and observation spaces of that size, fresh per-catalog memo caches and its own per-game state (as
    polybots_fast_encoder.opponent_view copies it). The JVM it shares plays no game."""
    import copy

    import gymnasium as gym

    from pol_env.Tribes.py.combat_selfplay import _SHARED_ATTRS

    height = int(width if height is None else height)
    view = copy.copy(wrapper)
    for name, value in vars(wrapper).items():
        if name in _SHARED_ATTRS:
            continue
        if isinstance(value, (dict, list, set)):
            setattr(view, name, copy.deepcopy(value) if name not in _FRESH_CACHES else type(value)())
        elif isinstance(value, np.ndarray):
            setattr(view, name, value.copy())
    cat = sized_catalog(wrapper._catalog, width, height)
    view._catalog = cat
    view._catalog_fingerprint = cat.fingerprint()
    view.action_space = gym.spaces.Discrete(cat.total_size)
    lay = wrapper_layout(wrapper, width, height)
    view.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(lay.expected_obs_dim,), dtype=np.float32)
    view._current_action_mask = None
    view._controlled_tribe_id = 0
    return view


# The wrapper's memo caches keyed by global id or catalog: a sized copy starts them empty.
_FRESH_CACHES = frozenset({"_feature_static_row_cache", "_feature_action_meta_cache", "_current_legal_id_to_raw_index"})


def wrapper_layout(wrapper, width: int, height: Optional[int] = None, any_size: bool = False,
                   full_game: bool = False, n_players: bool = False):
    """The observation layout the wrapper's own encoding writes at (width, height) (+ the any-size blocks, + the full
    game's block, CHANGELOG 185, + the N-player block, CHANGELOG 186)."""
    height = int(width if height is None else height)
    return EC.observation_layout(int(width), height, getattr(wrapper, "RULES_VERSION", None),
                                 bool(getattr(wrapper, "FOG_MEMORY", False)), bool(getattr(wrapper, "UNIT_STATUS", False)),
                                 bool(getattr(wrapper, "POLYBOTS_EXTRA", False)),
                                 tribe_inputs=bool(getattr(wrapper, "TRIBE_INPUTS", False)), any_size=any_size,
                                 full_game=bool(full_game), n_players=bool(n_players))


# --- observation finishing ----------------------------------------------------------------------------------------------

def any_size_scalars(width: int, height: int, n_seats: int, map_preset: Optional[int], turn: float,
                     cities: float = 0.0, score: float = 0.0, kills: float = 0.0) -> np.ndarray:
    """ANY_SIZE_SCALARS (environment_contract) as float32."""
    area = float(width) * float(height)
    per = area / 121.0
    out = np.zeros(EC.ANY_SIZE_SCALAR_DIM, dtype=np.float64)
    out[0] = width / EC.ANY_SIZE_SCALE
    out[1] = height / EC.ANY_SIZE_SCALE
    out[2] = area / EC.ANY_SIZE_AREA_SCALE
    out[3] = n_seats / EC.ANY_SIZE_MAX_SEATS
    if map_preset is not None and 1 <= int(map_preset) <= EC.ANY_SIZE_MAP_PRESETS:
        out[4 + int(map_preset) - 1] = 1.0
    k = 4 + EC.ANY_SIZE_MAP_PRESETS
    turn = max(0.0, float(turn))
    out[k] = turn / EC.ANY_SIZE_SCALE
    out[k + 1] = math.log1p(turn) / math.log(EC.ANY_SIZE_TURN_LOG_HORIZON + 1)
    out[k + 2] = float(cities) / (6.0 * per)
    out[k + 3] = float(score) / (1000.0 * per)
    out[k + 4] = float(kills) / (10.0 * per)
    return out.astype(np.float32)


def pad_observation(vec, src, dst, scalars) -> np.ndarray:
    """The wrapper's observation `vec` (layout `src`, board W x H) in the any-size layout `dst` (P x P): planes
    copied into the top-left W x H of each P x P plane, the mask plane, the wrapper's scalars, `scalars` last."""
    vec = np.asarray(vec, dtype=np.float32).reshape(-1)
    if vec.shape[0] != src.expected_obs_dim:
        raise ValueError(f"observation of {vec.shape[0]} values; the {src.width}x{src.height} layout has "
                         f"{src.expected_obs_dim}")
    W, H, P = src.width, src.height, dst.width
    if W > P or H > dst.height:
        raise ValueError(f"a {W}x{H} board does not fit the padded {P}x{dst.height} observation")
    C = src.spatial_channels
    if dst.board_mask_start != C * dst.n_tiles or dst.scalar_dim != src.scalar_dim + EC.ANY_SIZE_SCALAR_DIM:
        raise ValueError("the any-size layout does not extend the wrapper's layout")
    out = np.zeros(dst.expected_obs_dim, dtype=np.float32)
    out[: C * dst.n_tiles].reshape(C, P, dst.height)[:, :W, :H] = vec[: src.legacy_scalar_start].reshape(C, W, H)
    out[dst.board_mask_start:dst.board_mask_end].reshape(P, dst.height)[:W, :H] = 1.0
    out[dst.legacy_scalar_start:dst.any_size_scalar_start] = vec[src.legacy_scalar_start:]
    out[dst.any_size_scalar_start:dst.any_size_scalar_end] = scalars
    return out


def unpad_observation(vec, src, dst) -> np.ndarray:
    """The inverse of pad_observation (without the any-size scalars): the wrapper's own vector."""
    vec = np.asarray(vec, dtype=np.float32).reshape(-1)
    W, H, P = src.width, src.height, dst.width
    C = src.spatial_channels
    planes = vec[: C * dst.n_tiles].reshape(C, P, dst.height)[:, :W, :H].reshape(-1)
    return np.concatenate([planes, vec[dst.legacy_scalar_start:dst.any_size_scalar_start]]).astype(np.float32)


def any_size_version(version: str) -> str:
    """An environment version with ANY_SIZE_VERSION_SUFFIX, before the wrapper-rules-off part or "+rules_"."""
    v = str(version)
    if EC.ANY_SIZE_VERSION_SUFFIX in v:
        return v
    cut = [i for i in (v.find(EC.COMBAT_RULES_OFF_PREFIX), v.find("+rules_")) if i >= 0]
    i = min(cut) if cut else len(v)
    return v[:i] + EC.ANY_SIZE_VERSION_SUFFIX + v[i:]


class AnySizeEncoder:
    """A WrapperEncoder for one board size whose outputs are in the run's any-size layout (module docstring).

    `base`: the process's WrapperEncoder on the JVM-started wrapper (any size; its catalog's vocabulary is reused).
    `size`: this encoder's board side; `pad`: the run's P; `sizes`: the run's size list (sidecar supported_sizes).
    `context`: an object with the game settings the scalars need (`any_size_context()` -> (n_seats, map preset));
    the env binds itself. Copies share the context."""

    is_any_size = True

    def __init__(self, base, size: int, pad: int, sizes: Sequence[int] = (), context=None, _inner=None):
        import gymnasium as gym

        from pol_env.Tribes.py.polybots_env import WrapperEncoder

        self.base = base
        self.size, self.pad = int(size), int(pad)
        if self.size > self.pad:
            raise ValueError(f"board {self.size} larger than the padded size {self.pad}")
        self.sizes = tuple(int(s) for s in (sizes or (self.size,)))
        self.context = context
        # POLYVISION_FULL_GAME=1 (CHANGELOG 185): the full game's wrapper (its families in the catalog), its block
        # inserted after the wrapper's planes and scalars before padding
        self.full_game = bool(getattr(base.wrapper, "FULL_GAME", False)) or EC.resolve_full_game()
        # POLYVISION_N_PLAYERS=1 (CHANGELOG 186): the N-player block inserted after the (full game's) planes and
        # scalars before padding
        self.n_players = EC.resolve_n_players()
        # map-scaled settings (pol_env/Tribes/py/map_scaling.py; off by default): the true own-city count in the
        # cities_per_area scalar, and the relative per-action features before the integer legal columns
        self.uncapped_cities = EC.resolve_uncapped_cities()
        self.relative_features = EC.resolve_relative_features()
        if _inner is not None:
            self.inner = _inner
        else:
            w0 = base.wrapper
            if self.full_game and not getattr(w0, "FULL_GAME", False):
                from pol_env.Tribes.py.full_game import as_full_game
                w0 = as_full_game(w0)
            if int(w0._catalog.width) == self.size and int(w0._catalog.height) == self.size:
                self.inner = base if w0 is base.wrapper else WrapperEncoder(w0, turn_memo=None)
            else:
                self.inner = WrapperEncoder(sized_wrapper(w0, self.size), turn_memo=None)
        w = self.inner.wrapper
        self.spec = size_spec(w._catalog)
        self.src_layout = wrapper_layout(w, self.size, self.size)
        self.fg_layout = wrapper_layout(w, self.size, self.size, full_game=True) if self.full_game else self.src_layout
        self.np_layout = wrapper_layout(w, self.size, self.size, full_game=self.full_game, n_players=True) \
            if self.n_players else self.fg_layout
        if int(self.inner.observation_space.shape[0]) != self.src_layout.expected_obs_dim:
            raise RuntimeError(f"the {self.size}x{self.size} wrapper's observation ({self.inner.observation_space.shape}) "
                               f"is not its layout's ({self.src_layout.expected_obs_dim})")
        self.layout = wrapper_layout(w, self.pad, self.pad, any_size=True, full_game=self.full_game,
                                     n_players=self.n_players)
        self.pad_catalog = sized_catalog(w._catalog, self.pad, self.pad)
        self._pad_fingerprint = self.pad_catalog.fingerprint()
        self._observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.layout.expected_obs_dim,),
                                                 dtype=np.float32)
        self._action_space = gym.spaces.Discrete(int(self.pad_catalog.total_size))

    # -- the WrapperEncoder interface --------------------------------------------------------------------------------
    @property
    def wrapper(self):
        return self.inner.wrapper

    @property
    def _turn_memo(self):
        return self.inner._turn_memo

    @_turn_memo.setter
    def _turn_memo(self, value):
        self.inner._turn_memo = value

    @property
    def observation_space(self):
        return self._observation_space

    @property
    def action_space(self):
        return self._action_space

    def _context(self):
        ctx = self.context
        if ctx is None or not hasattr(ctx, "any_size_context"):
            return 2, None
        return ctx.any_size_context()

    def scalars(self, obs: dict, turns_ended: int) -> np.ndarray:
        n_seats, map_preset = self._context()
        tribe0 = (obs.get("tribes", {}) or {}).get("0", {}) if isinstance(obs, dict) else {}
        cities = len(tribe0.get("citiesID", []) or [])
        if self.uncapped_cities:  # POLYVISION_UNCAPPED_CITIES: all our cities, not just the 9 in the slots
            cities = max(cities, int(tribe0.get(EC.UNCAPPED_CITIES_TOTAL_FIELD, cities) or 0))
        return any_size_scalars(self.size, self.size, n_seats, map_preset, turns_ended,
                                cities=cities, score=float(tribe0.get("score", 0) or 0),
                                kills=float(tribe0.get("nKills", 0) or 0))

    def finish_vec(self, vec, obs: dict, turns_ended: int) -> np.ndarray:
        if self.full_game:
            from pol_env.Tribes.py.full_game import insert_block
            vec = insert_block(vec, self.src_layout, self.fg_layout, obs)
        if self.n_players:
            from pol_env.Tribes.py import n_players as NP
            vec = NP.insert_block(vec, self.fg_layout, self.np_layout, obs)
        return pad_observation(vec, self.np_layout, self.layout, self.scalars(obs, turns_ended))

    def finish(self, obs: dict, enc, turns_ended: int):
        """An Encoded of this size's wrapper -> the any-size Encoded (padded vector, integer legal columns)."""
        from pol_env.Tribes.py.polybots_env import Encoded

        ints = legal_int_columns(self.spec, enc.ids, enc.valid, enc.feats)
        if self.full_game:
            full_game_tiles(self.spec, enc.ids, enc.valid, ints)
        if self.relative_features:  # POLYVISION_RELATIVE_FEATURES: between the wrapper's features and the ints
            from pol_env.Tribes.py.map_scaling import relative_features
            rel = relative_features(self.spec, enc.ids, enc.valid, obs)
            feats = np.concatenate([np.asarray(enc.feats, dtype=np.float32), rel, ints], axis=1)
        else:
            feats = np.concatenate([np.asarray(enc.feats, dtype=np.float32), ints], axis=1)
        return Encoded(self.finish_vec(enc.vec, obs, turns_ended), enc.ids, enc.valid, feats, enc.id_to_raw,
                       enc.queued)

    def encode(self, obs: dict, legal: List[dict], turns_ended: int):
        return self.finish(obs, self.inner.encode(obs, legal, turns_ended), turns_ended)

    def translate_encode(self, turn, turns_ended: int):
        tr, enc = self.inner.translate_encode(turn, turns_ended)
        return tr, (self.finish(tr.obs, enc, turns_ended) if enc is not None else None)

    def array(self, obs: dict, turns_ended: int) -> np.ndarray:
        return self.finish_vec(self.inner.array(obs, turns_ended), obs, turns_ended)

    def copy(self) -> "AnySizeEncoder":
        return AnySizeEncoder(self.base, self.size, self.pad, self.sizes, self.context, _inner=self.inner.copy())

    def metadata(self, actor_mode: str = "legal_features", max_legal_actions: Optional[int] = None) -> dict:
        meta = self.inner.metadata(actor_mode=actor_mode, max_legal_actions=max_legal_actions)
        return self._geometry(meta)

    def info_metadata(self) -> dict:
        return self._geometry(self.inner.info_metadata())

    def _geometry(self, meta: dict) -> dict:
        meta = dict(meta)
        meta["phase1_environment_version"] = any_size_version(meta["phase1_environment_version"])
        if self.n_players:  # CHANGELOG 186
            meta["phase1_environment_version"] = EC.n_players_version(meta["phase1_environment_version"])
        from pol_env.Tribes.py.map_scaling import version_suffixes  # map-scaled settings: unchanged when all off
        meta["phase1_environment_version"] = version_suffixes(meta["phase1_environment_version"])
        rel = EC.RELATIVE_FEATURE_DIM if self.relative_features else 0
        meta.update({"map_width": self.pad, "map_height": self.pad,
                     "observation_dim": int(self.layout.expected_obs_dim),
                     "action_space_n": int(self.pad_catalog.total_size),
                     "action_catalog_fingerprint": self._pad_fingerprint,
                     "legal_action_feature_dim": int(meta["legal_action_feature_dim"]) + rel
                     + len(EC.ANY_SIZE_LEGAL_INT_COLUMNS),
                     "legal_action_feature_version": str(meta["legal_action_feature_version"]) + LEGAL_INT_VERSION_SUFFIX
                     + (EC.RELATIVE_FEATURES_VERSION_SUFFIX if rel else "")})
        for k in ("global_action_space_n",):
            if k in meta:
                meta[k] = int(self.pad_catalog.total_size)
        if "action_offset_table_hash" in meta:
            meta["action_offset_table_hash"] = self._pad_fingerprint
        return meta


# The integer legal columns extend the feature version (init_from grows the feature encoder only by a prefix match;
# spatial_resnet_any reads the first columns through the encoder and the last three as integers).
LEGAL_INT_VERSION_SUFFIX = "+legal_int_columns_v1"


def wrap_encoder(encoder, size: int, environ=None, context=None) -> AnySizeEncoder:
    """The any-size encoder of a legacy env or slot (size: its engine Batch's)."""
    if getattr(encoder, "is_any_size", False):
        if encoder.size != int(size):
            raise ValueError(f"an any-size encoder of size {encoder.size} for a {size}x{size} game")
        if context is not None:
            encoder.context = context
        return encoder
    mix = size_mix(environ, default_size=int(size))
    sizes = supported_sizes(mix)
    if int(size) not in sizes:
        raise ValueError(f"board size {size} is not in the run's size mix {sizes} ({EC.ANY_SIZE_SIZES_ENV_VAR})")
    return AnySizeEncoder(encoder, int(size), pad_size(mix), sizes, context)
