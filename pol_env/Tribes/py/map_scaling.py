"""Environment settings that follow the board size and seat count (CHANGELOG 205-210).

Every setting here is opt-in (environment_contract: POLYVISION_SCALE_EPISODE_CAPS, POLYVISION_AREA_SHAPING,
POLYVISION_UNCAPPED_CITIES, POLYVISION_GAME_TURNS, POLYVISION_RELATIVE_FEATURES), needs POLYVISION_ANY_SIZE=1 (combat on
polybots-engine) and is off by default. With all of them off no function here changes anything: `apply_to_config`
returns the config untouched, `game_action_limit` returns config.action_limit, `area_scaled_weights` returns the
weights, `version_suffixes` adds nothing, and the encoder never calls `relative_features`.

Formulas (11x11, 2 seats and the horizon POLYVISION_MAX_TURNS are the reference the configured values are for):
- area factor  a(W, H) = max(1, W * H / 121)                 (never below the configured caps: size 8 keeps them)
- turn factor  t = max(1, game_turns / horizon)
- seat factor  s(n) = max(1, n / 2)
- learner decision cap  = round(MAX_DECISIONS * a * t)        (one learner's own turns do not lengthen with seats)
- engine action limit   = round(ACTION_LIMIT * a * s(n) * t)  (it counts every seat's engine decisions; the engine
  refuses a limit above 10000: POLYVISION_ENGINE_ACTION_LIMIT_CLAMP=1 caps it there, CHANGELOG 224)
- shaping weight w_k <- w_k * (121 / (W * H)) ** alpha for k in MAP_SCALED_SHAPING_TERMS (alpha = POLYVISION_AREA_SHAPING)
- game turns: N, or "side" = max(horizon, round(horizon * side / 11)), or a table "11:20,16:30" (sizes not listed:
  the horizon), each at most GAME_TURNS_MAX.
- relative features (per legal row, Chebyshev distance d over side - 1, 0 where the row has no such tile or the
  reference is unknown): has_tile, has_capital, has_enemy_city, src->capital, tgt->capital, src->nearest seen enemy
  city, tgt->nearest seen enemy city. Tiles (x * H + y) come from the catalog decode of the row's global id: a pair
  action's (source, target), a tile action's tile for both.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np

from pol_env.Tribes.py import environment_contract as EC

REFERENCE_AREA = 121.0  # 11 x 11
REFERENCE_SEATS = 2
# engine_fast refuses a game whose action limit is above this ("configuration outside the environment's scope", any
# board side and seat count; probed on the installed build, Dec 20). With POLYVISION_ENGINE_ACTION_LIMIT_CLAMP=1
# game_action_limit clamps the scaled limit to it (CHANGELOG 224; off by default: such games stay refused and reset
# redraws the configuration).
ENGINE_ACTION_LIMIT_MAX = 10000
ENGINE_ACTION_LIMIT_CLAMP_ENV = "POLYVISION_ENGINE_ACTION_LIMIT_CLAMP"


def area_factor(width: int, height: Optional[int] = None) -> float:
    height = int(width if height is None else height)
    return max(1.0, float(int(width) * height) / REFERENCE_AREA)


def seat_factor(n_seats: int) -> float:
    return max(1.0, float(int(n_seats)) / REFERENCE_SEATS)


# --- game length ------------------------------------------------------------------------------------------------------

def parse_game_turns(raw: str):
    """"40" -> 40; "side" -> "side"; "11:20,16:30" -> {11: 20, 16: 30}."""
    raw = str(raw or "").strip().lower()
    if not raw:
        return None
    if raw == "side":
        return "side"
    if ":" in raw:
        table = {}
        for part in raw.split(","):
            if not part.strip():
                continue
            size_s, _, turns_s = part.partition(":")
            size, turns = int(size_s), int(turns_s)
            if size in table:
                raise ValueError(f"{EC.GAME_TURNS_ENV_VAR}: size {size} listed twice")
            table[size] = turns
        for size, turns in table.items():
            _check_turns(turns, f"size {size}")
        return table
    turns = int(raw)
    _check_turns(turns, "")
    return turns


def _check_turns(turns: int, where: str):
    if not 1 <= int(turns) <= EC.GAME_TURNS_MAX:
        raise ValueError(f"{EC.GAME_TURNS_ENV_VAR}{' ' + where if where else ''}: {turns} turns; expected 1 to "
                         f"{EC.GAME_TURNS_MAX} (engine_fast's round cap)")


def game_turns_for(size: int, horizon: int, environ=None) -> Optional[int]:
    """The game length in learner turns for a board side under POLYVISION_GAME_TURNS (None: the flag is off, the
    game lasts the horizon as before)."""
    spec = parse_game_turns(EC.resolve_game_turns(environ))
    if spec is None:
        return None
    horizon = int(horizon)
    if spec == "side":
        turns = max(horizon, int(round(horizon * int(size) / 11.0)))
    elif isinstance(spec, dict):
        turns = int(spec.get(int(size), horizon))
    else:
        turns = int(spec)
    turns = min(int(turns), EC.GAME_TURNS_MAX)
    _check_turns(turns, f"size {size}")
    return turns


# --- episode caps -------------------------------------------------------------------------------------------------------

def turn_factor(config) -> float:
    game = getattr(config, "game_turns", None)
    return max(1.0, float(game) / float(config.max_turns)) if game else 1.0


def scaled_decisions(base: int, size: int, tfactor: float = 1.0) -> int:
    return max(int(base), int(round(int(base) * area_factor(size) * float(tfactor))))


def scaled_action_limit(base: int, size: int, n_seats: int = REFERENCE_SEATS, tfactor: float = 1.0) -> int:
    return max(int(base), int(round(int(base) * area_factor(size) * seat_factor(n_seats) * float(tfactor))))


def apply_to_config(config, environ=None):
    """The map-scaled settings of `config` for its board side (in place; returns it). Idempotent: the configured
    (11x11) caps are kept in `config.cap_base` the first time, so config_for_size can re-apply at another size."""
    environ = os.environ if environ is None else environ
    if EC.resolve_game_turns(environ):
        config.game_turns = game_turns_for(config.size, config.max_turns, environ)
    if EC.resolve_scale_episode_caps(environ):
        if not config.cap_base:
            config.cap_base = (int(config.max_decisions), int(config.action_limit))
        base_dec, base_limit = config.cap_base
        t = turn_factor(config)
        config.max_decisions = scaled_decisions(base_dec, config.size, t)
        config.action_limit = scaled_action_limit(base_limit, config.size, REFERENCE_SEATS, t)
    return config


def game_action_limit(config, n_seats: int, environ=None) -> int:
    """The engine action limit of one game of `n_seats` seats: config.action_limit, or with
    POLYVISION_SCALE_EPISODE_CAPS=1 the configured limit scaled by area, seats and game length; with
    POLYVISION_ENGINE_ACTION_LIMIT_CLAMP=1 as well, at most ENGINE_ACTION_LIMIT_MAX (the engine refuses a larger one,
    so without the clamp such a game is refused at reset and reset draws another configuration)."""
    if not getattr(config, "cap_base", ()):
        return int(config.action_limit)
    limit = scaled_action_limit(config.cap_base[1], config.size, int(n_seats), turn_factor(config))
    environ = os.environ if environ is None else environ
    if str(environ.get(ENGINE_ACTION_LIMIT_CLAMP_ENV, "") or "").strip() == "1":
        limit = min(ENGINE_ACTION_LIMIT_MAX, limit)
    return limit


def turn_limit(config) -> int:
    """Learner turns before the game is truncated: the game length, else the horizon (max_turns)."""
    game = getattr(config, "game_turns", None)
    return int(game) if game else int(config.max_turns)


# --- shaping ------------------------------------------------------------------------------------------------------------

def area_shaping_factor(width: int, height: Optional[int] = None, alpha: float = 1.0) -> float:
    height = int(width if height is None else height)
    return (REFERENCE_AREA / float(int(width) * height)) ** float(alpha)


def area_scaled_weights(weights: dict, size: int, environ=None) -> dict:
    """`weights` with the count-based potential terms times (121 / area) ** alpha under POLYVISION_AREA_SHAPING (the
    same dict when off; a copy otherwise). At 11x11 the factor is exactly 1."""
    alpha = EC.resolve_area_shaping(environ)
    if not alpha:
        return weights
    f = area_shaping_factor(size, size, alpha)
    out = dict(weights)
    if f != 1.0:
        for k in EC.MAP_SCALED_SHAPING_TERMS:
            if k in out:
                out[k] = out[k] * f
    return out


# --- versions -----------------------------------------------------------------------------------------------------------

def version_suffixes(version: str, environ=None) -> str:
    """The environment version with the suffix of every map-scaled setting that is on (none: unchanged)."""
    v = str(version)
    if EC.resolve_scale_episode_caps(environ):
        v = EC.with_version_suffix(v, EC.EPISODE_CAPS_VERSION_SUFFIX)
    if EC.resolve_uncapped_cities(environ):
        v = EC.with_version_suffix(v, EC.UNCAPPED_CITIES_VERSION_SUFFIX)
    if EC.resolve_game_turns(environ):
        v = EC.with_version_suffix(v, EC.GAME_TURNS_VERSION_SUFFIX)
    if EC.resolve_relative_features(environ):
        v = EC.with_version_suffix(v, EC.RELATIVE_FEATURES_VERSION_SUFFIX)
    return v


# --- relative per-action features ---------------------------------------------------------------------------------------

def reference_tiles(obs: dict, height: int):
    """(our capital's flat tile x * H + y or -1, array of the seen enemy cities' flat tiles) from a translated obs."""
    cities = (obs or {}).get("city", {}) if isinstance(obs, dict) else {}
    capital = -1
    enemy = []
    for c in cities.values():
        try:
            x, y, tribe = int(c["x"]), int(c["y"]), int(c["tribeID"])
        except (KeyError, TypeError, ValueError):
            continue
        if tribe == 0:
            if c.get("isCapital") and capital < 0:
                capital = x * int(height) + y
        else:
            enemy.append(x * int(height) + y)
    return capital, np.asarray(sorted(enemy), dtype=np.int64)


def action_tiles(spec, ids, valid):
    """(src, tgt) flat tiles (x * H + y, -1 if none) of each legal row from the catalog decode of its global id
    (any_size.SizeSpec): a pair action's (source, target), a tile action's (tile, tile), -1 otherwise and on padding.
    The decode, not the integer columns, because the wrapper writes tile 0 for the extra families' coordinates."""
    ids = np.asarray(ids, dtype=np.int64).reshape(-1)
    valid = np.asarray(valid, dtype=bool).reshape(-1)
    src = np.full(ids.shape, -1, dtype=np.int64)
    tgt = np.full(ids.shape, -1, dtype=np.int64)
    if not valid.any():
        return src, tgt
    g = np.clip(ids, 0, spec.n_actions - 1)
    t = np.clip(spec.type_of(g), 0, len(spec.starts) - 1)
    local = g - spec.starts[t]
    pair = valid & spec.pair[t]
    tile = valid & spec.has_tile[t] & ~spec.pair[t]
    src[pair], tgt[pair] = local[pair] // spec.n_tiles, local[pair] % spec.n_tiles
    src[tile] = tgt[tile] = local[tile]
    return src, tgt


def relative_features(spec, ids, valid, obs: dict) -> np.ndarray:
    """float32 [K, RELATIVE_FEATURE_DIM] for the legal rows (global `ids`, `valid`) of a board of `spec`
    (any_size.SizeSpec); padding rows are zero. See the module docstring."""
    width, height = int(spec.width), int(spec.height)
    valid = np.asarray(valid, dtype=bool).reshape(-1)
    K = valid.shape[0]
    out = np.zeros((K, EC.RELATIVE_FEATURE_DIM), dtype=np.float32)
    if K == 0 or not valid.any():
        return out
    scale = float(max(1, max(width, height) - 1))
    capital, enemy = reference_tiles(obs, height)
    src, tgt = action_tiles(spec, ids, valid)
    has_src, has_tgt = src >= 0, tgt >= 0
    out[:, 0] = has_src | has_tgt
    out[valid, 1] = float(capital >= 0)
    out[valid, 2] = float(enemy.size > 0)

    def cheb(tiles, refs):
        tx, ty = np.divmod(tiles, height)
        rx, ry = np.divmod(refs, height)
        return np.maximum(np.abs(tx[:, None] - rx[None, :]), np.abs(ty[:, None] - ry[None, :])).min(axis=1)

    if capital >= 0:
        ref = np.asarray([capital], dtype=np.int64)
        out[has_src, 3] = cheb(src[has_src], ref) / scale
        out[has_tgt, 4] = cheb(tgt[has_tgt], ref) / scale
    if enemy.size:
        out[has_src, 5] = cheb(src[has_src], enemy) / scale
        out[has_tgt, 6] = cheb(tgt[has_tgt], enemy) / scale
    return out


__all__ = ["apply_to_config", "area_factor", "area_scaled_weights", "area_shaping_factor", "game_action_limit",
           "game_turns_for", "parse_game_turns", "action_tiles", "reference_tiles", "relative_features", "scaled_action_limit",
           "scaled_decisions", "seat_factor", "turn_limit", "version_suffixes"]
