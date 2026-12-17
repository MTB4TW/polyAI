"""The full game on polybots-engine (CHANGELOG 185; docs/tribes-maps/DESIGN.md section 3).

Opt-in: POLYVISION_FULL_GAME=1 (combat on polybots-engine, with POLYVISION_ANY_SIZE=1 and the 2.15 rules). With it off
nothing here runs and nothing changes.

- `enable_full_game(wrapper)`: what the Tribes wrapper's __init__ does under the flag: FULL_GAME, the full game's
  families allowed (environment_contract.FULL_GAME_FAMILIES, appended to its catalog at reset; the canonicalizer's
  full-game branch maps them), the Fishing research mask off, the version suffix. `as_full_game(wrapper)` is the same
  for a copy of an already started wrapper (its catalog rebuilt, as any_size.sized_wrapper does).
- `observation_block(...)`: the planes and scalars of FULL_GAME_PLANES / FULL_GAME_SCALARS from the engine's view,
  raw game ids only (tools/arena_bot.translate stores it in obs[FULL_GAME_OBS_KEY]).
- `insert_block(vec, src, dst, obs)`: the wrapper's observation vector (layout `src`) with that block inserted where
  the full-game layout `dst` puts it (planes after the wrapper's planes, scalars after its scalars). The any-size
  encoder then pads it (any_size.AnySizeEncoder).

No rule data is read: the ids are the engine's own; the planes are drawn from the view's tile planes.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from pol_env.Tribes.py import environment_contract as EC


def enable_full_game(w) -> None:
    """Switch a (not yet reset, or copied) Tribes wrapper to the full game. Needs the 2.15 rules (the Diplomacy
    families and CLOAK / DIPLOMACY ids) and the econ line's extra families (roads, disband, burn forest, destroy,
    promote, heal, convert), so that every engine move kind but Resign / EndMatch has a family."""
    if not EC.rules_have_diplomacy(getattr(w, "RULES_VERSION", None)):
        raise ValueError(f"{EC.FULL_GAME_ENV_VAR}=1 needs POLYVISION_RULES=polytopia_2_15 (the Diplomacy families)")
    missing = [f for f in EC.FULL_GAME_REQUIRED_EXTRA_ACTIONS if f not in tuple(getattr(w, "EXTRA_ACTIONS", ()) or ())]
    if missing:
        raise ValueError(f"{EC.FULL_GAME_ENV_VAR}=1 needs the extra action families {missing} "
                         f"({EC.COMBAT_EXTRA_ACTIONS_ENV_VAR})")
    # The full game translates the monuments always (their Build moves and the building planes): the observation must
    # say so in its version, and a source without them would not warm-start function-preserving (review of
    # CHANGELOG 185), so the monuments setting is required rather than switched on behind the version's back.
    if not EC.resolve_monuments():
        raise ValueError(f"{EC.FULL_GAME_ENV_VAR}=1 needs {EC.MONUMENTS_ENV_VAR}=1 (the full game draws and offers "
                         "the monuments)")
    w.FULL_GAME = True
    w.ALLOWED_ACTION_TYPES = set(w.ALLOWED_ACTION_TYPES) | set(EC.FULL_GAME_FAMILIES) \
        | set(EC.DIPLOMACY_TRIBE_ACTION_TYPES)
    w.PHASE1_ENVIRONMENT_VERSION = EC.full_game_version(w.PHASE1_ENVIRONMENT_VERSION)


def as_full_game(wrapper):
    """A copy of a started wrapper switched to the full game: its catalog rebuilt with the full game's families
    (same size, vocabulary and flags), its action space and fresh per-catalog caches. The JVM it shares plays no game."""
    import gymnasium as gym

    from pol_env.Tribes.py import any_size as AS

    if getattr(wrapper, "FULL_GAME", False):
        return wrapper
    view = AS.sized_wrapper(wrapper, int(wrapper._catalog.width), int(wrapper._catalog.height))
    enable_full_game(view)
    base = view._catalog
    from pol_env.Tribes.py.register_env import GlobalActionCatalog

    cat = GlobalActionCatalog(width=base.width, height=base.height, tech_types=list(base.tech_types),
                              train_unit_types=list(base.train_unit_types), resource_types=list(base.resource_types),
                              building_types=list(base.building_types), levelup_choices=list(base.levelup_choices),
                              enable_combat=bool(base.enable_combat),
                              enable_diplomacy=bool(getattr(base, "enable_diplomacy", False)),
                              extra_actions=tuple(getattr(base, "extra_actions", ()) or ()), full_game=True)
    view._catalog = cat
    view._catalog_fingerprint = cat.fingerprint()
    view.action_space = gym.spaces.Discrete(cat.total_size)
    return view


# --- the observation block ----------------------------------------------------------------------------------------

def _grid(p, name: str, size: int) -> np.ndarray:
    g = p._grids.get(name)
    return np.zeros((size, size), dtype=np.int64) if g is None else np.asarray(g, dtype=np.int64)


def _plane_index():
    idx = {n: i for i, n in enumerate(EC.FULL_GAME_PLANES)}
    return idx


_PLANE_INDEX = _plane_index()


def observation_block(turn, p, me: int, overflow_territory: Optional[np.ndarray] = None,
                      overflow_home: Optional[np.ndarray] = None, overflow_cities: int = 0, own_cities: int = 0,
                      n_seats: Optional[int] = None) -> dict:
    """{"planes": float32 [FULL_GAME_PLANE_DIM, W, H] (x-major as every plane), "scalars": float32
    [FULL_GAME_SCALAR_DIM]} of one view (`p`: tools/arena_bot.Planes of `turn`; `me`: the viewer's seat). Every plane
    is drawn on explored tiles only. Unit planes: +1 our unit, -1 another seat's."""
    size = p.size
    out = np.zeros((EC.FULL_GAME_PLANE_DIM, size, size), dtype=np.float32)
    ix = _PLANE_INDEX
    explored = _grid(p, "explored", size) == 1

    kind = _grid(p, "unit_kind", size)
    owner = _grid(p, "unit_owner", size)
    has_unit = explored & (kind > 0)
    sign = np.where(owner == me, 1.0, -1.0).astype(np.float32)
    known = set(EC.FULL_GAME_UNIT_IDS)
    mapped = set(EC.FULL_GAME_MAPPED_UNIT_IDS)
    for k in np.unique(kind[has_unit]).tolist():
        if k in mapped:
            continue
        at = has_unit & (kind == k)
        plane = ix[f"fg_unit_{k}"] if k in known else ix["fg_unit_other"]
        out[plane][at] = sign[at]

    terrain = _grid(p, "terrain", size)
    for t in EC.FULL_GAME_TERRAIN_IDS:
        out[ix[f"fg_terrain_{t}"]][explored & (terrain == t)] = 1.0
    climate = _grid(p, "climate", size)
    for t in EC.GAME_TRIBE_IDS:
        out[ix[f"fg_climate_{t}"]][explored & (climate == t)] = 1.0
    resource = _grid(p, "resource", size)
    for r in EC.FULL_GAME_RESOURCE_IDS:
        out[ix[f"fg_resource_{r}"]][explored & (resource == r)] = 1.0
    imp = _grid(p, "improvement", size)
    unmapped_imp = explored & (imp > 0) & ~np.isin(imp, (1, 2) + EC.FULL_GAME_MAPPED_BUILD_IDS)
    imp_known = set(EC.FULL_GAME_IMPROVEMENT_IDS)
    for v in np.unique(imp[unmapped_imp]).tolist():
        at = unmapped_imp & (imp == v)
        out[ix[f"fg_improvement_{v}"] if v in imp_known else ix["fg_improvement_other"]][at] = 1.0
    effects = _grid(p, "effects", size)
    unit_effects = _grid(p, "unit_effects", size)
    for b in range(EC.FULL_GAME_EFFECT_BITS):
        out[ix[f"fg_tile_effect_bit{b}"]][explored & ((effects >> b) & 1 == 1)] = 1.0
        out[ix[f"fg_unit_effect_bit{b}"]][has_unit & ((unit_effects >> b) & 1 == 1)] = 1.0
    passenger = _grid(p, "unit_passenger", size)
    embarked = has_unit & (passenger > 0)
    out[ix["fg_embarked"]][embarked] = sign[embarked]
    pknown = set(EC.FULL_GAME_PASSENGER_IDS)
    for k in np.unique(passenger[embarked]).tolist():
        at = embarked & (passenger == k)
        out[ix[f"fg_passenger_{k}"] if k in pknown else ix["fg_passenger_other"]][at] = sign[at]
    if overflow_territory is not None:
        out[ix["fg_overflow_city_territory"]][np.asarray(overflow_territory, dtype=bool)] = 1.0
    if overflow_home is not None:
        out[ix["fg_overflow_city_home"]][np.asarray(overflow_home, dtype=bool)] = 1.0

    scalars = np.zeros(EC.FULL_GAME_SCALAR_DIM, dtype=np.float32)
    scalars[0] = float(overflow_cities) / 10.0
    scalars[1] = float(own_cities) / 20.0
    researched = {int(t) for t in np.asarray(getattr(turn, "tech", [])).reshape(-1).tolist()}
    for i, t in enumerate(EC.GAME_RESEARCH_IDS):
        scalars[2 + i] = 1.0 if t in researched else 0.0
    base = 2 + len(EC.GAME_RESEARCH_IDS)
    fields = list(turn.names["player_fields"])
    rows = np.asarray(turn.players).reshape(-1, len(fields)) if len(fields) else np.zeros((0, 0))
    n = int(n_seats) if n_seats else seat_count(turn)
    for r in rows:
        seat = int(r[fields.index("seat")])
        if seat in (me, -1) or seat <= 0:
            continue
        k = seat_offset(me, seat, n)
        if 1 <= k <= EC.FULL_GAME_SEAT_OFFSETS:
            scalars[base + 2 * (k - 1)] = 1.0
            scalars[base + 2 * (k - 1) + 1] = 1.0 if int(r[fields.index("relation")]) == 1 else 0.0
    return {"planes": out, "scalars": scalars}


def seat_count(turn) -> int:
    """The game's number of seats: the turn's `n_seats` (polybots_env.EngineGame sets it), else the largest seat the
    view names (players, move opponents), at least 2."""
    n = getattr(turn, "n_seats", None)
    if n:
        return int(n)
    seats = [int(getattr(turn, "seat", 0) or 0)]
    fields = list(turn.names.get("player_fields", []))
    if "seat" in fields:
        seats += [int(r[fields.index("seat")]) for r in np.asarray(turn.players).reshape(-1, len(fields))]
    mf = list(turn.names.get("move_fields", []))
    if "opponent" in mf and len(np.asarray(turn.moves)):
        seats += np.asarray(turn.moves)[:, mf.index("opponent")].astype(int).tolist()
    return max([2] + seats)


def seat_offset(me: int, seat: int, n_seats: int) -> int:
    """The seat's offset from ours in turn order (1 = the next seat), the target index of the per-seat actions."""
    return (int(seat) - int(me)) % max(2, int(n_seats))


# --- the observation vector -------------------------------------------------------------------------------------

def insert_block(vec, src, dst, obs) -> np.ndarray:
    """The wrapper's vector `vec` (layout `src`) in the full-game layout `dst` (same board): the block of
    obs[FULL_GAME_OBS_KEY] inserted after the planes and after the scalars."""
    vec = np.asarray(vec, dtype=np.float32).reshape(-1)
    if vec.shape[0] != src.expected_obs_dim:
        raise ValueError(f"observation of {vec.shape[0]} values; the {src.width}x{src.height} layout has "
                         f"{src.expected_obs_dim}")
    block = obs.get(EC.FULL_GAME_OBS_KEY) if isinstance(obs, dict) else None
    if block is None:
        raise ValueError(f"the observation has no full-game block ({EC.FULL_GAME_OBS_KEY}); translate it with "
                         f"{EC.FULL_GAME_ENV_VAR}=1")
    if not dst.full_game or dst.full_game_start != src.legacy_scalar_start or dst.n_tiles != src.n_tiles:
        raise ValueError("the full-game layout does not extend the wrapper's layout")
    planes = np.asarray(block["planes"], dtype=np.float32).reshape(-1)
    scalars = np.asarray(block["scalars"], dtype=np.float32).reshape(-1)
    if planes.shape[0] != dst.full_game_end - dst.full_game_start or scalars.shape[0] != EC.FULL_GAME_SCALAR_DIM:
        raise ValueError("full-game block of the wrong size")
    return np.concatenate([vec[: src.legacy_scalar_start], planes, vec[src.legacy_scalar_start:], scalars])


def remove_block(vec, src, dst) -> np.ndarray:
    """The inverse of insert_block: the wrapper's own vector."""
    vec = np.asarray(vec, dtype=np.float32).reshape(-1)
    return np.concatenate([vec[: dst.full_game_start], vec[dst.full_game_end:dst.full_game_scalar_start],
                           vec[dst.full_game_scalar_end:]]).astype(np.float32)
