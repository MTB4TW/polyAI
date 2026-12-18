"""N players on polybots-engine (CHANGELOG 186; docs/tribes-maps/DESIGN.md section 4).

Opt-in: POLYVISION_N_PLAYERS=1 (combat on polybots-engine, with POLYVISION_ANY_SIZE=1). With it off nothing here runs
and nothing changes.

- Seats: `seat_mix()` reads POLYVISION_POLYBOTS_SEATS ("2,3:2,4": seat counts 2..4 with optional weights; default
  "2"); `seat_tribes()` reads POLYVISION_POLYBOTS_SEAT_TRIBES ("4,7;10,13;2": one tribe list per opponent, in turn
  order after the learner; a missing list falls back to POLYVISION_POLYBOTS_OPPONENT_TRIBES). The env draws the seat
  count, the learner's seat and the extra tribes from a generator derived from the map seed (`seat_rng`), so the
  env's own random stream, and with it every 2-seat game, is the same as without the flag.
- Elimination: polybots-engine skips an eliminated seat's turns. `EngineGame` records a seat as eliminated when the
  turn passes over it (`skipped_seats`); the last losers of a won game are the seats left when it ends.
- Placement: `placements()` ranks every seat (1 = best; ties share the mean place) and `placement_reward()` maps a
  place to +1 (first) .. -1 (last), linear in between. With 2 seats that is the existing win / loss.
- Observation: `observation_block()` computes N_PLAYERS_PLANES (per opponent slot: its units and its territory on
  explored tiles) and the opponent slot vectors o_k (environment_contract.OPPONENT_SLOT_*) from the viewer's own
  view; tools/arena_bot.translate stores it in obs[N_PLAYERS_OBS_KEY] and `insert_block()` puts it where the
  N-player layout says (planes after the wrapper's / full game's planes, scalars after its scalars).

No rule data is read: tribe ids are the engine's own.
"""

from __future__ import annotations

import os
import zlib
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from pol_env.Tribes.py import environment_contract as EC

SEAT_COUNTS = (2, 3, 4)
RELATION_PEACE = 1  # tools/arena_bot.RELATION_PEACE (the engine's player relation field)


def enabled(environ=None) -> bool:
    raw = str((os.environ if environ is None else environ).get(EC.N_PLAYERS_ENV_VAR, "") or "").strip()
    if raw in ("", "0"):
        return False
    return EC.resolve_n_players(environ)


# --- configuration ----------------------------------------------------------------------------------------------------

def parse_seats(raw) -> List[Tuple[int, float]]:
    """"2,3:2,4" -> [(2, 1.0), (3, 2.0), (4, 1.0)] (sorted, duplicates refused)."""
    out: Dict[int, float] = {}
    for part in str(raw or "").split(","):
        part = part.strip()
        if not part:
            continue
        n_s, _, w_s = part.partition(":")
        n = int(n_s)
        w = float(w_s) if w_s.strip() else 1.0
        if n not in SEAT_COUNTS:
            raise ValueError(f"{EC.N_PLAYERS_SEATS_ENV_VAR}: {n} seats; the engine plays 2 to 4")
        if not (w > 0 and np.isfinite(w)):
            raise ValueError(f"{EC.N_PLAYERS_SEATS_ENV_VAR}: weight of {n} seats must be positive, got {w_s!r}")
        if n in out:
            raise ValueError(f"{EC.N_PLAYERS_SEATS_ENV_VAR}: {n} seats listed twice")
        out[n] = w
    return sorted(out.items())


def seat_mix(environ=None) -> List[Tuple[int, float]]:
    environ = os.environ if environ is None else environ
    return parse_seats(environ.get(EC.N_PLAYERS_SEATS_ENV_VAR, "")) or [(2, 1.0)]


def parse_seat_tribes(raw) -> Tuple[Tuple[int, ...], ...]:
    """"4,7;10,13;2" -> ((4, 7), (10, 13), (2,)): one tribe list per opponent (turn order after the learner)."""
    out = []
    for part in str(raw or "").split(";"):
        tribes = tuple(int(t) for t in part.split(",") if t.strip())
        for t in tribes:
            if not 2 <= t <= 17:
                raise ValueError(f"{EC.N_PLAYERS_SEAT_TRIBES_ENV_VAR}: tribe id {t}; the game's ids are 2 to 17")
        out.append(tribes)
    while out and not out[-1]:
        out.pop()
    if len(out) > EC.N_PLAYERS_MAX_SEATS - 1:
        raise ValueError(f"{EC.N_PLAYERS_SEAT_TRIBES_ENV_VAR}: at most {EC.N_PLAYERS_MAX_SEATS - 1} opponent lists")
    return tuple(out)


def seat_tribes(environ=None) -> Tuple[Tuple[int, ...], ...]:
    environ = os.environ if environ is None else environ
    return parse_seat_tribes(environ.get(EC.N_PLAYERS_SEAT_TRIBES_ENV_VAR, ""))


def seat_rng(map_seed: int) -> np.random.Generator:
    """The seat setup's generator: derived from the map seed only (never draws from the env's own stream)."""
    return np.random.default_rng([int(map_seed) & 0xFFFFFFFF, zlib.crc32(b"n_players_v1")])


def draw_seat_count(mix, rng: np.random.Generator) -> int:
    if len(mix) == 1:
        return int(mix[0][0])
    w = np.array([float(x) for _, x in mix], dtype=np.float64)
    return int(mix[int(rng.choice(len(mix), p=w / w.sum()))][0])


def opponent_tribe_lists(n_seats: int, first: int, per_seat, default) -> List[Tuple[int, ...]]:
    """The tribe list each opponent k = 1..n-1 draws from: per_seat[k-1] if given, else `default`; opponent 1's
    tribe is `first` (the env's existing opponent-tribe draw)."""
    out = [(int(first),)]
    for k in range(2, int(n_seats)):
        lst = per_seat[k - 1] if len(per_seat) >= k and per_seat[k - 1] else tuple(default)
        out.append(tuple(int(t) for t in lst))
    return out


def seat_order(learner_seat: int, n_seats: int) -> List[int]:
    """The seats after the learner's in turn order: [offset 1, offset 2, ...]."""
    return [(int(learner_seat) - 1 + k) % int(n_seats) + 1 for k in range(1, int(n_seats))]


def offset_of(me: int, seat: int, n_seats: int) -> int:
    return (int(seat) - int(me)) % max(2, int(n_seats))


# --- elimination and placement ----------------------------------------------------------------------------------------

def skipped_seats(prev_mover: int, new_mover: int, seats: Sequence[int], eliminated: Iterable[int]) -> List[int]:
    """The seats the turn passed over going from `prev_mover` to `new_mover` (cyclic turn order), not counting seats
    already eliminated: polybots-engine skips an eliminated seat, so these are the newly eliminated ones."""
    seats = list(seats)
    gone = set(int(s) for s in eliminated)
    n = len(seats)
    if prev_mover not in seats or new_mover not in seats or new_mover == prev_mover:
        return []
    i = seats.index(prev_mover)
    out = []
    for k in range(1, n):
        s = seats[(i + k) % n]
        if s == new_mover:
            break
        if s not in gone:
            out.append(int(s))
    return out


def placements(seats: Sequence[int], eliminated: Sequence[int], winner: int = 0) -> Dict[int, float]:
    """Place of every seat (1 = best). The k-th seat eliminated (0-based) places n - k; the winner (if any) places
    first; every other seat shares the mean of the places left (a timeout ranks the survivors equal)."""
    seats = [int(s) for s in seats]
    n = len(seats)
    place: Dict[int, float] = {}
    for k, s in enumerate(int(x) for x in eliminated):
        if s in seats and s not in place:
            place[s] = float(n - len(place))
    rest = [s for s in seats if s not in place]
    top = 1
    if int(winner) in rest:
        place[int(winner)] = 1.0
        rest.remove(int(winner))
        top = 2
    if rest:
        mean = (top + top + len(rest) - 1) / 2.0
        for s in rest:
            place[s] = float(mean)
    return place


def placement_reward(place: float, n_seats: int) -> float:
    """+1 for first, -1 for last, linear in between."""
    n = int(n_seats)
    if n < 2:
        return 0.0
    return float(1.0 - 2.0 * (float(place) - 1.0) / (n - 1))


# --- the observation block --------------------------------------------------------------------------------------------

def _field_rows(turn, kind: str):
    fields = list(turn.names.get(f"{kind}_fields", []))
    rows = np.asarray(turn.players if kind == "player" else turn.moves)
    return fields, (rows.reshape(-1, len(fields)) if len(fields) else np.zeros((0, 0)))


def observation_block(turn, p, me: int, n_seats: Optional[int] = None, eliminated: Iterable[int] = (),
                      city_mask: Optional[np.ndarray] = None) -> dict:
    """{"planes": float32 [N_PLAYERS_PLANE_DIM, W, H] (x-major), "scalars": float32 [OPPONENT_SLOTS,
    OPPONENT_SLOT_DIM]} of one view (`p`: tools/arena_bot.Planes of `turn`; `me`: the viewer's seat).

    Slot k-1 is the seat k places after ours in turn order (offset k), present when k < n_seats. Planes: 1 where an
    explored tile holds that seat's unit / belongs to its territory. Slot vector: tribe one-hot (zero until met), met,
    score / 1000 (zero until met), its cities we have seen / 10, at peace, seat offset one-hot, alive, and climate
    evidence (16 flags: the climates of the explored tiles of its territory, GAME_TRIBE_IDS order)."""
    from pol_env.Tribes.py.full_game import seat_count

    size = p.size
    n = int(n_seats) if n_seats else seat_count(turn)
    gone = set(int(s) for s in eliminated)
    planes = np.zeros((EC.N_PLAYERS_PLANE_DIM, size, size), dtype=np.float32)
    slots = np.zeros((EC.OPPONENT_SLOTS, EC.OPPONENT_SLOT_DIM), dtype=np.float32)
    g = p._grids
    zeros = np.zeros((size, size), dtype=np.int64)
    explored = np.asarray(g.get("explored", zeros)) == 1
    unit_kind = np.asarray(g.get("unit_kind", zeros))
    unit_owner = np.asarray(g.get("unit_owner", zeros))
    owner = np.asarray(g.get("owner", zeros))
    climate = np.asarray(g.get("climate", zeros))
    if city_mask is None:
        from tools import arena_bot as ab
        city_mask = ab.city_grid_mask(p)
    city_mask = explored & np.asarray(city_mask, dtype=bool)
    fields, rows = _field_rows(turn, "player")
    met = {}
    if len(fields):
        for r in rows:
            seat = int(r[fields.index("seat")])
            if seat > 0 and seat != int(me):
                met[seat] = r
    tribe_index = {t: i for i, t in enumerate(EC.GAME_TRIBE_IDS)}
    # the privileged view only (polybots_env.merge_views under POLYVISION_ALL_OPPONENT_VIEWS=1): every seat's tribe
    # from the game's setup, met or not (the opponent-tribe guess's labels for every slot); never on an actor's turn
    reveal = getattr(turn, "reveal_seat_tribes", None)
    for k in range(1, min(n, EC.OPPONENT_SLOTS + 1)):
        seat = (int(me) - 1 + k) % n + 1
        units = explored & (unit_kind > 0) & (unit_owner == seat)
        territory = explored & (owner == seat)
        planes[2 * (k - 1)][units] = 1.0
        planes[2 * (k - 1) + 1][territory] = 1.0
        o = slots[k - 1]
        row = met.get(seat)
        if row is not None:
            tribe = int(row[fields.index("tribe")])
            if tribe in tribe_index:
                o[EC.OPP_TRIBE_OFFSET + tribe_index[tribe]] = 1.0
            o[EC.OPP_MET_OFFSET] = 1.0
            o[EC.OPP_SCORE_OFFSET] = max(0, int(row[fields.index("score")])) / EC.TRIBE_INPUTS_SCORE_SCALE
            if "relation" in fields:
                o[EC.OPP_RELATION_OFFSET] = 1.0 if int(row[fields.index("relation")]) == RELATION_PEACE else 0.0
        if reveal is not None and int(reveal.get(seat, -1)) in tribe_index:
            o[EC.OPP_TRIBE_OFFSET:EC.OPP_TRIBE_OFFSET + EC.N_GAME_TRIBES] = 0.0
            o[EC.OPP_TRIBE_OFFSET + tribe_index[int(reveal[seat])]] = 1.0
        o[EC.OPP_CITIES_OFFSET] = float((city_mask & (owner == seat)).sum()) / EC.OPP_CITIES_SCALE
        o[EC.OPP_SEAT_OFFSET + k - 1] = 1.0
        o[EC.OPP_ALIVE_OFFSET] = 0.0 if seat in gone else 1.0
        for c in np.unique(climate[territory]).tolist():
            if int(c) in tribe_index:
                o[EC.OPP_CLIMATE_OFFSET + tribe_index[int(c)]] = 1.0
    return {"planes": planes, "scalars": slots.reshape(-1)}


# --- the observation vector -------------------------------------------------------------------------------------------

def insert_block(vec, src, dst, obs) -> np.ndarray:
    """The vector `vec` (layout `src`: the wrapper's, or the full game's) in the N-player layout `dst` (same board):
    the block of obs[N_PLAYERS_OBS_KEY] inserted after the planes and after the scalars."""
    vec = np.asarray(vec, dtype=np.float32).reshape(-1)
    if vec.shape[0] != src.expected_obs_dim:
        raise ValueError(f"observation of {vec.shape[0]} values; the {src.width}x{src.height} layout has "
                         f"{src.expected_obs_dim}")
    block = obs.get(EC.N_PLAYERS_OBS_KEY) if isinstance(obs, dict) else None
    if block is None:
        raise ValueError(f"the observation has no N-player block ({EC.N_PLAYERS_OBS_KEY}); translate it with "
                         f"{EC.N_PLAYERS_ENV_VAR}=1")
    if (not dst.n_players or dst.n_players_start != src.legacy_scalar_start or dst.n_tiles != src.n_tiles
            or dst.opponent_slot_scalar_start - dst.n_players_end + dst.n_players_start != src.expected_obs_dim):
        raise ValueError("the N-player layout does not extend the source layout")
    planes = np.asarray(block["planes"], dtype=np.float32).reshape(-1)
    scalars = np.asarray(block["scalars"], dtype=np.float32).reshape(-1)
    if planes.shape[0] != dst.n_players_end - dst.n_players_start or scalars.shape[0] != EC.N_PLAYERS_SCALAR_DIM:
        raise ValueError("N-player block of the wrong size")
    return np.concatenate([vec[: src.legacy_scalar_start], planes, vec[src.legacy_scalar_start:], scalars])


def remove_block(vec, dst) -> np.ndarray:
    """The inverse of insert_block."""
    vec = np.asarray(vec, dtype=np.float32).reshape(-1)
    return np.concatenate([vec[: dst.n_players_start], vec[dst.n_players_end:dst.opponent_slot_scalar_start],
                           vec[dst.opponent_slot_scalar_end:]]).astype(np.float32)
