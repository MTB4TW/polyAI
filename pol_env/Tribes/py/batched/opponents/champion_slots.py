"""The numpy champion (tools/kevinz_bot/champion.py) for many slots at once (batched-pipeline plan M2, E1).

    act_many(seats, games, mode) -> int32[k] engine rows

- `exact`: `seat.move_game(game)` per slot: the champion's own code, one state at a time. Parity and evaluation
  always use it.
- `batched`: every slot's view and planes built at once (`ChampionSeat.prepare_many`, bit-exact by the champion's
  own fast path), ONE network trunk + pooled/global/critic pass over the whole batch, then each slot's three heads
  with its own policy (its own `:sample` rng). Plan E1: the pooled/global/critic matmuls run over the batch, so a
  state's numbers may depend on the batch it is in. Production may use it only after
  test_batched_champion.py::test_act_batch_equals_move_game passes.
- `pairsafe`: the same, but only the trunk is batched (`_trunk_fast` is per state by construction: one GEMM per
  (state, row)); pooled/global/critic run per state exactly as a batch of one does (`act_batch_pairsafe`). M5h:
  pooled/global/critic and the three heads run as stacked matmuls with the per-state core shapes
  (`champion_fast`, bitwise equal to the per-state code, selftested per network); the M2 per-state loops remain
  the fallback (and `POLYVISION_BATCHED_CHAMPION_STACKED=0`).

Weights come only from KEVINZ_CHAMPION_WEIGHTS (hash-checked by champion.load_params); nothing here reads or stores
them. champion.py is imported, never edited.
"""

from __future__ import annotations

import os
from typing import Callable, List, Literal, Sequence, Tuple

import numpy as np

Mode = Literal["exact", "batched", "pairsafe"]
STATS = {"calls": 0, "states": 0, "fallback_rows": 0, "stacked_heads": 0}
# M5h (opponents/champion_fast.py): pairsafe runs the per-state arithmetic as stacked matmuls and both modes run the
# heads stacked, bitwise equal to the per-state code (selftest per network; else the loops below). Set
# POLYVISION_BATCHED_CHAMPION_STACKED=0 for the M2 loops (A/B).
STACKED = [str(os.environ.get("POLYVISION_BATCHED_CHAMPION_STACKED", "1")).strip().lower()
           not in ("0", "false", "no", "off")]


# M5h: every slot's EngineGame carries its own engine-names dict (equal contents), and ChampionSeat.prepare_many takes
# its batched fast path only when all turns share ONE names object (else it runs `prepare` per item: ~10x slower per
# state). act_many hands prepare_many shallow copies of the turns whose `names` is one canonical dict with the same
# contents (the champion reads names by value; the slot's own turn objects are not touched).
# POLYVISION_BATCHED_CHAMPION_SHARE_NAMES=0 turns it off (A/B).
SHARE_NAMES = [str(os.environ.get("POLYVISION_BATCHED_CHAMPION_SHARE_NAMES", "1")).strip().lower()
               not in ("0", "false", "no", "off")]
_NAMES: dict = {}          # id(names) -> (names, canonical): the slot games' names objects live as long as the games
_CANON: list = []          # the canonical names dicts (one per distinct contents)


def _canonical_names(names):
    hit = _NAMES.get(id(names))
    if hit is not None and hit[0] is names:
        return hit[1]
    canon = next((c for c in _CANON if c == names), None)
    if canon is None:
        canon = names
        _CANON.append(names)
    if len(_NAMES) > 65536:
        _NAMES.clear()
    _NAMES[id(names)] = (names, canon)
    return canon


def _shared_names(turn):
    if turn is None or not isinstance(getattr(turn, "names", None), dict):
        return turn
    canon = _canonical_names(turn.names)
    if canon is turn.names:
        return turn
    from types import SimpleNamespace
    t = SimpleNamespace(**vars(turn))
    t.names = canon
    return t


def _CF():
    from pol_env.Tribes.py.batched.opponents import champion_fast
    return champion_fast


def _C():
    from tools.kevinz_bot import champion as C
    return C


def encode_batched(net, boards: np.ndarray, globs: np.ndarray):
    """Network.encode over the whole batch (what ChampionPolicy.act_batch does)."""
    return net.encode(boards, globs)


def encode_pairsafe(net, boards: np.ndarray, globs: np.ndarray):
    """Network.encode with the trunk batched and everything after the trunk per state, as encode(board[None],
    glob[None]) computes it. Falls back to per-state encode when the fast trunk does not apply."""
    C = _C()
    p = net.p
    x_in = np.asarray(boards, dtype=np.float32)
    bsz = x_in.shape[0]
    with np.errstate(all="ignore"):
        if not (C._FAST[0] and C._fast_trunk_ok(net, x_in[:1], np.asarray(globs[:1]))):
            outs = [net.encode(x_in[k:k + 1], globs[k:k + 1]) for k in range(bsz)]
            return (np.concatenate([o[0] for o in outs]), np.concatenate([o[1] for o in outs]),
                    np.concatenate([o[2] for o in outs]))
        trunk = C._trunk_fast(net, x_in)
        tiles_all = trunk.reshape(bsz, -1, net.width)
        gs, vals = [], []
        for k in range(bsz):
            tiles = tiles_all[k:k + 1]
            glob32 = np.asarray(globs[k:k + 1]).astype(np.float32)
            pooled = np.concatenate((tiles.mean(1), tiles.max(1), glob32), axis=-1)
            g = C._silu(C._layer_norm(pooled @ p["global.w"] + p["global.b"]) * p["norm.scale"] + p["norm.bias"])
            critic = C._silu(C._layer_norm(pooled @ p["critic_hidden.w"] + p["critic_hidden.b"]))
            value = (critic @ p["value.w"] + p["value.b"])[:, 0]
            gs.append(g)
            vals.append(value)
        return tiles_all, np.concatenate(gs), np.concatenate(vals)


def heads(policy, net, tiles, g, cat, size: int) -> Tuple[int, int, int]:
    """ChampionPolicy._act after the trunk: family, source, target with this policy's own _pick (and rng)."""
    n = size * size
    with np.errstate(all="ignore"):
        f, _ = policy._pick(net.family_logits(g), cat.family_mask())
        s, _ = policy._pick(net.source_logits(tiles, f), cat.source_mask(f, n))
        t, _ = policy._pick(net.target_logits(tiles, g, f, s), cat.target_mask(f, s, n))
    return (int(f), int(s), int(t))


def act_prepared(policies: Sequence, boards, globs, cats, size: int, mode: Mode) -> List[Tuple[int, int, int]]:
    """Triples for prepared states (one policy per state; they must share one network's parameters)."""
    if not len(boards):
        return []
    net = policies[0].net
    B, Gl = np.stack(boards), np.stack(globs)
    if mode not in ("batched", "pairsafe"):
        raise ValueError(f"act_prepared mode {mode!r}")
    stacked = STACKED[0] and _CF().fast_ok(net, B, Gl)
    if mode == "pairsafe" and stacked:  # M5h: the per-state arithmetic as stacked matmuls (bitwise; champion_fast)
        tiles, g, _ = _CF().encode_stacked(net, B, Gl)
    elif mode == "batched":
        tiles, g, _ = encode_batched(net, B, Gl)
    else:
        tiles, g, _ = encode_pairsafe(net, B, Gl)
    if stacked:  # heads: exact on any (tiles, g), so the batched mode uses them too
        STATS["stacked_heads"] += len(policies)
        return _CF().heads_stacked(policies, net, tiles, g, cats, size)
    return [heads(pol, net, tiles[k], g[k], cats[k], size) for k, pol in enumerate(policies)]


def act_batch_pairsafe(policy, prepared) -> np.ndarray:
    """Triples (int32[k,3]) for prepared (board, glob, cat) states with ONE policy: trunk batched; pooled /
    global / critic per state."""
    boards = [p[0] for p in prepared]
    globs = [p[1] for p in prepared]
    cats = [p[2] for p in prepared]
    size = int(round(np.asarray(boards[0]).shape[0])) if len(boards) else 11
    return np.asarray(act_prepared([policy] * len(prepared), boards, globs, cats, size, "pairsafe"), dtype=np.int32)


def act_many(seats: Sequence, games: Sequence, mode: Mode = "exact") -> np.ndarray:
    """Engine rows (int32[k]) of each seat's move in its game. Each seat's memory and counts end as move_game
    leaves them."""
    STATS["calls"] += 1
    STATS["states"] += len(seats)
    if mode == "exact":
        return np.asarray([int(s.move_game(g)) for s, g in zip(seats, games)], dtype=np.int32)
    C = _C()
    if len({id(s) for s in seats}) != len(seats):
        raise ValueError("act_many: every slot needs its own ChampionSeat (memory, rng)")
    items = []
    for s, g in zip(seats, games):
        turn = g.turn()
        other = g.other_turn() if hasattr(g, "other_turn") else None
        if SHARE_NAMES[0]:
            turn, other = _shared_names(turn), _shared_names(other)
        items.append((s, turn, other, C.progression_row(g), C._output_row(g, "city_work")))
    prepared = C.ChampionSeat.prepare_many(items)
    rows = np.full(len(seats), -1, dtype=np.int32)
    todo = []
    for k, p in enumerate(prepared):
        if isinstance(p, int):
            rows[k] = int(p)
            STATS["fallback_rows"] += 1
        else:
            todo.append(k)
    if todo:
        size = int(items[todo[0]][1].size)
        triples = act_prepared([seats[k].policy for k in todo], [prepared[k][1] for k in todo],
                               [prepared[k][2] for k in todo], [prepared[k][3] for k in todo], size, mode)
        for k, tri in zip(todo, triples):
            v, _, _, cat = prepared[k]
            rows[k] = int(seats[k].finish(items[k][1], v, cat, tri))
    return rows


def decider(mode: Mode) -> Callable:
    """SlotMachine decider for ("decide", "champion", slot_env) requests."""
    def decide(items):
        envs = [env for _, env in items]
        return act_many([e.opponent_seat_policy for e in envs], [e.game for e in envs], mode).tolist()
    return decide
