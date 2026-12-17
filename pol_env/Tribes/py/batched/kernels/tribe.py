"""Vectorised combat tribe inputs (opt-in, POLYVISION_TRIBE_INPUTS=1; CHANGELOG 182).

`tribe_block(tiles, scalars, players, sel, game_tribes, reveal)` gives the 50 tribe scalars (`spec.TRIBE_SCALARS`) of
the selected slots, the same values the legacy path computes with

    tr = arena_bot.translate(turn, turns_ended, game_tribes=(ours, theirs))   # gameTribe, met, climateSeen
    TribesGymWrapper._tribe_input_scalars(tr.obs["tribes"], 0, reveal)       # one-hots, met bit, score
    TribesGymWrapper._climate_seen_scalars(tr.obs["climateSeen"], 121)       # 16 climate-seen flags

- own tribe: the game's setup (`ours`), else our row of the view's player table;
- the opponent: shown once met (its row is in the player table: polybots-engine lists only met players), or always
  with `reveal` (the privileged critic's merged view, `revealOpponentTribe`); its tribe from the setup (`theirs`),
  else its row; its score from its row (0 when it has none);
- climate seen: 1 for each game tribe id 2..17 with an explored tile of that climate.
A tribe id outside 2..17 leaves its one-hot at zero, as `environment_contract.tribe_one_hot`.

No fallback is needed: every input is in the tick arrays, and `tools/tests/test_batched_tribe_inputs.py` checks the
block against the legacy translation on real games, both seats, before and after contact, revealed or not.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from pol_env.Tribes.py import environment_contract as _ec
from pol_env.Tribes.py.batched import spec
from pol_env.Tribes.py.batched.kernels import base_obs as B

N_TRIBES = len(_ec.GAME_TRIBE_IDS)
_TRIBE0 = int(_ec.GAME_TRIBE_IDS[0])
_EXPL = B._P["explored"]
_CLIM = B._P["climate"]


def _one_hot(ids: np.ndarray) -> np.ndarray:
    """[g] game tribe ids (-1 unknown) -> float32 [g, 16]."""
    out = np.zeros((len(ids), N_TRIBES), np.float32)
    k = ids - _TRIBE0
    ok = (k >= 0) & (k < N_TRIBES)
    out[np.flatnonzero(ok), k[ok]] = 1.0
    return out


def tribe_block(tiles, scalars, players, sel, game_tribes: Optional[np.ndarray] = None,
                reveal=False) -> np.ndarray:
    """float32 [len(sel), 50]. `tiles` [G,29,121], `scalars` [G,3] (viewer seat first), `players` [G,4,4]
    (seat, tribe, relation, score; seat -1 for an empty row). `game_tribes`: int [len(sel), 2] (ours, theirs; -1 =
    not given, read from the player table instead) or None. `reveal`: bool or bool [len(sel)]."""
    sel = np.asarray(sel, dtype=np.int64).reshape(-1)
    g = len(sel)
    out = np.zeros((g, spec.TRIBE_DIM), np.float32)
    if g == 0:
        return out
    me = np.asarray(scalars)[sel, 0].astype(np.int64)
    pl = np.asarray(players)[sel].astype(np.int64)                  # [g, 4, 4]
    seat = pl[:, :, 0]
    is_me = seat == me[:, None]
    my_row = np.where(is_me.any(axis=1), np.argmax(is_me, axis=1), 0)   # translate: tribe_rows[0] without a match
    other = (seat != me[:, None]) & (seat != -1)
    met = other.any(axis=1)
    opp_row = np.argmax(other, axis=1)                              # the first other row (translate's others[0])
    ar = np.arange(g)
    own = pl[ar, my_row, 1]
    opp = np.where(met, pl[ar, opp_row, 1], -1)
    score = np.where(met, pl[ar, opp_row, 3], 0).astype(np.float64)
    if game_tribes is not None:
        gt = np.asarray(game_tribes, dtype=np.int64).reshape(g, 2)
        own = np.where(gt[:, 0] >= 0, gt[:, 0], own)
        opp = np.where(gt[:, 1] >= 0, gt[:, 1], opp)
    shown = np.broadcast_to(np.asarray(reveal, dtype=bool), (g,)) | met
    o = _ec.TRIBE_OWN_OFFSET
    out[:, o:o + N_TRIBES] = _one_hot(own)
    o = _ec.TRIBE_OPPONENT_OFFSET
    out[:, o:o + N_TRIBES] = _one_hot(np.where(shown, opp, -1))
    out[:, _ec.TRIBE_MET_OFFSET] = met.astype(np.float32)
    out[:, _ec.TRIBE_SCORE_OFFSET] = np.where(shown, score / _ec.TRIBE_INPUTS_SCORE_SCALE, 0.0).astype(np.float32)
    t = np.asarray(tiles)[sel]
    clim = np.where(t[:, _EXPL] == 1, t[:, _CLIM].astype(np.int64), -1)   # [g, 121]
    ids = np.asarray(_ec.GAME_TRIBE_IDS, dtype=np.int64)
    o = _ec.TRIBE_CLIMATE_OFFSET
    out[:, o:o + N_TRIBES] = (clim[:, :, None] == ids[None, None, :]).any(axis=1).astype(np.float32)
    return out


def game_tribes_array(pairs) -> np.ndarray:
    """int64 [n, 2] from a list of (ours, theirs) pairs or None (None entries -> -1)."""
    out = np.full((len(pairs), 2), -1, np.int64)
    for k, p in enumerate(pairs):
        if p is None:
            continue
        a, b = p
        out[k, 0] = -1 if a is None else int(a)
        out[k, 1] = -1 if b is None else int(b)
    return out
