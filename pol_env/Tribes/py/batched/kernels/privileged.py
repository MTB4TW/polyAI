"""Vectorised privileged-critic observation kernel (batched-pipeline plan, milestone M5c).

`privileged(ta, other, sel, out, turns)` writes the whole float32 [22423] row of the privileged observation for
the selected slots. The oracle is the legacy env's `_info` (polybots_env.py, `if self.privileged_obs:`):

    merged = merge_views(learner_turn, other_turn)          # learner tiles + the other seat's view where hidden
    full = translate(merged, turns_ended, with_moves=False)
    vec = encoder.array(full.obs, turns_ended)              # no polybots_extra block: zeros there

Here `merge_views` is a masked select over the engine tile planes (`merge_tiles`), and the base observation of the
merged view comes from `base_obs.compute`, the same code the actor's base observation uses. The polybots_extra
columns `[7139, 22022)` and `[22183, 22423)` are written as zeros, because the legacy path never attaches extras
to the merged view.

merge_views, per tile (learner planes L, other seat's planes O, `their` = the other view's viewer seat):
  hidden = L.explored != 1 and O.explored == 1   -> every plane from O, explored = 1
  unseen = O.unit_kind > 0 and O.unit_owner == their and merged.unit_kind <= 0
                                                 -> every `unit_*` plane from O
The learner's scalars, players and tech stand (merge_views copies only the tiles).

Fallback: base_obs's own conditions on the merged view (see base_obs.py).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from pol_env.Tribes.py.batched import kernels as K
from pol_env.Tribes.py.batched import spec
from pol_env.Tribes.py.batched.kernels import base_obs as B

_EXPL = B._P["explored"]
_KIND = B._P["unit_kind"]
_UOWN = B._P["unit_owner"]
_UNIT = np.zeros(len(B.TILE_PLANES), dtype=bool)
_UNIT[list(B.UNIT_PLANES)] = True
_READ_IS_UNIT = _UNIT[B.READ_PLANES]          # which of base_obs's gathered planes are unit planes
_R_EXPL = B.R_EXPL
_R_KIND = B.R_KIND


def merge_tiles(tiles: np.ndarray, other_tiles: np.ndarray, their_seat: np.ndarray) -> np.ndarray:
    """merge_views on full engine tiles: int16 [g,29,121] from the learner's and the other seat's [g,29,121]."""
    L = np.asarray(tiles)
    O = np.asarray(other_tiles)
    hidden = (L[:, _EXPL] != 1) & (O[:, _EXPL] == 1)                       # [g,121]
    M = np.where(hidden[:, None, :], O, L)
    M[:, _EXPL] = np.where(hidden, 1, M[:, _EXPL])
    unseen = (O[:, _KIND] > 0) & (O[:, _UOWN] == np.asarray(their_seat)[:, None]) & (M[:, _KIND] <= 0)
    M[:, _UNIT] = np.where(unseen[:, None, :], O[:, _UNIT], M[:, _UNIT])
    return M


def merged_planes(tiles: np.ndarray, other_tiles: np.ndarray, sel: np.ndarray, their_seat: np.ndarray) -> np.ndarray:
    """merge_views restricted to the planes base_obs reads, already in observation cell order: the same values as
    gather_planes(merge_tiles(...)), without building the 29 merged planes."""
    L = B.gather_planes(tiles, sel)
    O = B.gather_planes(other_tiles, sel)
    hidden = (L[:, _R_EXPL] != 1) & (O[:, _R_EXPL] == 1)
    M = np.where(hidden[:, None, :], O, L)
    M[:, _R_EXPL] = np.where(hidden, 1, M[:, _R_EXPL])
    r_uown = int(np.flatnonzero(B.READ_PLANES == _UOWN)[0])
    unseen = (O[:, _R_KIND] > 0) & (O[:, r_uown] == np.asarray(their_seat)[:, None]) & (M[:, _R_KIND] <= 0)
    M[:, _READ_IS_UNIT] = np.where(unseen[:, None, :], O[:, _READ_IS_UNIT], M[:, _READ_IS_UNIT])
    return M


def privileged(ta, other, sel: np.ndarray, out: np.ndarray, turns: np.ndarray, rows: Optional[np.ndarray] = None,
               cfg: Optional[B.BaseObsConfig] = None) -> np.ndarray:
    """Write the privileged observation (full row) of slots `sel` into `out[rows]`. `ta`: the learner's tick arrays
    (tiles, scalars, players, tech); `other`: the other seat's views (OtherArrays: tiles, scalars). `turns`: the
    learner's turns_ended per selected slot. Returns ok bool [len(sel)]."""
    sel = np.asarray(sel, dtype=np.int64).reshape(-1)
    rows = np.arange(len(sel), dtype=np.int64) if rows is None else np.asarray(rows, dtype=np.int64).reshape(-1)
    turns = np.asarray(turns, dtype=np.int64).reshape(-1)
    if not (len(rows) == len(sel) == len(turns)):
        raise ValueError("privileged: sel, rows and turns differ in length")
    if len(sel) == 0:
        return np.zeros(0, dtype=bool)
    cfg = cfg or B.default_config()
    their = np.asarray(other.scalars)[sel, 0].astype(np.int64)
    T = merged_planes(ta.tiles, other.tiles, sel, their)
    sc = np.asarray(ta.scalars)[sel]
    P, S, ok = B.compute(T, sc[:, 0], sc[:, 2], np.asarray(ta.players)[sel], np.asarray(ta.tech)[sel], turns, cfg)
    g = len(sel)
    if g == 1 or (rows[-1] - rows[0] == g - 1 and np.all(np.diff(rows) == 1)):
        r = slice(int(rows[0]), int(rows[0]) + g)
    else:
        r = rows
    sp = spec.Spec(spec.side_of(P.shape[-1]))      # the board side (veckernel; spec.Spec(11): the module slices)
    out[r, :sp.pbx_obs.start] = P.reshape(g, -1)
    out[r, sp.pbx_obs] = 0.0
    out[r, sp.base_scalars] = S
    out[r, sp.pbx_scalars] = 0.0
    return ok


class PrivilegedVec:
    """Kernel("privileged", "vec"): writes out.priv[out.rows(sel)] (full rows) from ctx.tick and ctx.tick.other()
    (or ctx.extras["other"], an OtherArrays-like object)."""
    name = "privileged"
    impl = "vec"

    def __init__(self, cfg: Optional[B.BaseObsConfig] = None):
        self.cfg = cfg
        self._names_ok: list = []

    def __call__(self, ctx, sel, out) -> np.ndarray:
        sel = np.asarray(sel, dtype=np.int64)
        B._check_ctx_names(ctx, self._names_ok)
        cfg = self.cfg or ctx.extras.get("base_obs_config") or B.default_config()
        other = ctx.extras.get("other") or ctx.tick.other()
        return privileged(ctx.tick, other, sel, out.priv, B.viewer_turns(ctx, sel), rows=out.rows(sel), cfg=cfg)


def legacy_privileged_vector(encoder, learner_turn, other_turn, turns_ended: int, game_tribes=None) -> np.ndarray:
    """The legacy env's privileged obs of one state (polybots_env._info). `game_tribes`: (ours, theirs) from the
    game's setup, for the tribe inputs (CHANGELOG 182; ignored without them)."""
    from pol_env.Tribes.py.polybots_env import merge_views
    from tools import arena_bot as ab

    merged = merge_views(learner_turn, other_turn)
    full = ab.translate(merged, int(turns_ended), with_moves=False, game_tribes=game_tribes)
    obs = full.obs
    obs["revealOpponentTribe"] = True  # tribe inputs: the critic sees the opponent's tribe (and score), as _info
    return np.asarray(encoder.array(obs, int(turns_ended)), dtype=np.float32)


def slot_other_turn(other, i: int, names: dict):
    from types import SimpleNamespace

    return SimpleNamespace(game=f"slot{i}", seat=int(other.scalars[i][0]), size=spec.side_of(np.shape(other.tiles[i])[-1]),
                           tiles=other.tiles[i],
                           scalars=other.scalars[i], players=other.players[i], tech=other.tech[i],
                           moves=np.zeros((0, len(names["move_fields"])), dtype=np.int32),
                           previews=np.zeros((0, 4), dtype=np.int16), names=names)


class PrivilegedLegacy:
    """Kernel("privileged", "legacy"): merge_views + translate + encoder.array per slot (ctx.extras["encoder"]).
    Registered only when M2's kernels/legacy.py has not registered one."""
    name = "privileged"
    impl = "legacy"

    def __call__(self, ctx, sel, out) -> np.ndarray:
        sel = np.asarray(sel, dtype=np.int64)
        enc = ctx.extras["encoder"]
        names = B._names_of(ctx)
        other = ctx.extras.get("other") or ctx.tick.other()
        turns = B.viewer_turns(ctx, sel)
        rows = out.rows(sel)
        for k, i in enumerate(sel.tolist()):
            out.priv[rows[k]] = legacy_privileged_vector(enc, B.slot_turn(ctx.tick, i, names),
                                                         slot_other_turn(other, i, names), int(turns[k]))
        return np.ones(len(sel), dtype=bool)


K.register("privileged", "vec", PrivilegedVec)
if not K.registered("privileged", "legacy"):
    K.register("privileged", "legacy", PrivilegedLegacy)
