"""Shared plumbing of the M5e vec kernels (`pbx.terrain`, `pbx.territory`, `pbx.opponent`).

`PbxInputs` gathers what one group needs for the selected slots of a tick: the mover's tile planes (engine order,
tile y*11+x), scalars, players and tech, the mover's `turns_ended`, the seat memory dict of each slot (the legacy
format, `polybots_extra.Ctx.memory`), and one decoded record per legal row of the tick's `LegalCSR` (engine kind,
source, target, option, and the target / source tile the legacy legal dicts carry).

Inputs a kernel reads from the `TickContext` (documented here because the frozen contract leaves them to `extras`):

- `ctx.tick`: `engine_batch.TickArrays` (tiles, scalars, players, tech, moves_off, moves).
- `ctx.legal`: the tick's `LegalCSR`, rows per *output row* (`out.rows(sel)`); `raw_row` is the engine move row of
  the slot (its index among the slot's moves). None: no legal features are written.
- `ctx.extras["pbx_memory"]`: indexable by slot -> the memory dict of the seat that is to move in that slot (the
  same dict object the legacy env passes as `Ctx.memory`), or None (no memory: the privileged critic's input).
  Missing key: no memory for any slot.
- `ctx.extras["turns_ended"]`: indexable by slot -> the mover's `EngineGame.turns_ended[mover]`; else
  `ctx.state.turns_ended[slot, viewer]` (SlotState); else `ctx.games[slot].turns_ended[viewer]`.
- `ctx.extras["engine_names"]`: the engine's names (`polybots_env.engine_names`); default: the installed engine's.

A row of the CSR must be one the legacy translation expresses (the catalog guarantees it); a row whose engine kind
the decoder does not know makes its slot `ok=False` (the dispatcher's legacy kernel redoes it).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import List, Optional, Sequence

import numpy as np

from pol_env.Tribes.py.batched import spec

SIZE = spec.BOARD
N = spec.NT

# How the legacy translation (tools/arena_bot.translate_moves) places a row's target tile, by engine kind.
T_NONE, T_DST, T_SRC, T_DST_ELSE_SRC, T_SRC_ELSE_DST, T_UNKNOWN = 0, 1, 2, 3, 4, 5
_KIND_RULE = {
    "EndTurn": T_NONE, "BreakPeace": T_NONE, "Research": T_NONE,
    "Move": T_DST, "Attack": T_DST,                                  # MOVE / ATTACK / CONVERT: dst
    "Disband": T_SRC, "HealOthers": T_SRC, "Recover": T_SRC, "Promote": T_SRC, "ExamineRuins": T_SRC,
    "Build": T_DST_ELSE_SRC, "Destroy": T_DST_ELSE_SRC, "Capture": T_DST_ELSE_SRC,
    "CityReward": T_DST_ELSE_SRC,                                    # _reward_city_tile: target, else source
    "Train": T_SRC_ELSE_DST,                                         # SPAWN: the city at source, else target
}

_NAMES = None


def default_names() -> dict:
    global _NAMES
    if _NAMES is None:
        from pol_env.Tribes.py import polybots_env as pe

        _NAMES = pe.engine_names(pe.import_engine())
    return _NAMES


class _NameTables:
    """Per engine-names lookups (cached by the identity of the names' kinds dict)."""

    def __init__(self, names: dict):
        self.names = names
        self.pi = {n: i for i, n in enumerate(names["tile_planes"])}
        self.si = {n: i for i, n in enumerate(names["scalar_fields"])}
        self.pf = {n: i for i, n in enumerate(names["player_fields"])}
        mf = {n: i for i, n in enumerate(names["move_fields"])}
        self.mcols = (mf["kind"], mf["source"], mf["target"], mf["option"])
        kinds = {str(k): int(v) for k, v in names["kinds"].items()}
        self.kind = kinds
        top = max(kinds.values()) + 2
        rule = np.full(top, T_UNKNOWN, dtype=np.int8)
        for k, r in _KIND_RULE.items():
            if k in kinds:
                rule[kinds[k]] = r
        self.rule = rule
        self.k_move = kinds.get("Move", -10)
        self.k_build = kinds.get("Build", -10)
        self.k_research = kinds.get("Research", -10)


_TABLES: dict = {}


def tables(names: dict) -> _NameTables:
    key = id(names["kinds"])
    t = _TABLES.get(key)
    if t is None or t.names is not names:
        t = _TABLES[key] = _NameTables(names)
    return t


def _index_seq(obj, sel: np.ndarray) -> list:
    if obj is None:
        return [None] * len(sel)
    if isinstance(obj, np.ndarray) and obj.dtype != object:
        return [obj[int(s)] for s in sel]
    return [obj[int(s)] for s in sel]


def csr_rows(ctx, sel: np.ndarray, out_rows: np.ndarray):
    """(feature row indices int64[R], row -> position in sel int64[R], raw engine rows int64[R], offsets[g+1])."""
    g = len(sel)
    legal = getattr(ctx, "legal", None)
    if legal is None:
        z = np.zeros(0, np.int64)
        return z, z, z, np.zeros(g + 1, np.int64)
    starts = np.asarray(legal.offsets, np.int64)[out_rows]
    counts = np.asarray(legal.offsets, np.int64)[out_rows + 1] - starts
    off = np.zeros(g + 1, np.int64)
    np.cumsum(counts, out=off[1:])
    R = int(off[-1])
    pos = np.repeat(np.arange(g, dtype=np.int64), counts)
    fidx = np.arange(R, dtype=np.int64) - off[pos] + starts[pos]
    raw = np.asarray(legal.raw_row, np.int64)[fidx]
    return fidx, pos, raw, off


class PbxInputs:
    """The selected slots' inputs, engine tile order. Planes are read lazily by name (`plane("owner")` int16[g,N])."""

    def __init__(self, tick, sel: np.ndarray, names: dict, turns_ended: np.ndarray, memory: Sequence,
                 row_pos: np.ndarray, raw_rows: np.ndarray, row_off: np.ndarray):
        self.sel = np.asarray(sel, np.int64)
        self.g = g = len(self.sel)
        self.names = names
        self.tb = tb = tables(names)
        self._all_tiles = np.asarray(tick.tiles)                           # int16[G,P,N], read per plane
        self._full = g == len(self._all_tiles) and bool((self.sel == np.arange(g)).all())
        self._planes = {}
        self.scalars = np.asarray(tick.scalars)[self.sel]
        self.players = np.asarray(tick.players)[self.sel]
        self.tech = np.asarray(tick.tech)[self.sel]
        self.me = self.scalars[:, tb.si["viewer"]].astype(np.int64)
        self.turns_ended = np.asarray(turns_ended, np.int64).reshape(g)
        self.memory = list(memory)
        self.ok = np.ones(g, dtype=bool)
        if self._all_tiles.ndim != 3 or self._all_tiles.shape[2] != N:
            self.ok[:] = False
        # legal rows
        self.row_pos = np.asarray(row_pos, np.int64)
        self.row_off = np.asarray(row_off, np.int64)
        R = self.R = len(self.row_pos)
        if R:
            moves_off = np.asarray(tick.moves_off, np.int64)
            gm = moves_off[self.sel][self.row_pos] + np.asarray(raw_rows, np.int64)
            n_moves = (moves_off[self.sel + 1] - moves_off[self.sel])[self.row_pos]
            bad_row = (raw_rows < 0) | (raw_rows >= n_moves)
            mv = np.asarray(tick.moves)[np.where(bad_row, 0, gm)]
            kc, sc, tc, oc = tb.mcols
            self.kind = mv[:, kc].astype(np.int64)
            self.src = mv[:, sc].astype(np.int64)
            self.dst = mv[:, tc].astype(np.int64)
            self.option = mv[:, oc].astype(np.int64)
            rule = tb.rule[np.clip(self.kind, 0, len(tb.rule) - 1)]
            rule = np.where((self.kind < 0) | (self.kind >= len(tb.rule)), T_UNKNOWN, rule)
            src_ok, dst_ok = self.src >= 0, self.dst >= 0
            tgt = np.full(R, -1, np.int64)
            tgt = np.where(rule == T_DST, self.dst, tgt)
            tgt = np.where(rule == T_SRC, self.src, tgt)
            tgt = np.where(rule == T_DST_ELSE_SRC, np.where(dst_ok, self.dst, self.src), tgt)
            tgt = np.where(rule == T_SRC_ELSE_DST, np.where(src_ok, self.src, self.dst), tgt)
            bad = bad_row | (rule == T_UNKNOWN) | ((rule != T_NONE) & ((tgt < 0) | (tgt >= N)))
            bad |= (rule == T_DST) & ~(src_ok & dst_ok)
            if bad.any():
                self.ok[np.unique(self.row_pos[bad])] = False
            self.tgt = np.where(bad | (rule == T_NONE), -1, tgt)      # engine tile, -1: no target tile
            self.is_move = (self.kind == tb.k_move) & ~bad
            self.msrc = np.where(self.is_move, self.src, -1)
        else:
            z = np.zeros(0, np.int64)
            self.kind = self.src = self.dst = self.option = self.tgt = self.msrc = z
            self.is_move = np.zeros(0, bool)

    def plane(self, name: str) -> np.ndarray:
        """int16 [g, N] (read-only: may be a view of the tick)."""
        a = self._planes.get(name)
        if a is None:
            k = self.tb.pi[name]
            a = self._all_tiles[:, k] if self._full else self._all_tiles[self.sel, k]
            self._planes[name] = a
        return a

    def has_memory(self, i: int) -> bool:
        return self.memory[i] is not None


def gather_inputs(ctx, sel: np.ndarray, out) -> "tuple[PbxInputs, np.ndarray, np.ndarray]":
    """(inputs, output rows, feature row indices) for a kernel call."""
    sel = np.asarray(sel, np.int64)
    out_rows = out.rows(sel)
    fidx, pos, raw, off = csr_rows(ctx, sel, out_rows)
    extras = getattr(ctx, "extras", None) or {}
    names = extras.get("engine_names") or default_names()
    tick = ctx.tick
    te = extras.get("turns_ended")
    if te is not None:
        turns = np.array([int(v) for v in _index_seq(te, sel)], np.int64)
    else:
        viewer = np.asarray(tick.scalars)[sel, tables(names).si["viewer"]].astype(np.int64)
        st = getattr(ctx, "state", None)
        if st is not None and getattr(st, "turns_ended", None) is not None:
            turns = np.asarray(st.turns_ended)[sel, viewer].astype(np.int64)
        elif getattr(ctx, "games", None) is not None:
            turns = np.array([int(ctx.games[int(s)].turns_ended.get(int(v), 0)) for s, v in zip(sel, viewer)],
                             np.int64)
        else:
            raise ValueError("pbx kernel: no turns_ended source (extras['turns_ended'], state or games)")
    memory = _index_seq(extras.get("pbx_memory"), sel)
    return PbxInputs(tick, sel, names, turns, memory, pos, raw, off), out_rows, fidx


# --- output slices -------------------------------------------------------------------------------------------------

def group_slices(group: str):
    """(obs plane slice, obs scalar slice, feats column slice) of one polybots_extra group."""
    from pol_env.Tribes.py import polybots_extra as pbx

    p = s = l = 0
    for m in pbx.group_modules():
        name = m.__name__.rsplit(".", 1)[-1]
        if name == group:
            ps = slice(spec.PBX_OBS.start + p * N, spec.PBX_OBS.start + (p + len(m.PLANES)) * N)
            ss = slice(spec.PBX_SCALARS.start + s, spec.PBX_SCALARS.start + s + len(m.SCALARS))
            ls = slice(spec.LEGAL_PBX.start + l, spec.LEGAL_PBX.start + l + len(m.LEGAL))
            return ps, ss, ls
        p, s, l = p + len(m.PLANES), s + len(m.SCALARS), l + len(m.LEGAL)
    raise KeyError(group)


def write_outputs(group: str, out, out_rows: np.ndarray, fidx: np.ndarray, planes, scalars, legal) -> None:
    ps, ss, ls = group_slices(group)
    g = len(out_rows)
    if out.obs is not None:
        if ps.stop > ps.start:
            out.obs[out_rows, ps] = np.asarray(planes, np.float32).reshape(g, -1)
        out.obs[out_rows, ss] = scalars
    if out.feats is not None and len(fidx):
        out.feats[fidx, ls] = legal


# --- the legacy kernel (per slot, through translate + the group's compute) ----------------------------------------

def slot_turn(tick, slot: int, names: dict, size: int = SIZE) -> SimpleNamespace:
    """The mover's turn of one slot, as EngineGame.turn() builds it."""
    off = np.asarray(tick.moves_off)
    a, b = int(off[slot]), int(off[slot + 1])
    prev = getattr(tick, "previews", None)
    scalars = np.asarray(tick.scalars[slot])
    return SimpleNamespace(game=f"slot{slot}", seat=int(scalars[0]), size=size, tiles=np.asarray(tick.tiles[slot]),
                           scalars=scalars, players=np.asarray(tick.players[slot]), tech=np.asarray(tick.tech[slot]),
                           moves=np.asarray(tick.moves[a:b]),
                           previews=np.asarray(prev[a:b]) if prev is not None else np.zeros((b - a, 4), np.int16),
                           names=names)


class LegacyGroupKernel:
    """`pbx.<group>` legacy: the oracle's `compute` on each slot (turn from the tick, `arena_bot.translate`), with
    the slot's memory dict. Rows of the CSR are matched to the translation by engine row (`arena_index`)."""

    impl = "legacy"

    def __init__(self, group: str):
        import importlib

        self.group = group
        self.name = f"pbx.{group}"
        self.module = importlib.import_module(f"pol_env.Tribes.py.polybots_extra.{group}")

    def __call__(self, ctx, sel, out) -> np.ndarray:
        from pol_env.Tribes.py import polybots_extra as pbx
        from tools import arena_bot as ab

        inp, out_rows, fidx = gather_inputs(ctx, sel, out)
        ok = np.ones(inp.g, dtype=bool)
        ps, ss, ls = group_slices(self.group)
        raw = np.asarray(ctx.legal.raw_row, np.int64)[fidx] if len(fidx) else np.zeros(0, np.int64)
        for i, slot in enumerate(inp.sel.tolist()):
            turn = slot_turn(ctx.tick, slot, inp.names)
            te = int(inp.turns_ended[i])
            tr = ab.translate(turn, te)
            res = self.module.compute(pbx.Ctx(turn=turn, tr=tr, turns_ended=te, memory=inp.memory[i]))
            r = int(out_rows[i])
            if out.obs is not None:
                if ps.stop > ps.start:
                    out.obs[r, ps] = np.asarray(res["planes"], np.float32).reshape(-1)
                out.obs[r, ss] = np.asarray(res["scalars"], np.float32).reshape(-1)
            a, b = int(inp.row_off[i]), int(inp.row_off[i + 1])
            if out.feats is not None and b > a:
                inv = {int(v): k for k, v in enumerate(tr.arena_index)}
                idx = [inv.get(int(v), -1) for v in raw[a:b]]
                if min(idx) < 0:
                    ok[i] = False
                    continue
                out.feats[fidx[a:b], ls] = np.asarray(res["legal"], np.float32)[idx]
        return ok


class VecGroupKernel:
    impl = "vec"

    def __init__(self, group: str, compute_batch):
        self.group = group
        self.name = f"pbx.{group}"
        self.compute_batch = compute_batch

    def __call__(self, ctx, sel, out) -> np.ndarray:
        inp, out_rows, fidx = gather_inputs(ctx, sel, out)
        planes, scalars, legal, ok = self.compute_batch(inp)
        write_outputs(self.group, out, out_rows, fidx, planes, scalars, legal)
        return ok


def register_group(group: str, compute_batch) -> None:
    """Register `pbx.<group>` vec (and legacy, unless another module registered one already)."""
    from pol_env.Tribes.py.batched import kernels as K

    K.register(f"pbx.{group}", "vec", lambda: VecGroupKernel(group, compute_batch))
    if not K.registered(f"pbx.{group}", "legacy"):
        K.register(f"pbx.{group}", "legacy", lambda: LegacyGroupKernel(group))


# --- small array helpers -------------------------------------------------------------------------------------------

def pad_grid(a: np.ndarray, k: int = 1, value=0) -> np.ndarray:
    """[g, N] flat engine order -> [g, SIZE + 2k, SIZE + 2k] (rows y, columns x) padded with `value`."""
    g = a.shape[0]
    out = np.full((g, SIZE + 2 * k, SIZE + 2 * k), value, dtype=a.dtype)
    out[:, k:k + SIZE, k:k + SIZE] = a.reshape(g, SIZE, SIZE)
    return out


NEIGHBOURS8 = tuple((dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0))


def shifted(padded: np.ndarray, dy: int, dx: int, k: int = 1) -> np.ndarray:
    """From a pad_grid(.., k) array: the value at (y + dy, x + dx) for every tile, as [g, N]."""
    g = padded.shape[0]
    return padded[:, k + dy:k + dy + SIZE, k + dx:k + dx + SIZE].reshape(g, N)


def box_count(mask: np.ndarray, r: int) -> np.ndarray:
    """[g, N] bool -> int32 [g, N]: True tiles within chebyshev distance r (the tile included, off-board 0)."""
    g = mask.shape[0]
    p = pad_grid(mask.astype(np.int32), r)
    rows = sum(p[:, i:i + SIZE, :] for i in range(2 * r + 1))
    return sum(rows[:, :, j:j + SIZE] for j in range(2 * r + 1)).reshape(g, N)


def to_xy(a: np.ndarray) -> np.ndarray:
    """[g, C, N] engine order -> [g, C, SIZE(x), SIZE(y)] (the planes' [x][y] layout)."""
    g, c = a.shape[:2]
    return a.reshape(g, c, SIZE, SIZE).transpose(0, 1, 3, 2)
