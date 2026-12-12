"""Legacy kernels (batched-pipeline plan M2): today's per-slot code behind the kernel contract.

In M2 the slot machine runs the oracle's own per-slot code (`slot_machine.SlotEnv`: translate + polybots_extra +
`WrapperEncoder.encode` with one `encoder.copy()` per slot, `merge_views` + `array`, `CombatReward`, `PolicySeat`,
`rush_move`, the champion's `move_game`). The legacy kernels here expose those results through the contract of
`kernels/__init__.py`, so a `vec` kernel (M5) is checked against, and falls back to, exactly what the legacy code
computed for the same slot and tick:

- the encode components (catalog, base_obs, legal_features, pbx.<group>, privileged) copy their own slice of the
  slot's current legacy encoding (`SlotEnv._enc`, `_tr`, `_priv_vec`): `ctx.games[slot]` is the SlotEnv. Each
  writes only its block (`spec.OBS_BLOCKS` / `spec.LEGAL_*` / the polybots_extra group's planes, scalars and legal
  columns) and only for the rows of `sel`;
- `rush` computes `rush_move` on the slot's turn with the slot's own rush rng (`SlotEnv._opp_rng`) and writes the
  engine row into `out.extras["rows"]` (int64[g]); it draws from the rng, so it runs once per decision;
- `champion` / `snapshot` run the slot's own seat (`move_game` / `PolicySeat.move`) the same way;
- `reward` and `unit_ids` are recorded as legacy-only: they run inside the slot coroutine (`CombatReward.step`,
  `EngineGame._carry_id`) and have no array output yet.

A legacy kernel always returns all True (the dispatcher raises otherwise). Importing this module registers them.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from pol_env.Tribes.py.batched import spec
from pol_env.Tribes.py.batched.kernels import (COMPONENTS, PBX_GROUPS, KernelOut, LegalCSR, TickContext,
                                               register, registered)

_BASE_OBS_BLOCKS = tuple(n for n in spec.OBS_BLOCKS if n not in ("pbx_planes", "pbx_scalars"))


def _pbx_group_slices(group: str) -> Tuple[slice, slice, slice]:
    """(obs slice of the group's planes, obs slice of its scalars, legal-feature columns)."""
    from pol_env.Tribes.py import polybots_extra as pbx

    p = s = l = 0
    for m in pbx.group_modules():
        name = m.__name__.rsplit(".", 1)[-1]
        if name == group:
            planes = slice(spec.PBX_OBS.start + p * spec.NT, spec.PBX_OBS.start + (p + len(m.PLANES)) * spec.NT)
            scal = slice(spec.PBX_SCALARS.start + s, spec.PBX_SCALARS.start + s + len(m.SCALARS))
            cols = slice(spec.LEGAL_PBX.start + l, spec.LEGAL_PBX.start + l + len(m.LEGAL))
            return planes, scal, cols
        p, s, l = p + len(m.PLANES), s + len(m.SCALARS), l + len(m.LEGAL)
    raise KeyError(f"no polybots_extra group {group!r}")


def _slot_env(ctx: TickContext, slot: int):
    games = ctx.games
    env = games[int(slot)] if games is not None else None
    if env is None or getattr(env, "_enc", None) is None:
        raise RuntimeError(f"legacy kernel: slot {slot} has no legacy encoding this tick (ctx.games must hold the "
                           "slot envs after their observation point)")
    return env


def _n_valid(enc) -> int:
    return int(np.asarray(enc.valid).sum())


class _Legacy:
    impl = "legacy"

    def __init__(self, name: str):
        self.name = name


class ObsSliceKernel(_Legacy):
    """Copies obs slices of the slot's legacy observation vector."""

    def __init__(self, name: str, slices):
        super().__init__(name)
        self.slices = tuple(slices)

    def __call__(self, ctx: TickContext, sel: np.ndarray, out: KernelOut) -> np.ndarray:
        rows = out.rows(sel)
        for r, slot in zip(rows, sel):
            vec = np.asarray(_slot_env(ctx, slot)._enc.vec, dtype=np.float32)
            for sl in self.slices:
                out.obs[r, sl] = vec[sl]
        return np.ones(len(sel), dtype=bool)


class FeatColsKernel(_Legacy):
    """Copies legal-feature columns of the slot's legacy legal rows (rows ordered as the tick's LegalCSR)."""

    def __init__(self, name: str, cols):
        super().__init__(name)
        self.cols = tuple(cols)

    def __call__(self, ctx: TickContext, sel: np.ndarray, out: KernelOut) -> np.ndarray:
        rows = out.rows(sel)
        off = ctx.legal.offsets
        for r, slot in zip(rows, sel):
            enc = _slot_env(ctx, slot)._enc
            n = _n_valid(enc)
            a, b = int(off[r]), int(off[r + 1])
            if b - a != n:
                raise RuntimeError(f"legal rows of slot {slot}: CSR has {b - a}, the legacy encoding {n}")
            f = np.asarray(enc.feats, dtype=np.float32)[:n]
            for c in self.cols:
                out.feats[a:b, c] = f[:, c]
        return np.ones(len(sel), dtype=bool)


class PbxGroupKernel(_Legacy):
    def __init__(self, group: str):
        super().__init__(f"pbx.{group}")
        self.group = group
        self._sl = None

    def __call__(self, ctx, sel, out):
        if self._sl is None:
            self._sl = _pbx_group_slices(self.group)
        planes, scal, cols = self._sl
        if out.obs is not None:
            ObsSliceKernel(self.name, (planes, scal))(ctx, sel, out)
        if out.feats is not None and ctx.legal is not None:
            FeatColsKernel(self.name, (cols,))(ctx, sel, out)
        return np.ones(len(sel), dtype=bool)


class CatalogKernel(_Legacy):
    """The legal list of each selected slot as a LegalCSR (gid ascending, raw_row = arena index of the engine move;
    type_idx = the action family's index in `ctx.extras["type_names"]` when given, else -1)."""

    def __init__(self):
        super().__init__("catalog")

    def __call__(self, ctx, sel, out):
        offs, gids, raws, types = [0], [], [], []
        names = ctx.extras.get("type_names")
        index = {n: i for i, n in enumerate(names)} if names else None
        for slot in sel:
            env = _slot_env(ctx, slot)
            enc, tr = env._enc, env._tr
            n = _n_valid(enc)
            ids = np.asarray(enc.ids[:n], dtype=np.int64)
            gids.append(ids.astype(np.int32))
            raw = [enc.id_to_raw[int(g)] for g in ids]
            raws.append(np.array([int(tr.arena_index[r]) for r in raw], dtype=np.int32))
            types.append(np.array([index.get(tr.legal[r]["type"], -1) if index else -1 for r in raw], dtype=np.int16))
            offs.append(offs[-1] + n)
        cat = lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dt)  # noqa: E731
        csr = LegalCSR(np.asarray(offs, dtype=np.int64), cat(gids, np.int32), cat(types, np.int16),
                       cat(raws, np.int32), np.ones(len(sel), dtype=bool))
        out.extras["legal"] = csr
        return np.ones(len(sel), dtype=bool)


class PrivilegedKernel(_Legacy):
    def __init__(self):
        super().__init__("privileged")

    def __call__(self, ctx, sel, out):
        rows = out.rows(sel)
        for r, slot in zip(rows, sel):
            env = _slot_env(ctx, slot)
            out.priv[r] = np.asarray(getattr(env, "_priv_vec", env._obs_vec), dtype=np.float32)
        return np.ones(len(sel), dtype=bool)


class OpponentRowKernel(_Legacy):
    """rush / champion / snapshot: the slot's own legacy opponent decides (one call per decision: it draws from the
    slot's rng and advances the seat's memory)."""

    def __call__(self, ctx, sel, out):
        from pol_env.Tribes.py import polybots_env as pe

        rows = out.extras.setdefault("rows", np.full(len(out.row_of_slot), -1, dtype=np.int64))
        for slot in sel:
            env = _slot_env_any(ctx, slot)
            g = env.game
            turn = g.turn()
            if self.name == "rush":
                row = pe.SCRIPTED["rush"](turn, env._opp_rng)
            elif self.name == "champion":
                row = env.opponent_seat_policy.move_game(g)
            else:
                row = env.opponent_seat_policy.move(turn, g.turns_ended.get(g.mover(), 0))
            rows[out.row_of_slot[int(slot)]] = int(row)
        return np.ones(len(sel), dtype=bool)


def _slot_env_any(ctx, slot):
    env = ctx.games[int(slot)] if ctx.games is not None else None
    if env is None:
        raise RuntimeError(f"legacy kernel: no slot env for slot {slot}")
    return env


class InlineOnly(_Legacy):
    """Runs inside the slot coroutine (reward, unit ids); nothing to compute through the contract in M2."""

    def __call__(self, ctx, sel, out):
        return np.ones(len(sel), dtype=bool)


def _factories() -> Dict[str, object]:
    f = {
        "catalog": CatalogKernel,
        "base_obs": lambda: ObsSliceKernel("base_obs", [spec.OBS_BLOCKS[n] for n in _BASE_OBS_BLOCKS]),
        "legal_features": lambda: FeatColsKernel("legal_features",
                                                 (slice(spec.LEGAL_BASE.start, spec.LEGAL_ATTACK.stop),)),
        "privileged": PrivilegedKernel,
        "reward": lambda: InlineOnly("reward"),
        "unit_ids": lambda: InlineOnly("unit_ids"),
    }
    for g in PBX_GROUPS:
        f[f"pbx.{g}"] = (lambda g=g: PbxGroupKernel(g))
    for name in ("rush", "champion", "snapshot"):
        f[name] = (lambda name=name: _named(OpponentRowKernel, name))
    return f


def _named(cls, name):
    k = cls(name)
    return k


def register_all() -> None:
    for name, fac in _factories().items():
        if not registered(name, "legacy"):
            register(name, "legacy", fac)
    missing = [c for c in COMPONENTS if not registered(c, "legacy")]
    if missing:  # pragma: no cover
        raise RuntimeError(f"components without a legacy kernel: {missing}")


register_all()
