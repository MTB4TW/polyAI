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
            else:  # N players (CHANGELOG 186): the mover's own policy
                policy = env._seat_policy(g.mover()) if hasattr(env, "_seat_policy") else env.opponent_seat_policy
                row = policy.move(turn, g.turns_ended.get(g.mover(), 0))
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


# --- order-independent legacy kernels for the encode components ---------------------------------------------------
#
# Two kinds of legacy kernel exist for every encode component: M2's (above: copy the slot env's own legacy encoding,
# `ctx.games`) and the per-slot stand-ins of the vec modules (translate + the oracle code from the tick, e.g.
# `m5e_common.LegacyGroupKernel`, `legal_features.LegalFeaturesLegacy`). Which one the registry held used to depend
# on which module was imported first. `AutoLegacy` replaces both registrations and picks per call, from what the
# TickContext carries:
#   1. bank mode (`ctx.extras["pbx_bank"]`) and a stateful pbx group: the bank-aware `LegacyGroupKernel`;
#   2. `ctx.games` holds a legacy encoding for every selected slot: M2's copy kernel;
#   3. otherwise the stand-in (an encoder missing from extras is taken from the slot env when `ctx.games` has one).

_STANDINS = {
    "catalog": ("pol_env.Tribes.py.batched.kernels.catalog", "LegacyCatalog"),
    "base_obs": ("pol_env.Tribes.py.batched.kernels.base_obs", "BaseObsLegacy"),
    "privileged": ("pol_env.Tribes.py.batched.kernels.privileged", "PrivilegedLegacy"),
    "legal_features": ("pol_env.Tribes.py.batched.kernels.legal_features", "LegalFeaturesLegacy"),
    "pbx.cities": ("pol_env.Tribes.py.batched.kernels.pbx.cities", "CitiesLegacy"),
    "pbx.actions": ("pol_env.Tribes.py.batched.kernels.pbx.actions", "LegacyKernel"),
}
_BANK_GROUPS = ("memory", "territory", "opponent", "terrain")
ENCODE = ("catalog", "base_obs", "legal_features", "privileged") + tuple(f"pbx.{g}" for g in PBX_GROUPS)


def standin(name: str):
    """The vec module's per-slot legacy kernel for `name` (computes from the tick; no slot env needed)."""
    import importlib

    if name in _STANDINS:
        mod, attr = _STANDINS[name]
        return getattr(importlib.import_module(mod), attr)()
    from pol_env.Tribes.py.batched.kernels.pbx.m5e_common import LegacyGroupKernel

    return LegacyGroupKernel(name.split(".", 1)[1])


def _has_encodings(ctx, sel) -> bool:
    games = getattr(ctx, "games", None)
    if games is None:
        return False
    try:
        return all(games[int(s)] is not None and getattr(games[int(s)], "_enc", None) is not None for s in sel)
    except (IndexError, KeyError, TypeError):
        return False


class AutoLegacy(_Legacy):
    """The registered legacy kernel of an encode component (see above); bank-aware for the stateful pbx groups."""

    bank_aware = True

    def __init__(self, name: str):
        super().__init__(name)
        self._m2 = None
        self._standin = None
        self._bank = None

    def __call__(self, ctx, sel, out):
        sel = np.asarray(sel, dtype=np.int64)
        extras = getattr(ctx, "extras", None) or {}
        group = self.name.split(".", 1)[1] if self.name.startswith("pbx.") else None
        if group in _BANK_GROUPS and extras.get("pbx_bank") is not None:
            if self._bank is None:
                from pol_env.Tribes.py.batched.kernels.pbx.m5e_common import LegacyGroupKernel
                self._bank = LegacyGroupKernel(group)
            return self._bank(ctx, sel, out)
        if _has_encodings(ctx, sel):
            if self._m2 is None:
                self._m2 = _factories()[self.name]()
            return self._m2(ctx, sel, out)
        if self._standin is None:
            self._standin = standin(self.name)
        if ("encoder" in extras or getattr(ctx, "extras", None) is None or getattr(ctx, "games", None) is None
                or not len(sel)):
            return self._standin(ctx, sel, out)
        # no encoder given: each slot's own (a selection may mix wrappers), one stand-in call per encoder; the
        # tick's extras are left as they were
        groups: dict = {}
        for s in sel.tolist():
            enc = getattr(ctx.games[int(s)], "encoder", None)
            groups.setdefault(id(enc), (enc, []))[1].append(s)
        res = None
        try:
            for enc, slots in groups.values():
                if enc is None:
                    ctx.extras.pop("encoder", None)
                else:
                    ctx.extras["encoder"] = enc
                res = self._standin(ctx, np.asarray(slots, dtype=np.int64), out)
        finally:
            ctx.extras.pop("encoder", None)
        return res


class _AutoFactory:
    bank_aware = True

    def __init__(self, name: str):
        self.name = name

    def __call__(self):
        return AutoLegacy(self.name)


def register_all() -> None:
    """Register the legacy kernels. Encode components always get `AutoLegacy` (replacing a stand-in or bank-aware
    wrapper a vec module registered earlier, so the result does not depend on import order); the others
    (rush, champion, snapshot, reward, unit_ids) M2's kernels unless one is registered."""
    from pol_env.Tribes.py.batched import kernels as K

    for name, fac in _factories().items():
        if name in ENCODE:
            if not isinstance(K._REGISTRY.get((name, "legacy")), _AutoFactory):
                register(name, "legacy", _AutoFactory(name))
        elif not registered(name, "legacy"):
            register(name, "legacy", fac)
    missing = [c for c in COMPONENTS if not registered(c, "legacy")]
    if missing:  # pragma: no cover
        raise RuntimeError(f"components without a legacy kernel: {missing}")


register_all()
