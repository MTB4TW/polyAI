"""Kernel wiring: the slot machine's observations computed by the vec kernels over a whole shard tick.

Opt-in with `--kernels` / `POLYVISION_BATCHED_KERNELS` (kernels/__init__.py flag syntax, e.g. `all=vec`). With every
encode component on `legacy` (the default) nothing here runs and the slot machine executes the oracle's per-slot
`_observe` exactly as before.

What changes when a vec kernel is on
- A slot no longer encodes its observation inline. `SlotEnv._observe_gen` (and the PolicySeat coroutine below,
  for league snapshots and for the evaluator's learner) yields `("observe", ObsRequest)`; `SlotMachine.run`
  holds those requests until no slot has an engine move pending, then answers all of them with one
  `ObservePipeline` call: the vec kernels run once over every waiting slot of the shard (one `EngineBatch.fetch`).
- Per slot, the pieces with no vec kernel still run the legacy code, but only that piece: `ab.translate` (the
  translation is still read by the step, the reward and the infos), the 47 + 4 base legal columns, and the
  `threat` and `memory` polybots_extra groups. Legacy pieces read the slot's own translation, so nothing is
  translated twice.
- Where a vec kernel says not ok, `KernelSet.run` reruns that slot with the legacy kernel of the same component and
  counts it in `kernels.STATS[name]["fallback"]`. The legacy kernels used here (`WIRED_LEGACY`) compute the
  component from the slot's translation with the same code `WrapperEncoder.encode` and `polybots_extra.attach`
  run; they do not need a full legacy encode.

The result handed back to the slot is what the oracle's `_observe` produces: the Translation (without the
`_polybots_extra` block in its obs dict, which only the encoder reads), an `Encoded` (vec, ids, valid, feats,
id_to_raw, queued) and, for the privileged critic, the merged-view vector (`SlotEnv._info` uses it instead of
recomputing merge_views + translate + array at the same state). The wrapper fields `encode` writes
(`_turn_count`, `_controlled_tribe_id`, `_queued_village_capture_unit_ids`) are written the same way.

Eligibility: a wrapper with the coach-v1 layout (polybots_extra on, obs 22423, 161 legal columns, 512 legal slots,
11x11). Any other wrapper (an older snapshot without extras, a unit-safety seat) keeps the legacy inline path.
Another square board side (POLYVISION_ANY_SIZE=1 shards of 8 or 14..30) is eligible only with
POLYVISION_BATCHED_ANY_SIZE_VEC=1 (veckernel, opt-in): the same layout at that side (its own observation width); the
kernels then use that side's tables and slices, and their output equals the legacy path's bit for bit (any_size
parity tests). Off (the default), such slots keep the legacy path exactly as before.
"""

from __future__ import annotations

import importlib
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from pol_env.Tribes.py.batched import kernels as K
from pol_env.Tribes.py.batched import spec

ENV_VAR = "POLYVISION_BATCHED_KERNELS"
# veckernel (opt-in): the vec kernels also at board sides other than 11 (any-size shards); default off
ANY_SIZE_VEC_ENV_VAR = "POLYVISION_BATCHED_ANY_SIZE_VEC"


def any_size_vec_enabled(environ=None) -> bool:
    e = os.environ if environ is None else environ
    v = str(e.get(ANY_SIZE_VEC_ENV_VAR, "0") or "0").strip().lower()
    if v not in ("0", "1", "true", "false", "yes", "no", "on", "off", ""):
        raise ValueError(f"{ANY_SIZE_VEC_ENV_VAR}={v!r}: expected 0 or 1")
    return v in ("1", "true", "yes", "on")


def wrapper_side(w) -> int:
    """The board side a wrapper encodes (its catalog's; 11 for the coach-v1 wrapper)."""
    cat = getattr(w, "_catalog", None)
    if cat is None:
        return spec.BOARD
    width, height = int(cat.width), int(cat.height)
    if width != height:
        raise ValueError(f"a {width}x{height} wrapper (the vec kernels need a square board)")
    return width
PBX_COMPONENTS = tuple(f"pbx.{g}" for g in K.PBX_GROUPS)
ENCODE_COMPONENTS = ("catalog", "base_obs", "legal_features", *PBX_COMPONENTS, "privileged")
# modules whose import registers a vec kernel (kernels/__init__.py has no autoload hook)
VEC_MODULES = {
    "catalog": "pol_env.Tribes.py.batched.kernels.catalog",
    "base_obs": "pol_env.Tribes.py.batched.kernels.base_obs",
    "legal_features": "pol_env.Tribes.py.batched.kernels.legal_features",
    "privileged": "pol_env.Tribes.py.batched.kernels.privileged",
    "pbx.units": "pol_env.Tribes.py.batched.kernels.pbx.units",
    "pbx.cities": "pol_env.Tribes.py.batched.kernels.pbx.cities",
    "pbx.actions": "pol_env.Tribes.py.batched.kernels.pbx.actions",
    "pbx.terrain": "pol_env.Tribes.py.batched.kernels.pbx.terrain",
    "pbx.territory": "pol_env.Tribes.py.batched.kernels.pbx.territory",
    "pbx.opponent": "pol_env.Tribes.py.batched.kernels.pbx.opponent",
    "pbx.threat": "pol_env.Tribes.py.batched.kernels.pbx.threat",
    "pbx.memory": "pol_env.Tribes.py.batched.kernels.pbx.memory",
}
# the polybots_extra groups that keep per-seat memory (M5g: in bank mode their state lives in a MemoryBank)
STATEFUL_GROUPS = ("memory", "territory", "opponent", "terrain")
# MemoryBank roles: 0 the learner (SlotEnv, the evaluator's learner seat), 1 the league snapshot seat, -1 no memory
ROLE_LEARNER, ROLE_OPPONENT, ROLE_NONE = 0, 1, -1
BASE_PLANES = slice(0, spec.PBX_OBS.start)
BASE_SCALARS = spec.BASE_SCALARS
LEGAL_BASE51 = slice(0, spec.LEGAL_PBX.start)


def load_vec_kernels() -> None:
    """Import the vec modules (they register on import; kernels/__init__.py has no autoload hook), then
    kernels/legacy.py's order-independent legacy kernels (`AutoLegacy`). The pipeline itself uses WIRED_LEGACY."""
    for comp, mod in VEC_MODULES.items():
        m = importlib.import_module(mod)
        if not K.registered(comp, "vec"):   # the registry was cleared after the import (tests): register again
            importlib.reload(m)
    legacy = importlib.import_module("pol_env.Tribes.py.batched.kernels.legacy")
    legacy.register_all()


# --- the flag ----------------------------------------------------------------------------------------------------

@dataclass
class Resolved:
    flag: str
    choice: Dict[str, str]          # every component -> legacy | vec (after downgrades)
    downgraded: Tuple[str, ...]     # asked for vec, no vec kernel registered: legacy
    active: bool                    # any encode component on vec

    def vec_components(self) -> Tuple[str, ...]:
        return tuple(c for c in ENCODE_COMPONENTS if self.choice[c] == "vec")


def resolve(flag: Optional[str]) -> Resolved:
    """parse_flag, with `vec` downgraded to `legacy` for components that have no vec kernel (everything outside the
    observation: reward, unit ids, rush, champion, snapshot). `all=vec` therefore means every encode component."""
    flag = str(flag or "all=legacy")
    choice = K.parse_flag(flag)
    if any(v == "vec" for v in choice.values()):
        load_vec_kernels()
    down = []
    for c, v in list(choice.items()):
        if v == "vec" and (c not in ENCODE_COMPONENTS or not K.registered(c, "vec")):
            choice[c] = "legacy"
            down.append(c)
    return Resolved(flag, choice, tuple(down), any(choice[c] == "vec" for c in ENCODE_COMPONENTS))


def flag_from_env(environ=None) -> str:
    e = os.environ if environ is None else environ
    return str(e.get(ENV_VAR, "") or "all=legacy")


# --- requests and per-slot state -------------------------------------------------------------------------------

@dataclass
class ObsRequest:
    """One observation point of one seat (the mover of its slot)."""
    turn: Any                       # the mover's EngineGame.turn() (the same object the legacy code would use)
    turns_ended: int
    encoder: Any                    # the seat's WrapperEncoder (its wrapper fields are written as encode writes them)
    memory: Optional[dict]          # the seat's polybots_extra memory dict
    game: Any = None                # MachineGame (other_turn() for the privileged view)
    want_priv: bool = False
    role: int = ROLE_LEARNER        # MemoryBank role of this seat (bank mode); a seat without memory gets -1
    # False: the requester reads only the legal rows' engine moves (PolicySeat); the translation is then built only
    # if a legacy piece (a fallback) needs it, and the answer carries a RowTranslation instead (see below)
    need_tr: bool = True
    # (this seat's game tribe, the other's) from the game's setup, for the tribe inputs (CHANGELOG 182); None: read
    # from the view's player table (and ignored by a wrapper without tribe inputs)
    game_tribes: Any = None


class RowTranslation:
    """What a PolicySeat reads of a Translation, from the legal CSR instead of `arena_bot.translate`: `legal` (one
    placeholder per legal row: only its truth value is read) and `arena_index` (the engine row of each). The
    matching `Encoded.id_to_raw` maps each global id to its row position here, so
    `arena_index[id_to_raw[gid]]` is the engine row legacy plays (the catalog's rows are certified equal to the
    translated legal actions, and the wiring raises if one is not). An empty CSR (no expressible move, or none the
    mapping keeps) gives the heuristic move, as an empty `tr.legal` or an all-false `valid` does in legacy."""

    __slots__ = ("legal", "arena_index", "unmapped")

    def __init__(self, raw_rows: np.ndarray):
        self.arena_index = [int(r) for r in raw_rows]
        self.legal = [None] * len(self.arena_index)
        self.unmapped = {}


class SlotObs:
    """One requesting slot of a pipeline call. The translation (`tr`) is built on first use: eagerly for requests
    that need it, lazily (only by a legacy piece) for the others."""

    def __init__(self, req: ObsRequest, stats: Optional[dict] = None, tr=None):
        self.req = req
        self._tr = tr
        self._stats = stats
        self.pctx = None
        self._id_to_raw: Optional[dict] = None
        self.queued: set = set()
        self.csr_raw: Optional[np.ndarray] = None   # engine row of each CSR row of this slot (set after the catalog)
        self.csr_gid: Optional[np.ndarray] = None
        self._raw_idx: Optional[np.ndarray] = None

    @property
    def id_to_raw(self) -> Optional[dict]:
        """gid -> tr.legal index, in translation order (as the wrapper builds it): the legacy catalog's own mapping,
        or, after a vec catalog, built from the CSR rows (the legal set and engine rows are certified equal)."""
        if self._id_to_raw is None and self.csr_raw is not None:
            ridx = self.raw_idx
            order = np.argsort(ridx, kind="stable")
            self._id_to_raw = {int(self.csr_gid[k]): int(ridx[k]) for k in order}
        return self._id_to_raw

    @id_to_raw.setter
    def id_to_raw(self, v):
        self._id_to_raw = v

    @property
    def translated(self) -> bool:
        return self._tr is not None

    @property
    def tr(self):
        if self._tr is None:
            from tools import arena_bot as ab
            ts = time.perf_counter()
            self._tr = ab.translate(self.req.turn, int(self.req.turns_ended), game_tribes=self.req.game_tribes)
            if self._stats is not None:
                self._stats["seconds_translate"] += time.perf_counter() - ts
                self._stats["translations"] = self._stats.get("translations", 0) + 1
        return self._tr

    @property
    def raw_idx(self) -> np.ndarray:
        """tr.legal index of each CSR row of this slot."""
        if self._raw_idx is None:
            inv = {int(e): k for k, e in enumerate(self.tr.arena_index)}
            try:
                self._raw_idx = np.array([inv[int(x)] for x in self.csr_raw], np.int64)
            except KeyError as e:
                raise RuntimeError(f"wiring: catalog row {e} is not a translated legal action") from None
        return self._raw_idx

    @property
    def w(self):
        return self.req.encoder.wrapper

    def ctx(self):
        if self.pctx is None:
            from pol_env.Tribes.py.polybots_extra import Ctx
            r = self.req
            self.pctx = Ctx(turn=r.turn, tr=self.tr, turns_ended=int(r.turns_ended), memory=r.memory)
        return self.pctx


def _set_wrapper_fields(w, turns_ended: int) -> None:
    w._turn_count = int(turns_ended)
    w._controlled_tribe_id = 0


def padded_slot_arrays(gid, feats):
    """(ids int64, valid bool, feats float32) of one slot's n CSR rows, padded to spec.MAX_LEGAL (512). A slot with
    more rows (spatial_resnet_any training: polybots_env.LEGAL_CEILING_ENV_VAR lets the legacy catalog widen a
    position up to the safety ceiling, CHANGELOG 183) gets arrays exactly n wide, as legal_slot_tensors widens them;
    without the ceiling such a slot never gets here (the catalog raises above 512)."""
    n = int(len(gid))
    width = max(spec.MAX_LEGAL, n)
    ids = np.zeros(width, np.int64)
    ids[:n] = gid
    valid = np.zeros(width, bool)
    valid[:n] = True
    out = np.zeros((width, spec.LEGAL_FEAT_DIM), np.float32)
    out[:n] = feats
    return ids, valid, out


def _n_players_on() -> bool:
    from pol_env.Tribes.py.environment_contract import resolve_n_players
    return bool(resolve_n_players())


def _uncapped_cities_on() -> bool:
    # POLYVISION_UNCAPPED_CITIES (mapsenv) keeps cities 10+ outside the full game; the vec kernels were certified on
    # the 9-city cap only, so such slots take the legacy path (as the full game does). Unset: False, nothing changes.
    if not str(os.environ.get("POLYVISION_UNCAPPED_CITIES", "") or "").strip():
        return False
    from pol_env.Tribes.py.environment_contract import resolve_uncapped_cities
    return bool(resolve_uncapped_cities())


def wrapper_eligible(w) -> bool:
    """The coach-v1 layout the vec kernels were certified on (plus, opt-in, the 50 tribe inputs after it). A board
    side other than 11: only with POLYVISION_BATCHED_ANY_SIZE_VEC=1 (veckernel), the same layout at that side."""
    try:
        side = wrapper_side(w)
        if side != spec.BOARD and not any_size_vec_enabled():
            return False
        if _uncapped_cities_on():
            return False
        tribe = bool(getattr(w, "TRIBE_INPUTS", False))
        return (bool(getattr(w, "POLYBOTS_EXTRA", False)) and bool(getattr(w, "UNIT_STATUS", False))
                and not bool(getattr(w, "FOG_MEMORY", False))
                and not bool(getattr(w, "FULL_GAME", False))  # CHANGELOG 185: the full game takes the legacy path
                and not _n_players_on()  # CHANGELOG 186: N players take the legacy path
                and tuple(w.observation_space.shape) == (spec.Spec(side).obs_dim_tribe(tribe),)
                and int(w.ACTION_FEATURE_DIM) == spec.LEGAL_FEAT_DIM
                and int(w._max_legal_actions) == spec.MAX_LEGAL)
    except Exception:
        return False


# --- the legacy pieces (what WrapperEncoder.encode / polybots_extra.attach run, one component at a time) --------

def legacy_mapping_full(encoder, tr, turns_ended: int):
    """(id_to_raw, queued) exactly as WrapperEncoder.encode's mapping half computes and leaves them."""
    from pol_env.Tribes.py import polybots_fast_encoder as fe

    obs, legal = tr.obs, tr.legal
    w = encoder.wrapper
    _set_wrapper_fields(w, turns_ended)
    mapping = None
    if fe.fast_encoder_enabled() and fe.wrapper_supported(w):
        try:
            mapping = fe.legal_mapping(w, legal, obs, fe.Board(w, obs))
        except Exception:
            mapping = None
        fe.count("mapping", mapping is not None)
    if mapping is not None:
        id_to_raw, queued = mapping
        w._queued_village_capture_unit_ids = set(queued)
    else:
        _mask, id_to_raw, _diag = w._build_action_mask_and_mapping(legal, obs=obs)
    queued = {int(u) for u in getattr(w, "_queued_village_capture_unit_ids", set()) or set()}
    return {int(k): int(v) for k, v in dict(id_to_raw).items()}, queued


def legacy_vector(encoder, obs, turns_ended: int) -> np.ndarray:
    """encode's observation vector (fast path or `_dict_to_array`) of an obs dict."""
    from pol_env.Tribes.py import polybots_fast_encoder as fe

    w = encoder.wrapper
    _set_wrapper_fields(w, turns_ended)
    vec = None
    if fe.fast_encoder_enabled() and fe.wrapper_supported(w):
        try:
            vec = fe.obs_vector(w, obs, fe.Board(w, obs))
        except Exception:
            vec = None
        fe.count("obs", vec is not None)
    if vec is None:
        vec = w._dict_to_array(obs)
    return np.asarray(vec, dtype=np.float32)


def legacy_features(encoder, ids, valid, id_to_raw, tr, turns_ended: int) -> np.ndarray:
    """encode's padded legal features (fast path or the wrapper's) for the given mapping."""
    from pol_env.Tribes.py import polybots_fast_encoder as fe

    w = encoder.wrapper
    _set_wrapper_fields(w, turns_ended)
    feats = None
    if fe.fast_encoder_enabled() and fe.wrapper_supported(w):
        try:
            feats = fe.legal_features(w, ids, valid, id_to_raw, tr.legal, tr.obs, fe.Board(w, tr.obs))
        except Exception:
            feats = None
        fe.count("features", feats is not None)
    if feats is None:
        feats = w._build_legal_action_features_padded(ids, valid, id_to_raw, tr.legal, tr.obs)
    return np.asarray(feats, dtype=np.float32)


def _slot_objs(ctx) -> Dict[int, SlotObs]:
    return ctx.extras["slot_obs"]


class _Wired:
    impl = "legacy"

    def __init__(self, name: str):
        self.name = name


class WiredCatalog(_Wired):
    """catalog / legacy: the encoder's own mapping on the slot's translation."""

    def __init__(self):
        super().__init__("catalog")

    def __call__(self, ctx, sel, out):
        from pol_env.Tribes.py.batched.kernels.catalog import PARTS_KEY, _csr_from_parts

        objs = _slot_objs(ctx)
        parts = []
        for slot in np.asarray(sel, np.int64).tolist():
            so = objs[slot]
            i2r, queued = legacy_mapping_full(so.req.encoder, so.tr, so.req.turns_ended)
            from pol_env.Tribes.py.polybots_env import legal_slot_tensors
            w = so.w
            ids, valid = legal_slot_tensors(i2r, int(w.action_space.n), int(w._max_legal_actions))  # raises > 512
            gid = np.asarray(ids[:int(valid.sum())], np.int32)
            raw = np.array([so.tr.arena_index[i2r[int(g)]] for g in gid], np.int32)
            ts = ctx.extras["type_starts"]
            ti = (np.searchsorted(ts, gid.astype(np.int64), side="right") - 1).astype(np.int16)
            so.id_to_raw, so.queued = i2r, queued
            parts.append((gid, ti, raw))
        sel = np.asarray(sel, np.int64)
        out.extras.setdefault(PARTS_KEY, []).append((sel, _csr_from_parts(parts, np.ones(len(sel), bool))))
        return np.ones(len(sel), bool)


class WiredBaseObs(_Wired):
    def __init__(self):
        super().__init__("base_obs")

    def __call__(self, ctx, sel, out):
        objs = _slot_objs(ctx)
        rows = out.rows(sel)
        sp = spec.Spec(spec.side_of(np.shape(ctx.tick.tiles)[-1]))   # the board side (veckernel)
        for r, slot in zip(rows.tolist(), np.asarray(sel, np.int64).tolist()):
            so = objs[slot]
            v = legacy_vector(so.req.encoder, so.tr.obs, so.req.turns_ended)   # no extras block: pbx columns 0
            out.obs[r, sp.base_planes] = v[sp.base_planes]
            out.obs[r, sp.base_scalars] = v[sp.base_scalars]
        return np.ones(len(sel), bool)


class WiredLegalFeatures(_Wired):
    """legal_features / legacy: the 47 base + 4 attack-outcome columns from the encoder's feature code."""

    def __init__(self):
        super().__init__("legal_features")

    def __call__(self, ctx, sel, out):
        from pol_env.Tribes.py.polybots_env import legal_slot_tensors

        objs = _slot_objs(ctx)
        rows = out.rows(sel)
        off = ctx.legal.offsets
        for r, slot in zip(rows.tolist(), np.asarray(sel, np.int64).tolist()):
            so = objs[slot]
            a, b = int(off[r]), int(off[r + 1])
            w = so.w
            ids, valid = legal_slot_tensors(so.id_to_raw, int(w.action_space.n), int(w._max_legal_actions))
            if int(valid.sum()) != b - a:
                raise RuntimeError(f"wiring: slot {slot} has {b - a} CSR rows and {int(valid.sum())} legal ids")
            f = legacy_features(so.req.encoder, ids, valid, so.id_to_raw, so.tr, so.req.turns_ended)
            out.feats[a:b, LEGAL_BASE51] = f[:b - a, LEGAL_BASE51]
        return np.ones(len(sel), bool)


class WiredPbx(_Wired):
    """pbx.<group> / legacy: the group's own compute on the slot's translation and memory (once per observation)."""

    def __init__(self, group: str):
        super().__init__(f"pbx.{group}")
        self.group = group
        self.module = importlib.import_module(f"pol_env.Tribes.py.polybots_extra.{group}")
        from pol_env.Tribes.py.batched.kernels.pbx.m5e_common import group_slices
        self._group_slices = group_slices
        self.ps, self.ss, self.ls = group_slices(group)

    def __call__(self, ctx, sel, out):
        import warnings

        objs = _slot_objs(ctx)
        rows = out.rows(sel)
        off = ctx.legal.offsets
        bank = ctx.extras.get("pbx_bank")
        stateful = bank is not None and self.group in STATEFUL_GROUPS
        role = ctx.extras.get("pbx_role")
        side = spec.side_of(np.shape(ctx.tick.tiles)[-1])   # the board side (veckernel)
        ps, ss, ls = (self.ps, self.ss, self.ls) if side == spec.BOARD else self._group_slices(self.group, side)
        for r, slot in zip(rows.tolist(), np.asarray(sel, np.int64).tolist()):
            so = objs[slot]
            if stateful:
                pctx, br = self._bank_ctx(bank, ctx.tick, so, int(role[slot]), slot)
            else:
                pctx, br = so.ctx(), -1
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)   # actions.py's BLAS flags (values exact)
                res = self.module.compute(pctx)
            if br >= 0:   # bank mode: the state the oracle left goes back into the bank, observed this tick
                bank.import_group(self.group, br, slot, pctx.memory.get(self.group))
                bank.mark(self.group, ctx.tick, np.array([br]), np.array([slot]))
            n_legal = len(so.tr.legal)
            planes = np.asarray(res.get("planes", np.zeros((0,))), np.float32).reshape(-1)
            scal = np.asarray(res.get("scalars", np.zeros((0,))), np.float32).reshape(-1)
            if ps.stop > ps.start:
                out.obs[r, ps] = planes
            out.obs[r, ss] = scal
            a, b = int(off[r]), int(off[r + 1])
            if b > a:
                lg = np.asarray(res.get("legal"), np.float32).reshape(n_legal, ls.stop - ls.start)
                out.feats[a:b, ls] = lg[so.raw_idx]
        return np.ones(len(sel), bool)

    def _bank_ctx(self, bank, tick, so, role: int, slot: int):
        """Bank mode (M5g's bank-aware legacy kernel on the slot's own translation): a Ctx whose memory holds only
        this group's state exported from the bank (each group reads and writes only its own key). Memory group:
        if the bank already observed this (role, slot) at this tick, `turn_obj` is the oracle's turn so its guard
        skips a second update."""
        from pol_env.Tribes.py.polybots_extra import Ctx

        base = so.ctx()
        if role < 0:
            return Ctx(turn=base.turn, tr=base.tr, turns_ended=base.turns_ended, memory=None, _p=base.p), -1
        d = bank.export_group(self.group, role, slot)
        if (self.group == "memory" and d is not None
                and bank.observed("memory", tick, np.array([role]), np.array([slot]))[0]):
            d["turn_obj"] = base.turn
        mem = {} if d is None else {self.group: d}
        return Ctx(turn=base.turn, tr=base.tr, turns_ended=base.turns_ended, memory=mem, _p=base.p), role


class WiredPrivileged(_Wired):
    """privileged / legacy: merge_views + translate + encoder.array (polybots_env._info)."""

    def __init__(self):
        super().__init__("privileged")

    def __call__(self, ctx, sel, out):
        from pol_env.Tribes.py.batched.kernels.privileged import legacy_privileged_vector

        objs = _slot_objs(ctx)
        rows = out.rows(sel)
        for r, slot in zip(rows.tolist(), np.asarray(sel, np.int64).tolist()):
            so = objs[slot]
            out.priv[r] = legacy_privileged_vector(so.req.encoder, so.req.turn, so.req.game.other_turn(),
                                                   int(so.req.turns_ended), game_tribes=so.req.game_tribes)
        return np.ones(len(sel), bool)


def _wired_factories():
    f = {"catalog": WiredCatalog, "base_obs": WiredBaseObs, "legal_features": WiredLegalFeatures,
         "privileged": WiredPrivileged}
    for g in K.PBX_GROUPS:
        f[f"pbx.{g}"] = (lambda g=g: WiredPbx(g))
    return f


WIRED_LEGACY = _wired_factories()


class WiredKernelSet(K.KernelSet):
    """KernelSet whose legacy kernels (the choice and the fallback) for the encode components are the wired ones.
    Keeps its own call / slot / fallback counts (`self.stats`), since kernels.STATS is process-wide."""

    def __init__(self, choice):
        super().__init__(choice)
        self.stats: Dict[str, Dict[str, int]] = {}

    def run(self, name, ctx, sel, out):
        g = K.STATS[name]
        before = (g["calls"], g["slots"], g["fallback"])
        try:
            return super().run(name, ctx, sel, out)
        finally:
            g = K.STATS[name]
            mine = self.stats.setdefault(name, {"calls": 0, "slots": 0, "fallback": 0})
            mine["calls"] += g["calls"] - before[0]
            mine["slots"] += g["slots"] - before[1]
            mine["fallback"] += g["fallback"] - before[2]

    def _kernel(self, name, impl):
        if impl == "legacy" and name in WIRED_LEGACY:
            key = (name, "wired")
            if key not in self._cache:
                self._cache[key] = WIRED_LEGACY[name]()
            return self._cache[key]
        return super()._kernel(name, impl)


# --- the pipeline ------------------------------------------------------------------------------------------------

class _WrapperConfig:
    def __init__(self, w, names):
        from pol_env.Tribes.py.batched.kernels.base_obs import BaseObsConfig
        from pol_env.Tribes.py.batched.kernels.catalog import CatalogSpec, tables_for
        from py_rl.cleanrl.cleanrl.action_types import action_type_table

        self.wrapper = w   # keeps id(w) unique while cached
        self.spec = CatalogSpec.from_wrapper(w)
        self.base_cfg = BaseObsConfig.from_wrapper(w)
        # tribe inputs (CHANGELOG 182): 50 more observation columns, written by kernels/tribe.py
        self.tribe = bool(getattr(w, "TRIBE_INPUTS", False))
        # the board side (veckernel; 11 unless POLYVISION_BATCHED_ANY_SIZE_VEC=1 let another side in)
        self.side = wrapper_side(w)
        self.sp = spec.Spec(self.side)
        self.obs_dim = self.sp.obs_dim_tribe(self.tribe)
        self.key = (self.spec, self.base_cfg, self.tribe)
        self.tables = tables_for(self.spec, names)
        self.type_starts = np.array([s for _, s, _ in action_type_table(w._catalog)], np.int64)
        self._lf_tables = None
        self._names = names

    @property
    def legal_feature_tables(self):
        if self._lf_tables is None:
            from pol_env.Tribes.py.batched.kernels.legal_features import tables_for as lf_tables_for
            self._lf_tables = lf_tables_for(self.spec, self._names, getattr(self.wrapper, "RULES_VERSION", None))
        return self._lf_tables


class ObservePipeline:
    """SlotMachine observer: `pipeline(items) -> [(Translation, Encoded, priv or None)]` for
    items = [(slot, ObsRequest)], every slot's mover being the requesting seat."""

    def __init__(self, eb, kset: K.KernelSet, resolved: Optional[Resolved] = None):
        from pol_env.Tribes.py.polybots_env import engine_names

        self.eb = eb
        self.kset = kset
        self.resolved = resolved
        self.names = engine_names(eb.ef)
        self._cfg: Dict[int, _WrapperConfig] = {}
        self.stats = {"calls": 0, "slots": 0, "groups": 0, "seconds": 0.0, "seconds_translate": 0.0,
                      "translations": 0, "seconds_kernels": {}}
        # PolicySeat requests skip translate when every encode component is vec (a fallback still builds it)
        self.lazy_translate = os.environ.get("POLYVISION_BATCHED_LAZY_TRANSLATE", "1") != "0" and all(
            kset.choice.get(c) == "vec" for c in ENCODE_COMPONENTS)
        # M5g memory bank (bank mode: any stateful pbx group on vec). One per shard (one pipeline per machine);
        # row (role, slot) belongs to the seat memory dict `_owner[role][slot]`: the oracle starts a game with a new
        # dict (`_pbx_memory = {}`, a new PolicySeat or `seat.reset()`), and a new dict resets the row, so the bank
        # resets exactly when the legacy memory does (retried starts included).
        choice = kset.choice
        self.bank_mode = any(choice.get(f"pbx.{g}") == "vec" for g in STATEFUL_GROUPS)
        self.bank = None
        if self.bank_mode:
            from pol_env.Tribes.py.batched.kernels.pbx.memory_bank import MemoryBank
            self.bank = MemoryBank(int(eb.G), roles=2, side=int(getattr(eb, "size", spec.BOARD)))
        self._owner = [[None] * int(eb.G) for _ in range(2)]
        self._last_turn = [[None] * int(eb.G) for _ in range(2)]
        self.bank_resets = 0

    @classmethod
    def from_flag(cls, eb, flag: Optional[str]) -> Optional["ObservePipeline"]:
        r = resolve(flag)
        if not r.active:
            return None
        return cls(eb, WiredKernelSet(r.choice), r)

    def report(self) -> dict:
        """The kernel flag, the fallback counts per encode component (kernels.STATS of this process) and the
        pipeline's own timers."""
        return {"flag": self.resolved.flag if self.resolved else None,
                "vec": list(self.resolved.vec_components()) if self.resolved else [],
                "fallback": fallback_report(getattr(self.kset, "stats", None)),
                "bank": {"mode": self.bank_mode, "resets": self.bank_resets},
                "pipeline": {k: (round(v, 3) if isinstance(v, float) else
                                 ({a: round(b, 3) for a, b in v.items()} if isinstance(v, dict) else v))
                             for k, v in self.stats.items()}}

    def config(self, w) -> _WrapperConfig:
        c = self._cfg.get(id(w))
        if c is None or c.wrapper is not w:
            c = self._cfg[id(w)] = _WrapperConfig(w, self.names)
        return c

    def __call__(self, items: Sequence[Tuple[int, ObsRequest]]):
        from tools import arena_bot as ab

        t0 = time.perf_counter()
        self.stats["calls"] += 1
        self.stats["slots"] += len(items)
        ta = self.eb.fetch()
        objs: Dict[int, SlotObs] = {}
        groups: Dict[tuple, List[int]] = {}
        cfgs: Dict[tuple, _WrapperConfig] = {}
        for slot, req in items:
            slot = int(slot)
            if slot in objs:
                raise RuntimeError(f"wiring: two observation requests for slot {slot} in one call")
            n_moves = int(ta.moves_off[slot + 1] - ta.moves_off[slot])
            if len(req.turn.moves) != n_moves or int(req.turn.scalars[0]) != int(ta.scalars[slot, 0]):
                raise RuntimeError(f"wiring: slot {slot}'s request is not the batch's current state")
            objs[slot] = so = SlotObs(req, self.stats)
            if req.need_tr or not self.lazy_translate:
                so.tr   # noqa: B018  (translate now)
            c = self.config(req.encoder.wrapper)
            cfgs[c.key] = c
            groups.setdefault(c.key, []).append(slot)
        results: Dict[int, tuple] = {}
        for key, slots in groups.items():
            self.stats["groups"] += 1
            self._run_group(ta, cfgs[key], np.asarray(sorted(slots), np.int64), objs, results)
        self.stats["seconds"] += time.perf_counter() - t0
        return [results[int(slot)] for slot, _ in items]

    def _timed(self, name, fn, *a):
        t = time.perf_counter()
        r = fn(*a)
        d = self.stats["seconds_kernels"]
        d[name] = d.get(name, 0.0) + time.perf_counter() - t
        return r

    def _bank_roles(self, ta, sel: np.ndarray, objs) -> np.ndarray:
        """Roles over all G slots (-1 outside `sel`); resets a (role, slot) row whose seat memory dict is new and
        reproduces the oracle's once-per-turn-object guard: a seat observing the very turn object it observed last
        counts as observed at this tick (the memory group then skips its update), any other turn as not observed."""
        bank = self.bank
        role = np.full(int(self.eb.G), ROLE_NONE, np.int64)
        for s in sel.tolist():
            req = objs[s].req
            r = int(req.role) if req.memory is not None else ROLE_NONE
            if r < 0:
                continue
            if r > 1:
                raise ValueError(f"wiring: memory bank role {r} (expected 0 or 1)")
            role[s] = r
            if self._owner[r][s] is not req.memory:
                bank.reset(np.array([s]), np.array([r]))
                self._owner[r][s] = req.memory
                self._last_turn[r][s] = None
                self.bank_resets += 1
            if self._last_turn[r][s] is req.turn:
                for g in STATEFUL_GROUPS:
                    bank.mark(g, ta, np.array([r]), np.array([s]))
            else:
                bank.unmark(np.array([r]), np.array([s]))
            self._last_turn[r][s] = req.turn
        return role

    @staticmethod
    def _tribe_inputs(ta, sel: np.ndarray, priv_sel: np.ndarray, objs, out, tribe_cols=spec.TRIBE_SCALARS) -> None:
        """The 50 tribe inputs (kernels/tribe.py, vectorised; no legacy fallback needed) of the actor rows and, with
        the opponent revealed, of the privileged rows (the merged view keeps the learner's player table)."""
        from pol_env.Tribes.py.batched.kernels.tribe import game_tribes_array, tribe_block

        gt = game_tribes_array([objs[s].req.game_tribes for s in sel.tolist()])
        out.obs[out.rows(sel), tribe_cols] = tribe_block(ta.tiles, ta.scalars, ta.players, sel, gt, False)
        if len(priv_sel):
            gp = game_tribes_array([objs[s].req.game_tribes for s in priv_sel.tolist()])
            other = ta.other()
            their = np.asarray(other.scalars)[priv_sel, 0].astype(np.int64)
            from pol_env.Tribes.py.batched.kernels.privileged import merge_tiles
            merged = merge_tiles(np.asarray(ta.tiles)[priv_sel], np.asarray(other.tiles)[priv_sel], their)
            loc = np.arange(len(priv_sel), dtype=np.int64)
            out.priv[out.rows(priv_sel), tribe_cols] = tribe_block(
                merged, np.asarray(ta.scalars)[priv_sel], np.asarray(ta.players)[priv_sel], loc, gp, True)

    def _run_group(self, ta, cfg: _WrapperConfig, sel: np.ndarray, objs, results) -> None:
        from pol_env.Tribes.py.batched.kernels.catalog import run_catalog
        from pol_env.Tribes.py.polybots_env import Encoded

        G, g = self.eb.G, len(sel)
        turns = np.zeros(G, np.int64)
        memory: List[Optional[dict]] = [None] * G
        for s in sel.tolist():
            turns[s] = int(objs[s].req.turns_ended)
            memory[s] = objs[s].req.memory
        priv_sel = np.array([s for s in sel.tolist() if objs[s].req.want_priv], np.int64)
        extras = {
            "engine_names": self.names, "names": self.names, "catalog_tables": cfg.tables,
            "base_obs_config": cfg.base_cfg, "turns": turns, "turns_ended": turns, "pbx_memory": memory,
            "slot_obs": objs, "type_starts": cfg.type_starts}
        if self.kset.choice.get("legal_features") == "vec":
            extras["legal_feature_tables"] = cfg.legal_feature_tables
        if self.bank_mode:
            extras["pbx_bank"] = self.bank
            extras["pbx_role"] = self._bank_roles(ta, sel, objs)
            del extras["pbx_memory"]
        ctx = K.TickContext(tick=ta, extras=extras)
        D = cfg.obs_dim
        out = K.KernelOut.for_selection(G, sel, obs=np.zeros((g, D), np.float32),
                                        priv=np.zeros((g, D), np.float32) if len(priv_sel) else None)
        kset = self.kset
        legal = self._timed("catalog", run_catalog, kset, ctx, sel, out)
        off = legal.offsets
        # per slot: the CSR rows' engine moves; for translated slots also id_to_raw (in translation order, as the
        # wrapper builds it) and each CSR row's tr.legal index
        for j, s in enumerate(sel.tolist()):
            so = objs[s]
            a, b = int(off[j]), int(off[j + 1])
            vec_catalog = so._id_to_raw is None
            so.csr_raw, so.csr_gid = legal.raw_row[a:b], legal.gid[a:b]
            if vec_catalog:
                so.queued = set()      # the vec catalog refuses every slot where a village rule could queue
                if so.translated:
                    so.id_to_raw   # noqa: B018  (raises now if a CSR row is not a translated legal action)
        out.feats = np.zeros((int(off[-1]), spec.LEGAL_FEAT_DIM), np.float32)
        for name in ("base_obs", "legal_features", *PBX_COMPONENTS):
            self._timed(name, kset.run, name, ctx, sel, out)
        if len(priv_sel):
            self._timed("privileged", kset.run, "privileged", ctx, priv_sel, out)
        if cfg.tribe:
            self._timed("tribe", self._tribe_inputs, ta, sel, priv_sel, objs, out, cfg.sp.tribe_scalars)
        # polybots_extra.compute_all refuses non-finite values
        if not (np.isfinite(out.obs[:, cfg.sp.pbx_obs]).all() and np.isfinite(out.obs[:, cfg.sp.pbx_scalars]).all()
                and np.isfinite(out.feats[:, spec.LEGAL_PBX]).all()):
            raise ValueError("polybots_extra: non-finite values in the extra inputs")
        for j, s in enumerate(sel.tolist()):
            so = objs[s]
            a, b = int(off[j]), int(off[j + 1])
            n = b - a
            ids, valid, feats = padded_slot_arrays(legal.gid[a:b], out.feats[a:b])
            if so.translated:
                tr, i2r = so.tr, so.id_to_raw
            else:   # lazy (PolicySeat, every piece vec): engine rows from the CSR, no translate (RowTranslation)
                tr = RowTranslation(so.csr_raw)
                i2r = {int(g): k for k, g in enumerate(legal.gid[a:b])}
                so.queued = set()
            enc = Encoded(out.obs[j], ids, valid, feats, i2r, set(so.queued))
            w = so.w
            _set_wrapper_fields(w, so.req.turns_ended)
            w._queued_village_capture_unit_ids = set(so.queued)
            priv = out.priv[out.row_of_slot[s]] if so.req.want_priv else None
            results[s] = (tr, enc, priv)


# --- PolicySeat as a coroutine with a batched observation -----------------------------------------------------

# sha256 of inspect.getsource(polybots_env.PolicySeat._move), which _move_gen re-expresses (test_batched_wiring).
POLICY_SEAT_MOVE_SHA256 = "3443da1e34412ca8284548e61664852fc040f06477d7ca1a698324139bcb33fe"  # CHANGELOG 182


def policy_seat_move_hash() -> str:
    import hashlib
    import inspect
    from pol_env.Tribes.py import polybots_env as pe
    return hashlib.sha256(inspect.getsource(pe.PolicySeat._move).encode()).hexdigest()


def seat_eligible(seat) -> bool:
    from pol_env.Tribes.py import polybots_env as pe

    return (not seat.unit_safety and seat.needs_extra and pe.encoder_reads_extra(seat.encoder)
            and wrapper_eligible(seat.encoder.wrapper))


def policy_seat_move_gen(seat, turn, turns_ended: int, decide_snapshot: bool = False, role: int = ROLE_OPPONENT,
                         game_tribes=None):
    """PolicySeat.move with its translate + attach_extra + encode answered by the machine's ObservePipeline
    (`("observe", ObsRequest)`). `decide_snapshot`: the network decision is yielded as ("decide", "snapshot",
    (snapshot, enc)) (SnapshotPool grouped mode); otherwise `act` runs inline (batch 1). Seats the pipeline does
    not cover run the legacy PolicySeat.move. `role`: the seat's MemoryBank row (1 a league snapshot opponent,
    0 the evaluator's learner). `game_tribes`: (this seat's game tribe, the other's), for a seat with tribe inputs
    (polybots_env.seat_move; CHANGELOG 182)."""
    if not seat_eligible(seat):
        if decide_snapshot:
            from pol_env.Tribes.py.batched.opponents.snapshot_pool import policy_seat_move_gen as legacy_gen
            return (yield from legacy_gen(seat, turn, turns_ended, game_tribes=game_tribes))
        return seat.move(turn, turns_ended, game_tribes=game_tribes)
    index, source = yield from _move_gen(seat, turn, turns_ended, decide_snapshot, role, game_tribes)
    seat.counts[source] = seat.counts.get(source, 0) + 1
    return index


def _move_gen(seat, turn, turns_ended, decide_snapshot, role=ROLE_OPPONENT, game_tribes=None):
    """PolicySeat._move, line for line, for an eligible seat (no unit safety, extras read)."""
    from pol_env.Tribes.py import polybots_env as pe
    ab = pe.ab

    if seat.pending is not None:
        i = pe.deferred_capture_index(turn, turns_ended, seat.pending)
        if i is not None:
            return i, "deferred_capture"
        seat.pending = None
        return pe.end_turn_index(turn), "policy"
    tr, enc, _ = yield ("observe", ObsRequest(turn, int(turns_ended), seat.encoder, seat.memory, role=role,
                                              need_tr=False, game_tribes=game_tribes))
    if not tr.legal:
        return ab.heuristic_move(turn), "heuristic"
    if not enc.valid.any():
        return ab.heuristic_move(turn), "heuristic"
    snapshot = getattr(seat.act, "__self__", None)
    if decide_snapshot and snapshot is not None and hasattr(snapshot, "agent"):
        gid = int((yield ("decide", "snapshot", (snapshot, enc))))
    else:
        gid = int(seat.act(enc.vec, enc.ids, enc.valid, enc.feats))
    raw = enc.id_to_raw.get(gid)
    if raw is None:
        raise RuntimeError(f"policy chose global id {gid} with no legal action")
    index = int(tr.arena_index[int(raw)])
    if pe.move_kind(turn, index) == "EndTurn" and enc.queued:
        seat.pending = set(enc.queued)
        i = pe.deferred_capture_index(turn, turns_ended, seat.pending)
        if i is not None:
            return i, "deferred_capture"
        seat.pending = None
    return index, "policy"


def fallback_report(stats: Optional[Dict[str, Dict[str, int]]] = None) -> Dict[str, Dict[str, float]]:
    """Call / slot / fallback counts of the encode components, with the fallback rate: `stats` (a
    WiredKernelSet's own counts, as ObservePipeline.report passes) or, without it, the process-wide kernels.STATS."""
    src = K.STATS if stats is None else stats
    rep = {}
    for c in ENCODE_COMPONENTS:
        s = src.get(c)
        if s:
            rep[c] = {"calls": s["calls"], "slots": s["slots"], "fallback": s["fallback"],
                      "rate": (s["fallback"] / s["slots"]) if s["slots"] else 0.0}
    return rep
