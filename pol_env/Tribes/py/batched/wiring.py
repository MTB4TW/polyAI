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
PBX_COMPONENTS = tuple(f"pbx.{g}" for g in K.PBX_GROUPS)
ENCODE_COMPONENTS = ("catalog", "base_obs", "legal_features", *PBX_COMPONENTS, "privileged")
# modules whose import registers a vec kernel (kernels/__init__.py has no autoload hook)
VEC_MODULES = {
    "catalog": "pol_env.Tribes.py.batched.kernels.catalog",
    "base_obs": "pol_env.Tribes.py.batched.kernels.base_obs",
    "privileged": "pol_env.Tribes.py.batched.kernels.privileged",
    "pbx.units": "pol_env.Tribes.py.batched.kernels.pbx.units",
    "pbx.cities": "pol_env.Tribes.py.batched.kernels.pbx.cities",
    "pbx.actions": "pol_env.Tribes.py.batched.kernels.pbx.actions",
    "pbx.terrain": "pol_env.Tribes.py.batched.kernels.pbx.terrain",
    "pbx.territory": "pol_env.Tribes.py.batched.kernels.pbx.territory",
    "pbx.opponent": "pol_env.Tribes.py.batched.kernels.pbx.opponent",
}
BASE_PLANES = slice(0, spec.PBX_OBS.start)
BASE_SCALARS = spec.BASE_SCALARS
LEGAL_BASE51 = slice(0, spec.LEGAL_PBX.start)


def load_vec_kernels() -> None:
    # kernels/legacy.py first: each vec module registers its own stand-in legacy kernel when none is registered,
    # and M2's legacy kernels must keep owning the registry's legacy entries (the pipeline uses WIRED_LEGACY anyway)
    legacy = importlib.import_module("pol_env.Tribes.py.batched.kernels.legacy")
    legacy.register_all()
    for comp, mod in VEC_MODULES.items():
        m = importlib.import_module(mod)
        if not K.registered(comp, "vec"):   # the registry was cleared after the import (tests): register again
            importlib.reload(m)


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
    """parse_flag, with `vec` downgraded to `legacy` for components that have no vec kernel yet (legal features,
    threat, memory, and everything outside the observation). `all=vec` therefore means every available vec kernel."""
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


@dataclass
class SlotObs:
    req: ObsRequest
    tr: Any
    pctx: Any = None
    id_to_raw: Optional[dict] = None
    queued: set = field(default_factory=set)
    raw_idx: Optional[np.ndarray] = None   # tr.legal index of each CSR row of this slot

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


def wrapper_eligible(w) -> bool:
    """The coach-v1 layout the vec kernels were certified on."""
    try:
        return (bool(getattr(w, "POLYBOTS_EXTRA", False)) and bool(getattr(w, "UNIT_STATUS", False))
                and not bool(getattr(w, "FOG_MEMORY", False))
                and tuple(w.observation_space.shape) == (spec.OBS_DIM,)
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
        for r, slot in zip(rows.tolist(), np.asarray(sel, np.int64).tolist()):
            so = objs[slot]
            v = legacy_vector(so.req.encoder, so.tr.obs, so.req.turns_ended)   # no extras block: pbx columns 0
            out.obs[r, BASE_PLANES] = v[BASE_PLANES]
            out.obs[r, BASE_SCALARS] = v[BASE_SCALARS]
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
        self.ps, self.ss, self.ls = group_slices(group)

    def __call__(self, ctx, sel, out):
        import warnings

        objs = _slot_objs(ctx)
        rows = out.rows(sel)
        off = ctx.legal.offsets
        for r, slot in zip(rows.tolist(), np.asarray(sel, np.int64).tolist()):
            so = objs[slot]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)   # actions.py's BLAS flags (values exact)
                res = self.module.compute(so.ctx())
            n_legal = len(so.tr.legal)
            planes = np.asarray(res.get("planes", np.zeros((0,))), np.float32).reshape(-1)
            scal = np.asarray(res.get("scalars", np.zeros((0,))), np.float32).reshape(-1)
            if self.ps.stop > self.ps.start:
                out.obs[r, self.ps] = planes
            out.obs[r, self.ss] = scal
            a, b = int(off[r]), int(off[r + 1])
            if b > a:
                lg = np.asarray(res.get("legal"), np.float32).reshape(n_legal, self.ls.stop - self.ls.start)
                out.feats[a:b, self.ls] = lg[so.raw_idx]
        return np.ones(len(sel), bool)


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
                                                   int(so.req.turns_ended))
        return np.ones(len(sel), bool)


def _wired_factories():
    f = {"catalog": WiredCatalog, "base_obs": WiredBaseObs, "legal_features": WiredLegalFeatures,
         "privileged": WiredPrivileged}
    for g in K.PBX_GROUPS:
        f[f"pbx.{g}"] = (lambda g=g: WiredPbx(g))
    return f


WIRED_LEGACY = _wired_factories()


class WiredKernelSet(K.KernelSet):
    """KernelSet whose legacy kernels (the choice and the fallback) for the encode components are the wired ones."""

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
        self.key = (self.spec, self.base_cfg)
        self.tables = tables_for(self.spec, names)
        self.type_starts = np.array([s for _, s, _ in action_type_table(w._catalog)], np.int64)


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
                      "seconds_kernels": {}}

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
                "fallback": fallback_report(),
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
            ts = time.perf_counter()
            tr = ab.translate(req.turn, int(req.turns_ended))
            self.stats["seconds_translate"] += time.perf_counter() - ts
            objs[slot] = SlotObs(req, tr)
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
        ctx = K.TickContext(tick=ta, extras={
            "engine_names": self.names, "names": self.names, "catalog_tables": cfg.tables,
            "base_obs_config": cfg.base_cfg, "turns": turns, "turns_ended": turns, "pbx_memory": memory,
            "slot_obs": objs, "type_starts": cfg.type_starts})
        out = K.KernelOut.for_selection(G, sel, obs=np.zeros((g, spec.OBS_DIM), np.float32),
                                        priv=np.zeros((g, spec.OBS_DIM), np.float32) if len(priv_sel) else None)
        kset = self.kset
        legal = self._timed("catalog", run_catalog, kset, ctx, sel, out)
        off = legal.offsets
        # per slot: id_to_raw (in translation order, as the wrapper builds it) and each CSR row's tr.legal index
        for j, s in enumerate(sel.tolist()):
            so = objs[s]
            a, b = int(off[j]), int(off[j + 1])
            inv = {int(e): k for k, e in enumerate(so.tr.arena_index)}
            try:
                ridx = np.array([inv[int(x)] for x in legal.raw_row[a:b]], np.int64)
            except KeyError as e:
                raise RuntimeError(f"wiring: slot {s}: catalog row {e} is not a translated legal action") from None
            so.raw_idx = ridx
            if so.id_to_raw is None:   # vec catalog: the legal set and engine rows are certified equal to legacy's
                order = np.argsort(ridx, kind="stable")
                gids = legal.gid[a:b]
                so.id_to_raw = {int(gids[k]): int(ridx[k]) for k in order}
                so.queued = set()      # the vec catalog refuses every slot when a village rule could queue
        out.feats = np.zeros((int(off[-1]), spec.LEGAL_FEAT_DIM), np.float32)
        for name in ("base_obs", "legal_features", *PBX_COMPONENTS):
            self._timed(name, kset.run, name, ctx, sel, out)
        if len(priv_sel):
            self._timed("privileged", kset.run, "privileged", ctx, priv_sel, out)
        # polybots_extra.compute_all refuses non-finite values
        if not (np.isfinite(out.obs[:, spec.PBX_OBS]).all() and np.isfinite(out.obs[:, spec.PBX_SCALARS]).all()
                and np.isfinite(out.feats[:, spec.LEGAL_PBX]).all()):
            raise ValueError("polybots_extra: non-finite values in the extra inputs")
        for j, s in enumerate(sel.tolist()):
            so = objs[s]
            a, b = int(off[j]), int(off[j + 1])
            n = b - a
            ids = np.zeros(spec.MAX_LEGAL, np.int64)
            ids[:n] = legal.gid[a:b]
            valid = np.zeros(spec.MAX_LEGAL, bool)
            valid[:n] = True
            feats = np.zeros((spec.MAX_LEGAL, spec.LEGAL_FEAT_DIM), np.float32)
            feats[:n] = out.feats[a:b]
            enc = Encoded(out.obs[j], ids, valid, feats, so.id_to_raw, set(so.queued))
            w = so.w
            _set_wrapper_fields(w, so.req.turns_ended)
            w._queued_village_capture_unit_ids = set(so.queued)
            priv = out.priv[out.row_of_slot[s]] if so.req.want_priv else None
            results[s] = (so.tr, enc, priv)


# --- PolicySeat as a coroutine with a batched observation -----------------------------------------------------

# sha256 of inspect.getsource(polybots_env.PolicySeat._move), which _move_gen re-expresses (test_batched_wiring).
POLICY_SEAT_MOVE_SHA256 = "cae43e7b868a705220095f6b59495a0b802dbd326dac2ee0f4933c2f2acd9ee6"


def policy_seat_move_hash() -> str:
    import hashlib
    import inspect
    from pol_env.Tribes.py import polybots_env as pe
    return hashlib.sha256(inspect.getsource(pe.PolicySeat._move).encode()).hexdigest()


def seat_eligible(seat) -> bool:
    from pol_env.Tribes.py import polybots_env as pe

    return (not seat.unit_safety and seat.needs_extra and pe.encoder_reads_extra(seat.encoder)
            and wrapper_eligible(seat.encoder.wrapper))


def policy_seat_move_gen(seat, turn, turns_ended: int, decide_snapshot: bool = False):
    """PolicySeat.move with its translate + attach_extra + encode answered by the machine's ObservePipeline
    (`("observe", ObsRequest)`). `decide_snapshot`: the network decision is yielded as ("decide", "snapshot",
    (snapshot, enc)) (SnapshotPool grouped mode); otherwise `act` runs inline (batch 1). Seats the pipeline does
    not cover run the legacy PolicySeat.move."""
    if not seat_eligible(seat):
        if decide_snapshot:
            from pol_env.Tribes.py.batched.opponents.snapshot_pool import policy_seat_move_gen as legacy_gen
            return (yield from legacy_gen(seat, turn, turns_ended))
        return seat.move(turn, turns_ended)
    index, source = yield from _move_gen(seat, turn, turns_ended, decide_snapshot)
    seat.counts[source] = seat.counts.get(source, 0) + 1
    return index


def _move_gen(seat, turn, turns_ended, decide_snapshot):
    """PolicySeat._move, line for line, for an eligible seat (no unit safety, extras read)."""
    from pol_env.Tribes.py import polybots_env as pe
    ab = pe.ab

    if seat.pending is not None:
        i = pe.deferred_capture_index(turn, turns_ended, seat.pending)
        if i is not None:
            return i, "deferred_capture"
        seat.pending = None
        return pe.end_turn_index(turn), "policy"
    tr, enc, _ = yield ("observe", ObsRequest(turn, int(turns_ended), seat.encoder, seat.memory))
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


def fallback_report() -> Dict[str, Dict[str, float]]:
    """kernels.STATS for the encode components, with the fallback rate."""
    rep = {}
    for c in ENCODE_COMPONENTS:
        s = K.STATS.get(c)
        if s:
            rep[c] = {"calls": s["calls"], "slots": s["slots"], "fallback": s["fallback"],
                      "rate": (s["fallback"] / s["slots"]) if s["slots"] else 0.0}
    return rep
