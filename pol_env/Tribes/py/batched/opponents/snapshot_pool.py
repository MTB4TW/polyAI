"""League snapshots for many slots (batched-pipeline plan M2, E5, E12).

One `SnapshotOpponent` (one torch model) per checkpoint is shared by every slot; each slot plays it through a
shallow copy (`copy.copy`) that owns its own torch Generator, so `reseed(map_seed*31+7)` and the sampling stream
stay per slot exactly as with one SnapshotOpponent per env. The copy runs the snapshot's own `act` on the shared
network, so a batch-1 decision is the legacy decision (gate: the slot machine replays every snapshot trace game
exactly with the pool, test_batched_snapshot.py).

    SnapshotPool.act(snap_ids, obs, legal, gens, mode) -> int64[k] global ids

- `batch1`: one forward per decision (the legacy shape, exact). Parity and evaluation mode.
- `stacked` (M5h, exact): per snapshot, one batched forward over the slots that ask it this round
  (`snapshot_exact.ExactForward`: convolutions as im2col + one GEMM over the states, the small layers per state,
  the scorer on the valid legal rows packed in blocks of the legacy width), probabilities bitwise equal to batch 1
  (selftest per model, the first decisions re-checked at batch 1); each slot samples its own row with its own
  Generator. Parity-safe; a snapshot that is not eligible or fails a check keeps batch 1.
- `grouped`: one forward per snapshot over all slots that ask it this round, legal rows padded to a common width
  (E12: SnapshotOpponent stacks rows), then each slot samples its own probability row with its own Generator,
  padded back to the legacy width so the Generator consumes exactly what batch 1 would. A batched CPU forward is
  not guaranteed to give batch-1 probabilities bit for bit, so agreement with batch1 is measured (divergence D-4):
  `GROUPED_STATS` counts decisions, chosen-id agreement and the max |p - p_batch1| when checking is on.
- E5: a snapshot whose interface differs from the learner's (it strips inputs or maps ids: `strip` / `id_map`)
  always takes the batch-1 path (its own legacy code), never the grouped forward.

`policy_seat_move_gen` is `PolicySeat._move` as a slot coroutine: it yields ("decide", "snapshot", request) for
the network decision so the machine can group requests across slots.
"""

from __future__ import annotations

import copy
import os
from collections import OrderedDict
from typing import Callable, Dict, List, Literal, Optional, Sequence

import numpy as np

Mode = Literal["batch1", "stacked", "grouped"]
LATEST_NAME = "latest.cleanrl_model"  # combat_selfplay.LATEST_NAME: the learner's current weights (league mix)
GROUPED_STATS = {"decisions": 0, "forwards": 0, "checked": 0, "agree": 0, "max_abs_prob_diff": 0.0,
                 "legacy_route": 0}


class SnapshotPool:
    """Shared snapshot models; `loader(path, wrapper)` for a slot's CombatLeague returns that slot's own copy."""

    def __init__(self, encoder, max_base: Optional[int] = None):
        self.encoder = encoder
        # POLYVISION_SNAPSHOT_POOL_MAX (CHANGELOG 190): at most this many shared models, least recently used evicted
        # (slots playing an evicted model keep their own reference to it); 0 / unset: never evicted (as before)
        if max_base is None:
            max_base = int(os.environ.get("POLYVISION_SNAPSHOT_POOL_MAX", "0") or 0)
        self.max_base = max(0, int(max_base))
        self.base: "OrderedDict[str, object]" = OrderedDict()
        self.evicted = 0
        self.latest: Dict[str, tuple] = {}  # latest.cleanrl_model path -> ((mtime_ns, size), model); league mix only
        self.latest_loads = 0

    def shared(self, path: str):
        if os.path.basename(str(path)) == LATEST_NAME:
            return self._shared_latest(path)
        if path not in self.base:
            from pol_env.Tribes.py import polybots_env as pe
            self.base[path] = pe.load_snapshot(path, self.encoder, memo=False)
            while self.max_base and len(self.base) > self.max_base:
                self.base.popitem(last=False)
                self.evicted += 1
        elif self.max_base:
            self.base.move_to_end(path)
        return self.base[path]

    def _shared_latest(self, path: str):
        """POLYVISION_COMBAT_LEAGUE_MIX self-play (CHANGELOG 161): <run dir>/latest.cleanrl_model is rewritten by the
        trainer (--league-latest-every), so its shared model is keyed by the file's (mtime, size) and reloaded when
        it changes; the previous model is dropped from the pool (slots still playing it keep their own reference)."""
        st = os.stat(path)
        sig = (st.st_mtime_ns, st.st_size)
        cur = self.latest.get(path)
        if cur is None or cur[0] != sig:
            from pol_env.Tribes.py import polybots_env as pe
            self.latest[path] = (sig, pe.load_snapshot(path, self.encoder, memo=False))
            self.latest_loads += 1
            print(f"[LEAGUE] snapshot pool: latest weights loaded (load {self.latest_loads}, pid {os.getpid()}): "
                  f"{path}", flush=True)
        return self.latest[path][1]

    def slot_copy(self, path: str):
        """A per-slot SnapshotOpponent: the shared model and settings, its own Generator."""
        import torch

        base = self.shared(path)
        mine = copy.copy(base)
        mine.generator = torch.Generator().manual_seed(0)
        mine._pool_base = base
        return mine

    def loader(self, path: str, _wrapper=None):
        return self.slot_copy(path)

    @staticmethod
    def exact_route(snapshot) -> bool:
        """E5: interface adapters on -> the snapshot's own batch-1 code."""
        return (getattr(snapshot, "strip", None) is not None or getattr(snapshot, "id_map", None) is not None
                or bool(getattr(snapshot, "deterministic", False))
                or float(getattr(snapshot, "temperature", 1.0)) != 1.0)

    def act(self, snap_ids: Sequence, obs, legal, gens: List, mode: Mode = "batch1", snapshots=None,
            check: bool = False) -> np.ndarray:
        """Global ids for k requests. snap_ids: the shared-model key of each request; obs [k,22423]; legal
        (ids [k,W], valid [k,W], feats [k,W,161]) at the legacy width; gens: each slot's Generator; snapshots:
        each request's per-slot SnapshotOpponent (needed for batch1 / the E5 route)."""
        ids, valid, feats = legal
        k = len(snap_ids)
        out = np.zeros(k, dtype=np.int64)
        if mode == "batch1":
            for j in range(k):
                out[j] = int(snapshots[j].act(obs[j], ids[j], valid[j], feats[j]))
            return out
        groups: Dict[object, List[int]] = {}
        for j in range(k):
            if snapshots is not None and self.exact_route(snapshots[j]):
                GROUPED_STATS["legacy_route"] += 1
                out[j] = int(snapshots[j].act(obs[j], ids[j], valid[j], feats[j]))
                continue
            groups.setdefault(snap_ids[j], []).append(j)
        for key, js in groups.items():
            first = snapshots[js[0]] if snapshots is not None else (self.base[key] if key in self.base else self.shared(key))
            model = getattr(first, "_pool_base", first)
            if mode == "stacked":  # M5h, exact: snapshot_exact.ExactForward (selftested, first decisions verified)
                probs = stacked_probs(model, [obs[j] for j in js], [ids[j] for j in js], [valid[j] for j in js],
                                      [feats[j] for j in js])
                if probs is None:
                    for j in js:
                        STACKED_STATS["ineligible"] += 1
                        out[j] = int(snapshots[j].act(obs[j], ids[j], valid[j], feats[j]))
                    continue
                STACKED_STATS["groups"] += 1
                STACKED_STATS["decisions"] += len(js)
                for row, j in enumerate(js):
                    if check:
                        ref = batch1_probs(model, obs[j], ids[j], valid[j], feats[j])
                        STACKED_STATS["checked"] += 1
                        STACKED_STATS["bitwise"] += int(torch_equal(ref, probs[row]))
                    out[j] = int(np.asarray(ids[j])[sample_slot(model, probs[row], gens[j], valid[j])])
                continue
            probs = grouped_probs(model, [obs[j] for j in js], [ids[j] for j in js], [valid[j] for j in js],
                                  [feats[j] for j in js])
            GROUPED_STATS["forwards"] += 1
            for row, j in enumerate(js):
                GROUPED_STATS["decisions"] += 1
                p = probs[row]
                ref = None
                if check:
                    ref = batch1_probs(model, obs[j], ids[j], valid[j], feats[j])
                    GROUPED_STATS["max_abs_prob_diff"] = max(GROUPED_STATS["max_abs_prob_diff"],
                                                             float(np.max(np.abs(ref.numpy() - p.numpy()))))
                    g2 = _clone_gen(gens[j])
                slot = sample_slot(model, p, gens[j], valid[j])
                if check:
                    ref_slot = sample_slot(model, ref, g2, valid[j])
                    GROUPED_STATS["checked"] += 1
                    GROUPED_STATS["agree"] += int(ref_slot == slot)
                out[j] = int(np.asarray(ids[j])[slot])
        return out


STACKED_STATS = {"decisions": 0, "groups": 0, "ineligible": 0, "checked": 0, "bitwise": 0}


def torch_equal(a, b) -> bool:
    import torch
    return bool(torch.equal(a, b))


def stacked_eligible(model) -> bool:
    """The snapshot's agent is SpatialResNetAgent's own forward (snapshot_exact.eligible); the per-model selftest
    still decides whether the exact batched path is used."""
    agent = getattr(model, "agent", None)
    if agent is None:
        return False
    from pol_env.Tribes.py.batched.opponents import snapshot_exact
    return snapshot_exact.eligible(agent)


def stacked_probs(model, vecs, idss, valids, featss):
    """[k, W] probabilities for k states of one snapshot, each row bitwise the batch-1 row SnapshotOpponent.act
    samples from (opponents/snapshot_exact.py: im2col + one GEMM per conv over the states, per-state small layers,
    the scorer on the valid rows packed in W-row blocks), or None when the model is not eligible, its selftest
    failed or a verified decision differed (the caller then runs batch 1)."""
    from pol_env.Tribes.py.batched.opponents import snapshot_exact
    return snapshot_exact.exact_probs(model, vecs, idss, valids, featss)


def _clone_gen(g):
    import torch
    c = torch.Generator()
    c.set_state(g.get_state())
    return c


def _dist(model, vec, ids, valid, feats):
    torch = model._torch
    with torch.inference_mode():
        return model.agent.get_action_distribution(
            torch.as_tensor(vec, dtype=torch.float32), legal_global_ids=torch.as_tensor(ids, dtype=torch.long),
            legal_action_valid_mask=torch.as_tensor(valid, dtype=torch.bool),
            legal_action_features=torch.as_tensor(feats, dtype=torch.float32))


def batch1_probs(model, vec, ids, valid, feats):
    """The probability row SnapshotOpponent.act samples from (legacy width)."""
    d = _dist(model, np.asarray(vec, np.float32).reshape(1, -1), np.asarray(ids).reshape(1, -1),
              np.asarray(valid, bool).reshape(1, -1), np.asarray(feats, np.float32)[None])
    return d.probs[0]


def grouped_probs(model, vecs, idss, valids, featss):
    """One forward for many states, legal rows trimmed to the widest valid count (rounded up to 32), then the
    probability rows padded back to the legacy width W with zeros."""
    import torch

    W = int(np.asarray(idss[0]).shape[0])
    n = max(int(np.asarray(v, bool).sum()) for v in valids)
    w = min(W, max(32, ((n + 31) // 32) * 32))
    d = _dist(model, np.stack([np.asarray(v, np.float32).reshape(-1) for v in vecs]),
              np.stack([np.asarray(i)[:w] for i in idss]), np.stack([np.asarray(v, bool)[:w] for v in valids]),
              np.stack([np.asarray(f, np.float32)[:w] for f in featss]))
    p = d.probs
    if w < W:
        p = torch.cat([p, torch.zeros((p.shape[0], W - w), dtype=p.dtype)], dim=1)
    return p


def sample_slot(model, probs, gen, valid) -> int:
    """SnapshotOpponent.act's sampling (temperature 1, not deterministic) on one probability row."""
    torch = model._torch
    slot = int(torch.multinomial(probs, 1, generator=gen).item())
    if not np.asarray(valid)[slot]:
        raise RuntimeError("Snapshot opponent picked an invalid slot")
    return slot


def policy_seat_move_gen(seat, turn, turns_ended: int, game_tribes=None):
    """PolicySeat.move as a coroutine: the network decision is yielded as ("decide", "snapshot", request).
    `game_tribes`: (this seat's game tribe, the other's), for a snapshot with tribe inputs (CHANGELOG 182)."""
    index, source = yield from _move_gen(seat, turn, turns_ended, game_tribes)
    seat.counts[source] = seat.counts.get(source, 0) + 1
    return index


def _move_gen(seat, turn, turns_ended, game_tribes=None):
    """PolicySeat._move, line for line, with `self.act(...)` yielded (unit safety: the legacy path inline)."""
    from pol_env.Tribes.py import polybots_env as pe
    ab = pe.ab

    if seat.unit_safety:  # the filter may call act twice; keep the legacy code (batch 1)
        return seat._move(turn, turns_ended, game_tribes)
    if seat.pending is not None:
        i = pe.deferred_capture_index(turn, turns_ended, seat.pending)
        if i is not None:
            return i, "deferred_capture"
        seat.pending = None
        return pe.end_turn_index(turn), "policy"
    reads_extra = seat.needs_extra and pe.encoder_reads_extra(seat.encoder)
    if reads_extra or pe.encoder_reads_tribes(seat.encoder, game_tribes):
        tr = ab.translate(turn, turns_ended, game_tribes=game_tribes)
        if reads_extra:
            pe.attach_extra(seat.encoder, tr, turn, turns_ended, seat.memory)
        enc = seat.encoder.encode(tr.obs, tr.legal, turns_ended) if tr.legal else None
    elif hasattr(seat.encoder, "translate_encode"):
        tr, enc = seat.encoder.translate_encode(turn, turns_ended)
    else:
        tr = ab.translate(turn, turns_ended, game_tribes=game_tribes)
        enc = seat.encoder.encode(tr.obs, tr.legal, turns_ended) if tr.legal else None
    if not tr.legal:
        return ab.heuristic_move(turn), "heuristic"
    if not enc.valid.any():
        return ab.heuristic_move(turn), "heuristic"
    snapshot = getattr(seat.act, "__self__", None)
    if snapshot is None or not hasattr(snapshot, "agent"):
        gid = int(seat.act(enc.vec, enc.ids, enc.valid, enc.feats))
    else:
        gid = int((yield ("decide", "snapshot", (snapshot, enc))))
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


def decider(mode: Mode, pool: Optional[SnapshotPool] = None, check: bool = False) -> Callable:
    """SlotMachine decider for ("decide", "snapshot", (snapshot, enc)) requests."""
    def decide(items):
        snaps = [req[0] for _, req in items]
        encs = [req[1] for _, req in items]
        keys = [id(getattr(s, "_pool_base", s)) for s in snaps]
        p = pool or SnapshotPool(None)
        return p.act(keys, [e.vec for e in encs], ([e.ids for e in encs], [e.valid for e in encs],
                                                   [e.feats for e in encs]),
                     [s.generator for s in snaps], mode=mode, snapshots=snaps, check=check).tolist()
    return decide
