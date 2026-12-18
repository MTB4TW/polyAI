"""The PPO update, lifted out of ppo.py's main() (M0a of the batched pipeline, docs/batched-pipeline/).

run_ppo_update() is the former `_run_ppo_update` closure of ppo.py, moved here unchanged: the names it used to
read from main()'s scope come from an UpdateState (long-lived trainer objects) and an UpdateBatch (one rollout).
tools/batched/train_equivalence.py (T0) checks that ppo.py with this module trains bitwise identically to the
pre-extraction ppo.py.

The old-logprob check has two modes (--old-logprob-recompute-mode):
  legacy  (default) one forward over the whole batch at the batch's widest legal width; fails if the maximum
          |recomputed - stored| exceeds --old-logprob-recompute-tol. Exactly the old behaviour.
  grouped recompute in the rollout's own shapes: each forward group (one rollout step, or one half of a step with
          --overlap-rollout) is recomputed with exactly its rows, in rollout order, at the legal width the rollout
          used, with TF32 off (the rollout forwards run with TF32 off too in this mode). Fails if the p99.9 of
          |diff| exceeds tol or the maximum exceeds 10 x tol. On the CPU the difference is exactly 0.
In both modes the PPO ratio uses the stored logprobs, and an invalid selected slot or a slot whose id is not the
action stays a hard error.

args.old_logprob_from_recompute (set only by ppo_ragged.py under --rollout-autocast bf16; absent = off, the unchanged
path): the rollout ran its forwards in bf16, so the stored logprobs carry bf16 rounding. The PPO ratio then uses the
fp32 recompute with behaviour_net as the old logprobs (epoch-0 ratios are 1 up to the update's own precision, so
approx_kl and --target-kl see no bf16 offset), and a recompute difference over the tolerance only prints a warning
with the margin; it still stops the run when the maximum is not finite or exceeds 10 x tol (a real mismatch, not
rounding). Needs every row recomputed (grouped mode with --recompute-sample-every 1).

Advantage filtering (--adv-filter-quantile q / --adv-filter-min m; both unset = off, the unchanged path; CHANGELOG 151):
after GAE or V-trace the epochs train only on the rows with |advantage| >= max(quantile_q(|advantage|), m), as
Ataraxos' adv_mask, padded with the next-largest rows to whole minibatches (adv_filter_rows). The old-logprob check, the
critic values and the advantages still use every row. Not exact (it changes which rows train); q = 0, m = 0 equals off
bitwise (tools/tests/test_adv_filter.py). Refused with UpdateBatch.minibatch_indices (fixed ragged minibatches).

Human behaviour cloning (UpdateState.human_bc, --human-bc-data; None = off, the unchanged path; CHANGELOG 128 / 162):
outside the critic warm-up every minibatch adds coef(rollout_step) * the weighted cross-entropy of the policy on a
separate batch of human positions (human_bc_aux.HumanBCAux), drawn from a generator seeded by (seed, iteration) and
independent of the PPO rows (so of the advantage filter). Logged as losses/human_bc and charts/human_bc_coef.
"""
from __future__ import annotations

import contextlib
import threading
import time
from dataclasses import dataclass
from typing import Any, NamedTuple, Optional

import numpy as np
import torch
import torch.nn as nn

from py_rl.cleanrl.cleanrl.anchor_kl import anchor_kl
from py_rl.cleanrl.cleanrl.gae import compute_gae, per_turn_discounts
from py_rl.cleanrl.cleanrl.precision import no_tf32
from py_rl.cleanrl.cleanrl.teacher_kickstart import kickstart_cross_entropy

RECOMPUTE_MODES = ("legacy", "grouped")


def legal_widths_per_row(valid_mask: torch.Tensor) -> np.ndarray:
    """Per row: index of the last valid slot + 1 (0 for a row without one), as a numpy array on the CPU."""
    k = valid_mask.shape[1]
    pos = torch.arange(1, k + 1, device=valid_mask.device).expand_as(valid_mask)
    return (pos * valid_mask.bool()).max(dim=1).values.cpu().numpy()


def round_legal_width(width, multiple, cap) -> int:
    """width rounded up to a multiple of `multiple`, at most `cap`: a few distinct shapes instead of one per count
    (the MPS backend compiles kernels per shape; CUDA and the CPU do not care)."""
    m = max(1, int(multiple))
    return min(int(cap), ((max(1, int(width)) + m - 1) // m) * m)


class PaddedLegal(NamedTuple):
    ids: torch.Tensor
    valid: torch.Tensor
    features: Optional[torch.Tensor]


@dataclass
class LegalBatch:
    """The flattened legal tensors of one rollout ([B, max_legal(, F)]) and, with --trim-legal-padding, the
    per-row widths (legal_widths_per_row) that legal_batch trims to."""
    ids: torch.Tensor
    valid: torch.Tensor
    features: Optional[torch.Tensor]
    widths: Optional[np.ndarray]
    max_legal: int


def legal_batch(batch: LegalBatch, inds, width_rule: int) -> PaddedLegal:
    """(ids, valid, features) for sample indices inds (None = the whole batch), trimmed if batch.widths is set:
    to the widest selected row rounded up to a multiple of width_rule (the old `_legal_batch` of ppo.py)."""
    k = int(batch.max_legal)
    if batch.widths is not None:
        k = round_legal_width(batch.widths.max() if inds is None else batch.widths[inds].max(), width_rule, k)
    sel = slice(None) if inds is None else inds
    feats = None
    if batch.features is not None:
        feats = batch.features[sel, :k] if k < int(batch.max_legal) else batch.features[sel]
    if k < int(batch.max_legal):
        return PaddedLegal(batch.ids[sel, :k], batch.valid[sel, :k], feats)
    return PaddedLegal(batch.ids[sel], batch.valid[sel], feats)


# ----------------------------------------------------------------------------------------------------------------
# Old-logprob recompute in the rollout's shapes (grouped mode).

def rollout_forward_groups(num_steps: int, num_envs: int, step_widths, env_slices=None):
    """Per flattened sample (row = step * num_envs + env): the forward group id and the legal width the rollout
    used for it. Without env_slices a group is one rollout step (all envs in one forward); with env_slices (the
    --overlap-rollout halves) a group is one slice of one step. Group ids increase in rollout order."""
    slices = list(env_slices) if env_slices else [slice(0, num_envs)]
    groups = np.empty((num_steps, num_envs), dtype=np.int64)
    widths = np.empty((num_steps, num_envs), dtype=np.int64)
    for t in range(num_steps):
        for h, sl in enumerate(slices):
            groups[t, sl] = t * len(slices) + h
        widths[t, :] = int(step_widths[t])
    return groups.reshape(-1), widths.reshape(-1)


def group_rows(groups: np.ndarray, group_ids=None):
    """[(group id, row indices in ascending order)] for the given group ids (default: all), in group-id order."""
    groups = np.asarray(groups)
    ids = np.unique(groups) if group_ids is None else np.asarray(sorted(set(int(g) for g in group_ids)))
    order = np.argsort(groups, kind="stable")
    sorted_groups = groups[order]
    out = []
    for g in ids:
        lo, hi = np.searchsorted(sorted_groups, g, "left"), np.searchsorted(sorted_groups, g, "right")
        out.append((int(g), np.sort(order[lo:hi])))
    return out


def recompute_old_logprobs(behaviour_net, batch, groups: np.ndarray, widths: np.ndarray, *,
                           group_ids=None) -> torch.Tensor:
    """Logprobs of the stored selected slots, recomputed group by group in the rollout's own shapes (plan 3.8).

    batch: dict with obs [B, ...], legal_ids / legal_valid [B, K], legal_features [B, K, F] or None,
    selected_slots [B] (flattened rollout order). groups / widths [B]: each row's forward group id and the legal
    width the rollout used for it (rollout_forward_groups). Each group runs as one forward over exactly its rows
    (ascending, i.e. env order), with legal tensors cut to the group's width, under no_tf32().

    Returns a float tensor [B] in row order. group_ids (an extension of the frozen signature; default all groups)
    restricts the recompute to those groups; rows of other groups are NaN (recomputed_rows() lists the others)."""
    B = int(np.asarray(groups).shape[0])
    out = None
    with torch.no_grad(), no_tf32():
        for g, rows in group_rows(groups, group_ids):
            w = np.unique(np.asarray(widths)[rows])
            if w.shape[0] != 1:
                raise RuntimeError(f"recompute: forward group {g} has rows with different widths {w.tolist()}")
            k = int(w[0])
            idx = torch.as_tensor(rows, dtype=torch.long, device=batch["obs"].device)
            if batch.get("legal_fn") is not None:
                # CSR-backed rollouts (ragged trainer): the group's rows densified at exactly width k.
                ids_k, valid_k, feats_k = batch["legal_fn"](rows, k)
            else:
                feats = batch.get("legal_features")
                ids_k, valid_k = batch["legal_ids"][idx, :k], batch["legal_valid"][idx, :k]
                feats_k = feats[idx, :k] if feats is not None else None
            _, _, logp, _, _ = behaviour_net.get_action_and_value(
                batch["obs"][idx],
                legal_global_ids=ids_k,
                legal_action_valid_mask=valid_k,
                legal_action_features=feats_k,
                selected_slot=batch["selected_slots"][idx],
            )
            if out is None:
                out = torch.full((B,), float("nan"), dtype=logp.dtype, device=logp.device)
            out[idx.to(logp.device)] = logp
    if out is None:
        out = torch.full((B,), float("nan"), device=batch["obs"].device)
    return out


def recomputed_rows(groups: np.ndarray, group_ids=None) -> np.ndarray:
    """Row indices (ascending) that recompute_old_logprobs(..., group_ids=group_ids) fills."""
    groups = np.asarray(groups)
    if group_ids is None:
        return np.arange(groups.shape[0])
    return np.flatnonzero(np.isin(groups, np.asarray(list(group_ids), dtype=groups.dtype)))


@dataclass
class RecomputeReport:
    max_abs_diff: float
    p999_abs_diff: float
    n: int
    tol: float
    quantile: float
    ok: bool

    def message(self) -> str:
        return (f"old_logprob recompute: max_abs_diff={self.max_abs_diff:.8f} p{self.quantile * 100:g}="
                f"{self.p999_abs_diff:.8f} over {self.n} samples (tol={self.tol:.8f}: fails if the quantile > tol "
                f"or the max > 10 x tol)")


def check_old_logprobs(stored, recomputed, tol, *, quantile=0.999) -> RecomputeReport:
    """Fails (ok=False) when the `quantile` of |recomputed - stored| exceeds tol or the maximum exceeds 10 x tol."""
    # float64 on the CPU (MPS has no float64): the same numbers as on a CUDA device (IEEE float64 on both)
    diff = (recomputed.detach().cpu().double() - stored.detach().cpu().double()).abs().numpy()
    if diff.size == 0:
        return RecomputeReport(0.0, 0.0, 0, float(tol), float(quantile), True)
    mx = float(diff.max())
    q = float(np.quantile(diff, quantile))
    ok = bool(np.isfinite(mx)) and q <= float(tol) and mx <= 10.0 * float(tol)
    return RecomputeReport(mx, q, int(diff.size), float(tol), float(quantile), ok)


def _old_logprobs_from_recompute(stored, recomputed, rows, max_abs_diff: float, q_abs_diff: float, tol: float,
                                 out: list):
    """args.old_logprob_from_recompute: the stored logprobs with `rows` replaced by the fp32 recompute (a copy; the
    rollout buffer is left as it was). Over tol: a warning with the margin (bf16 rounding grows with the logits);
    a non-finite maximum or one over 10 x tol stays a hard error."""
    if not np.isfinite(max_abs_diff) or max_abs_diff > 10.0 * tol:
        raise RuntimeError(f"Pre-update old_logprob invariant failed (old logprobs from the recompute): "
                           f"max_abs_diff={max_abs_diff:.8f} > 10 x tol={10.0 * tol:.8f}")
    out.append(("losses/old_logprob_recompute_margin", tol - q_abs_diff))
    if q_abs_diff > tol:
        print(f"[RECOMPUTE] warning: rollout-autocast logprobs differ from the fp32 recompute by {q_abs_diff:.4f} "
              f"(max {max_abs_diff:.4f}) > tol {tol:.4f}; training on the fp32 recompute", flush=True)
    fixed = stored.clone()
    fixed[rows.to(fixed.device)] = recomputed.to(device=fixed.device, dtype=fixed.dtype)
    return fixed


def sampled_group_ids(num_groups: int, every: int, offset: int = 0):
    """Every `every`-th forward group (1 = all of them), starting at offset % every."""
    every = max(1, int(every))
    return list(range(int(offset) % every, int(num_groups), every))


# ----------------------------------------------------------------------------------------------------------------
# Advantage filtering (Ataraxos, CHANGELOG 151; opt-in, --adv-filter-quantile / --adv-filter-min).

ADV_FILTER_VERSION = "abs_adv_quantile_v1"


def adv_filter_config(args):
    """(q, m) when advantage filtering is on (either flag given), else None. Raises ValueError on bad values."""
    q = getattr(args, "adv_filter_quantile", None)
    m = getattr(args, "adv_filter_min", None)
    if q is None and m is None:
        return None
    q = 0.0 if q is None else float(q)
    m = 0.0 if m is None else float(m)
    if not (0.0 <= q < 1.0):
        raise ValueError(f"--adv-filter-quantile must be in [0, 1), got {q}")
    if not (m >= 0.0 and np.isfinite(m)):
        raise ValueError(f"--adv-filter-min must be a finite number >= 0, got {m}")
    return q, m


def adv_filter_rows(abs_adv: np.ndarray, n_real: int, q: float, m: float, minibatch_size: int):
    """The rows the PPO epochs train on under advantage filtering: (rows ascending, threshold, kept count).

    thr = max(np.quantile(|adv|[:n_real], q) (linear, as torch.quantile), m); the kept rows are those of the first
    n_real with |adv| >= thr (as Ataraxos' adv_mask). So that every minibatch has minibatch_size rows (one shape on
    MPS), the kept rows are padded with the next-largest-|adv| rows up to a whole number of minibatches (at most
    n_real rows). With no row over the threshold (m above every |adv|), one minibatch of the largest rows trains.
    q = 0, m = 0 keeps every row: rows == np.arange(n_real)."""
    a = np.asarray(abs_adv)[: int(n_real)]
    n = int(a.shape[0])
    thr = max(float(np.quantile(a.astype(np.float64), float(q))), float(m))
    n_kept = int((a >= thr).sum())
    mb = max(1, int(minibatch_size))
    n_take = min(n, max(1, -(-n_kept // mb)) * mb)
    order = np.argsort(-a, kind="stable")  # largest |adv| first; ties by row index
    return np.sort(order[:n_take]).astype(np.int64), thr, n_kept


# ----------------------------------------------------------------------------------------------------------------
# The update.

@dataclass
class UpdateState:
    """Long-lived trainer objects the update reads (and, for the optimizer, networks and critic counters, changes)."""
    agent: Any
    optimizer: Any
    device: torch.device
    obs_shape: tuple
    action_shape: tuple
    action_n: int
    legal_trim: int
    grad_scaler: Any
    update_autocast_dtype: Optional[torch.dtype]
    non_critic_params: list
    profiler: Any
    privileged_critic: Any = None
    privileged_critic_guard: Any = None
    privileged_critic_reinits: int = 0
    anchor_agent: Any = None
    wandb_run: Any = None
    learner_stream: Any = None
    # Taken around the update's draws from torch's global generator (the privileged-critic re-init) when a rollout in
    # this process may save / restore that generator concurrently (ragged --async-update: slot_machine.TORCH_RNG_LOCK).
    torch_rng_lock: Any = None
    # MPS + --async-update: the learner and the rollout take turns on the device (DeviceTurn); None elsewhere.
    device_turn: Any = None
    # --human-bc-data (human_bc_aux.HumanBCAux): the auxiliary human BC loss; None = off.
    human_bc: Any = None
    # --fault-recovery (fault_recovery.FaultRecovery, CHANGELOG 195): recover from transient GPU faults; None = off.
    fault: Any = None


@dataclass
class UpdateBatch:
    """One rollout: buffers R and bootstrap tensors boot (as ppo.py builds them), the iteration, the global step
    of the rollout, the teacher coefficient, the parameters that collected R (behaviour_net), and for the grouped
    recompute the env slices of the forward groups (None: one forward over all envs per step)."""
    R: dict
    boot: dict
    it: int
    rollout_step: int
    teacher_coef_now: float
    behaviour_net: Any
    env_slices: Any = None
    # Ragged rollouts (ppo_batched --scheduler ragged, M3); both None on ppo.py's [T, N] path, which is unchanged.
    # gae_fn(rewards, values, dones, actions, next_value, next_done) -> (advantages, returns) replaces compute_gae;
    # forward_groups = (groups, widths) per row replaces rollout_forward_groups for the grouped recompute.
    gae_fn: Any = None
    forward_groups: Any = None
    # legal_csr: an object with `counts` (np int [B], each row's legal count, valid slots first), `cap` (int) and
    # `padded(inds, width) -> (ids, valid, feats or None)` torch tensors on the device. When set, R's legal tensors
    # are not read: every forward densifies only its own rows (per minibatch / per recompute chunk or group), at
    # round_legal_width(max count, legal_trim, cap) with --trim-legal-padding and at cap otherwise (the widths
    # legal_batch gives on the padded path).
    legal_csr: Any = None
    # minibatch_indices(epoch) -> list of np index arrays replaces the shuffle-and-slice of range(batch_size).
    minibatch_indices: Any = None
    # real_rows: rows >= real_rows are padding (ppo_batched --ragged-update-rows: a constant row count, so the
    # full-batch forwards keep one shape). Padding rows are computed in the full-batch forwards but excluded from
    # the old-logprob check, the return statistics, the observation statistics and the logged value statistics;
    # minibatch_indices must draw only real rows, and gae_fn must give them zero advantages.
    real_rows: Any = None
    # vtrace_fn (ragged --vtrace; None everywhere else, where nothing below changes): replaces gae_fn with V-trace for
    # off-policy rollouts (policy lag > 1). Before the epochs the update runs one no-grad forward of the learner's
    # current agent over the whole batch (minibatch-sized chunks, as the legacy recompute), giving the target logprobs
    # pi and values V; without a privileged critic V replaces the rollout's stored values (the behaviour critic's).
    # vtrace_fn(rewards, values, dones, actions, next_value, next_done, log_rhos) -> (advantages, returns, logs) with
    # log_rhos = log pi - stored logprob (padding rows 0); logs is a list of (name, value) appended to the update's.
    # vtrace_ratio_target=True makes PPO's ratio pi_theta / pi (the learner's policy at the start of the update,
    # decoupled PPO) instead of pi_theta / mu (the stored behaviour logprobs).
    vtrace_fn: Any = None
    vtrace_ratio_target: bool = False


class UpdateStats(NamedTuple):
    logs: list
    teacher_stats: tuple


class DeviceTurn:
    """One thread at a time on the device. PyTorch's MPS backend is not safe for two threads queueing work at once:
    with ppo.py --async-update on MPS, a learner-thread forward run while the rollout thread used the GPU returned
    wrong log-probs (the old-logprob check failed; the same rows recomputed on the CPU matched the stored ones).
    The holder synchronizes the device before it hands over, so one thread's kernels are never in flight while the
    other queues its own. The learner offers the device back between minibatches (yield_) when the rollout waits;
    the rollout holds it except while the envs step, so env stepping still overlaps the update."""

    def __init__(self, device):
        self.device = torch.device(device)
        self._cv = threading.Condition()
        self._owner = None
        self._waiters = 0
        self._gen = 0

    def _sync(self):
        if self.device.type == "mps":
            torch.mps.synchronize()
        elif self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def held(self) -> bool:
        return self._owner == threading.get_ident()

    def acquire(self):
        me = threading.get_ident()
        with self._cv:
            if self._owner == me:
                raise RuntimeError("DeviceTurn.acquire: this thread already holds the device")
            self._waiters += 1
            while self._owner is not None:
                self._cv.wait()
            self._waiters -= 1
            self._owner = me
            self._gen += 1
            self._cv.notify_all()

    def release(self):
        if not self.held():
            raise RuntimeError("DeviceTurn.release: this thread does not hold the device")
        self._sync()
        with self._cv:
            self._owner = None
            self._cv.notify_all()

    def yield_(self):
        """Hand the device to a waiting thread for its turn, then take it back (no-op if nobody waits)."""
        if self._waiters == 0:
            return
        gen = self._gen
        self.release()
        with self._cv:
            while self._gen == gen and self._waiters > 0:
                self._cv.wait()
        self.acquire()


def _dump_logprob_mismatch(recomputed, stored, b_obs, legal_batch_fn, selected, net, args):
    """With POLYVISION_DEBUG_DUMP_DIR set, save the worst rows of a failed old-logprob check (observation, legal rows,
    selected slot, both logprobs) and the behaviour net's weights, to recompute offline. Never raises."""
    import os

    out = os.environ.get("POLYVISION_DEBUG_DUMP_DIR")
    if not out:
        return
    try:
        diff = (recomputed.float() - stored.float()).abs()
        rows = torch.argsort(diff, descending=True)[:16].cpu().numpy()
        ids, valid, feats = legal_batch_fn(rows)
        # the whole recompute chunk holding the worst row (the forward that went wrong, in its own batch)
        step = max(1, int(args.minibatch_size))
        lo = (int(rows[0]) // step) * step
        chunk = np.arange(lo, min(lo + step, int(b_obs.shape[0])))
        c_ids, c_valid, c_feats = legal_batch_fn(chunk)
        chunk_dump = {"chunk_rows": chunk, "chunk_obs": b_obs[chunk].cpu(), "chunk_ids": c_ids.cpu(),
                      "chunk_valid": c_valid.cpu(), "chunk_feats": None if c_feats is None else c_feats.cpu(),
                      "chunk_selected": selected[chunk].cpu(), "chunk_recomputed": recomputed[chunk].cpu(),
                      "chunk_stored": stored[chunk].cpu()}
        path = os.path.join(out, f"logprob_mismatch_{os.getpid()}.pt")
        torch.save({"rows": rows, "diff": diff[rows].cpu(), "recomputed": recomputed[rows].cpu(),
                    "stored": stored[rows].cpu(), "obs": b_obs[rows].cpu(), "ids": ids.cpu(), "valid": valid.cpu(),
                    "feats": None if feats is None else feats.cpu(), "selected": selected[rows].cpu(),
                    "state_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                    "n_over_tol": int((diff > float(args.old_logprob_recompute_tol)).sum()), **chunk_dump}, path)
        print(f"[DEBUG] old-logprob mismatch dump: {path}", flush=True)
    except Exception as e:  # diagnostics must never mask the real error
        print(f"[DEBUG] old-logprob mismatch dump failed: {e!r}", flush=True)


def run_ppo_update(state: UpdateState, batch: UpdateBatch, args) -> UpdateStats:
    """The PPO update (_run_ppo_update_body); with state.device_turn it holds the device for the update, offering it
    back to the rollout between minibatches."""
    turn = state.device_turn
    body = _run_ppo_update_body if state.fault is None else _run_ppo_update_guarded
    if turn is None:
        return body(state, batch, args)
    turn.acquire()
    try:
        return body(state, batch, args)
    finally:
        turn.release()


def _run_ppo_update_guarded(state: UpdateState, batch: UpdateBatch, args) -> UpdateStats:
    """--fault-recovery (fault_recovery.py): the update, skipped and rolled back to the last-good copy when its batch
    is dropped, when it raises, or when it leaves non-finite losses, parameters or optimizer state."""
    from py_rl.cleanrl.cleanrl.fault_recovery import FAULT_ERRORS, BatchDropped, logs_finite

    fr = state.fault
    if not fr.has_good():  # the first update: the weights it starts from (init or resume) are the last good ones
        fr.remember(state)

    def skipped(reason, restore_counter=False):
        fr.restore(state)
        if restore_counter:
            fr.bump("param_restore")
        fr.drop(reason)  # FaultAbort after max_dropped in a row
        return UpdateStats([("losses/epochs_completed", 0.0), ("fault/update_skipped", 1.0)], (0.0, 0, 0, 0))

    try:
        stats = _run_ppo_update_body(state, batch, args)
    except BatchDropped as e:
        return skipped(f"it={batch.it}: {e}")
    except FAULT_ERRORS as e:  # a fault inside the epochs: optimizer steps may already be applied
        return skipped(f"it={batch.it}: the update raised {e!r}", restore_counter=True)
    bad = logs_finite(stats.logs)
    if bad:
        return skipped(f"it={batch.it}: non-finite {bad}", restore_counter=True)
    if not fr.state_finite(state):
        return skipped(f"it={batch.it}: non-finite parameters or optimizer state after the update",
                       restore_counter=True)
    fr.good_update()
    fr.remember(state)
    return UpdateStats(list(stats.logs) + [("fault/update_skipped", 0.0)], stats.teacher_stats)


def _legacy_recompute_guarded(fr, net, b_obs, legal_fn, sel, stored, n_real, args, features):
    """--fault-recovery: the legacy old-logprob recompute in minibatch-sized chunks, each checked against the stored
    logprobs. Failing chunks (raised, non-finite or over tol) are recomputed on a CPU copy of `net`: if the CPU
    disagrees too, the rollout data is corrupt (BatchDropped); if it agrees, the device recompute glitched and is
    retried once (fault/recompute_retry), dropping the batch if it fails again. Returns the recomputed logprobs."""
    import os

    from py_rl.cleanrl.cleanrl.fault_recovery import FAULT_ERRORS, BatchDropped, cpu_clone

    tol = float(args.old_logprob_recompute_tol)
    step = max(1, int(args.minibatch_size))
    n = int(b_obs.shape[0])
    chunks = [np.arange(lo, min(lo + step, n)) for lo in range(0, n, step)]
    stored_cpu = stored.detach().float().cpu()

    def run_chunk(m, ci, to_cpu=False):
        c_ids, c_valid, c_feats = legal_fn(ci)
        o, s = b_obs[int(ci[0]):int(ci[-1]) + 1], sel[int(ci[0]):int(ci[-1]) + 1]
        c_feats = c_feats if features else None
        if to_cpu:
            o, s, c_ids, c_valid = o.cpu(), s.cpu(), c_ids.cpu(), c_valid.cpu()
            c_feats = None if c_feats is None else c_feats.cpu()
        _, _, lp, _, _ = m.get_action_and_value(o, legal_global_ids=c_ids, legal_action_valid_mask=c_valid,
                                                legal_action_features=c_feats, selected_slot=s)
        return lp.detach().float().cpu()

    def chunk_diff(ci, lp):
        """max |recomputed - stored| over the chunk's real rows (inf when not finite, 0 with none)."""
        if lp is None:
            return float("inf")
        real = ci < n_real
        if not real.any():
            return 0.0
        d = (lp[torch.as_tensor(real)] - stored_cpu[torch.as_tensor(ci[real])]).abs()
        return float(d.max()) if bool(torch.isfinite(d).all()) else float("inf")

    def attempt(m, ci, to_cpu=False):
        try:
            return run_chunk(m, ci, to_cpu), None
        except FAULT_ERRORS as e:
            return None, e

    results, bad = [], []
    for k, ci in enumerate(chunks):
        lp, err = attempt(net, ci)
        results.append(lp)
        if chunk_diff(ci, lp) > tol:
            bad.append((k, err))
    if not bad:
        return torch.cat(results).to(stored.device)
    worst = max(chunk_diff(chunks[k], results[k]) for k, _ in bad)
    print(f"[FAULT] old-logprob recompute failed on {len(bad)}/{len(chunks)} chunk(s) (max diff {worst:.4g}, tol "
          f"{tol:g}; first error {next((repr(e) for _, e in bad if e is not None), None)}): checking on the CPU",
          flush=True)
    if os.environ.get("POLYVISION_DEBUG_DUMP_DIR") and all(r is not None for r in results):
        _dump_logprob_mismatch(torch.cat(results)[:n_real], stored[:n_real].detach().cpu(), b_obs, legal_fn, sel,
                               net, args)
    cpu_net = cpu_clone(net)
    for k, _ in bad:
        lp_cpu, err = attempt(cpu_net, chunks[k], to_cpu=True)
        d = chunk_diff(chunks[k], lp_cpu)
        if d > tol:
            raise BatchDropped(f"the CPU recompute of chunk {k} disagrees with the stored logprobs too (max diff "
                               f"{d:.4g}{'' if err is None else ', ' + repr(err)}): the rollout data is corrupt")
    for k, _ in bad:  # the inputs agree on the CPU: the device recompute glitched; retry it once
        lp, err = attempt(net, chunks[k])
        d = chunk_diff(chunks[k], lp)
        if d > tol:
            raise BatchDropped(f"the device recompute of chunk {k} failed again after the CPU agreed (max diff "
                               f"{d:.4g}{'' if err is None else ', ' + repr(err)})")
        results[k] = lp
    fr.bump("recompute_retry")
    print(f"[FAULT] old-logprob recompute: the CPU agreed and the device retry passed on {len(bad)} chunk(s)",
          flush=True)
    return torch.cat(results).to(stored.device)


def _run_ppo_update_body(state: UpdateState, batch: UpdateBatch, args) -> UpdateStats:
    """The PPO update on one rollout (buffers R, bootstrap tensors boot) for iteration `it`. Runs in the main
    thread, or with --async-update in the learner thread while the next rollout is collected. Returns the
    scalars to log (at the rollout's step) and the teacher statistics; the main thread does the logging.
    behaviour_net holds the parameters that collected R (the old-logprob check recomputes with it)."""
    agent, optimizer, device = state.agent, state.optimizer, state.device
    obs_shape, action_shape, action_n, legal_trim = state.obs_shape, state.action_shape, state.action_n, state.legal_trim
    grad_scaler, update_autocast_dtype = state.grad_scaler, state.update_autocast_dtype
    non_critic_params, profiler = state.non_critic_params, state.profiler
    privileged_critic, privileged_critic_guard = state.privileged_critic, state.privileged_critic_guard
    anchor_agent, wandb_run, learner_stream = state.anchor_agent, state.wandb_run, state.learner_stream
    R, boot, it, rollout_step = batch.R, batch.boot, batch.it, batch.rollout_step
    teacher_coef_now, behaviour_net = batch.teacher_coef_now, batch.behaviour_net
    recompute_mode = str(getattr(args, "old_logprob_recompute_mode", "legacy"))
    if recompute_mode not in RECOMPUTE_MODES:
        raise ValueError(f"--old-logprob-recompute-mode must be one of {RECOMPUTE_MODES}, got {recompute_mode!r}")
    from_recompute = bool(getattr(args, "old_logprob_from_recompute", False))
    if from_recompute and args.actor_mode not in ("legal_only", "legal_features"):
        raise ValueError("old_logprob_from_recompute needs a legal actor mode (the recompute runs only there)")
    adv_filter = adv_filter_config(args)
    if adv_filter is not None and batch.minibatch_indices is not None:
        raise ValueError("advantage filtering (--adv-filter-*) needs the shuffled minibatches (not --ragged-minibatch "
                         "fixed or --ragged-update-rows)")
    t0_update = time.perf_counter()
    out = []
    # Annealing the rate if instructed to do so.
    if args.anneal_lr:
        frac = 1.0 - (it - 1.0) / args.num_iterations
        optimizer.param_groups[0]["lr"] = frac * args.learning_rate
    obs, actions, logprobs, rewards = R["obs"], R["actions"], R["logprobs"], R["rewards"]
    dones, values, priv_obs, selected_slots = R["dones"], R["values"], R["priv_obs"], R["selected_slots"]
    teacher_slots_buf = R["teacher_slots"]
    next_obs, next_done, next_priv_obs = boot["next_obs"], boot["next_done"], boot["next_priv_obs"]

    # bootstrap value if not done (rollout buffers R)
    with torch.no_grad():
        if privileged_critic is not None:
            # The rollout's value estimates (from the policy's own head) are replaced by the privileged critic's.
            # copy_ keeps the buffer object the overlap stepper writes into.
            values.copy_(privileged_critic.values(priv_obs.reshape(-1, priv_obs.shape[-1])).view(args.num_steps, args.num_envs))
            next_value = privileged_critic.values(next_priv_obs).reshape(1, -1)
        else:
            next_value = agent.get_value(next_obs).reshape(1, -1)
        if batch.vtrace_fn is not None:
            advantages = returns = None  # V-trace: computed below, once the legal rows can be densified
        elif batch.gae_fn is not None:
            advantages, returns = batch.gae_fn(rewards, values, dones, actions, next_value, next_done)
        else:
            step_discounts = None
            if args.gamma_per_turn:
                step_discounts = per_turn_discounts(actions.long(), args.gamma).to(rewards.dtype)
            advantages, returns = compute_gae(
                rewards, values, dones, next_value, next_done, args.gamma, args.gae_lambda, step_discounts
            )
        if privileged_critic is not None and returns is not None:
            # Value normalisation: move the return statistics to this rollout (outputs preserved) before training.
            privileged_critic.update_return_stats(
                returns if batch.real_rows is None else returns.reshape(-1)[: int(batch.real_rows)])

    # flatten the batch
    b_obs = obs.reshape((-1,) + obs_shape)
    b_logprobs = logprobs.reshape(-1)
    b_actions = actions.reshape((-1,) + action_shape)
    b_advantages = advantages.reshape(-1) if advantages is not None else None
    b_returns = returns.reshape(-1) if returns is not None else None
    b_values = values.reshape(-1)
    b_priv_obs = priv_obs.reshape(-1, priv_obs.shape[-1]) if priv_obs is not None else None
    b_action_masks = None
    b_selected_slots = selected_slots.reshape(-1)
    b_teacher_slots = teacher_slots_buf.reshape(-1) if teacher_slots_buf is not None else None
    critic_warmup_now = rollout_step <= int(args.critic_warmup_steps)
    use_teacher_loss = (not critic_warmup_now and b_teacher_slots is not None and teacher_coef_now > 0.0
                        and bool((b_teacher_slots >= 0).any()))
    use_anchor_loss = anchor_agent is not None and not critic_warmup_now and teacher_coef_now > 0.0
    # Both losses go through teacher_ce: the modes are exclusive (an anchor run has no teacher_mode / labels).
    assert not (use_anchor_loss and use_teacher_loss), "--teacher checkpoint: and a kickstart teacher are exclusive"
    teacher_ce_sum, teacher_ce_n, teacher_argmax_agree, teacher_argmax_n = 0.0, 0, 0, 0
    human_bc = state.human_bc
    human_bc_now = human_bc.coef_at(rollout_step) if human_bc is not None and not critic_warmup_now else 0.0
    human_bc_rng = human_bc.update_rng(it) if human_bc_now > 0.0 else None
    human_bc_sum, human_bc_n = 0.0, 0
    # --opponent-tribe-aux-coef (CHANGELOG 182; tribe_guess.py): the opponent-tribe guess head's cross-entropy to the
    # tribe in the privileged observation. 0 (the default) or no privileged observation: off, nothing changes.
    tribe_aux_coef = float(getattr(args, "opponent_tribe_aux_coef", 0.0) or 0.0)
    tribe_aux = None
    if tribe_aux_coef > 0.0 and b_priv_obs is not None:
        import os

        from py_rl.cleanrl.cleanrl.tribe_guess import TribeGuessAux
        tribe_aux = TribeGuessAux(b_obs, b_priv_obs, max_turns=int(os.environ.get("POLYVISION_MAX_TURNS", "20")),
                                  all_slots=bool(getattr(args, "opponent_tribe_aux_all_slots", False)))
    # --seat-placement-coef (nplayers; seat_placement.py): the seat heads' cross-entropy to each game's final ranking
    # (R["seat_place"], from the ragged rollout's final infos). 0 (the default): off, nothing changes.
    seat_coef = float(getattr(args, "seat_placement_coef", 0.0) or 0.0)
    seat_aux = None
    if seat_coef > 0.0:
        if R.get("seat_place") is None:
            raise RuntimeError("--seat-placement-coef needs the rollout's placement labels (the ragged trainer)")
        from py_rl.cleanrl.cleanrl.seat_placement import SeatPlacementAux
        seat_aux = SeatPlacementAux(R["seat_place"].reshape(-1, R["seat_place"].shape[-1]))
    n_real = int(b_obs.shape[0]) if batch.real_rows is None else int(batch.real_rows)
    if batch.real_rows is not None and batch.minibatch_indices is None:
        raise ValueError("UpdateBatch.real_rows needs minibatch_indices (minibatches of real rows only)")
    csr = batch.legal_csr
    b_legal_global_ids = b_legal_action_valid_mask = b_legal_action_features = None
    if csr is None:
        b_legal_global_ids = R["legal_global_ids"].reshape((-1, int(args.max_legal_actions)))
        b_legal_action_valid_mask = R["legal_action_valid_mask"].reshape((-1, int(args.max_legal_actions)))
        if args.actor_mode == "legal_features":
            b_legal_action_features = R["legal_action_features"].reshape(
                (-1, int(args.max_legal_actions), int(args.legal_action_feature_dim))
            )
    if args.actor_mode == "dense_debug":
        b_action_masks = R["action_masks"].reshape((-1, action_n))
    # --trim-legal-padding: each forward pass sees the slots up to its batch's last valid one.
    b_widths = None
    if args.trim_legal_padding and args.actor_mode in ("legal_only", "legal_features"):
        b_widths = (np.asarray(csr.counts, dtype=np.int64) if csr is not None
                    else legal_widths_per_row(b_legal_action_valid_mask))
        out.append(("charts/update_legal_width_max", float(b_widths.max())))

    if csr is None:
        legal_source = LegalBatch(b_legal_global_ids, b_legal_action_valid_mask, b_legal_action_features, b_widths,
                                  int(args.max_legal_actions))

    def _legal_batch(inds):
        """(ids, valid, features) for sample indices inds (None = the whole batch), trimmed if requested."""
        if csr is None:
            return legal_batch(legal_source, inds, legal_trim)
        rows = np.arange(len(csr.counts)) if inds is None else np.asarray(inds)
        k = int(csr.cap)
        if b_widths is not None:
            k = round_legal_width(b_widths[rows].max(), legal_trim, k)
        ids, valid, feats = csr.padded(rows, k)
        return PaddedLegal(ids, valid, feats if args.actor_mode == "legal_features" else None)

    b_ratio_logprobs = b_logprobs  # the PPO ratio's denominator: the stored (behaviour) logprobs
    if batch.vtrace_fn is not None:
        with torch.no_grad():
            # The learner's current policy and critic on every row, before any step (see UpdateBatch.vtrace_fn).
            parts_lp, parts_v = [], []
            step = max(1, int(args.minibatch_size))
            n_all = int(b_obs.shape[0])
            for lo in range(0, n_all, step):
                ci = np.arange(lo, min(lo + step, n_all))
                c_ids, c_valid, c_feats = _legal_batch(ci)
                _, _, lp, _, v = agent.get_action_and_value(
                    b_obs[lo:lo + len(ci)], legal_global_ids=c_ids, legal_action_valid_mask=c_valid,
                    legal_action_features=c_feats if args.actor_mode == "legal_features" else None,
                    selected_slot=b_selected_slots[lo:lo + len(ci)])
                parts_lp.append(lp.float())
                parts_v.append(v.float().reshape(-1))
            target_logprobs = torch.cat(parts_lp)
            if privileged_critic is None:
                values.copy_(torch.cat(parts_v).view(values.shape).to(values.dtype))
            b_values = values.reshape(-1)
            log_rhos = target_logprobs - b_logprobs
            if n_real < n_all:
                log_rhos[n_real:] = 0.0
            advantages, returns, vt_logs = batch.vtrace_fn(rewards, values, dones, actions, next_value, next_done,
                                                           log_rhos)
            if privileged_critic is not None:
                privileged_critic.update_return_stats(returns.reshape(-1)[:n_real])
            b_advantages = advantages.reshape(-1)
            b_returns = returns.reshape(-1)
            out.extend(vt_logs)
            if batch.vtrace_ratio_target:
                b_ratio_logprobs = target_logprobs
    fr = state.fault
    if fr is not None:  # --fault-recovery: a failed check drops this batch (fault_recovery.BatchDropped)
        from py_rl.cleanrl.cleanrl.fault_recovery import BatchDropped as _Invariant
    else:
        _Invariant = RuntimeError
    if args.actor_mode in ("legal_only", "legal_features"):
        with torch.no_grad():
            if csr is not None:
                # The same two invariants, on the CSR rows (valid slots first, so "valid" is slot < count).
                sl = b_selected_slots.detach().cpu().numpy().astype(np.int64)
                if not bool((sl >= 0).all() and (sl < np.asarray(csr.counts)).all()):
                    raise _Invariant("Pre-update invariant failed: selected_slot points to invalid slot.")
                if not np.array_equal(np.asarray(csr.slot_gid(sl), dtype=np.int64),
                                      b_actions.detach().long().view(-1).cpu().numpy()):
                    raise _Invariant("Pre-update invariant failed: selected_slot does not map to selected_global_id.")
            else:
                slot_valid = b_legal_action_valid_mask.gather(1, b_selected_slots.unsqueeze(1)).squeeze(1)
                if not bool(torch.all(slot_valid)):
                    raise _Invariant("Pre-update invariant failed: selected_slot points to invalid slot.")
                slot_global_ids = b_legal_global_ids.gather(1, b_selected_slots.unsqueeze(1)).squeeze(1)
                if not bool(torch.equal(slot_global_ids.long(), b_actions.long().view(-1))):
                    raise _Invariant("Pre-update invariant failed: selected_slot does not map to selected_global_id.")
            if recompute_mode == "legacy" and fr is not None and not from_recompute:
                recomputed_old_logprob = _legacy_recompute_guarded(
                    fr, behaviour_net, b_obs, _legal_batch, b_selected_slots, b_logprobs, n_real, args,
                    args.actor_mode == "legal_features")
                max_abs_diff = float(torch.max(torch.abs(recomputed_old_logprob[:n_real] - b_logprobs[:n_real])).item())
                out.append(("losses/old_logprob_recompute_max_abs_diff", max_abs_diff))
                if not max_abs_diff <= float(args.old_logprob_recompute_tol):  # (the stored side changed under us)
                    raise _Invariant(f"Pre-update old_logprob invariant failed after recovery: max_abs_diff="
                                     f"{max_abs_diff:.8f}")
            elif recompute_mode == "legacy":
                if csr is None:
                    all_ids, all_valid, all_feats = _legal_batch(None)
                    _, _, recomputed_old_logprob, _, _ = behaviour_net.get_action_and_value(
                        b_obs,
                        legal_global_ids=all_ids,
                        legal_action_valid_mask=all_valid,
                        legal_action_features=all_feats if args.actor_mode == "legal_features" else None,
                        selected_slot=b_selected_slots,
                    )
                else:
                    # CSR rollouts: the whole-batch forward in minibatch-sized chunks, each densified on its own.
                    parts = []
                    step = max(1, int(args.minibatch_size))
                    for lo in range(0, int(b_obs.shape[0]), step):
                        ci = np.arange(lo, min(lo + step, int(b_obs.shape[0])))
                        c_ids, c_valid, c_feats = _legal_batch(ci)
                        _, _, lp, _, _ = behaviour_net.get_action_and_value(
                            b_obs[lo:lo + len(ci)], legal_global_ids=c_ids, legal_action_valid_mask=c_valid,
                            legal_action_features=c_feats, selected_slot=b_selected_slots[lo:lo + len(ci)])
                        parts.append(lp)
                    recomputed_old_logprob = torch.cat(parts)
                max_abs_diff = float(torch.max(torch.abs(recomputed_old_logprob[:n_real] - b_logprobs[:n_real])).item())
                out.append(("losses/old_logprob_recompute_max_abs_diff", max_abs_diff))
                if from_recompute:
                    b_logprobs = _old_logprobs_from_recompute(
                        b_logprobs, recomputed_old_logprob[:n_real], torch.arange(n_real, device=b_logprobs.device),
                        max_abs_diff, max_abs_diff, float(args.old_logprob_recompute_tol), out)
                elif max_abs_diff > float(args.old_logprob_recompute_tol):
                    _dump_logprob_mismatch(recomputed_old_logprob[:n_real], b_logprobs[:n_real], b_obs,
                                           _legal_batch, b_selected_slots, behaviour_net, args)
                    raise RuntimeError(
                        f"Pre-update old_logprob invariant failed: max_abs_diff={max_abs_diff:.8f} "
                        f"> tol={float(args.old_logprob_recompute_tol):.8f}"
                    )
            else:
                if batch.forward_groups is not None:
                    groups, widths = batch.forward_groups
                else:
                    groups, widths = rollout_forward_groups(
                        args.num_steps, args.num_envs, R["legal_width"], batch.env_slices)
                every = int(getattr(args, "recompute_sample_every", 1))
                n_groups = int(groups.max()) + 1
                sampled = sampled_group_ids(n_groups, every, offset=it)
                _recompute = recompute_old_logprobs
                if fr is not None:
                    def _recompute(*a_, **k_):  # --fault-recovery: a raise drops the batch
                        try:
                            return recompute_old_logprobs(*a_, **k_)
                        except (RuntimeError, ValueError, IndexError) as e:
                            raise _Invariant(f"grouped old-logprob recompute raised {e!r}") from e
                recomputed = _recompute(
                    behaviour_net,
                    {"obs": b_obs, "legal_ids": b_legal_global_ids, "legal_valid": b_legal_action_valid_mask,
                     "legal_features": b_legal_action_features if args.actor_mode == "legal_features" else None,
                     "selected_slots": b_selected_slots,
                     "legal_fn": None if csr is None else (
                         lambda rows, k: (lambda p: (p[0], p[1], p[2] if args.actor_mode == "legal_features"
                                                     else None))(csr.padded(np.asarray(rows), k)))},
                    groups, widths, group_ids=sampled)
                rows_t = torch.as_tensor(recomputed_rows(groups, sampled), dtype=torch.long,
                                         device=b_logprobs.device)
                report = check_old_logprobs(b_logprobs[rows_t], recomputed[rows_t.to(recomputed.device)],
                                            float(args.old_logprob_recompute_tol))
                out.append(("losses/old_logprob_recompute_max_abs_diff", report.max_abs_diff))
                out.append(("losses/old_logprob_recompute_max", report.max_abs_diff))
                out.append(("losses/old_logprob_recompute_p999", report.p999_abs_diff))
                if from_recompute:
                    if len(sampled) != n_groups:
                        raise RuntimeError("old_logprob_from_recompute needs every forward group recomputed "
                                           "(--recompute-sample-every 1)")
                    b_logprobs = _old_logprobs_from_recompute(
                        b_logprobs, recomputed[rows_t.to(recomputed.device)], rows_t, report.max_abs_diff,
                        report.p999_abs_diff, float(args.old_logprob_recompute_tol), out)
                elif not report.ok:
                    raise _Invariant("Pre-update old_logprob invariant failed: " + report.message())
    if from_recompute and not (batch.vtrace_fn is not None and batch.vtrace_ratio_target):
        # merge of 144 (old logprobs from the fp32 recompute) and 146 (b_ratio_logprobs): the ratio's denominator is
        # the behaviour logprobs, so it must follow b_logprobs once the recompute replaced them (on every other path
        # b_logprobs was not rebound and this is the same tensor)
        b_ratio_logprobs = b_logprobs

    # Optimizing the policy and value network
    t0_ppo_update = time.perf_counter()
    b_inds = np.arange(args.batch_size)
    if adv_filter is not None:
        # Advantage filtering (Ataraxos): the epochs train on the rows with large |advantage| only; the old-logprob
        # check, the critic values and GAE / V-trace above used every row. q = 0, m = 0 keeps b_inds as it is.
        b_inds, adv_thr, adv_kept = adv_filter_rows(b_advantages.detach().abs().float().cpu().numpy(), n_real,
                                                    adv_filter[0], adv_filter[1], args.minibatch_size)
        out.append(("losses/adv_filter_kept_frac", adv_kept / max(1, n_real)))
        out.append(("losses/adv_filter_rows_frac", len(b_inds) / max(1, n_real)))
        out.append(("losses/adv_filter_threshold", adv_thr))
    clipfracs = []
    pcritic_grad_norms = []
    agent_grad_norms = []  # on device, stacked once after the epochs (no sync per minibatch); CHANGELOG 168
    epochs_completed = 0
    teacher_ce = None
    first_mb_abs_logratio = None
    amp_on = update_autocast_dtype is not None
    for epoch in range(args.update_epochs):
        epochs_completed = epoch + 1
        if batch.minibatch_indices is not None:
            mb_list = batch.minibatch_indices(epoch)
        else:
            np.random.shuffle(b_inds)
            mb_list = [b_inds[start:start + args.minibatch_size]
                       for start in range(0, len(b_inds), args.minibatch_size)]
        for mb_inds in mb_list:
            if state.device_turn is not None:
                state.device_turn.yield_()

            with (torch.autocast(device_type=device.type, dtype=update_autocast_dtype) if amp_on else contextlib.nullcontext()):
                if args.actor_mode == "dense_debug":
                    _, _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                        b_obs[mb_inds],
                        action=b_actions.long()[mb_inds],
                        action_mask=b_action_masks[mb_inds],
                    )
                else:
                    mb_slots = b_selected_slots[mb_inds]
                    mb_legal_ids, mb_legal_valid, mb_legal_features = _legal_batch(mb_inds)
                    if args.actor_mode != "legal_features":
                        mb_legal_features = None
                    slot_global_ids = mb_legal_ids.gather(1, mb_slots.unsqueeze(1)).squeeze(1)
                    if not bool(torch.equal(slot_global_ids.long(), b_actions.long().view(-1)[mb_inds])):
                        raise RuntimeError("Minibatch invariant failed: legal_global_ids_padded[selected_slot] != selected_global_id.")
                    _, _, newlogprob, entropy, newvalue, *mb_dist = agent.get_action_and_value(
                        b_obs[mb_inds],
                        legal_global_ids=mb_legal_ids,
                        legal_action_valid_mask=mb_legal_valid,
                        legal_action_features=mb_legal_features,
                        selected_slot=mb_slots,
                        return_distribution=use_teacher_loss or use_anchor_loss,
                    )
                if privileged_critic is not None and privileged_critic.value_norm:
                    pc_newvalue = privileged_critic.normalized(b_priv_obs[mb_inds])
                elif privileged_critic is not None:
                    pc_newvalue = privileged_critic(b_priv_obs[mb_inds])
            tribe_guess_ce = None
            if tribe_aux is not None:
                # read right after the minibatch forward (the human-BC forward below would overwrite the logits)
                tribe_guess_ce = tribe_aux.loss(getattr(agent, "policy", agent).last_tribe_guess_logits, mb_inds,
                                                record=epoch == 0, slot_logits=getattr(
                                                    getattr(agent, "policy", agent), "last_tribe_guess_slot_logits",
                                                    None) if tribe_aux.all_slots else None)
            seat_ce = None
            if seat_aux is not None:  # read right after the minibatch forward, as the tribe guess
                _pol = getattr(agent, "policy", agent)
                seat_ce = seat_aux.loss(getattr(_pol, "last_seat_win_logits", None),
                                        getattr(_pol, "last_seat_rank_logits", None), mb_inds, record=epoch == 0)
            if amp_on:
                # Losses in float32 (the network ran under autocast).
                newlogprob, entropy, newvalue = newlogprob.float(), entropy.float(), newvalue.float()
                if privileged_critic is not None:
                    pc_newvalue = pc_newvalue.float()
            if args.actor_mode != "dense_debug" and use_anchor_loss:
                # KL(anchor || policy) over the same (possibly trimmed) legal slots, in float32 (anchor_kl.py)
                teacher_ce = anchor_kl(anchor_agent, mb_dist[0], b_obs[mb_inds], mb_legal_ids, mb_legal_valid,
                                       mb_legal_features)
                teacher_ce_sum += float(teacher_ce.item()) * len(mb_inds)
                teacher_ce_n += len(mb_inds)
            if args.actor_mode != "dense_debug" and use_teacher_loss:
                mb_teacher = b_teacher_slots[mb_inds]
                teacher_ce, n_lab = kickstart_cross_entropy(mb_dist[0], mb_teacher)
                if n_lab > 0:
                    teacher_ce_sum += float(teacher_ce.item()) * n_lab
                    teacher_ce_n += n_lab
                    with torch.no_grad():
                        lab = mb_teacher >= 0
                        greedy = mb_dist[0].logits.argmax(dim=-1)
                        teacher_argmax_agree += int((greedy[lab] == mb_teacher[lab]).sum().item())
                        teacher_argmax_n += n_lab
            logratio = newlogprob - b_ratio_logprobs[mb_inds]
            ratio = logratio.exp()
            if first_mb_abs_logratio is None:
                # Before any step this measures only numerical noise (precision, trimming) or, with
                # --async-update, the one-update policy lag.
                first_mb_abs_logratio = float(logratio.detach().abs().mean().item())

            with torch.no_grad():
                # calculate approx_kl http://joschu.net/blog/kl-approx.html
                old_approx_kl = (-logratio).mean()
                approx_kl = ((ratio - 1) - logratio).mean()
                clipfracs += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]

            mb_advantages = b_advantages[mb_inds]
            if args.norm_adv:
                mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

            # Policy loss
            pg_loss1 = -mb_advantages * ratio
            pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
            pg_loss = torch.max(pg_loss1, pg_loss2).mean()

            # Value loss
            if privileged_critic is not None and privileged_critic.value_norm:
                # Standardised targets (PopArt value normalisation); --clip-vloss's range applies in those units.
                newvalue = pc_newvalue.view(-1)
                v_target = privileged_critic.normalize_returns(b_returns[mb_inds])
                v_old = privileged_critic.normalize_returns(b_values[mb_inds])
            else:
                if privileged_critic is not None:
                    newvalue = pc_newvalue
                newvalue = newvalue.view(-1)
                v_target = b_returns[mb_inds]
                v_old = b_values[mb_inds]
            if args.clip_vloss:
                v_loss_unclipped = (newvalue - v_target) ** 2
                v_clipped = v_old + torch.clamp(
                    newvalue - v_old,
                    -args.clip_coef,
                    args.clip_coef,
                )
                v_loss_clipped = (v_clipped - v_target) ** 2
                v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                v_loss = 0.5 * v_loss_max.mean()
            else:
                v_loss = 0.5 * ((newvalue - v_target) ** 2).mean()

            entropy_loss = entropy.mean()
            if critic_warmup_now:
                # Critic warm-up: value loss only, and only the critic head moves (gradients elsewhere dropped,
                # so Adam leaves those parameters exactly as they are).
                loss = v_loss * args.vf_coef
            else:
                loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef
                if teacher_ce is not None:
                    # Kickstarting: cross-entropy to the teacher's legal slot, weighted by the decaying coefficient.
                    loss = loss + teacher_coef_now * teacher_ce
                if tribe_guess_ce is not None:
                    loss = loss + tribe_aux_coef * tribe_guess_ce
                if seat_ce is not None:
                    loss = loss + seat_coef * seat_ce
                if human_bc_now > 0.0:
                    # --human-bc-data: weighted cross-entropy on a separate batch of human moves (human_bc_aux.py),
                    # under the update's autocast (the loss itself is computed in float32).
                    with (torch.autocast(device_type=device.type, dtype=update_autocast_dtype) if amp_on
                          else contextlib.nullcontext()):
                        human_bc_loss = human_bc.loss(agent, rng=human_bc_rng, device=device)
                    loss = loss + human_bc_now * human_bc_loss
                    human_bc_sum += float(human_bc_loss.item())
                    human_bc_n += 1

            optimizer.zero_grad()
            grad_scaler.scale(loss).backward()
            if critic_warmup_now:
                for p in non_critic_params:
                    p.grad = None
            grad_scaler.unscale_(optimizer)
            agent_grad_norms.append(nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm).detach())
            if privileged_critic is not None:
                pcritic_grad_norms.append(float(nn.utils.clip_grad_norm_(privileged_critic.parameters(), args.max_grad_norm)))
            grad_scaler.step(optimizer)
            grad_scaler.update()

        if args.target_kl is not None and approx_kl > args.target_kl:
            break
    profiler.add("trainer/ppo_update", time.perf_counter() - t0_ppo_update)

    # Observation statistics change only here, after the update, so each rollout and its PPO
    # update (including the old-logprob recompute check) see one fixed normalisation.
    if args.norm_obs:
        agent.obs_normalizer.update(b_obs[:n_real])
        if privileged_critic is not None:
            privileged_critic.update_normalizer(b_priv_obs[:n_real])

    y_pred, y_true = b_values[:n_real].cpu().numpy(), b_returns[:n_real].cpu().numpy()
    var_y = np.var(y_true)
    explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

    # TRY NOT TO MODIFY: record rewards for plotting purposes
    out.append(("charts/learning_rate", optimizer.param_groups[0]["lr"]))
    if int(args.critic_warmup_steps) > 0:
        out.append(("charts/critic_warmup", float(critic_warmup_now)))
    if privileged_critic is not None and privileged_critic.value_norm:
        # Trained in standardised units; logged in return units so the curve stays comparable with older runs.
        out.append(("privileged_critic/value_loss_normalized", v_loss.item()))
        out.append(("losses/value_loss", v_loss.item() * float(privileged_critic.return_std()) ** 2))
    else:
        out.append(("losses/value_loss", v_loss.item()))
    out.append(("losses/policy_loss", pg_loss.item()))
    out.append(("losses/entropy", entropy_loss.item()))
    if tribe_aux is not None:
        out.extend(tribe_aux.scalars())
    if seat_aux is not None:
        out.extend(seat_aux.scalars())
    out.append(("losses/old_approx_kl", old_approx_kl.item()))
    out.append(("losses/approx_kl", approx_kl.item()))
    out.append(("losses/clipfrac", np.mean(clipfracs)))
    out.append(("losses/explained_variance", explained_var))
    out.append(("losses/first_minibatch_abs_logratio", first_mb_abs_logratio))
    if agent_grad_norms:  # pre-clip global norm of the agent's gradients, mean over the update's minibatches
        norms = torch.stack(agent_grad_norms).float()  # GradScaler-skipped (non-finite) minibatches left out
        finite = torch.isfinite(norms)
        if bool(finite.any()):
            out.append(("losses/agent_grad_norm", float(norms[finite].mean().item())))
    # A collapsed critic shows up as value_std ~ 0 (explained_variance then sits at exactly 0).
    out.append(("losses/value_mean", float(np.mean(y_pred))))
    out.append(("losses/value_std", float(np.std(y_pred))))
    out.append(("losses/return_std", float(np.std(y_true))))
    if privileged_critic is not None:
        # Critic health (CHANGELOG 080): feature spread, tanh saturation, grad norm, return statistics.
        pc_diag = privileged_critic.diagnostics(b_priv_obs[: min(4096, n_real)])
        for k, v in pc_diag.items():
            out.append((f"privileged_critic/{k}", v))
        if pcritic_grad_norms:
            out.append(("privileged_critic/grad_norm", float(np.mean(pcritic_grad_norms))))
        if privileged_critic.value_norm:
            out.append(("privileged_critic/return_mean", float(privileged_critic.return_mean)))
            out.append(("privileged_critic/return_scale", float(privileged_critic.return_std())))
        # Flat-critic guard: predictions with no spread while the returns have some.
        pc_value_std, pc_return_std = float(np.std(y_pred)), float(np.std(y_true))
        if privileged_critic_guard.observe(pc_value_std, pc_return_std):
            msg = (f"[PRIVILEGED_CRITIC] FLAT CRITIC at step {rollout_step}: value_std={pc_value_std:.3g} "
                   f"return_std={pc_return_std:.3g} for {privileged_critic_guard.patience} updates "
                   f"(tanh saturation {pc_diag['tanh1_sat_frac']:.2f}/{pc_diag['tanh2_sat_frac']:.2f})")
            if (args.privileged_critic_flat_action == "stop"
                    or state.privileged_critic_reinits >= int(args.privileged_critic_max_reinits)):
                if wandb_run is not None:
                    try:
                        wandb_run.alert(title="Privileged critic collapsed", text=msg)
                    except Exception as e:  # alerts are best-effort; the stop below is what matters
                        print(f"warning: W&B alert failed: {e}")
                raise SystemExit(msg + "; stopping (--privileged-critic-flat-action / max reinits)")
            state.privileged_critic_reinits += 1
            from py_rl.cleanrl.cleanrl.privileged_critic import reinitialize_critic

            with state.torch_rng_lock if state.torch_rng_lock is not None else contextlib.nullcontext():
                reinitialize_critic(privileged_critic, optimizer)
            print(msg + f"; reinitialising the critic ({state.privileged_critic_reinits}/{int(args.privileged_critic_max_reinits)})",
                  flush=True)
        print(f"[PRIVILEGED_CRITIC] step={rollout_step} value_std={pc_value_std:.3g} return_std={pc_return_std:.3g} "
              + " ".join(f"{k}={v:.3g}" for k, v in pc_diag.items() if k != "value_std"), flush=True)
        out.append(("privileged_critic/flat_updates", privileged_critic_guard.flat_updates))
        out.append(("privileged_critic/reinits", state.privileged_critic_reinits))
    out.append(("losses/epochs_completed", epochs_completed))
    if learner_stream is not None:
        learner_stream.synchronize()
    profiler.add("trainer/update_total", time.perf_counter() - t0_update)
    out.append(("perf/update_s", time.perf_counter() - t0_update))
    if use_anchor_loss and teacher_ce_n > 0:  # logged with the update's scalars (also under --async-update)
        out.append(("losses/anchor_kl", teacher_ce_sum / teacher_ce_n))
    if human_bc is not None:  # (also under --async-update: the main thread logs these with the update's scalars)
        out.append(("charts/human_bc_coef", human_bc_now))
        if human_bc_n > 0:
            out.append(("losses/human_bc", human_bc_sum / human_bc_n))
    teacher_stats = (teacher_ce_sum, teacher_ce_n, teacher_argmax_agree, teacher_argmax_n)
    return UpdateStats(out, teacher_stats)
