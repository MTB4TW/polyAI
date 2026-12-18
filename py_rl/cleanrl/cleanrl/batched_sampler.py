"""Learner action sampling for the ragged scheduler (batched-pipeline plan, M3).

ppo.py samples with `Categorical.sample()`, which draws from torch's global generator, so the action a slot gets
depends on how many rows were sampled before it in the same forward and in earlier ones. The ragged scheduler
serves a different set of slots every tick, so that stream cannot be shared with lockstep. Instead each row's
action is a Gumbel-max draw keyed by (slot, episode, decision) from a `CounterRng` (pol_env/Tribes/py/batched/
rng.py): the action depends only on the row's own logits and key. `policy_act` runs ppo.py's own
`get_action_and_value` (one forward, the selected slot fixed at 0 so nothing draws from torch's generator), picks
the slot by Gumbel-max on the distribution's logits, and returns the logprob of that slot from the same
distribution object (`Categorical.log_prob`, as ppo.py's rollout stores it).

`per_row=True` runs one forward per row (batch 1, legal tensors cut to the row's own count rounded up to 32): logits
then do not depend on the batch composition or the group's legal width either, so
lockstep and ragged produce bitwise identical rows (gate T3). The production path uses one forward per tick.
The lockstep trainer keeps the torch.distributions path (ppo.py) unchanged.
"""
from __future__ import annotations

from typing import NamedTuple, Optional

import numpy as np
import torch


class ActOut(NamedTuple):
    gid: torch.Tensor        # int64 [L] selected global action id
    slot: torch.Tensor       # int64 [L] selected legal slot
    logprob: torch.Tensor    # float32 [L]
    value: torch.Tensor      # float32 [L] (the policy's own critic head)


class GumbelSampler:
    def __init__(self, counter_rng, purpose: str = "learner_sample"):
        self.rng = counter_rng
        self.purpose = purpose

    def __call__(self, logits, valid, slot, episode, decision) -> np.ndarray:
        return self.rng.gumbel_argmax(logits, (np.asarray(slot), np.asarray(episode), np.asarray(decision)),
                                      valid=valid, purpose=self.purpose)


def _forward(agent, obs, ids, valid, feats):
    n = int(obs.shape[0])
    out = agent.get_action_and_value(obs, legal_global_ids=ids, legal_action_valid_mask=valid,
                                     legal_action_features=feats,
                                     selected_slot=torch.zeros(n, dtype=torch.long, device=obs.device),
                                     return_distribution=True)
    return out[5], out[4]


def policy_act(agent, obs: torch.Tensor, ids: torch.Tensor, valid: torch.Tensor, feats: Optional[torch.Tensor],
               sampler: GumbelSampler, slot, episode, decision, per_row: bool = False) -> ActOut:
    """One learner decision for L rows. obs [L, D], ids/valid [L, K], feats [L, K, F] or None (device tensors);
    slot/episode/decision: int arrays [L] (the sampler's keys)."""
    with torch.no_grad():
        if per_row:
            # each row at its own width (its legal count rounded up to 32), so nothing depends on the group
            K = int(ids.shape[1])
            cnt = valid.sum(dim=1).cpu().numpy()
            ws = [min(K, ((max(1, int(c)) + 31) // 32) * 32) for c in cnt]
            parts = [_forward(agent, obs[i:i + 1], ids[i:i + 1, :w], valid[i:i + 1, :w],
                              None if feats is None else feats[i:i + 1, :w]) for i, w in enumerate(ws)]
            logits = torch.full((int(obs.shape[0]), K), -1e8, dtype=torch.float32, device=obs.device)
            for i, (p, w) in enumerate(zip(parts, ws)):
                logits[i, :w] = p[0].logits[0]
            sel = sampler(logits, valid, slot, episode, decision)
            sel_t = torch.as_tensor(sel, dtype=torch.long, device=obs.device)
            logp = torch.cat([p[0].log_prob(sel_t[i:i + 1]) for i, p in enumerate(parts)])
            value = torch.cat([p[1].reshape(-1) for p in parts])
        else:
            dist, value = _forward(agent, obs, ids, valid, feats)
            sel = sampler(dist.logits, valid, slot, episode, decision)
            sel_t = torch.as_tensor(sel, dtype=torch.long, device=obs.device)
            logp = dist.log_prob(sel_t)
            value = value.reshape(-1)
        if not bool(valid.gather(1, sel_t.unsqueeze(1)).all()):
            raise RuntimeError("Illegal selected_slot sampled (invalid/padded slot)")
        gid = ids.long().gather(1, sel_t.unsqueeze(1)).squeeze(1)
    return ActOut(gid, sel_t, logp, value)


def release_fair(turn) -> None:
    """DeviceTurn.release, then, if another thread is queued for the device (the learner, back from offering it
    between minibatches or about to start its update), wait until it has taken it. Back-to-back rollout forwards
    would otherwise re-take the device before the woken learner runs and starve it for a whole collect; with this
    the two alternate, each forward waiting at most one learner minibatch (CHANGELOG 156)."""
    gen = turn._gen  # stable while this thread holds the device
    turn.release()
    with turn._cv:
        while turn._gen == gen and turn._waiters > 0:
            turn._cv.wait()


class TorchRowPolicy:
    """The scheduler-side policy (RaggedScheduler / lockstep_rows protocol): numpy rows in, numpy (selected slot,
    gid, logprob, value) out. `agent` is ppo.py's agent (or ObsNormalizedAgent); legal features are passed only
    when `features` (actor_mode legal_features)."""

    def __init__(self, agent, device, sampler: GumbelSampler, features: bool = True, per_row: bool = False,
                 no_tf32: bool = False, bucket_rows: bool = False, pin_memory: bool = False,
                 autocast: Optional[str] = None):
        self.agent, self.device, self.sampler = agent, torch.device(device), sampler
        self.features, self.per_row, self.no_tf32 = bool(features), bool(per_row), bool(no_tf32)
        # pin_memory (--rollout-pin-memory): the inputs are copied into reused page-locked host buffers and uploaded
        # with non_blocking copies (bitwise the same inputs; pinning itself needs CUDA, elsewhere the buffers are
        # plain). autocast "bf16" (--rollout-autocast): the forward runs under torch.autocast(bfloat16); NOT exact
        # (the learner recomputes the stored logprobs in fp32 and reports the difference). Both off by default.
        self.pin_memory = bool(pin_memory)
        self._staging = {}
        if autocast not in (None, "off", "bf16"):
            raise ValueError(f"autocast {autocast!r}: None, 'off' or 'bf16'")
        self.autocast = autocast if autocast == "bf16" else None
        # bucket_rows: pad each forward to the next power of two rows (copies of the last row, dropped after), so a
        # GPU/MPS backend sees a handful of batch shapes instead of one per group size (MPS compiles per shape).
        # Rows are independent in the network, so the real rows' outputs only change by batch-size effects.
        self.bucket_rows = bool(bucket_rows) and not self.per_row
        # device_turn (ppo_update.DeviceTurn; ppo_ragged --async-update on MPS): each call takes the device for its
        # uploads, forward and output copies, so it never queues work while the learner thread runs on the device
        # (CHANGELOG 156). None (default): no locking, as before.
        self.device_turn = None
        # fault (fault_recovery.FaultRecovery; --fault-recovery, CHANGELOG 195): a forward that raises or returns
        # non-finite log-probabilities / values is redone once on the device from the host inputs, then on a CPU copy
        # of the agent. None (default): unchanged.
        self.fault = None

    def __call__(self, obs, legal, keys):
        turn = self.device_turn
        if turn is None or turn.held():  # (a bucketed call re-enters here while holding it)
            return self._act(obs, legal, keys)
        turn.acquire()
        try:
            return self._act(obs, legal, keys)
        finally:
            release_fair(turn)

    def _act(self, obs, legal, keys):
        ids, valid, feats = legal
        L = int(np.asarray(obs).shape[0])
        if self.bucket_rows and L > 1:
            P = 1 << (L - 1).bit_length()
            if P > L:
                rep = np.concatenate([np.arange(L), np.full(P - L, L - 1)])
                obs, ids, valid = np.asarray(obs)[rep], np.asarray(ids)[rep], np.asarray(valid)[rep]
                feats = None if feats is None else np.asarray(feats)[rep]
                keys = tuple(np.asarray(k)[rep] for k in keys)
                out = self.__class__.__call__(self._unbucketed(), obs, (ids, valid, feats), keys)
                return tuple(np.asarray(x)[:L] for x in out)
        if self.fault is not None:
            return self._act_guarded(obs, ids, valid, feats, keys)
        return self._upload_and_run(self.agent, self.device, obs, ids, valid, feats, keys)

    def _act_guarded(self, obs, ids, valid, feats, keys):
        """--fault-recovery: _upload_and_run, checked; retried on the device, then on the CPU."""
        from py_rl.cleanrl.cleanrl.fault_recovery import FAULT_ERRORS, cpu_clone

        err = None
        for k in range(2):
            try:
                out = self._upload_and_run(self.agent, self.device, obs, ids, valid, feats, keys)
                bad = _act_outputs_bad(out, ids, valid)
                if bad is None:
                    if k:
                        self.fault.bump("inference_retry")
                    return out
                err = bad
            except FAULT_ERRORS as e:
                err = repr(e)
            print(f"[FAULT] rollout forward failed on {self.device} (attempt {k + 1}): {err}", flush=True)
        if self.device.type == "cpu":
            raise RuntimeError(f"rollout forward failed twice on the CPU: {err}")
        out = self._upload_and_run(cpu_clone(self.agent), torch.device("cpu"), obs, ids, valid, feats, keys,
                                   pin=False)
        bad = _act_outputs_bad(out, ids, valid)
        if bad is not None:
            raise RuntimeError(f"rollout forward failed on the device twice and on the CPU: {bad}")
        self.fault.bump("inference_retry")
        self.fault.bump("inference_cpu")
        print("[FAULT] rollout forward redone on the CPU", flush=True)
        return out

    def _upload_and_run(self, agent, dev, obs, ids, valid, feats, keys, pin=None):
        from py_rl.cleanrl.cleanrl.precision import no_tf32 as _no_tf32

        if self.pin_memory if pin is None else pin:
            o = self._stage("obs", np.asarray(obs, dtype=np.float32)).to(dev, non_blocking=True)
            i = self._stage("ids", np.asarray(ids, dtype=np.int64)).to(dev, non_blocking=True)
            v = self._stage("valid", np.asarray(valid, dtype=bool)).to(dev, non_blocking=True)
            f = (self._stage("feats", np.asarray(feats)).to(dev, non_blocking=True)
                 if (self.features and feats is not None) else None)
        else:
            o = torch.as_tensor(np.asarray(obs, dtype=np.float32)).to(dev)
            i = torch.as_tensor(ids, dtype=torch.long).to(dev)
            v = torch.as_tensor(valid, dtype=torch.bool).to(dev)
            f = torch.as_tensor(feats).to(dev) if (self.features and feats is not None) else None
        if self.autocast is not None:
            with _no_tf32(self.no_tf32), torch.autocast(device_type=dev.type, dtype=torch.bfloat16):
                out = policy_act(agent, o, i, v, f, self.sampler, *keys, per_row=self.per_row)
        else:
            with _no_tf32(self.no_tf32):
                out = policy_act(agent, o, i, v, f, self.sampler, *keys, per_row=self.per_row)
        return (out.slot.cpu().numpy(), out.gid.cpu().numpy(), out.logprob.float().cpu().numpy(),
                out.value.float().cpu().numpy())


def _act_outputs_bad(out, ids=None, valid=None):
    """(slot, gid, logprob, value) numpy outputs: None if plausible, else what is wrong. With the host legal rows
    (ids, valid: [rows, K]), the chosen slot must be a valid one and map to the returned global id, so a glitched
    forward can never send an illegal action to the games."""
    slot, gid, logp, value = out
    if not np.isfinite(logp).all():
        return "non-finite log-probability"
    if (logp > 1e-3).any():
        return f"log-probability above 0 ({float(logp.max()):.4g})"
    if not np.isfinite(value).all():
        return "non-finite value"
    slot = np.asarray(slot).astype(np.int64).reshape(-1)
    if (slot < 0).any():
        return "negative slot"
    if ids is not None and valid is not None:
        ids_a, valid_a = np.asarray(ids), np.asarray(valid)
        if ids_a.ndim == 2 and valid_a.shape == ids_a.shape and ids_a.shape[0] == slot.shape[0]:
            if (slot >= ids_a.shape[1]).any():
                return "slot past the legal width"
            r = np.arange(slot.shape[0])
            if not bool(valid_a[r, slot].astype(bool).all()):
                return "slot points to an invalid legal slot"
            if not np.array_equal(ids_a[r, slot].astype(np.int64), np.asarray(gid).astype(np.int64).reshape(-1)):
                return "slot does not map to the returned global id"
    return None


def _stage(self, name: str, arr: np.ndarray) -> torch.Tensor:
    """--rollout-pin-memory: `arr` copied into a reused host buffer (page-locked when CUDA is available), returned as
    a view of arr's shape. The previous forward's uploads are finished when this runs: each forward ends with
    synchronous device-to-host copies of its outputs on the same stream."""
    t = torch.from_numpy(np.ascontiguousarray(arr))
    n = t.numel()
    buf = self._staging.get(name)
    if buf is None or buf.dtype != t.dtype or buf.numel() < n:
        cap = max(n, 2 * (buf.numel() if buf is not None and buf.dtype == t.dtype else 0), 1)
        buf = torch.empty(cap, dtype=t.dtype)
        if torch.cuda.is_available():
            buf = buf.pin_memory()
        self._staging[name] = buf
    view = buf[:n].view(t.shape)
    view.copy_(t)
    return view


TorchRowPolicy._stage = _stage


def _unbucketed_policy(p: TorchRowPolicy) -> TorchRowPolicy:
    q = TorchRowPolicy.__new__(TorchRowPolicy)
    q.__dict__.update(p.__dict__)
    q.bucket_rows = False
    return q


TorchRowPolicy._unbucketed = lambda self: _unbucketed_policy(self)
