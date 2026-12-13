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


class TorchRowPolicy:
    """The scheduler-side policy (RaggedScheduler / lockstep_rows protocol): numpy rows in, numpy (selected slot,
    gid, logprob, value) out. `agent` is ppo.py's agent (or ObsNormalizedAgent); legal features are passed only
    when `features` (actor_mode legal_features)."""

    def __init__(self, agent, device, sampler: GumbelSampler, features: bool = True, per_row: bool = False,
                 no_tf32: bool = False, bucket_rows: bool = False):
        self.agent, self.device, self.sampler = agent, torch.device(device), sampler
        self.features, self.per_row, self.no_tf32 = bool(features), bool(per_row), bool(no_tf32)
        # bucket_rows: pad each forward to the next power of two rows (copies of the last row, dropped after), so a
        # GPU/MPS backend sees a handful of batch shapes instead of one per group size (MPS compiles per shape).
        # Rows are independent in the network, so the real rows' outputs only change by batch-size effects.
        self.bucket_rows = bool(bucket_rows) and not self.per_row

    def __call__(self, obs, legal, keys):
        from py_rl.cleanrl.cleanrl.precision import no_tf32 as _no_tf32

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
        dev = self.device
        o = torch.as_tensor(np.asarray(obs, dtype=np.float32)).to(dev)
        i = torch.as_tensor(ids, dtype=torch.long).to(dev)
        v = torch.as_tensor(valid, dtype=torch.bool).to(dev)
        f = torch.as_tensor(feats).to(dev) if (self.features and feats is not None) else None
        with _no_tf32(self.no_tf32):
            out = policy_act(self.agent, o, i, v, f, self.sampler, *keys, per_row=self.per_row)
        return (out.slot.cpu().numpy(), out.gid.cpu().numpy(), out.logprob.float().cpu().numpy(),
                out.value.float().cpu().numpy())


def _unbucketed_policy(p: TorchRowPolicy) -> TorchRowPolicy:
    q = TorchRowPolicy.__new__(TorchRowPolicy)
    q.__dict__.update(p.__dict__)
    q.bucket_rows = False
    return q


TorchRowPolicy._unbucketed = lambda self: _unbucketed_policy(self)
