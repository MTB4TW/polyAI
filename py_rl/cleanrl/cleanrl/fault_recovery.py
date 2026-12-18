"""--fault-recovery (CHANGELOG 195): survive transient GPU faults in a long ragged run instead of crashing, and never
let a corrupted update reach the weights or a checkpoint.

Why: this Mac's AMD Radeon Pro 5500M silently drops Metal work under MPS (docs/tribes-maps/REPORT.md A4). Stale
device buffers then read as wrong old log-probabilities, garbage action-type ids or NaN logits, transiently, in the
live process; the same inputs replay correctly offline. Off by default: nothing here runs without the flag.

What the flag does (ppo_update.run_ppo_update, batched_sampler.TorchRowPolicy, ppo_ragged.save):
- Old-logprob check failure (legacy recompute): the failing chunks are recomputed on a CPU copy of the behaviour net.
  CPU agrees with the stored log-probabilities -> the GPU recompute glitched: it is retried once on the device and the
  update goes ahead if the retry passes (fault/recompute_retry), else the batch is dropped. CPU disagrees -> the
  rollout data is corrupt: the batch is dropped (fault/batch_dropped). The grouped recompute and the pre-update
  slot invariants drop the batch on failure (no CPU check).
- Any RuntimeError / ValueError inside the update, non-finite losses, or non-finite parameters / Adam state after the
  optimizer steps: the agent, the privileged critic and the optimizer are restored from an in-memory last-good copy
  (on the CPU, refreshed after every good update; fault/param_restore) and the update is skipped.
- After `max_dropped` consecutive dropped batches the run stops (FaultAbort), so an auto-resume wrapper
  (tools/batched/resume_loop.py) restarts it in a fresh process from the newest finite checkpoint.
- Rollout forwards that raise or return non-finite log-probabilities / values are redone once on the device from the
  host inputs, then on a CPU copy of the acting net (fault/inference_retry, fault/inference_cpu).
- A checkpoint with non-finite parameters is never written (fault/checkpoint_refused).
"""
from __future__ import annotations

import copy
import math
import threading

import torch

COUNTERS = ("recompute_retry", "batch_dropped", "param_restore", "inference_retry", "inference_cpu",
            "checkpoint_refused")
LOSS_KEYS = ("losses/approx_kl", "losses/policy_loss", "losses/value_loss")


class BatchDropped(RuntimeError):
    """Raised inside the update (fault recovery on) when its batch must not be trained on."""


class FaultAbort(Exception):
    """Too many consecutive dropped batches: stop the run (not a RuntimeError, so nothing recovers from it)."""


def tensors_finite(tensors) -> bool:
    """True when every floating-point tensor is finite (one device sync)."""
    ts = [t.detach() for t in tensors if torch.is_tensor(t) and t.is_floating_point() and t.numel() > 0]
    if not ts:
        return True
    return bool(torch.stack([torch.isfinite(t).all() for t in ts]).all().item())


def optimizer_tensors(optimizer):
    for st in optimizer.state.values():
        for v in st.values():
            if torch.is_tensor(v):
                yield v


def cpu_clone(module):
    """A CPU copy of `module` (parameters and buffers copied straight to the host, no device-side clone)."""
    memo = {}
    for p in module.parameters():
        memo[id(p)] = torch.nn.Parameter(p.detach().to("cpu", copy=True), requires_grad=p.requires_grad)
    for b in module.buffers():
        memo[id(b)] = b.detach().to("cpu", copy=True)
    clone = copy.deepcopy(module, memo)
    clone.to("cpu")
    clone.train(module.training)
    return clone


def _cpu_state(sd: dict) -> dict:
    return {k: (v.detach().to("cpu", copy=True) if torch.is_tensor(v) else copy.deepcopy(v)) for k, v in sd.items()}


def _cpu_optimizer_state(osd: dict) -> dict:
    return {"state": {k: _cpu_state(s) for k, s in osd["state"].items()},
            "param_groups": copy.deepcopy(osd["param_groups"])}


class FaultRecovery:
    """Counters, the last-good copy and the consecutive-drop limit, shared by the learner and the rollout."""

    def __init__(self, max_dropped: int = 5):
        if int(max_dropped) < 1:
            raise ValueError(f"--fault-max-dropped-batches must be >= 1, got {max_dropped}")
        self.max_dropped = int(max_dropped)
        self._lock = threading.Lock()
        self.counts = {k: 0 for k in COUNTERS}
        self.consecutive_dropped = 0
        self._good = None

    # ---- counters
    def bump(self, key: str, n: int = 1) -> None:
        with self._lock:
            self.counts[key] += int(n)

    def logs(self) -> list:
        with self._lock:
            out = [(f"fault/{k}", float(v)) for k, v in self.counts.items()]
            out.append(("fault/consecutive_dropped", float(self.consecutive_dropped)))
        return out

    def summary(self) -> str:
        c = self.counts
        return (f" faults=retry:{c['recompute_retry']},drop:{c['batch_dropped']},restore:{c['param_restore']},"
                f"infer:{c['inference_retry']}")

    # ---- last-good copy
    @staticmethod
    def _modules(state):
        mods = [("agent", state.agent)]
        if getattr(state, "privileged_critic", None) is not None:
            mods.append(("critic", state.privileged_critic))
        return mods

    def has_good(self) -> bool:
        return self._good is not None

    def remember(self, state) -> None:
        good = {name: _cpu_state(m.state_dict()) for name, m in self._modules(state)}
        good["optimizer"] = _cpu_optimizer_state(state.optimizer.state_dict())
        self._good = good

    def restore(self, state) -> None:
        if self._good is None:
            raise FaultAbort("fault recovery: no last-good copy to restore")
        for name, m in self._modules(state):
            m.load_state_dict(self._good[name])
        lrs = [g["lr"] for g in state.optimizer.param_groups]  # the schedule's current rate, not the saved one
        state.optimizer.load_state_dict(copy.deepcopy(self._good["optimizer"]))
        for g, lr in zip(state.optimizer.param_groups, lrs):
            g["lr"] = lr

    def state_finite(self, state) -> bool:
        ts = [p for _, m in self._modules(state) for p in m.parameters()]
        ts += [b for _, m in self._modules(state) for b in m.buffers()]
        ts += list(optimizer_tensors(state.optimizer))
        return tensors_finite(ts)

    # ---- outcomes
    def good_update(self) -> None:
        with self._lock:
            self.consecutive_dropped = 0

    def drop(self, reason: str) -> None:
        with self._lock:
            self.counts["batch_dropped"] += 1
            self.consecutive_dropped += 1
            k = self.consecutive_dropped
        print(f"[FAULT] batch dropped ({k}/{self.max_dropped} in a row): {reason}", flush=True)
        if k >= self.max_dropped:
            raise FaultAbort(f"fault recovery: {k} consecutive batches dropped (last: {reason}); stopping so the "
                             "run restarts in a fresh process from its newest checkpoint")


def logs_finite(logs) -> list:
    """The loss keys among `logs` (name, value) that are not finite."""
    d = dict(logs)
    return [k for k in LOSS_KEYS if k in d and not math.isfinite(float(d[k]))]
