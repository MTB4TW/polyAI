"""Exact-input memo for a frozen snapshot's policy forward (POLYVISION_FAST_POLICY, default on).

The turn search asks B0 for the same single-state decision many times: the K candidates of a world start from the
same position, and replays and the two-ply follow-up revisit earlier states. Measured on f3 (seed 30002 seat 1,
5 turns), 69% of `SnapshotOpponent.act` calls had inputs byte-identical to an earlier call.

`install(snapshot)` wraps the snapshot's `agent.get_action_distribution`. A call with one state (batch 1), under
`torch.inference_mode()` and without `action_mask`, is keyed by a 256-bit BLAKE2b digest of the four input tensors
(dtype, shape, bytes). When the key was seen, the wrapper returns that earlier call's Categorical object. The
Categorical holds the network's own output for those exact inputs, so this is bit-exact: logits, probs, argmax
and sampled slots are identical. Sampling still draws from the caller's generator, exactly as before.

Not cached: batches of more than one state (`act_batch`; rows are not independent of the batch size bit for bit),
calls outside inference mode (training), and calls with `action_mask`. The memo assumes frozen weights: install
it only on a snapshot that is never trained or reloaded (load_snapshot's snapshots for evaluation and search).
POLYVISION_FAST_POLICY=0 (read on every call) runs the network every time, as the code did before.
POLYVISION_FAST_POLICY_VERIFY=1 (a check, slower than no memo) also reruns the network on every hit and raises if
its logits differ from the remembered ones in any bit (STATS["verified"] counts the checks).
"""

from __future__ import annotations

import hashlib
import os
from collections import OrderedDict

FAST_POLICY_ENV_VAR = "POLYVISION_FAST_POLICY"
VERIFY_ENV_VAR = "POLYVISION_FAST_POLICY_VERIFY"
DEFAULT_CAPACITY = 4096

STATS = {"calls": 0, "hits": 0, "bypassed": 0, "verified": 0}


def fast_policy_on(environ=None) -> bool:
    environ = os.environ if environ is None else environ
    return str(environ.get(FAST_POLICY_ENV_VAR, "1")).strip().lower() not in ("0", "false", "off", "no")


def _digest(tensors) -> bytes:
    m = hashlib.blake2b(digest_size=32)
    for t in tensors:
        a = t.detach().contiguous().numpy()
        m.update(f"{a.dtype.str}{a.shape};".encode())
        m.update(memoryview(a).cast("B"))
    return m.digest()


class MemoDistribution:
    """Callable that stands in for agent.get_action_distribution (see the module docstring)."""

    def __init__(self, fn, capacity: int = DEFAULT_CAPACITY):
        import torch

        self.fn = fn
        self.capacity = int(capacity)
        self.cache: OrderedDict = OrderedDict()
        self._torch = torch

    def __call__(self, x, action_mask=None, legal_global_ids=None, legal_action_valid_mask=None,
                 legal_action_features=None):
        def run():
            return self.fn(x, action_mask=action_mask, legal_global_ids=legal_global_ids,
                           legal_action_valid_mask=legal_action_valid_mask,
                           legal_action_features=legal_action_features)

        torch = self._torch
        inputs = (x, legal_global_ids, legal_action_valid_mask, legal_action_features)
        if (not fast_policy_on() or action_mask is not None or any(t is None for t in inputs)
                or not all(isinstance(t, torch.Tensor) and t.device.type == "cpu" for t in inputs)
                or x.ndim != 2 or x.shape[0] != 1 or not torch.is_inference_mode_enabled()):
            STATS["bypassed"] += 1
            return run()
        STATS["calls"] += 1
        from pol_env.Tribes.py.polybots_trim_policy import trim_on

        key = (trim_on(), _digest(inputs))  # trimmed and untrimmed outputs never share an entry
        hit = self.cache.get(key)
        if hit is not None:
            STATS["hits"] += 1
            self.cache.move_to_end(key)
            if str(os.environ.get(VERIFY_ENV_VAR, "")).strip().lower() in ("1", "true", "on", "yes"):
                fresh = run()
                if not (fresh.logits.dtype == hit.logits.dtype and fresh.logits.shape == hit.logits.shape
                        and torch.equal(fresh.logits, hit.logits)):
                    raise RuntimeError("polybots_fast_policy: a memo hit differs from a fresh forward")
                STATS["verified"] += 1
            return hit
        dist = run()
        self.cache[key] = dist
        if len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
        return dist


def install(snapshot, capacity: int = DEFAULT_CAPACITY):
    """Wrap `snapshot.agent.get_action_distribution` with the memo (once), over polybots_trim_policy's
    approximate valid-slot head, which stays off unless POLYVISION_POLICY_TRIM=1. Returns the snapshot."""
    from pol_env.Tribes.py import polybots_trim_policy

    agent = snapshot.agent
    current = getattr(agent, "get_action_distribution")
    if not isinstance(current, MemoDistribution):
        trim = polybots_trim_policy.TrimDistribution(agent, current)
        agent.get_action_distribution = MemoDistribution(trim, capacity)
    return snapshot


def stats() -> dict:
    out = dict(STATS)
    out["hit_rate"] = round(out["hits"] / out["calls"], 4) if out["calls"] else None
    out["on"] = fast_policy_on()
    return out
