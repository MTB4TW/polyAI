"""Decoupled actor-learner schedule for the ragged trainer (ppo_ragged.py --async-update with --rollout-queue Q and
--actor-param-refresh-updates K). Pure bookkeeping, no I/O; ppo_ragged.py drives it.

Parameter versions are iteration numbers: version v is the agent's parameters right after the update of rollout v
(version `start` is the initial or resumed parameters). Updates run strictly in rollout order on one learner thread.

- Rollout `it` is collected with version acting_version(it): the newest multiple of K (counted from `start`) among
  the versions certainly finished when its collect starts, start .. it-1-Q. With Q = K = 1 that is it-2 (one update
  behind: today's --async-update, policy lag 1).
- Before collecting rollout it+1 the main thread waits for update it+1-1-Q = it-Q (wait_through(it, Q)); the updates
  it-Q+1 .. it may still be queued or running, so the collector waits only when the learner is more than Q updates
  behind.
- The update of rollout it starts from version it-1, so its policy lag is (it-1) - acting_version(it), at most
  Q + K - 1.

Both depend only on (it, start, Q, K), never on timing, so the threaded run and the serial reference
(POLYVISION_RAGGED_ASYNC_SERIAL=1) see the same versions. --actor-param-refresh-seconds is the timing-dependent
alternative (newest finished update at each rollout boundary once T seconds have passed) and is not reproducible.
"""
from __future__ import annotations

import copy
import hashlib
import threading


def acting_version(it: int, start: int, queue: int, refresh: int) -> int:
    """The parameter version that collects rollout `it` (iterations count from start + 1)."""
    n = int(it) - int(start) - 1 - int(queue)
    if n <= 0:
        return int(start)
    return int(start) + (n // int(refresh)) * int(refresh)


def wait_through(it: int, queue: int) -> int:
    """After collecting rollout `it`, the last update that must have finished before the next collect starts (and
    before the acting parameters are refreshed for it)."""
    return int(it) - int(queue)


def snapshot_due(it: int, start: int, refresh: int) -> bool:
    """Whether version `it` will act (so the learner must keep a copy of it when updates may run ahead)."""
    return (int(it) - int(start)) % int(refresh) == 0


def max_policy_lag(queue: int, refresh: int) -> int:
    return int(queue) + int(refresh) - 1


def decoupled_meta(queue: int, refresh: int, refresh_seconds: float) -> dict:
    """Sidecar `training_async_update` for a decoupled run (informational; the Q = K = 1 run keeps async_update_v1)."""
    out = {"version": "async_update_v2_decoupled", "rollout_queue": int(queue)}
    if refresh_seconds and float(refresh_seconds) > 0:
        out["refresh_seconds"] = float(refresh_seconds)
        out["policy_lag_updates"] = None  # timing-dependent
    else:
        out["refresh_updates"] = int(refresh)
        out["policy_lag_updates"] = max_policy_lag(queue, refresh)
    return out


class ActingNets:
    """Frozen copies of the agent keyed by parameter version, reference-counted: the rollout's acting copy holds one
    reference and every queued or running update holds one on the copy that collected its rollout (its behaviour_net,
    for the old-logprob check). A copy is recycled once nothing references it, so at most Q + 1 copies exist.

    `prealloc` copies are made up front with copy.deepcopy(agent), before any update runs (2 = what --async-update
    made before: policy_net and behaviour_net; ppo_ragged.py passes max(2, Q + 1), the most ever held, so none is
    made later). A copy needed beyond those is deep-copied from a frozen copy, never from the live agent, which the
    learner thread may be updating (a racy read, and its .grad tensors would come along)."""

    def __init__(self, agent, prealloc: int = 2):
        self.free = []
        for _ in range(max(1, int(prealloc))):
            net = copy.deepcopy(agent)
            net.requires_grad_(False)
            self.free.append(net)
        self.nets = {}
        self.refs = {}
        self.made_later = 0  # copies made after construction (0 when prealloc covers the schedule)

    def _fresh(self):
        src = self.free[0] if self.free else next(iter(self.nets.values()))
        net = copy.deepcopy(src)
        net.requires_grad_(False)
        self.made_later += 1
        return net

    def acquire(self, version: int, state_dict=None):
        """The copy holding `version` (+1 reference). A new version needs state_dict (loaded into a free copy)."""
        v = int(version)
        if v in self.nets:
            self.refs[v] += 1
            return self.nets[v]
        if state_dict is None:
            raise KeyError(f"no copy holds version {v} and no parameters were given")
        net = self.free.pop(0) if self.free else self._fresh()
        net.load_state_dict(state_dict)
        self.nets[v] = net
        self.refs[v] = 1
        return net

    def release(self, version: int) -> None:
        v = int(version)
        self.refs[v] -= 1
        if self.refs[v] <= 0:
            self.free.append(self.nets.pop(v))
            del self.refs[v]

    def held(self) -> dict:
        return dict(self.refs)


class KeptVersions:
    """Parameter copies the learner thread keeps for later acting copies (--rollout-queue Q > 1, or
    --actor-param-refresh-seconds), keyed by version. The learner puts, the main thread takes; every read-modify of
    the dict happens under one lock, so a put landing between the main thread's choice of a version and its removal
    cannot remove the chosen copy (newest_only: a put drops every older copy)."""

    def __init__(self, newest_only: bool = False):
        self.lock = threading.Lock()
        self.newest_only = bool(newest_only)
        self._d = {}

    def put(self, version: int, state_dict) -> None:
        with self.lock:
            if self.newest_only:  # only the newest finished version can act: keep one copy
                self._d.clear()
            self._d[int(version)] = state_dict

    def pop(self, version: int):
        """The copy of `version` (it must have been put: the schedule waits for its update first)."""
        with self.lock:
            return self._d.pop(int(version))

    def take_newest(self, current: int, ready):
        """(newest version, its parameters) if a version newer than `current` is kept and ready() (called under the
        lock, e.g. the refresh timer) says yes, dropping every older copy; (current, None) otherwise."""
        with self.lock:
            newest = max(self._d, default=int(current))
            if newest <= int(current) or not ready():
                return int(current), None
            sd = self._d.pop(newest)
            for v in [v for v in self._d if v < newest]:
                del self._d[v]
            return newest, sd

    def versions(self) -> list:
        with self.lock:
            return sorted(self._d)


# Test diagnostic (tools/tests/test_ragged_decoupled.py): with this variable set to 1 the [RAGGED] line of an
# --async-update run ends with acting=<digest of the parameters that collected the rollout> and
# learner_start=<digest of the learner's live parameters when the update started>, so a gate can check which version
# really acted, independently of the bookkeeping that chose it. Off by default (it hashes every parameter).
PARAM_DIGEST_ENV = "POLYVISION_RAGGED_PARAM_DIGEST"


def params_digest(state_dict) -> str:
    """A short digest of a state dict's tensors (names, dtypes, shapes, bytes; any device)."""
    import torch

    h = hashlib.sha256()
    for k in sorted(state_dict):
        t = state_dict[k]
        if not torch.is_tensor(t):
            h.update(f"{k}={t!r};".encode())
            continue
        h.update(f"{k}:{t.dtype}:{tuple(t.shape)};".encode())
        t = t.detach().cpu().contiguous().reshape(-1)
        if t.dtype == torch.bfloat16:  # numpy has no bfloat16: hash its bits
            t = t.view(torch.int16)
        h.update(t.numpy().tobytes())
    return h.hexdigest()[:16]
