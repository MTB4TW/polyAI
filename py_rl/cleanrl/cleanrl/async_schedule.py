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

    `prealloc` copies are made up front with copy.deepcopy(agent) (2 = what --async-update made before: policy_net
    and behaviour_net); more are made the same way when needed."""

    def __init__(self, agent, prealloc: int = 2):
        self.agent = agent
        self.free = [self._fresh() for _ in range(int(prealloc))]
        self.nets = {}
        self.refs = {}

    def _fresh(self):
        net = copy.deepcopy(self.agent)
        net.requires_grad_(False)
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
