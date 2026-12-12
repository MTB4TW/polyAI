"""Schedulers (frozen signatures, plan section 3.6; implemented in M2 (lockstep) and M3 (ragged)).

`LockstepScheduler` is a gymnasium VectorEnv with SAME_STEP autoreset whose outputs equal
AsyncVectorEnv + CompactLegalInfoWrapper + SharedInfoRowWrapper on the legacy env (gate L3). `RaggedScheduler`
collects learner rows as slots become ready and ends each rollout with the drain (plan M3).
"""

from __future__ import annotations

from typing import Any, Protocol, Tuple

import numpy as np


class RowPolicy(Protocol):
    def __call__(self, obs, legal) -> Tuple[Any, Any, Any, Any]:
        """obs Tensor[L,22423], legal PaddedLegal -> (slot int16[L], gid int32[L], logprob f32[L], value f32[L])."""
        ...


class LockstepScheduler:
    def reset(self, seed: int) -> Tuple[np.ndarray, dict]:
        raise NotImplementedError("M2")

    def step(self, actions: np.ndarray):
        """actions int64[N] global ids -> (obs, reward, terminated, truncated, info)."""
        raise NotImplementedError("M2")


class RaggedScheduler:
    def collect(self, policy: RowPolicy, budget_rows: int):
        raise NotImplementedError("M3")
