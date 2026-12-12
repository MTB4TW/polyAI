"""Learner-row storage for the batched trainer (frozen signatures, plan section 3.5; implemented in M2/M3).

One row per learner decision: obs and priv_obs float32[22423] (dense in M2-M3, sparse COO in M6), legal rows as
CSR (offsets int64[B+1], gid int32[R], feats float32[R,161]), selected_slot int16, action gid int32, logprob,
value and reward float32, done (CleanRL: the obs starts an episode), ended_turn (gid == 0), turn_count int16, and
slot / episode / decision / forward_group_id / group_width for ordering and the shape-faithful recompute.
`minibatch` pads legal rows to round_legal_width(max n, 32, 512) (ppo.py) so recompute shapes equal rollout shapes.
"""

from __future__ import annotations

import numpy as np

ROW_FIELDS = ("obs", "priv_obs", "legal_offsets", "legal_gid", "legal_feats", "selected_slot", "action", "logprob",
              "value", "reward", "done", "ended_turn", "turn_count", "slot", "episode", "decision",
              "forward_group_id", "group_width")


class RolloutStore:
    def append(self, rows) -> np.ndarray:
        """Append LearnerRows; returns their row indices."""
        raise NotImplementedError("M2")

    def set_reward(self, row_idx: np.ndarray, reward: np.ndarray, done_next: np.ndarray) -> None:
        raise NotImplementedError("M2")

    def minibatch(self, inds: np.ndarray, device):
        raise NotImplementedError("M2")

    def as_TN(self):
        """Lockstep only: a [T,N] view equal to today's ppo.py buffers."""
        raise NotImplementedError("M2")
