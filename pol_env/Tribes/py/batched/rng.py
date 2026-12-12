"""Random streams (frozen signatures, plan section 3.7; implemented in M2).

`LegacyRng(seed, G)` reproduces per slot every stream the legacy env draws from: the env `_rng`
(default_rng(seed + i)), the CombatLeague rng, the snapshot torch Generator reseeded to map_seed*31+7
(polybots_env.py:1522), rush's default_rng(map_seed) and the champion's `:sample` rng (default_rng(map_seed)).
`CounterRng(run_seed)` is the production stream: a Philox4x32 counter keyed by (slot, episode, decision, purpose).
"""

from __future__ import annotations

import numpy as np

PURPOSES = ("learner_sample", "opponent_sample", "rush_tiebreak", "champion_sample", "league", "reset")


class LegacyRng:
    def __init__(self, seed: int, G: int):
        self.seed, self.G = int(seed), int(G)

    def state(self) -> dict:
        raise NotImplementedError("M2")

    def load(self, state: dict) -> None:
        raise NotImplementedError("M2")


class CounterRng:
    def __init__(self, run_seed: int):
        self.run_seed = int(run_seed)

    def uniform(self, slot, episode, decision, purpose) -> np.ndarray:
        """float64 in [0, 1) per (slot, episode, decision, purpose)."""
        raise NotImplementedError("M2")

    def gumbel_argmax(self, logits, keys):
        raise NotImplementedError("M2")
