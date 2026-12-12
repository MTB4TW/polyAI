"""Random streams (plan section 3.7). `LegacyRng` is implemented in M2; `CounterRng` is M3's production stream.

`LegacyRng(seed, G)` names every stream the legacy env draws from, per slot, and seeds the ones the legacy env
leaves to the caller:

| stream | legacy owner | seeded by |
|---|---|---|
| env `_rng` (league coin, map seed, map preset, tribes) | `PolybotsCombatEnv.reset(seed=...)` | `seed + i`, exactly as gymnasium's vector `reset(seed)` |
| CombatLeague rng (choice, seat) | `CombatLeague(rng=None)`: **unseeded** in the legacy env | `league_rng(i)` = `default_rng([seed, i, 1])`; parity tests hand the same generator to the legacy env's league |
| snapshot torch Generator | `SnapshotOpponent.reseed(map_seed*31+7)` at every game start | the legacy code itself (per slot: each slot owns its snapshot objects in parity mode, or its own Generator in the pool) |
| rush tie-break | `default_rng(map_seed)` per game (`_opp_rng`) | the legacy code |
| champion `:sample` | `ChampionSeat.reset(map_seed)` -> `default_rng(map_seed)` | the legacy code (one ChampionSeat per slot) |

Because the slot machine runs the legacy code per slot, every stream except the league's is reproduced by
construction; `state()` / `load()` snapshot all of them for resume (numpy bit-generator states and torch Generator
states), so a resumed batched run continues the same streams.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

PURPOSES = ("learner_sample", "opponent_sample", "rush_tiebreak", "champion_sample", "league", "reset")


class LegacyRng:
    def __init__(self, seed: int, G: int):
        self.seed, self.G = int(seed), int(G)
        self.slots: Optional[List[Any]] = None

    def env_seed(self, i: int) -> int:
        """The seed gymnasium's vector reset(seed) gives env i."""
        return self.seed + int(i)

    def league_rng(self, i: int) -> np.random.Generator:
        """A seeded CombatLeague rng for slot i (the legacy env leaves it unseeded; parity runs seed both sides)."""
        return np.random.default_rng([self.seed, int(i), 1])

    def attach(self, slots: List[Any]) -> "LegacyRng":
        if len(slots) != self.G:
            raise ValueError(f"LegacyRng for {self.G} slots attached to {len(slots)}")
        self.slots = slots
        return self

    @staticmethod
    def _slot_state(env) -> dict:
        out = {"env": env._rng.bit_generator.state}
        if getattr(env, "_opp_rng", None) is not None:
            out["rush"] = env._opp_rng.bit_generator.state
        league = getattr(env, "league", None)
        if league is not None and getattr(league, "rng", None) is not None:
            out["league"] = league.rng.bit_generator.state
        seat = getattr(env, "_kevinz", None)
        if seat is not None and getattr(getattr(seat, "policy", None), "rng", None) is not None:
            out["champion"] = seat.policy.rng.bit_generator.state
        snap = getattr(env, "snapshot", None)
        if snap is not None and getattr(snap, "generator", None) is not None:
            out["snapshot"] = snap.generator.get_state()
        return out

    def state(self) -> dict:
        if self.slots is None:
            return {"seed": self.seed, "G": self.G, "slots": None}
        return {"seed": self.seed, "G": self.G, "slots": [self._slot_state(e) for e in self.slots]}

    def load(self, state: dict) -> None:
        if int(state["G"]) != self.G:
            raise ValueError(f"LegacyRng state for {state['G']} slots, this one has {self.G}")
        self.seed = int(state["seed"])
        if state.get("slots") is None or self.slots is None:
            return
        for env, st in zip(self.slots, state["slots"]):
            env._rng.bit_generator.state = st["env"]
            if "rush" in st and getattr(env, "_opp_rng", None) is not None:
                env._opp_rng.bit_generator.state = st["rush"]
            if "league" in st and getattr(env, "league", None) is not None:
                env.league.rng.bit_generator.state = st["league"]
            if "champion" in st and getattr(env, "_kevinz", None) is not None:
                env._kevinz.policy.rng.bit_generator.state = st["champion"]
            if "snapshot" in st and getattr(env, "snapshot", None) is not None:
                env.snapshot.generator.set_state(st["snapshot"])


class CounterRng:
    def __init__(self, run_seed: int):
        self.run_seed = int(run_seed)

    def uniform(self, slot, episode, decision, purpose) -> np.ndarray:
        """float64 in [0, 1) per (slot, episode, decision, purpose)."""
        raise NotImplementedError("M3")

    def gumbel_argmax(self, logits, keys):
        raise NotImplementedError("M3")
