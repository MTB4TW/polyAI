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


# --- CounterRng (M3): a counter-based stream, so a draw depends on (slot, episode, decision, purpose) only -----------

PURPOSE_ID = {name: k for k, name in enumerate(PURPOSES)}
_M0, _M1 = np.uint64(0xD2511F53), np.uint64(0xCD9E8D57)
_W0, _W1 = 0x9E3779B9, 0xBB67AE85
_MASK32 = np.uint64(0xFFFFFFFF)


def philox4x32(ctr: np.ndarray, key: tuple, rounds: int = 10) -> np.ndarray:
    """Philox4x32-10 (Salmon et al., Random123) on a [..., 4] array of 32-bit counters (any integer dtype holding
    values < 2**32) with a 2-word key; returns uint32 [..., 4]. Vectorised in numpy uint64 arithmetic."""
    c = np.asarray(ctr).astype(np.uint64) & _MASK32
    c0, c1, c2, c3 = c[..., 0], c[..., 1], c[..., 2], c[..., 3]
    k0, k1 = int(key[0]) & 0xFFFFFFFF, int(key[1]) & 0xFFFFFFFF
    for r in range(rounds):
        if r:
            k0, k1 = (k0 + _W0) & 0xFFFFFFFF, (k1 + _W1) & 0xFFFFFFFF
        p0 = _M0 * c0
        p1 = _M1 * c2
        hi0, lo0 = p0 >> np.uint64(32), p0 & _MASK32
        hi1, lo1 = p1 >> np.uint64(32), p1 & _MASK32
        c0, c1, c2, c3 = hi1 ^ c1 ^ np.uint64(k0), lo1, hi0 ^ c3 ^ np.uint64(k1), lo0
    return np.stack([c0, c1, c2, c3], axis=-1).astype(np.uint32)


class CounterRng:
    """Production random stream (plan 3.7): every draw is a pure function of (run_seed, slot, episode, decision,
    purpose[, index]) through Philox4x32-10, so it does not depend on scheduling, batch composition or the order in
    which slots are served. Lockstep and ragged scheduling therefore sample identical actions for the same
    (slot, episode, decision) given identical logits (gate T3).

    Counter layout: (slot, episode, decision, purpose << 20 | block), key (run_seed low 32 bits, high 32 bits).
    Each block gives 4 x 32 bits = 2 float64 uniforms with 53 random bits each."""

    BLOCK_BITS = 20

    def __init__(self, run_seed: int):
        self.run_seed = int(run_seed)
        self.key = (self.run_seed & 0xFFFFFFFF, (self.run_seed >> 32) & 0xFFFFFFFF)

    def _purpose(self, purpose) -> int:
        return int(PURPOSE_ID[purpose]) if isinstance(purpose, str) else int(purpose)

    def uniform(self, slot, episode, decision, purpose, n: int = 1) -> np.ndarray:
        """float64 in (0, 1) per (slot, episode, decision, purpose): shape [L, n] for L keys (scalars broadcast);
        n uniforms per key. Never exactly 0 or 1 (safe for log(-log(u)))."""
        slot, episode, decision = np.broadcast_arrays(np.atleast_1d(np.asarray(slot, dtype=np.int64)),
                                                      np.atleast_1d(np.asarray(episode, dtype=np.int64)),
                                                      np.atleast_1d(np.asarray(decision, dtype=np.int64)))
        n = int(n)
        nblocks = (n + 1) // 2
        if nblocks >= (1 << self.BLOCK_BITS):
            raise ValueError(f"too many uniforms per key: {n}")
        L = slot.shape[0]
        blocks = np.arange(nblocks, dtype=np.int64)
        ctr = np.empty((L, nblocks, 4), dtype=np.int64)
        ctr[..., 0] = slot[:, None]
        ctr[..., 1] = episode[:, None]
        ctr[..., 2] = decision[:, None]
        ctr[..., 3] = (self._purpose(purpose) << self.BLOCK_BITS) | blocks[None, :]
        words = philox4x32(ctr, self.key).astype(np.uint64)            # [L, nblocks, 4]
        hi = words[..., 0::2] >> np.uint64(5)                          # 27 bits
        lo = words[..., 1::2] >> np.uint64(6)                          # 26 bits
        m = (hi << np.uint64(26)) | lo                                 # 53 bits, [L, nblocks, 2]
        u = (m.astype(np.float64) + 0.5) / 9007199254740992.0
        return u.reshape(L, nblocks * 2)[:, :n]

    def gumbel_argmax(self, logits, keys, valid=None, purpose="learner_sample") -> np.ndarray:
        """Sample one index per row of `logits` [L, K] (numpy or torch, log-probabilities up to a constant) by
        Gumbel-max with this stream's noise for keys = (slot, episode, decision) arrays of length L. Entries where
        `valid` is False (or the logit is <= -1e7, the policy's mask fill) are never chosen. Returns int64 [L]."""
        if hasattr(logits, "detach"):
            logits = logits.detach().float().cpu().numpy()
        lg = np.asarray(logits, dtype=np.float64)
        L, K = lg.shape
        slot, episode, decision = keys
        u = self.uniform(slot, episode, decision, purpose, n=K)
        score = lg - np.log(-np.log(u))
        mask = lg > -1e7
        if valid is not None:
            if hasattr(valid, "detach"):
                valid = valid.detach().cpu().numpy()
            mask &= np.asarray(valid, dtype=bool)
        score = np.where(mask, score, -np.inf)
        if not mask.any(axis=1).all():
            raise ValueError("gumbel_argmax: a row has no valid entry")
        return score.argmax(axis=1).astype(np.int64)

    def state(self) -> dict:
        """Nothing advances: the stream is stateless given the counters (the scheduler's per-slot episode and
        decision counters are what a resume must restore)."""
        return {"run_seed": self.run_seed}

    def load(self, state: dict) -> None:
        self.__init__(int(state["run_seed"]))
