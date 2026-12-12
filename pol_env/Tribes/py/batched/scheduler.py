"""Schedulers (plan section 3.6): `LockstepScheduler` (M2) and `RaggedScheduler` (M3).

`LockstepScheduler` runs one legacy `env.step` per slot per call: every slot's learner action is applied, then the
slot machine's inner loop plays opponent decisions (one batched engine step per round, for every slot still on
the opponent's turn or in an auto EndTurn) until every slot is LEARNER_READY or DONE. Per slot this is exactly the
legacy env's step, so with gymnasium's SAME_STEP autoreset on top (`BatchedPolybotsVecEnv`, vector_env.py) the
outputs equal AsyncVectorEnv + CompactLegalInfoWrapper + SharedInfoRowWrapper on legacy envs (gate L3).

Two layers:
- `step_slots(actions, which)` / `reset_slots(which, seeds, options)`: the raw per-slot results of the legacy
  `step` / `reset`, all slots advanced together.
- `reset(seed)` / `step(actions)`: the gymnasium-style SAME_STEP loop over raw results (no env wrappers; the
  vector env adds those). `step` returns per-slot infos with `final_info` / `final_obs` for finished games.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np


class RowPolicy(Protocol):
    def __call__(self, obs, legal) -> Tuple[Any, Any, Any, Any]:
        """obs Tensor[L,22423], legal PaddedLegal -> (slot int16[L], gid int32[L], logprob f32[L], value f32[L])."""
        ...


class LockstepScheduler:
    def __init__(self, machine):
        self.machine = machine
        self.N = machine.G

    # -- raw layer ----------------------------------------------------------------------------------------------------
    def reset_slots(self, which: Sequence[int], seeds: Optional[Sequence[Optional[int]]] = None,
                    options: Optional[Sequence[Optional[dict]]] = None) -> Dict[int, Tuple[np.ndarray, dict]]:
        which = [int(i) for i in which]
        seeds = list(seeds) if seeds is not None else [None] * len(which)
        options = list(options) if options is not None else [None] * len(which)
        gens = {i: self.machine.slots[i].reset_gen(seed=s, options=o) for i, s, o in zip(which, seeds, options)}
        return self.machine.run(gens)

    def step_slots(self, actions, which: Optional[Sequence[int]] = None) -> Dict[int, tuple]:
        which = list(range(self.N)) if which is None else [int(i) for i in which]
        acts = np.asarray(actions).reshape(-1)
        gens = {i: self.machine.slots[i].step_gen(int(acts[i] if len(acts) == self.N else acts[k]))
                for k, i in enumerate(which)}
        return self.machine.run(gens)

    # -- SAME_STEP layer ---------------------------------------------------------------------------------------------
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        seeds = [None if seed is None else int(seed) + i for i in range(self.N)]
        res = self.reset_slots(range(self.N), seeds, [options] * self.N)
        obs = np.stack([res[i][0] for i in range(self.N)])
        return obs, [res[i][1] for i in range(self.N)]

    def step(self, actions):
        res = self.step_slots(actions)
        done = [i for i in range(self.N) if res[i][2] or res[i][3]]
        rst = self.reset_slots(done) if done else {}
        obs, infos = [], []
        for i in range(self.N):
            o, r, te, tr, info = res[i]
            if i in rst:
                ro, rinfo = rst[i]
                info = {"final_info": info, "final_obs": o, **rinfo}
                o = ro
            obs.append(o)
            infos.append(info)
        rew = np.array([res[i][1] for i in range(self.N)], dtype=np.float64)
        term = np.array([res[i][2] for i in range(self.N)], dtype=np.bool_)
        trunc = np.array([res[i][3] for i in range(self.N)], dtype=np.bool_)
        return np.stack(obs), rew, term, trunc, infos


class RaggedScheduler:
    def collect(self, policy: RowPolicy, budget_rows: int):
        raise NotImplementedError("M3")
