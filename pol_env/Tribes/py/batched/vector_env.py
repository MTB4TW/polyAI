"""BatchedPolybotsVecEnv: the training vector env on one slot-machine shard (batched-pipeline plan, M2).

`--env-backend batched` (registered in py_rl/cleanrl/cleanrl/vector_env_factory.py) builds this instead of
gymnasium's AsyncVectorEnv over N spawned legacy envs. Its outputs equal AsyncVectorEnv(SAME_STEP) over envs built
by ppo.make_env (gate L3): per step, obs, reward (float64), terminated, truncated and the batched info dict, with
the same per-env wrappers in the same order:

    legacy env  ->  RecordEpisodeStatistics  ->  CompactLegalInfoWrapper (POLYVISION_COMPACT_LEGAL_INFO, default on)
                ->  SharedInfoRowWrapper (POLYVISION_SHM_PRIVILEGED_OBS)

How: the slot machine first runs the legacy `step` of every slot (one batched engine step per inner-loop round),
then the legacy `reset` of every slot whose game ended (batched the same way). Then, slot by slot, the real
wrapper chain is called over a shim env that hands back the already computed result, and gymnasium's SAME_STEP
merge (`{"final_info", "final_obs", **reset_info}`) and `VectorEnv._add_info` batch the infos exactly as the
async worker and `step_wait` do. The legacy env's PassiveEnvChecker / OrderEnforcing wrappers (added by gym.make)
change no data and are not reproduced.

The env functions ppo.py passes are not called (each would start a JVM): one shard holds every slot. Settings
come from the same environment variables the legacy env reads. Per-slot leagues follow the legacy semantics (one
CombatLeague per slot, unseeded unless `league_rngs` is given).
"""

from __future__ import annotations

import os
from copy import deepcopy
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

import gymnasium as gym
from gymnasium.vector.utils import batch_space

from pol_env.Tribes.py.batched import slot_machine as SM
from pol_env.Tribes.py.batched.scheduler import LockstepScheduler


class _SlotShim(gym.Env):
    """The innermost env of a slot's wrapper chain: returns the result the slot machine already computed."""

    metadata = {"render_modes": []}

    def __init__(self, slot_env):
        self.slot_env = slot_env
        self.observation_space = slot_env.observation_space
        self.action_space = slot_env.action_space
        self.next_reset = None
        self.next_step = None

    def reset(self, *, seed=None, options=None):
        out, self.next_reset = self.next_reset, None
        if out is None:
            raise RuntimeError("slot shim: reset called without a computed result")
        return out

    def step(self, action):
        out, self.next_step = self.next_step, None
        if out is None:
            raise RuntimeError("slot shim: step called without a computed result")
        return out

    def __getattr__(self, name):
        if name.startswith("_") or name in ("slot_env",):
            raise AttributeError(name)
        return getattr(self.slot_env, name)


def wrap_slot(shim: gym.Env) -> gym.Env:
    """ppo.make_env's wrapper chain on one slot."""
    env = gym.wrappers.RecordEpisodeStatistics(shim)
    from py_rl.cleanrl.cleanrl.ppo import CompactLegalInfoWrapper, _compact_legal_info_enabled
    if _compact_legal_info_enabled():
        env = CompactLegalInfoWrapper(env)
    from py_rl.cleanrl.cleanrl.shared_rows import SharedInfoRowWrapper, shared_privileged_obs_enabled
    if shared_privileged_obs_enabled():
        from pol_env.Tribes.py.environment_contract import PRIVILEGED_OBS_INFO_KEY
        env = SharedInfoRowWrapper(env, PRIVILEGED_OBS_INFO_KEY)
    return env


class BatchedPolybotsVecEnv(gym.vector.VectorEnv):
    def __init__(self, num_envs: int, workers: int = 1, modes: Optional[dict] = None, leagues="auto",
                 league_rngs: Optional[Sequence] = None, deciders: Optional[Dict[str, Callable]] = None,
                 machine: Optional[SM.SlotMachine] = None, encoder=None, privileged_obs=None,
                 wrappers: bool = True):
        if machine is None:
            if league_rngs is not None:
                leagues = [("auto", r) for r in league_rngs]
            machine, encoder = SM.build_shard(int(num_envs), workers=workers, encoder=encoder, leagues=leagues,
                                              privileged_obs=privileged_obs, modes=modes, deciders=deciders)
        self.machine = machine
        self.encoder = encoder
        self.sched = LockstepScheduler(machine)
        self.num_envs = machine.G
        first = machine.slots[0]
        self.single_observation_space = first.observation_space
        self.single_action_space = first.action_space
        self.observation_space = batch_space(self.single_observation_space, self.num_envs)
        self.action_space = batch_space(self.single_action_space, self.num_envs)
        self.metadata = {"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP}
        self.render_mode = None
        self.closed = False
        self._shims = [_SlotShim(e) for e in machine.slots]
        self._chains = [wrap_slot(s) if wrappers else s for s in self._shims]

    # -- gymnasium VectorEnv API ---------------------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        if seed is None:
            seeds = [None] * self.num_envs
        elif isinstance(seed, int):
            seeds = [seed + i for i in range(self.num_envs)]
        else:
            seeds = list(seed)
        res = self.sched.reset_slots(range(self.num_envs), seeds, [options] * self.num_envs)
        infos: dict = {}
        obs = []
        for i in range(self.num_envs):
            self._shims[i].next_reset = res[i]
            o, info = self._chains[i].reset(seed=seeds[i], options=options)
            obs.append(o)
            infos = self._add_info(infos, info, i)
        return self._stack(obs), infos

    def step(self, actions):
        acts = np.asarray(actions).reshape(-1)
        if acts.shape[0] != self.num_envs:
            raise ValueError(f"expected {self.num_envs} actions, got {acts.shape[0]}")
        res = self.sched.step_slots(acts)
        done = [i for i in range(self.num_envs) if res[i][2] or res[i][3]]
        rst = self.sched.reset_slots(done) if done else {}
        obs, rewards, terms, truncs, infos = [], [], [], [], {}
        for i in range(self.num_envs):
            self._shims[i].next_step = res[i]
            o, r, te, tr, info = self._chains[i].step(acts[i])
            if te or tr:
                self._shims[i].next_reset = rst[i]
                ro, rinfo = self._chains[i].reset()
                info = {"final_info": info, "final_obs": o, **rinfo}
                o = ro
            obs.append(o)
            rewards.append(r)
            terms.append(te)
            truncs.append(tr)
            infos = self._add_info(infos, info, i)
        return (self._stack(obs), np.array(rewards, dtype=np.float64), np.array(terms, dtype=np.bool_),
                np.array(truncs, dtype=np.bool_), infos)

    def _stack(self, obs: List[np.ndarray]) -> np.ndarray:
        out = np.empty((self.num_envs,) + tuple(self.single_observation_space.shape),
                       dtype=self.single_observation_space.dtype)
        for i, o in enumerate(obs):
            out[i] = o
        return out

    def call(self, name: str, *args, **kwargs):
        out = []
        for chain in self._chains:
            attr = chain.get_wrapper_attr(name) if hasattr(chain, "get_wrapper_attr") else getattr(chain, name)
            out.append(attr(*args, **kwargs) if callable(attr) else attr)
        return tuple(out)

    def get_attr(self, name: str):
        return self.call(name)

    def set_attr(self, name: str, values):
        if not isinstance(values, (list, tuple)):
            values = [values] * self.num_envs
        for env, v in zip(self.machine.slots, values):
            setattr(env, name, v)

    def close(self, **kwargs):
        if self.closed:
            return
        self.closed = True
        for chain in self._chains:
            try:
                chain.close()
            except Exception:
                pass
        enc = self.encoder
        if enc is not None and hasattr(enc, "wrapper") and hasattr(enc.wrapper, "close"):
            try:
                enc.wrapper.close()
            except Exception:
                pass

    def close_extras(self, **kwargs):
        self.close()


def build_from_args(args, env_fns):
    """vector_env_factory builder: one in-process shard of len(env_fns) slots (the env fns are not called)."""
    modes = {"champion": str(getattr(args, "champion_batch", "exact") or "exact"),
             "snapshot": str(getattr(args, "snapshot_batch", "batch1") or "batch1")}
    workers = int(getattr(args, "engine_workers", 1) or 1)
    deciders = None
    if modes["champion"] != "exact" or modes["snapshot"] != "batch1":
        from pol_env.Tribes.py.batched.opponents import deciders as make_deciders
        deciders = make_deciders(modes)
    return BatchedPolybotsVecEnv(len(env_fns), workers=workers, modes=modes, deciders=deciders)
