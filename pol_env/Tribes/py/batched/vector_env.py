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


class isolated_global_rngs:
    """Run env work without touching the trainer process's global random streams (python `random`, numpy's
    global RandomState, torch's default generator). With AsyncVectorEnv the legacy envs run in worker processes,
    so whatever they draw from those streams never reaches the trainer; in-process slots must behave the same.

    Used around shard construction only (the trainer is single-threaded then). Not around step/reset: with
    --async-update the learner thread shuffles minibatches with np.random concurrently with the rollout, and a
    save/restore on the rollout thread would clobber those draws. During step/reset the slot code draws from its
    own seeded generators (LegacyRng); the one global draw, the nn.Module init of a league snapshot load at reset
    or at a league refresh, runs under slot_machine.torch_rng_isolated (torch only, which the learner thread never
    uses). T0/T1 (league off) check the trainer's streams end bitwise equal to the async run's; L3 (league on)
    checks reset/step leave the python, numpy and torch global streams unchanged (`rng_leak`)."""

    def __enter__(self):
        import random
        self._py = random.getstate()
        self._np = np.random.get_state()
        try:
            import torch
            self._torch = torch.random.get_rng_state()
        except ImportError:  # pragma: no cover
            self._torch = None
        return self

    def __exit__(self, *exc):
        import random
        random.setstate(self._py)
        np.random.set_state(self._np)
        if self._torch is not None:
            import torch
            torch.random.set_rng_state(self._torch)
        return False


class BatchedPolybotsVecEnv(gym.vector.VectorEnv):
    def __init__(self, num_envs: int, workers: int = 1, modes: Optional[dict] = None, leagues="auto",
                 league_rngs: Optional[Sequence] = None, deciders: Optional[Dict[str, Callable]] = None,
                 machine: Optional[SM.SlotMachine] = None, encoder=None, privileged_obs=None,
                 wrappers: bool = True, snapshot_pool: bool = False):
        if machine is None:
            if league_rngs is not None:
                leagues = [("auto", r) for r in league_rngs]
            with isolated_global_rngs():
                machine, encoder = SM.build_shard(int(num_envs), workers=workers, encoder=encoder, leagues=leagues,
                                                  privileged_obs=privileged_obs, modes=modes, deciders=deciders,
                                                  snapshot_pool=snapshot_pool)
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
        with isolated_global_rngs():
            self._chains = [wrap_slot(s) if wrappers else s for s in self._shims]

    # -- gymnasium VectorEnv API ---------------------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        if seed is None:
            seeds = [None] * self.num_envs
        elif isinstance(seed, int):
            seeds = [seed + i for i in range(self.num_envs)]
        else:
            seeds = list(seed)
        obs, infos_list = self.reset_per_slot(seeds, options)
        infos: dict = {}
        for i, info in enumerate(infos_list):
            infos = self._add_info(infos, info, i)
        return self._stack(obs), infos

    def step(self, actions):
        obs, rewards, terms, truncs, infos_list = self.step_per_slot(actions)
        infos: dict = {}
        for i, info in enumerate(infos_list):
            infos = self._add_info(infos, info, i)
        return (self._stack(obs), np.array(rewards, dtype=np.float64), np.array(terms, dtype=np.bool_),
                np.array(truncs, dtype=np.bool_), infos)

    # -- per-slot primitives (shards.py batches several shards' results itself) ------------------------------------
    def reset_per_slot(self, seeds, options=None):
        """Per-slot (obs list, info list) of a reset with explicit per-slot seeds."""
        res = self.sched.reset_slots(range(self.num_envs), list(seeds), [options] * self.num_envs)
        obs, infos = [], []
        for i in range(self.num_envs):
            self._shims[i].next_reset = res[i]
            o, info = self._chains[i].reset(seed=seeds[i], options=options)
            obs.append(o)
            infos.append(info)
        return obs, infos

    def step_per_slot(self, actions):
        """Per-slot lists (obs, reward, terminated, truncated, info) of one SAME_STEP vector step: every slot's
        legacy step through the slot machine, then the resets of finished games (batched the same way), then the
        wrapper chain and the SAME_STEP merge slot by slot."""
        acts = np.asarray(actions).reshape(-1)
        if acts.shape[0] != self.num_envs:
            raise ValueError(f"expected {self.num_envs} actions, got {acts.shape[0]}")
        res = self.sched.step_slots(acts)
        done = [i for i in range(self.num_envs) if res[i][2] or res[i][3]]
        rst = self.sched.reset_slots(done) if done else {}
        obs, rewards, terms, truncs, infos = [], [], [], [], []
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
            infos.append(info)
        return obs, rewards, terms, truncs, infos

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
        pipe = getattr(self.machine, "observer", None)
        if pipe is not None and hasattr(pipe, "report"):
            try:   # kernel wiring: what ran and how often each encode component fell back (one line per shard)
                fb = pipe.report().get("fallback", {})
                slots = sum(int(v["slots"]) for v in fb.values())
                falls = sum(int(v["fallback"]) for v in fb.values())
                print(f"[BATCHED] kernel report: component_slots={slots} fallbacks={falls} "
                      f"observes={int(pipe.stats.get('slots', 0))} "
                      f"translations={int(pipe.stats.get('translations', 0))}", flush=True)
            except Exception as exc:   # never let the report break close()
                print(f"[BATCHED] kernel report unavailable: {exc!r}", flush=True)
            try:   # read-only: how many decisions went through the batched opponent paths in this process
                from pol_env.Tribes.py.batched.shards import _opponent_path_stats
                ps = _opponent_path_stats()
                print(f"[BATCHED] opponent paths: "
                      f"champion_states={int(ps.get('champion_slots', {}).get('states', 0))} "
                      f"stacked_snapshot_decisions={int(ps.get('snapshot_pool', {}).get('decisions', 0))}",
                      flush=True)
            except Exception as exc:
                print(f"[BATCHED] opponent paths unavailable: {exc!r}", flush=True)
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


def batched_options(args=None) -> dict:
    """ppo_batched.py's flags (environment variables it sets; ppo.py's args do not carry them)."""
    e = os.environ
    get = lambda name, env, default: str(getattr(args, name, None) or e.get(env) or default)  # noqa: E731
    return {"champion": get("champion_batch", "POLYVISION_BATCHED_CHAMPION_BATCH", "exact"),
            "snapshot": get("snapshot_batch", "POLYVISION_BATCHED_SNAPSHOT_BATCH", "batch1"),
            "snapshot_pool": get("snapshot_pool", "POLYVISION_BATCHED_SNAPSHOT_POOL", "0") in ("1", "true", "True"),
            "engine_workers": int(get("engine_workers", "POLYVISION_BATCHED_ENGINE_WORKERS", "1")),
            "shards": int(get("shards", "POLYVISION_BATCHED_SHARDS", "1"))}


def check_args(args) -> None:
    """The env fns are not called, so whatever they would carry must be what the slots build: PolybotsCombat on
    polybots-engine in combat mode, no video, no env-side teacher, no overlapped rollout. Refuse the rest (also
    when `ppo.py --env-backend batched` is run directly, bypassing ppo_batched.py's own checks)."""
    from pol_env.Tribes.py.polybots_env import combat_mode_enabled, polybots_enabled

    if not (polybots_enabled() and combat_mode_enabled()):
        raise SystemExit("--env-backend batched is combat on polybots-engine only: set POLYVISION_ENGINE=polybots "
                         "and POLYVISION_COMBAT_MODE=1 / POLYVISION_PHASE=2")
    env_id = getattr(args, "env_id", None)
    if env_id is not None and str(env_id) != "PolybotsCombat-v0":
        raise SystemExit(f"--env-backend batched builds PolybotsCombat-v0 slots, not {env_id}")
    for flag in ("capture_video", "overlap_rollout"):
        if getattr(args, flag, False):
            raise SystemExit(f"--{flag.replace('_', '-')} is not supported with --env-backend batched")
    from py_rl.cleanrl.cleanrl.teacher_kickstart import TEACHER_ENV_VAR
    if str(os.environ.get(TEACHER_ENV_VAR, "") or "").strip().lower() not in ("", "0", "none", "off", "false", "no"):
        raise SystemExit("an env-side --teacher is not supported with --env-backend batched "
                         "(--teacher checkpoint:PATH, learner-side, is)")


def build_from_args(args, env_fns):
    """vector_env_factory builder: len(env_fns) slots (the env fns are not called), in one in-process shard or,
    with --shards S > 1, in S shard processes (shards.py)."""
    check_args(args)
    o = batched_options(args)
    modes = {"champion": o["champion"], "snapshot": o["snapshot"]}
    n = len(env_fns)
    # AsyncVectorEnv builds (and closes) one dummy env in the trainer process to read the spaces: ppo.make_env's
    # thunk draws its startup jitter from the global python `random` there (one uniform = one random()). Draw the
    # same, so the trainer's python RNG stream (saved in resume bundles) is the async run's (T0).
    if n:
        import random
        random.random()
    if o["shards"] > 1:
        from pol_env.Tribes.py.batched.shards import ShardedVecEnv
        return ShardedVecEnv(n, shards=o["shards"], workers=o["engine_workers"], modes=modes,
                             snapshot_pool=o["snapshot_pool"])
    return make_vec_env(n, workers=o["engine_workers"], modes=modes, snapshot_pool=o["snapshot_pool"])


def make_vec_env(n: int, workers: int = 1, modes: Optional[dict] = None, snapshot_pool: bool = False,
                 league_rngs=None, wrappers: bool = True) -> BatchedPolybotsVecEnv:
    modes = dict(modes or {"champion": "exact", "snapshot": "batch1"})
    deciders = None
    if modes.get("champion", "exact") != "exact" or modes.get("snapshot", "batch1") != "batch1":
        from pol_env.Tribes.py.batched.opponents import deciders as make_deciders
        deciders = make_deciders(modes)
    return BatchedPolybotsVecEnv(int(n), workers=workers, modes=modes, league_rngs=league_rngs, deciders=deciders,
                                 wrappers=wrappers, snapshot_pool=snapshot_pool)
