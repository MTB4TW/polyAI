"""Shard host processes (batched-pipeline plan M2): S slot-machine shards in S processes, one vector env.

`ShardedVecEnv(n, shards=S)` splits the n columns into S contiguous shards of n/S slots (column i = shard
i // (n/S), slot i % (n/S)). Each shard process owns one engine Batch, one Tribes wrapper (JVM) and the slots'
legacy objects, and runs `BatchedPolybotsVecEnv.step_per_slot` / `reset_per_slot` on its slots; the shards of a
step run in parallel. Observations go through one shared-memory block float32[n, 22423] that each shard writes
in place; rewards, done flags and the per-slot info dicts go through the pipe, and the main process batches the
infos with gymnasium's `_add_info` in column order, exactly as AsyncVectorEnv's step_wait does. Seeds: column i
gets seed + i, as gymnasium does. So the sharded vector env returns what the single-shard one returns (and what
AsyncVectorEnv over legacy envs returns): test_batched_shards.py.

`InProcessShard` is the same protocol without a process (tests, and `--shards 1`).

Not done in M2: the A/B half double buffering (the learner forward for half A overlapping shard work on half B)
and shared-memory rings for the legal rows / privileged obs (they travel in the info dicts, compacted by
CompactLegalInfoWrapper or as SharedInfoRowWrapper references).
"""

from __future__ import annotations

import multiprocessing as mp
import os
import traceback
from multiprocessing import shared_memory
from typing import Any, List, Optional, Sequence

import numpy as np

import gymnasium as gym
from gymnasium.vector.utils import batch_space


def _opponent_path_stats() -> dict:
    """This process's batched-opponent counters (champion_slots, champion_fast, snapshot_pool, snapshot_exact), for
    the parity tools: how many decisions went through each batched path. Only modules already imported are read."""
    import sys as _sys
    out = {}
    for short, mod, attrs in (("champion_slots", "champion_slots", ("STATS",)),
                              ("champion_fast", "champion_fast", ("STATS",)),
                              ("snapshot_pool", "snapshot_pool", ("STACKED_STATS",)),
                              ("snapshot_exact", "snapshot_exact", ("STATS",))):
        m = _sys.modules.get("pol_env.Tribes.py.batched.opponents." + mod)
        for a in attrs:
            d = getattr(m, a, None) if m is not None else None
            if isinstance(d, dict):
                out[short] = {k: v for k, v in d.items() if isinstance(v, (int, float, bool, str))}
    return out


def _shard_main(pipe, shard: int, G: int, offset: int, shm_name: str, n_total: int, obs_dim: int, kwargs: dict):
    try:
        from pol_env.Tribes.py.batched.vector_env import make_vec_env

        league_seed = kwargs.pop("league_seed", None)
        rngs = None
        if league_seed is not None:
            from pol_env.Tribes.py.batched.rng import LegacyRng
            rngs = [LegacyRng(league_seed, offset + k + 1).league_rng(offset + k) for k in range(G)]
        env = make_vec_env(G, league_rngs=rngs, **kwargs)
        shm = shared_memory.SharedMemory(name=shm_name)
        obs_all = np.ndarray((n_total, obs_dim), dtype=np.float32, buffer=shm.buf)
        mine = obs_all[offset:offset + G]
        pipe.send(("ready", (env.single_observation_space, env.single_action_space)))
        while True:
            cmd, data = pipe.recv()
            if cmd == "reset":
                seeds, options = data
                obs, infos = env.reset_per_slot(seeds, options)
                for k, o in enumerate(obs):
                    mine[k] = o
                pipe.send(("ok", infos))
            elif cmd == "step":
                obs, rew, te, tr, infos = env.step_per_slot(data)
                for k, o in enumerate(obs):
                    mine[k] = o
                pipe.send(("ok", (rew, te, tr, infos)))
            elif cmd == "call":
                name, args, kw = data
                pipe.send(("ok", env.call(name, *args, **kw)))
            elif cmd == "stats":
                st = dict(env.machine.stats)
                st["opponent_paths"] = _opponent_path_stats()
                pipe.send(("ok", st))
            elif cmd == "close":
                env.close()
                del mine, obs_all
                shm.close()
                pipe.send(("ok", None))
                break
    except BaseException:
        try:
            pipe.send(("error", traceback.format_exc()))
        except Exception:
            pass


class ShardedVecEnv(gym.vector.VectorEnv):
    def __init__(self, num_envs: int, shards: int = 2, workers: int = 1, modes: Optional[dict] = None,
                 snapshot_pool: bool = False, league_seed: Optional[int] = None, context: str = "spawn"):
        from pol_env.Tribes.py.batched import spec

        if shards < 1 or num_envs % shards:
            raise ValueError(f"{shards} shards must divide {num_envs} columns")
        self.num_envs, self.S = int(num_envs), int(shards)
        self.G = self.num_envs // self.S
        self.obs_dim = spec.obs_dim_from_env()  # + the tribe inputs with POLYVISION_TRIBE_INPUTS=1 (CHANGELOG 182)
        self._shm = shared_memory.SharedMemory(create=True, size=self.num_envs * self.obs_dim * 4)
        self._obs = np.ndarray((self.num_envs, self.obs_dim), dtype=np.float32, buffer=self._shm.buf)
        ctx = mp.get_context(context)
        self._pipes, self._procs = [], []
        kwargs = dict(workers=workers, modes=modes, snapshot_pool=snapshot_pool)
        for s in range(self.S):
            a, b = ctx.Pipe()
            kw = dict(kwargs, league_seed=league_seed)
            p = ctx.Process(target=_shard_main, args=(b, s, self.G, s * self.G, self._shm.name, self.num_envs,
                                                      self.obs_dim, kw), daemon=True)
            p.start()
            b.close()
            self._pipes.append(a)
            self._procs.append(p)
        spaces = [self._recv(s) for s in range(self.S)]
        self.single_observation_space, self.single_action_space = spaces[0]
        if tuple(self.single_observation_space.shape) != (self.obs_dim,):
            raise RuntimeError(f"observation shape {self.single_observation_space.shape} != ({self.obs_dim},)")
        self.observation_space = batch_space(self.single_observation_space, self.num_envs)
        self.action_space = batch_space(self.single_action_space, self.num_envs)
        self.metadata = {"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP}
        self.render_mode = None
        self.closed = False

    def _recv(self, s: int):
        tag, data = self._pipes[s].recv()
        if tag == "error":
            self.close(terminate=True)
            raise RuntimeError(f"shard {s} failed:\n{data}")
        return data

    def reset(self, *, seed=None, options=None):
        if seed is None:
            seeds = [None] * self.num_envs
        elif isinstance(seed, int):
            seeds = [seed + i for i in range(self.num_envs)]
        else:
            seeds = list(seed)
        for s, pipe in enumerate(self._pipes):
            pipe.send(("reset", (seeds[s * self.G:(s + 1) * self.G], options)))
        infos: dict = {}
        for s in range(self.S):
            for k, info in enumerate(self._recv(s)):
                infos = self._add_info(infos, info, s * self.G + k)
        return self._obs.copy(), infos

    def step(self, actions):
        acts = np.asarray(actions).reshape(-1)
        for s, pipe in enumerate(self._pipes):
            pipe.send(("step", acts[s * self.G:(s + 1) * self.G]))
        rew, te, tr, infos = [], [], [], {}
        for s in range(self.S):
            r, a, b, inf = self._recv(s)
            rew += list(r)
            te += list(a)
            tr += list(b)
            for k, info in enumerate(inf):
                infos = self._add_info(infos, info, s * self.G + k)
        return (self._obs.copy(), np.array(rew, dtype=np.float64), np.array(te, dtype=np.bool_),
                np.array(tr, dtype=np.bool_), infos)

    def call(self, name: str, *args, **kwargs):
        for pipe in self._pipes:
            pipe.send(("call", (name, args, kwargs)))
        out = []
        for s in range(self.S):
            out += list(self._recv(s))
        return tuple(out)

    def get_attr(self, name: str):
        return self.call(name)

    def stats(self) -> List[dict]:
        for pipe in self._pipes:
            pipe.send(("stats", None))
        return [self._recv(s) for s in range(self.S)]

    def close(self, terminate: bool = False, **kwargs):
        if getattr(self, "closed", True) and not terminate:
            return
        self.closed = True
        for s, pipe in enumerate(self._pipes):
            try:
                if not terminate:
                    pipe.send(("close", None))
                    pipe.recv()
            except Exception:
                pass
        for p in self._procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
        try:
            self._obs = None
            self._shm.close()
            self._shm.unlink()
        except Exception:
            pass

    def close_extras(self, **kwargs):
        self.close()


class InProcessShard:
    """The shard protocol in this process (tests): one BatchedPolybotsVecEnv with explicit per-slot seeds."""

    def __init__(self, G: int, offset: int = 0, **kwargs):
        from pol_env.Tribes.py.batched.vector_env import make_vec_env
        self.env = make_vec_env(G, **kwargs)
        self.offset = offset

    def reset(self, seeds, options=None):
        return self.env.reset_per_slot(seeds, options)

    def step(self, actions):
        return self.env.step_per_slot(actions)
