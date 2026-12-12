"""Multi-game env workers (batched pipeline M1: scheduling only, opt-in through `--env-backend multigame`).

One worker process holds M unchanged envs (each built by its own env_fn, so each has its own engine Batch,
encoder, league and opponent state) and steps them one after another. The trainer's vector env
(`py_rl/cleanrl/cleanrl/multigame_vector_env.py`) runs W such workers, so N = W * M columns need W processes
instead of N, and the barrier at the end of every vector step waits for the slowest *sum of M games* instead of
the slowest single game, which smooths the tail (an end turn with a long opponent turn, a reset).

Nothing about a game changes: every env_fn is the same thunk AsyncVectorEnv would run in its own process, each
game keeps its own `CombatLeague` (sharing one per worker would change which opponents are drawn), and the
SAME_STEP autoreset below is gymnasium 1.x's `_async_worker` logic applied per game. Observations go into the
same gymnasium shared-memory block AsyncVectorEnv uses (column w*M + g); rewards, flags and the per-game info
dicts go through the worker's pipe exactly as AsyncVectorEnv sends them, so the parent can merge the infos
column by column with VectorEnv._add_info and get the dict AsyncVectorEnv would have built.

The `shm` argument is gymnasium's shared-memory observation buffer (`create_shared_memory(space, n=N)`), handed
to the worker at process start. That is what the plan's `shm_name` stands for: a named segment would need the
same layout and buys nothing here.
"""
from __future__ import annotations

import copy
import sys
import time
import traceback
from typing import Any, Callable, List, Optional, Sequence

import numpy as np

try:  # gymnasium >= 1.0
    from gymnasium.vector.vector_env import AutoresetMode
except Exception:  # pragma: no cover - older gymnasium has no SAME_STEP autoreset; M1 needs it
    AutoresetMode = None


class MultiGameWorker:
    """M envs stepped sequentially in one process; column of game g is `col_base + g`."""

    def __init__(self, M: int, env_fns: Sequence[Callable], shm_name: Any = None, *, col_base: int = 0,
                 observation_space=None):
        if int(M) != len(env_fns) or int(M) < 1:
            raise ValueError(f"MultiGameWorker: M={M} but {len(env_fns)} env_fns")
        self.M = int(M)
        self.col_base = int(col_base)
        self.shm = shm_name
        # Built in column order, as the N AsyncVectorEnv workers would each build theirs.
        self.envs = [fn() for fn in env_fns]
        self.observation_space = observation_space if observation_space is not None else self.envs[0].observation_space
        self.observations: List[Any] = [None] * self.M   # used only without shared memory
        # Seconds spent inside env.step/env.reset in the last command (the busy time used for barrier efficiency).
        self.last_busy_s = 0.0

    def _write_obs(self, g: int, observation):
        if self.shm is not None:
            from gymnasium.vector.utils import write_to_shared_memory

            write_to_shared_memory(self.observation_space, self.col_base + g, observation, self.shm)
            self.observations[g] = None
        else:
            self.observations[g] = observation

    def reset(self, seeds: Sequence[Optional[int]], options: Any = None,
              mask: Optional[Sequence[bool]] = None) -> list:
        """Reset game g with seeds[g]; returns the M reset infos. Every game gets its own copy of `options` (each
        AsyncVectorEnv worker unpickles its own). A False in `mask` is a no-op reset (AsyncVectorEnv's
        "reset-noop": the game is left alone and its info is {})."""
        infos = []
        busy = 0.0
        for g, env in enumerate(self.envs):
            if mask is not None and not bool(mask[g]):
                infos.append({})
                continue
            kwargs = {"seed": seeds[g], "options": copy.deepcopy(options)}
            t0 = time.perf_counter()
            observation, info = env.reset(**kwargs)
            busy += time.perf_counter() - t0
            self._write_obs(g, observation)
            infos.append(info)
        self.last_busy_s = busy
        return infos

    def step(self, actions: Sequence[Any]) -> tuple:
        """Step every game with its action, SAME_STEP autoreset per game (gymnasium's `_async_worker`).
        Writes the observations into the shared block; returns (rewards, terminations, truncations, infos),
        each a list of M values exactly as the AsyncVectorEnv workers would have sent them."""
        rewards, terms, truncs, infos = [], [], [], []
        busy = 0.0
        for g, env in enumerate(self.envs):
            t0 = time.perf_counter()
            observation, reward, terminated, truncated, info = env.step(actions[g])
            if terminated or truncated:
                reset_observation, reset_info = env.reset()
                info = {
                    "final_info": info,
                    "final_obs": observation,
                    **reset_info,
                }
                observation = reset_observation
            busy += time.perf_counter() - t0
            self._write_obs(g, observation)
            rewards.append(reward)
            terms.append(terminated)
            truncs.append(truncated)
            infos.append(info)
        self.last_busy_s = busy
        return rewards, terms, truncs, infos

    def call(self, name: str, args=(), kwargs=None) -> list:
        if name in ["reset", "step", "close", "_setattr", "_check_spaces"]:
            raise ValueError(f"Trying to call function `{name}` with `call`, use `{name}` directly instead.")
        out = []
        for env in self.envs:
            attr = env.get_wrapper_attr(name)
            out.append(attr(*args, **(kwargs or {})) if callable(attr) else attr)
        return out

    def set_attr(self, name: str, values: Sequence[Any]) -> None:
        for env, value in zip(self.envs, values, strict=True):
            env.set_wrapper_attr(name, value)

    def check_spaces(self, obs_mode, single_obs_space, single_action_space) -> list:
        from gymnasium.spaces.utils import is_space_dtype_shape_equiv

        out = []
        for env in self.envs:
            same_obs = (single_obs_space == env.observation_space if obs_mode == "same"
                        else is_space_dtype_shape_equiv(single_obs_space, env.observation_space))
            out.append((same_obs, single_action_space == env.action_space))
        return out

    def close(self) -> None:
        for env in self.envs:
            try:
                env.close()
            except Exception:  # close every game even if one fails
                traceback.print_exc()


def multigame_worker_main(index: int, env_fns_wrapper, pipe, parent_pipe, shm, col_base: int, M: int):
    """Process target: build a MultiGameWorker and serve the parent's commands until "close".

    Replies are (payload, True) or, on an exception, (None, False) followed by the error tuple on `pipe`
    (index, exception type, message, traceback): the parent re-raises it, as AsyncVectorEnv does."""
    parent_pipe.close()
    worker = None
    try:
        env_fns = env_fns_wrapper.fn if hasattr(env_fns_wrapper, "fn") else env_fns_wrapper
        worker = MultiGameWorker(M, list(env_fns), shm, col_base=col_base)
        while True:
            command, data = pipe.recv()
            if command == "reset":
                seeds, options, mask = data
                infos = worker.reset(seeds, options, mask)
                pipe.send(((worker.observations if shm is None else None, infos, worker.last_busy_s), True))
            elif command == "step":
                rewards, terms, truncs, infos = worker.step(data)
                pipe.send(((worker.observations if shm is None else None, rewards, terms, truncs, infos,
                            worker.last_busy_s), True))
            elif command == "_call":
                name, args, kwargs = data
                pipe.send((worker.call(name, args, kwargs), True))
            elif command == "_setattr":
                name, values = data
                worker.set_attr(name, values)
                pipe.send((None, True))
            elif command == "_check_spaces":
                pipe.send((worker.check_spaces(*data), True))
            elif command == "close":
                pipe.send((None, True))
                break
            else:
                raise RuntimeError(f"Received unknown command `{command}`.")
    except (KeyboardInterrupt, Exception):
        error_type, error_message, _ = sys.exc_info()
        trace = traceback.format_exc()
        try:
            pipe.send((None, False))
            pipe.send((index, error_type, error_message, trace))
        except Exception:
            pass
    finally:
        if worker is not None:
            worker.close()
