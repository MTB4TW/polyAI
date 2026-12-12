"""MultiGameVectorEnv: N = W x M training envs in W worker processes (batched pipeline M1, `--env-backend multigame`).

Scheduling only. Worker w runs games w*M .. w*M+M-1 (`pol_env/Tribes/py/polybots_multigame.py`) one after
another, and column i of every returned array is game i = w*M + g, exactly the column AsyncVectorEnv(N) would
use. The env_fns are ppo.py's own thunks (CompactLegalInfoWrapper and SharedInfoRowWrapper included), reset seeds
stay seed + i, autoreset is SAME_STEP per game, and the parent rebuilds the batched infos column by column with
VectorEnv._add_info, so for the same actions every returned value is byte-identical to AsyncVectorEnv's
(gate P1, `pol_env/Tribes/py/tests/test_multigame_parity.py`).

What the parent does mirrors AsyncVectorEnv.__init__ on purpose, including building and closing one dummy env from
env_fns[0] in the trainer process: ppo.py's thunk draws its start-up jitter from Python's `random`, so skipping it
would change the trainer's RNG state and break T0 (bitwise training equivalence with the async backend).

Per-step timing (opt-in diagnostics, never logged by default): `last_step_wall_s` and `last_worker_busy_s`
(seconds each worker spent inside env.step/env.reset in the last call). Barrier efficiency of a step is
sum(busy) / (W * wall).
"""
from __future__ import annotations

import multiprocessing
import os
import time
from copy import deepcopy
from typing import Any, Callable, Optional, Sequence

import numpy as np
from gymnasium import logger
from gymnasium.vector.utils import (
    CloudpickleWrapper,
    batch_space,
    clear_mpi_env_vars,
    concatenate,
    create_empty_array,
    create_shared_memory,
    iterate,
    read_from_shared_memory,
)
from gymnasium.vector.vector_env import AutoresetMode, VectorEnv

from pol_env.Tribes.py.polybots_multigame import multigame_worker_main

GAMES_PER_WORKER_ENV_VAR = "POLYVISION_GAMES_PER_WORKER"


def worker_layout(num_envs: int, games_per_worker: int) -> tuple:
    """(W, M) for N = num_envs columns and M = games_per_worker; N must equal W * M exactly."""
    n, m = int(num_envs), int(games_per_worker)
    if m < 1:
        raise ValueError(f"games_per_worker must be >= 1 (got {m})")
    if n < 1 or n % m != 0:
        raise ValueError(f"multigame needs num_envs to be a multiple of games_per_worker: {n} envs, {m} per worker")
    return n // m, m


class MultiGameVectorEnv(VectorEnv):
    """Same API, column order and info layout as gymnasium's AsyncVectorEnv(env_fns, context="spawn",
    autoreset_mode=SAME_STEP), with W = len(env_fns) / games_per_worker worker processes."""

    def __init__(self, env_fns: Sequence[Callable], games_per_worker: int, *, shared_memory: bool = True,
                 copy: bool = True, context: Optional[str] = "spawn", daemon: bool = True):
        self.env_fns = list(env_fns)
        self.num_envs = len(self.env_fns)
        self.num_workers, self.games_per_worker = worker_layout(self.num_envs, games_per_worker)
        self.shared_memory = bool(shared_memory)
        self.copy = bool(copy)
        self.autoreset_mode = AutoresetMode.SAME_STEP
        self.observation_mode = "same"

        # As AsyncVectorEnv: a dummy env for the metadata and spaces (and the same parent-side side effects).
        dummy_env = self.env_fns[0]()
        self.metadata = dummy_env.metadata
        self.metadata["autoreset_mode"] = self.autoreset_mode
        self.render_mode = dummy_env.render_mode
        self.single_action_space = dummy_env.action_space
        self.action_space = batch_space(self.single_action_space, self.num_envs)
        self.single_observation_space = dummy_env.observation_space
        self.observation_space = batch_space(self.single_observation_space, self.num_envs)
        dummy_env.close()
        del dummy_env

        ctx = multiprocessing.get_context(context)
        if self.shared_memory:
            _obs_buffer = create_shared_memory(self.single_observation_space, n=self.num_envs, ctx=ctx)
            self.observations = read_from_shared_memory(self.single_observation_space, _obs_buffer, n=self.num_envs)
        else:
            _obs_buffer = None
            self.observations = create_empty_array(self.single_observation_space, n=self.num_envs, fn=np.zeros)

        M = self.games_per_worker
        self.parent_pipes, self.processes = [], []
        with clear_mpi_env_vars():
            for w in range(self.num_workers):
                parent_pipe, child_pipe = ctx.Pipe()
                process = ctx.Process(
                    target=multigame_worker_main,
                    name=f"Worker<{type(self).__name__}>-{w}",
                    args=(w, CloudpickleWrapper(self.env_fns[w * M:(w + 1) * M]), child_pipe, parent_pipe,
                          _obs_buffer, w * M, M),
                )
                self.parent_pipes.append(parent_pipe)
                self.processes.append(process)
                process.daemon = daemon
                process.start()
                child_pipe.close()

        self._pending = None
        self.closed = False
        self.last_step_wall_s = 0.0
        self.last_worker_busy_s = np.zeros(self.num_workers, dtype=np.float64)
        self._check_spaces()

    # -- plumbing ---------------------------------------------------------------------------------------------

    def _assert_is_running(self):
        if self.closed:
            from gymnasium.error import ClosedEnvironmentError

            raise ClosedEnvironmentError(f"Trying to operate on `{type(self).__name__}`, after a call to `close()`.")

    def _recv_all(self):
        """One reply per worker; re-raise the first worker error after reading every reply."""
        results, errors = [], []
        for w, pipe in enumerate(self.parent_pipes):
            payload, ok = pipe.recv()
            if not ok:
                errors.append(pipe.recv())
                results.append(None)
            else:
                results.append(payload)
        if errors:
            for index, _t, _v, trace in errors:
                logger.error(f"Received the following error from Worker-{index} - Shutting it down")
                logger.error(f"{trace}")
            for index, _t, _v, _trace in errors:
                self.parent_pipes[index].close()
            index, exctype, value, _trace = errors[-1]
            self._broken = True
            raise exctype(value)
        return results

    def _split(self, values):
        M = self.games_per_worker
        return [list(values[w * M:(w + 1) * M]) for w in range(self.num_workers)]

    def _check_spaces(self):
        for pipe in self.parent_pipes:
            pipe.send(("_check_spaces", (self.observation_mode, self.single_observation_space,
                                         self.single_action_space)))
        results = [r for per_worker in self._recv_all() for r in per_worker]
        same_obs, same_act = zip(*results, strict=True)
        if not all(same_obs):
            raise RuntimeError("MultiGameVectorEnv: some sub-environments' observation spaces are not equivalent.")
        if not all(same_act):
            raise RuntimeError(f"Some environments have an action space different from `{self.single_action_space}`.")

    def _gather_obs(self, per_worker_obs):
        if self.shared_memory:
            return
        flat = [o for chunk in per_worker_obs for o in chunk]
        self.observations = concatenate(self.single_observation_space, flat, self.observations)

    # -- VectorEnv API ----------------------------------------------------------------------------------------

    def reset(self, *, seed: int | Sequence[Optional[int]] | None = None, options: Optional[dict] = None):
        self.reset_async(seed=seed, options=options)
        return self.reset_wait()

    def reset_async(self, seed: int | Sequence[Optional[int]] | None = None, options: Optional[dict] = None):
        self._assert_is_running()
        if self._pending is not None:
            raise RuntimeError(f"reset_async while waiting for a pending `{self._pending}`")
        if seed is None:
            seed = [None for _ in range(self.num_envs)]
        elif isinstance(seed, int):
            seed = [seed + i for i in range(self.num_envs)]
        assert len(seed) == self.num_envs, (
            f"If seeds are passed as a list the length must match num_envs={self.num_envs} but got length={len(seed)}."
        )
        mask = None
        if options is not None and "reset_mask" in options:
            reset_mask = options.pop("reset_mask")
            assert isinstance(reset_mask, np.ndarray) and reset_mask.shape == (self.num_envs,) \
                and reset_mask.dtype == np.bool_ and np.any(reset_mask), "bad options['reset_mask']"
            mask = [bool(x) for x in reset_mask]
        self._t_sent = time.perf_counter()
        seeds_w = self._split(seed)
        masks_w = self._split(mask) if mask is not None else [None] * self.num_workers
        for pipe, s, m in zip(self.parent_pipes, seeds_w, masks_w, strict=True):
            pipe.send(("reset", (s, options, m)))
        self._pending = "reset"

    def reset_wait(self, timeout: Optional[float] = None):
        self._assert_is_running()
        if self._pending != "reset":
            raise RuntimeError("reset_wait without a pending reset_async")
        self._pending = None
        results = self._recv_all()
        infos = {}
        i = 0
        for _obs, chunk_infos, _busy in results:
            for info in chunk_infos:
                infos = self._add_info(infos, info, i)
                i += 1
        self._gather_obs([r[0] for r in results])
        self.last_step_wall_s = time.perf_counter() - self._t_sent
        self.last_worker_busy_s = np.asarray([r[2] for r in results], dtype=np.float64)
        return (deepcopy(self.observations) if self.copy else self.observations), infos

    def step(self, actions):
        self.step_async(actions)
        return self.step_wait()

    def step_async(self, actions):
        self._assert_is_running()
        if self._pending is not None:
            raise RuntimeError(f"step_async while waiting for a pending `{self._pending}`")
        self._t_sent = time.perf_counter()
        iter_actions = list(iterate(self.action_space, actions))
        for pipe, chunk in zip(self.parent_pipes, self._split(iter_actions), strict=True):
            pipe.send(("step", chunk))
        self._pending = "step"

    def step_wait(self, timeout: Optional[float] = None):
        self._assert_is_running()
        if self._pending != "step":
            raise RuntimeError("step_wait without a pending step_async")
        self._pending = None
        results = self._recv_all()
        rewards, terminations, truncations, infos = [], [], [], {}
        i = 0
        for _obs, r, te, tr, chunk_infos, _busy in results:
            rewards.extend(r)
            terminations.extend(te)
            truncations.extend(tr)
            for info in chunk_infos:
                infos = self._add_info(infos, info, i)
                i += 1
        self._gather_obs([r[0] for r in results])
        self.last_step_wall_s = time.perf_counter() - self._t_sent
        self.last_worker_busy_s = np.asarray([r[5] for r in results], dtype=np.float64)
        return (
            deepcopy(self.observations) if self.copy else self.observations,
            np.array(rewards, dtype=np.float64),
            np.array(terminations, dtype=np.bool_),
            np.array(truncations, dtype=np.bool_),
            infos,
        )

    def call(self, name: str, *args: Any, **kwargs: Any) -> tuple:
        self._assert_is_running()
        for pipe in self.parent_pipes:
            pipe.send(("_call", (name, args, kwargs)))
        return tuple(r for per_worker in self._recv_all() for r in per_worker)

    def render(self):
        return self.call("render")

    def get_attr(self, name: str) -> tuple:
        return self.call(name)

    def set_attr(self, name: str, values):
        self._assert_is_running()
        if not isinstance(values, (list, tuple)):
            values = [values for _ in range(self.num_envs)]
        if len(values) != self.num_envs:
            raise ValueError("Values must be a list or tuple with length equal to the number of environments. "
                             f"Got `{len(values)}` values for {self.num_envs} environments.")
        for pipe, chunk in zip(self.parent_pipes, self._split(list(values)), strict=True):
            pipe.send(("_setattr", (name, chunk)))
        self._recv_all()

    def close_extras(self, timeout: Optional[float] = None, terminate: bool = False):
        if self._pending is not None and not terminate and not getattr(self, "_broken", False):
            try:  # as AsyncVectorEnv: finish the pending call before closing
                self._recv_all()
            except Exception:
                terminate = True
            self._pending = None
        if getattr(self, "_broken", False):
            terminate = True
        if terminate:
            for process in self.processes:
                if process.is_alive():
                    process.terminate()
        else:
            for pipe in self.parent_pipes:
                if pipe is not None and not pipe.closed:
                    try:
                        pipe.send(("close", None))
                    except (BrokenPipeError, OSError):
                        pass
            for pipe in self.parent_pipes:
                if pipe is not None and not pipe.closed:
                    try:
                        pipe.recv()
                    except (EOFError, OSError):
                        pass
        for pipe in self.parent_pipes:
            if pipe is not None:
                pipe.close()
        for process in self.processes:
            process.join(timeout)
            if process.is_alive():
                process.terminate()
                process.join()

    def __del__(self):
        if not getattr(self, "closed", True) and hasattr(self, "processes"):
            try:
                self.close(terminate=True)
            except Exception:
                pass


def games_per_worker_from(args) -> int:
    """--games-per-worker, else POLYVISION_GAMES_PER_WORKER, else 1."""
    value = getattr(args, "games_per_worker", 0) or 0
    if not value:
        value = int(os.environ.get(GAMES_PER_WORKER_ENV_VAR, "1") or 1)
    return int(value)


def build_multigame(args, env_fns):
    """vector_env_factory builder for `--env-backend multigame`."""
    combat = (str(os.environ.get("POLYVISION_PHASE", "1")).strip() == "2"
              or str(os.environ.get("POLYVISION_COMBAT_MODE", "0")).strip().lower() in ("1", "true"))
    if not combat:
        raise SystemExit("--env-backend multigame is combat-only (set POLYVISION_COMBAT_MODE=1 / POLYVISION_PHASE=2); "
                         "Phase 1 keeps the async backend")
    M = games_per_worker_from(args)
    if bool(getattr(args, "overlap_rollout", False)):
        from py_rl.cleanrl.cleanrl.overlapped_vector_env import OverlappedVectorEnv, split_sizes

        try:
            layouts = [worker_layout(half, M) for half in split_sizes(len(env_fns))]
        except ValueError as exc:
            raise SystemExit(f"--env-backend multigame --overlap-rollout: each half needs a multiple of M: {exc}")
        print(f"[MULTIGAME] --overlap-rollout: halves of {[w * m for w, m in layouts]} envs, "
              f"{[w for w, _ in layouts]} worker processes x {M} games each")
        return OverlappedVectorEnv(env_fns, lambda fns: MultiGameVectorEnv(fns, M))
    try:
        W, _ = worker_layout(len(env_fns), M)
    except ValueError as exc:
        raise SystemExit(f"--env-backend multigame: {exc}")
    print(f"[MULTIGAME] {len(env_fns)} envs in {W} worker processes x {M} games each")
    return MultiGameVectorEnv(env_fns, M)
