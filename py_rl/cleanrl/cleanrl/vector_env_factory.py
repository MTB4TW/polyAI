"""Vector-env backends for ppo.py (--env-backend), so later backends plug in without editing ppo.py again.

`async` (the default) is the vector env ppo.py has always built: gymnasium's AsyncVectorEnv with spawned workers
and same-step autoreset, or with --overlap-rollout the two-half OverlappedVectorEnv. A later backend (for example
a multi-game vector env, batched-pipeline M1) registers itself with register_backend(name, builder), where
builder(args, env_fns) returns a vector env with the same interface (reset/step/call/close,
single_observation_space, single_action_space, num_envs).
"""
from __future__ import annotations

from typing import Callable, Dict

import gymnasium as gym

DEFAULT_BACKEND = "async"


def make_async_vector_env(env_fns, overlap_rollout=False):
    """ppo.py's make_training_vector_env, unchanged."""
    if overlap_rollout:
        from py_rl.cleanrl.cleanrl.overlapped_vector_env import OverlappedVectorEnv
        return OverlappedVectorEnv(env_fns, make_async_vector_env)
    # PPO expects each returned observation to be ready for a policy action.
    # NEXT_STEP returns a terminal observation first and ignores the next action.
    return gym.vector.AsyncVectorEnv(
        env_fns, context="spawn", autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )


def _build_async(args, env_fns):
    return make_async_vector_env(env_fns, overlap_rollout=bool(getattr(args, "overlap_rollout", False)))


def _build_batched(args, env_fns):
    """Batched-pipeline M2: one in-process slot-machine shard (combat on polybots only; opt-in)."""
    from pol_env.Tribes.py.batched.vector_env import build_from_args
    return build_from_args(args, env_fns)


def _build_multigame(args, env_fns):
    """Batched-pipeline M1 (opt-in, combat only): W worker processes x M games (--games-per-worker)."""
    from py_rl.cleanrl.cleanrl.multigame_vector_env import build_multigame
    return build_multigame(args, env_fns)


_BACKENDS: Dict[str, Callable] = {
    DEFAULT_BACKEND: _build_async,
    "batched": _build_batched,
    "multigame": _build_multigame,
}


def register_backend(name: str, builder: Callable, *, replace: bool = False) -> None:
    """Register builder(args, env_fns) -> vector env under --env-backend NAME."""
    name = str(name).strip().lower()
    if name in _BACKENDS and not replace:
        raise ValueError(f"vector env backend {name!r} is already registered")
    _BACKENDS[name] = builder


def available_backends():
    return sorted(_BACKENDS)


def make(backend: str, args, env_fns):
    """The training vector env for --env-backend `backend`."""
    key = str(backend or DEFAULT_BACKEND).strip().lower()
    if key not in _BACKENDS:
        raise SystemExit(f"--env-backend {backend!r} is not available (known: {', '.join(available_backends())})")
    return _BACKENDS[key](args, env_fns)
