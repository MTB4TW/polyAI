"""Large per-step info arrays through shared memory instead of the vector env's pipes (ppo.py --shm-privileged-obs).

With --privileged-critic every env step returns info["privileged_obs"], 6,695 float32 values (27 KB), which is nine
tenths of what a polybots step pickles through its worker's pipe. With this option each env worker keeps its own
shared-memory row: the wrapper copies the array there and the info carries only the segment's name. The trainer
attaches each segment once and reads the rows in place, so the values it gets are the same float32 values.

The row holds the latest write. Under Gymnasium's SAME_STEP autoreset the worker resets a finished game inside the
same step, so the row holds the reset state's array, which is what the top-level info (the reset info) would have
carried; the finished game's array (final_info) is not kept, and nothing reads it.
"""
from __future__ import annotations

import atexit
import os
from multiprocessing import shared_memory

import gymnasium as gym
import numpy as np

SHARED_ROW_SUFFIX = "_shm"
ENV_VAR = "POLYVISION_SHM_PRIVILEGED_OBS"


def shared_privileged_obs_enabled() -> bool:
    return str(os.environ.get(ENV_VAR, "0")).strip().lower() in ("1", "true", "yes", "on")


class SharedInfoRowWrapper(gym.Wrapper):
    """In the env worker: move info[key] (a 1-D array of fixed size) into this worker's shared-memory segment and
    put the segment's name in info[key + "_shm"]."""

    def __init__(self, env, key: str):
        super().__init__(env)
        self._key = str(key)
        self._shm = None
        self._row = None

    def _move(self, info):
        if not isinstance(info, dict) or self._key not in info:
            return info
        value = np.asarray(info[self._key])
        if value.ndim != 1 or value.dtype != np.float32:
            return info  # not the layout this path is for: let it travel through the pipe as before
        if self._row is None:
            self._shm = shared_memory.SharedMemory(create=True, size=max(1, value.nbytes))
            self._row = np.ndarray(value.shape, dtype=value.dtype, buffer=self._shm.buf)
        if value.shape != self._row.shape:
            return info
        self._row[:] = value
        out = {k: v for k, v in info.items() if k != self._key}
        # (name, length): the segment may be larger than asked for (page-rounded on macOS).
        out[self._key + SHARED_ROW_SUFFIX] = (self._shm.name, int(value.shape[0]))
        return out

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return obs, self._move(info)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, reward, terminated, truncated, self._move(info)

    def close(self):
        if self._shm is not None:
            self._row = None
            try:
                self._shm.close()
                self._shm.unlink()
            except (FileNotFoundError, BufferError):
                pass
            self._shm = None
        return super().close()


_ATTACHED: dict = {}


def _detach_all():
    for shm, _arr in _ATTACHED.values():
        try:
            shm.close()
        except BufferError:
            pass
    _ATTACHED.clear()


atexit.register(_detach_all)


def read_shared_rows(refs, dtype=np.float32) -> np.ndarray:
    """In the trainer: the current rows of the (name, length) segments, stacked (a copy: the workers overwrite them)."""
    rows = []
    for ref in refs:
        name, length = str(ref[0]), int(ref[1])
        if name not in _ATTACHED:
            shm = shared_memory.SharedMemory(name=name)
            _ATTACHED[name] = (shm, np.ndarray((shm.size // np.dtype(dtype).itemsize,), dtype=dtype, buffer=shm.buf))
        rows.append(_ATTACHED[name][1][:length])
    return np.stack(rows)
