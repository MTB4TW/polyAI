"""Numerical-precision helpers for the trainer (M0a of the batched pipeline)."""
from __future__ import annotations

import contextlib
import threading

import torch

# torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32 are process-wide. With
# --async-update the rollout forwards (main thread) and the old-logprob recompute (learner thread) can be inside
# no_tf32() at the same time, so a plain save/restore per block would race: one thread's exit could turn TF32
# back on under the other thread's forwards, or restore "off" for the rest of the run. Instead the blocks share
# one reference count: the first block to enter saves the flags and turns TF32 off, the last block to leave
# restores them. While any block is open TF32 is off for every thread.
_LOCK = threading.Lock()
_DEPTH = 0
_SAVED = None


def _enter():
    global _DEPTH, _SAVED
    with _LOCK:
        if _DEPTH == 0:
            _SAVED = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        _DEPTH += 1


def _exit():
    global _DEPTH, _SAVED
    with _LOCK:
        _DEPTH -= 1
        if _DEPTH == 0:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = _SAVED
            _SAVED = None


def tf32_off_depth() -> int:
    """Number of no_tf32() blocks currently open, across all threads (for tests)."""
    with _LOCK:
        return _DEPTH


@contextlib.contextmanager
def no_tf32(enabled: bool = True):
    """TF32 off for CUDA matmuls and cuDNN convolutions inside the block; the previous settings are restored when
    the last open block (in any thread) leaves.

    Used around the rollout forwards and the old-logprob recompute (--old-logprob-recompute-mode grouped), so the
    two compute the same numbers; the update itself is not wrapped. Thread-safe: concurrent blocks from the main
    (rollout) and learner (recompute) threads always see TF32 off. The flags are process-wide, so with
    --async-update, update kernels that the learner thread launches while a rollout block is open also run without
    TF32 (fp32, slower but not less accurate), and which update kernels do depends on timing, so threaded CUDA runs
    are not bitwise reproducible run to run. On the CPU and MPS these flags have no effect.
    enabled=False makes it a no-op (the default rollout path)."""
    if not enabled:
        yield
        return
    _enter()
    try:
        yield
    finally:
        _exit()
