"""Numerical-precision helpers for the trainer (M0a of the batched pipeline)."""
from __future__ import annotations

import contextlib

import torch


@contextlib.contextmanager
def no_tf32(enabled: bool = True):
    """TF32 off for CUDA matmuls and cuDNN convolutions inside the block; the previous settings are restored.

    Used around the rollout forwards and the old-logprob recompute (--old-logprob-recompute-mode grouped), so the
    two compute the same numbers; never around the update. On the CPU and MPS these flags have no effect.
    enabled=False makes it a no-op (the default rollout path)."""
    if not enabled:
        yield
        return
    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul
        torch.backends.cudnn.allow_tf32 = prev_cudnn
