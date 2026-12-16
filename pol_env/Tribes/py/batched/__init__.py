"""Batched polybots training pipeline (opt-in, combat only; docs: the batched-pipeline plan, milestone M0b).

This package holds the frozen interfaces every later milestone codes against (`spec`, `engine_batch`,
`kernels`, `slot_state`, `rollout_store`, `scheduler`, `rng`). Nothing in the default training or evaluation path
imports it. Phase 1 must never see it, so importing it outside combat on polybots-engine is an error:

    POLYVISION_COMBAT_MODE=1 (or POLYVISION_PHASE=2) and POLYVISION_ENGINE=polybots

The legacy env (`polybots_env.py`, `polybots_extra`, `register_env.py`, ...) stays the oracle and is never edited.
"""

from __future__ import annotations

import os


def _combat_on_polybots(environ=None) -> bool:
    e = os.environ if environ is None else environ
    combat = (str(e.get("POLYVISION_PHASE", "1")).strip() == "2"
              or str(e.get("POLYVISION_COMBAT_MODE", "0")).strip().lower() in ("1", "true"))
    engine = str(e.get("POLYVISION_ENGINE", "") or "").strip().lower() == "polybots"
    return combat and engine


if not _combat_on_polybots():
    raise ImportError("pol_env.Tribes.py.batched is combat-only on polybots-engine: set POLYVISION_COMBAT_MODE=1 "
                      "(or POLYVISION_PHASE=2) and POLYVISION_ENGINE=polybots")
