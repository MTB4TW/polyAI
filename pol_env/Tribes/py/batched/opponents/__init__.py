"""Batched opponents for the slot machine (batched-pipeline plan M2).

- `champion_slots`: the numpy champion for many slots: `exact` (move_game per slot, the parity and evaluation
  mode), `batched` (one trunk + pooled/global pass over the batch, plan E1: not bit-exact by design) and
  `pairsafe` (bitwise equal to `exact`; M5h: `champion_fast` runs the trunk as one GEMM per conv over blocks of
  states and pooled/global/critic/heads as stacked matmuls, each selftested per network).
- `snapshot_pool`: league snapshots with one model per checkpoint shared by all slots and a torch Generator per
  slot: `batch1` (one forward per decision, exact), `stacked` (M5h, `snapshot_exact`: one batched forward per
  snapshot per round, bitwise equal to batch 1, ~3x cheaper per decision) and `grouped` (one forward per snapshot
  per round, padded to a common width; not bitwise, agreement with batch1 is measured, divergence D-4; slower than
  `stacked` on the Mac).
- rush stays the legacy per-slot `rush_move` (M6 ports it).

`deciders(modes)` returns the SlotMachine deciders for the non-exact modes.
"""

from __future__ import annotations

from typing import Callable, Dict


def deciders(modes: dict, pool=None) -> Dict[str, Callable]:
    out: Dict[str, Callable] = {}
    cm = str((modes or {}).get("champion", "exact"))
    if cm != "exact":
        from pol_env.Tribes.py.batched.opponents import champion_slots

        out["champion"] = champion_slots.decider(cm)
    sm = str((modes or {}).get("snapshot", "batch1"))
    if sm != "batch1":
        from pol_env.Tribes.py.batched.opponents import snapshot_pool

        out["snapshot"] = snapshot_pool.decider(sm, pool)
    return out
