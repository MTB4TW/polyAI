"""Per-slot persistent state as structure-of-arrays (frozen field list, plan section 3.4; filled in by M2).

Fields mirror the legacy env's per-game Python state (design_parity section 3.2). The semantics that are easy to
get wrong are fixed here so the slot machine and the kernels agree:

- `learner_dtt` (decisions this turn of the learner) resets only when the chosen action is END_TURN or the
  200-decision cap fires. The nothing-expressible auto EndTurn (polybots_env.py:1582-1589) does NOT reset it, so the
  counter carries into the next learner turn (plan E8).
- `opp_dtt` is reset at entry to every opponent turn (it is local to each `_play_opponent` call).
- `ghosts` int16[G,2,16,4] plus `ghost_n` int8[G,2]: polybots_extra/memory.py caps the list at MAX_GHOSTS = 16
  (plan E4); there is no overflow path.
- `pending_*`: the open learner row of each slot (row index, chosen (kind, src, dst, option, gid), the learner's
  tile copy at the decision for unit_exposed, the start obs / legal handles).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MAX_GHOSTS = 16
SEATS = 3          # index = seat id (1, 2); 0 unused
PENDING_FIELDS = ("kind", "src", "dst", "option", "gid")

PHASE_EMPTY, PHASE_OPPONENT, PHASE_LEARNER_READY, PHASE_DONE = 0, 1, 2, 3


@dataclass
class SlotState:
    G: int
    learner_seat: np.ndarray = field(init=False)     # int8[G]
    opp_kind: np.ndarray = field(init=False)         # int8[G] (OPP_KINDS index)
    snap_id: np.ndarray = field(init=False)          # int16[G], -1 none
    map_seed: np.ndarray = field(init=False)         # int64[G]
    tribes: np.ndarray = field(init=False)           # int8[G,2] (seat 1, seat 2)
    turns_ended: np.ndarray = field(init=False)      # int16[G,3]
    kills: np.ndarray = field(init=False)            # int16[G,3]
    decisions: np.ndarray = field(init=False)        # int32[G] learner decisions this game
    learner_dtt: np.ndarray = field(init=False)      # int16[G], E8 reset semantics
    opp_dtt: np.ndarray = field(init=False)          # int16[G], reset at every opponent turn entry
    unit_id: np.ndarray = field(init=False)          # int64[G,121] (_ids; -1 = the tile's own id)
    fresh: np.ndarray = field(init=False)            # int64[G]
    phase: np.ndarray = field(init=False)            # int8[G]
    pending_row: np.ndarray = field(init=False)      # int64[G], -1 none
    pending_action: np.ndarray = field(init=False)   # int32[G,5] PENDING_FIELDS
    pending_view: np.ndarray = field(init=False)     # int16[G,29,121] learner tiles at the decision
    ghosts: np.ndarray = field(init=False)           # int16[G,2,16,4]
    ghost_n: np.ndarray = field(init=False)          # int8[G,2]
    first_contact: np.ndarray = field(init=False)    # int16[G]
    episode: np.ndarray = field(init=False)          # int64[G]

    def __post_init__(self):
        G = int(self.G)
        z = lambda shape, dt, v=0: np.full(shape, v, dtype=dt)  # noqa: E731
        self.learner_seat, self.opp_kind, self.snap_id = z(G, np.int8), z(G, np.int8), z(G, np.int16, -1)
        self.map_seed, self.tribes = z(G, np.int64), z((G, 2), np.int8)
        self.turns_ended, self.kills = z((G, SEATS), np.int16), z((G, SEATS), np.int16)
        self.decisions, self.learner_dtt, self.opp_dtt = z(G, np.int32), z(G, np.int16), z(G, np.int16)
        self.unit_id, self.fresh = z((G, 121), np.int64, -1), z(G, np.int64)
        self.phase = z(G, np.int8, PHASE_EMPTY)
        self.pending_row, self.pending_action = z(G, np.int64, -1), z((G, len(PENDING_FIELDS)), np.int32)
        self.pending_view = z((G, 29, 121), np.int16)
        self.ghosts, self.ghost_n = z((G, 2, MAX_GHOSTS, 4), np.int16), z((G, 2), np.int8)
        self.first_contact, self.episode = z(G, np.int16, -1), z(G, np.int64)
