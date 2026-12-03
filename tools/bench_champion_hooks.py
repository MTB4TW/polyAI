#!/usr/bin/env python
"""Run tools/search_champion_candidates.py with the champion's batched entry points patched in at run time: a
benchmark of the hooks the search could adopt (nothing here edits the search's own files).

    KEVINZ_BOT_SRC=... PYTHONPATH=<patched engine_fast> OMP_NUM_THREADS=1 POLYVISION_FAST_CHAMPION=1 \
        python tools/bench_champion_hooks.py --hooks -- <tools/search_champion_candidates.py flags>

--hooks replaces
- TurnSearchSeat._replies_lockstep (tools/search_polybots.py) by the same loop with one ChampionSeat.prepare_many
  call per step instead of one ChampionSeat.prepare per fork, and
- ChampionCandidateSearch._champion_values (tools/search_champion_candidates.py) by the same computation with
  champion.build_views / encode_views over the forks and Memory.copy() in place of copy.deepcopy.
Both give the same moves and values as the originals (champion.py's batched paths are bit-identical to its per-state
ones: tools/check_fast_champion.py check-champion), so a run with --hooks plays the same games. Without --hooks this
is search_champion_candidates.py unchanged. Diagnostic only.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import search_champion_candidates as scc  # noqa: E402
from tools import search_polybots as sp  # noqa: E402
from tools.kevinz_bot import champion as ch  # noqa: E402


def _replies_lockstep_batched(self, forks, me):
    """search_polybots.TurnSearchSeat._replies_lockstep, the forks of each step prepared in one call. The pairs are
    played in the original's order: first the forks capped or with nothing in the catalog (fork order), then the
    policy's moves (fork order)."""
    ab, pe = sp.ab, sp.pe
    t0 = time.perf_counter()
    if self._model_policy is None:
        self._model_policy = ch.ChampionPolicy(sample=False)
    policy = self._model_policy
    other = 3 - me
    seats = {f.slot: ch.ChampionSeat(policy=policy) for f in forks}
    this_turn = {f.slot: 0 for f in forks}
    for f in forks:
        f.reply_moves, f.reply_unit_moves, f.reply_hidden_unit_moves = [], 0, 0
    live = list(forks)
    while live:
        direct, batch, active, want = [], [], [], []
        order = {id(f): i for i, f in enumerate(live)}
        for f in live:
            if self.max_turns is not None and f.turns_ended[other] >= self.max_turns:
                continue
            active.append(f)
            if this_turn[f.slot] >= ab.MAX_DECISIONS_PER_TURN:
                direct.append((f, pe.end_turn_index(f.turn())))
                continue
            want.append(f)
        prepared_all = ch.ChampionSeat.prepare_many(
            [(seats[f.slot], f.turn(), f.other_turn(), ch.progression_row(f), ch._output_row(f, "city_work"))
             for f in want])
        for f, prepared in zip(want, prepared_all):
            if isinstance(prepared, int):
                direct.append((f, prepared))
            else:
                batch.append((f, f.turn(), prepared))
        pairs = sorted(direct, key=lambda p: order[id(p[0])])
        if batch:
            triples = policy.act_batch([b[2][1] for b in batch], [b[2][2] for b in batch],
                                       [b[2][3] for b in batch], self.size)
            for (f, turn, (v, _, _, cat)), triple in zip(batch, triples):
                pairs.append((f, seats[f.slot].finish(turn, v, cat, triple)))
        for f, index in pairs:
            if this_turn[f.slot] < ab.MAX_DECISIONS_PER_TURN:
                self._note_reply_move(f, index, other)
            f.reply_moves.append(int(index))
        kinds = self._step_forks(pairs) if pairs else []
        for (f, _), kind in zip(pairs, kinds):
            this_turn[f.slot] = 0 if kind == "EndTurn" else this_turn[f.slot] + 1
        live = [f for f in active if f.playing() and f.mover() == other]
    self.timing["reply"] += time.perf_counter() - t0
    return set(seats)


def _patch_values(cls, value_range):
    lo, hi = (float(x) for x in value_range)

    def _champion_values(self, forks):
        items, signs = [], []
        for f in forks:
            items.append((f.turn(), f.other_turn(), self.ch_memory.copy(), ch.progression_row(f),
                          ch._output_row(f, "city_work")))
            signs.append(1.0 if self._me is None or f.mover() == self._me else -1.0)
        views = ch.build_views(items)
        boards, globs = ch.encode_views(views, int(items[0][0].size))
        with np.errstate(all="ignore"):
            _, _, value = self.ch_net.encode(boards, globs)
        x = np.clip((np.asarray(value, np.float64) * np.asarray(signs) - lo) / (hi - lo), 0.0, 1.0)
        return [float(self.loss_value + t * (self.win_value - self.loss_value)) for t in x]

    cls._champion_values = _champion_values


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    hooks = "--hooks" in argv
    argv = [a for a in argv if a not in ("--hooks", "--")]
    if hooks:
        sp.TurnSearchSeat._replies_lockstep = _replies_lockstep_batched
        make_class = scc.make_class

        def patched_make_class(champion_k, value_mode="off", value_range=(-1.0, 1.0), *a, **kw):
            cls = make_class(champion_k, value_mode, value_range, *a, **kw)
            _patch_values(cls, value_range)
            return cls

        scc.make_class = patched_make_class
    scc.main(argv)


if __name__ == "__main__":
    main()
