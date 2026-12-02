#!/usr/bin/env python
"""Sampled-world turn search (tools/search_polybots.py --worlds) where some of the K candidate turns come from
kevinz917's champion (tools/kevinz_bot/champion.py) playing our tribe, instead of from our checkpoint.

    PYTHONPATH=<patched engine_fast> KEVINZ_BOT_SRC=... python tools/search_champion_candidates.py \
        --champion-k 8 <every tools/search_polybots.py flag>

Candidates K - champion-k .. K - 1 are the champion's: the first argmax, the rest sampled. The critic scores them
like any other candidate. The champion's memory (rewards, temples, monuments, resources under improvements) is
kept from our own real views and moves, and each candidate plays on a copy of it. Pair with the same search
without --champion-k (same flags, same seeds).

polybots diagnostic (not canonical). The candidates read only the sampled world (our own view plus samples), so
the search stays fair; it is as fair as the search it extends.
"""

from __future__ import annotations

import copy
import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import search_polybots as sp  # noqa: E402
from tools.kevinz_bot import champion as ch  # noqa: E402


class _Recorded:
    """A candidate's seat that remembers the moves it played (to tell which candidate the search chose)."""

    def __init__(self, move, plans: list, champion: bool):
        self._move, self.descs = move, []
        plans.append((champion, self.descs))

    def move(self, turn, turns_ended):
        index = self._move(turn, turns_ended)
        self.descs.append(tuple(int(x) for x in np.asarray(turn.moves)[index][:5]))
        return index


def make_class(champion_k: int):
    base = sp.TurnSearchSeat

    class ChampionCandidateSearch(base):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            if not self.worlds:
                raise SystemExit("--champion-k needs --worlds (the fair search)")
            self.champion_k = min(int(champion_k), self.k - 1)  # candidate 0 stays our argmax
            params = ch.load_params()
            self.ch_argmax = ch.ChampionPolicy(params)
            self.ch_sample = ch.ChampionPolicy(params, sample=True)
            self.ch_memory = ch.Memory()
            self._forks = None
            self.counts.update({"champion_candidates": 0, "chose_champion": 0, "chose_champion_only": 0})
            self._plans = []

        def reset(self, seed=0):
            super().reset(seed)
            self.ch_memory = ch.Memory()
            self.ch_sample.rng = np.random.default_rng(int(seed) * 104_729 + 3)

        def _is_champion(self, k):
            return k >= self.k - self.champion_k

        def _world_forks(self, view, worlds):
            self._forks = super()._world_forks(view, worlds)
            return self._forks

        def _candidate_seat(self, k):
            if self._forks is None:  # outside a plan (unplanned moves): our argmax
                return super()._candidate_seat(k)
            if not self._is_champion(k):
                return _Recorded(super()._candidate_seat(k).move, self._plans, False)
            self.counts["champion_candidates"] += 1
            policy = self.ch_argmax if k == self.k - self.champion_k else self.ch_sample
            seat = ch.ChampionSeat(policy)
            seat.memory = copy.deepcopy(self.ch_memory)
            fork = self._forks[k * self.worlds + k % self.worlds]
            return _Recorded(lambda turn, te: seat.move(turn, fork.other_turn(), ch.progression_row(fork),
                                                        ch._output_row(fork, "city_work")), self._plans, True)

        def _plan_worlds(self, view):
            self._plans = []
            super()._plan_worlds(view)
            self._forks = None
            chosen = tuple(self.queue)
            ours = any(tuple(d) == chosen for c, d in self._plans if c is False)
            theirs = any(tuple(d) == chosen for c, d in self._plans if c is True)
            self.counts["chose_champion"] += int(theirs)
            self.counts["chose_champion_only"] += int(theirs and not ours)

        def _move_worlds(self, view):
            turn = view.turn()
            kinds = {int(v): str(k) for k, v in turn.names["kinds"].items()}
            game_turn = int(turn.scalars[list(turn.names["scalar_fields"]).index("turn")])
            self.ch_memory.see(ch._planes(turn), game_turn, np.asarray(turn.moves), kinds)
            index = super()._move_worlds(view)
            self.ch_memory.played(np.asarray(turn.moves)[index], kinds, game_turn)
            return index

    return ChampionCandidateSearch


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    champion_k = 0
    if "--champion-k" in argv:
        i = argv.index("--champion-k")
        champion_k = int(argv[i + 1])
        del argv[i:i + 2]
    if champion_k > 0:
        sp.TurnSearchSeat = make_class(champion_k)
        label = sp.search_label

        def search_label(args):  # say so in every output folder's label
            return f"{label(args)}; {champion_k} of K candidates from the champion playing our tribe"

        sp.search_label = search_label
    sp.main(argv)


if __name__ == "__main__":
    main()
