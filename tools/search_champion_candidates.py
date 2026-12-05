#!/usr/bin/env python
"""Sampled-world turn search (tools/search_polybots.py --worlds) with kevinz917's champion (tools/kevinz_bot/champion.py)
as a proposer (--champion-k N: some of the K candidate turns come from it playing our tribe) and/or as the evaluator
(--champion-value only | mix: each world after the reply is scored with the champion's value head on our own view of
that world, mapped linearly from --champion-value-range LO,HI onto [loss value, win value]; mix = the mean of that
and the fog critic).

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
import time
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


def make_class(champion_k: int, value_mode: str = "off", value_range=(-1.0, 1.0), belief=None,
               belief_parts=("units", "capital")):
    base = sp.TurnSearchSeat
    lo, hi = (float(x) for x in value_range)

    class ChampionCandidateSearch(base):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            if not self.worlds:
                raise SystemExit("--champion-k / --champion-value / --belief need --worlds (the fair search)")
            if belief is not None:  # the learned belief over the hidden enemy (tools/belief_model.py)
                from tools.belief_model import Belief, belief_sampler_class

                rules_path = a[7] if len(a) > 7 else kw.get("rules_path")
                self.sampler = belief_sampler_class()(self.ef, self.size, rules_path, Belief(belief), belief_parts)
            self.champion_k = min(int(champion_k), self.k - 1)  # candidate 0 stays our argmax
            params = ch.load_params()
            self.ch_argmax = ch.ChampionPolicy(params)
            self.ch_sample = ch.ChampionPolicy(params, sample=True)
            self.ch_memory = ch.Memory()
            self._forks = None
            self.counts.update({"champion_candidates": 0, "chose_champion": 0, "chose_champion_only": 0})
            self._plans = []
            self.value_mode = value_mode
            self.ch_net = self.ch_argmax.net
            self._me = None
            if value_mode != "off" and self.fog_critic is None:
                raise SystemExit("--champion-value needs --fog-critic (only: for the scale; mix: averaged with it)")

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

        def _champion_values(self, forks):
            """The champion's value of each fork for us, from the view of the seat to move there (negated when
            that is the opponent), mapped linearly so that value_range -> [loss_value, win_value]."""
            boards, globs, signs = [], [], []
            for f in forks:
                turn = f.turn()
                v = ch.build_view(turn, f.other_turn(), copy.deepcopy(self.ch_memory), ch.progression_row(f),
                                  ch._output_row(f, "city_work"))
                b, g = ch.encode(v, int(turn.size))
                boards.append(b)
                globs.append(g)
                signs.append(1.0 if self._me is None or f.mover() == self._me else -1.0)
            with np.errstate(all="ignore"):
                _, _, value = self.ch_net.encode(np.stack(boards), np.stack(globs))
            x = np.clip((np.asarray(value, np.float64) * np.asarray(signs) - lo) / (hi - lo), 0.0, 1.0)
            return [float(self.loss_value + t * (self.win_value - self.loss_value)) for t in x]

        def _score_many(self, forks):
            if self.value_mode == "off" or not forks:
                return super()._score_many(forks)
            t0 = time.perf_counter()
            champ = self._champion_values(forks)
            self.timing["score"] += time.perf_counter() - t0
            if self.value_mode == "only":
                return champ
            return [(a + b) / 2 for a, b in zip(super()._score_many(forks), champ)]

        def _score(self, fork):
            if self.value_mode == "off":
                return super()._score(fork)
            return self._score_many([fork])[0]

        def _plan_worlds(self, view):
            self._me = view.mover()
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
    def pop(flag, default, cast=str):
        if flag not in argv:
            return default
        i = argv.index(flag)
        value = cast(argv[i + 1])
        del argv[i:i + 2]
        return value

    champion_k = pop("--champion-k", 0, int)
    value_mode = pop("--champion-value", "off")
    value_range = tuple(float(x) for x in pop("--champion-value-range", "-1,1").split(","))
    # --belief PATH goes to search_polybots' own hook (world_sampler's belief: capital, cities, units) unless
    # --belief-impl subclass asks for this file's BeliefSampler (capital and units only; the first H6 runs)
    belief_impl = pop("--belief-impl", "native")
    belief = pop("--belief", None) if belief_impl == "subclass" else None
    belief_parts = tuple(pop("--belief-parts", "units,capital").split(","))
    if value_mode not in ("off", "only", "mix"):
        raise SystemExit("--champion-value off | only | mix")
    if champion_k > 0 or value_mode != "off" or belief:
        sp.TurnSearchSeat = make_class(champion_k, value_mode, value_range, belief, belief_parts)
        label = sp.search_label
        extra = ([f"{champion_k} of K candidates from the champion playing our tribe"] if champion_k else []) + (
            [f"score: the champion's value of our view ({value_mode}, range {value_range} -> loss..win)"]
            if value_mode != "off" else []) + (
            [f"sampled worlds from the learned belief {belief} ({','.join(belief_parts)})"] if belief else [])

        def search_label(args):  # say so in every output folder's label
            return "; ".join([label(args)] + extra)

        sp.search_label = search_label
    sp.main(argv)


if __name__ == "__main__":
    main()
