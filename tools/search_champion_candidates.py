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

    def __init__(self, move, plans: list, label: str):
        self._move, self.descs = move, []
        self.explored0 = self.explored = None  # our explored tiles in this candidate's world: first and last decision
        plans.append((label, self.descs, self))

    def move(self, turn, turns_ended):
        from tools import world_sampler as ws

        n = int((ws.planes(turn)["explored"] == 1).sum())
        self.explored0 = n if self.explored0 is None else self.explored0
        self.explored = n
        index = self._move(turn, turns_ended)
        self.descs.append(tuple(int(x) for x in np.asarray(turn.moves)[index][:5]))
        return index


# --macro-candidates N: the last N candidates (before the --champion-k ones) cycle through these sources
MACRO_SOURCES = ("research:0", "champion", "spend", "strike", "research:1", "temperature", "champion_sample",
                 "research:2", "research:3", "temperature")
STRIKE_REACH = 6  # a capital strike is tried when one of our units is this close to the enemy capital (Chebyshev)


def _cheb(a: int, b: int, size: int) -> int:
    return max(abs(a % size - b % size), abs(a // size - b // size))


class CapitalStrikeSeat:
    """A turn that drives at the enemy capital of the world it plays in (the world's capital: from our view plus the
    sampler's guess, never the real game): capture it if a move offers that, else attack next to it, else move the
    unit that gets closest to it (units within STRIKE_REACH); when none applies, the fallback policy plays the rest."""

    def __init__(self, fallback, fork, me: int):
        self.fallback, self.fork, self.me = fallback, fork, int(me)
        self.done = False

    def _capital(self):
        from tools import world_sampler as ws

        p = ws.planes(self.fork.other_turn())  # the world's enemy view (sampled world: fair); flat, as move tiles
        cap = np.flatnonzero(p["capital_of"] == 3 - self.me)
        return int(cap[0]) if len(cap) else None

    def move(self, turn, turns_ended):
        if not self.done:
            i = self._strike(turn)
            if i is not None:
                return i
            self.done = True
        return self.fallback.move(turn, turns_ended)

    def _strike(self, turn):
        cap = self._capital()
        if cap is None:
            return None
        size = int(turn.size)
        moves = np.asarray(turn.moves)
        kinds = sp.pe.move_kinds(turn)
        best, key = None, None
        for i, (kind, row) in enumerate(zip(kinds, moves)):
            s, t = int(row[1]), int(row[2])
            if kind == "Capture" and cap in (s, t):
                return i
            if kind == "Attack" and t >= 0 and _cheb(t, cap, size) <= 1:
                k = (0, _cheb(t, cap, size))
            elif kind == "Move" and s >= 0 and t >= 0 and _cheb(s, cap, size) <= STRIKE_REACH \
                    and _cheb(t, cap, size) < _cheb(s, cap, size):
                k = (1, _cheb(t, cap, size), _cheb(s, cap, size))
            else:
                continue
            if key is None or k < key:
                best, key = i, k
        return best


def make_class(champion_k: int, value_mode: str = "off", value_range=(-1.0, 1.0), belief=None,
               belief_parts=("units", "capital"), macro: int = 0, macro_temperature: float = 2.0, macro_sources=None,
               scout: float = 0.0, scout_turns: int = 8):
    sources = tuple(macro_sources) if macro_sources else MACRO_SOURCES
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
            self.macro = min(int(macro), self.k - 1 - self.champion_k)
            params = ch.load_params()
            self.ch_argmax = ch.ChampionPolicy(params)
            self.ch_sample = ch.ChampionPolicy(params, sample=True)
            self.ch_memory = ch.Memory()
            self._forks = None
            self.counts.update({"champion_candidates": 0, "chose_champion": 0, "chose_champion_only": 0,
                                "macro_candidates": 0, "chose_macro_only": 0})
            for src in set(MACRO_SOURCES):
                self.counts[f"macro_chose_{src.split(':')[0]}"] = 0
            self._plans = []
            self.scout, self.scout_turns = float(scout), int(scout_turns)
            if self.scout and getattr(self, "halving", None):
                raise SystemExit("--scout does not combine with --halving")
            self.counts.update({"scout_plans": 0, "scout_mismatch": 0, "scout_revealed": 0, "scout_chosen_revealed": 0})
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
            m0 = self.k - self.champion_k - self.macro
            if self.macro and m0 <= k < self.k - self.champion_k:
                return self._macro_seat(k, sources[(k - m0) % len(sources)])
            if not self._is_champion(k):
                return _Recorded(super()._candidate_seat(k).move, self._plans, "policy")
            self.counts["champion_candidates"] += 1
            policy = self.ch_argmax if k == self.k - self.champion_k else self.ch_sample
            seat = ch.ChampionSeat(policy)
            seat.memory = copy.deepcopy(self.ch_memory)
            fork = self._forks[k * self.worlds + k % self.worlds]
            return _Recorded(lambda turn, te: seat.move(turn, fork.other_turn(), ch.progression_row(fork),
                                                        ch._output_row(fork, "city_work")), self._plans, "champion")

        def _argmax_seat(self):
            return sp.pe.PolicySeat(self.encoder.copy(), self._act(True))

        def _hot_seat(self):
            return sp.pe.PolicySeat(self.encoder.copy(), self._temperature_act(macro_temperature))

        def _temperature_act(self, temperature):
            def act(vec, ids, valid, feats):
                self.snap.deterministic, self.snap.temperature = False, float(temperature)
                try:
                    return self.snap.act(vec, ids, valid, feats)
                finally:
                    self.snap.temperature = 1.0
            return act

        def _macro_seat(self, k, src):
            """Candidate k from a macro source: research-then-argmax (one per affordable tech, cheapest first),
            all-in unit production then argmax, a capital strike, the champion playing our tribe, or our policy at
            a higher temperature."""
            self.counts["macro_candidates"] += 1
            fork = self._forks[k * self.worlds + k % self.worlds]
            name, _, j = src.partition(":")
            if name == "research":
                seat = sp.StructuredSeat(self._argmax_seat(), "research", int(j))
            elif name == "spend":
                seat = sp.StructuredSeat(self._argmax_seat(), "spend", 0)
            elif name == "strike":
                seat = CapitalStrikeSeat(self._argmax_seat(), fork, self._me)
            elif name == "temperature":
                seat = self._hot_seat()
            else:  # champion, champion_sample
                cs = ch.ChampionSeat(self.ch_argmax if name == "champion" else self.ch_sample)
                cs.memory = copy.deepcopy(self.ch_memory)
                return _Recorded(lambda turn, te: cs.move(turn, fork.other_turn(), ch.progression_row(fork),
                                                          ch._output_row(fork, "city_work")), self._plans, name)
            return _Recorded(seat.move, self._plans, name)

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
            scouting = self.scout > 0 and int(view.turns_ended[self._me]) <= self.scout_turns
            if scouting:  # the base scores each distinct candidate (first of its moves) once, in candidate order
                bonuses, agg = [], self.world_agg

                def world_agg(scores):
                    if not bonuses:
                        seen = set()
                        for _, d, rec in self._plans:
                            key = tuple(d)
                            if key not in seen:
                                seen.add(key)
                                r = 0 if rec.explored is None else rec.explored - rec.explored0
                                bonuses.append(self.scout * r)
                                self.counts["scout_revealed"] += r
                        bonuses.reverse()
                    return agg(scores) + (bonuses.pop() if bonuses else 0.0)

                self.world_agg = world_agg
            try:
                super()._plan_worlds(view)
            finally:
                if scouting:
                    self.world_agg = agg
                    self.counts["scout_plans"] += 1
                    self.counts["scout_mismatch"] += int(len(bonuses) > 0)
            self._forks = None
            chosen = tuple(self.queue)
            if scouting:
                rec = next((r for _, d, r in self._plans if tuple(d) == chosen), None)
                if rec is not None and rec.explored is not None:
                    self.counts["scout_chosen_revealed"] += rec.explored - rec.explored0
            labels = {c for c, d, _ in self._plans if tuple(d) == chosen}
            ours = "policy" in labels
            theirs = bool(labels & {"champion", "champion_sample"})
            self.counts["chose_champion"] += int(theirs)
            self.counts["chose_champion_only"] += int(theirs and not ours)
            if not ours and labels:
                macro_labels = {c for c in labels if c.split(":")[0] in {m.split(":")[0] for m in MACRO_SOURCES}}
                self.counts["chose_macro_only"] += int(self.macro > 0 and bool(macro_labels))
                for c in macro_labels:  # a turn several sources proposed counts for each
                    self.counts[f"macro_chose_{c.split(':')[0]}"] += 1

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
    macro = pop("--macro-candidates", 0, int)
    macro_temperature = pop("--macro-temperature", 2.0, float)
    macro_sources = pop("--macro-sources", None)
    macro_sources = tuple(macro_sources.split(",")) if macro_sources else None
    scout = pop("--scout", 0.0, float)  # lambda per newly explored tile in the candidate's turn (our view)
    scout_turns = pop("--scout-turns", 8, int)
    belief_impl = pop("--belief-impl", "native")
    belief = pop("--belief", None) if belief_impl == "subclass" else None
    belief_parts = tuple(pop("--belief-parts", "units,capital").split(","))
    if value_mode not in ("off", "only", "mix"):
        raise SystemExit("--champion-value off | only | mix")
    if champion_k > 0 or value_mode != "off" or belief or macro or scout:
        sp.TurnSearchSeat = make_class(champion_k, value_mode, value_range, belief, belief_parts, macro,
                                       macro_temperature, macro_sources, scout, scout_turns)
        label = sp.search_label
        extra = ([f"{champion_k} of K candidates from the champion playing our tribe"] if champion_k else []) + (
            [f"score: the champion's value of our view ({value_mode}, range {value_range} -> loss..win)"]
            if value_mode != "off" else []) + (
            [f"sampled worlds from the learned belief {belief} ({','.join(belief_parts)})"] if belief else []) + (
            [f"{macro} macro candidates ({', '.join((macro_sources or MACRO_SOURCES)[:macro])}; temperature "
             f"{macro_temperature})"]
            if macro else []) + (
            [f"scouting bonus {scout} per newly explored tile on our turns <= {scout_turns}"] if scout else [])

        def search_label(args):  # say so in every output folder's label
            return "; ".join([label(args)] + extra)

        sp.search_label = search_label
    sp.main(argv)


if __name__ == "__main__":
    main()
