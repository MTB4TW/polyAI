#!/usr/bin/env python3
"""Within-turn search on polybots-engine (prototype): best of K sampled turns, scored by the privileged critic.

At the start of each of our turns the game is forked into K spare slots (engine_fast has no state copy, so each
fork is a reset with the game's seed followed by a replay of every move played; the engine is deterministic).
Fork 0 plays our turn with the policy's argmax, forks 1..K-1 sample from it. Each candidate turn is scored at its
last decision before EndTurn by

    phi(state) + V_privileged(state)

where phi is the combat reward's potential (the reward is the change in phi plus outcome and opt-in events, so
the turn's own shaped reward is phi(end) - phi(start), and phi(start) is the same for every candidate) and V is the
checkpoint's privileged critic (the value of the rest of the game). A candidate that wins scores +inf. The best
candidate's moves are then played in the real game.

With --reply, a candidate is instead scored after the opponent's whole reply turn, played in the fork by a copy of
the real opponent (champion_polybots, argmax, with its own copy of the game memory): phi + V at the start of our
next turn, +inf if we won and -inf if we lost. This catches turns that leave units or cities open to attack.

ORACLE: the forks run on the true game state and the privileged critic sees the whole board, so this search uses
hidden information (what lies under the fog, the opponent's units). Its results are an upper bound for what a fair
search could gain, a diagnostic only, and never a result for the arena.

With --worlds N the forks are instead N worlds sampled from our own view (tools/world_sampler.py; needs the engine
patch in tools/engine_patches/): no hidden information takes part, and the search reads the real game only through
world_sampler.OwnView. Each candidate is played in every world (its moves looked up by descriptor) and scored by the
mean over the worlds; the chosen plan is dropped and the turn planned again when the real game departs from it.

    python tools/search_polybots.py --model-path X.cleanrl_model --learner-tribe oumaji \
        --opponents champion_polybots rush --seeds 50 --k 8 --baseline outputs/evaluations/<plain eval>
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from pol_env.Tribes.py import polybots_env as pe  # noqa: E402
from tools import evaluate_polybots as ev  # noqa: E402

ab = pe.ab


class RecordingGame(pe.EngineGame):
    """EngineGame that remembers its reset arguments and every move index played, so it can be replayed."""

    def reset(self, seed, tribes, map_preset=1, mode=pe.MODE_MIGHT, action_limit=3000):
        super().reset(seed, tribes, map_preset, mode, action_limit)
        self.reset_args = (int(seed), [int(t) for t in tribes], int(map_preset), int(mode), int(action_limit))
        self.history = []

    def play(self, index):
        kind = super().play(index)
        self.history.append(int(index))
        return kind


class TurnSearchSeat:
    """Our checkpoint with a best-of-K turn search (see the module docstring). Plays through `move_game(game)`."""

    def __init__(self, snap, encoder, critic, reward_weights, horizon, ef, size, rules_path, k, check_replay=True,
                 reply=False, max_turns=None, fog_critic=None, reply_model="exact", writer=None, worlds=0,
                 max_replans=8, world_agg="mean", world_oracle=(), terminal="fixed", terminal_values=(100.0, -30.0),
                 replay_missing="skip", keep_argmax="never", replan_on="all", research_candidates=0,
                 spend_candidates=0, temperature=1.0, belief=None, phase_budget=None, deviation_candidates=0,
                 two_ply=False, extra_cycles=0, halving=None, turn_deadline=None, cap_fallback="argmax",
                 counter_candidates=0, tactical_candidates=0, tactical_all=None):
        import torch

        self.snap, self.encoder, self.critic = snap, encoder, critic
        self.reward = pe.CombatReward(reward_weights, horizon)
        self.ef, self.size, self.k = ef, int(size), int(k)
        # --worlds N: candidates are played in N worlds sampled from our own view (tools/world_sampler.py) instead
        # of forks of the true game; the search then reads the real game only through world_sampler.OwnView.
        self.worlds = int(worlds or 0)
        if self.worlds:
            from tools import world_sampler as ws

            if reply and reply_model != "champion":
                raise ValueError("--worlds needs --reply-model champion (the exact model reads the opponent's memory)")
            if writer is not None:
                raise ValueError("--record reads the true state; it is not available with --worlds")
            self.sampler = ws.WorldSampler(ef, size, rules_path, belief=belief)
            self.memory = ws.ViewMemory()
            self.win_value = float(reward_weights.get("win", 30.0))
            self.loss_value = float(reward_weights.get("loss", -10.0))
        # How a world that ended is scored. "fixed": the outcome reward (win 30, loss -10). "critic": constants on
        # the fog critic's own scale (default win 100, loss -30; the critic, phi + V, ranges from about -30 to 98 and
        # puts the last turn of won games near 80): with "fixed" a win ranks below ordinary positions and a loss
        # above them. (From the value researcher, claude/mission-value-ceda0a a1c7053.)
        if terminal not in ("fixed", "critic"):
            raise ValueError(f"terminal {terminal!r}")
        if self.worlds and terminal == "critic":
            self.win_value, self.loss_value = (float(v) for v in terminal_values)
        # replay_missing: a candidate move another world does not have is skipped ("skip", B1) or ends that
        # world's replay of the candidate there ("stop": the real game would replan at that point)
        # keep_argmax: "majority" plays the argmax candidate unless the best one beats it in most worlds
        # replan_on: replan when any part of our view departs from the world ("all", B1) or only units, cities and
        # stars ("decisions": newly seen terrain or resources do not drop the plan)
        if replay_missing not in ("skip", "stop") or keep_argmax not in ("never", "majority") \
                or replan_on not in ("all", "decisions"):
            raise ValueError("replay_missing skip|stop, keep_argmax never|majority, replan_on all|decisions")
        self.replay_missing, self.keep_argmax, self.replan_on = replay_missing, keep_argmax, replan_on
        # structured candidates (the policy almost never researches or spends): the last `research_candidates`
        # candidates open the turn with one research each (a different affordable tech, cheapest first), the
        # `spend_candidates` before them first train units while any Train is affordable; the policy plays the rest
        self.research_candidates, self.spend_candidates = int(research_candidates), int(spend_candidates)
        if self.research_candidates + self.spend_candidates >= self.k:
            raise ValueError("structured candidates must leave candidate 0 (the argmax) to the policy")
        self.two_ply = bool(two_ply)
        # rank 3: where the reply model kills one of our units after the argmax candidate, up to this many
        # duplicate candidates' slots are refilled with turns that open by attacking the attacker, moving the
        # threatened unit away from it, or retreating it toward our nearest city (the argmax policy plays the rest)
        self.counter_candidates = int(counter_candidates or 0)
        # H1: up to this many duplicate candidates' slots are refilled with the argmax policy's turn re-played with
        # attacks chosen from the engine's exact attack previews (TacticalSeat, one weighting per slot; slots past
        # the six weightings re-play a sampled policy turn with them)
        self.tactical_candidates = int(tactical_candidates or 0)
        # H1 arm TA: every policy candidate (argmax and sampled) plays through TacticalSeat with this weighting
        self.tactical_all = next((w for w in TACTICAL_WEIGHTINGS + TACTICAL_NOMASK if w["name"] == tactical_all), None) if tactical_all else None
        if tactical_all and self.tactical_all is None:
            raise ValueError(f"--tactical-all {tactical_all!r}: one of {[w['name'] for w in TACTICAL_WEIGHTINGS + TACTICAL_NOMASK]}")
        self.halving = tuple(int(x) for x in halving) if halving else None  # (two-ply survivors, deep survivors)
        # finals only: wall-clock seconds per turn; past it no deeper halving level and no further replan (the
        # best plan so far, else the argmax policy, plays on). Dev runs leave it None so games stay reproducible.
        self.turn_deadline = float(turn_deadline) if turn_deadline else None
        self._turn_t0 = time.perf_counter()
        # at the replan cap (or the deadline): "argmax" drops the plan for the argmax policy (as before); "plan" keeps
        # playing the current plan (the argmax policy only where its next move is not legal)
        if cap_fallback not in ("argmax", "plan"):
            raise ValueError(f"cap_fallback {cap_fallback!r}")
        self.cap_fallback = cap_fallback
        self.extra_cycles = int(extra_cycles)  # (our turn, reply) cycles after the first reply, before the score  # rank 7: score after our own next turn (argmax policy), not after the reply
        self.temperature = float(temperature)  # for the sampled candidates (k > 0): more varied turns
        self.max_replans = int(max_replans)
        self.world_agg = parse_world_agg(world_agg)
        # ORACLE ablation only: hidden components copied from the true state (`oracle_truth` is set by main)
        self.world_oracle = tuple(world_oracle or ())
        self.oracle_truth = None
        # phase_budget: [(first turn, last turn or None, K, worlds)], by our turns ended; each budget gets its own
        # batch (so later turns do not read the outputs of an opening-sized batch)
        self.phase_budget = list(phase_budget or [])
        self._rules_path, self._sims = rules_path, {}
        # deviation_candidates: candidates 1..N play the argmax turn except at one decision (candidate j: decision
        # j - 1), where they take the policy's second-ranked choice
        self.deviation_candidates = int(deviation_candidates)
        if self.phase_budget:
            if self.deviation_candidates >= min(b[2] for b in self.phase_budget):
                raise ValueError("deviation candidates must leave candidate 0 in every phase")
        elif self.deviation_candidates >= self.k:
            raise ValueError("deviation candidates must leave candidate 0 (the argmax) to the policy")
        self.sim = pe.make_batch(ef, size, games=self.k * max(1, self.worlds), rules=rules_path)
        # with worlds: forks finish in lockstep (one engine step for all, the reply model batched); needs the
        # champion reply model and a fog critic or none (tests switch it off)
        self.lockstep = bool(self.worlds) and bool(reply) and reply_model == "champion"
        if self.worlds:
            self.sim = CachedBatch(self.sim)
            self._sims[(self.k, self.worlds)] = self.sim
        self.check_replay = bool(check_replay)
        self.reply = bool(reply)  # score after the opponent's reply (needs `self.opponent`, a ChampionSeat)
        self.max_turns = max_turns
        self.opponent = None  # set by main() before each game
        # Fairer settings: a critic that reads only our own view (its value already includes phi, see
        # tools/fog_critic.py), and a reply model that is a generic argmax champion with no memory of this game.
        self.fog_critic = fog_critic
        if reply_model not in ("exact", "champion"):
            raise ValueError(f"reply_model {reply_model!r}")
        self.reply_model = reply_model
        self._model_policy = None
        self.writer = writer  # SearchDataWriter: record each chosen move for imitation (tools/kevinz_distill/train.py)
        self._last_enc = None
        self.queue_records: list = []
        self.queue: list = []
        self.queue_kinds: list = []
        self._torch = torch
        self.counts = {"turns": 0, "searched_moves": 0, "chose_sampled": 0, "replay_steps": 0, "won_in_search": 0,
                       "lost_in_reply": 0, "replied": 0,
                       "reply_checked": 0, "reply_matched": 0, "plan_reveals": 0, "revealed_tiles": 0,
                       "reply_unit_moves": 0, "reply_hidden_unit_moves": 0}
        if self.worlds:
            self.counts.update({"plans": 0, "replans_view": 0, "replans_missing": 0, "unplanned_moves": 0,
                                "world_view_mismatch": 0, "world_move_mismatch": 0, "world_refused": 0,
                                "world_replay_skipped": 0, "world_hidden_units": 0, "duplicate_candidates": 0,
                                "kept_argmax": 0, "kept_plan_at_cap": 0})
        self.timing = {"replay": 0.0, "rollout": 0.0, "score": 0.0, "reply": 0.0}
        self.just_planned = False
        self.last_worlds = []

    def reset(self, seed=0):
        self.queue, self.queue_kinds, self.queue_records = [], [], []
        self.expected = None  # (history length, the moves we expect next: our plan, then the predicted reply)
        self.snap.reseed(int(seed))
        if self.worlds:
            from tools import world_sampler as ws

            self.memory = ws.ViewMemory()
            self.world_rng = np.random.default_rng(int(seed) * 7919 + 17)
            self.queue_views = []  # our view in the world after each queued move (None after EndTurn)
            self.check_view = None  # what our view should be now, if the plan held
            self.replans_this_turn, self.plan_turn = 0, None
            self._plan_cost_max = 0.0

    # --- the real game ---------------------------------------------------------------------------------------

    def move_game(self, game) -> int:
        self.just_planned = False
        if self.worlds:
            from tools.world_sampler import OwnView

            t0 = time.perf_counter()
            view = OwnView(game)
            turn = view.turn()
            game_turn = int(turn.scalars[list(turn.names["scalar_fields"]).index("turn")])
            index = self._move_worlds(view)
            # per game (play_game zeroes the counts after each game): our turns' wall time, total and slowest
            ms = (time.perf_counter() - t0) * 1000.0
            if game_turn != getattr(self, "_timed_turn", None):
                self._timed_turn, self._turn_ms, self._turn_late = game_turn, 0.0, False
            self._turn_ms += ms
            if self.turn_deadline is not None and not self._turn_late and self._turn_ms > 1000 * self.turn_deadline:
                self._turn_late = True  # a turn whose search time went past the deadline (counted once)
                self.counts["deadline_turns"] = self.counts.get("deadline_turns", 0) + 1
            self.counts["turn_ms_total"] = self.counts.get("turn_ms_total", 0) + int(ms)
            self.counts["turn_ms_max"] = max(self.counts.get("turn_ms_max", 0), int(self._turn_ms))
            return index
        if not self.queue:
            self._plan(game)
        index, kind = self.queue.pop(0), self.queue_kinds.pop(0)
        record = self.queue_records.pop(0) if self.queue_records else None
        actual = game.kind(index)
        if actual != kind:
            raise RuntimeError(f"replayed plan diverged: move {index} is {actual!r} in the game, {kind!r} in the fork")
        if self.writer is not None and record is not None:
            self.writer.add(game, self.encoder, record)
        return index

    # --- forks -----------------------------------------------------------------------------------------------

    def _fork(self, game):
        t0 = time.perf_counter()
        seed, tribes, map_preset, mode, limit = game.reset_args
        slots = list(range(self.k))
        self.sim.reset(slots, seeds=[seed] * self.k, tribes=tribes, map=map_preset, mode=mode, action_limit=limit)
        choice = np.zeros(self.k, dtype=np.int32)
        for index in game.history:
            choice[:] = index
            applied = np.asarray(self.sim.step(choice))
            if not (applied == pe.APPLIED_TAKEN).all():
                raise RuntimeError(f"replay rejected move {index}: applied {applied.tolist()}")
        self.counts["replay_steps"] += len(game.history)
        forks = []
        for slot in slots:
            f = pe.EngineGame(self.sim, self.ef, slot)
            f.seats = list(game.seats)
            f.kills, f.turns_ended = dict(game.kills), dict(game.turns_ended)
            f.decisions, f._ids, f._fresh = game.decisions, dict(game._ids), game._fresh
            forks.append(f)
        if self.check_replay:
            a, b = game.turn(), forks[-1].turn()
            if not (np.array_equal(a.tiles, b.tiles) and np.array_equal(a.moves, b.moves)
                    and np.array_equal(a.scalars, b.scalars)):
                raise RuntimeError("replay is not deterministic: the fork differs from the game")
        self.timing["replay"] += time.perf_counter() - t0
        return forks

    def _candidate_seat(self, k):
        """The policy that plays candidate k: argmax for k == 0, sampled otherwise (the structured candidates
        open with a research or with training, then sample)."""
        if 1 <= k <= self.deviation_candidates:
            return pe.PolicySeat(self.encoder.copy(), self._deviate_act(k - 1))
        if self.tactical_all is not None:
            seat = TacticalSeat(self.encoder.copy(), self._act(k == 0), self.tactical_all)
        else:
            seat = pe.PolicySeat(self.encoder.copy(), self._act(k == 0))
        r0 = self.k - self.research_candidates
        s0 = r0 - self.spend_candidates
        if k >= r0:
            return StructuredSeat(seat, "research", k - r0)
        if k >= s0:
            return StructuredSeat(seat, "spend", k - s0)
        return seat

    def _fallback_seat(self):
        """The real game's unplanned moves (past the replan cap): the argmax candidate's seat, except that tactical
        rules never run on the real game's turn (its attack previews are computed on the true state, exact enemy
        health; in the worlds health is the view's tens), so with --tactical-all the plain argmax policy plays."""
        if self.tactical_all is not None:
            return pe.PolicySeat(self.encoder.copy(), self._act(True))
        return self._candidate_seat(0)

    def _deviate_act(self, at: int):
        """argmax at every decision but decision `at` of the turn, where the second-ranked choice is taken."""
        step = [0]

        def act(vec, ids, valid, feats):
            self.snap.deterministic = True
            rank = 1 if step[0] == at and int(np.asarray(valid).sum()) > 1 else 0
            step[0] += 1
            self.snap.pick_rank = rank
            try:
                gid = self.snap.act(vec, ids, valid, feats)
            finally:
                self.snap.pick_rank = 0
            self._last_enc = (np.array(vec, dtype=np.float32), np.array(ids), np.array(valid), np.array(feats), int(gid))
            return gid
        return act

    def _act(self, deterministic):
        def act(vec, ids, valid, feats):
            self.snap.deterministic = deterministic
            if hasattr(self.snap, "temperature"):
                self.snap.temperature = 1.0 if deterministic else self.temperature
            gid = self.snap.act(vec, ids, valid, feats)
            self._last_enc = (np.array(vec, dtype=np.float32), np.array(ids), np.array(valid), np.array(feats), int(gid))
            return gid
        return act

    def _score(self, fork) -> float:
        t0 = time.perf_counter()
        torch = self._torch
        me = fork.mover()
        lt = fork.turn()
        if self.fog_critic is not None:  # our own view only
            vec = self.encoder.array(ab.translate(lt, fork.turns_ended[me], with_moves=False).obs, fork.turns_ended[me])
            with torch.inference_mode():
                v = float(self.fog_critic(torch.as_tensor(vec, dtype=torch.float32).reshape(1, -1))[0, 0])
            self.timing["score"] += time.perf_counter() - t0
            return v
        ot = fork.other_turn()
        state = pe.combat_state_from_views(lt, ot, fork.kills, unit_id=fork.unit_id)
        h = self.reward.host
        h._turn_count = int(fork.turns_ended[me])
        phi = float(sum(h._combat_phi_terms(state).values()))
        full = ab.translate(pe.merge_views(lt, ot), fork.turns_ended[me], with_moves=False).obs
        vec = self.encoder.array(full, fork.turns_ended[me])
        with torch.inference_mode():
            v = float(self.critic(torch.as_tensor(vec, dtype=torch.float32).reshape(1, -1))[0, 0])
        self.timing["score"] += time.perf_counter() - t0
        return phi + v

    def _reply_seat(self):
        """A copy of the real opponent for one fork: same (deterministic) policy, its own copy of the game memory."""
        from tools.kevinz_bot.champion import ChampionSeat

        opp = self.opponent
        if self.reply_model == "champion":  # a generic opponent model: the argmax champion, fresh memory
            if self._model_policy is None:
                from tools.kevinz_bot.champion import ChampionPolicy

                self._model_policy = ChampionPolicy(sample=False)
            return ChampionSeat(policy=self._model_policy)
        if not isinstance(opp, ChampionSeat) or opp.policy.sample:
            return None
        seat = ChampionSeat(policy=opp.policy)
        seat.memory = copy.deepcopy(opp.memory)
        return seat

    def _play_reply(self, fork, me, depth: int = 0) -> float:
        """Play the opponent's whole turn in the fork, then score from our side (+inf won, -inf lost)."""
        t0 = time.perf_counter()
        seat = self._reply_seat()
        fork.reply_moves = []
        fork.reply_unit_moves = fork.reply_hidden_unit_moves = 0
        if seat is None:
            raise SystemExit("--reply with --reply-model exact needs a champion_polybots opponent (argmax)")
        other = 3 - me
        this_turn = 0
        while fork.playing() and fork.mover() == other:
            if self.max_turns is not None and fork.turns_ended[other] >= self.max_turns:
                break  # the real game stops here (play_game's turn cap)
            if this_turn >= ab.MAX_DECISIONS_PER_TURN:
                index = pe.end_turn_index(fork.turn())
            else:
                index = seat.move_game(fork)
                self._note_reply_move(fork, index, other)
            fork.reply_moves.append(int(index))
            kind = fork.play(index)
            this_turn = 0 if kind == "EndTurn" else this_turn + 1
        self.timing["reply"] += time.perf_counter() - t0
        self.counts["replied"] += 1
        if fork.status == pe.STATUS_ENDED:
            return math.inf if fork.winner() == me else -math.inf
        if depth < self.extra_cycles and fork.playing() and fork.mover() == me \
                and not (self.max_turns is not None and fork.turns_ended[me] >= self.max_turns):
            # deeper lookahead (true-fork path): our whole next turn by the argmax policy, then another reply
            self._play_our_next_turn(fork, me)
            if fork.playing() and fork.mover() == me:
                fork.play(pe.end_turn_index(fork.turn()))
            if fork.status == pe.STATUS_ENDED:
                return math.inf if fork.winner() == me else -math.inf
            return self._play_reply(fork, me, depth + 1)
        if self.two_ply:
            self._play_our_next_turn(fork, me)
            if fork.status == pe.STATUS_ENDED:
                return math.inf if fork.winner() == me else -math.inf
        return self._score(fork)

    def _next_turns_lockstep(self, forks, me):
        """`_play_our_next_turn` for many forks at once: each step the policy runs once on every fork still in its
        turn (SnapshotOpponent.act_batch), and the moves are played in one engine step. Same moves as one by one
        (argmax), up to float rounding in the batched network."""
        t0 = time.perf_counter()
        live = [f for f in forks if not (self.max_turns is not None and f.turns_ended[me] >= self.max_turns)]
        pending = {f.slot: None for f in live}  # the env's held-back village captures, as PolicySeat keeps them
        for _ in range(ab.MAX_DECISIONS_PER_TURN):
            pairs, need = [], []
            for f in live:
                turn = f.turn()
                te = f.turns_ended[me]
                if pending[f.slot] is not None:
                    i = pe.deferred_capture_index(turn, te, pending[f.slot])
                    if i is not None:
                        pairs.append((f, i))
                    continue  # (no capture left: the turn ends here)
                tr = ab.translate(turn, te)
                if not tr.legal:
                    continue
                enc = self.encoder.encode(tr.obs, tr.legal, te)
                if not enc.valid.any():
                    continue
                need.append((f, turn, te, tr, enc))
            if need:
                gids = self.snap.act_batch([(e.vec, e.ids, e.valid, e.feats) for _, _, _, _, e in need])
                for (f, turn, te, tr, enc), gid in zip(need, gids):
                    index = int(tr.arena_index[int(enc.id_to_raw[int(gid)])])
                    if pe.move_kind(turn, index) == "EndTurn":
                        if enc.queued:
                            pending[f.slot] = set(enc.queued)
                            i = pe.deferred_capture_index(turn, te, pending[f.slot])
                            if i is not None:
                                pairs.append((f, i))
                        continue
                    pairs.append((f, index))
            if not pairs:
                break
            self._step_forks(pairs)
            live = [f for f, _ in pairs if f.playing() and f.mover() == me]
        self.counts["two_ply"] = self.counts.get("two_ply", 0) + len(forks)
        self.timing["two_ply"] = self.timing.get("two_ply", 0.0) + time.perf_counter() - t0

    def _play_our_next_turn(self, fork, me):
        """Two-ply scoring (rank 7): after the reply, the argmax policy plays our next turn up to its EndTurn (which
        is not played), so the critic scores where our follow-up leaves us rather than the position after the
        reply."""
        if not (fork.playing() and fork.mover() == me):
            return
        if self.max_turns is not None and fork.turns_ended[me] >= self.max_turns:
            return
        t0 = time.perf_counter()
        seat = pe.PolicySeat(self.encoder.copy(), self._act(True))
        for _ in range(ab.MAX_DECISIONS_PER_TURN):
            if not fork.playing() or fork.mover() != me:
                break
            turn = fork.turn()
            index = seat.move(turn, fork.turns_ended[me])
            if fork.kind(index) == "EndTurn":
                break
            fork.play(index)
        self.counts["two_ply"] = self.counts.get("two_ply", 0) + 1
        self.timing["two_ply"] = self.timing.get("two_ply", 0.0) + time.perf_counter() - t0

    UNIT_KINDS = frozenset({"Move", "Attack", "Capture", "Recover", "HealOthers", "Disband", "Promote", "Upgrade",
                            "Explode", "Boost", "Disembark", "Swarm", "ExamineRuins", "FreezeArea", "BreakIce",
                            "Decompose", "Destroy", "ClearTileEffect"})

    def _note_reply_move(self, fork, index, other):
        """Count reply moves made by an opponent unit that our own view does not show (the leak left in the forks)."""
        if fork.kind(index) not in self.UNIT_KINDS:
            return
        source = int(np.asarray(fork.turn().moves)[index][1])
        ours = fork.other_turn()  # while the opponent moves, the other seat's view is ours
        owner = _planes(ours, "unit_owner")
        fork.reply_unit_moves += 1
        fork.reply_hidden_unit_moves += int(not (0 <= source < owner.size and int(owner[source]) == other))

    def _plan(self, game):
        me = game.mover()
        if self.expected is not None:  # did the real opponent play the reply the fork predicted?
            start, moves = self.expected
            self.counts["reply_checked"] += 1
            self.counts["reply_matched"] += int(game.history[start:start + len(moves)] == moves
                                                and len(game.history) == start + len(moves))
            self.expected = None
        forks = self._fork(game)
        explored0 = int((_planes(game.turn(), "explored") == 1).sum())
        t0 = time.perf_counter()
        candidates = []
        for k, fork in enumerate(forks):
            seat = self._candidate_seat(k)
            moves, kinds, records, score = [], [], [], None
            for _ in range(ab.MAX_DECISIONS_PER_TURN + 1):
                if not fork.playing() or fork.mover() != me:
                    break
                turn = fork.turn()
                self._last_enc = None
                if len(moves) >= ab.MAX_DECISIONS_PER_TURN:
                    index = pe.end_turn_index(turn)
                else:
                    index = seat.move(turn, fork.turns_ended[me])
                records.append(self._last_enc if self.writer is not None else None)
                kind = fork.kind(index)
                if kind == "EndTurn":
                    fork.revealed = int((_planes(turn, "explored") == 1).sum()) - explored0
                if kind == "EndTurn" and not self.reply:
                    t1 = time.perf_counter()
                    score = self._score(fork)
                    t0 += time.perf_counter() - t1  # scoring is timed on its own
                moves.append(index)
                kinds.append(kind)
                fork.play(index)
                if kind == "EndTurn":
                    break
            if fork.status == pe.STATUS_ENDED and fork.winner() == me:
                score = math.inf
            elif self.reply and kinds and kinds[-1] == "EndTurn" and fork.playing():
                t1 = time.perf_counter()
                score = self._play_reply(fork, me)
                t0 += time.perf_counter() - t1  # the reply is timed on its own
            elif score is None:  # the game stopped inside the turn: keep it, but behind every scored candidate
                score = -math.inf
            records += [None] * (len(moves) - len(records))
            candidates.append((score, k, moves, kinds, records))
        self.timing["rollout"] += time.perf_counter() - t0
        best = max(candidates, key=lambda c: (c[0], -c[1]))  # ties: the lowest fork (0 = argmax)
        reply = getattr(forks[best[1]], "reply_moves", None)
        if reply is not None and math.isfinite(best[0]):
            self.expected = (len(game.history), list(best[2]) + reply)
        self.queue, self.queue_kinds, self.queue_records = list(best[2]), list(best[3]), list(best[4])
        self.counts["turns"] += 1
        self.counts["searched_moves"] += len(best[2])
        self.counts["chose_sampled"] += int(best[1] != 0)
        self.counts["won_in_search"] += int(best[0] == math.inf)
        self.counts["lost_in_reply"] += int(best[0] == -math.inf and self.reply)
        chosen = forks[best[1]]
        revealed = int(getattr(chosen, "revealed", 0))
        self.counts["plan_reveals"] += int(revealed > 0)
        self.counts["revealed_tiles"] += revealed
        self.counts["reply_unit_moves"] += int(getattr(chosen, "reply_unit_moves", 0))
        self.counts["reply_hidden_unit_moves"] += int(getattr(chosen, "reply_hidden_unit_moves", 0))

    # --- sampled worlds (--worlds N) -----------------------------------------------------------------------------
    #
    # The real game is reached only through `view` (world_sampler.OwnView). A plan is a list of move descriptors
    # (kind, source, target, option, opponent), played on the real game by looking each one up among the real legal
    # moves. After each planned move our real view must equal our view in the world the plan came from; if it does
    # not (a move into the clouds found something else, a hidden unit blocked a path) or the next move is not legal,
    # the rest of the plan is dropped and the turn is planned again from the new position with fresh worlds (at most
    # `max_replans` times a turn; after that the policy's argmax plays the rest of the turn).

    def _move_worlds(self, view) -> int:
        from tools.world_sampler import view_differences

        turn = view.turn()
        me = view.mover()
        self.memory.observe(turn)
        game_turn = int(turn.scalars[list(turn.names["scalar_fields"]).index("turn")])
        if game_turn != self.plan_turn:
            self.plan_turn, self.replans_this_turn = game_turn, 0
            self._turn_t0 = time.perf_counter()
            self.queue, self.queue_views, self.check_view = [], [], None
        if self.check_view is not None and self.queue:
            differs = view_differences(turn, self.check_view)
            if self.replan_on == "decisions":
                differs = {k: v for k, v in differs.items() if k in DECISION_PLANES}
            capped = self.replans_this_turn > self.max_replans or (self.replans_this_turn and self._no_time_to_replan())
            if differs and capped and self.cap_fallback == "plan":
                self.counts["kept_plan_at_cap"] += 1  # no more replans: the plan we have plays on
            elif differs:
                self.counts["replans_view"] += 1
                self.queue, self.queue_views = [], []
        self.check_view = None
        index = None
        while index is None:
            if not self.queue:
                if self.replans_this_turn > self.max_replans or (self.replans_this_turn and self._no_time_to_replan()):
                    self.counts["unplanned_moves"] += 1
                    index = self._fallback_seat().move(turn, view.turns_ended[me])
                    break
                self.counts["turns"] += int(self.replans_this_turn == 0)
                t_plan = time.perf_counter()
                self._plan_worlds(view)
                self._plan_cost_max = max(getattr(self, "_plan_cost_max", 0.0), time.perf_counter() - t_plan)
                self.replans_this_turn += 1
            desc = self.queue.pop(0)
            expect = self.queue_views.pop(0)
            index = _find_move(turn, desc)
            if index is None:
                self.counts["replans_missing"] += 1
                self.queue, self.queue_views = [], []
                continue
            self.check_view = expect
        self.memory.played(turn, index)
        return int(index)

    def _world_forks(self, view, worlds):
        """K forks per world (slot k * N + w holds world w), each an EngineGame on the world."""
        from tools.world_sampler import view_differences

        t0 = time.perf_counter()
        n = self.worlds
        real = view.turn()
        forks = [None] * (self.k * n)
        for w, world in enumerate(worlds):
            for k in range(self.k):
                self.sim.import_state(k * n + w, world.checkpoint)
        for slot in range(self.k * n):
            f = pe.EngineGame(self.sim, self.ef, slot)
            f.seats = list(view.seats)
            f.kills, f.turns_ended = view.kills, view.turns_ended
            f.decisions = 0
            forks[slot] = f
        for w in range(n):
            f = forks[w]
            if not f.playing():
                self.counts["world_refused"] += 1
                raise RuntimeError(f"a sampled world was refused: {f.reason()}")
            ft = f.turn()
            self.counts["world_view_mismatch"] += int(bool(view_differences(real, ft)))
            self.counts["world_move_mismatch"] += int(not np.array_equal(np.asarray(real.moves)[:, :5],
                                                                         np.asarray(ft.moves)[:, :5]))
        self.timing["replay"] += time.perf_counter() - t0
        return forks

    def _use_budget(self, turns_ended: int):
        """Set K and the number of worlds for this turn (--phase-budget), with that budget's own batch."""
        for first, last, k, n in self.phase_budget:
            if turns_ended >= first and (last is None or turns_ended <= last):
                if (k, n) not in self._sims:
                    # one batch at a time: an engine slot holds ~11 MB, so keeping the opening's batch next to
                    # the later ones runs a 16 GB VM out of memory (the rank-2 test on polyai-search, 2026-12-03)
                    self._sims.clear()
                    self._sims[(k, n)] = CachedBatch(pe.make_batch(self.ef, self.size, games=k * n,
                                                                   rules=self._rules_path))
                self.k, self.worlds, self.sim = k, n, self._sims[(k, n)]
                return

    def _plan_worlds(self, view):
        me = view.mover()
        if self.phase_budget:
            self._use_budget(int(view.turns_ended[me]))
        n = self.worlds
        truth = self.oracle_truth() if self.world_oracle else None
        worlds = [self.sampler.sample(view, self.memory, self.world_rng, truth, self.world_oracle) for _ in range(n)]
        self.last_worlds = worlds
        self.counts["world_hidden_units"] += sum(len(w.hidden_units) for w in worlds)
        forks = self._world_forks(view, worlds)
        t0 = time.perf_counter()
        timed0 = self.timing["reply"] + self.timing["score"]  # timed on their own, taken out of the rollout below
        candidates, plans = [], []
        for k in range(self.k):
            home = k % n
            fork = forks[k * n + home]
            seat = self._candidate_seat(k)
            descs, views, kinds = [], [], []
            for _ in range(ab.MAX_DECISIONS_PER_TURN + 1):
                if not fork.playing() or fork.mover() != me:
                    break
                turn = fork.turn()
                if len(descs) >= ab.MAX_DECISIONS_PER_TURN:
                    index = pe.end_turn_index(turn)
                else:
                    index = seat.move(turn, fork.turns_ended[me])
                kind = fork.kind(index)
                descs.append(tuple(int(x) for x in np.asarray(turn.moves)[index][:5]))
                kinds.append(kind)
                if kind == "EndTurn" and not self.reply:
                    break  # scored below, before the turn passes
                fork.play(index)
                views.append(None if kind == "EndTurn" or not fork.playing() or fork.mover() != me
                             else fork.turn())
                if kind == "EndTurn":
                    break
            plans.append((k, home, descs, kinds, views))
        first = {}
        unique = []
        for plan in plans:  # identical candidates are finished once (they would score the same)
            key = tuple(plan[2])
            if key in first:
                self.counts["duplicate_candidates"] += 1
            else:
                first[key] = plan[0]
                unique.append(plan)
        counter_ks, tactical_ks = set(), set()
        if self.lockstep:
            scores = self._finish_lockstep(forks, unique, me)
            dup_ks = [p[0] for p in plans if first[tuple(p[2])] != p[0]]
            if self.counter_candidates and dup_ks and not self._over_deadline():
                extra = self._counter_plans(view, worlds, forks, plans[0], dup_ks, set(first), me)
                if extra:
                    scores.update(self._finish_lockstep(forks, extra, me))
                    for plan in extra:
                        counter_ks.add(plan[0])
                        plans[plan[0]] = plan
                        first[tuple(plan[2])] = plan[0]
            dup_ks = [p[0] for p in plans if first[tuple(p[2])] != p[0]]
            if self.tactical_candidates and dup_ks and not self._over_deadline():
                extra = self._tactical_plans(view, worlds, forks, dup_ks, set(first), me)
                if extra:
                    scores.update(self._finish_lockstep(forks, extra, me))
                    for plan in extra:
                        tactical_ks.add(plan[0])
                        plans[plan[0]] = plan
                        first[tuple(plan[2])] = plan[0]
        else:
            scores = {}
            for k, home, descs, kinds, _ in unique:
                for w in range(n):
                    if w != home:
                        self._replay(forks[k * n + w], descs, kinds, me)
                scores[k] = [self._world_value(forks[k * n + w], me) for w in range(n)]
        for k, home, descs, kinds, views in plans:
            if k != first[tuple(descs)]:
                continue
            candidates.append((self.world_agg(scores[k]), k, descs, kinds, views, scores[k]))
        self.timing["rollout"] += time.perf_counter() - t0 - (self.timing["reply"] + self.timing["score"] - timed0)
        best = max(candidates, key=lambda c: (c[0], -c[1]))
        if self.keep_argmax == "majority" and best[1] != 0:
            base = next(c for c in candidates if c[1] == 0)
            if sum(b > a for a, b in zip(base[5], best[5])) * 2 <= len(best[5]):
                best = base
                self.counts["kept_argmax"] += 1
        self.queue = list(best[2])
        self.queue_views = list(best[4]) + [None] * (len(best[2]) - len(best[4]))
        self.just_planned = True
        self.counts["plans"] += 1
        self.counts["searched_moves"] += len(best[2])
        self.counts["chose_sampled"] += int(best[1] != 0)
        self.counts["won_in_search"] += sum(int(v == self.win_value) for v in best[5])
        self.counts["lost_in_reply"] += sum(int(v == self.loss_value) for v in best[5])
        if self.counter_candidates:
            self.counts["chose_counter"] = self.counts.get("chose_counter", 0) + int(best[1] in counter_ks)
        if self.tactical_candidates:
            self.counts["chose_tactical"] = self.counts.get("chose_tactical", 0) + int(best[1] in tactical_ks)
        home = forks[best[1] * n + best[1] % n]
        self.counts["reply_unit_moves"] += int(getattr(home, "reply_unit_moves", 0))
        self.counts["reply_hidden_unit_moves"] += int(getattr(home, "reply_hidden_unit_moves", 0))

    def _rollout(self, fork, seat, me):
        """Our turn in one fork, played by `seat`: (descs, kinds, views), as the candidate loop of _plan_worlds."""
        descs, views, kinds = [], [], []
        for _ in range(ab.MAX_DECISIONS_PER_TURN + 1):
            if not fork.playing() or fork.mover() != me:
                break
            turn = fork.turn()
            if len(descs) >= ab.MAX_DECISIONS_PER_TURN:
                index = pe.end_turn_index(turn)
            else:
                index = seat.move(turn, fork.turns_ended[me])
            kind = fork.kind(index)
            descs.append(tuple(int(x) for x in np.asarray(turn.moves)[index][:5]))
            kinds.append(kind)
            if kind == "EndTurn" and not self.reply:
                break
            fork.play(index)
            views.append(None if kind == "EndTurn" or not fork.playing() or fork.mover() != me else fork.turn())
            if kind == "EndTurn":
                break
        return descs, kinds, views

    def _counter_openers(self, turn, base, forks, me):
        """First moves that answer the kills the reply model made after the argmax candidate `base` (its descs and
        kinds), most frequent threat first: attack the attacker, move the threatened unit away, retreat it to the
        nearest city of ours. Reads our view and the forks' replies only."""
        n = self.worlds
        size = int(turn.size)
        _, _, descs0, kinds0, _ = base
        threats = {}
        for w in range(n):
            for mover, src, dst in getattr(forks[w], "kill_log", []):  # candidate 0's forks are slots 0..n-1
                if mover == me:
                    continue
                tile = dst  # where our unit stood after our turn: trace it back through the candidate's moves
                for d, kind in zip(reversed(descs0), reversed(kinds0)):
                    if kind == "Move" and d[2] == tile:
                        tile = d[1]
                threats[(tile, src)] = threats.get((tile, src), 0) + 1
        if not threats:
            return []
        self.counts["counter_threat_plans"] = self.counts.get("counter_threat_plans", 0) + 1
        moves = np.asarray(turn.moves)
        if not len(moves):
            return []
        kinds = pe.move_kinds(turn)
        owner, pop = _planes(turn, "unit_owner"), _planes(turn, "city_population")
        city_owner = _planes(turn, "owner")
        ours = [t for t in range(size * size) if int(pop[t]) > 0 and int(city_owner[t]) == me]
        previews = np.asarray(turn.previews) if len(turn.previews) else None
        openers = []

        def add(i):
            d = tuple(int(x) for x in moves[i][:5])
            if d not in openers:
                openers.append(d)

        for (tile, attacker), _ in sorted(threats.items(), key=lambda kv: -kv[1]):
            hits = [i for i, k in enumerate(kinds) if k == "Attack" and pe._cheb(int(moves[i][2]), attacker, size) <= 1]
            if hits:  # attack the attacker (or a unit next to where it struck from), a kill first
                kills = [i for i in hits if previews is not None and len(previews) > i
                         and int(previews[i][3]) & pe.PREVIEW_KILLS]
                add((kills or hits)[0])
            if 0 <= tile < owner.size and int(owner[tile]) == me:
                mv = [i for i, k in enumerate(kinds) if k == "Move" and int(moves[i][1]) == tile]
                if mv:  # dodge: the reachable tile farthest from the attacker
                    add(max(mv, key=lambda i: (pe._cheb(int(moves[i][2]), attacker, size), -i)))
                    if ours:  # retreat: the reachable tile nearest to one of our cities
                        add(min(mv, key=lambda i: (min(pe._cheb(int(moves[i][2]), c, size) for c in ours), i)))
        return openers

    def _counter_plans(self, view, worlds, forks, base, dup_ks, known, me):
        """Counter-candidates in the slots of duplicate candidates (no extra K): reset those slots to their worlds,
        play the opener then the argmax policy in the home world; returns plans for _finish_lockstep."""
        n = self.worlds
        openers = self._counter_openers(view.turn(), base, forks, me)
        out = []
        for k, desc in zip(dup_ks[:self.counter_candidates], openers):
            for w in range(n):
                self.sim.import_state(k * n + w, worlds[w].checkpoint)
                f = pe.EngineGame(self.sim, self.ef, k * n + w)
                f.seats = list(view.seats)
                f.kills, f.turns_ended = view.kills, view.turns_ended
                f.decisions = 0
                forks[k * n + w] = f
            home = k % n
            descs, kinds, views = self._rollout(forks[k * n + home], OpenerSeat(self._candidate_seat(0), desc), me)
            if tuple(descs) in known or not descs or descs[0] != desc:
                self.counts["counter_dropped"] = self.counts.get("counter_dropped", 0) + 1
                continue
            known.add(tuple(descs))
            out.append((k, home, descs, kinds, views))
        self.counts["counter_candidates"] = self.counts.get("counter_candidates", 0) + len(out)
        return out

    def _tactical_plans(self, view, worlds, forks, dup_ks, known, me):
        """H1 tactical candidates in the slots of duplicate candidates (no extra K): reset those slots to their
        worlds and play the argmax policy in the home world with attacks chosen from the engine's attack previews
        (TacticalSeat, weighting j for the j-th slot). Reads only the forks' own views (sampled worlds)."""
        n = self.worlds
        out = []
        for j, k in enumerate(dup_ks[:self.tactical_candidates]):
            for w in range(n):
                self.sim.import_state(k * n + w, worlds[w].checkpoint)
                f = pe.EngineGame(self.sim, self.ef, k * n + w)
                f.seats = list(view.seats)
                f.kills, f.turns_ended = view.kills, view.turns_ended
                f.decisions = 0
                forks[k * n + w] = f
            home = k % n
            # the first len(TACTICAL_WEIGHTINGS) slots re-play the argmax policy, the next ones a sampled policy
            seat = TacticalSeat(self.encoder.copy(), self._act(j < len(TACTICAL_WEIGHTINGS)),
                                TACTICAL_WEIGHTINGS[j % len(TACTICAL_WEIGHTINGS)])
            descs, kinds, views = self._rollout(forks[k * n + home], seat, me)
            for key, v in seat.counts.items():
                if key.startswith("tactical_"):
                    self.counts[key] = self.counts.get(key, 0) + v
            if tuple(descs) in known or not descs:
                self.counts["tactical_dropped"] = self.counts.get("tactical_dropped", 0) + 1
                continue
            known.add(tuple(descs))
            out.append((k, home, descs, kinds, views))
        self.counts["tactical_candidates"] = self.counts.get("tactical_candidates", 0) + len(out)
        return out

    def _replay(self, f, descs, kinds, me):
        """Candidate moves found in another world, looked up among this world's legal moves (skipped if absent)."""
        for desc, kind in zip(descs, kinds):
            if not f.playing() or f.mover() != me:
                break
            if kind == "EndTurn" and not self.reply:
                break
            index = _find_move(f.turn(), desc)
            if index is None:
                self.counts["world_replay_skipped"] += 1
                if self.replay_missing == "stop":
                    break
                continue
            f.play(index)
        if self.reply and f.playing() and f.mover() == me:
            f.play(pe.end_turn_index(f.turn()))

    # Lockstep: every fork moves in the same engine call, so each of the batch's outputs (views, moves, the other
    # seat's views, city incomes) is read once per step for all slots instead of once per fork, and the reply
    # model's network runs on all forks' states as one batch. Same moves as the fork-by-fork path (up to float
    # rounding in the batched network).

    def _step_forks(self, pairs):
        """Play move index i in fork f for every (f, i) in one engine step; returns the kinds."""
        choice = np.full(len(self.sim), self.ef.SKIP, dtype=np.int32)
        pre = []
        for f, index in pairs:
            t = f.turn()
            kind = pe.move_kind(t, index)
            kill = (kind == "Attack" and len(t.previews) > index
                    and bool(int(t.previews[index][3]) & pe.PREVIEW_KILLS))
            choice[f.slot] = int(index)
            pre.append((f, int(index), kind, kill, f.mover(), int(t.moves[index][1]), int(t.moves[index][2])))
        applied = np.asarray(self.sim.step(choice))
        kinds = []
        for f, index, kind, kill, mover, src, dst in pre:
            if int(applied[f.slot]) != pe.APPLIED_TAKEN:
                raise RuntimeError(f"engine rejected move {index} ({kind}) in slot {f.slot}")
            if kill:
                f.kills[mover] = f.kills.get(mover, 0) + 1
                if not hasattr(f, "kill_log"):
                    f.kill_log = []
                f.kill_log.append((mover, src, dst))
            if kind == "EndTurn":
                f.turns_ended[mover] = f.turns_ended.get(mover, 0) + 1
            f.decisions += 1
            f._turn = f._other = None
            if kind == "Move" and src >= 0 and dst >= 0:
                f._carry_id(src, dst)
            elif kind == "Attack" and src >= 0 and dst >= 0 and f.playing() and f.mover() == mover:
                p = ab.planes(f.turn())
                sx, sy, dx, dy = src % f.size, src // f.size, dst % f.size, dst // f.size
                if int(p["unit_owner"][dx, dy]) == mover and int(p["unit_owner"][sx, sy]) != mover:
                    f._carry_id(src, dst)
            kinds.append(kind)
        return kinds

    def _finish_lockstep(self, forks, plans, me):
        """Replay each candidate into its other worlds, end the turn, play every reply and score: all in lockstep."""
        n = self.worlds
        jobs = [(forks[k * n + w], descs, kinds) for k, home, descs, kinds, _ in plans for w in range(n) if w != home]
        at = [0] * len(jobs)
        live = list(range(len(jobs)))
        while live:
            pairs, still = [], []
            for j in live:
                f, descs, kinds = jobs[j]
                while at[j] < len(descs) and f.playing() and f.mover() == me:
                    if kinds[at[j]] == "EndTurn" and not self.reply:
                        at[j] = len(descs)
                        break
                    index = _find_move(f.turn(), descs[at[j]])
                    at[j] += 1
                    if index is None:
                        self.counts["world_replay_skipped"] += 1
                        if self.replay_missing == "stop":
                            at[j] = len(descs)
                            break
                        continue
                    pairs.append((f, index))
                    still.append(j)
                    break
            if pairs:
                self._step_forks(pairs)
            live = still
        used = [forks[k * n + w] for k, _, _, _, _ in plans for w in range(n)]
        if self.reply:
            ending = [(f, pe.end_turn_index(f.turn())) for f in used if f.playing() and f.mover() == me]
            if ending:
                self._step_forks(ending)
            replied = self._replies_lockstep([f for f in used if f.playing() and f.mover() != me], me)
            for _ in range(self.extra_cycles):  # deeper lookahead: our whole next turn (argmax), then another reply
                nxt = [f for f in used if f.playing() and f.mover() == me
                       and not (self.max_turns is not None and f.turns_ended[me] >= self.max_turns)]
                if not nxt:
                    break
                self._next_turns_lockstep(nxt, me)
                ending = [(f, pe.end_turn_index(f.turn())) for f in nxt if f.playing() and f.mover() == me]
                if ending:
                    self._step_forks(ending)
                self._replies_lockstep([f for f in used if f.playing() and f.mover() != me], me)
            if self.two_ply and not self._over_deadline():  # rank 7: our next turn (argmax policy) in each world
                nxt = [f for f in used if f.playing() and f.mover() == me]
                if hasattr(self.snap, "act_batch") and not os.environ.get("POLYAI_TWOPLY_SEQUENTIAL"):
                    self._next_turns_lockstep(nxt, me)
                else:
                    for f in nxt:
                        self._play_our_next_turn(f, me)
        else:
            replied = set()
        values = self._values(used, me)
        self.counts["replied"] += len(replied)
        scores = {k: [values[forks[k * n + w].slot] for w in range(n)] for k, _, _, _, _ in plans}
        if self.halving and self.reply:
            scores = self._halving(forks, scores, me)
        return scores

    def _values(self, fs, me):
        values, to_score = {}, []
        for f in fs:
            if f.status == pe.STATUS_ENDED:
                values[f.slot] = self.win_value if f.winner() == me else self.loss_value
            elif not f.playing():
                values[f.slot] = self.loss_value
            else:
                to_score.append(f)
        for f, v in zip(to_score, self._score_many(to_score)):
            values[f.slot] = v
        return values

    HALVING_BONUS = 1e4  # survivors of a deeper level rank above everything eliminated before it

    def _halving(self, forks, scores, me):
        """Successive halving (phase 3 #1): every candidate was scored after the reply; the best `halving[0]` play
        our next turn (argmax policy) in every world and are scored again; the best `halving[1]` of those end that
        turn and meet another reply, then a final score. Survivors rank by their deepest score. With a turn deadline,
        deeper levels are skipped once the turn's budget is spent (the best so far stands)."""
        n = self.worlds
        h1, h2 = self.halving
        out = dict(scores)
        level = sorted(scores, key=lambda k: (-self.world_agg(scores[k]), k))[:h1]
        for depth in (1, 2):
            if depth == 2:
                level = level[:h2]
            if not level or self._over_deadline():
                break
            fs = [forks[k * n + w] for k in level for w in range(n)]
            if depth == 1:
                self._next_turns_lockstep([f for f in fs if f.playing() and f.mover() == me
                                           and not (self.max_turns is not None and f.turns_ended[me] >= self.max_turns)],
                                          me)
            else:
                ending = [(f, pe.end_turn_index(f.turn())) for f in fs if f.playing() and f.mover() == me]
                if ending:
                    self._step_forks(ending)
                self._replies_lockstep([f for f in fs if f.playing() and f.mover() != me], me)
            values = self._values(fs, me)
            deep = {k: [values[forks[k * n + w].slot] for w in range(n)] for k in level}
            for k in level:
                out[k] = [v + depth * self.HALVING_BONUS for v in deep[k]]
            level = sorted(level, key=lambda k: (-self.world_agg(deep[k]), k))
            self.counts[f"halving_{depth}"] = self.counts.get(f"halving_{depth}", 0) + len(level)
        return out

    def _over_deadline(self) -> bool:
        return self.turn_deadline is not None and time.perf_counter() - self._turn_t0 > self.turn_deadline

    def _no_time_to_replan(self) -> bool:
        """With a deadline: a replan starts only if the time left exceeds 1.2 x the slowest plan of this game."""
        if self.turn_deadline is None:
            return False
        left = self.turn_deadline - (time.perf_counter() - self._turn_t0)
        return left < 1.2 * getattr(self, "_plan_cost_max", 0.0)

    def _replies_lockstep(self, forks, me):
        """The reply model's whole turn in every fork, its network batched over the forks."""
        from tools.kevinz_bot.champion import ChampionPolicy, ChampionSeat, _output_row, progression_row

        t0 = time.perf_counter()
        if self._model_policy is None:
            self._model_policy = ChampionPolicy(sample=False)
        policy = self._model_policy
        other = 3 - me
        seats = {f.slot: ChampionSeat(policy=policy) for f in forks}
        this_turn = {f.slot: 0 for f in forks}
        for f in forks:
            f.reply_moves, f.reply_unit_moves, f.reply_hidden_unit_moves = [], 0, 0
        live = list(forks)
        while live:
            pairs, batch, active = [], [], []
            for f in live:
                if self.max_turns is not None and f.turns_ended[other] >= self.max_turns:
                    continue  # the real game stops here (play_game's turn cap)
                active.append(f)
                if this_turn[f.slot] >= ab.MAX_DECISIONS_PER_TURN:
                    pairs.append((f, pe.end_turn_index(f.turn())))
                    continue
                turn = f.turn()
                prepared = seats[f.slot].prepare(turn, f.other_turn(), progression_row(f), _output_row(f, "city_work"))
                if isinstance(prepared, int):
                    pairs.append((f, prepared))
                else:
                    batch.append((f, turn, prepared))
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

    def _score_many(self, forks):
        if self.fog_critic is None or not forks:
            return [self._score(f) for f in forks]
        t0 = time.perf_counter()
        torch = self._torch
        vecs = []
        for f in forks:
            me = f.mover()
            vecs.append(self.encoder.array(ab.translate(f.turn(), f.turns_ended[me], with_moves=False).obs,
                                           f.turns_ended[me]))
        with torch.inference_mode():
            v = self.fog_critic(torch.as_tensor(np.stack(vecs), dtype=torch.float32))[:, 0]
        self.timing["score"] += time.perf_counter() - t0
        return [float(x) for x in v]

    def _world_value(self, fork, me) -> float:
        """One world's score for a candidate: the outcome reward if the game ended (in our turn or the reply),
        else the critic after the reply (with --reply) or at the end of our moves."""
        if fork.status == pe.STATUS_ENDED:
            return self.win_value if fork.winner() == me else self.loss_value
        if not fork.playing():
            return self.loss_value  # stopped inside the turn: behind every scored candidate
        if self.reply and fork.mover() != me:
            v = self._play_reply(fork, me)
            if v == math.inf:
                return self.win_value
            if v == -math.inf:
                return self.loss_value
            return v
        return self._score(fork)

class SearchDataWriter:
    """The search's chosen moves as tools/kevinz_distill shards (one-hot teacher over our legal slots, the outcome,
    and the privileged observation), so tools/kevinz_distill/train.py can fit the policy to the search."""

    def __init__(self, out: Path, meta: dict, worker: int = 0, limit: int = 4000):
        self.out, self.meta, self.worker, self.limit = Path(out), meta, int(worker), int(limit)
        self.index, self.game_rows, self.rows = 0, [], []
        self.games = 0

    def add(self, game, encoder, record):
        vec, ids, valid, feats, gid = record
        slots = np.flatnonzero(valid)
        hit = np.flatnonzero(ids[slots] == gid)
        if not len(hit):
            return
        me = game.mover()
        te = int(game.turns_ended[me])
        merged = pe.merge_views(game.turn(), game.other_turn())
        priv = encoder.array(ab.translate(merged, te).obs, te)
        teacher = np.zeros(len(slots), np.float32)
        teacher[int(hit[0])] = 1.0
        b = game.batch
        self.game_rows.append({"obs": vec, "priv": np.asarray(priv, np.float32), "seat": me, "turn": te,
                               "round": int(b.turn_number()) if hasattr(b, "turn_number") else te,
                               "ids": ids[slots], "feats": feats[slots], "teacher": teacher, "chosen": int(hit[0])})

    def end_game(self, outcome: str):
        value = {"win": 1, "loss": -1}.get(outcome, 0)
        gid = self.worker * 1_000_000 + self.games
        for r in self.game_rows:
            r.update(outcome=value, game=gid)
        self.rows += self.game_rows
        self.game_rows = []
        self.games += 1
        if len(self.rows) >= self.limit:
            self.flush()

    def flush(self):
        if not self.rows:
            return
        rows, n = self.rows, len(self.rows)
        counts = np.array([len(r["ids"]) for r in rows], np.int64)
        data = {"obs": np.stack([r["obs"] for r in rows]), "priv": np.stack([r["priv"] for r in rows]),
                "value": np.zeros(n, np.float32), "unexpressed": np.zeros(n, np.float32),
                "outcome": np.asarray([r["outcome"] for r in rows], np.int8),
                "seat": np.asarray([r["seat"] for r in rows], np.int8), "role": np.zeros(n, np.int8),
                "turn": np.asarray([r["turn"] for r in rows], np.int16),
                "round": np.asarray([r["round"] for r in rows], np.int16),
                "game": np.asarray([r["game"] for r in rows], np.int32),
                "chosen": np.asarray([r["chosen"] for r in rows], np.int16),
                "legal_start": np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
                "ids": np.concatenate([r["ids"] for r in rows]).astype(np.int32),
                "feats": np.concatenate([r["feats"] for r in rows]).astype(np.float32),
                "teacher": np.concatenate([r["teacher"] for r in rows]).astype(np.float32),
                "meta": np.array(json.dumps(self.meta, default=str))}
        self.out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.out / f"w{self.worker:03d}_s{self.index:04d}.npz", **data)
        self.index += 1
        self.rows = []


class CachedBatch:
    """An engine_fast.Batch whose whole-batch outputs (views, moves, other views, previews, city incomes,
    progression, status, winner) are read once between two steps and shared by every slot's EngineGame."""

    CACHED = frozenset({"views", "other_views", "moves", "previews", "city_work", "progression", "status", "winner"})
    WRITES = frozenset({"step", "reset", "import_state", "restart_finished", "step_table", "queue", "load"})

    def __init__(self, batch):
        self._batch, self._cache = batch, {}

    def __len__(self):
        return len(self._batch)

    def __getattr__(self, name):
        attr = getattr(self._batch, name)
        if name in CachedBatch.CACHED:
            def cached():
                if name not in self._cache:
                    self._cache[name] = attr()
                return self._cache[name]
            return cached
        if name in CachedBatch.WRITES:
            def write(*a, **k):
                self._cache.clear()
                return attr(*a, **k)
            return write
        return attr


# what replan_on="decisions" compares: units, cities and villages, territory, and our stars
DECISION_PLANES = frozenset({"unit_kind", "unit_owner", "unit_health", "unit_moved", "unit_attacked", "unit_passenger",
                             "improvement", "improvement_level", "owner", "capital_of", "city_population", "scalars"})


def parse_phase_budget(spec: str):
    """ "0-7:64x8,8-12:32x4,13-:16x2" -> [(0, 7, 64, 8), (8, 12, 32, 4), (13, None, 16, 2)]."""
    out = []
    for part in [p for p in str(spec).split(",") if p.strip()]:
        turns, _, budget = part.strip().partition(":")
        a, _, b = turns.partition("-")
        k, _, n = budget.partition("x")
        out.append((int(a), int(b) if b else None, int(k), int(n)))
    return out


def _load_belief(path):
    from tools.belief_model import load_belief  # the imitation researcher's model (H6)

    return load_belief(str(path))


def parse_world_agg(spec: str):
    """How a candidate's scores over the worlds become one: mean, min, quantile:Q (e.g. quantile:0.25), or
    meanstd:C (mean - C * standard deviation)."""
    name, _, arg = str(spec).partition(":")
    if name == "mean":
        return lambda v: float(np.mean(v))
    if name == "min":
        return lambda v: float(np.min(v))
    if name == "quantile":
        q = float(arg)
        return lambda v: float(np.quantile(v, q))
    if name == "meanstd":
        c = float(arg or 1.0)
        return lambda v: float(np.mean(v) - c * np.std(v))
    raise ValueError(f"--world-agg {spec!r}: mean, min, quantile:Q or meanstd:C")


def _find_move(turn, desc):
    """The index of the legal move whose (kind, source, target, option, opponent) is `desc`, or None."""
    moves = np.asarray(turn.moves)
    if not len(moves):
        return None
    hit = np.flatnonzero((moves[:, :5] == np.asarray(desc)).all(axis=1))
    return int(hit[0]) if len(hit) else None


def _planes(turn, name):
    names = list(turn.names["tile_planes"])
    return np.asarray(turn.tiles)[names.index(name)]


def _critic_from_state(sd, obs_dim: int):
    """A PrivilegedCritic for state dict `sd` fed observations of `obs_dim`. A critic saved without unit status
    (B0's fog and privileged critics: 54 input planes) fed a unit-status observation (B0-US as the proposer: 59
    planes) is wrapped to drop the five unit-status planes first, which leaves exactly the observation it was
    trained on (the planes sit after every other plane, before the scalars)."""
    import torch
    from pol_env.Tribes.py.environment_contract import observation_layout
    from py_rl.cleanrl.cleanrl.privileged_critic import PrivilegedCritic

    norm = any(k.startswith("obs_normalizer") for k in sd)
    saved = int(sd["spatial_backbone.stem.0.weight"].shape[1])
    now = observation_layout(11, 11)
    if saved == now.spatial_channels or now.unit_status_end <= now.unit_status_start:
        critic = PrivilegedCritic(obs_dim, norm_obs=norm, value_norm=True)
        critic.load_state_dict(sd, strict=True)
        return critic.eval()
    width = now.unit_status_end - now.unit_status_start
    if saved != now.spatial_channels - width // now.n_tiles or obs_dim != now.expected_obs_dim:
        raise SystemExit(f"critic with {saved} input planes cannot read this {now.spatial_channels}-plane observation")
    keep = np.r_[0:now.unit_status_start, now.unit_status_end:now.expected_obs_dim]
    previous = os.environ.get("POLYVISION_UNIT_STATUS")
    os.environ["POLYVISION_UNIT_STATUS"] = "0"  # the critic sizes itself from the active layout
    try:
        critic = PrivilegedCritic(len(keep), norm_obs=norm, value_norm=True)
    finally:
        os.environ["POLYVISION_UNIT_STATUS"] = previous if previous is not None else "0"
    critic.load_state_dict(sd, strict=True)
    critic.eval()
    index = torch.as_tensor(keep, dtype=torch.long)

    class WithoutUnitStatus(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = critic

        def forward(self, x):
            return self.inner(x.index_select(-1, index))

    return WithoutUnitStatus().eval()


def load_fog_critic(path: Path, obs_dim: int):
    import torch

    return _critic_from_state(torch.load(path, map_location="cpu", weights_only=True), obs_dim)


def load_critic(model_path: Path, obs_dim: int):
    import torch
    from py_rl.cleanrl.cleanrl.privileged_critic import privileged_critic_path

    path = privileged_critic_path(str(model_path))
    if not os.path.exists(path):
        raise SystemExit(f"{path}: the search scores turns with the checkpoint's privileged critic, which is missing")
    return _critic_from_state(torch.load(path, map_location="cpu", weights_only=True), obs_dim)


class OpenerSeat:
    """A candidate that opens its turn with one given move (kind, source, target, option, opponent), then lets
    `seat` play (rank 3 counter-candidates)."""

    def __init__(self, seat, desc):
        self.seat, self.desc, self.opened = seat, tuple(desc), False

    def move(self, turn, turns_ended):
        if not self.opened:
            self.opened = True
            index = _find_move(turn, self.desc)
            if index is not None:
                return index
        return self.seat.move(turn, turns_ended)


def attack_options(turn):
    """The legal attacks of the mover with the engine's exact preview: a list of dicts (index, src, dst, dealt,
    taken, flags, kills, dies, attacker/defender kind, hp, max hp, cost). `dealt` is the defender's health on a kill
    and `taken` the attacker's health when it dies (the engine row has 0 there). Our own view only."""
    moves = np.asarray(turn.moves)
    previews = np.asarray(turn.previews) if getattr(turn, "previews", None) is not None else np.zeros((0, 4))
    if not len(moves) or previews.ndim != 2 or len(previews) != len(moves):
        return []
    kinds = pe.move_kinds(turn)
    ukind, health, vet = _planes(turn, "unit_kind"), _planes(turn, "unit_health"), _planes(turn, "unit_veteran")

    def unit(t):
        name = ab.UNIT_TO_OURS.get(int(ukind[t]), "WARRIOR")
        cost, hp, _, _ = pe.UNIT_STATS.get(name, pe.UNIT_STATS["WARRIOR"])
        return int(ukind[t]), max(1, int(health[t])), hp + (pe.VETERAN_HEALTH if int(vet[t]) == 1 else 0), cost

    out = []
    for i, k in enumerate(kinds):
        if k != "Attack" or int(previews[i][0]) == 0:
            continue
        src, dst = int(moves[i][1]), int(moves[i][2])
        flags = int(previews[i][3])
        ak, ahp, amax, acost = unit(src)
        dk, dhp, dmax, dcost = unit(dst)
        kills, dies = bool(flags & pe.PREVIEW_KILLS), bool(flags & pe.PREVIEW_ATTACKER_DIES)
        dealt = dhp if kills else int(previews[i][1])
        taken = ahp if dies else (int(previews[i][2]) if flags & pe.PREVIEW_RETALIATION else 0)
        out.append({"index": i, "src": src, "dst": dst, "dealt": dealt, "taken": taken, "flags": flags,
                    "kills": kills, "dies": dies, "akind": ak, "ahp": ahp, "amax": amax, "acost": acost,
                    "dkind": dk, "dhp": dhp, "dmax": dmax, "dcost": dcost})
    return out


# H1 weightings, one per tactical slot (cycled): kill = take killing attacks (value-weighted); soften = take an attack
# that leaves the target killable by another of our units' current preview; trade = also take non-killing attacks
# whose cost-weighted damage dealt is at least `trade` x what they take (None: leave them to the policy); ratio =
# block (mask from the policy) attacks taking more than `ratio` x what they deal, and any where the attacker dies;
# damaged = block attacks by a unit below this health fraction when another unit can attack the same target safely.
TACTICAL_WEIGHTINGS = (
    {"name": "kill_soften", "kill": True, "soften": True, "trade": None, "ratio": 1.0, "damaged": 0.5},
    {"name": "kill", "kill": True, "soften": False, "trade": None, "ratio": 1.0, "damaged": 0.5},
    {"name": "filter", "kill": False, "soften": False, "trade": None, "ratio": 1.0, "damaged": 0.5},
    {"name": "aggressive", "kill": True, "soften": True, "trade": 1.5, "ratio": 1.5, "damaged": 0.34},
    {"name": "careful", "kill": True, "soften": True, "trade": None, "ratio": 0.6, "damaged": 0.7},
    {"name": "kill_value", "kill": True, "soften": False, "trade": 1.0, "ratio": 1.0, "damaged": 0.5},
)
# --tactical-all only: no masking at all (TA with masking cut our kills in half); take a kill the attacker
# survives (+ soften), the policy plays everything else unchanged
TACTICAL_NOMASK = (
    {"name": "kill_only", "kill": True, "soften": False, "trade": None, "ratio": 1.0, "damaged": 0.0, "mask": False},
    {"name": "kill_soften_only", "kill": True, "soften": True, "trade": None, "ratio": 1.0, "damaged": 0.0, "mask": False},
    # narrow mask only (TA's losing-trade mask made B0 passive): drop an attack where our attacker dies and the
    # defender survives, unless another unit's current preview could then finish the defender; nothing forced
    {"name": "suicide_only", "kill": False, "soften": False, "trade": None, "ratio": 1.0, "damaged": 0.0,
     "mask": "suicide"},
    {"name": "kill_suicide", "kill": True, "soften": False, "trade": None, "ratio": 1.0, "damaged": 0.0,
     "mask": "suicide"},
)


def _trade_values(a):
    """(dealt, taken) in unit cost: health fraction x cost, a whole unit's cost on a kill or a death."""
    dealt = a["dcost"] if a["kills"] else a["dealt"] / a["dmax"] * a["dcost"]
    taken = a["acost"] if a["dies"] else a["taken"] / a["amax"] * a["acost"]
    return dealt, taken


def tactical_choice(attacks, w):
    """H1: (forced attack index or None, set of attack indices to mask from the policy) under weighting `w`."""
    if not attacks:
        return None, set()
    if w.get("mask") == "suicide":
        blocked = {a["index"] for a in attacks if a["dies"] and not a["kills"] and not any(
            b["dst"] == a["dst"] and b["src"] != a["src"] and not b["dies"] and b["dealt"] >= a["dhp"] - a["dealt"]
            for b in attacks)}
        kills = [a for a in attacks if w["kill"] and a["kills"] and not a["dies"]]
        if kills:  # as below: the most valuable target, by the attacker that survives with the least damage
            best = max(kills, key=lambda a: (a["dcost"], -_trade_values(a)[1], -a["acost"], -a["index"]))
            return best["index"], blocked
        return None, blocked
    blocked = set()
    for a in attacks:
        dealt, taken = _trade_values(a)
        if a["dies"] or (not a["kills"] and taken > w["ratio"] * dealt):
            blocked.add(a["index"])
    safe = [a for a in attacks if a["index"] not in blocked]
    for a in safe:  # a damaged attacker leaves the target to a healthier unit that can hit it safely
        if a["ahp"] < w["damaged"] * a["amax"] and any(b["dst"] == a["dst"] and b["src"] != a["src"]
                                                         and b["ahp"] >= w["damaged"] * b["amax"] for b in safe):
            blocked.add(a["index"])
    safe = [a for a in safe if a["index"] not in blocked]
    if not w.get("mask", True):
        blocked = set()  # the forced choices below still use only the safe attacks
    if w["kill"]:
        kills = [a for a in safe if a["kills"]]
        if kills:  # the most valuable target, by the cheapest attacker that survives with the least damage
            best = max(kills, key=lambda a: (a["dcost"], -_trade_values(a)[1], -a["acost"], -a["index"]))
            return best["index"], blocked
    if w["soften"]:
        soft = []
        for a in safe:
            if a["kills"]:
                continue
            left = a["dhp"] - a["dealt"]
            if any(b["dst"] == a["dst"] and b["src"] != a["src"] and b["dealt"] >= left for b in safe):
                soft.append(a)
        if soft:
            best = max(soft, key=lambda a: (a["dcost"], -_trade_values(a)[1], -a["index"]))
            return best["index"], blocked
    if w["trade"] is not None:
        good = [a for a in safe if _trade_values(a)[0] >= w["trade"] * max(_trade_values(a)[1], 1e-9)]
        if good:
            best = max(good, key=lambda a: (_trade_values(a)[0] - _trade_values(a)[1], -a["index"]))
            return best["index"], blocked
    return None, blocked


class TacticalSeat(pe.PolicySeat):
    """H1: the argmax policy with attacks chosen from the engine's exact attack previews (tactical_choice): a
    qualifying attack is played as soon as it is legal; the attacks it blocks are masked from the policy's choice
    (unless nothing else is legal). Reads the mover's own view only."""

    def __init__(self, encoder, act, weighting):
        super().__init__(encoder, act)
        self.w = weighting
        self.counts.update({"tactical_forced": 0, "tactical_masked": 0})

    def _move(self, turn, turns_ended):
        if self.pending is not None:
            return super()._move(turn, turns_ended)
        forced, blocked = tactical_choice(attack_options(turn), self.w)
        if forced is not None:
            self.counts["tactical_forced"] += 1
            return forced, "policy"
        if not blocked:
            return super()._move(turn, turns_ended)
        if hasattr(self.encoder, "translate_encode"):  # the turn memo (exact), as PolicySeat._move
            tr, enc = self.encoder.translate_encode(turn, turns_ended)
        else:
            tr = ab.translate(turn, turns_ended)
            enc = self.encoder.encode(tr.obs, tr.legal, turns_ended) if tr.legal else None
        if not tr.legal:
            return ab.heuristic_move(turn), "heuristic"
        if not enc.valid.any():
            return ab.heuristic_move(turn), "heuristic"
        bad = {g for g, raw in enc.id_to_raw.items() if int(tr.arena_index[int(raw)]) in blocked}
        valid = np.asarray(enc.valid).copy()
        mask = valid & ~np.isin(np.asarray(enc.ids), list(bad))
        if mask.any() and not np.array_equal(mask, valid):
            self.counts["tactical_masked"] += 1
            valid = mask
        gid = int(self.act(enc.vec, enc.ids, valid, enc.feats))
        raw = enc.id_to_raw.get(gid)
        if raw is None:
            raise RuntimeError(f"policy chose global id {gid} with no legal action")
        index = int(tr.arena_index[int(raw)])
        if pe.move_kind(turn, index) == "EndTurn" and enc.queued:
            self.pending = set(enc.queued)
            i = pe.deferred_capture_index(turn, turns_ended, self.pending)
            if i is not None:
                return i, "deferred_capture"
            self.pending = None
        return index, "policy"


class StructuredSeat:
    """A candidate that opens its turn with a fixed kind of move, then lets the policy play:
    "research": the j-th affordable research (cheapest first, cycling), once; "spend": Train moves (the cheapest,
    in the first city offering it) while any is affordable. Moves into a pending choice are left to the policy."""

    def __init__(self, seat, mode: str, j: int):
        self.seat, self.mode, self.j = seat, mode, int(j)
        self.opened = False
        self.counts = getattr(seat, "counts", {})

    def move(self, turn, turns_ended):
        if not self.opened:
            index = self._opening(turn)
            if index is not None:
                if self.mode == "research":
                    self.opened = True
                return index
            self.opened = True
        return self.seat.move(turn, turns_ended)

    def _opening(self, turn):
        moves = np.asarray(turn.moves)
        if not len(moves):
            return None
        names = list(turn.names["move_fields"])
        kind_id = int(turn.names["kinds"]["Research" if self.mode == "research" else "Train"])
        stars = int(turn.scalars[list(turn.names["scalar_fields"]).index("stars")])
        price = moves[:, names.index("price")]
        rows = [i for i in np.flatnonzero(moves[:, 0] == kind_id) if 0 <= int(price[i]) <= stars]
        if not rows:
            return None
        rows.sort(key=lambda i: (int(price[i]), int(moves[i, 1]), int(moves[i, 2]), int(moves[i, 3])))
        return int(rows[self.j % len(rows)]) if self.mode == "research" else int(rows[0])


class WatchedOpponent:
    """The opponent seat, wrapped so the world search hears of each of its moves as a human would see it: from
    our own view at that moment (the other seat's view while the opponent moves is ours). Only a move of a unit
    standing on a tile we see is used (world_sampler.ViewMemory.watch): we see where it stops, even in the clouds."""

    def __init__(self, opponent, searcher):
        self.opponent, self.searcher = opponent, searcher

    def reset(self, *a, **k):
        if hasattr(self.opponent, "reset"):
            try:
                self.opponent.reset(*a, **k)
            except TypeError:
                self.opponent.reset()

    @property
    def counts(self):
        return getattr(self.opponent, "counts", {})

    @counts.setter
    def counts(self, value):
        if hasattr(self.opponent, "counts"):
            self.opponent.counts = value

    def move_game(self, game) -> int:
        opp, turn = self.opponent, game.turn()
        if hasattr(opp, "move_game"):
            index = opp.move_game(game)
        elif hasattr(opp, "move"):
            index = opp.move(turn, game.turns_ended[game.mover()])
        else:
            index = opp(turn)
        kinds = {int(v): str(k) for k, v in turn.names["kinds"].items()}
        self.searcher.memory.watch(game.other_turn(), np.asarray(turn.moves)[int(index)], kinds)
        return int(index)

    def __getattr__(self, name):
        return getattr(self.opponent, name)


class WorldDiagnostics:
    """How good the sampled worlds were, against the true state: for the record only. It wraps the search seat
    for `play_game`, reads the true game after each plan (the search itself never sees these numbers), and
    reports its counters with the search's.

    diag_hidden_true / diag_hidden_near: per world, the true enemy units on tiles we have not explored, and how
    many of them have a sampled enemy unit within one tile; diag_guess / diag_guess_near: the sampled hidden units,
    and how many of them have a true hidden enemy unit within one tile; diag_capital_guesses / _exact / _near: worlds
    whose enemy capital was a guess (we had not seen it), and those that put it on (within one tile of) the true one;
    diag_star_error / diag_star_worlds: summed absolute error of the enemy's stars."""

    KEYS = ("diag_plans", "diag_hidden_true", "diag_hidden_near", "diag_guess", "diag_guess_near",
            "diag_capital_guesses", "diag_capital_exact", "diag_capital_near", "diag_star_error", "diag_star_worlds")

    def __init__(self, seat):
        self.seat = seat
        self.diag = {k: 0 for k in self.KEYS}

    def reset(self, seed=0):
        self.seat.reset(seed)

    @property
    def counts(self):
        return {**self.seat.counts, **self.diag}

    @counts.setter
    def counts(self, value):
        self.seat.counts = {k: v for k, v in value.items() if k not in self.KEYS}
        self.diag = {k: 0 for k in self.KEYS}

    @property
    def timing(self):
        return self.seat.timing

    def move_game(self, game) -> int:
        index = self.seat.move_game(game)
        if self.seat.just_planned:
            self._compare(game)
        return index

    def _compare(self, game):
        size = game.size
        mine, true = game.turn(), game.other_turn()
        enemy = 3 - game.mover()
        explored = _planes(mine, "explored") == 1
        owner, kind = _planes(true, "unit_owner"), _planes(true, "unit_kind")
        hidden = [i for i in np.flatnonzero((kind > 0) & (owner == enemy)) if not explored[i]]
        capital = [i for i in np.flatnonzero(_planes(true, "capital_of") == enemy)]
        stars = int(true.scalars[list(true.names["scalar_fields"]).index("stars")])
        d = self.diag
        d["diag_plans"] += 1
        for w in self.seat.last_worlds:
            guess = list(w.hidden_units)
            d["diag_hidden_true"] += len(hidden)
            d["diag_hidden_near"] += sum(any(pe._cheb(int(h), int(g), size) <= 1 for g in guess) for h in hidden)
            d["diag_guess"] += len(guess)
            d["diag_guess_near"] += sum(any(pe._cheb(int(h), int(g), size) <= 1 for h in hidden) for g in guess)
            if not w.capital_seen and capital and w.capital is not None:
                d["diag_capital_guesses"] += 1
                d["diag_capital_exact"] += int(int(w.capital) == int(capital[0]))
                d["diag_capital_near"] += int(pe._cheb(int(w.capital), int(capital[0]), size) <= 1)
            d["diag_star_error"] += abs(int(w.enemy_stars) - stars)
            d["diag_star_worlds"] += 1


def search_label(args) -> str:
    """What this run's search may know, for config.json and summary.json."""
    parts = ["polybots diagnostic (not canonical)"]
    if getattr(args, "worlds", 0):
        if getattr(args, "world_oracle", ""):
            parts.append(f"ORACLE ablation: the sampled worlds take {args.world_oracle} from the true state")
        parts.append(f"search on {args.worlds} sampled worlds per turn: the forks are worlds built from our own view "
                     "(tools/world_sampler.py), never the true state"
                     + (", critic of our view" if args.fog_critic else ", privileged critic on the sampled world")
                     + (", replies by a generic argmax champion" if args.reply else "")
                     + (f", worlds aggregated by {args.world_agg}" if args.world_agg != "mean" else "")
                     + (", watched moves (where seen enemy units stop)" if getattr(args, "watch_moves", False) else "")
                     + (f", {args.research_candidates} research candidates" if getattr(args, "research_candidates", 0) else "")
                     + (f", {args.spend_candidates} spend candidates" if getattr(args, "spend_candidates", 0) else "")
                     + (f", temperature {args.temperature}" if getattr(args, "temperature", 1.0) != 1.0 else "")
                     + (f", learned belief {args.belief}" if getattr(args, "belief", None) else "")
                     + (f", phase budget {args.phase_budget}" if getattr(args, "phase_budget", "") else "")
                     + (f", {args.deviation_candidates} deviation candidates" if getattr(args, "deviation_candidates", 0) else "")
                     + (f", {args.counter_candidates} counter-candidates in duplicate slots" if getattr(args, "counter_candidates", 0) else "")
                     + (f", {args.tactical_candidates} tactical candidates in duplicate slots" if getattr(args, "tactical_candidates", 0) else "")
                     + (f", every candidate tactical ({args.tactical_all})" if getattr(args, "tactical_all", None) else "")
                     + "".join(f", {k}={getattr(args, k)}" for k, d in (("terminal", "fixed"), ("replay_missing", "skip"),
                                                                       ("keep_argmax", "never"), ("replan_on", "all"))
                               if getattr(args, k, d) != d))
        return "; ".join(parts)
    if args.fog_critic and (not args.reply or args.reply_model == "champion"):
        parts.append("PARTLY ORACLE search: the score reads only our view"
                     + (" and the reply model is a generic argmax champion with no game memory" if args.reply else "")
                     + ", but the forks are still the true state (hidden units and terrain under fog take part)")
    else:
        parts.append("ORACLE search: forks the true state"
                     + (", critic sees our view only" if args.fog_critic else ", critic sees all"))
        if args.reply:
            parts.append("replies played by the real opponent policy" if args.reply_model == "exact"
                         else "replies by a generic argmax champion")
    return "; ".join(parts)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--learner-tribe", choices=sorted(ev.LEARNER_TRIBES), default="oumaji")
    p.add_argument("--opponents", nargs="+", default=["champion_polybots"])
    p.add_argument("--seeds", type=int, default=50)
    p.add_argument("--seats", type=int, nargs="+", default=[1, 2], choices=[1, 2])
    p.add_argument("--map", type=int, default=1)
    p.add_argument("--k", type=int, default=8, help="candidate turns (1 = the plain argmax policy)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-check-replay", action="store_true")
    p.add_argument("--record", type=Path, default=None,
                   help="write the search's chosen moves here as tools/kevinz_distill shards (for imitation)")
    p.add_argument("--worker", type=int, default=0, help="shard prefix and game ids with --record")
    p.add_argument("--first-seed", type=int, default=1, help="engine seeds first-seed .. first-seed + seeds - 1")
    p.add_argument("--fog-critic", type=Path, default=None,
                   help="score with this critic of our own view (tools/fog_critic.py) instead of phi + the privileged "
                        "critic")
    p.add_argument("--reply-model", choices=["exact", "champion"], default="exact",
                   help="with --reply: exact = a copy of the real opponent (champion_polybots argmax, with its game "
                        "memory; ORACLE); champion = a generic argmax champion with fresh memory, against any opponent")
    p.add_argument("--trace", action="store_true", help="per-learner-turn trace in each episode row (diagnostic)")
    p.add_argument("--counter-candidates", type=int, default=0,
                   help="rank 3: refill up to N duplicate candidates' slots with turns that answer the kills the reply "
                        "model makes after the argmax candidate (attack the attacker, dodge, retreat to a city)")
    p.add_argument("--tactical-candidates", type=int, default=0,
                   help="H1: refill up to N duplicate candidates' slots with the argmax turn re-played with attacks "
                        "chosen from the engine's exact attack previews (kills, soften-then-kill, no losing trades)")
    p.add_argument("--tactical-all", default=None,
                   help="H1 arm TA: every policy candidate plays through TacticalSeat with this weighting "
                        "(kill_soften, kill, filter, aggressive, careful, kill_value)")
    p.add_argument("--reply", action="store_true",
                   help="score each candidate after the opponent's whole reply (champion_polybots only; ORACLE: "
                        "the forks use the real opponent policy)")
    p.add_argument("--worlds", type=int, default=0,
                   help="play each candidate in N worlds sampled from our own view (tools/world_sampler.py; needs "
                        "the patched engine, tools/engine_patches) and average the score; 0 = forks of the true game")
    p.add_argument("--max-replans", type=int, default=8,
                   help="with --worlds: plans per turn after the first, when the real game departs from the world")
    p.add_argument("--no-lockstep", action="store_true",
                   help="with --worlds: finish the forks one by one (the slower path, for checking the lockstep one)")
    p.add_argument("--terminal", choices=["fixed", "critic"], default="fixed",
                   help="with --worlds: score a world that ended by the outcome reward (fixed: win 30 / loss -10, B1) "
                        "or by constants on the fog critic's scale (critic: --win-value / --loss-value)")
    p.add_argument("--win-value", type=float, default=100.0, help="with --terminal critic")
    p.add_argument("--loss-value", type=float, default=-30.0, help="with --terminal critic")
    p.add_argument("--replay-missing", choices=["skip", "stop"], default="skip",
                   help="with --worlds: a candidate move missing in another world is skipped (B1) or ends that replay")
    p.add_argument("--keep-argmax", choices=["never", "majority"], default="never",
                   help="with --worlds: majority = play the argmax turn unless the best candidate beats it in most worlds")
    p.add_argument("--replan-on", choices=["all", "decisions"], default="all",
                   help="with --worlds: replan on any view difference (B1) or on units, cities and stars only")
    p.add_argument("--watch-moves", action="store_true",
                   help="with --worlds: the search hears where enemy units it can see stop, also in the clouds, as "
                        "a human watching the opponent's turn does (world_sampler.ViewMemory.watch)")
    p.add_argument("--research-candidates", type=int, default=0,
                   help="the last N candidates each open the turn with a different affordable research")
    p.add_argument("--spend-candidates", type=int, default=0,
                   help="M candidates (before the research ones) first train units while any is affordable")
    p.add_argument("--temperature", type=float, default=1.0,
                   help="sampling temperature of the sampled candidates (k > 0); candidate 0 stays the argmax")
    p.add_argument("--belief", type=Path, default=None,
                   help="with --worlds: a learned belief model (tools/belief_model.load_belief) for the sampler's "
                        "hidden units, cities and capital")
    p.add_argument("--phase-budget", default="",
                   help='with --worlds: K and worlds by our turn, e.g. "0-7:64x8,8-12:32x4,13-:16x2" (overrides --k, '
                        "--worlds on the turns it covers)")
    p.add_argument("--deviation-candidates", type=int, default=0,
                   help="candidates 1..N: the argmax turn with the second-ranked choice at decision N-1")
    p.add_argument("--two-ply", action="store_true",
                   help="with --reply: after the reply, the argmax policy plays our next turn and the critic scores that")
    p.add_argument("--extra-cycles", type=int, default=0,
                   help="after the reply, N more (our argmax turn, reply) cycles before the score")
    p.add_argument("--halving", default="",
                   help='with --worlds --reply: successive halving "H1,H2": the best H1 candidates get two-ply, the '
                        "best H2 of those another reply (phase 3)")
    p.add_argument("--turn-deadline", type=float, default=None,
                   help="finals only: wall-clock seconds per turn (deeper levels and replans stop past it)")
    p.add_argument("--cap-fallback", choices=["argmax", "plan"], default="argmax",
                   help="at --max-replans (or the deadline): argmax = the argmax policy plays the rest of the turn; "
                        "plan = the current plan keeps playing")
    p.add_argument("--world-agg", default="mean",
                   help="with --worlds: mean, min, quantile:Q or meanstd:C over the worlds' scores")
    p.add_argument("--world-oracle", default="",
                   help="ORACLE ablation (never a fair agent): comma list of hidden components the sampler takes "
                        "from the true state: " + ",".join(("units", "cities", "terrain", "economy")))
    p.add_argument("--eval-id", default=None)
    p.add_argument("--output-root", type=Path, default=REPO_ROOT / "outputs/evaluations")
    p.add_argument("--baseline", type=Path, default=None)
    args = p.parse_args(argv)

    from pol_env.Tribes.py.environment_contract import read_checkpoint_metadata
    from tools.evaluate_combat import clear_training_only_environment, environment_settings

    model = args.model_path.resolve()
    meta = read_checkpoint_metadata(str(model))
    rules, max_turns, max_legal = environment_settings(meta, "polytopia_2_15", 20)
    horizon = max_turns
    removed = clear_training_only_environment(os.environ)
    os.environ.update({"POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1", "POLYVISION_FOG_MEMORY": "0"})
    ef = pe.import_engine()
    rules_path = os.environ.get(pe.RULES_ENV_VAR) or None
    pe.use_rule_ids(rules_path)
    encoder = pe.WrapperEncoder(pe.start_tribes_wrapper(rules=rules, max_turns=horizon, max_legal_actions=max_legal,
                                                        meta=meta))
    snap = pe.load_snapshot(str(model), encoder)
    critic = load_critic(model, int(np.prod(encoder.observation_space.shape)))
    weights = pe.load_combat_reward_weights()
    writer = SearchDataWriter(args.record, meta, args.worker) if args.record else None
    learner = TurnSearchSeat(snap, encoder, critic, weights, horizon, ef, 11, rules_path, args.k,
                             check_replay=not args.no_check_replay, reply=args.reply, max_turns=max_turns,
                             fog_critic=load_fog_critic(args.fog_critic, int(np.prod(encoder.observation_space.shape)))
                             if args.fog_critic else None, reply_model=args.reply_model, writer=writer,
                             worlds=args.worlds, max_replans=args.max_replans, world_agg=args.world_agg,
                             world_oracle=tuple(c for c in args.world_oracle.split(",") if c),
                             terminal=args.terminal, terminal_values=(args.win_value, args.loss_value),
                             replay_missing=args.replay_missing, keep_argmax=args.keep_argmax,
                             replan_on=args.replan_on, research_candidates=args.research_candidates,
                             spend_candidates=args.spend_candidates, temperature=args.temperature,
                             belief=_load_belief(args.belief) if args.belief else None,
                             phase_budget=parse_phase_budget(args.phase_budget),
                             deviation_candidates=args.deviation_candidates, two_ply=args.two_ply,
                             extra_cycles=args.extra_cycles,
                             halving=[int(x) for x in args.halving.split(",")] if args.halving else None,
                             turn_deadline=args.turn_deadline, cap_fallback=args.cap_fallback,
                             counter_candidates=args.counter_candidates,
                             tactical_candidates=args.tactical_candidates, tactical_all=args.tactical_all)
    if args.no_lockstep:
        learner.lockstep = False
    seat = WorldDiagnostics(learner) if args.worlds else learner
    game = RecordingGame(pe.make_batch(ef, 11, rules=rules_path), ef)
    games = ev.schedule(args.opponents, range(args.first_seed, args.first_seed + args.seeds), tuple(args.seats), args.map,
                        learner_tribe=ev.LEARNER_TRIBES[args.learner_tribe])
    eval_id = args.eval_id or f"search_k{args.k}_{model.stem}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    out_dir = args.output_root / eval_id
    out_dir.mkdir(parents=True, exist_ok=False)
    config = {"schema_version": ev.SCHEMA_VERSION,
              "label": search_label(args) + ("; two-ply scoring: after the reply our next turn is played by the argmax policy" if args.two_ply else "")
              + (f"; {args.extra_cycles} extra (our turn, reply) cycles before the score" if args.extra_cycles else "")
              + (f"; successive halving {args.halving}" if args.halving else "")
              + (f"; turn deadline {args.turn_deadline} s (wall clock)" if args.turn_deadline else ""),
              "engine": "polybots", "search": {"kind": "best_of_k_turns", "k": args.k,
                                               "score": ("fog critic" if args.fog_critic else "phi + privileged critic")
                                               + (" after the opponent's reply" if args.reply else ""),
                                               "fog_critic": str(args.fog_critic) if args.fog_critic else None,
                                               "reply": args.reply, "reply_model": args.reply_model if args.reply else None,
                                               "worlds": args.worlds, "world_agg": args.world_agg,
                                               "terminal": args.terminal, "win_value": args.win_value,
                                               "loss_value": args.loss_value, "replay_missing": args.replay_missing,
                                               "keep_argmax": args.keep_argmax, "replan_on": args.replan_on,
                                               "lockstep": not args.no_lockstep, "watch_moves": args.watch_moves,
                                               "research_candidates": args.research_candidates,
                                               "spend_candidates": args.spend_candidates,
                                               "temperature": args.temperature,
                                               "belief": str(args.belief) if args.belief else None,
                                               "phase_budget": args.phase_budget or None,
                                               "deviation_candidates": args.deviation_candidates,
                                               "two_ply": args.two_ply, "extra_cycles": args.extra_cycles,
                                               "halving": args.halving or None, "turn_deadline": args.turn_deadline,
                                               "cap_fallback": args.cap_fallback,
                                               "counter_candidates": args.counter_candidates,
                                               "tactical_candidates": args.tactical_candidates,
                                               "tactical_all": args.tactical_all,
                                               "world_oracle": args.world_oracle or None,
                                               "max_replans": args.max_replans if args.worlds else None,
                                               "oracle": (not args.worlds) or bool(args.world_oracle)},
              "learner_tribe": args.learner_tribe, "model_path": str(model),
              "checkpoint_environment_version": meta.get("phase1_environment_version"),
              "opponents": args.opponents, "seeds": [args.first_seed, args.first_seed + args.seeds - 1], "record": str(args.record) if args.record else None, "seats": args.seats, "map": args.map,
              "policy": "argmax", "seed": args.seed, "max_turns": max_turns, "encoder_horizon": horizon,
              "removed_training_settings": removed, "started": datetime.now(timezone.utc).isoformat()}
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True, default=str) + "\n")
    rows, opponents = [], {}
    with open(out_dir / "episodes.jsonl", "w") as fh:
        for g in games:
            if pe.is_champion_spec(g.opponent):
                if g.opponent not in opponents:
                    opponents[g.opponent] = pe.make_kevinz_seat(g.opponent, ef, 11)
                opp = opponents[g.opponent]
            elif g.opponent.startswith("snapshot:"):  # another checkpoint, argmax (as evaluate_polybots)
                if g.opponent not in opponents:
                    snap_opp = ev.make_opponent(g.opponent, encoder, g.seed)
                    opponents[g.opponent] = (snap_opp, pe.PolicySeat(encoder.copy(), snap_opp.act))
                snap_opp, opp = opponents[g.opponent]
                snap_opp.reseed(args.seed * 100_003 + g.index)
            else:
                opp = ev.make_opponent(g.opponent, encoder, g.seed)
            learner.opponent = opp
            if args.watch_moves:
                opp = WatchedOpponent(opp, learner)
            if learner.world_oracle:  # ORACLE ablation: the true state, for the named components only
                learner.oracle_truth = lambda: json.loads(game.batch.export_state(game.slot))
            t0 = time.perf_counter()
            row = ev.play_game(game, g, seat, opp, max_turns, trace=args.trace)  # adds learner_kevinz_<count> (the search's counts)
            rows.append(row)
            if writer is not None:
                writer.end_game(row["outcome"])
            fh.write(json.dumps(row, sort_keys=True) + "\n")
            fh.flush()
            print(f"[{len(rows)}/{len(games)}] {g.opponent} seed {g.seed} seat {g.seat}: {row['outcome']} "
                  f"({time.perf_counter() - t0:.1f}s) {json.dumps(ev.summarize(rows))}", flush=True)
    if writer is not None:
        writer.flush()
    summary = {"schema_version": ev.SCHEMA_VERSION, "label": config["label"], "by_opponent": ev.summarize(rows),
               "games": len(rows), "timing_seconds": {k: round(v, 1) for k, v in learner.timing.items()},
               "finished": datetime.now(timezone.utc).isoformat()}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    if args.baseline is not None:
        base = [json.loads(line) for line in open(args.baseline / "episodes.jsonl")]
        keys = {(r["opponent"], r["seed"], r["seat"], r["map"]) for r in rows}
        base = [r for r in base if (r["opponent"], r["seed"], r["seat"], r["map"]) in keys]
        pair = {"baseline": str(args.baseline), "by_opponent": ev.paired(rows, base)}
        (out_dir / "paired.json").write_text(json.dumps(pair, indent=2, sort_keys=True) + "\n")
        print(json.dumps(pair, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
