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
                 reply=False, max_turns=None, fog_critic=None, reply_model="exact", writer=None):
        import torch

        self.snap, self.encoder, self.critic = snap, encoder, critic
        self.reward = pe.CombatReward(reward_weights, horizon)
        self.ef, self.size, self.k = ef, int(size), int(k)
        self.sim = pe.make_batch(ef, size, games=self.k, rules=rules_path)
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
        self.timing = {"replay": 0.0, "rollout": 0.0, "score": 0.0, "reply": 0.0}

    def reset(self, seed=0):
        self.queue, self.queue_kinds, self.queue_records = [], [], []
        self.expected = None  # (history length, the moves we expect next: our plan, then the predicted reply)
        self.snap.reseed(int(seed))

    # --- the real game ---------------------------------------------------------------------------------------

    def move_game(self, game) -> int:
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

    def _act(self, deterministic):
        def act(vec, ids, valid, feats):
            self.snap.deterministic = deterministic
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

    def _play_reply(self, fork, me) -> float:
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
        return self._score(fork)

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
            seat = pe.PolicySeat(self.encoder.copy(), self._act(k == 0))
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


def _planes(turn, name):
    names = list(turn.names["tile_planes"])
    return np.asarray(turn.tiles)[names.index(name)]


def load_fog_critic(path: Path, obs_dim: int):
    import torch
    from py_rl.cleanrl.cleanrl.privileged_critic import PrivilegedCritic

    sd = torch.load(path, map_location="cpu", weights_only=True)
    critic = PrivilegedCritic(obs_dim, norm_obs=any(k.startswith("obs_normalizer") for k in sd), value_norm=True)
    critic.load_state_dict(sd, strict=True)
    critic.eval()
    return critic


def load_critic(model_path: Path, obs_dim: int):
    import torch
    from py_rl.cleanrl.cleanrl.privileged_critic import PrivilegedCritic, privileged_critic_path

    path = privileged_critic_path(str(model_path))
    if not os.path.exists(path):
        raise SystemExit(f"{path}: the search scores turns with the checkpoint's privileged critic, which is missing")
    sd = torch.load(path, map_location="cpu", weights_only=True)
    critic = PrivilegedCritic(obs_dim, norm_obs=any(k.startswith("obs_normalizer") for k in sd), value_norm=True)
    critic.load_state_dict(sd, strict=True)
    critic.eval()
    return critic


def search_label(args) -> str:
    """What this run's search may know, for config.json and summary.json."""
    parts = ["polybots diagnostic (not canonical)"]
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
    p.add_argument("--reply", action="store_true",
                   help="score each candidate after the opponent's whole reply (champion_polybots only; ORACLE: "
                        "the forks use the real opponent policy)")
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
                             if args.fog_critic else None, reply_model=args.reply_model, writer=writer)
    game = RecordingGame(pe.make_batch(ef, 11, rules=rules_path), ef)
    games = ev.schedule(args.opponents, range(args.first_seed, args.first_seed + args.seeds), tuple(args.seats), args.map,
                        learner_tribe=ev.LEARNER_TRIBES[args.learner_tribe])
    eval_id = args.eval_id or f"search_k{args.k}_{model.stem}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    out_dir = args.output_root / eval_id
    out_dir.mkdir(parents=True, exist_ok=False)
    config = {"schema_version": ev.SCHEMA_VERSION,
              "label": search_label(args),
              "engine": "polybots", "search": {"kind": "best_of_k_turns", "k": args.k,
                                               "score": ("fog critic" if args.fog_critic else "phi + privileged critic")
                                               + (" after the opponent's reply" if args.reply else ""),
                                               "fog_critic": str(args.fog_critic) if args.fog_critic else None,
                                               "reply": args.reply, "reply_model": args.reply_model if args.reply else None,
                                               "oracle": True},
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
            t0 = time.perf_counter()
            row = ev.play_game(game, g, learner, opp, max_turns)  # adds learner_kevinz_<count> (the search's counts)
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
