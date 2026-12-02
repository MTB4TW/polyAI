#!/usr/bin/env python
"""Distillation data from kevinz917's bots: games on their engine, labelled by their policy over OUR legal actions.

    python tools/kevinz_distill/generate.py --out runs/distill_data/selfplay --games 200 --worker 0 \
        --interface runs/league4m/combat_pcritic_t1_league_swap_4m.cleanrl_model

Every game is 11x11 Drylands, each side up to --max-turns of its own turns or until the game is won. Two engines:
  --engine kevinz    (default) their engine (tools/kevinz_bot.engine, rules 123, a side wins by taking the last
                     city), Bardur against Bardur (it has only Bardur); their policy server labels (op "label").
  --engine polybots  polybots-engine (engine_fast, rules 124, capital win), the setup our polybots runs train in:
                     the learner seat plays --learner-tribe (default Oumaji), alternating seat 1 and 2 by game, the
                     other seat Bardur (the only tribe the champion knows). The champion ported to numpy
                     (tools/kevinz_bot/champion.py) labels and plays. --record learner (default) keeps only the
                     learner seat's positions; the other seat's moves are then the champion's argmax/sample alone.
                     The champion was trained on Bardur only, so its labels for Oumaji positions are its best guess
                     about an unfamiliar tribe (no tribe input), not an expert's.
At each decision of a recorded seat:
  - our observation and legal actions, encoded exactly as the policy sees them (tools/arena_bot.translate and the
    Tribes wrapper's own encoding, the --interface checkpoint's environment version);
  - the teacher's probability of each of our legal actions: their policy is autoregressive (family, source tile,
    target), so a full move's probability is the product of the three conditionals (tools/kevinz_bot/server.py
    op "label"); each of our legal actions is one of their catalog entries (the move row it was translated from);
  - the mass the teacher puts on moves our interface cannot express (and on which kinds);
  - the teacher's value (the champion's value head, fitted on the fog-of-war view: the mover's side, about -1..1);
  - the privileged observation (both views merged), for the privileged critic;
  - when the game ends, its outcome for that seat (+1 win, -1 loss, 0 not decided).

Who plays (--mode):
  selfplay  the teacher plays both seats (each game greedy or sampled at --temperature, --greedy-prob);
  student   the --student checkpoint plays one seat (alternating), the teacher the other. With --beta B the
            student seat plays the teacher's move with probability B (DAgger's mixture); the student's positions
            are the ones DAgger adds. Both seats are recorded.

Seeds: --seed-base + worker * 1,000,000 + game, from 1,000,000 up (the evaluator uses seeds 1..N, never trained on).
Data never goes in git (write it under runs/, which is ignored): shards are .npz files, see SHARD_FIELDS.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pol_env.Tribes.py import polybots_env as pe  # noqa: E402

SCHEMA = "kevinz_distill_v1"
# Per position: obs [D] f32, priv [D] f32, value f32 (teacher), unexpressed f32 (teacher mass on moves we cannot
# express), outcome i8, seat i8, role i8 (0 teacher seat, 1 student seat), turn i16 (the mover's turns ended), round
# i16, game i32, chosen i16 (slot played, -1: a move we cannot express), legal_start i64 (into the legal arrays).
# tribe i8 (the mover's game tribe id; older shards have none: Bardur).
# Per legal action (positions' valid slots, in slot order): ids i32 (global action id), feats [47] f32, teacher f32.
SHARD_FIELDS = ("obs", "priv", "value", "unexpressed", "outcome", "seat", "role", "turn", "round", "game", "chosen",
                "tribe", "legal_start", "ids", "feats", "teacher")
TRIBES = {"bardur": pe.TRIBE_BARDUR, "imperius": pe.TRIBE_IMPERIUS, "xinxi": pe.TRIBE_XIN_XI, "oumaji": pe.TRIBE_OUMAJI}
TEACHER, STUDENT = 0, 1


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--interface", type=Path, required=True,
                   help="a checkpoint whose interface (environment version) the observations are encoded with")
    p.add_argument("--engine", choices=["kevinz", "polybots"], default="kevinz",
                   help="their engine (Bardur mirror) or polybots-engine (--learner-tribe against Bardur)")
    p.add_argument("--learner-tribe", choices=sorted(TRIBES), default="oumaji",
                   help="--engine polybots: the tribe of the learner seat (the student's, in --mode student)")
    p.add_argument("--record", choices=["learner", "both"], default="learner",
                   help="--engine polybots: record the learner seat only, or both seats")
    p.add_argument("--mode", choices=["selfplay", "student"], default="selfplay")
    p.add_argument("--student", type=Path, default=None, help="--mode student: the checkpoint playing one seat")
    p.add_argument("--student-sampled", action="store_true", help="the student samples (default: highest logit)")
    p.add_argument("--beta", type=float, default=0.0, help="student mode: chance the student seat plays the teacher's move")
    p.add_argument("--teacher", default="champion", help="their bot: champion | hero-1v1 | path to their .npz")
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--seed-base", type=int, default=pe.TRAINING_SEED_BASE)
    p.add_argument("--max-turns", type=int, default=30, help="each side's own turns")
    p.add_argument("--max-rounds", type=int, default=60, help="their engine's round cap")
    p.add_argument("--temperature", type=float, default=1.0, help="sampled teacher games: softmax temperature")
    p.add_argument("--greedy-prob", type=float, default=0.5, help="share of games in which the teacher plays greedy")
    p.add_argument("--shard-positions", type=int, default=4000)
    p.add_argument("--no-priv", action="store_true", help="do not store the privileged observation")
    args = p.parse_args(argv)
    if args.mode == "student" and args.student is None:
        p.error("--mode student needs --student")
    if args.engine == "polybots" and args.teacher != "champion":
        p.error("--engine polybots: the teacher is the ported champion (--teacher champion)")
    return args


# --- the teacher's distribution over our legal actions -------------------------------------------------------

def catalog_rows(batch) -> np.ndarray:
    """Flat catalog index of each move row of the kevinz engine shim (its (family, source, target))."""
    from tools.kevinz_bot import engine as ke

    widths = np.array([b for _, b in ke.family_shapes(batch.size)], np.int64)
    t = np.asarray(batch.move_triples(), np.int64).reshape(-1, 3)
    return batch._offsets[t[:, 0]] + t[:, 1] * widths[t[:, 0]] + t[:, 2]


def teacher_over_slots(row_logp: np.ndarray, tr, enc, kinds) -> tuple[np.ndarray, float, dict, np.ndarray]:
    """(probability of each valid slot, mass on rows no slot plays, that mass by move kind, row of each slot)."""
    slots = np.flatnonzero(enc.valid)
    rows = np.array([int(tr.arena_index[enc.id_to_raw[int(enc.ids[j])]]) for j in slots], np.int64)
    p_rows = np.exp(row_logp.astype(np.float64))
    p = p_rows[rows]
    missing = np.ones(len(p_rows), bool)
    missing[rows] = False
    by_kind: dict = {}
    for i in np.flatnonzero(missing & (p_rows > 1e-6)):
        by_kind[kinds[i]] = by_kind.get(kinds[i], 0.0) + float(p_rows[i])
    return p.astype(np.float32), float(max(0.0, 1.0 - p.sum())), by_kind, rows


class KevinzTeacher:
    """Their policy server labelling the kevinz engine shim's state."""

    def __init__(self, batch, client):
        self.batch, self.client = batch, client
        self.path = client.path

    def reset(self, seed: int):
        pass

    def label(self, game, turn):
        """(log p of each legal move row, value, each row's family, each row's source, the game round)."""
        idx, logp, value, _info = self.client.teacher_label(self.batch.export_state())
        flat = catalog_rows(self.batch)
        lp = dict(zip(idx.tolist(), logp.tolist()))
        row_logp = np.array([lp.get(int(f), -np.inf) for f in flat])
        if not np.isfinite(row_logp).all():
            raise RuntimeError("a legal move of the shim has no teacher label (the two legal masks differ)")
        t = np.asarray(self.batch.move_triples(), np.int64).reshape(-1, 3)
        return row_logp, float(value), t[:, 0], t[:, 1], int(self.batch.turn_number())

    def played(self, game, turn, index: int):
        pass

    def close(self):
        self.client.close()


class ChampionTeacher:
    """kevinz917's champion ported to numpy (tools/kevinz_bot/champion.py) on polybots-engine: labels a state from
    the mover's own view, and remembers each seat's moves as its ChampionSeat does (Memory)."""

    def __init__(self, seed: int = 0):
        from tools.kevinz_bot import champion as kc

        self.kc = kc
        self.policy = kc.ChampionPolicy(seed=seed)
        self.path = kc.weights_path()
        self.memory = {1: kc.Memory(), 2: kc.Memory()}
        self.views = {}

    def reset(self, seed: int):
        self.memory = {1: self.kc.Memory(), 2: self.kc.Memory()}

    def _view(self, game, turn):
        kc = self.kc
        v = kc.build_view(turn, game.other_turn(), self.memory[game.mover()], kc.progression_row(game),
                          kc._output_row(game, "city_work"))
        board, glob = kc.encode(v, int(turn.size))
        return v, board, glob, kc.catalog(turn)

    def label(self, game, turn):
        v, board, glob, cat = self._view(game, turn)
        n = len(turn.moves)
        row_logp = np.full(n, -np.inf)
        fam, src = np.full(n, -1, np.int64), np.full(n, -1, np.int64)
        if cat.entries:
            lp, value = self.policy.label(board, glob, cat, int(turn.size))
            for triple, i in cat.entries.items():
                row_logp[i] = lp.get(triple, -np.inf)
                fam[i], src[i] = triple[0], triple[1]
        else:
            value = 0.0
        self.views[game.mover()] = int(v["turn"])
        return row_logp, float(value), fam, src, int(v["turn"])

    def move(self, game, turn, sample: bool) -> int:
        """The champion's own move without a full label (a seat that is not recorded)."""
        v, board, glob, cat = self._view(game, turn)
        self.views[game.mover()] = int(v["turn"])
        if not cat.entries:
            from tools import arena_bot as ab
            return int(ab.heuristic_move(turn))
        self.policy.sample = bool(sample)
        triple, _, _ = self.policy.act(board, glob, cat, int(turn.size))
        return int(cat.entries[triple])

    def played(self, game, turn, index: int):
        """Remember the mover's move (whoever chose it: the memory is that seat's game facts)."""
        kinds = {int(val): str(k) for k, val in turn.names["kinds"].items()}
        mover = game.mover()
        self.memory[mover].played(np.asarray(turn.moves)[int(index)], kinds, self.views.get(mover, 0))

    def close(self):
        pass


def greedy_row(fam, src, row_logp) -> int:
    """Their deterministic play (network.sample_from, deterministic): argmax family, then source, then target.
    Rows with no label (log p -inf: moves outside their catalog) are never chosen."""
    def lse(x):
        m = x.max()
        return m + np.log(np.exp(x - m).sum())
    ok = np.isfinite(row_logp)
    fams = np.unique(fam[ok])
    f = fams[int(np.argmax([lse(row_logp[fam == f]) for f in fams]))]
    in_f = (fam == f) & ok
    srcs = np.unique(src[in_f])
    s = srcs[int(np.argmax([lse(row_logp[in_f & (src == s)]) for s in srcs]))]
    sel = np.flatnonzero(in_f & (src == s))
    return int(sel[int(np.argmax(row_logp[sel]))])


# --- shards ------------------------------------------------------------------------------------------------------

class ShardWriter:
    def __init__(self, out: Path, worker: int, limit: int, meta: dict):
        self.out, self.worker, self.limit, self.meta = out, worker, limit, meta
        self.index = 0
        self.positions = 0
        self._reset()

    def _reset(self):
        self.pos = {k: [] for k in ("obs", "priv", "value", "unexpressed", "outcome", "seat", "role", "turn", "round",
                                    "game", "chosen", "tribe")}
        self.legal = {"ids": [], "feats": [], "teacher": []}

    def add(self, game_rows: list):
        for r in game_rows:
            for k in self.pos:
                self.pos[k].append(r[k])
            for k in self.legal:
                self.legal[k].append(r[k])
        if len(self.pos["obs"]) >= self.limit:
            self.flush()

    def flush(self):
        n = len(self.pos["obs"])
        if n == 0:
            return
        counts = np.array([len(x) for x in self.legal["ids"]], np.int64)
        data = {
            "obs": np.stack(self.pos["obs"]).astype(np.float32),
            "value": np.asarray(self.pos["value"], np.float32),
            "unexpressed": np.asarray(self.pos["unexpressed"], np.float32),
            "outcome": np.asarray(self.pos["outcome"], np.int8), "seat": np.asarray(self.pos["seat"], np.int8),
            "role": np.asarray(self.pos["role"], np.int8), "turn": np.asarray(self.pos["turn"], np.int16),
            "round": np.asarray(self.pos["round"], np.int16), "game": np.asarray(self.pos["game"], np.int32),
            "chosen": np.asarray(self.pos["chosen"], np.int16), "tribe": np.asarray(self.pos["tribe"], np.int8),
            "legal_start": np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
            "ids": np.concatenate(self.legal["ids"]).astype(np.int32),
            "feats": np.concatenate(self.legal["feats"]).astype(np.float32),
            "teacher": np.concatenate(self.legal["teacher"]).astype(np.float32),
            "meta": np.array(json.dumps(self.meta)),
        }
        if self.pos["priv"] and self.pos["priv"][0] is not None:
            data["priv"] = np.stack(self.pos["priv"]).astype(np.float32)
        self.out.mkdir(parents=True, exist_ok=True)
        path = self.out / f"w{self.worker:03d}_s{self.index:04d}.npz"
        np.savez_compressed(path, **data)
        self.positions += n
        self.index += 1
        self._reset()


# --- one game ----------------------------------------------------------------------------------------------------

def seat_tribes(args, game_index: int):
    """(the learner seat, the game tribes of seats 1 and 2). Their engine: a Bardur mirror, the learner seat
    alternating (it matters only in --mode student). polybots: --learner-tribe in the learner seat, Bardur in the other."""
    learner_seat = 1 + game_index % 2
    if args.engine == "kevinz":
        return learner_seat, (pe.TRIBE_BARDUR, pe.TRIBE_BARDUR)
    ours = TRIBES[args.learner_tribe]
    return learner_seat, ((ours, pe.TRIBE_BARDUR) if learner_seat == 1 else (pe.TRIBE_BARDUR, ours))


def play_game(game, teacher, encoders, args, game_index: int, seed: int, student, rng, stats: dict):
    """Play one game; returns its recorded positions (dicts) with outcomes filled in."""
    learner_seat, tribes = seat_tribes(args, game_index)
    game.reset(seed, list(tribes), 1, pe.MODE_MIGHT, 3000)
    teacher.reset(seed)
    student_seat = learner_seat if student is not None else -1
    recorded = {1, 2} if args.engine == "kevinz" or args.record == "both" else {learner_seat}
    greedy = rng.random() < args.greedy_prob
    pending = None  # the student's deferred village captures (the env plays them at its END_TURN)
    rows, this_turn = [], 0
    while game.playing():
        mover = game.mover()
        if game.turns_ended[mover] >= args.max_turns:
            break
        turn = game.turn()
        role = STUDENT if mover == student_seat else TEACHER
        if this_turn >= 200:
            index = pe.end_turn_index(turn)
        elif role == STUDENT and pending is not None:
            i = pe.deferred_capture_index(turn, game.turns_ended[mover], pending)
            index = i if i is not None else pe.end_turn_index(turn)
            if i is None:
                pending = None
        elif mover not in recorded and role == TEACHER:
            index = teacher.move(game, turn, sample=not greedy)
        else:
            index = decide(game, teacher, encoders[mover], args, turn, mover, role, game_index, greedy,
                           student, rng, rows, stats, tribes[mover - 1])
            if isinstance(index, tuple):  # the student ended its turn with village captures held back
                index, pending = index
        teacher.played(game, turn, index)
        kind = game.play(index)
        this_turn = 0 if kind == "EndTurn" else this_turn + 1
    winner = game.winner() if game.status == pe.STATUS_ENDED else 0
    for r in rows:
        r["outcome"] = 0 if winner <= 0 else (1 if winner == r["seat"] else -1)
    stats["games"] += 1
    stats["wins_seat1"] += int(winner == 1)
    stats["wins_seat2"] += int(winner == 2)
    if student is not None:
        stats["student_wins"] += int(winner == student_seat)
        stats["student_losses"] += int(winner > 0 and winner != student_seat)
    return rows


def decide(game, teacher, encoder, args, turn, mover, role, game_index, greedy, student, rng, rows, stats, tribe):
    turns = game.turns_ended[mover]
    tr = pe.ab.translate(turn, turns)
    enc = encoder.encode(tr.obs, tr.legal, turns)
    t0 = time.perf_counter()
    row_logp, value, fam, src, game_round = teacher.label(game, turn)
    stats["label_seconds"] += time.perf_counter() - t0
    kinds = pe.move_kinds(turn)
    # the teacher's own move (its seat, or the student seat with probability beta)
    teacher_plays = role == TEACHER or (args.beta > 0 and rng.random() < args.beta)
    if teacher_plays and not np.isfinite(row_logp).any():  # nothing their catalog expresses (only Resign left...)
        stats["teacher_fallback"] += 1
        row = int(pe.ab.heuristic_move(turn))
    elif teacher_plays:
        if greedy:
            row = greedy_row(fam, src, row_logp)
        else:
            z = row_logp / max(args.temperature, 1e-6)
            pz = np.exp(z - z.max())
            row = int(rng.choice(len(pz), p=pz / pz.sum()))
    chosen_slot = -1
    if enc.valid.any():
        p, unexpressed, by_kind, slot_rows = teacher_over_slots(row_logp, tr, enc, kinds)
        slots = np.flatnonzero(enc.valid)
        priv = None
        if not args.no_priv:
            merged = pe.merge_views(turn, game.other_turn())
            priv = encoder.array(pe.ab.translate(merged, turns).obs, turns)
        stats["positions"] += 1
        stats["unexpressed_sum"] += unexpressed
        stats["unexpressed_ge_10pct"] += int(unexpressed >= 0.10)
        for k, v in by_kind.items():
            stats["unexpressed_by_kind"][k] = stats["unexpressed_by_kind"].get(k, 0.0) + v
        rec = {"obs": enc.vec, "priv": priv, "value": value, "unexpressed": unexpressed, "seat": mover, "role": role,
               "turn": turns, "round": game_round, "game": args.worker * 1_000_000 + game_index, "tribe": tribe,
               "ids": enc.ids[slots], "feats": enc.feats[slots], "teacher": p, "chosen": -1}
        rows.append(rec)
    else:
        stats["no_valid_slot"] += 1
        slots, slot_rows = np.zeros(0, np.int64), np.zeros(0, np.int64)
    if teacher_plays:
        hit = np.flatnonzero(slot_rows == row)
        if len(slot_rows) and enc.valid.any():
            rows[-1]["chosen"] = int(hit[0]) if len(hit) else -1
        stats["teacher_moves"] += 1
        stats["teacher_unexpressed_moves"] += int(len(hit) == 0)
        return row
    # the student's move
    if not enc.valid.any():
        return pe.end_turn_index(turn)
    gid = int(student.act(enc.vec, enc.ids, enc.valid, enc.feats))
    raw = enc.id_to_raw[gid]
    index = int(tr.arena_index[int(raw)])
    rows[-1]["chosen"] = int(np.flatnonzero(enc.ids[slots] == gid)[0])
    stats["student_moves"] += 1
    if pe.move_kind(turn, index) == "EndTurn" and enc.queued:
        pending = set(enc.queued)
        i = pe.deferred_capture_index(turn, turns, pending)
        if i is not None:
            return i, pending
    return index


# --- setup ---------------------------------------------------------------------------------------------------------

def setup_encoder(interface: Path):
    """The Tribes wrapper (JVM) set up with the interface checkpoint's environment settings."""
    from pol_env.Tribes.py.environment_contract import read_checkpoint_metadata
    from tools.evaluate_combat import clear_training_only_environment, environment_settings

    meta = read_checkpoint_metadata(str(interface))
    rules, horizon, max_legal = environment_settings(meta, "polytopia_2_15", 20)
    clear_training_only_environment(os.environ)
    os.environ.update({"POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1", "POLYVISION_FOG_MEMORY": "0"})
    settings = pe.checkpoint_interface(meta)
    os.environ.update(settings)
    encoder = pe.WrapperEncoder(pe.start_tribes_wrapper(rules=rules, max_turns=horizon, max_legal_actions=max_legal))
    return encoder, meta, settings, horizon


def main(argv=None):
    args = parse_args(argv)
    kevinz = args.engine == "kevinz"
    if kevinz:
        os.environ["POLYVISION_POLYBOTS_ENGINE_MODULE"] = "tools.kevinz_bot.engine"
        os.environ["KEVINZ_BOT_MAX_ROUNDS"] = str(args.max_rounds)

    encoder, meta, settings, horizon = setup_encoder(args.interface)
    ef = pe.import_engine()
    rules_path = None if kevinz else (os.environ.get(pe.RULES_ENV_VAR) or None)  # None: engine_fast's own rules
    if not kevinz:
        pe.use_rule_ids(rules_path)  # as the polybots env and evaluator do
    batch = pe.make_batch(ef, 11, rules=rules_path)
    game = pe.EngineGame(batch, ef)
    if kevinz:
        from tools.kevinz_bot.client import KevinzClient

        teacher = KevinzTeacher(batch, KevinzClient(args.teacher, size=11, max_turns=args.max_rounds))
    else:
        teacher = ChampionTeacher(seed=args.seed_base + args.worker)
    student = None
    if args.student is not None:
        student = pe.load_snapshot(str(args.student.resolve()), encoder)
        student.deterministic = not args.student_sampled
        student.reseed(args.worker * 7919 + 1)
    encoders = {1: encoder.copy(), 2: encoder.copy()}
    rng = np.random.default_rng(args.seed_base + args.worker)
    env_meta = encoder.metadata(actor_mode=meta["actor_mode"], max_legal_actions=meta["max_legal_actions"])
    label = ("kevinz distillation data (their engine, rules 123, Bardur mirror)" if kevinz else
             f"kevinz distillation data (polybots-engine, rules {getattr(ef, 'RULES', '?')}, {args.learner_tribe} "
             f"against Bardur, the ported champion labelling, record {args.record})")
    shard_meta = {"schema": SCHEMA, "label": label, "engine": args.engine,
                  "learner_tribe": None if kevinz else args.learner_tribe, "record": None if kevinz else args.record,
                  "teacher": args.teacher, "teacher_path": str(teacher.path), "mode": args.mode,
                  "student": str(args.student) if args.student else None, "beta": args.beta,
                  "interface": str(args.interface), "phase1_environment_version": env_meta["phase1_environment_version"],
                  "action_catalog_fingerprint": env_meta.get("action_catalog_fingerprint"),
                  "wrapper_settings": settings, "encoder_horizon": horizon, "max_turns": args.max_turns,
                  "max_rounds": args.max_rounds, "temperature": args.temperature, "greedy_prob": args.greedy_prob,
                  "worker": args.worker, "seed_base": args.seed_base}
    writer = ShardWriter(args.out, args.worker, args.shard_positions, shard_meta)
    stats = {"games": 0, "positions": 0, "no_valid_slot": 0, "unexpressed_sum": 0.0, "unexpressed_ge_10pct": 0,
             "unexpressed_by_kind": {}, "teacher_moves": 0, "teacher_unexpressed_moves": 0, "student_moves": 0,
             "student_wins": 0, "student_losses": 0, "wins_seat1": 0, "wins_seat2": 0, "label_seconds": 0.0,
             "teacher_fallback": 0, "skipped_games": 0}
    started = time.perf_counter()
    try:
        for g in range(args.games):
            seed = args.seed_base + args.worker * 1_000_000 + g
            try:
                rows = play_game(game, teacher, encoders, args, g, seed, student, rng, stats)
            except RuntimeError as exc:  # a position with more legal actions than the interface has slots
                if "exceeded max_legal_actions" not in str(exc):
                    raise
                stats["skipped_games"] += 1
                print(json.dumps({"worker": args.worker, "skipped_game": g, "seed": seed, "reason": str(exc)}), flush=True)
                continue
            writer.add(rows)
            if (g + 1) % 5 == 0 or g + 1 == args.games:
                el = time.perf_counter() - started
                print(json.dumps({"worker": args.worker, "games": g + 1, "positions": stats["positions"],
                                  "positions_per_s": round(stats["positions"] / el, 2),
                                  "unexpressed_mean": round(stats["unexpressed_sum"] / max(1, stats["positions"]), 4),
                                  "label_ms": round(1000 * stats["label_seconds"] / max(1, stats["positions"]), 2),
                                  "student_wins": stats["student_wins"], "student_losses": stats["student_losses"]}),
                      flush=True)
    finally:
        writer.flush()
        teacher.close()
        encoder.wrapper.close()
    stats["seconds"] = round(time.perf_counter() - started, 1)
    stats["positions_per_s"] = round(stats["positions"] / max(1e-9, stats["seconds"]), 2)
    stats["unexpressed_mean"] = stats["unexpressed_sum"] / max(1, stats["positions"])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"w{args.worker:03d}_stats.json").write_text(json.dumps({**shard_meta, **stats}, indent=2,
                                                                        sort_keys=True, default=str) + "\n")
    print(json.dumps(stats, default=str))


if __name__ == "__main__":
    main()
