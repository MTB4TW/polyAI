#!/usr/bin/env python
"""Distillation data from one of OUR checkpoints (the teacher, e.g. coach-v1 s11): games on polybots-engine,
labelled with the teacher's full policy distribution over the legal slots and its privileged critic's value.

    python tools/policy_distill/generate.py --teacher S11.cleanrl_model --out runs/policy_distill/data/r0 \
        --games 500 --worker 0 --seed-base 3000000

The shards use the format of tools/kevinz_distill/generate.py (SHARD_FIELDS, ShardWriter), so
tools/kevinz_distill/train.py loads them unchanged and fits any --network-arch to them.

Setup: as tools/evaluate_polybots.py (the teacher checkpoint's interface, rules and turn horizon; the league and
every training-only setting off; real 2.15 rules on engine_fast). The learner seat (alternating 1 and 2, playing
--learner-tribe: Oumaji by default, the tribe coach-v1 trained and was evaluated as, POLYVISION_POLYBOTS_LEARNER_TRIBES=10
and `evaluate_polybots.py --learner-tribe oumaji`) is recorded; the other seat is one opponent per game drawn from --opponent-weights (the coach mix by default):

    champion_polybots          kevinz917's champion ported onto engine_fast, argmax (Bardur)
    champion_polybots:sample   the same, sampling
    rush                       the scripted attacker
    snapshot                   the league snapshot (--league, default allfeat 1M), sampling

The opponent's tribe follows tools/evaluate_polybots.schedule (Bardur against the champion, otherwise Imperius,
Xin-xi, Oumaji cycling with the seed).

Who plays the learner seat (--mode):
  teacher   the teacher: per game, with probability --teacher-greedy-prob its argmax, otherwise a sample from its
            distribution (at --temperature);
  student   DAgger: the --student checkpoint plays (argmax, or sampled with --student-sampled); with probability
            --beta a decision plays the teacher's sample instead. The teacher labels every position all the same.

At each recorded decision (deferred village captures and the heuristic fallback never reach the policy, so they are
not recorded): the observation and legal slots exactly as the learner seat encoded them; the teacher's probability
of each valid slot (they sum to 1: every legal action is expressible); `value`, the teacher's privileged-critic
value of the merged (unfogged) view in return units (polybots_env._info's privileged observation, extra inputs
zero); `actor_value`, the teacher's own actor value head (reference only: under --privileged-critic PPO never
trains it); `priv`, the privileged observation; `chosen`, the slot played (index among the valid slots); the
opponent code; and when the game ends, its outcome for the learner (+1 win, -1 loss, 0 timeout or stopped).

Seeds: game g of worker W plays map seed --seed-base + W * 100,000 + g. Every seed must be a training seed
(>= polybots_env.TRAINING_SEED_BASE): never an evaluation seed (1-100, 5001-5100) or a held-out one (20000-29999).
Seeds must also fit the shard's int32 `game` field. The `game` field is the map seed, so game ids stay unique across
rounds whose seed ranges do not overlap (with W workers a round spans W * 100,000 seeds: space the bases by more);
train.py refuses a game id that comes from two runs. --out must not already hold this worker's files (--overwrite
deletes them); every shard's meta carries the run's `run_id`. Data never goes in git (write it under runs/).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import uuid
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pol_env.Tribes.py import polybots_env as pe  # noqa: E402
from tools.kevinz_distill.generate import SCHEMA, STUDENT, TEACHER, ShardWriter  # noqa: E402

OPPONENT_CODES = {"champion_polybots": 0, "champion_polybots:sample": 1, "rush": 2, "snapshot": 3}
DEFAULT_OPPONENT_WEIGHTS = "champion_polybots=0.25,champion_polybots:sample=0.25,rush=0.175,snapshot=0.325"
EXTRA_FIELDS = {"actor_value": np.float32, "opponent": np.int8, "teacher_top_prob": np.float32}
SEEDS_PER_WORKER = 100_000
# Seeds no training game may use: the development evaluation seeds and the held-out block.
FORBIDDEN_SEEDS = (range(1, 101), range(5001, 5101), range(20000, 30000))
MAX_SEED = 2**31 - 1  # the shard's `game` field is int32


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--teacher", type=Path, required=True, help="the teacher checkpoint (X.cleanrl_model + sidecars)")
    p.add_argument("--out", type=Path, required=True, help="folder for the shards (under runs/)")
    p.add_argument("--league", type=Path, default=None,
                   help="the `snapshot` opponent (default: tools/batched/record_traces.ALLFEAT_1M)")
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--seed-base", type=int, default=3_000_000)
    p.add_argument("--mode", choices=["teacher", "student"], default="teacher")
    p.add_argument("--student", type=Path, default=None, help="--mode student: the checkpoint playing the learner seat")
    p.add_argument("--student-sampled", action="store_true", help="the student samples (default: its argmax)")
    p.add_argument("--beta", type=float, default=0.0, help="student mode: chance a decision plays the teacher's sample")
    p.add_argument("--teacher-greedy-prob", type=float, default=0.5,
                   help="teacher mode: share of games in which the teacher plays its argmax (else it samples)")
    p.add_argument("--temperature", type=float, default=1.0, help="the teacher's sampling temperature (labels: 1)")
    p.add_argument("--opponent-weights", default=DEFAULT_OPPONENT_WEIGHTS)
    p.add_argument("--learner-tribe", choices=["bardur", "imperius", "xinxi", "oumaji"], default="oumaji",
                   help="the tribe the recorded seat plays (coach-v1 trained and was evaluated as Oumaji)")
    p.add_argument("--max-turns", type=int, default=20, help="each side's own turns (the coach horizon)")
    p.add_argument("--shard-positions", type=int, default=2000)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--overwrite", action="store_true",
                   help="delete this worker's earlier shards and stats in --out first (default: refuse to start)")
    args = p.parse_args(argv)
    if args.mode == "student" and args.student is None:
        p.error("--mode student needs --student")
    if args.mode == "teacher" and args.student is not None:
        p.error("--student is for --mode student")
    if not 0.0 <= args.beta <= 1.0 or not 0.0 <= args.teacher_greedy_prob <= 1.0:
        p.error("--beta and --teacher-greedy-prob are probabilities")
    if args.games < 1 or args.games > SEEDS_PER_WORKER:
        p.error(f"--games must be 1..{SEEDS_PER_WORKER}")
    if args.worker < 0:
        p.error("--worker must be >= 0")
    try:
        args.opponent_weights = parse_opponent_weights(args.opponent_weights)
        for g in range(args.games):
            check_seed(game_seed(args.seed_base, args.worker, g))
    except ValueError as e:
        p.error(str(e))
    return args


# --- pure helpers (unit-tested without the engine) -------------------------------------------------------------

def parse_opponent_weights(spec: str) -> dict:
    """'name=w,name=w' -> {name: probability}, names from OPPONENT_CODES, normalised to sum 1."""
    out = {}
    for part in str(spec).split(","):
        if not part.strip():
            continue
        name, _, w = part.partition("=")
        name = name.strip()
        if name not in OPPONENT_CODES:
            raise ValueError(f"unknown opponent {name!r}: one of {sorted(OPPONENT_CODES)}")
        if name in out:
            raise ValueError(f"opponent {name!r} given twice")
        weight = float(w)
        if not np.isfinite(weight) or weight < 0:
            raise ValueError(f"opponent {name!r}: weight must be >= 0")
        out[name] = weight
    total = sum(out.values())
    if total <= 0:
        raise ValueError("--opponent-weights: no opponent with a positive weight")
    return {k: v / total for k, v in out.items() if v > 0}


def game_seed(seed_base: int, worker: int, game_index: int) -> int:
    if not 0 <= game_index < SEEDS_PER_WORKER:
        raise ValueError(f"game index {game_index} outside 0..{SEEDS_PER_WORKER - 1}")
    return int(seed_base) + int(worker) * SEEDS_PER_WORKER + int(game_index)


def check_seed(seed: int) -> int:
    """Refuse any map seed that is not a training seed (evaluation and held-out seeds are never trained on)."""
    for r in FORBIDDEN_SEEDS:
        if seed in r:
            raise ValueError(f"seed {seed} is reserved ({r.start}-{r.stop - 1}): never generate training data on it")
    if seed < pe.TRAINING_SEED_BASE:
        raise ValueError(f"seed {seed} is below the training seeds (>= {pe.TRAINING_SEED_BASE})")
    if seed > MAX_SEED:
        raise ValueError(f"seed {seed} does not fit the shards' int32 game id (<= {MAX_SEED})")
    return seed


def worker_files(out: Path, worker: int) -> list:
    """This worker's shards and stats already in `out` (a rerun would mix them with the new ones)."""
    out = Path(out)
    if not out.is_dir():
        return []
    return sorted([*out.glob(f"w{int(worker):03d}_s*.npz"), *out.glob(f"w{int(worker):03d}_stats.json")])


def prepare_out(out: Path, worker: int, overwrite: bool) -> None:
    """Refuse to write into a folder that holds this worker's earlier output, unless --overwrite (then delete it)."""
    old = worker_files(out, worker)
    if old and not overwrite:
        raise SystemExit(f"{out} already holds {len(old)} file(s) of worker {worker} (e.g. {old[0].name}): use a new "
                         "--out, or --overwrite to delete them first")
    for f in old:
        f.unlink()


def opponent_tribe(opponent: str, seed: int) -> int:
    """tools/evaluate_polybots.schedule's rule: Bardur against the champion, otherwise cycling with the seed."""
    from tools.evaluate_polybots import OPPONENT_TRIBES

    if pe.is_champion_spec(opponent):
        return pe.TRIBE_BARDUR
    return int(OPPONENT_TRIBES[(int(seed) - 1) % len(OPPONENT_TRIBES)])


def slot_probs(agent, vec, ids, valid, feats, torch):
    """The policy's distribution over all K slots (float32, padded slots ~0) and its argmax slot, at batch 1
    (exactly as combat_selfplay.SnapshotOpponent.act builds its inputs)."""
    with torch.inference_mode():
        dist = agent.get_action_distribution(
            torch.as_tensor(np.asarray(vec), dtype=torch.float32).reshape(1, -1),
            legal_global_ids=torch.as_tensor(np.asarray(ids), dtype=torch.long).reshape(1, -1),
            legal_action_valid_mask=torch.as_tensor(np.asarray(valid), dtype=torch.bool).reshape(1, -1),
            legal_action_features=torch.as_tensor(np.asarray(feats), dtype=torch.float32).unsqueeze(0),
        )
        probs = dist.probs[0].float().cpu().numpy()
        top = int(torch.argmax(dist.logits[0]).item())
    return probs, top


def valid_slot_probs(probs: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """The distribution restricted to the valid slots, in slot order, renormalised in float64 (sums to 1)."""
    p = np.asarray(probs, np.float64)[np.flatnonzero(np.asarray(valid, bool))]
    s = p.sum()
    if not np.isfinite(s) or s <= 0:
        raise RuntimeError("the teacher put no mass on the valid slots")
    return (p / s).astype(np.float32)


def sample_slot(p: np.ndarray, rng: np.random.Generator, temperature: float = 1.0) -> int:
    """Index (among the valid slots) sampled from p at a temperature."""
    q = np.asarray(p, np.float64)
    if temperature != 1.0:
        q = np.exp(np.log(np.clip(q, 1e-30, None)) / max(float(temperature), 1e-6))
    return int(rng.choice(len(q), p=q / q.sum()))


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --- recording ---------------------------------------------------------------------------------------------------

class RecordingSeat(pe.PolicySeat):
    """The learner seat: a PolicySeat whose `act` asks the Recorder (teacher labels; teacher or student plays)."""

    def __init__(self, encoder, recorder):
        super().__init__(encoder, self._act, unit_safety=False)
        self.recorder = recorder
        self.ctx = None

    def move(self, turn, turns_ended: int) -> int:
        self.ctx = (turn, int(turns_ended))
        return super().move(turn, turns_ended)

    def _act(self, vec, ids, valid, feats) -> int:
        return self.recorder.decide(self, vec, ids, valid, feats)


class Recorder:
    def __init__(self, teacher_agent, critic, student, args, torch):
        self.teacher, self.critic, self.student, self.args, self.torch = teacher_agent, critic, student, args, torch
        self.game = None
        self.rows: list = []
        self.stats = {"positions": 0, "legal_sum": 0, "teacher_moves": 0, "student_moves": 0, "beta_moves": 0,
                      "teacher_entropy_sum": 0.0, "teacher_top_prob_sum": 0.0, "student_agree": 0}

    def start_game(self, game, seat: int, seed: int, opponent: str, rng: np.random.Generator):
        self.game, self.seat, self.seed, self.opponent, self.rng = game, seat, seed, opponent, rng
        self.greedy = bool(rng.random() < self.args.teacher_greedy_prob)
        self.rows = []

    def decide(self, seat_policy, vec, ids, valid, feats) -> int:
        torch = self.torch
        turn, turns = seat_policy.ctx
        valid = np.asarray(valid, bool)
        slots = np.flatnonzero(valid)
        probs, top = slot_probs(self.teacher, vec, ids, valid, feats, torch)
        p = valid_slot_probs(probs, valid)
        top_v = int(np.flatnonzero(slots == top)[0])
        merged = pe.merge_views(turn, self.game.other_turn())
        priv = seat_policy.encoder.array(pe.ab.translate(merged, turns, with_moves=False).obs, turns)
        priv = np.array(priv, np.float32, copy=True)
        with torch.inference_mode():
            value = float(self.critic(torch.as_tensor(priv).reshape(1, -1)).view(-1)[0])
            actor_value = float(self.teacher.get_value(
                torch.as_tensor(np.asarray(vec), dtype=torch.float32).reshape(1, -1)).view(-1)[0])
        if self.args.mode == "teacher":
            role = TEACHER
            chosen = top_v if self.greedy else sample_slot(p, self.rng, self.args.temperature)
            self.stats["teacher_moves"] += 1
        else:
            role = STUDENT
            if self.args.beta > 0 and self.rng.random() < self.args.beta:
                chosen = sample_slot(p, self.rng, self.args.temperature)
                self.stats["beta_moves"] += 1
            else:
                gid = int(self.student.act(vec, ids, valid, feats))
                chosen = int(np.flatnonzero(np.asarray(ids)[slots] == gid)[0])
                self.stats["student_moves"] += 1
                self.stats["student_agree"] += int(chosen == top_v)
        ent = float(-(p.astype(np.float64) * np.log(np.clip(p, 1e-30, None))).sum())
        self.stats["positions"] += 1
        self.stats["legal_sum"] += len(slots)
        self.stats["teacher_entropy_sum"] += ent
        self.stats["teacher_top_prob_sum"] += float(p[top_v])
        self.rows.append({
            "obs": np.array(vec, np.float32, copy=True), "priv": priv, "value": value, "actor_value": actor_value,
            "unexpressed": 0.0, "seat": int(self.seat), "role": role, "turn": int(turns),
            "round": int(self.game.turns_ended.get(1, 0)), "game": int(self.seed), "chosen": int(chosen),
            "ids": np.asarray(ids)[slots].astype(np.int32), "feats": np.asarray(feats)[slots].astype(np.float32),
            "teacher": p, "opponent": OPPONENT_CODES[self.opponent], "teacher_top_prob": float(p[top_v])})
        return int(np.asarray(ids)[slots[chosen]])

    def finish_game(self, outcome: str) -> list:
        value = {"win": 1, "loss": -1}.get(outcome, 0)
        for r in self.rows:
            r["outcome"] = value
        rows, self.rows = self.rows, []
        return rows


# --- setup ---------------------------------------------------------------------------------------------------------

def load_teacher_critic(teacher: Path, obs_dim: int, torch):
    """The teacher's privileged critic (X.cleanrl_model.privileged_critic.pt), in return units, eval mode."""
    from py_rl.cleanrl.cleanrl.privileged_critic import (
        PrivilegedCritic, load_privileged_critic_for_init, privileged_critic_path,
    )

    path = privileged_critic_path(str(teacher))
    if not os.path.exists(path):
        raise SystemExit(f"the teacher has no privileged critic at {path} (its value labels come from it)")
    state = torch.load(path, map_location="cpu")
    norm_obs = any(k.startswith("obs_normalizer.") for k in state)
    value_norm = "return_mean" in state
    critic = PrivilegedCritic(obs_dim, norm_obs=norm_obs, value_norm=value_norm)
    if not load_privileged_critic_for_init(critic, str(teacher)):
        raise SystemExit(f"could not load {path}")
    critic.eval()
    return critic


def main(argv=None):
    args = parse_args(argv)
    prepare_out(args.out, args.worker, args.overwrite)
    import torch

    from pol_env.Tribes.py.environment_contract import read_checkpoint_metadata
    from tools.evaluate_combat import clear_training_only_environment, environment_settings
    from tools.evaluate_polybots import LEARNER_TRIBES, Game, make_opponent, play_game

    torch.set_num_threads(max(1, args.threads))
    teacher_path = args.teacher.resolve()
    meta = read_checkpoint_metadata(str(teacher_path))
    rules, horizon, max_legal = environment_settings(meta, "polytopia_2_15", 20)
    removed = clear_training_only_environment(os.environ)
    os.environ.update({"POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1", "POLYVISION_FOG_MEMORY": "0"})
    rules_path = os.environ.get(pe.RULES_ENV_VAR) or None
    ef = pe.import_engine()
    pe.use_rule_ids(rules_path)
    encoder = pe.WrapperEncoder(pe.start_tribes_wrapper(rules=rules, max_turns=horizon, max_legal_actions=max_legal,
                                                        meta=meta))
    env_meta = encoder.metadata(actor_mode=meta["actor_mode"], max_legal_actions=meta["max_legal_actions"])
    if env_meta["phase1_environment_version"] != meta["phase1_environment_version"]:
        raise SystemExit("the encoder's environment version differs from the teacher's:\n  "
                         f"{env_meta['phase1_environment_version']}\n  {meta['phase1_environment_version']}")
    game = pe.EngineGame(pe.make_batch(ef, 11, rules=rules_path), ef)

    teacher_snap = pe.load_snapshot(str(teacher_path), encoder, memo=False)
    if teacher_snap.strip is not None or teacher_snap.id_map is not None:
        raise SystemExit("the teacher must share the run's interface exactly (no stripped inputs or catalog map)")
    critic = load_teacher_critic(teacher_path, int(meta["observation_dim"]), torch)
    student = None
    if args.student is not None:
        student = pe.load_snapshot(str(args.student.resolve()), encoder, memo=False)
        student.deterministic = not args.student_sampled
    league = league_seat = None
    if "snapshot" in args.opponent_weights:
        if args.league is None:
            from tools.batched.record_traces import ALLFEAT_1M
            args.league = ALLFEAT_1M
        league = pe.load_snapshot(str(args.league.resolve()), encoder)
        league.deterministic = False
        league_seat = pe.PolicySeat(encoder.copy(), league.act, unit_safety=False)
    champions = {}

    recorder = Recorder(teacher_snap.agent, critic, student, args, torch)
    learner = RecordingSeat(encoder.copy(), recorder)
    names = list(args.opponent_weights)
    weights = np.array([args.opponent_weights[n] for n in names], np.float64)
    shard_meta = {
        "schema": SCHEMA, "label": "policy distillation data (polybots engine, coach mix): a checkpoint of ours as the teacher",
        "engine": "polybots", "interface_env": "checkpoint", "teacher": teacher_path.stem,
        "teacher_path": str(teacher_path), "teacher_sha256": file_sha256(teacher_path),
        "teacher_credit": "PolyAI checkpoint (ours): " + teacher_path.name, "teacher_network_arch": meta.get("network_arch"),
        "value_units": "teacher privileged-critic value, return units", "mode": args.mode,
        "student": str(args.student) if args.student else None, "student_sampled": bool(args.student_sampled),
        "beta": args.beta, "teacher_greedy_prob": args.teacher_greedy_prob, "temperature": args.temperature,
        "opponent_weights": args.opponent_weights, "opponent_codes": OPPONENT_CODES,
        "league": str(args.league) if args.league else None,
        "phase1_environment_version": env_meta["phase1_environment_version"],
        "action_catalog_fingerprint": env_meta.get("action_catalog_fingerprint"), "encoder_horizon": horizon,
        "max_turns": args.max_turns, "learner_tribe": args.learner_tribe, "worker": args.worker, "seed_base": args.seed_base,
        "run_id": uuid.uuid4().hex,
        "seeds": [game_seed(args.seed_base, args.worker, 0), game_seed(args.seed_base, args.worker, args.games - 1)],
        "removed_training_settings": removed}
    writer = ShardWriter(args.out, args.worker, args.shard_positions, shard_meta, extra_fields=EXTRA_FIELDS)
    results = {n: {"win": 0, "loss": 0, "timeout": 0, "stopped": 0} for n in names}
    started = time.perf_counter()
    try:
        for g in range(args.games):
            seed = check_seed(game_seed(args.seed_base, args.worker, g))
            rng = np.random.default_rng([int(args.seed_base), int(args.worker), int(g)])
            name = names[int(rng.choice(len(names), p=weights))]
            seat = 1 + g % 2
            if name == "snapshot":
                league.reseed(seed)
                opp = league_seat
            elif pe.is_champion_spec(name):
                if name not in champions:
                    champions[name] = pe.make_kevinz_seat(name, ef, 11)
                opp = champions[name]
            else:
                opp = make_opponent(name, encoder, seed)
            if student is not None:
                student.reseed(seed * 7919 + 1)
            spec = Game(name, seed, seat, 1, LEARNER_TRIBES[args.learner_tribe], opponent_tribe(name, seed), g)
            recorder.start_game(game, seat, seed, name, rng)
            row = play_game(game, spec, learner, opp, args.max_turns, metrics=False)
            results[name][row["outcome"]] += 1
            writer.add(recorder.finish_game(row["outcome"]))
            if (g + 1) % 5 == 0 or g + 1 == args.games:
                el = time.perf_counter() - started
                st = recorder.stats
                print(json.dumps({"worker": args.worker, "games": g + 1, "positions": st["positions"],
                                  "positions_per_s": round(st["positions"] / el, 2),
                                  "legal_mean": round(st["legal_sum"] / max(1, st["positions"]), 1),
                                  "results": results}), flush=True)
    finally:
        writer.flush()
        encoder.wrapper.close()
    st = dict(recorder.stats)
    n = max(1, st["positions"])
    stats = {**st, "games": args.games, "results": results, "seconds": round(time.perf_counter() - started, 1),
             "legal_mean": st["legal_sum"] / n, "teacher_entropy_mean": st["teacher_entropy_sum"] / n,
             "teacher_top_prob_mean": st["teacher_top_prob_sum"] / n,
             "student_agreement": st["student_agree"] / max(1, st["student_moves"]), "shards": writer.index}
    stats["positions_per_s"] = round(st["positions"] / max(1e-9, stats["seconds"]), 2)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"w{args.worker:03d}_stats.json").write_text(
        json.dumps({**shard_meta, **stats}, indent=2, sort_keys=True, default=str) + "\n")
    print(json.dumps(stats, default=str))


if __name__ == "__main__":
    main()
