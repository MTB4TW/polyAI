#!/usr/bin/env python
"""Combat evaluation on polybots-engine (the real Polytopia rules): fixed engine seeds, paired and repeatable.

    export ENGINE_FAST_RULES=$PWD/local/polybots/rules.json
    python tools/evaluate_polybots.py --model-path runs/.../NAME.cleanrl_model

Plays map seeds 1..--seeds (training uses seeds from 1,000,000 up, so these games are never trained on) on 11x11
Drylands, each seed in both seats, against every opponent in --opponents: `rush` (the scripted attacker),
`heuristic` (the arena adapter's fallback), `random`, or `snapshot:PATH` (a fixed checkpoint, highest-logit action).
The learner is Bardur; the opponent's tribe cycles Imperius, Xin-xi, Oumaji with the seed. The checkpoint plays its
highest-logit action (`--policy sampled` samples with a per-game seed derived from --seed). Every game is a pure
function of (opponent, map seed, seat, policy), so two evaluations with the same settings are paired game by game:
`--baseline DIR` writes the paired difference in win rate against an earlier evaluation.

Writes outputs/evaluations/<id>/: config.json, episodes.jsonl, summary.json (and paired.json with --baseline).

These are diagnostics, not canonical results (CLAUDE.md rule 2): the canonical pool is the Tribes validation pool.
Label them "polybots diagnostic" wherever they are reported. There is no test pool here.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pol_env.Tribes.py import polybots_env as pe  # noqa: E402

SCHEMA_VERSION = "polybots_eval_v1"
OPPONENT_TRIBES = (pe.TRIBE_IMPERIUS, pe.TRIBE_XIN_XI, pe.TRIBE_OUMAJI)
OUTCOMES = ("win", "loss", "timeout", "stopped")


@dataclass(frozen=True)
class Game:
    opponent: str
    seed: int
    seat: int
    map: int
    learner_tribe: int
    opponent_tribe: int
    index: int

    @property
    def key(self):
        return (self.opponent, self.seed, self.seat, self.map)


def schedule(opponents, seeds, seats=(1, 2), map_preset=1, learner_tribe=pe.TRIBE_BARDUR,
             opponent_tribes=OPPONENT_TRIBES):
    games = []
    for opp in opponents:
        for seed in seeds:
            for seat in seats:
                if seed >= pe.TRAINING_SEED_BASE:
                    raise ValueError(f"seed {seed} is a training seed (>= {pe.TRAINING_SEED_BASE})")
                games.append(Game(opp, int(seed), int(seat), int(map_preset), int(learner_tribe),
                                  int(opponent_tribes[(int(seed) - 1) % len(opponent_tribes)]), len(games)))
    return games


def play_game(game: pe.EngineGame, g: Game, learner, opponent, max_turns: int, mode: int = pe.MODE_MIGHT,
              action_limit: int = 3000, max_decisions_per_turn: int = 200) -> dict:
    """Play one scheduled game. `learner` is a PolicySeat; `opponent` a PolicySeat or a function (turn) -> index.
    Each side plays at most `max_turns` turns (as in training); the game stops when the mover has played them."""
    started = time.perf_counter()
    tribes = [g.learner_tribe, g.opponent_tribe] if g.seat == 1 else [g.opponent_tribe, g.learner_tribe]
    game.reset(g.seed, tribes, g.map, mode, action_limit)
    for seat_policy in (learner, opponent):
        if hasattr(seat_policy, "reset"):
            seat_policy.reset()
    this_turn = 0
    last_state = None
    while game.playing():
        mover = game.mover()
        if game.turns_ended[mover] >= max_turns:
            break
        turn = game.turn()
        if mover == g.seat:
            last_state = pe.combat_state_from_views(turn, game.other_turn(), game.kills)
        if this_turn >= max_decisions_per_turn:
            index = pe.end_turn_index(turn)
        elif mover == g.seat:
            index = learner.move(turn, game.turns_ended[mover])
        elif hasattr(opponent, "move"):
            index = opponent.move(turn, game.turns_ended[mover])
        else:
            index = opponent(turn)
        kind = game.play(index)
        this_turn = 0 if kind == "EndTurn" else this_turn + 1
    status = game.status
    if status == pe.STATUS_ENDED:
        outcome = "win" if game.winner() == g.seat else "loss"
    elif status in (pe.STATUS_REFUSED, pe.STATUS_FAILED):
        outcome = "stopped"
    else:
        outcome = "timeout"
    other = 3 - g.seat
    row = {"schema_version": SCHEMA_VERSION, **asdict(g), "outcome": outcome,
           **{o: int(outcome == o) for o in OUTCOMES},
           "learner_turns": int(game.turns_ended.get(g.seat, 0)), "opponent_turns": int(game.turns_ended.get(other, 0)),
           "decisions": int(game.decisions), "kills_ours": int(game.kills.get(g.seat, 0)),
           "kills_theirs": int(game.kills.get(other, 0)),
           "own_cities": int(last_state["tribes"]["0"]["cities"]) if last_state else None,
           "enemy_cities": int(last_state["tribes"]["1"]["cities"]) if last_state else None,
           "stop_reason": game.reason()[:200] if outcome == "stopped" else "",
           "duration_seconds": round(time.perf_counter() - started, 3)}
    if hasattr(learner, "counts"):
        row.update({f"learner_{k}_moves": int(v) for k, v in learner.counts.items()})
        for k in learner.counts:
            learner.counts[k] = 0
    return row


def summarize(rows) -> dict:
    out = {}
    for opp in sorted({r["opponent"] for r in rows}):
        sub = [r for r in rows if r["opponent"] == opp]
        n = len(sub)
        s = {"games": n, **{f"{o}_rate": sum(r[o] for r in sub) / n for o in OUTCOMES},
             "mean_decisions": float(np.mean([r["decisions"] for r in sub])),
             "mean_learner_turns": float(np.mean([r["learner_turns"] for r in sub]))}
        for seat in (1, 2):
            ss = [r for r in sub if r["seat"] == seat]
            if ss:
                s[f"win_rate_seat{seat}"] = sum(r["win"] for r in ss) / len(ss)
        out[opp] = s
    return out


def paired(rows, baseline_rows) -> dict:
    """Paired difference in win rate (candidate - baseline) over the games both evaluations played, per opponent."""
    base = {(r["opponent"], r["seed"], r["seat"], r["map"]): r for r in baseline_rows}
    out = {}
    for opp in sorted({r["opponent"] for r in rows}):
        pairs = [(r["win"], base[k]["win"]) for r in rows if r["opponent"] == opp
                 for k in [(r["opponent"], r["seed"], r["seat"], r["map"])] if k in base]
        if not pairs:
            continue
        d = np.array([a - b for a, b in pairs], dtype=float)
        se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")
        out[opp] = {"games": len(d), "candidate_win_rate": float(np.mean([a for a, _ in pairs])),
                    "baseline_win_rate": float(np.mean([b for _, b in pairs])), "difference": float(d.mean()),
                    "standard_error": se, "candidate_only_wins": int((d > 0).sum()), "baseline_only_wins": int((d < 0).sum())}
    return out


def make_opponent(spec: str, encoder, game_seed: int, sampled: bool = False):
    if spec in pe.SCRIPTED:
        rng = np.random.default_rng(game_seed)
        return lambda turn: pe.SCRIPTED[spec](turn, rng)
    if spec.startswith("snapshot:"):
        snap = pe.load_snapshot(spec.split(":", 1)[1], encoder)
        snap.deterministic = not sampled
        return snap
    raise ValueError(f"unknown opponent {spec!r}: rush, heuristic, random or snapshot:PATH")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model-path", type=Path, required=True, help="X.cleanrl_model (its sidecar beside it)")
    p.add_argument("--opponents", nargs="+", default=["rush", "heuristic"],
                   help="rush | heuristic | random | snapshot:PATH (each plays every seed in both seats)")
    p.add_argument("--seeds", type=int, default=100, help="map seeds 1..N")
    p.add_argument("--seats", type=int, nargs="+", default=[1, 2], choices=[1, 2])
    p.add_argument("--map", type=int, default=1, choices=sorted(pe.MAP_PRESETS), help="map preset (1 drylands)")
    p.add_argument("--policy", choices=["argmax", "sampled"], default="argmax")
    p.add_argument("--opponent-sampled", action="store_true", help="snapshot opponents sample instead of argmax")
    p.add_argument("--seed", type=int, default=42, help="base of the per-game sampling seeds (--policy sampled)")
    p.add_argument("--ids", choices=["rules", "adapter"], default="rules",
                   help="unit/tech ids from the rule data's names (default) or the adapter's tables")
    p.add_argument("--eval-id", default=None)
    p.add_argument("--output-root", type=Path, default=REPO_ROOT / "outputs/evaluations")
    p.add_argument("--baseline", type=Path, default=None, help="an earlier polybots evaluation folder to pair with")
    p.add_argument("--device", default="cpu")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    from pol_env.Tribes.py.environment_contract import read_checkpoint_metadata
    from tools.evaluate_combat import clear_training_only_environment, environment_settings

    rules_path = os.environ.get(pe.RULES_ENV_VAR) or None  # None: the rules engine_fast carries (0.2.0+)
    model = args.model_path.resolve()
    meta = read_checkpoint_metadata(str(model))
    rules, max_turns, max_legal = environment_settings(meta, "polytopia_2_15", 20)
    removed = clear_training_only_environment(os.environ)
    os.environ.update({"POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1", "POLYVISION_FOG_MEMORY": "0"})
    ef = pe.import_engine()
    id_changes = pe.use_rule_ids(rules_path) if args.ids == "rules" else {}
    encoder = pe.WrapperEncoder(pe.start_tribes_wrapper(rules=rules, max_turns=max_turns, max_legal_actions=max_legal,
                                                          meta=meta))
    learner_snap = pe.load_snapshot(str(model), encoder)
    learner_snap.deterministic = args.policy == "argmax"
    learner = pe.PolicySeat(encoder.copy(), learner_snap.act)
    origin = pe.checkpoint_origin(meta, encoder.metadata(actor_mode=meta["actor_mode"],
                                                        max_legal_actions=meta["max_legal_actions"]))
    game = pe.EngineGame(pe.make_batch(ef, 11, rules=rules_path), ef)
    games = schedule(args.opponents, range(1, args.seeds + 1), tuple(args.seats), args.map)
    eval_id = args.eval_id or f"polybots_{model.stem}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    out_dir = args.output_root / eval_id
    out_dir.mkdir(parents=True, exist_ok=False)
    config = {"schema_version": SCHEMA_VERSION, "label": "polybots diagnostic (not canonical)",
              "model_path": str(model), "checkpoint_origin": origin,
              "checkpoint_environment_version": meta.get("phase1_environment_version"),
              "environment_version": encoder.metadata()["phase1_environment_version"],
              "engine_rules_version": pe.ENGINE_RULES_VERSION, "adapter_version": pe.ab.ADAPTER_VERSION,
              "opponents": args.opponents, "seeds": [1, args.seeds], "seats": args.seats, "map": args.map,
              "policy": args.policy, "seed": args.seed, "max_turns": max_turns, "ids": args.ids,
              "id_changes_from_rule_data": id_changes, "removed_training_settings": removed,
              "started": datetime.now(timezone.utc).isoformat()}
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True, default=str) + "\n")
    rows, opponents = [], {}
    with open(out_dir / "episodes.jsonl", "w") as fh:
        for g in games:
            if g.opponent.startswith("snapshot:") and g.opponent not in opponents:
                snap = make_opponent(g.opponent, encoder, g.seed, args.opponent_sampled)
                opponents[g.opponent] = (snap, pe.PolicySeat(encoder.copy(), snap.act))
            if g.opponent in opponents:
                snap, opp = opponents[g.opponent]
                snap.reseed(args.seed * 100_003 + g.index)
            else:
                opp = make_opponent(g.opponent, encoder, g.seed)
            learner_snap.reseed(args.seed * 1_000_003 + g.index)
            row = play_game(game, g, learner, opp, max_turns)
            rows.append(row)
            fh.write(json.dumps(row, sort_keys=True) + "\n")
            fh.flush()
            if len(rows) % 20 == 0:
                print(f"[{len(rows)}/{len(games)}] {json.dumps(summarize(rows))}", flush=True)
    summary = {"schema_version": SCHEMA_VERSION, "label": config["label"], "by_opponent": summarize(rows),
               "games": len(rows), "finished": datetime.now(timezone.utc).isoformat()}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    if args.baseline is not None:
        base_rows = [json.loads(line) for line in open(args.baseline / "episodes.jsonl")]
        pair = {"baseline": str(args.baseline), "by_opponent": paired(rows, base_rows)}
        (out_dir / "paired.json").write_text(json.dumps(pair, indent=2, sort_keys=True) + "\n")
        print(json.dumps(pair, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"wrote {out_dir}")
    encoder.wrapper.close()


if __name__ == "__main__":
    main()
