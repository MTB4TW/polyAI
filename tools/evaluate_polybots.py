#!/usr/bin/env python
"""Combat evaluation on polybots-engine (the real Polytopia rules): fixed engine seeds, paired and repeatable.

    python tools/evaluate_polybots.py --model-path runs/.../NAME.cleanrl_model [--seed-start 5001 --seeds 200]

No rule file is needed: engine_fast 0.2.0 carries the game's rules version 124 (ENGINE_FAST_RULES may name another
rule file). Plays map seeds --seed-start..--seed-start + --seeds - 1 (default 1..100; training uses seeds from
1,000,000 up, so these games are never trained on; seeds 20000-29999 are held out and refused) on 11x11 Drylands,
each seed in both seats, against every opponent in --opponents: `rush` (the scripted attacker),
`heuristic` (the arena adapter's fallback), `random`, `snapshot:PATH` (a fixed checkpoint, highest-logit action), or
`champion_polybots` (kevinz917's champion, raw argmax policy, ported onto this engine: tools/kevinz_bot/champion.py).
The learner is Bardur unless --learner-tribe says otherwise; the opponent's tribe cycles Imperius, Xin-xi, Oumaji
with the seed (the champion: Bardur). The checkpoint plays its
highest-logit action (`--policy sampled` samples with a per-game seed derived from --seed). Every game is a pure
function of (opponent, map seed, seat, policy), so two evaluations with the same settings are paired game by game:
`--baseline DIR` writes the paired difference in win rate against an earlier evaluation.

Writes outputs/evaluations/<id>/: config.json, episodes.jsonl, summary.json (and paired.json with --baseline).
Each polybots-engine row also carries the coaching metrics of tools/coach_metrics.py (units lost, losses after
moving onto a threatened tile, exposed units at END_TURN, Organization turn, cities and city levels, Giants,
monuments), summarised per opponent and paired with --baseline. `--unit-safety [basic|strict]` turns on the
learner's play-time filter (PolicySeat unit_safety; off by default, and off it changes no game).

Long games: --max-turns sets each side's turn limit only (the encoder keeps the checkpoint's horizon, config.json
records both); --max-turns 0 is no limit (a 200-turn safety stop). Above 30 turns the engine's action limit scales
to 250 x the turns, at most 10000, the engine's largest (--action-limit overrides) and each timeout row says why it stopped (timeout_reason).

These are diagnostics, not canonical results (CLAUDE.md rule 2): the canonical pool is the Tribes validation pool.
Label them "polybots diagnostic" wherever they are reported. There is no test pool here.

`--engine kevinz` plays the same schedule on kevinz917/superhuman-polytopia-bot's engine (the game's rules 2.17.3 =
version 123, Bardur only, tools/kevinz_bot) instead, and adds their bots as players: `kevinz:champion`,
`kevinz:champion+search` (their Studio's turn search), `kevinz:hero-1v1`, `kevinz:plato`, as opponents or as the
evaluated side (`--learner kevinz:...` in place of --model-path, which also allows 14x14 with --size 14). Games end
when a side has no city left (their rules) or at the turn limit (--max-turns, each side's own turns). Label these
"kevinz diagnostic". See docs/kevinz-bot.md.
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
from tools import coach_metrics  # noqa: E402

SCHEMA_VERSION = "polybots_eval_v1"
# Map seeds kept out of every development evaluation (never evaluate them): refused by `schedule`.
HELD_OUT_SEEDS = range(20000, 30000)
# up to this --max-turns the engine's action limit stays 3000 (as every evaluation so far); above it, it scales
LONG_GAME_TURNS = 30
OPPONENT_TRIBES = (pe.TRIBE_IMPERIUS, pe.TRIBE_XIN_XI, pe.TRIBE_OUMAJI)
LEARNER_TRIBES = {"bardur": pe.TRIBE_BARDUR, "imperius": pe.TRIBE_IMPERIUS, "xinxi": pe.TRIBE_XIN_XI,
                  "oumaji": pe.TRIBE_OUMAJI}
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
                if seed in HELD_OUT_SEEDS:
                    raise ValueError(f"seed {seed} is held out ({HELD_OUT_SEEDS.start}-{HELD_OUT_SEEDS.stop - 1}): "
                                     "never evaluate it")
                if seed < 1:
                    raise ValueError(f"seed {seed}: map seeds start at 1")
                tribe = (pe.TRIBE_BARDUR if pe.is_champion_spec(opp)  # the ported champion plays Bardur only
                         else int(opponent_tribes[(int(seed) - 1) % len(opponent_tribes)]))
                games.append(Game(opp, int(seed), int(seat), int(map_preset), int(learner_tribe), tribe, len(games)))
    return games


def seen_turn(turns_ended: int, encoder_horizon: int) -> int:
    """The turn a policy seat is shown: clamped to horizon-1 when encoder_horizon > 0 (long games)."""
    return min(int(turns_ended), encoder_horizon - 1) if encoder_horizon > 0 else int(turns_ended)


def play_game(game: pe.EngineGame, g: Game, learner, opponent, max_turns: int, mode: int = pe.MODE_MIGHT,
              action_limit: int = 3000, max_decisions_per_turn: int = 200, metrics: bool = True,
              timeout_reason: bool = False, encoder_horizon: int = 0) -> dict:
    """Play one scheduled game. `learner` is a PolicySeat; `opponent` a PolicySeat or a function (turn) -> index.
    Each side plays at most `max_turns` turns (as in training); the game stops when the mover has played them.
    metrics=True adds the coaching metrics of tools/coach_metrics.py (read-only, from the learner's own view).
    timeout_reason=True (long games) adds "timeout_reason" to a timeout: turn_limit or action_limit (the engine's
    `action_limit` decisions, both seats, ran out first).
    encoder_horizon > 0 (long games): policy seats see the turn as at most horizon-1, as in the live bot."""
    started = time.perf_counter()
    tribes = [g.learner_tribe, g.opponent_tribe] if g.seat == 1 else [g.opponent_tribe, g.learner_tribe]
    game.reset(g.seed, tribes, g.map, mode, action_limit)
    for seat_policy in (learner, opponent):
        if hasattr(seat_policy, "move_game"):
            seat_policy.reset(g.seed * 2 + g.seat)
        elif hasattr(seat_policy, "reset"):
            seat_policy.reset()
    this_turn = 0
    last_state = None
    coach = coach_metrics.GameMetrics() if metrics else None
    while game.playing():
        mover = game.mover()
        if game.turns_ended[mover] >= max_turns:
            break
        turn = game.turn()
        if mover == g.seat:
            last_state = pe.combat_state_from_views(turn, game.other_turn(), game.kills)
            if coach is not None:
                coach.observe(turn, game.turns_ended[mover])
        if this_turn >= max_decisions_per_turn:
            index = pe.end_turn_index(turn)
        elif hasattr(learner if mover == g.seat else opponent, "move_game"):  # their bot (tools/kevinz_bot)
            index = (learner if mover == g.seat else opponent).move_game(game)
        elif mover == g.seat:
            index = learner.move(turn, seen_turn(game.turns_ended[mover], encoder_horizon))
        elif hasattr(opponent, "move"):
            index = opponent.move(turn, seen_turn(game.turns_ended[mover], encoder_horizon))
        else:
            index = opponent(turn)
        if coach is not None and mover == g.seat:
            coach.on_move(turn, index, pe.move_kind(turn, index))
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
    if timeout_reason and outcome == "timeout":
        row["timeout_reason"] = "action_limit" if status == pe.STATUS_TRUNCATED else "turn_limit"
    if coach is not None:
        row.update(coach.finish(outcome))
    b = game.batch
    if hasattr(b, "capitals_held"):  # their engine: the true end state (not just the learner's view)
        held = b.capitals_held()
        cities = b.city_counts()
        scores = b.scores()
        row.update({"rounds": int(b.turn_number()), "true_cities_ours": int(cities[g.seat - 1]),
                    "true_cities_theirs": int(cities[other - 1]), "score_ours": int(scores[g.seat - 1]),
                    "score_theirs": int(scores[other - 1]),
                    "holds_enemy_capital": int(held.get(other) == g.seat),
                    "lost_own_capital": int(held.get(g.seat) == other)})
    for side, seat_policy in (("learner", learner), ("opponent", opponent)):
        if hasattr(seat_policy, "move_game"):
            row.update({f"{side}_kevinz_{k}": int(v) for k, v in seat_policy.counts.items()})
            seat_policy.counts = {k: 0 for k in seat_policy.counts}
    if hasattr(learner, "counts") and not hasattr(learner, "move_game"):
        row.update({f"learner_{k}_moves": int(v) for k, v in learner.counts.items()})
        for k in learner.counts:
            learner.counts[k] = 0
    if getattr(learner, "unit_safety", False):  # the play-time filter (PolicySeat unit_safety)
        row.update({f"learner_{k}": int(v) for k, v in learner.safety_counts.items()})
        for k in learner.safety_counts:
            learner.safety_counts[k] = 0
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
        s.update(coach_metrics.summarize(sub))
        if any("learner_unit_safety_vetoes" in r for r in sub):
            s["unit_safety_vetoes_per_game"] = float(np.mean([r.get("learner_unit_safety_vetoes", 0) for r in sub]))
        out[opp] = s
    return out


def paired(rows, baseline_rows) -> dict:
    """Paired difference in win rate (candidate - baseline) over the games both evaluations played, per opponent,
    and of the coaching metrics both carry (`metrics`: tools/coach_metrics.paired)."""
    base = {(r["opponent"], r["seed"], r["seat"], r["map"]): r for r in baseline_rows}
    out = {}
    for opp in sorted({r["opponent"] for r in rows}):
        both = [(r, base[k]) for r in rows if r["opponent"] == opp
                for k in [(r["opponent"], r["seed"], r["seat"], r["map"])] if k in base]
        pairs = [(a["win"], b["win"]) for a, b in both]
        if not pairs:
            continue
        d = np.array([a - b for a, b in pairs], dtype=float)
        se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")
        out[opp] = {"games": len(d), "candidate_win_rate": float(np.mean([a for a, _ in pairs])),
                    "baseline_win_rate": float(np.mean([b for _, b in pairs])), "difference": float(d.mean()),
                    "standard_error": se, "candidate_only_wins": int((d > 0).sum()), "baseline_only_wins": int((d < 0).sum())}
        metrics = coach_metrics.paired(both)
        if metrics:
            out[opp]["metrics"] = metrics
    return out


def make_kevinz_seat(spec: str, size: int, max_rounds: int):
    """`kevinz:champion[+search][:lanes=N:replies=N:sample]`: one of their bots on its own policy server."""
    from tools.kevinz_bot.client import KevinzClient, KevinzSeat, parse_spec

    opts = parse_spec(spec.split(":", 1)[1])
    client = KevinzClient(opts.pop("bot"), size=size, search=opts.pop("search"), max_turns=max_rounds,
                          lanes=opts.get("lanes"), replies=opts.get("replies"), sample=bool(opts.get("sample")))
    return KevinzSeat(client)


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
    p.add_argument("--model-path", type=Path, default=None, help="X.cleanrl_model (its sidecar beside it)")
    p.add_argument("--learner", default=None,
                   help="instead of --model-path: kevinz:BOT[+search] (--engine kevinz) or champion_polybots[:sample] "
                        "(the ported champion as the learner, any --learner-tribe, polybots engine)")
    p.add_argument("--opponents", nargs="+", default=["rush", "heuristic"],
                   help="rush | heuristic | random | snapshot:PATH | champion_polybots[:sample] | "
                        "kevinz:BOT[+search] (--engine kevinz) "
                        "(each plays every seed in both seats)")
    p.add_argument("--engine", choices=["polybots", "kevinz"], default="polybots",
                   help="polybots-engine (rules 124) or kevinz917's engine-rs (rules 123, Bardur only)")
    p.add_argument("--size", type=int, default=11, help="board size (our checkpoints: 11 only)")
    p.add_argument("--max-turns", type=int, default=None,
                   help="each side's turn limit (default: the checkpoint's training horizon, 20; kevinz learner: 30). "
                        "It is the game's length only: the encoder keeps the checkpoint's horizon. 0: no turn limit "
                        f"(a safety stop at {pe.GAME_TURNS_SAFETY_STOP} turns per side)")
    p.add_argument("--action-limit", type=int, default=None,
                   help="engine decisions (both seats) before a game stops as a timeout (default 3000; with "
                        f"--max-turns above {LONG_GAME_TURNS}: {pe.ACTION_LIMIT_PER_TURN} x the turns, at most "
                        f"{pe.ENGINE_MAX_ACTION_LIMIT}, the engine's largest). Set or "
                        "long: each timeout row says why (timeout_reason)")
    p.add_argument("--max-rounds", type=int, default=200, help="--engine kevinz: their engine's own round cap")
    p.add_argument("--seeds", type=int, default=100, help="number of map seeds: --seed-start .. --seed-start + N - 1")
    p.add_argument("--seed-start", "--first-seed", dest="seed_start", type=int, default=1,
                   help="first map seed (default 1; seeds 20000-29999 are held out and refused); --first-seed is "
                        "the same flag under the name tools/search_polybots.py uses")
    p.add_argument("--seats", type=int, nargs="+", default=[1, 2], choices=[1, 2])
    p.add_argument("--learner-tribe", choices=sorted(LEARNER_TRIBES), default="bardur",
                   help="the tribe our checkpoint plays (polybots engine only; their engine is Bardur only)")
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
    p.add_argument("--unit-safety", dest="unit_safety", nargs="?", const="basic", default=None,
                   choices=["off", "basic", "strict"],
                   help="the learner (a --model-path checkpoint) never moves a unit onto a tile where the visible "
                        "enemy can kill it next turn for no gain (tools/unit_safety.py; a vetoed move falls back "
                        "to its best safe move; strict: not even from a tile in reach already when a safe one is "
                        "open, polybots_env.unsafe_moves_strict). Bare flag: basic. Default: off, or "
                        "POLYVISION_POLYBOTS_UNIT_SAFETY. Opponents never filter")
    p.add_argument("--no-coach-metrics", dest="coach_metrics", action="store_false",
                   help="leave out the coaching metrics (tools/coach_metrics.py; polybots engine only)")
    args = p.parse_args(argv)
    if (args.model_path is None) == (args.learner is None):
        p.error("give exactly one of --model-path and --learner")
    if args.learner is not None and pe.is_champion_spec(args.learner):
        if args.engine != "polybots":
            p.error("--learner champion_polybots plays on --engine polybots")
    elif args.learner is not None and (args.engine != "kevinz" or not args.learner.startswith("kevinz:")):
        p.error("--learner takes kevinz:BOT (with --engine kevinz) or champion_polybots[:sample]")
    if any(o.startswith("kevinz:") for o in args.opponents) and args.engine != "kevinz":
        p.error("kevinz:BOT opponents need --engine kevinz")
    if any(pe.is_champion_spec(o) for o in args.opponents) and args.engine != "polybots":
        p.error("champion_polybots (the champion ported onto engine_fast) needs --engine polybots; "
                "on their engine use kevinz:champion")
    if args.model_path is not None and args.size != 11:
        p.error("our checkpoints are 11x11")
    if args.seeds < 1 or args.seed_start < 1:
        p.error("--seeds and --seed-start must be >= 1")
    seeds = seed_range(args)
    held = [s for s in seeds if s in HELD_OUT_SEEDS]
    if held:
        p.error(f"seeds {held[0]}..{held[-1]} are held out ({HELD_OUT_SEEDS.start}-{HELD_OUT_SEEDS.stop - 1}): "
                "never evaluate them; development seeds are e.g. 1-100 and 5001-5200")
    if seeds[-1] >= pe.TRAINING_SEED_BASE:
        p.error(f"seeds from {pe.TRAINING_SEED_BASE} up are training seeds")
    if args.engine == "kevinz" and args.learner_tribe != "bardur":
        p.error("--engine kevinz plays Bardur only (--learner-tribe bardur)")
    if args.unit_safety is None:  # the env var turns it on where it applies, the flag insists
        args.unit_safety = (pe.unit_safety_enabled() if args.model_path is not None and args.engine == "polybots"
                            else 0)
    args.unit_safety = pe.unit_safety_level(args.unit_safety)
    if args.unit_safety and (args.model_path is None or args.engine != "polybots"):
        p.error("--unit-safety filters a --model-path learner on --engine polybots")
    if args.engine != "polybots":
        args.coach_metrics = False  # the threat map reads polybots-engine views
    return args


def seed_range(args) -> range:
    """The map seeds an evaluation plays: --seed-start .. --seed-start + --seeds - 1."""
    return range(int(args.seed_start), int(args.seed_start) + int(args.seeds))


def main(argv=None):
    args = parse_args(argv)
    from pol_env.Tribes.py.environment_contract import read_checkpoint_metadata
    from tools.evaluate_combat import clear_training_only_environment, environment_settings

    kevinz = args.engine == "kevinz"
    if kevinz:
        os.environ["POLYVISION_POLYBOTS_ENGINE_MODULE"] = "tools.kevinz_bot.engine"
        os.environ["KEVINZ_BOT_MAX_ROUNDS"] = str(args.max_rounds)
    rules_path = None if kevinz else (os.environ.get(pe.RULES_ENV_VAR) or None)  # None: engine_fast's own rules
    model = args.model_path.resolve() if args.model_path else None
    meta = read_checkpoint_metadata(str(model)) if model else None
    snapshots = [o.split(":", 1)[1] for o in args.opponents if o.startswith("snapshot:")]
    if meta is None and snapshots:  # a champion learner: the snapshot opponents' encoder follows their checkpoint
        meta = read_checkpoint_metadata(str(Path(snapshots[0]).resolve()))
    rules, max_turns, max_legal = environment_settings(meta, "polytopia_2_15", 20) if meta else (None, 30, None)
    horizon = max_turns  # the encoder's turn horizon is part of the checkpoint's contract; the game limit is not
    if args.max_turns is not None:
        max_turns = int(args.max_turns) if args.max_turns > 0 else pe.GAME_TURNS_SAFETY_STOP
    long_games = args.action_limit is not None or max_turns > LONG_GAME_TURNS
    action_limit = (int(args.action_limit) if args.action_limit is not None else
                    pe.long_game_action_limit(max_turns) if max_turns > LONG_GAME_TURNS else pe.DEFAULT_ACTION_LIMIT)
    removed = clear_training_only_environment(os.environ)
    os.environ.update({"POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1", "POLYVISION_FOG_MEMORY": "0"})
    ef = pe.import_engine()
    id_changes = pe.use_rule_ids(rules_path) if args.ids == "rules" and not kevinz else {}
    needs_encoder = model is not None or bool(snapshots)
    encoder = (pe.WrapperEncoder(pe.start_tribes_wrapper(rules=rules, max_turns=horizon, max_legal_actions=max_legal,
                                                           meta=meta))
               if needs_encoder else None)
    if model is not None:
        learner_snap = pe.load_snapshot(str(model), encoder)
        learner_snap.deterministic = args.policy == "argmax"
        learner = pe.PolicySeat(encoder.copy(), learner_snap.act, unit_safety=args.unit_safety,
                                 overflow_heuristic=long_games)
        origin = pe.checkpoint_origin(meta, encoder.metadata(actor_mode=meta["actor_mode"],
                                                            max_legal_actions=meta["max_legal_actions"]))
    elif pe.is_champion_spec(args.learner):  # the ported champion plays our seat, as --learner-tribe
        learner_snap, origin = None, "kevinz_champion_polybots"
        learner = pe.make_kevinz_seat(args.learner, ef, args.size)
    else:
        learner_snap, origin = None, "kevinz"
        learner = make_kevinz_seat(args.learner, args.size, args.max_rounds)
    game = pe.EngineGame(pe.make_batch(ef, args.size, rules=rules_path), ef)
    tribes = (dict(learner_tribe=4, opponent_tribes=(4,)) if kevinz  # their engine: Bardur only
              else dict(learner_tribe=LEARNER_TRIBES[args.learner_tribe]))
    seeds = seed_range(args)
    games = schedule(args.opponents, seeds, tuple(args.seats), args.map, **tribes)
    stem = model.stem if model else args.learner.replace(":", "_").replace("+", "_")
    eval_id = args.eval_id or f"{args.engine}_{stem}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    out_dir = args.output_root / eval_id
    out_dir.mkdir(parents=True, exist_ok=False)
    config = {"schema_version": SCHEMA_VERSION, "label": f"{args.engine} diagnostic (not canonical)",
              "engine": args.engine, "learner_tribe": args.learner_tribe, "size": args.size, "max_rounds": args.max_rounds if kevinz else None,
              "model_path": str(model) if model else None, "learner": args.learner, "checkpoint_origin": origin,
              "checkpoint_environment_version": meta.get("phase1_environment_version") if meta else None,
              "environment_version": encoder.metadata()["phase1_environment_version"] if encoder else None,
              "engine_rules_version": ef.RULES if kevinz else pe.ENGINE_RULES_VERSION,
              "adapter_version": pe.ab.ADAPTER_VERSION,
              "opponents": args.opponents, "seeds": [seeds[0], seeds[-1]], "seats": args.seats, "map": args.map,
              "policy": args.policy, "seed": args.seed, "unit_safety": pe.UNIT_SAFETY_NAMES[args.unit_safety],
              "coach_metrics": bool(args.coach_metrics), "max_turns": max_turns, "encoder_horizon": horizon,
              "action_limit": action_limit, "ids": args.ids,
              "id_changes_from_rule_data": id_changes, "interface": pe.checkpoint_interface(meta) if meta else {}, "removed_training_settings": removed,
              "started": datetime.now(timezone.utc).isoformat()}
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True, default=str) + "\n")
    rows, opponents = [], {}
    with open(out_dir / "episodes.jsonl", "w") as fh:
        for g in games:
            if g.opponent.startswith("snapshot:") and g.opponent not in opponents:
                snap = make_opponent(g.opponent, encoder, g.seed, args.opponent_sampled)
                opponents[g.opponent] = (snap, pe.PolicySeat(encoder.copy(), snap.act, unit_safety=False,
                                                                    overflow_heuristic=long_games))
            if g.opponent.startswith("kevinz:") and g.opponent not in opponents:
                opponents[g.opponent] = (None, make_kevinz_seat(g.opponent, args.size, args.max_rounds))
            if pe.is_champion_spec(g.opponent) and g.opponent not in opponents:
                opponents[g.opponent] = (None, pe.make_kevinz_seat(g.opponent, ef, args.size))
            if g.opponent in opponents:
                snap, opp = opponents[g.opponent]
                if snap is not None:
                    snap.reseed(args.seed * 100_003 + g.index)
            else:
                opp = make_opponent(g.opponent, encoder, g.seed)
            if learner_snap is not None:
                learner_snap.reseed(args.seed * 1_000_003 + g.index)
            row = play_game(game, g, learner, opp, max_turns, action_limit=action_limit, metrics=args.coach_metrics,
                            timeout_reason=long_games, encoder_horizon=horizon if long_games else 0)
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
    for seat_policy in [learner] + [o for _, o in opponents.values()]:
        if hasattr(seat_policy, "client"):
            seat_policy.client.close()
    if encoder is not None:
        encoder.wrapper.close()


if __name__ == "__main__":
    main()
