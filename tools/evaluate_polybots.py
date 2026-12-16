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
(--opponent-tribes) with the seed (the champion: Bardur). A checkpoint with tribe inputs sees both tribes (from the
game setup; the opponent's only after first contact). The checkpoint plays its
highest-logit action (`--policy sampled` samples with a per-game seed derived from --seed). Every game is a pure
function of (opponent, map seed, seat, policy), so two evaluations with the same settings are paired game by game:
`--baseline DIR` writes the paired difference in win rate against an earlier evaluation.

Writes outputs/evaluations/<id>/: config.json, episodes.jsonl, summary.json (and paired.json with --baseline).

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

SCHEMA_VERSION = "polybots_eval_v1"
# Map seeds kept out of every development evaluation (never evaluate them): refused by `schedule`.
HELD_OUT_SEEDS = range(20000, 30000)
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


def play_game(game: pe.EngineGame, g: Game, learner, opponent, max_turns: int, mode: int = pe.MODE_MIGHT,
              action_limit: int = 3000, max_decisions_per_turn: int = 200, trace: bool = False) -> dict:
    """Play one scheduled game. `learner` is a PolicySeat; `opponent` a PolicySeat or a function (turn) -> index.
    Each side plays at most `max_turns` turns (as in training); the game stops when the mover has played them.
    The row also counts, from the learner's own views (tools/unit_safety.py), its MOVEs onto tiles the unit-safety
    model calls lethal and the units lost in the enemy's next turn after them, and the filter's vetoes when the
    learner carries it (--unit-safety)."""
    from tools import unit_safety

    started = time.perf_counter()
    guard = unit_safety.guard_of(learner)
    tracker = unit_safety.LethalMoveTracker(g.seat)
    tribes = [g.learner_tribe, g.opponent_tribe] if g.seat == 1 else [g.opponent_tribe, g.learner_tribe]
    game.reset(g.seed, tribes, g.map, mode, action_limit)
    for seat_policy in (learner, opponent):
        if hasattr(seat_policy, "move_game"):
            seat_policy.reset(g.seed * 2 + g.seat)
        elif hasattr(seat_policy, "reset"):
            seat_policy.reset()
    this_turn = 0
    last_state = None
    turn_trace, traced_turn = [], -1
    spend, turn_counts, start_stars = [], {}, None
    while game.playing():
        mover = game.mover()
        if game.turns_ended[mover] >= max_turns:
            break
        turn = game.turn()
        if mover == g.seat:
            last_state = pe.combat_state_from_views(turn, game.other_turn(), game.kills)
            if trace and game.turns_ended[mover] != traced_turn:  # start of each learner turn (diagnostic only)
                traced_turn = game.turns_ended[mover]
                turn_trace.append(_trace_entry(traced_turn, turn, last_state, g.seat))
            tracker.own_decision(turn)
        if this_turn >= max_decisions_per_turn:
            index = pe.end_turn_index(turn)
        elif hasattr(learner if mover == g.seat else opponent, "move_game"):  # their bot (tools/kevinz_bot)
            index = (learner if mover == g.seat else opponent).move_game(game)
        elif mover == g.seat:
            index = pe.seat_move(learner, turn, game.turns_ended[mover], game.tribe_pair(mover))
        elif hasattr(opponent, "move"):
            index = pe.seat_move(opponent, turn, game.turns_ended[mover], game.tribe_pair(mover))
        else:
            index = opponent(turn)
        if mover == g.seat:
            tracker.played(turn, index, pe.move_kind(turn, index))
        kind = game.play(index)
        if trace and mover == g.seat:  # what we did with our stars this turn (diagnostic only)
            if start_stars is None:
                start_stars = _stars(turn)
            turn_counts[kind] = turn_counts.get(kind, 0) + 1
            if kind == "EndTurn":
                spend.append([int(game.turns_ended[mover]) - 1, start_stars, _stars(turn)] +
                             [turn_counts.get(k, 0) for k in SPEND_KINDS])
                turn_counts, start_stars = {}, None
        this_turn = 0 if kind == "EndTurn" else this_turn + 1
    tracker.finish(game)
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
           "duration_seconds": round(time.perf_counter() - started, 3),
           "unit_safety": int(guard is not None), **tracker.row()}
    if guard is not None:
        row.update({f"unit_safety_{k}": int(v) for k, v in guard.take_counts().items()})
    if trace:
        row["trace"] = turn_trace
        row["spend"] = spend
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
    return row


TRACE_FIELDS = ["turn", "own_cities", "enemy_cities", "kills_ours", "kills_theirs", "explored", "own_units",
                "enemy_units", "own_score", "enemy_score"]


SPEND_FIELDS = ["turn", "stars_start", "stars_unspent", "train", "research", "build", "capture", "city_reward",
                "upgrade", "move", "attack"]
SPEND_KINDS = ["Train", "Research", "Build", "Capture", "CityReward", "Upgrade", "Move", "Attack"]


def _stars(turn) -> int:
    return int(turn.scalars[list(turn.names["scalar_fields"]).index("stars")])


def _trace_entry(turn_index, turn, state, seat) -> list:
    """One `--trace` entry at the start of a learner turn: true counts for both sides (from both views) and the
    learner's explored tiles. Read only for loss analysis; never shown to either policy."""
    names = list(turn.names["tile_planes"])
    explored = int((np.asarray(turn.tiles)[names.index("explored")] == 1).sum())
    units = state["units"]
    own_units = sum(1 for u in units if int(u.get("tribe", u.get("owner", -1))) == 0)
    t = state["tribes"]
    return [int(turn_index), t["0"]["cities"], t["1"]["cities"], t["0"]["kills"], t["1"]["kills"], explored,
            own_units, len(units) - own_units, int(t["0"]["score"]), int(t["1"]["score"])]


def summarize(rows) -> dict:
    out = {}
    for opp in sorted({r["opponent"] for r in rows}):
        sub = [r for r in rows if r["opponent"] == opp]
        n = len(sub)
        s = {"games": n, **{f"{o}_rate": sum(r[o] for r in sub) / n for o in OUTCOMES},
             "mean_decisions": float(np.mean([r["decisions"] for r in sub])),
             "mean_learner_turns": float(np.mean([r["learner_turns"] for r in sub]))}
        for key in ("lethal_moves", "lethal_veto", "lethal_at_end_turn", "lost_after_lethal_move", "lost_veto",
                    "unit_safety_vetoes", "unit_safety_fallback_escape", "unit_safety_fallback_lethal"):
            vals = [r.get(key) for r in sub]
            if all(v is not None for v in vals):  # rows from before CHANGELOG 122 (or a failed tracker) have none
                s[f"mean_{key}"] = float(np.mean(vals))
        if all("unit_safety" in r for r in sub):
            s["unit_safety"] = float(np.mean([r["unit_safety"] for r in sub]))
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
                   help="each side's turn limit (default: the checkpoint's training horizon, 20; kevinz learner: 30)")
    p.add_argument("--max-rounds", type=int, default=200, help="--engine kevinz: their engine's own round cap")
    p.add_argument("--seeds", type=int, default=100, help="number of map seeds: --seed-start .. --seed-start + N - 1")
    p.add_argument("--seed-start", "--first-seed", dest="seed_start", type=int, default=1,
                   help="first map seed (default 1; seeds 20000-29999 are held out and refused); --first-seed is "
                        "the same flag under the name tools/search_polybots.py uses")
    p.add_argument("--trace", action="store_true", help="add a per-learner-turn trace to each episode row "
                   "(cities, kills, explored tiles, units, score; diagnostic)")
    p.add_argument("--seats", type=int, nargs="+", default=[1, 2], choices=[1, 2])
    p.add_argument("--learner-tribe", choices=sorted(LEARNER_TRIBES), default="bardur",
                   help="the tribe our checkpoint plays (polybots engine only; their engine is Bardur only)")
    p.add_argument("--map", type=int, default=1, choices=sorted(pe.MAP_PRESETS), help="map preset (1 drylands)")
    p.add_argument("--opponent-tribes", type=int, nargs="+", default=list(OPPONENT_TRIBES),
                   help="game tribe ids the opponent cycles through with the seed (7 13 10)")
    p.add_argument("--policy", choices=["argmax", "sampled"], default="argmax")
    p.add_argument("--opponent-sampled", action="store_true", help="snapshot opponents sample instead of argmax")
    p.add_argument("--seed", type=int, default=42, help="base of the per-game sampling seeds (--policy sampled)")
    p.add_argument("--ids", choices=["rules", "adapter"], default="rules",
                   help="unit/tech ids from the rule data's names (default) or the adapter's tables")
    p.add_argument("--eval-id", default=None)
    p.add_argument("--output-root", type=Path, default=REPO_ROOT / "outputs/evaluations")
    p.add_argument("--baseline", type=Path, default=None, help="an earlier polybots evaluation folder to pair with")
    p.add_argument("--device", default="cpu")
    p.add_argument("--unit-safety", action="store_true",
                   help="play the checkpoint with the play-time unit safety filter (tools/unit_safety.py, CHANGELOG "
                        "122): its MOVEs onto tiles where visible enemy units could kill the unit next turn are "
                        "vetoed unless they gain something (off by default: results unchanged)")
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
    if args.unit_safety and args.model_path is None:
        p.error("--unit-safety filters our checkpoint's moves (--model-path)")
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
        max_turns = int(args.max_turns)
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
        learner = pe.PolicySeat(encoder.copy(), learner_snap.act)
        if args.unit_safety:
            from tools import unit_safety
            unit_safety.guard_seat(learner)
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
              else dict(learner_tribe=LEARNER_TRIBES[args.learner_tribe], opponent_tribes=tuple(args.opponent_tribes)))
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
              "opponents": args.opponents, "seeds": [seeds[0], seeds[-1]], "trace": args.trace, "seats": args.seats, "map": args.map,
              "opponent_tribes": list(tribes["opponent_tribes"]),
              "policy": args.policy, "unit_safety": bool(args.unit_safety), "seed": args.seed, "max_turns": max_turns, "encoder_horizon": horizon, "ids": args.ids,
              "id_changes_from_rule_data": id_changes, "interface": pe.checkpoint_interface(meta) if meta else {}, "removed_training_settings": removed,
              "started": datetime.now(timezone.utc).isoformat()}
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True, default=str) + "\n")
    rows, opponents = [], {}
    with open(out_dir / "episodes.jsonl", "w") as fh:
        for g in games:
            if g.opponent.startswith("snapshot:") and g.opponent not in opponents:
                snap = make_opponent(g.opponent, encoder, g.seed, args.opponent_sampled)
                opponents[g.opponent] = (snap, pe.PolicySeat(encoder.copy(), snap.act))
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
            row = play_game(game, g, learner, opp, max_turns, trace=args.trace)
            rows.append(row)
            fh.write(json.dumps(row, sort_keys=True) + "\n")
            fh.flush()
            if len(rows) % 20 == 0:
                print(f"[{len(rows)}/{len(games)}] {json.dumps(summarize(rows))}", flush=True)
    summary = {"schema_version": SCHEMA_VERSION, "label": config["label"], "by_opponent": summarize(rows),
               "games": len(rows), "unit_safety": bool(args.unit_safety),
               "unit_safety_vetoes": int(sum(r.get("unit_safety_vetoes") or 0 for r in rows)),
               "lost_after_lethal_move": int(sum(r.get("lost_after_lethal_move") or 0 for r in rows)),
               "finished": datetime.now(timezone.utc).isoformat()}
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
