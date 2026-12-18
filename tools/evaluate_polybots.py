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
Each polybots-engine row also carries the coaching metrics of tools/coach_metrics.py (units lost, losses after
moving onto a threatened tile, exposed units at END_TURN, Organization turn, cities and city levels, Giants,
monuments), summarised per opponent and paired with --baseline. `--unit-safety [basic|strict]` turns on the
learner's play-time filter (PolicySeat unit_safety; off by default, and off it changes no game).

Tribes, board sizes and seats (all opt-in; with the defaults every game, row and summary is unchanged):
- `--learner-tribe` takes any of the 12 standard tribes, several of them, or `all` (the 12-tribe sweep in one
  evaluation folder; summary.json adds `by_learner_tribe`). Each tribe's games are exactly the games a run with that
  tribe alone plays (the game index restarts per tribe), so sweep rows pair with single-tribe rows.
- The checkpoint's sidecar decides its interface: tribe inputs, full game and N-player inputs (as before, through
  polybots_env.use_checkpoint_interface) and now also `POLYVISION_ANY_SIZE` (an `+any_size_v1` checkpoint is encoded
  with any_size.AnySizeEncoder). Nothing needs to be set by hand; a setting given with another value is refused.
- `--size N` (8 or 11-30) plays another board: any-size checkpoints only (an 11x11 checkpoint is refused). The
  per-turn decision cap scales with the area (any_size.decisions_per_turn) off 11x11.
- `--n-seats N` (2-4) plays N-seat games: the learner at each of `--seats` (default every seat), the opponent spec on
  every other seat, opponent k's tribe the (seed - 1 + k)-th of --opponent-tribes. Rows add the placement
  (n_players.placements: 1 = first, eliminated seats last, survivors of a timeout share the places left) and summaries
  the mean placement, first-place rate and placement reward next to the win rate. Kevinz/champion bots are 1v1 only.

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

from pol_env.Tribes.py import environment_contract as EC  # noqa: E402
from pol_env.Tribes.py import polybots_env as pe  # noqa: E402
from tools import coach_metrics  # noqa: E402

SCHEMA_VERSION = "polybots_eval_v1"
# Map seeds kept out of every development evaluation (never evaluate them): refused by `schedule`.
HELD_OUT_SEEDS = range(20000, 30000)
OPPONENT_TRIBES = (pe.TRIBE_IMPERIUS, pe.TRIBE_XIN_XI, pe.TRIBE_OUMAJI)
# The 12 standard tribes by game id, keyed by their lower-case names without hyphens ("aimo", "xinxi"); the 4
# special tribes (game ids 3, 5, 16 and 17) are not offered. Names from environment_contract.GAME_TRIBE_NAMES.
SPECIAL_TRIBES = (3, 5, 16, 17)
LEARNER_TRIBES = {EC.GAME_TRIBE_NAMES[t].lower().replace("-", ""): t for t in EC.GAME_TRIBE_IDS
                  if t not in SPECIAL_TRIBES}
TRIBE_KEYS = {t: name for name, t in LEARNER_TRIBES.items()}
OUTCOMES = ("win", "loss", "timeout", "stopped")
DEFAULT_SIZE = 11
DEFAULT_N_SEATS = 2


@dataclass(frozen=True)
class Game:
    opponent: str
    seed: int
    seat: int
    map: int
    learner_tribe: int
    opponent_tribe: int
    index: int
    # N seats (--n-seats; a 2-seat game leaves both out of its row): the seat count and the tribes of the opponents
    # after the first, in turn order after the learner (the first is opponent_tribe)
    n_seats: int = DEFAULT_N_SEATS
    extra_opponent_tribes: tuple = ()

    @property
    def key(self):
        return (self.opponent, self.seed, self.seat, self.map)

    def seat_tribes(self) -> list:
        """The game tribe of every seat 1..n: the learner at `seat`, the opponents in turn order after it."""
        n = int(self.n_seats)
        out = [0] * n
        out[self.seat - 1] = self.learner_tribe
        for k, tribe in enumerate((self.opponent_tribe,) + tuple(self.extra_opponent_tribes)):
            out[(self.seat - 1 + k + 1) % n] = int(tribe)
        return out

    def row_fields(self) -> dict:
        """The game's fields in its episode row (a 2-seat game's are exactly the 1v1 evaluator's)."""
        d = asdict(self)
        if self.n_seats == DEFAULT_N_SEATS:
            d.pop("n_seats")
            d.pop("extra_opponent_tribes")
        else:
            d["extra_opponent_tribes"] = list(self.extra_opponent_tribes)
        return d


def pair_key(row) -> tuple:
    """A game's identity across evaluations: opponent, map seed, seat, map preset, learner tribe and seat count (rows
    without the last two are Bardur 1v1 rows: they were written before either could change)."""
    return (row["opponent"], row["seed"], row["seat"], row["map"], int(row.get("learner_tribe", pe.TRIBE_BARDUR)),
            int(row.get("n_seats", DEFAULT_N_SEATS)))


def schedule(opponents, seeds, seats=(1, 2), map_preset=1, learner_tribe=pe.TRIBE_BARDUR,
             opponent_tribes=OPPONENT_TRIBES, n_seats=DEFAULT_N_SEATS):
    games = []
    n_seats = int(n_seats)
    if not 2 <= n_seats <= EC.N_PLAYERS_MAX_SEATS:
        raise ValueError(f"{n_seats} seats: the engine plays 2 to {EC.N_PLAYERS_MAX_SEATS}")
    for opp in opponents:
        if n_seats > 2 and (pe.is_champion_spec(opp) or str(opp).startswith("kevinz:")):
            raise ValueError(f"{opp} plays 1v1 only (--n-seats 2)")
        for seed in seeds:
            for seat in seats:
                if not 1 <= int(seat) <= n_seats:
                    raise ValueError(f"seat {seat} of a {n_seats}-seat game")
                if seed >= pe.TRAINING_SEED_BASE:
                    raise ValueError(f"seed {seed} is a training seed (>= {pe.TRAINING_SEED_BASE})")
                if seed in HELD_OUT_SEEDS:
                    raise ValueError(f"seed {seed} is held out ({HELD_OUT_SEEDS.start}-{HELD_OUT_SEEDS.stop - 1}): "
                                     "never evaluate it")
                if seed < 1:
                    raise ValueError(f"seed {seed}: map seeds start at 1")
                tribe = (pe.TRIBE_BARDUR if pe.is_champion_spec(opp)  # the ported champion plays Bardur only
                         else int(opponent_tribes[(int(seed) - 1) % len(opponent_tribes)]))
                if n_seats == DEFAULT_N_SEATS:
                    games.append(Game(opp, int(seed), int(seat), int(map_preset), int(learner_tribe), tribe,
                                      len(games)))
                    continue
                extra = tuple(int(opponent_tribes[(int(seed) - 1 + k) % len(opponent_tribes)])
                              for k in range(1, n_seats - 1))
                games.append(Game(opp, int(seed), int(seat), int(map_preset), int(learner_tribe), tribe, len(games),
                                  n_seats, extra))
    return games


def schedule_tribes(opponents, seeds, seats, map_preset, learner_tribes, opponent_tribes=OPPONENT_TRIBES,
                    n_seats=DEFAULT_N_SEATS):
    """`schedule` for each learner tribe in turn (the --learner-tribe sweep). Each tribe's games keep the indices a
    run with that tribe alone gives them (index restarts at 0), so their sampling seeds, and so every game, are the
    same as in that run."""
    games = []
    for tribe in learner_tribes:
        games += schedule(opponents, seeds, seats, map_preset, learner_tribe=int(tribe),
                          opponent_tribes=opponent_tribes, n_seats=n_seats)
    return games


def play_game(game: pe.EngineGame, g: Game, learner, opponent, max_turns: int, mode: int = pe.MODE_MIGHT,
              action_limit: int = 3000, max_decisions_per_turn: int = 200, metrics: bool = True,
              extra_opponents=None) -> dict:
    """Play one scheduled game. `learner` is a PolicySeat; `opponent` a PolicySeat or a function (turn) -> index.
    Each side plays at most `max_turns` turns (as in training); the game stops when the mover has played them.
    metrics=True adds the coaching metrics of tools/coach_metrics.py (read-only, from the learner's own view).

    An N-seat game (g.n_seats > 2): `opponent` plays the seat after the learner's, `extra_opponents[k - 1]` the k-th
    seat after that (default: `opponent` again, fine for a stateless scripted function; a PolicySeat keeps per-game
    memory, so give each seat its own). The game stops when the learner is eliminated; the row adds its placement."""
    started = time.perf_counter()
    multi = g.n_seats > DEFAULT_N_SEATS
    if multi:
        tribes = g.seat_tribes()
        extra = list(extra_opponents or [])
        extra += [opponent] * (g.n_seats - 2 - len(extra))
        order = [(g.seat - 1 + k) % g.n_seats + 1 for k in range(1, g.n_seats)]  # opponents' seats in turn order
        seat_policies = dict(zip(order, [opponent] + extra))
    else:
        tribes = [g.learner_tribe, g.opponent_tribe] if g.seat == 1 else [g.opponent_tribe, g.learner_tribe]
        seat_policies = {3 - g.seat: opponent}
    game.reset(g.seed, tribes, g.map, mode, action_limit)
    reset_done = set()
    for seat_policy in [learner] + list(seat_policies.values()):
        if id(seat_policy) in reset_done:
            continue
        reset_done.add(id(seat_policy))
        if hasattr(seat_policy, "move_game"):
            seat_policy.reset(g.seed * 2 + g.seat)
        elif hasattr(seat_policy, "reset"):
            seat_policy.reset()
    this_turn = 0
    last_state = None
    coach = coach_metrics.GameMetrics() if metrics else None
    while game.playing():
        if multi and g.seat in game.eliminated:
            break  # the learner is out: its place is fixed
        mover = game.mover()
        seat_opp = seat_policies.get(mover, opponent)
        if game.turns_ended[mover] >= max_turns:
            break
        turn = game.turn()
        if mover == g.seat:
            last_state = pe.combat_state_from_views(turn, game.other_turn(), game.kills)
            if coach is not None:
                coach.observe(turn, game.turns_ended[mover])
        if this_turn >= max_decisions_per_turn:
            index = pe.end_turn_index(turn)
        elif hasattr(learner if mover == g.seat else seat_opp, "move_game"):  # their bot (tools/kevinz_bot)
            index = (learner if mover == g.seat else seat_opp).move_game(game)
        elif mover == g.seat:
            index = pe.seat_move(learner, turn, game.turns_ended[mover], game.tribe_pair(mover))
        elif hasattr(seat_opp, "move"):
            index = pe.seat_move(seat_opp, turn, game.turns_ended[mover], game.tribe_pair(mover))
        else:
            index = seat_opp(turn)
        if coach is not None and mover == g.seat:
            coach.on_move(turn, index, pe.move_kind(turn, index))
        kind = game.play(index)
        this_turn = 0 if kind == "EndTurn" else this_turn + 1
    status = game.status
    learner_out = multi and g.seat in game.eliminated
    if status == pe.STATUS_ENDED:
        outcome = "win" if game.winner() == g.seat else "loss"
    elif status in (pe.STATUS_REFUSED, pe.STATUS_FAILED):
        outcome = "stopped"
    elif learner_out:
        outcome = "loss"
    else:
        outcome = "timeout"
    other = (g.seat % g.n_seats) + 1 if multi else 3 - g.seat  # the next seat (the 1v1 opponent)
    kills_theirs = (sum(int(v) for s, v in game.kills.items() if s != g.seat) if multi
                    else int(game.kills.get(other, 0)))
    row = {"schema_version": SCHEMA_VERSION, **g.row_fields(), "outcome": outcome,
           **{o: int(outcome == o) for o in OUTCOMES},
           "learner_turns": int(game.turns_ended.get(g.seat, 0)), "opponent_turns": int(game.turns_ended.get(other, 0)),
           "decisions": int(game.decisions), "kills_ours": int(game.kills.get(g.seat, 0)),
           "kills_theirs": kills_theirs,
           "own_cities": int(last_state["tribes"]["0"]["cities"]) if last_state else None,
           "enemy_cities": int(last_state["tribes"]["1"]["cities"]) if last_state else None,
           "stop_reason": game.reason()[:200] if outcome == "stopped" else "",
           "duration_seconds": round(time.perf_counter() - started, 3)}
    if multi:
        row.update(placement_fields(game, g, outcome))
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


def placement_fields(game, g: Game, outcome: str) -> dict:
    """An N-seat row's placement (pol_env/Tribes/py/n_players.placements): the k-th seat eliminated places n - k, the
    winner first, the other seats share the places left (a timeout ranks the survivors equal; a game stopped by the
    engine counts as a timeout here). placement_reward = 1 - 2 (place - 1) / (n - 1): +1 first, -1 last."""
    from pol_env.Tribes.py import n_players as NP

    winner = int(game.winner()) if outcome in ("win", "loss") and game.status == pe.STATUS_ENDED else 0
    places = NP.placements(game.seats, game.eliminated, winner)
    place = float(places[g.seat])
    return {"placement": place, "placement_reward": NP.placement_reward(place, g.n_seats),
            "eliminated_seats": [int(s) for s in game.eliminated], "learner_eliminated": int(g.seat in game.eliminated)}


def summarize(rows) -> dict:
    out = {}
    for opp in sorted({r["opponent"] for r in rows}):
        sub = [r for r in rows if r["opponent"] == opp]
        n = len(sub)
        s = {"games": n, **{f"{o}_rate": sum(r[o] for r in sub) / n for o in OUTCOMES},
             "mean_decisions": float(np.mean([r["decisions"] for r in sub])),
             "mean_learner_turns": float(np.mean([r["learner_turns"] for r in sub]))}
        for seat in range(1, EC.N_PLAYERS_MAX_SEATS + 1):  # seats 3 and 4 exist in N-seat games only
            ss = [r for r in sub if r["seat"] == seat]
            if ss:
                s[f"win_rate_seat{seat}"] = sum(r["win"] for r in ss) / len(ss)
                if all("placement" in r for r in ss):
                    s[f"mean_placement_seat{seat}"] = float(np.mean([float(r["placement"]) for r in ss]))
        s.update(coach_metrics.summarize(sub))
        if any("learner_unit_safety_vetoes" in r for r in sub):
            s["unit_safety_vetoes_per_game"] = float(np.mean([r.get("learner_unit_safety_vetoes", 0) for r in sub]))
        if all("placement" in r for r in sub):  # N-seat games (--n-seats)
            s.update(placement_summary(sub))
        out[opp] = s
    return out


def placement_summary(rows) -> dict:
    """Mean placement (1 = first), the rate of first places (ties excluded) and of last places, and the mean placement
    reward, over N-seat rows."""
    places = np.array([float(r["placement"]) for r in rows])
    n = np.array([int(r["n_seats"]) for r in rows])
    return {"mean_placement": float(places.mean()), "first_place_rate": float(np.mean(places == 1.0)),
            "last_place_rate": float(np.mean(places == n)),
            "mean_placement_reward": float(np.mean([float(r["placement_reward"]) for r in rows])),
            "learner_eliminated_rate": float(np.mean([int(r.get("learner_eliminated", 0)) for r in rows]))}


def summarize_by_learner_tribe(rows) -> dict:
    """`summarize` per learner tribe (the --learner-tribe sweep), keyed by tribe name, plus the pooled win rate."""
    out = {}
    for tribe in sorted({int(r["learner_tribe"]) for r in rows}):
        sub = [r for r in rows if int(r["learner_tribe"]) == tribe]
        out[TRIBE_KEYS.get(tribe, str(tribe))] = {"tribe_id": tribe, "games": len(sub),
                                                  "win_rate": sum(r["win"] for r in sub) / len(sub),
                                                  "by_opponent": summarize(sub)}
    return out


def paired(rows, baseline_rows) -> dict:
    """Paired difference in win rate (candidate - baseline) over the games both evaluations played (`pair_key`: the
    same opponent, seed, seat, map, learner tribe and seat count), per opponent, and of the coaching metrics both carry
    (`metrics`: tools/coach_metrics.paired). Board sizes are checked from the folders' config.json (`main`)."""
    base = {pair_key(r): r for r in baseline_rows}
    out = {}
    for opp in sorted({r["opponent"] for r in rows}):
        both = [(r, base[k]) for r in rows if r["opponent"] == opp for k in [pair_key(r)] if k in base]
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
        if all("placement" in a and "placement" in b for a, b in both):  # N-seat games: lower is better
            dp = np.array([float(a["placement"]) - float(b["placement"]) for a, b in both])
            out[opp]["placement_difference"] = float(dp.mean())
            out[opp]["placement_standard_error"] = (float(dp.std(ddof=1) / np.sqrt(len(dp))) if len(dp) > 1
                                                    else float("nan"))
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
    p.add_argument("--size", type=int, default=DEFAULT_SIZE,
                   help="board side (8 or 11-30 on polybots; an 11x11 checkpoint plays 11 only, an any-size "
                        "(+any_size_v1) checkpoint any of them; kevinz learners 11 or 14)")
    p.add_argument("--n-seats", dest="n_seats", type=int, default=DEFAULT_N_SEATS, choices=[2, 3, 4],
                   help="seats per game (polybots engine; default 2). With more, the opponent spec plays every "
                        "other seat and rows add the learner's placement")
    p.add_argument("--max-turns", type=int, default=None,
                   help="each side's turn limit (default: the checkpoint's training horizon, 20; kevinz learner: 30)")
    p.add_argument("--max-rounds", type=int, default=200, help="--engine kevinz: their engine's own round cap")
    p.add_argument("--seeds", type=int, default=100, help="number of map seeds: --seed-start .. --seed-start + N - 1")
    p.add_argument("--seed-start", "--first-seed", dest="seed_start", type=int, default=1,
                   help="first map seed (default 1; seeds 20000-29999 are held out and refused); --first-seed is "
                        "the same flag under the name tools/search_polybots.py uses")
    p.add_argument("--seats", type=int, nargs="+", default=None, choices=[1, 2, 3, 4],
                   help="the learner's seats (default: every seat of --n-seats, i.e. 1 2)")
    p.add_argument("--learner-tribe", nargs="+", choices=sorted(LEARNER_TRIBES) + ["all"], default=["bardur"],
                   help="the tribe(s) our checkpoint plays: one or more of the 12 standard tribes, or all (the 12-tribe "
                        "sweep in one folder; polybots engine only, their engine is Bardur only)")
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
    tribes = []
    for name in args.learner_tribe:
        for t in (sorted(LEARNER_TRIBES, key=LEARNER_TRIBES.get) if name == "all" else [name]):
            if t not in tribes:
                tribes.append(t)
    args.learner_tribes = tribes
    args.learner_tribe = tribes[0] if len(tribes) == 1 else ("all" if len(tribes) == len(LEARNER_TRIBES)
                                                             else ",".join(tribes))
    if args.seats is None:
        args.seats = list(range(1, args.n_seats + 1))
    if any(s > args.n_seats for s in args.seats):
        p.error(f"--seats {args.seats}: a {args.n_seats}-seat game has seats 1..{args.n_seats}")
    if args.n_seats > DEFAULT_N_SEATS:
        if args.engine != "polybots":
            p.error("--n-seats > 2 needs --engine polybots (kevinz917's engine is 1v1)")
        if args.learner is not None:
            p.error("--n-seats > 2 evaluates a --model-path checkpoint (the champion and kevinz bots are 1v1 only)")
        if any(pe.is_champion_spec(o) or o.startswith("kevinz:") for o in args.opponents):
            p.error("champion_polybots and kevinz:BOT play 1v1 only (--n-seats 2)")
    if args.engine == "polybots" and args.size != DEFAULT_SIZE:
        from pol_env.Tribes.py.any_size import ENGINE_SIZES
        if args.size not in ENGINE_SIZES:
            p.error(f"--size {args.size}: the engine plays sides 8 and 11-30")
        # an 11x11 checkpoint (learner or snapshot opponent) is refused in main, from its sidecar
        # (checkpoint_settings)
    elif args.engine == "kevinz" and args.model_path is not None and args.size != DEFAULT_SIZE:
        p.error("our checkpoints play 11x11 on --engine kevinz")
    if args.seeds < 1 or args.seed_start < 1:
        p.error("--seeds and --seed-start must be >= 1")
    seeds = seed_range(args)
    held = [s for s in seeds if s in HELD_OUT_SEEDS]
    if held:
        p.error(f"seeds {held[0]}..{held[-1]} are held out ({HELD_OUT_SEEDS.start}-{HELD_OUT_SEEDS.stop - 1}): "
                "never evaluate them; development seeds are e.g. 1-100 and 5001-5200")
    if seeds[-1] >= pe.TRAINING_SEED_BASE:
        p.error(f"seeds from {pe.TRAINING_SEED_BASE} up are training seeds")
    if args.engine == "kevinz" and args.learner_tribes != ["bardur"]:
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


class EvalContext:
    """The game settings the any-size scalars read (any_size.AnySizeEncoder's context, as the env binds itself):
    the seat count and the map preset of the evaluation's games."""

    def __init__(self, n_seats: int, map_preset: int):
        self.n_seats, self.map_preset = int(n_seats), int(map_preset)

    def any_size_context(self):
        return self.n_seats, self.map_preset


def checkpoint_settings(meta: dict, environ=None, size: int = DEFAULT_SIZE, n_seats: int = DEFAULT_N_SEATS) -> dict:
    """What the checkpoint's sidecar says its encoder needs, checked against `environ` (default os.environ) before
    any engine or JVM starts. The checkpoint's environment version decides, never a hand-set flag:
    - `POLYVISION_ANY_SIZE`: on for an `+any_size_v1` checkpoint (returned in `env`, for main to set); a value given
      in `environ` that differs is refused, and an 11x11 checkpoint is refused on any board but 11x11;
    - tribe inputs, full game, N-player inputs and the other interface settings (polybots_env.checkpoint_interface):
      checked here with polybots_env.use_checkpoint_interface's own rules on a copy of `environ` (it sets them for
      real when the wrapper starts).
    Returns {"any_size", "env", "interface"} and, for an any-size checkpoint, "padded_size" (the larger of --size and
    the sidecar's any_size_padded_size: the network is size-free, the padding only has to hold the board),
    "supported_sizes" (its training mix, when the sidecar has it), "size_in_training_mix" and "n_player_inputs"."""
    import contextlib
    import io

    environ = os.environ if environ is None else environ
    version = str((meta or {}).get("phase1_environment_version", "") or "")
    any_size = EC.any_size_of_version(version)
    given = str(environ.get(EC.ANY_SIZE_ENV_VAR, "") or "").strip().lower()
    if given:
        norm = {"1": "1", "true": "1", "0": "0", "false": "0"}.get(given, given)
        if norm != ("1" if any_size else "0"):
            what = "any size, +any_size_v1" if any_size else "11x11, no +any_size_v1"
            raise SystemExit(f"{EC.ANY_SIZE_ENV_VAR}={given!r} differs from the checkpoint's interface ({what}); "
                             "unset it: the evaluator reads it from the sidecar")
    if not any_size and int(size) != DEFAULT_SIZE:
        raise SystemExit(f"--size {size}: this checkpoint has no {EC.ANY_SIZE_VERSION_SUFFIX} in its environment "
                         "version, so it plays 11x11 only")
    probe = {k: v for k, v in environ.items()}
    if any_size:
        probe[EC.ANY_SIZE_ENV_VAR] = "1"
    with contextlib.redirect_stdout(io.StringIO()):
        interface = pe.use_checkpoint_interface(meta, environ=probe)  # SystemExit on a mismatch
    out = {"any_size": bool(any_size), "env": {EC.ANY_SIZE_ENV_VAR: "1"} if any_size else {},
           "interface": dict(interface)}
    if any_size:
        supported = [int(s) for s in (meta.get("supported_sizes") or [])]
        out.update(padded_size=max(int(size), int(meta.get("any_size_padded_size") or 0)),
                   supported_sizes=supported,
                   size_in_training_mix=(int(size) in supported) if supported else None,
                   n_player_inputs=bool(EC.n_players_of_version(version)))
    return out


def baseline_mismatch(config: dict, baseline_config: dict) -> list:
    """The settings an earlier evaluation (its config.json) played differently, so its rows must not be paired: the
    board size and the seat count (both absent from rows; absent from old configs means 11 and 2)."""
    out = []
    for key, default in (("size", DEFAULT_SIZE), ("n_seats", DEFAULT_N_SEATS)):
        a, b = config.get(key, default), baseline_config.get(key, default)
        if a is None:
            a = default
        if b is None:
            b = default
        if int(a) != int(b):
            out.append(f"{key} {a} vs the baseline's {b}")
    return out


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
    # the sidecar decides the interface (tribe inputs, full game, N players and any size); refused on a mismatch
    settings = checkpoint_settings(meta, os.environ, args.size, args.n_seats) if meta and not kevinz else None
    if args.baseline is not None and (args.baseline / "config.json").exists():
        mismatch = baseline_mismatch({"size": args.size, "n_seats": args.n_seats},
                                     json.loads((args.baseline / "config.json").read_text()))
        if mismatch:
            raise SystemExit(f"--baseline {args.baseline} played other games: " + "; ".join(mismatch))
    rules, max_turns, max_legal = environment_settings(meta, "polytopia_2_15", 20) if meta else (None, 30, None)
    horizon = max_turns  # the encoder's turn horizon is part of the checkpoint's contract; the game limit is not
    if args.max_turns is not None:
        max_turns = int(args.max_turns)
    removed = clear_training_only_environment(os.environ)
    os.environ.update({"POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1", "POLYVISION_FOG_MEMORY": "0"})
    os.environ[pe.LEGAL_OVERFLOW_ENV_VAR] = "1"  # a position over max_legal_actions widens instead of crashing (181)
    if settings is not None:
        os.environ.update(settings["env"])  # POLYVISION_ANY_SIZE=1 for an any-size checkpoint
    ef = pe.import_engine()
    id_changes = pe.use_rule_ids(rules_path) if args.ids == "rules" and not kevinz else {}
    needs_encoder = model is not None or bool(snapshots)
    encoder = (pe.WrapperEncoder(pe.start_tribes_wrapper(rules=rules, max_turns=horizon, max_legal_actions=max_legal,
                                                           meta=meta))
               if needs_encoder else None)
    base_encoder = encoder
    if encoder is not None and settings is not None and settings["any_size"]:
        # an any-size checkpoint: the wrapper's encoding for this board, padded to P, with its mask plane, any-size
        # scalars (board, seats, map) and integer legal columns (pol_env/Tribes/py/any_size.py)
        from pol_env.Tribes.py.any_size import AnySizeEncoder
        encoder = AnySizeEncoder(base_encoder, args.size, settings["padded_size"],
                                 settings["supported_sizes"] or (args.size,), EvalContext(args.n_seats, args.map))
    if model is not None:
        learner_snap = pe.load_snapshot(str(model), encoder)
        learner_snap.deterministic = args.policy == "argmax"
        learner = pe.PolicySeat(encoder.copy(), learner_snap.act, unit_safety=args.unit_safety)
        origin = pe.checkpoint_origin(meta, encoder.metadata(actor_mode=meta["actor_mode"],
                                                            max_legal_actions=meta["max_legal_actions"]))
    elif pe.is_champion_spec(args.learner):  # the ported champion plays our seat, as --learner-tribe
        learner_snap, origin = None, "kevinz_champion_polybots"
        learner = pe.make_kevinz_seat(args.learner, ef, args.size)
    else:
        learner_snap, origin = None, "kevinz"
        learner = make_kevinz_seat(args.learner, args.size, args.max_rounds)
    game = pe.EngineGame(pe.make_batch(ef, args.size, rules=rules_path), ef)
    tribes = (dict(learner_tribes=(4,), opponent_tribes=(4,)) if kevinz  # their engine: Bardur only
              else dict(learner_tribes=tuple(LEARNER_TRIBES[t] for t in args.learner_tribes),
                        opponent_tribes=tuple(args.opponent_tribes)))
    seeds = seed_range(args)
    games = schedule_tribes(args.opponents, seeds, tuple(args.seats), args.map, n_seats=args.n_seats, **tribes)
    decisions_cap = 200
    if not kevinz and args.size != DEFAULT_SIZE:  # the per-turn cap follows the board, as in training (CHANGELOG 184)
        from pol_env.Tribes.py.any_size import decisions_per_turn
        decisions_cap = decisions_per_turn(args.size)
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
              "opponent_tribes": list(tribes["opponent_tribes"]),
              "policy": args.policy, "seed": args.seed, "unit_safety": pe.UNIT_SAFETY_NAMES[args.unit_safety],
              "coach_metrics": bool(args.coach_metrics), "max_turns": max_turns, "encoder_horizon": horizon, "ids": args.ids,
              "id_changes_from_rule_data": id_changes, "interface": pe.checkpoint_interface(meta) if meta else {}, "removed_training_settings": removed,
              "started": datetime.now(timezone.utc).isoformat()}
    if len(args.learner_tribes) > 1:  # the tribe sweep (a single tribe's config is unchanged)
        config["learner_tribes"] = list(args.learner_tribes)
    if args.n_seats != DEFAULT_N_SEATS:
        config["n_seats"] = args.n_seats
        config["n_player_inputs"] = bool(settings and settings.get("n_player_inputs"))
    if settings is not None and settings["any_size"]:
        config["any_size"] = {k: settings[k] for k in ("padded_size", "supported_sizes", "size_in_training_mix")}
        config["max_decisions_per_turn"] = decisions_cap
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True, default=str) + "\n")
    rows, opponents, extra_seats = [], {}, {}
    with open(out_dir / "episodes.jsonl", "w") as fh:
        for g in games:
            if g.opponent.startswith("snapshot:") and g.opponent not in opponents:
                snap = make_opponent(g.opponent, encoder, g.seed, args.opponent_sampled)
                opponents[g.opponent] = (snap, pe.PolicySeat(encoder.copy(), snap.act, unit_safety=False))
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
            extra = None
            if g.n_seats > DEFAULT_N_SEATS:  # one policy per further seat (a PolicySeat keeps per-game memory)
                extra = []
                for k in range(1, g.n_seats - 1):
                    if g.opponent in opponents:
                        key = (g.opponent, k)
                        if key not in extra_seats:
                            snap = opponents[g.opponent][0]
                            extra_seats[key] = pe.PolicySeat(encoder.copy(), snap.act, unit_safety=False)
                        extra.append(extra_seats[key])
                    else:
                        extra.append(make_opponent(g.opponent, encoder, g.seed + 1_000_003 * k))
            row = play_game(game, g, learner, opp, max_turns, metrics=args.coach_metrics,
                            max_decisions_per_turn=decisions_cap, extra_opponents=extra)
            rows.append(row)
            fh.write(json.dumps(row, sort_keys=True) + "\n")
            fh.flush()
            if len(rows) % 20 == 0:
                print(f"[{len(rows)}/{len(games)}] {json.dumps(summarize(rows))}", flush=True)
    summary = {"schema_version": SCHEMA_VERSION, "label": config["label"], "by_opponent": summarize(rows),
               "games": len(rows), "finished": datetime.now(timezone.utc).isoformat()}
    if len(args.learner_tribes) > 1:
        summary["by_learner_tribe"] = summarize_by_learner_tribe(rows)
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
    if base_encoder is not None:
        base_encoder.wrapper.close()


if __name__ == "__main__":
    main()
