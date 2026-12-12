#!/usr/bin/env python
"""How a checkpoint spends its stars, turn by turn (polybots diagnostic, not canonical).

    python tools/star_usage.py --tag s11 --model-path runs/.../X.cleanrl_model --learner-tribe oumaji \
        --opponents champion_polybots --seed-start 5001 --seeds 20 --max-turns 50

Every flag after --tag/--rows-root goes to tools/evaluate_polybots.py unchanged: this tool runs that evaluator's
main() and only wraps its play_game, so the games are exactly the evaluator's games (same schedule, same argmax
policy, same opponents). The wrapper puts a recorder in front of the learner. The recorder only reads the
learner's own view at each learner decision (the stars scalar, its own cities) and the move it picked; it never
changes a move.

Per learner turn it writes one JSONL row to outputs/polybots_diagnostics/star_usage/<tag>.jsonl:
    turn                 own turn number (1 = first turn)
    stars_start          stars at the first decision of the turn
    income               stars_start minus stars left at our previous END_TURN (None on turn 1)
    spent                stars that went down during the turn, by the move that caused it
    spent_<category>     the same split into unit (Train), tech (Research), build (Build, not road),
                         road (Build road), upgrade (Upgrade), other (anything else that cost stars)
    gained               stars that went up during the turn (ruins, city rewards, captures ...)
    stars_end            stars at our END_TURN
    cities, city_levels  own cities and the sum of their levels at the start of the turn
    decisions            learner decisions this turn
    forced_end           1 if the evaluator ended the turn itself (200-decision cap): the last move is not seen
plus the game's key (seed, seat, opponent) and outcome / game length. Then `--aggregate` prints and writes the
turn-bucket table (tools/star_usage.py --aggregate FILE ...).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ROWS_ROOT = REPO_ROOT / "outputs/polybots_diagnostics/star_usage"
CATEGORIES = ("unit", "tech", "build", "road", "upgrade", "other")
BUCKETS = ((1, 5), (6, 10), (11, 15), (16, 20), (21, 30), (31, 10_000))
HOARD = 8  # the STAR_HOARD reward's threshold
ROAD_IMPROVEMENT = 3  # engine improvement id of a road (tools/arena_bot.IMPROVEMENT_ROAD)


def category(kind: str, option: int) -> str:
    if kind == "Train":
        return "unit"
    if kind == "Research":
        return "tech"
    if kind == "Build":
        return "road" if int(option) == ROAD_IMPROVEMENT else "build"
    if kind == "Upgrade":
        return "upgrade"
    return "other"


class StarRecorder:
    """Sits in front of a PolicySeat: records the learner's stars at each of its decisions, passes the move through.
    Anything else (counts, unit_safety, reset, ...) goes to the seat itself, so play_game treats it the same."""

    def __init__(self, seat):
        self._seat = seat
        self.turns: List[dict] = []
        self._last = None  # (turn number, stars, category of the move picked)

    def __getattr__(self, name):
        return getattr(self._seat, name)

    def reset(self, *a, **k):
        self.turns, self._last = [], None
        return self._seat.reset(*a, **k)

    def move(self, turn, turns_ended: int) -> int:
        from pol_env.Tribes.py import polybots_env as pe
        from tools import coach_metrics as cm

        names = list(turn.names["scalar_fields"])
        stars = int(turn.scalars[names.index("stars")])
        n = int(turns_ended) + 1
        if not self.turns or self.turns[-1]["turn"] != n:  # first decision of a new own turn
            if self.turns:
                self._close(self.turns[-1], forced=self._last is not None and self._last[2] != "end")
            prev_end = self.turns[-1]["stars_end"] if self.turns else None
            levels = cm.own_cities(turn)
            self.turns.append({"turn": n, "engine_turn": int(turn.scalars[names.index("turn")]),
                               "stars_start": stars, "income": None if prev_end is None else stars - prev_end,
                               "spent": 0, **{f"spent_{c}": 0 for c in CATEGORIES}, "gained": 0,
                               "stars_end": None, "cities": len(levels), "city_levels": int(sum(levels)),
                               "decisions": 0, "forced_end": 0})
            self._last = None
        row = self.turns[-1]
        if self._last is not None:  # the change since the previous decision is the previous move's doing
            delta = stars - self._last[1]
            if delta < 0:
                row["spent"] -= delta
                row[f"spent_{self._last[2]}"] -= delta
            elif delta > 0:
                row["gained"] += delta
        index = self._seat.move(turn, turns_ended)
        kind = pe.move_kind(turn, index)
        fields = list(turn.names["move_fields"])
        option = int(turn.moves[index][fields.index("option")])
        row["decisions"] += 1
        row["stars_end"] = stars  # overwritten until the END_TURN decision
        self._last = (n, stars, "end" if kind == "EndTurn" else category(kind, option))
        return index

    def _close(self, row, forced: bool):
        row["forced_end"] = int(forced)

    def finish(self):
        if self.turns:
            self._close(self.turns[-1], forced=self._last is not None and self._last[2] != "end")
        return self.turns


def run(tag: str, rows_root: Path, eval_argv: List[str]) -> Path:
    from tools import evaluate_polybots as ev

    rows_root.mkdir(parents=True, exist_ok=True)
    out = rows_root / f"{tag}.jsonl"
    original = ev.play_game
    fh = open(out, "w")

    def play_game(game, g, learner, opponent, max_turns, **kw):
        rec = StarRecorder(learner)
        row = original(game, g, rec, opponent, max_turns, **kw)
        for t in rec.finish():
            fh.write(json.dumps({"tag": tag, "seed": g.seed, "seat": g.seat, "opponent": g.opponent,
                                 "outcome": row["outcome"], "game_learner_turns": row["learner_turns"],
                                 "game_opponent_turns": row["opponent_turns"], "max_turns": max_turns, **t},
                                sort_keys=True) + "\n")
        fh.flush()
        return row

    ev.play_game = play_game
    try:
        ev.main(eval_argv)
    finally:
        ev.play_game = original
        fh.close()
    return out


def bucket_name(lo, hi):
    return f"{lo}+" if hi >= 10_000 else f"{lo}-{hi}"


def aggregate(rows: List[dict]) -> Dict[str, dict]:
    out = {}
    for lo, hi in BUCKETS:
        sub = [r for r in rows if lo <= r["turn"] <= hi and r["stars_end"] is not None]
        if not sub:
            continue
        start = np.array([r["stars_start"] for r in sub], float)
        spent = np.array([r["spent"] for r in sub], float)
        gained = np.array([r["gained"] for r in sub], float)
        end = np.array([r["stars_end"] for r in sub], float)
        inc = [r["income"] for r in sub if r["income"] is not None]
        total = max(spent.sum(), 1.0)
        out[bucket_name(lo, hi)] = {
            "turns": len(sub), "games": len({(r["seed"], r["seat"]) for r in sub}),
            "mean_stars_start": float(start.mean()), "mean_income": float(np.mean(inc)) if inc else None,
            "mean_spent": float(spent.mean()), "mean_gained": float(gained.mean()),
            "mean_stars_end": float(end.mean()),
            # pooled: total spent over total stars on hand (start + gained during the turn)
            "share_spent": float(spent.sum() / max((start + gained).sum(), 1.0)),
            "share_end_ge_hoard": float((end >= HOARD).mean()),
            "mean_cities": float(np.mean([r["cities"] for r in sub])),
            "spent_by_category": {c: float(sum(r[f"spent_{c}"] for r in sub) / total) for c in CATEGORIES},
            "forced_end_turns": int(sum(r["forced_end"] for r in sub)),
        }
    return out


def game_lengths(rows: List[dict]) -> dict:
    games = {}
    for r in rows:
        games[(r["seed"], r["seat"])] = r
    lens = [g["game_learner_turns"] for g in games.values()]
    outcomes = [g["outcome"] for g in games.values()]
    return {"games": len(games), "mean_learner_turns": float(np.mean(lens)) if lens else None,
            "max_learner_turns": int(max(lens)) if lens else None,
            **{o: outcomes.count(o) for o in ("win", "loss", "timeout", "stopped")}}


def table(name: str, rows: List[dict]) -> str:
    agg = aggregate(rows)
    gl = game_lengths(rows)
    lines = [f"### {name}", "",
             f"{gl['games']} games: {gl['win']} won, {gl['loss']} lost, {gl['timeout']} hit the turn limit, "
             f"{gl['stopped']} stopped; mean game length {gl['mean_learner_turns']:.1f} own turns "
             f"(longest {gl['max_learner_turns']}).", "",
             "| own turns | turns seen | stars at start | income | spent | stars left at END_TURN | share spent | "
             "ends with >= 8 | cities | unit / tech / build / road / upgrade / other |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for b, s in agg.items():
        cats = " / ".join(f"{100 * s['spent_by_category'][c]:.0f}" for c in CATEGORIES)
        inc = "-" if s["mean_income"] is None else f"{s['mean_income']:.1f}"
        lines.append(f"| {b} | {s['turns']} | {s['mean_stars_start']:.1f} | {inc} | {s['mean_spent']:.1f} | "
                     f"{s['mean_stars_end']:.1f} | {100 * s['share_spent']:.0f}% | "
                     f"{100 * s['share_end_ge_hoard']:.0f}% | {s['mean_cities']:.1f} | {cats} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0], add_help=False)
    p.add_argument("--tag", default=None, help="name of the rows file (<tag>.jsonl)")
    p.add_argument("--rows-root", type=Path, default=ROWS_ROOT)
    p.add_argument("--aggregate", nargs="+", type=Path, default=None,
                   help="only aggregate these rows files (print the markdown table and write <file>.summary.json)")
    p.add_argument("-h", "--help", action="store_true")
    args, rest = p.parse_known_args(argv)
    if args.help:
        print(__doc__)
        return
    if args.aggregate:
        for path in args.aggregate:
            rows = [json.loads(line) for line in open(path)]
            summary = {"label": "polybots diagnostic (not canonical)", "by_turn_bucket": aggregate(rows),
                       "games": game_lengths(rows)}
            path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
            print(table(path.stem, rows))
        return
    if not args.tag:
        p.error("--tag is needed (or --aggregate FILE ...)")
    out = run(args.tag, args.rows_root, rest)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
