#!/usr/bin/env python
"""Public, readable pages of the real-game bot's finished games (docs/bot-games/), built from its log.

    python tools/bot_game_pages.py [--log ~/.local/state/polyai-bot/games.jsonl] [--out docs/bot-games]

Reads only the bot's games.jsonl (tools/real_game_bot.py), never the saved game states. For each FINISHED game it
writes a markdown page with the result, the model that played, and per turn the bot's own moves, score, stars and
cities, plus a score chart; and an index (README.md) with the record by model and an Elo chart.

Privacy: opponents are "Opponent A", "B", ... in the order they first appear in the log. No username, user id or
other game-list data is written except tribes, scores, ratings and results, and any opponent name that appears inside
a move label or reason is replaced by its letter. Games still being played are left out, so nothing a live game's fog
hides is published. The log has the bot's moves only: the opponent's moves are not in it.

Which model played: each log event has a "model" field (real_game_bot from Dec 4 2026); older events take the model
of the latest "bot_started" event at or before them. Dry-run events and starts are ignored. These are live online
games, not an evaluation: no number here is a canonical result.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

BOT_NAME = "polyAI#7317"
NO_MOVES = "no bot moves logged"
US, THEM = "#2f6fdb", "#d4542f"
MODEL_COLORS = ["#2f6fdb", "#7a4fd0", "#0f8a8a", "#c26a00", "#b0407a"]
GRAY = "#8a8d93"


def load_events(path: Path) -> List[dict]:
    rows = []
    with open(path) as fh:
        for line in fh:
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return rows


def model_timeline(events: List[dict]):
    starts = sorted((e["time"], e["model"]) for e in events if e.get("event") == "bot_started" and e.get("model")
                    and e.get("time") and not e.get("dry_run"))

    def at(when: Optional[str]) -> Optional[str]:
        found = None
        for start, model in starts:
            if when and start <= when:
                found = model
            else:
                break
        return found
    return at


def letter(i: int) -> str:
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def collect(events: List[dict]) -> Dict[str, dict]:
    model_at = model_timeline(events)
    games: Dict[str, dict] = {}
    opp_letter: Dict[str, str] = {}
    secrets = set()  # every opponent name or id seen: masked out of any text we publish

    def opponent_label(name) -> Optional[str]:
        if not name or name in ("?", BOT_NAME):
            return None
        secrets.add(str(name))
        if name not in opp_letter:
            opp_letter[name] = "Opponent " + letter(len(opp_letter))
        return opp_letter[name]

    for ev in events:
        gid = ev.get("game")
        if not gid:
            continue
        g = games.setdefault(gid, {"id": gid, "first": ev.get("time"), "last": ev.get("time"), "models": [],
                                   "turns": {}, "facts": {}})
        g["last"] = ev.get("time") or g["last"]
        kind = ev.get("event")
        model = ev.get("model") or model_at(ev.get("time"))
        if kind in ("move", "turn_done") and not ev.get("dry_run") and model and model not in g["models"]:
            g["models"].append(model)
        if kind == "game_found":
            g["opponent"] = opponent_label(ev.get("opponent")) or g.get("opponent")
            for k in ("opponent_tribe", "our_tribe", "seat"):
                g[k] = ev.get(k) if ev.get(k) is not None else g.get(k)
        elif kind == "move" and not ev.get("dry_run"):
            t = g["turns"].setdefault(int(ev.get("turn") or 0), {"moves": [], "stats": None})
            if ev.get("kind") != "EndTurn":
                t["moves"].append(str(ev.get("label") or ev.get("kind") or "?"))
        elif kind == "turn_done" and not ev.get("dry_run"):
            g["turns"].setdefault(int(ev.get("turn") or 0), {"moves": [], "stats": None})["stats"] = ev
        elif kind == "game_over":
            g["result"], g["reason"] = ev.get("result"), ev.get("reason")
        elif kind == "game_summary":
            f = ev.get("facts") or {}
            if f:
                g["facts"] = f
                g["opponent"] = g.get("opponent") or opponent_label(f.get("opponent"))
                if f.get("opponent_id"):
                    secrets.add(str(f["opponent_id"]))
    for g in games.values():
        f = g["facts"]
        for k in ("opponent_tribe", "our_tribe"):
            if g.get(k) in (None, "?") and f.get(k):
                g[k] = f[k]
        if g.get("result") in (None, "unknown") and f.get("result") in ("win", "loss"):
            g["result"], g["reason"] = f["result"], g.get("reason") or "from the game list"
        g["model"] = " → ".join(g["models"]) or NO_MOVES
    masks = sorted((s for s in secrets if len(s) >= 3), key=len, reverse=True)
    names = {s: opp_letter.get(s, "the opponent") for s in masks}

    def clean(text) -> str:
        text = str(text)
        for s in masks:
            text = text.replace(s, names[s])
        return text
    for g in games.values():
        g["reason"] = clean(g.get("reason") or "")
        for t in g["turns"].values():
            t["moves"] = [clean(m) for m in t["moves"]]
    return games


def finished(games: Dict[str, dict]) -> List[dict]:
    return sorted((g for g in games.values() if g.get("result") in ("win", "loss")),
                  key=lambda g: g.get("last") or "", reverse=True)


def svg_lines(series: Dict[str, tuple], xlabel: str, ylabel: str, zero: bool = True, w=640, h=220) -> str:
    """A standalone SVG line chart (transparent, readable on light and dark GitHub themes)."""
    pts = [p for _, (_, xy) in series.items() for p in xy if p is not None and p[1] is not None]
    if not pts:
        return ""
    x0, x1 = min(p[0] for p in pts), max(p[0] for p in pts)
    x1 = x1 if x1 > x0 else x0 + 1
    lo, hi = min(p[1] for p in pts), max(p[1] for p in pts)
    if zero:
        y0, y1 = min(0, lo), hi or 1
    else:
        pad = max(10, (hi - lo) * 0.15)
        y0, y1 = int(lo - pad), int(hi + pad)
    L, R, T, B = 56, 12, 28, 30
    X = lambda x: L + (x - x0) / (x1 - x0) * (w - L - R)  # noqa: E731
    Y = lambda y: h - B - (y - y0) / ((y1 - y0) or 1) * (h - T - B)  # noqa: E731
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
           f'font-family="system-ui,-apple-system,sans-serif" font-size="11">',
           f'<line x1="{L}" y1="{h-B}" x2="{w-R}" y2="{h-B}" stroke="{GRAY}" stroke-opacity="0.5"/>',
           f'<text x="{L-6}" y="{T+4}" fill="{GRAY}" text-anchor="end">{y1:g}</text>',
           f'<text x="{L-6}" y="{h-B}" fill="{GRAY}" text-anchor="end">{y0:g}</text>',
           f'<text x="{L}" y="{h-10}" fill="{GRAY}">{html.escape(xlabel)} {x0}</text>',
           f'<text x="{w-R}" y="{h-10}" fill="{GRAY}" text-anchor="end">{html.escape(xlabel)} {x1}</text>',
           f'<text x="{L}" y="14" fill="{GRAY}">{html.escape(ylabel)}</text>']
    lx = L + 120
    for name, (color, xy) in series.items():
        runs, run = [], []
        for p in list(xy) + [None]:
            if p is None:
                if run:
                    runs.append(run)
                run = []
            elif p[1] is not None:
                run.append(p)
        for run in runs:
            out.append(f'<polyline points="{" ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in run)}" fill="none" '
                       f'stroke="{color}" stroke-width="2"/>')
            out += [f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="2.5" fill="{color}"/>' for x, y in run]
        if runs:
            out.append(f'<rect x="{lx}" y="5" width="10" height="10" rx="2" fill="{color}"/>'
                       f'<text x="{lx+14}" y="14" fill="{GRAY}">{html.escape(name)}</text>')
            lx += 24 + 6.5 * len(name)
    out.append("</svg>\n")
    return "".join(out)


def page_name(g: dict) -> str:
    return f"{(g.get('first') or '0000-00-00')[:10]}-{g['id'][:8]}"


def fmt_time(t: Optional[str]) -> str:
    return (t or "?").replace("T", " ")[:16]


def elo_text(f: dict) -> str:
    if f.get("rating_after") is None:
        return "-"
    ch = f.get("rating_change")
    return f"{f['rating_after']} ({ch:+d})" if isinstance(ch, int) else str(f["rating_after"])


def write_game(g: dict, out: Path) -> None:
    f = g["facts"]
    name = page_name(g)
    t_rows = sorted(g["turns"].items())
    scored = [(k, t["stats"]) for k, t in t_rows if t["stats"]]
    chart = svg_lines({"bot score": (US, [(k, s.get("score")) for k, s in scored]),
                       "opponent score": (THEM, [(k, s.get("opponent_score")) for k, s in scored])},
                      "turn", "score by turn")
    if chart:
        (out / "charts" / f"{name}.svg").write_text(chart)
    last = scored[-1][1] if scored else {}
    lines = [f"# {g.get('our_tribe', '?')} vs {g.get('opponent') or 'opponent'} ({g.get('opponent_tribe', '?')}): "
             f"{'win' if g['result'] == 'win' else 'loss'}", "",
             f"[All games](README.md) · game `{g['id'][:8]}` · live online game (not an evaluation)", "",
             "| | |", "|---|---|",
             f"| Result | **{g['result']}**: {g.get('reason') or '-'} |",
             f"| Model | {g['model']} |",
             f"| Bot | {g.get('our_tribe', '?')}, seat {g.get('seat', '?')} |",
             f"| Opponent | {g.get('opponent') or '?'} ({g.get('opponent_tribe', '?')}), Elo "
             f"{f.get('opponent_rating_before') or f.get('opponent_rating') or '?'} before the game |",
             f"| Bot Elo after | {elo_text(f)} |",
             f"| Final score | {f.get('our_score', last.get('score', '-'))} vs "
             f"{f.get('their_score', last.get('opponent_score', '-'))} |",
             f"| Turns the bot played | {len(t_rows)} |",
             f"| Played | {fmt_time(g.get('first'))} to {fmt_time(g.get('last'))} (Pacific time) |", ""]
    if chart:
        lines += [f"![Score by turn](charts/{name}.svg)", ""]
    lines += ["## The bot's moves", "",
              "The opponent's moves are not in the bot's log. Coordinates are (x, y) on the 11x11 map.", ""]
    for k, t in t_rows:
        s = t["stats"] or {}
        their = s.get("opponent_score")
        bits = [f"score {s['score']} vs {their if their is not None else '? (not yet met)'}"
                if s.get("score") is not None else None,
                f"{s['stars']}★" if s.get("stars") is not None else None,
                f"{s['cities']} {'city' if s.get('cities') == 1 else 'cities'}" if s.get("cities") is not None else None,
                f"{s['seconds']:g} s thinking" if s.get("seconds") is not None else None]
        bits = [b for b in bits if b]
        lines.append(f"### Turn {k}" + (f" · {' · '.join(bits)}" if bits else ""))
        lines.append("")
        lines += [f"- {m}" for m in t["moves"]] or ["- (ended the turn)"]
        lines.append("")
    (out / f"{name}.md").write_text("\n".join(lines))


def write_index(games: Dict[str, dict], out: Path) -> None:
    done = finished(games)
    order = []
    for g in sorted(done, key=lambda g: g.get("first") or ""):
        for m in g["models"]:
            if m not in order:
                order.append(m)
    color = {m: MODEL_COLORS[min(i, len(MODEL_COLORS) - 1)] for i, m in enumerate(order)}
    rated = sorted((g for g in done if g["facts"].get("rating_after") is not None),
                   key=lambda g: g["facts"].get("date_ended") or "")
    series: Dict[str, tuple] = {}
    if rated:
        f0 = rated[0]["facts"]
        prev = (0, f0["rating_after"] - (f0.get("rating_change") or 0))
        for i, g in enumerate(rated):
            m = (g["models"] or [NO_MOVES])[-1]
            pts = series.setdefault(m, (color.get(m, GRAY), []))[1]
            if not pts or pts[-1] != prev:
                if pts:
                    pts.append(None)
                pts.append(prev)
            prev = (i + 1, g["facts"]["rating_after"])
            pts.append(prev)
    elo = svg_lines(series, "rated game", "bot multiplayer Elo, by model", zero=False, w=720)
    if elo:
        (out / "charts" / "elo.svg").write_text(elo)
    rows = []
    for m in sorted({g["model"] for g in done}, key=lambda m: min(g["first"] or "" for g in done if g["model"] == m)):
        gs = [g for g in done if g["model"] == m]
        w = sum(g["result"] == "win" for g in gs)
        ch = [g["facts"]["rating_change"] for g in gs if isinstance(g["facts"].get("rating_change"), int)]
        rows.append(f"| {m} | {len(gs)} | {w} | {len(gs) - w} | {100 * w / len(gs):.0f}% | "
                    f"{(f'{sum(ch):+d}' if ch else '-')} |")
    w_all = sum(g["result"] == "win" for g in done)
    lines = ["# PolyAI bot: finished online games", "",
             f"Games the bot `{BOT_NAME}` played online in *The Battle of Polytopia* (11x11 Drylands, Oumaji), "
             "built by `tools/bot_game_pages.py` from the bot's log. Live games, not an evaluation. Opponents are "
             "shown as letters, and games appear only after they end.", "",
             f"**{len(done)} finished games: {w_all} wins, {len(done) - w_all} losses.**", "",
             "## Record by model", "", "| Model | Games | Wins | Losses | Win rate | Elo change |",
             "|---|---|---|---|---|---|", *rows, ""]
    if elo:
        lines += ["![Bot Elo by model](charts/elo.svg)", ""]
    lines += ["## Games (newest first)", "",
              "| Ended (Pacific) | Result | Opponent | Their tribe | Their Elo | Model | Bot Elo after | Turns |",
              "|---|---|---|---|---|---|---|---|"]
    for g in done:
        f = g["facts"]
        res = f"[{g['result']}]({page_name(g)}.md)" if g["turns"] else g["result"]
        lines.append(f"| {fmt_time(g.get('last'))} | {res} | {g.get('opponent') or '?'} | {g.get('opponent_tribe', '?')} | "
                     f"{f.get('opponent_rating_before') or f.get('opponent_rating') or '?'} | {g['model']} | "
                     f"{elo_text(f)} | {len(g['turns']) or '-'} |")
    lines += ["", f"\"{NO_MOVES}\": the game ended before the bot's log started, or the log has no move of the bot "
              "in it; those games have no page.", ""]
    (out / "README.md").write_text("\n".join(lines))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--log", type=Path, default=Path("~/.local/state/polyai-bot/games.jsonl").expanduser())
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "docs/bot-games")
    args = p.parse_args(argv)
    games = collect(load_events(args.log))
    (args.out / "charts").mkdir(parents=True, exist_ok=True)
    keep = set()
    for g in finished(games):
        if g["turns"]:
            write_game(g, args.out)
            keep |= {f"{page_name(g)}.md", f"charts/{page_name(g)}.svg"}
    write_index(games, args.out)
    keep |= {"README.md", "charts/elo.svg"}
    for path in list(args.out.glob("*.md")) + list((args.out / "charts").glob("*.svg")):  # pages of games now gone
        if str(path.relative_to(args.out)) not in keep:
            path.unlink()
    n = sum(1 for g in finished(games) if g["turns"])
    print(f"{len(finished(games))} finished games, {n} pages -> {args.out}")


if __name__ == "__main__":
    main()
