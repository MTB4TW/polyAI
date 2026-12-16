"""Parse every game of a Kenzim/polytopia-matches checkout and print summary statistics.

    python -m tools.human_games.summarize --matches PATH [--out games.jsonl] [--commands-dir DIR] [--json stats.json]

``--out`` writes one JSON line per game (no command lists), ``--commands-dir`` one ``<id>.jsonl`` of commands per
game. Both hold game data: write them outside the repository (``local/human_games/`` is git-ignored).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from .games import commands_jsonl, iter_game_dirs, parse_game


def _quantiles(xs, qs=(0.1, 0.25, 0.5, 0.75, 0.9)):
    xs = sorted(xs)
    if not xs:
        return {}
    return {f"p{int(q * 100)}": xs[min(len(xs) - 1, int(q * len(xs)))] for q in qs}


def _one(args):
    d, commands_dir = args
    g = parse_game(d)
    if commands_dir and g.ok:
        (Path(commands_dir) / f"{g.id}.jsonl").write_text(commands_jsonl(g) + "\n")
    s = g.summary()
    s["decisions_total"] = sum(g.n_decisions.values())
    return s


def summarize(rows, info=None) -> dict:
    ok = [r for r in rows if r["ok"]]
    st = {
        "games": len(rows),
        "parsed": len(ok),
        "failed_by_version": dict(sorted(Counter(r["version"] for r in rows if not r["ok"]).items())),
        "versions": dict(sorted(Counter(r["version"] for r in rows).items())),
        "sizes": dict(sorted(Counter(f'{r["width"]}x{r["height"]}' for r in ok).items())),
        "seats": dict(sorted(Counter(len(r["seats"]) for r in ok).items())),
        "human_seats": dict(sorted(Counter(sum(r["human"]) for r in ok).items())),
        "modes": dict(Counter(r["base_game_mode"] for r in ok)),
        "map_presets": dict(sorted(Counter(r["map_preset"] for r in ok).items())),
        "status": dict(Counter(r["status"] for r in ok)),
        "win_reason": dict(Counter(r["win_reason"] for r in ok)),
        "turns": _quantiles([r["turns"] for r in ok]),
        "decisions_per_game": _quantiles([r["decisions_total"] for r in ok]),
        "decisions_total": sum(r["decisions_total"] for r in ok),
        "tribes_played": dict(Counter(t for r in ok for t in r["tribes"]).most_common()),
        "tribe_wins": dict(Counter(r["winner_tribe"] for r in ok if r["winner_tribe"]).most_common()),
    }
    by_seat_order = Counter()
    for r in ok:
        if r["winner"] is not None and len(r["seats"]) == 2:
            by_seat_order["first" if r["winner"] == r["seats"][0] else "second"] += 1
    st["1v1_winner_seat"] = dict(by_seat_order)
    ours = [r for r in ok if len(r["seats"]) == 2 and r["width"] == 11 and r["height"] == 11]
    st["1v1_11x11"] = {
        "games": len(ours),
        "all_human": sum(1 for r in ours if all(r["human"])),
        "decided": sum(1 for r in ours if r["winner"] is not None),
        "win_reason": dict(Counter(r["win_reason"] for r in ours)),
        "map_presets": dict(sorted(Counter(r["map_preset"] for r in ours).items())),
        "versions": dict(sorted(Counter(r["version"] for r in ours).items())),
        "v124": sum(1 for r in ours if r["version"] == 124),
        "turns": _quantiles([r["turns"] for r in ours]),
        "decisions_total": sum(r["decisions_total"] for r in ours),
        "tribes": dict(Counter(t for r in ours for t in r["tribes"]).most_common()),
    }
    if info:
        mism = Counter()
        for r in ok:
            i = info.get(r["id"])
            if not i:
                mism["not_in_game_info"] += 1
                continue
            if i.get("size") and int(i["size"]) != r["width"]:
                mism["size"] += 1
            if i.get("turns") and int(i["turns"]) != r["turns"]:
                mism["turns"] += 1
            if i.get("teams") and int(i["teams"]) != len(r["seats"]):
                mism["teams"] += 1
        st["game_info_mismatches"] = dict(mism)
    return st


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matches", required=True, type=Path, help="checkout of Kenzim/polytopia-matches")
    ap.add_argument("--out", type=Path, help="per-game JSON lines (no commands)")
    ap.add_argument("--commands-dir", type=Path, help="write <id>.jsonl command lists here")
    ap.add_argument("--json", type=Path, help="write the statistics here")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    dirs = iter_game_dirs(a.matches / "games")
    if a.limit:
        dirs = dirs[: a.limit]
    if a.commands_dir:
        a.commands_dir.mkdir(parents=True, exist_ok=True)
    with Pool(a.workers) as pool:
        rows = pool.map(_one, [(d, a.commands_dir) for d in dirs], chunksize=32)
    info = {}
    tsv = a.matches / "lists" / "game_info.tsv"
    if tsv.exists():
        with tsv.open() as f:
            info = {r["game_id"]: r for r in csv.DictReader(f, delimiter="\t")}
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    st = summarize(rows, info)
    text = json.dumps(st, indent=2)
    if a.json:
        a.json.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
