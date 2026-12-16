"""How many human decisions our combat policy's action space could express, and checks of the game's id tables.

    python -m tools.human_games.combat_coverage --matches PATH [--json out.json] [--all-sizes]

A decision counts as expressible when the arena adapter's mapping (``tools/arena_bot.py`` on ``feat/arena-adapter``,
``docs/arena.md`` "How a turn is translated") has an action for it: EndTurn, Move, Attack, Capture, Recover, Promote,
ExamineRuins, CityReward, Train of a unit our engine has, Research of a tech our engine has, and the 2-star
harvests (hunting, fishing, fruit). Everything else (other buildings, Disband, Upgrade, Disembark, diplomacy, tribe
abilities) is not.

The ids below are the game's own for versions 120 to 124 (rules data ``v28`` of Kenzim/polytopia-sim). The script
checks them against the games themselves: each tribe's starting tech and starting unit, and the resource under each
harvest. The results are in ``docs/human-games-dataset.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

from .binfmt import NATURE, read_blob
from .games import NON_DECISIONS, iter_game_dirs, parse_blobs

UNITS = {1: "scout", 2: "warrior", 3: "rider", 4: "knight", 5: "defender", 8: "catapult", 9: "archer",
         10: "mindbender", 11: "swordsman", 12: "giant", 37: "dagger", 38: "cloak"}
RESOURCES = {1: "game", 2: "crop", 3: "fish", 4: "whale", 5: "metal", 6: "fruit"}
TECHS = {0: "basic", 1: "riding", 2: "freespirit", 3: "chivalry", 4: "roads", 5: "trade", 6: "organization",
         7: "shields", 8: "farming", 9: "construction", 10: "fishing", 12: "aquatism", 13: "sailing",
         14: "navigation", 15: "hunting", 16: "forestry", 17: "mathematics", 18: "archery", 19: "spiritualism",
         20: "climbing", 21: "meditation", 22: "philosophy", 23: "mining", 24: "smithery", 25: "freediving",
         26: "spearing", 38: "diplomacy"}
IMPROVEMENTS = {5: "farm", 6: "windmill", 7: "fishing", 8: "port", 9: "hunting", 10: "clearforest",
                11: "burnforest", 12: "lumberhut", 13: "sawmill", 14: "growforest", 15: "harvestfruit", 17: "temple",
                21: "mine", 22: "forge", 3: "road", 48: "bridge", 50: "market"}

# What our Tribes combat engine has (docs/arena.md).
OUR_TRIBES = {"aimo", "bardur", "hoodrick", "imperius", "kickoo", "luxidoor", "oumaji", "quetzali", "vengir", "xinxi",
              "yadakk", "zebasi"}
OUR_TRAINABLE = {2, 3, 4, 5, 8, 9, 10, 11, 38}
OUR_TECHS = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 38}
HARVESTS = {9: 1, 7: 3, 15: 6}  # improvement -> the resource it is built on (hunting game, fishing fish, fruit)
ALWAYS = {"EndTurn", "Move", "Attack", "Capture", "Recover", "Promote", "ExamineRuins", "CityReward"}
TRAINING_HORIZON = 20  # our combat episodes stop at turn 20


def expressible(c) -> bool:
    if c.name in ALWAYS:
        return True
    if c.name == "Train":
        return c.n in OUR_TRAINABLE
    if c.name == "Research":
        return c.n in OUR_TECHS
    if c.name == "Build":
        return c.n in HARVESTS
    return False


def label(c) -> str:
    if c.name == "Train":
        return f"Train {UNITS.get(c.n, c.n)}"
    if c.name == "Research":
        return f"Research {TECHS.get(c.n, c.n)}"
    if c.name == "Build":
        return f"Build {IMPROVEMENTS.get(c.n, c.n)}"
    return c.name


def _one(d: Path):
    init, cur = (d / "init.bin").read_bytes(), (d / "cur.bin").read_bytes()
    g = parse_blobs(d.name, init, cur)
    out = {"id": g.id, "ok": g.ok, "version": g.version, "size": g.width, "seats": len(g.seats),
           "map": g.map_preset, "tribes": g.tribes, "kinds": Counter(), "bad": Counter(), "n": 0, "ok_n": 0,
           "ok_h20": 0, "start_unit": [], "start_tech": [], "harvest_on": Counter()}
    if not g.ok:
        return out
    s0 = read_blob(init, with_commands=False).state
    s1 = read_blob(cur, with_commands=True).state
    tribe = dict(zip(g.seats, g.tribes))
    for u in s0.units:
        if u.owner in tribe:
            out["start_unit"].append((tribe[u.owner], u.type_idx))
    for p in s1.players:  # every tribe's starting techs are in its final tech list
        if p.id in tribe:
            out["start_tech"].append((tribe[p.id], sorted(set(p.tech))))
    xy_index = {}
    for i in range(s0.width * s0.height):
        xy_index[(i % s0.width, i // s0.width)] = i
    human = {p for p, h in zip(g.seats, g.human) if h}
    for c in g.commands:
        if c.player == NATURE or c.player not in human or c.kind in NON_DECISIONS:
            continue
        out["n"] += 1
        out["kinds"][label(c)] += 1
        if c.name == "Build" and c.n in HARVESTS:
            i = xy_index.get(tuple(c.a))
            out["harvest_on"][(IMPROVEMENTS[c.n], s0.tile_resource[i] if i is not None else -1)] += 1
        if expressible(c):
            out["ok_n"] += 1
            if c.turn <= TRAINING_HORIZON:
                out["ok_h20"] += 1
        else:
            out["bad"][label(c)] += 1
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matches", required=True, type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--all-sizes", action="store_true", help="every 1v1 game, not only 11x11")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    with Pool(a.workers) as pool:
        rows = pool.map(_one, iter_game_dirs(a.matches / "games"), chunksize=32)
    ok = [r for r in rows if r["ok"] and r["seats"] == 2 and (a.all_sizes or r["size"] == 11)]

    def tally(rs):
        return {"games": len(rs), "decisions": sum(r["n"] for r in rs),
                "expressible": sum(r["ok_n"] for r in rs), "expressible_turn_le_20": sum(r["ok_h20"] for r in rs)}

    ours = [r for r in ok if set(r["tribes"]) <= OUR_TRIBES]
    funnel = {
        "1v1 (size filter applied)": tally(ok),
        "+ both tribes in our engine": tally(ours),
        "+ version 124 (polybots-engine)": tally([r for r in ours if r["version"] == 124]),
        "+ versions 121-124 (polytopia-sim loader)": tally([r for r in ours if 121 <= r["version"] <= 124]),
        "+ dryland only (our training maps), 121-124": tally([r for r in ours if r["map"] == 1
                                                              and 121 <= r["version"] <= 124]),
    }
    kinds, bad, harvest = Counter(), Counter(), Counter()
    for r in ok:
        kinds.update(r["kinds"])
        bad.update(r["bad"])
        harvest.update(r["harvest_on"])
    unit_by_tribe, tech_by_tribe, games_by_tribe = defaultdict(Counter), defaultdict(Counter), Counter()
    for r in rows:
        if r["ok"] and r["version"] >= 120:
            for t, u in r["start_unit"]:
                unit_by_tribe[t][UNITS.get(u, u)] += 1
            for t, techs in r["start_tech"]:
                games_by_tribe[t] += 1
                tech_by_tribe[t].update(techs)
    always = {t: sorted(str(TECHS.get(x, x)) for x, n in c.items() if n == games_by_tribe[t])
              for t, c in tech_by_tribe.items()}
    st = {
        "funnel": funnel,
        "map_presets": dict(sorted(Counter(r["map"] for r in ok).items())),
        "decision_kinds": dict(kinds.most_common()),
        "not_expressible": dict(bad.most_common()),
        "harvest_resource": {f"{k[0]} on resource {k[1]}": v for k, v in harvest.most_common()},
        "starting_units_v120plus": {t: dict(c.most_common(3)) for t, c in sorted(unit_by_tribe.items())},
        "techs_every_player_of_tribe_has_v120plus": dict(sorted(always.items())),
    }
    text = json.dumps(st, indent=2)
    if a.json:
        a.json.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
