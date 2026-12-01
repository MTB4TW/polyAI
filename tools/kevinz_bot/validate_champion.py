#!/usr/bin/env python3
"""Validate the champion's port onto polybots-engine (tools/kevinz_bot/champion.py) on positions of their own engine.

Positions come from games on their engine (tools/kevinz_bot/engine.py, rules 123), played by the ported champion
itself (sampled, both seats, with some random moves for variety). At every decision of the player to move:

1. **Observation.** Their engine's own fog-of-war view (`observe`, the truth) is compared field by field with the
   view `champion.build_view` builds from an engine_fast-format turn. That turn is emulated from their full state
   following polybots-engine's view rules (src/view.rs): what engine_fast does not show is left out (non-city
   structure levels, a resource under an improvement, the city fields it has no plane for), so `build_view` must
   rebuild it as it does on engine_fast. Each seat's `Memory` sees only that seat's own moves and views.
2. **Features.** `champion.encode` of both views (board 138 channels, global 397), and `encode` of their view against
   their JAX encoder (`--server`, through the policy server's label op: the log-probabilities agree only if the
   features and the network do).
3. **Action catalog.** Their legal mask is turned into engine_fast-format move rows (polybots-engine's conventions:
   Train names the city as target, Capture and the unit actions name only the source, harvests, forest actions and
   starfish are Builds of the game's improvements, ...). `champion.catalog` of those rows must give back exactly
   their legal entries, each from one row.
4. **Network.** With `--server`, the log-probability of every legal entry from the numpy network (on features of
   their view) against their JAX network (their server's label op), and whether the argmax move is the same.
5. **Decisions.** Whether the champion's argmax move from the emulated engine_fast view equals its argmax move from
   their own view: the end-to-end measure of what the remaining differences cost.

Writes a JSON report. Example:
    KEVINZ_BOT_SRC=~/repos/kevinz-bot/src python tools/kevinz_bot/validate_champion.py --games 20 --server \\
        --out outputs/kevinz_champion_port/validation_11.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.kevinz_bot import champion as ch  # noqa: E402
from tools.kevinz_bot import engine as ke  # noqa: E402

# engine_fast's names (polybots-engine batch/src/lib.rs); copied so that this script runs without engine_fast
EF_TILE_PLANES = ["explored", "terrain", "climate", "resource", "improvement", "improvement_level", "owner",
                  "capital_of", "ruling_city", "road", "route", "effects", "ruin_hint", "unit_kind", "unit_owner",
                  "unit_health", "unit_veteran", "unit_effects", "unit_passenger", "unit_moved", "unit_attacked",
                  "unit_kills", "unit_home", "city_population", "city_connected", "city_progress", "city_wall",
                  "city_parks", "city_super_units"]
EF_KINDS = {"Attack": 2, "Boost": 25, "BreakIce": 18, "BreakPeace": 29, "Build": 1, "Capture": 7, "CityReward": 11,
            "ClearTileEffect": 39, "Decompose": 26, "Destroy": 9, "Disband": 10, "Disembark": 36, "EndMatch": 22,
            "EndTurn": 15, "EstablishEmbassy": 30, "ExamineRuins": 14, "Explode": 24, "FreezeArea": 17,
            "HealOthers": 4, "Move": 6, "PeaceRequestResponse": 28, "PeaceTreaty": 27, "Promote": 13,
            "Recover": 3, "Research": 8, "Resign": 35, "Swarm": 38, "Train": 5, "Upgrade": 16}
EF_NAMES = {"tile_planes": EF_TILE_PLANES, "scalar_fields": ["viewer", "turn", "stars"],
            "player_fields": ["seat", "tribe", "relation", "score"],
            "move_fields": ["kind", "source", "target", "option", "opponent", "price"], "kinds": EF_KINDS,
            "preview_fields": ["present", "damage_dealt", "damage_taken", "flags"]}
# the fields of their view that the champion's features read (observation version 1)
V1_FIELDS = ["capital", "detect", "embassies_received", "embassies_sent", "explored", "known_players", "own_built",
             "own_city_connected", "own_city_level", "own_city_population", "own_city_production",
             "own_city_progress", "own_city_rewards", "own_city_riot", "own_monuments", "own_unit_attacked",
             "own_unit_boosted", "own_unit_frozen", "own_unit_home", "own_unit_invisible", "own_unit_kills",
             "own_unit_moved", "own_unit_passenger", "own_unit_poison", "owner", "peace", "peace_offers", "player",
             "resource", "road", "stars", "structure", "structure_level", "tech", "terrain", "turn", "unit_health",
             "unit_owner", "unit_type", "unit_veteran"]


def emulated_turn(b: ke.Batch, viewer: int, with_moves: bool = True) -> SimpleNamespace:
    """The engine_fast turn polybots-engine would give `viewer` in their game's state (src/view.rs's rules)."""
    ex = {k: np.asarray(v)[0] for k, v in b.export_state().items()}
    n, size = b.n, b.size
    p = viewer - 1
    vis = ex["tiles.explored"][p].astype(bool) if ex["tiles.explored"].ndim == 2 else ex["tiles.explored"].astype(bool)
    planes = {name: np.full(n, -1, dtype=np.int32) for name in EF_TILE_PLANES}
    planes["explored"] = vis.astype(np.int32)
    planes["ruin_hint"][:] = 0
    st, owner = ex["tiles.structure"], ex["tiles.owner"]
    peace = np.asarray(ex["players.peace"]).astype(bool)
    for t in np.flatnonzero(vis):
        planes["terrain"][t] = ex["tiles.terrain"][t]
        r = int(ex["tiles.resource"][t])
        planes["resource"][t] = 0 if st[t] > 0 else r  # shown only on a tile without an improvement
        planes["improvement"][t] = st[t]
        city = int(st[t]) == ch.CITY
        planes["improvement_level"][t] = (int(ex["cities.level"][t]) if ex["cities.owner"][t] > 0 else 1) if city else 0
        planes["owner"][t] = owner[t]
        planes["capital_of"][t] = ex["tiles.capital"][t]
        planes["ruling_city"][t] = ex["tiles.city"][t]
        planes["road"][t] = int(ex["tiles.road"][t])
        for name in ("city_wall", "city_parks", "city_super_units", "city_population", "city_connected",
                     "city_progress"):
            planes[name][t] = -1
        if city:
            rw = ex["cities.rewards"].reshape(n, 9)[t]
            planes["city_wall"][t] = int(rw[1] > 0)
            planes["city_parks"][t], planes["city_super_units"][t] = rw[2], rw[6]
            if owner[t] == viewer:
                planes["city_population"][t] = ex["cities.population"][t]
                planes["city_progress"][t] = ex["cities.progress"][t]
                planes["city_connected"][t] = int(ex["cities.connected"][t])
        planes["unit_kind"][t] = planes["unit_owner"][t] = 0
        uo = int(ex["units.owner"][t])
        if uo == 0:
            continue
        if uo != viewer and ex["units.invisible"][t] and not peace[p][uo - 1]:
            continue
        planes["unit_kind"][t] = ex["units.kind"][t]
        planes["unit_owner"][t] = uo
        planes["unit_health"][t] = int(math.ceil(float(ex["units.health"][t]) - 1e-6))
        planes["unit_veteran"][t] = int(ex["units.veteran"][t])
        planes["unit_kills"][t] = ex["units.kills"][t]
        if uo == viewer:
            fx = 0
            for name, bit in (("frozen", 0), ("poison", 1), ("boosted", 2), ("invisible", 3)):
                fx |= int(bool(ex[f"units.{name}"][t])) << bit
            planes["unit_effects"][t] = fx
            planes["unit_passenger"][t] = ex["units.passenger"][t]
            planes["unit_moved"][t] = int(ex["units.moved"][t])
            planes["unit_attacked"][t] = int(ex["units.attacked"][t])
            planes["unit_home"][t] = int(ex["units.home"][t]) - 1
    tiles = np.stack([planes[name] for name in EF_TILE_PLANES]).astype(np.int16)
    scalars = np.array([viewer, int(ex["turn"]), int(ex["players.stars"][p])], dtype=np.int32)
    players = np.full((4, 4), -1, dtype=np.int64)
    players[0] = [viewer, 4, 0, int(ex["players.score"][p])]
    other = 3 - viewer
    if ex["players.known"][p][other - 1]:
        rel = 1 if peace[p][other - 1] else (3 if ex["players.truce_breaker"][p][other - 1] else 0)
        players[1] = [other, 4, rel, int(ex["players.score"][other - 1])]
    have = np.flatnonzero(ex["players.tech"][p])
    tech = np.full(64, -1, dtype=np.int16)
    tech[:len(have)] = have
    moves, triples = (emulated_moves(b, ex) if with_moves else (np.zeros((0, 6), np.int32), []))
    return SimpleNamespace(size=size, tiles=tiles, scalars=scalars, players=players, tech=tech, moves=moves,
                           names=EF_NAMES, triples=triples, seat=viewer)


def emulated_progression(b: ke.Batch, viewer: int) -> np.ndarray:
    """engine_fast's progression row for `viewer` from their state: monuments built, tasks completed (one per monument
    earned: task k unlocks monument k), embassies (theirs, ours) by seat."""
    ex = {k: np.asarray(v)[0] for k, v in b.export_state().items()}
    p = viewer - 1
    row = np.full(sum(c * w for _, c, w in ch.PROGRESSION_LAYOUT), -1, dtype=np.int32)
    parts = {name: np.full((c, w), -1, dtype=np.int32) for name, c, w in ch.PROGRESSION_LAYOUT}
    done = [k for k in ch.MONUMENTS if ex["players.built"][p][k]]
    parts["monuments"][:len(done), 0] = done
    earned = [k - 22 for k in ch.MONUMENTS if ex["players.monuments"][p][k]]
    for i, k in enumerate(earned[:10]):
        parts["tasks"][i] = [k, 1, -1]
    for k in range(2):
        parts["embassy"][k] = [int(ex["players.embassy"][k][p]), int(ex["players.embassy"][p][k])]
    at = 0
    for name, c, w in ch.PROGRESSION_LAYOUT:
        row[at:at + c * w] = parts[name].reshape(-1)
        at += c * w
    return row


def emulated_city_work(b: ke.Batch, viewer: int) -> np.ndarray:
    """engine_fast's city_work for `viewer`'s own cities from their state: production + 1 in its own capital (checked
    on engine_fast games: city_work = level + parks + workshops + capital)."""
    ex = {k: np.asarray(v)[0] for k, v in b.export_state().items()}
    own = (ex["tiles.structure"] == ch.CITY) & (ex["cities.owner"] == viewer)
    return np.where(own, ex["cities.production"] + (ex["tiles.capital"] == viewer), -1).astype(np.int32)


def emulated_moves(b: ke.Batch, ex: dict):
    """Their legal mask as engine_fast-format move rows (polybots-engine's conventions), and the triple of each."""
    K = EF_KINDS
    rows, triples = [], []
    flat = np.asarray(b.batch.legal_masks())[0].astype(bool)
    shapes = ch.catalog_shapes(b.size)
    offsets = np.cumsum([0] + [r * c for r, c in shapes])
    res, st = ex["tiles.resource"], ex["tiles.structure"]
    harvest = {1: 9, 3: 7, 6: 15}
    forest = {0: 11, 1: 10, 2: 14}
    for f, (r, c) in enumerate(shapes):
        block = flat[offsets[f]:offsets[f + 1]].reshape(r, c)
        for a, t in zip(*np.nonzero(block)):
            a, t = int(a), int(t)
            row = None
            if f == ch.MOVE:
                row = [K["Move"], a, t, -1, -1, -1]
            elif f == ch.ATTACK:
                row = [K["Attack"], a, t, -1, -1, -1]
            elif f == ch.SUMMON:
                upgrade = int(ex["units.kind"][a]) == 43 and t in (41, 42, 44)
                row = [K["Upgrade"], a, -1, t, -1, 0] if upgrade else [K["Train"], -1, a, t, -1, 0]
            elif f == ch.BUILD:
                row = [K["Build"], -1, a, t, -1, 0]
            elif f == ch.RESEARCH:
                row = [K["Research"], -1, -1, t, -1, 0]
            elif f == ch.HARVEST:
                row = [K["Build"], -1, a, harvest.get(int(res[a]), -1), -1, 2]
            elif f == ch.FOREST:
                row = [K["Build"], -1, a, forest[t], -1, 0]
            elif f == ch.REWARD:
                row = [K["CityReward"], -1, a, t, -1, 0]
            elif f == ch.CAPTURE:
                if int(st[a]) == ch.RUIN:
                    row = [K["ExamineRuins"], a, -1, -1, -1, -1]
                elif int(st[a]) != ch.CITY and int(res[a]) == ch.STARFISH:
                    row = [K["Build"], -1, a, ch.STARFISHING, -1, 0]
                else:
                    row = [K["Capture"], a, -1, -1, -1, -1]
            elif f == ch.RECOVER:
                row = [K["Recover" if t == 0 else "Disembark"], a, -1, -1, -1, -1]
            elif f in (ch.PROMOTE, ch.DISBAND, ch.HEAL):
                row = [K[{ch.PROMOTE: "Promote", ch.DISBAND: "Disband", ch.HEAL: "HealOthers"}[f]], a, -1, -1, -1, -1]
            elif f == ch.DESTROY:
                row = [K["Destroy"], -1, a, -1, -1, -1]
            elif f == ch.DIPLOMATIC:
                col = t % 6
                kind = {0: "BreakPeace", 1: "PeaceRequestResponse", 2: "PeaceRequestResponse", 3: "EstablishEmbassy",
                        4: "PeaceTreaty"}.get(col)
                if kind is None:
                    continue  # ability 22: no engine_fast move
                row = [K[kind], -1, -1, {1: 0, 2: 1}.get(col, -1), 3 - b.mover(), -1]
            elif f == ch.END:
                row = [K["EndTurn"], -1, -1, -1, -1, -1]
            else:
                row = [K["Resign"], -1, -1, -1, -1, -1]
            rows.append(row)
            triples.append((f, a, t))
    return np.asarray(rows, dtype=np.int32).reshape(-1, 6), triples


def compare_views(theirs: dict, ours: dict, stats: dict):
    for name in V1_FIELDS:
        a = np.asarray(theirs[name]).reshape(-1).astype(np.int64)
        o = np.asarray(ours[name]).reshape(-1).astype(np.int64)
        s = stats.setdefault(name, {"entries": 0, "different": 0, "positions_different": 0, "examples": []})
        diff = a != o
        s["entries"] += int(a.size)
        s["different"] += int(diff.sum())
        if diff.any():
            s["positions_different"] += 1
            if len(s["examples"]) < 3:
                i = int(np.flatnonzero(diff)[0])
                s["examples"].append({"index": i, "theirs": int(a[i]), "ours": int(o[i])})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--size", type=int, default=11)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-decisions", type=int, default=1500, help="decisions per game")
    ap.add_argument("--random-share", type=float, default=0.1, help="share of moves played at random (variety)")
    ap.add_argument("--server", action="store_true", help="also compare the network with their JAX policy server")
    ap.add_argument("--server-every", type=int, default=3, help="label every k-th position with their server")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    policy = ch.ChampionPolicy(sample=True, seed=args.seed)
    argmax = ch.ChampionPolicy(params=policy.net.p)
    client = None
    if args.server:
        from tools.kevinz_bot.client import KevinzClient

        client = KevinzClient("champion", size=args.size)
    rng = np.random.default_rng(args.seed)
    field_stats: dict = {}
    report = {"positions": 0, "games": args.games, "size": args.size,
              "catalog": {"positions_exact": 0, "positions_different": 0, "examples": []},
              "features": {"board_max_abs": 0.0, "global_max_abs": 0.0, "board_positions_different": 0,
                           "global_positions_different": 0, "board_channels_different": {}},
              "decisions": {"same": 0, "different": 0, "examples": []},
              "network": {"labelled": 0, "max_abs_logp": 0.0, "mean_abs_logp": 0.0, "argmax_same": 0,
                          "argmax_different": 0, "entries": 0},
              "outcomes": []}
    abs_sum = 0.0
    started = time.time()
    for g in range(args.games):
        b = ke.Batch(size=args.size)
        b.reset(seeds=[args.seed + g])
        memories = {1: ch.Memory(), 2: ch.Memory()}
        decisions = 0
        while b.status()[0] == ke.STATUS_PLAYING and decisions < args.max_decisions:
            me = b.mover()
            theirs = ke.unpack_view(np.asarray(b.batch.observe(me))[0], b.layout)
            turn = emulated_turn(b, me)
            other = emulated_turn(b, 3 - me, with_moves=False)
            ours = ch.build_view(turn, other, memories[me], emulated_progression(b, me), emulated_city_work(b, me))
            compare_views(theirs, ours, field_stats)
            report["positions"] += 1
            # catalog: their legal entries <-> the emulated engine_fast rows
            cat = ch.catalog(turn)
            legal = {t for t in turn.triples if t[0] != ch.RESIGN and not (t[0] == ch.DIPLOMATIC and t[2] % 6 == 5)}
            mapped_back = all(turn.triples[i] == tr for tr, i in cat.entries.items())
            if set(cat.entries) == legal and mapped_back and cat.duplicates == 0:
                report["catalog"]["positions_exact"] += 1
            else:
                report["catalog"]["positions_different"] += 1
                if len(report["catalog"]["examples"]) < 5:
                    report["catalog"]["examples"].append({"missing": sorted(legal - set(cat.entries))[:5],
                                                          "extra": sorted(set(cat.entries) - legal)[:5],
                                                          "duplicates": cat.duplicates, "unmapped": cat.unmapped})
            # features
            bt, gt = ch.encode(theirs, b.size)
            bo, go = ch.encode(ours, b.size)
            db, dg = np.abs(bt - bo), np.abs(gt - go)
            f = report["features"]
            f["board_max_abs"] = max(f["board_max_abs"], float(db.max()))
            f["global_max_abs"] = max(f["global_max_abs"], float(dg.max()))
            f["board_positions_different"] += int(db.max() > 1e-6)
            f["global_positions_different"] += int(dg.max() > 1e-6)
            for c in np.flatnonzero(db.reshape(-1, ch.BOARD_CHANNELS).max(0) > 1e-6):
                f["board_channels_different"][int(c)] = f["board_channels_different"].get(int(c), 0) + 1
            # decisions: argmax from their view vs from the emulated engine_fast view (same legal entries)
            a_theirs, _, _ = argmax.act(bt, gt, cat, b.size)
            a_ours, _, _ = argmax.act(bo, go, cat, b.size)
            d = report["decisions"]
            if a_theirs == a_ours:
                d["same"] += 1
            else:
                d["different"] += 1
                if len(d["examples"]) < 10:
                    d["examples"].append({"game": g, "turn": int(theirs["turn"]), "theirs": a_theirs, "ours": a_ours})
            # network against their JAX server
            if client is not None and report["positions"] % args.server_every == 0:
                idx, logp, _, _ = client.teacher_label(b.export_state())
                offsets = np.cumsum([0] + [r * c for r, c in ch.catalog_shapes(b.size)])
                widths = np.array([c for _, c in ch.catalog_shapes(b.size)])
                fam = np.searchsorted(offsets, idx, side="right") - 1
                src, tgt = np.divmod(idx - offsets[fam], widths[fam])
                full = {(int(a), int(s), int(t)): i for i, (a, s, t) in enumerate(zip(fam, src, tgt))}
                # their label covers every legal entry (resign is not legal: no_resign)
                cat_all = ch.Catalog({k: 0 for k in full}, {}, 0)
                mine = argmax.log_probs(bt, gt, cat_all, b.size)
                n = report["network"]
                diffs = [abs(mine[k] - float(logp[i])) for k, i in full.items()]
                n["labelled"] += 1
                n["entries"] += len(diffs)
                n["max_abs_logp"] = max(n["max_abs_logp"], max(diffs))
                abs_sum += sum(diffs)
                theirs_best = max(full, key=lambda k: float(logp[full[k]]))
                mine_best = max(mine, key=mine.get)
                n["argmax_same" if theirs_best == mine_best else "argmax_different"] += 1
            # play: the sampled champion from the emulated view, sometimes a random legal entry
            if rng.random() < args.random_share and cat.entries:
                keys = list(cat.entries)
                triple = keys[int(rng.integers(len(keys)))]
            else:
                triple, _, _ = policy.act(bo, go, cat, b.size)
            memories[me].played(turn.moves[cat.entries[triple]], {v: k for k, v in EF_KINDS.items()},
                                int(theirs["turn"]))
            if not b.step_triple(*triple):
                raise RuntimeError(f"their engine rejected {triple}")
            decisions += 1
        report["outcomes"].append({"game": g, "seed": args.seed + g, "status": int(b.status()[0]),
                                   "winner": int(b.winner()[0]), "rounds": int(b.turn_number()),
                                   "decisions": decisions})
        print(f"game {g}: {decisions} decisions, round {b.turn_number()}, winner {int(b.winner()[0])}, "
              f"{report['positions']} positions, {time.time() - started:.0f}s", flush=True)
    if client is not None:
        client.close()
    n = report["network"]
    n["mean_abs_logp"] = abs_sum / max(n["entries"], 1)
    report["fields"] = {k: dict(v, share_different=v["different"] / max(v["entries"], 1),
                                share_positions_different=v["positions_different"] / max(report["positions"], 1))
                        for k, v in sorted(field_stats.items())}
    d = report["decisions"]
    d["share_same"] = d["same"] / max(d["same"] + d["different"], 1)
    report["seconds"] = round(time.time() - started, 1)
    text = json.dumps(report, indent=1, default=int)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    summary = {k: report[k] for k in ("positions", "catalog", "decisions", "network")}
    summary["catalog"] = {k: v for k, v in summary["catalog"].items() if k != "examples"}
    summary["decisions"] = {k: v for k, v in d.items() if k != "examples"}
    summary["fields_different"] = {k: round(v["share_positions_different"], 4) for k, v in report["fields"].items()
                                   if v["different"]}
    print(json.dumps(summary, indent=1, default=int))


if __name__ == "__main__":
    main()
