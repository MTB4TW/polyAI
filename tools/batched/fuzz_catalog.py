"""Fuzz the M5b catalog kernel against the legacy code on games generated on the fly (plan section 4, M5b).

Two drivers, both with data seeds >= 30000 only:

- `batch`: G games in one EngineBatch, both seats played by random / rush / champion policies (every pairing,
  both seat orders). At every tick the vec kernel runs on all live slots at once, and every slot's list is
  compared with the legacy oracle: `ab.translate` + `WrapperEncoder.encode` of the coach-v1 env's encoder (ids,
  `id_to_raw` -> `arena_index` engine rows, type index), i.e. every decision of both seats.
- `env`: the legacy `PolybotsCombatEnv` itself (random learner vs rush or champion, both learner seats): at every
  learner observation the vec kernel on the env's turn must equal the env's own legal list (`info` ids, `_enc`,
  `_tr.arena_index`).

    POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots .venv/bin/python tools/batched/fuzz_catalog.py \\
        --mode batch --decisions 100000 --slots 32 --workers 2

- `synthetic`: made-up move lists on trace boards (every engine kind, -1 sources / targets, every option, planted
  mind benders): vec == the legacy per-slot code wherever vec is ok (CONVERT, HEAL_OTHERS, DESTROY, BREAK_PEACE
  and the other families played games rarely reach).

Champion games need KEVINZ_CHAMPION_WEIGHTS (skipped otherwise). Prints one JSON line of counts at the end.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.batched import traces as T  # noqa: E402

LEARNER_TRIBE = 10
OPPONENT_TRIBES = (7, 13, 10)


class Mismatch(AssertionError):
    pass


def _compare(where, csr, j, want_ids, want_raw, want_ti, counts):
    a, b = int(csr.offsets[j]), int(csr.offsets[j + 1])
    if not csr.ok[j]:
        counts["fallback"] += 1
        return
    for name, got, want in (("gid", csr.gid[a:b], want_ids), ("raw_row", csr.raw_row[a:b], want_raw),
                            ("type_idx", csr.type_idx[a:b], want_ti)):
        if got.dtype != want.dtype or not np.array_equal(got, want):
            raise Mismatch(f"{where}: {name} differs: vec {got.tolist()[:40]} legacy {want.tolist()[:40]}")
    counts["compared"] += 1
    counts["rows"] += b - a


def oracle(enc, turn, te, type_starts):
    """The env's own path: translate + encode. Returns (ids, raw, type_idx) or the exception it raised."""
    from tools import arena_bot as ab

    tr = ab.translate(turn, int(te))
    try:
        e = enc.encode(tr.obs, tr.legal, int(te))
    except Exception as exc:  # noqa: BLE001 (legacy raises: the kernel must not be ok there)
        return exc
    n = int(e.valid.sum())
    ids = np.asarray(e.ids[:n], np.int32)
    raw = np.array([tr.arena_index[e.id_to_raw[int(g)]] for g in ids], np.int32)
    ti = (np.searchsorted(type_starts, ids.astype(np.int64), side="right") - 1).astype(np.int16)
    return ids, raw, ti


def setup():
    from tools.batched.record_traces import setup_env

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pe, env, league, have_champion = setup_env()
    return pe, env, league, have_champion


def fuzz_batch(n_decisions: int, G: int = 32, workers: int = 2, seed0: int = 31000, champion: bool = True,
               session=None, max_turn: int = 30, log_every: float = 30.0, check_every: int = 1) -> dict:
    from pol_env.Tribes.py.batched.engine_batch import EngineBatch, SlotGame
    from pol_env.Tribes.py.batched.kernels import catalog as C
    from tools import arena_bot as ab

    pe, env, _league, have_champion = session or setup()
    enc = env.encoder
    names = pe.engine_names(env.ef)
    tb = C.tables_for(C.CatalogSpec.from_wrapper(enc.wrapper), names)
    kinds = names["kinds"]
    never = {int(kinds[k]) for k in ab.NEVER if k in kinds}
    end_kind = int(kinds["EndTurn"])
    pols = ["random", "rush"] + (["champion"] if champion and have_champion else [])
    pairs = list(itertools.product(pols, pols))
    policy = None
    if "champion" in pols:
        from tools.kevinz_bot.champion import ChampionPolicy, ChampionSeat

        policy = ChampionPolicy(sample=False)
    eb = EngineBatch(G, workers)
    rng = np.random.default_rng(seed0)
    seeds = itertools.count(seed0)
    slot = [dict() for _ in range(G)]
    counts = dict(decisions=0, compared=0, rows=0, fallback=0, legacy_raised=0, games=0, ticks=0,
                  pairings={f"{a}-{b}": 0 for a, b in pairs}, max_rows=0)

    def start(i):
        sd = T.check_seed(next(seeds))
        a, b = pairs[sd % len(pairs)]
        opp = OPPONENT_TRIBES[sd % len(OPPONENT_TRIBES)]
        tribes = [LEARNER_TRIBE, opp] if (sd // len(pairs)) % 2 == 0 else [opp, LEARNER_TRIBE]
        eb.reset(np.array([i]), np.array([sd]), [tribes], map=1, mode=pe.MODE_MIGHT, action_limit=3000)
        st = {"pol": {1: a, 2: b}, "rng": np.random.default_rng(sd), "seats": {}, "dtt": 0, "seed": sd}
        for seat, p in ((1, a), (2, b)):
            if p == "champion":
                s = ChampionSeat(policy=policy)
                s.reset(sd)
                st["seats"][seat] = s
        slot[i] = st
        counts["games"] += 1
        counts["pairings"][f"{a}-{b}"] += 1

    for i in range(G):
        start(i)
    t0 = last = time.time()
    while counts["decisions"] < n_decisions:
        ta = eb.fetch()
        live = np.flatnonzero(ta.status == pe.STATUS_PLAYING)
        done = np.flatnonzero(ta.status != pe.STATUS_PLAYING)
        for i in done:
            start(int(i))
        if len(done):
            continue
        csr = C.legal_from_moves(ta, live, tb)
        counts["ticks"] += 1
        rows = np.full(G, -1, np.int64)
        for j, i in enumerate(live):
            i = int(i)
            st = slot[i]
            turn = C.turn_from_tick(ta, i, names)
            mover = int(turn.scalars[0])
            if counts["ticks"] % check_every == 0:
                got = oracle(enc, turn, int(ta.scalars[i][1]), tb.type_starts)
                where = f"seed {st['seed']} slot {i} turn {int(ta.scalars[i][1])} mover {mover}"
                if isinstance(got, Exception):
                    counts["legacy_raised"] += 1
                    if csr.ok[j]:
                        raise Mismatch(f"{where}: legacy raised {type(got).__name__}: {got}, vec is ok")
                else:
                    _compare(where, csr, j, *got, counts)
                    counts["max_rows"] = max(counts["max_rows"], len(got[0]))
            counts["decisions"] += 1
            pol = st["pol"][mover]
            mv = turn.moves
            if st["dtt"] >= 200:
                r = pe.end_turn_index(turn)
            elif pol == "random":
                if rng.random() < 0.5 and csr.ok[j] and csr.offsets[j + 1] > csr.offsets[j]:  # a learner-like pick
                    a, b = int(csr.offsets[j]), int(csr.offsets[j + 1])
                    r = int(csr.raw_row[rng.integers(a, b)])
                else:
                    okr = [q for q in range(len(mv)) if int(mv[q][0]) not in never]
                    r = int(okr[rng.integers(len(okr))]) if okr else pe.end_turn_index(turn)
            elif pol == "rush":
                r = int(pe.rush_move(turn, st["rng"]))
            else:
                r = int(st["seats"][mover].move_game(SlotGame(eb, i)))
            st["dtt"] = 0 if int(mv[r][0]) == end_kind else st["dtt"] + 1
            rows[i] = r
        eb.step(rows)
        # keep games short enough to see many openings (and to stay inside the 20-turn training horizon mostly)
        ta2 = eb.fetch()
        for i in np.flatnonzero((ta2.status == pe.STATUS_PLAYING) & (ta2.scalars[:, 1] >= max_turn)):
            start(int(i))
        if time.time() - last > log_every:
            last = time.time()
            print(f"[fuzz batch] {counts['decisions']} decisions, {counts['compared']} compared, "
                  f"{counts['fallback']} fallback, {counts['games']} games, {last - t0:.0f}s", flush=True)
    counts["seconds"] = round(time.time() - t0, 1)
    return counts


def fuzz_env(n_steps: int, seed0: int = 32000, champion: bool = True, session=None, log_every: float = 30.0) -> dict:
    from pol_env.Tribes.py.batched.kernels import catalog as C

    pe, env, league, have_champion = session or setup()
    enc = env.encoder
    names = pe.engine_names(env.ef)
    tb = C.tables_for(C.CatalogSpec.from_wrapper(enc.wrapper), names)
    opps = ["rush"] + (["champion"] if champion and have_champion else [])
    champ = None
    counts = dict(decisions=0, compared=0, rows=0, fallback=0, games=0, refused=0,
                  by={f"{o}-seat{s}": 0 for o in opps for s in (1, 2)})
    rng = np.random.default_rng(seed0)
    seeds = itertools.count(seed0)
    t0 = last = time.time()
    while counts["decisions"] < n_steps:
        sd = T.check_seed(next(seeds))
        opp, seat = opps[sd % len(opps)], 1 + (sd // len(opps)) % 2
        league.next_seat, league.next_snapshot = seat, None
        env.league_scripted_prob = 0.0
        options = {"map_seed": sd, "learner_seat": seat, "map": 1, "learner_tribe": LEARNER_TRIBE}
        if opp == "champion":
            if champ is None:
                champ = pe.make_kevinz_seat("champion_polybots", env.ef, env.config.size)
            env.kevinz_spec, env._kevinz = "champion_polybots", champ
            env.league_scripted_prob = 1.0
        else:
            options["opponent_tribe"] = OPPONENT_TRIBES[sd % len(OPPONENT_TRIBES)]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                obs, info = env.reset(seed=sd, options=options)
        except RuntimeError:
            counts["refused"] += 1
            continue
        counts["games"] += 1
        counts["by"][f"{opp}-seat{seat}"] += 1
        while True:
            turn = env._turn
            ta = SimpleNamespace(tiles=np.asarray(turn.tiles)[None], scalars=np.asarray(turn.scalars)[None],
                                 moves_off=np.array([0, len(turn.moves)], np.int64), moves=np.asarray(turn.moves))
            csr = C.legal_from_moves(ta, np.array([0]), tb)
            valid = np.asarray(info["legal_action_valid_mask"], bool)
            ids = np.asarray(info["legal_global_ids_padded"])[valid].astype(np.int32)
            raw = np.array([env._tr.arena_index[env._enc.id_to_raw[int(g)]] for g in ids], np.int32)
            ti = (np.searchsorted(tb.type_starts, ids.astype(np.int64), side="right") - 1).astype(np.int16)
            if valid.any():  # an auto-EndTurn state with nothing valid has no list to compare (env-side)
                _compare(f"env seed {sd} seat {seat} {opp} step {counts['decisions']}", csr, 0, ids, raw, ti, counts)
            counts["decisions"] += 1
            if not valid.any():
                break
            gid = int(ids[rng.integers(len(ids))])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                obs, r, term, trunc, info = env.step(gid)
            if term or trunc:
                break
        if time.time() - last > log_every:
            last = time.time()
            print(f"[fuzz env] {counts['decisions']} steps, {counts['games']} games, {last - t0:.0f}s", flush=True)
    counts["seconds"] = round(time.time() - t0, 1)
    return counts


def synthetic_turn(tr, s, rng, n_rows: int, names: dict):
    """State s of trace `tr` with a made-up move list: n_rows rows of random engine kinds (every kind, the
    never-expressed ones included), sources / targets in [-1, 121), options from every adapter map plus random
    ones, and some sources turned into mind benders (CONVERT / HEAL_OTHERS), so every translate branch, its
    geometry conditions and every catalog family are exercised, which played games reach rarely or never."""
    from tools import arena_bot as ab

    turn = tr.turn(s)
    tiles = np.array(turn.tiles, copy=True)
    planes = {n: i for i, n in enumerate(names["tile_planes"])}
    kinds = sorted(int(v) for v in names["kinds"].values())
    opts = sorted(set(ab.UNIT_TO_OURS) | set(ab.TECH_TO_OURS) | set(ab.REWARD_TO_OURS) | set(ab.HARVEST_TO_RESOURCE)
                  | set(ab.IMPROVEMENT_TO_BUILDING) | set(ab.MONUMENT_TO_BUILDING)  # CHANGELOG 155
                  | {ab.IMPROVEMENT_ROAD, ab.IMPROVEMENT_BURN_FOREST, 0, 99})
    rows = []
    for _ in range(n_rows):
        k = kinds[rng.integers(len(kinds))]
        src = -1 if rng.random() < 0.15 else int(rng.integers(0, 121))
        dst = -1 if rng.random() < 0.3 else int(rng.integers(0, 121))
        o = int(opts[rng.integers(len(opts))]) if rng.random() < 0.8 else int(rng.integers(-1, 64))
        if src >= 0 and rng.random() < 0.3:
            tiles[planes["unit_kind"], src] = ab.UNIT_MIND_BENDER
        rows.append([k, src, dst, o, -1, int(rng.integers(0, 6))])
    moves = np.array(rows, np.int32).reshape(-1, 6)
    return SimpleNamespace(game="synthetic", seat=turn.seat, size=turn.size, tiles=tiles, scalars=turn.scalars,
                           players=turn.players, tech=turn.tech, moves=moves,
                           previews=np.zeros((len(moves), 4), np.int16), names=names)


def fuzz_synthetic(traces, n_states: int, rows_per_state: int = 40, seed: int = 33000, session=None) -> dict:
    """vec == legacy (translate + the wrapper's mapping) wherever vec is ok, on synthetic move lists. A slot where
    vec says not ok goes to legacy in production, so it is counted, not failed."""
    from pol_env.Tribes.py.batched.kernels import catalog as C

    pe, env, _league, _c = session or setup()
    enc = env.encoder
    names = pe.engine_names(env.ef)
    tb = C.tables_for(C.CatalogSpec.from_wrapper(enc.wrapper), names)
    rng = np.random.default_rng(seed)
    where = [(tr, s) for tr in traces for s in range(tr.n_states)]
    fam_names = [n.split("/")[0] for n, _, _ in __import__("py_rl.cleanrl.cleanrl.action_types",
                                                            fromlist=["action_type_table"]).action_type_table(
        enc.wrapper._catalog)]
    counts = dict(states=0, compared=0, rows=0, vec_not_ok=0, legacy_raised=0, families={})
    for j in rng.integers(0, len(where), n_states):
        tr, s = where[int(j)]
        turn = synthetic_turn(tr, s, rng, rows_per_state, names)
        # most random lists repeat an id (two EndTurns, two Recovers of one unit, ...), where both paths refuse;
        # drop the later rows that repeat an id (each row's id from a one-row list) so most lists get compared
        m = len(turn.moves)
        one = SimpleNamespace(tiles=np.repeat(turn.tiles[None], m, 0), scalars=np.repeat(np.asarray(turn.scalars)[None], m, 0),
                              moves_off=np.arange(m + 1, dtype=np.int64), moves=turn.moves)
        each = C.legal_from_moves(one, np.arange(m), tb)
        seen, keep = set(), []
        for r in range(m):
            a, b = int(each.offsets[r]), int(each.offsets[r + 1])
            g = int(each.gid[a]) if b > a else None
            if g is None or g not in seen:
                keep.append(r)
                if g is not None:
                    seen.add(g)
        turn.moves = turn.moves[keep]
        turn.previews = turn.previews[keep]
        ta = SimpleNamespace(tiles=turn.tiles[None], scalars=np.asarray(turn.scalars)[None],
                             moves_off=np.array([0, len(turn.moves)], np.int64), moves=turn.moves)
        csr = C.legal_from_moves(ta, np.array([0]), tb)
        counts["states"] += 1
        try:
            want = C.legacy_legal_one(enc, turn, 0, tb.type_starts)
        except Exception as exc:  # noqa: BLE001
            counts["legacy_raised"] += 1
            if csr.ok[0]:
                raise Mismatch(f"synthetic {tr.path.name} state {s}: legacy raised {exc!r}, vec is ok")
            continue
        if not csr.ok[0]:
            counts["vec_not_ok"] += 1
            continue
        a, b = int(csr.offsets[0]), int(csr.offsets[1])
        for name, got, w in zip(("gid", "type_idx", "raw_row"), (csr.gid[a:b], csr.type_idx[a:b], csr.raw_row[a:b]),
                                want):
            if got.dtype != w.dtype or not np.array_equal(got, w):
                raise Mismatch(f"synthetic {tr.path.name} state {s}: {name} vec {got.tolist()} legacy {w.tolist()} "
                               f"moves {turn.moves.tolist()}")
        counts["compared"] += 1
        counts["rows"] += b - a
        for ti in want[1]:
            f = fam_names[int(ti)]
            counts["families"][f] = counts["families"].get(f, 0) + 1
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("batch", "env", "synthetic"), default="batch")
    ap.add_argument("--traces", default=str(T.FIXTURE_ROOT / "smoke"), help="synthetic mode: boards to use")
    ap.add_argument("--decisions", type=int, default=100000)
    ap.add_argument("--slots", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-champion", action="store_true")
    args = ap.parse_args(argv)
    if args.mode == "batch":
        res = fuzz_batch(args.decisions, G=args.slots, workers=args.workers, seed0=args.seed or 31000,
                         champion=not args.no_champion)
    elif args.mode == "env":
        res = fuzz_env(args.decisions, seed0=args.seed or 32000, champion=not args.no_champion)
    else:
        res = fuzz_synthetic(list(T.iter_traces(args.traces)), args.decisions, seed=args.seed or 33000)
    print(json.dumps(dict(mode=args.mode, **res)))


if __name__ == "__main__":
    main()
