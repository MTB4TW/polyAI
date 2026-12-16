#!/usr/bin/env python
"""Record real champion calls and check the champion's fast inference path against the slow one, bit for bit.

The fast path (tools/kevinz_bot/champion.py, POLYVISION_FAST_CHAMPION=1) must give exactly the outputs of the slow
path: the same view arrays, feature planes, catalog, memory, network outputs (tiles, g, value), head logits,
log-probabilities, moves and sampler state. This tool records the arguments of the champion entry points the search
(f3) uses, from real games on DATA seeds 30000 and up, and replays every recorded call through both paths.

    export KEVINZ_BOT_SRC=... PYTHONPATH=<patched engine_fast> OMP_NUM_THREADS=1
    # games with the champion on one or both seats (no learner checkpoint needed)
    python tools/check_fast_champion.py record-champion --out runs/positions/champion_games.pkl.gz \
        --first-seed 30000 --seeds 4
    # a few turns of the f3 search itself (its reply model's act_batch calls and its value-head calls)
    python tools/check_fast_champion.py record-champion-f3 --out runs/positions/champion_f3.pkl.gz \
        --max-calls 4000 -- <the tools/search_champion_candidates.py flags, --first-seed >= 30000>
    python tools/check_fast_champion.py check-champion runs/positions/champion_*.pkl.gz
    python tools/check_fast_champion.py bench-champion runs/positions/champion_*.pkl.gz

Recordings hold game states only (never the champion's weights); keep them under runs/positions/ (never
committed). Seeds below 30000 are refused: they are evaluation / development seeds. Diagnostic only.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import os
import pickle
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.kevinz_bot import champion as ch  # noqa: E402

DATA_SEED_BASE = 30000
TURN_FIELDS = ("game", "seat", "size", "tiles", "scalars", "players", "tech", "moves", "previews")


# --- recording ----------------------------------------------------------------------------------------------------

def _turn_record(turn):
    if turn is None:
        return None
    out = {}
    for k in TURN_FIELDS:
        x = getattr(turn, k, None)
        out[k] = np.array(x) if isinstance(x, np.ndarray) else x
    return out


def turn_from_record(rec, names):
    if rec is None:
        return None
    return SimpleNamespace(**rec, names=names)


class Recorder:
    """Wraps the champion's entry points (build_view, encode, ChampionPolicy._act / act_batch, Network.encode) and
    keeps their arguments: every state (the inputs of build_view, with a copy of the memory before the call) and
    every policy / network call as references to those states."""

    def __init__(self, max_calls: int, skip: int = 0):
        self.max_calls = int(max_calls)
        self.skip = int(skip)   # states to pass over (unrecorded) before recording starts: later turns of a game
        self._seen = 0
        self.names = None
        self.states = []        # build_view inputs
        self.calls = []         # {"kind": act | act_batch | net, "states": [...], ...}
        self._board_rec = {}    # id(board) -> (board, state index), recent boards only
        self._recent = []       # (board, glob, state index) of the latest encodes, for direct Network.encode calls
        self._pending = None
        self._pending_v = None
        self._depth = 0
        self._orig = {}

    @property
    def skipping(self):
        return self._seen < self.skip

    @property
    def full(self):
        return len(self.states) >= self.max_calls

    def install(self):
        rec = self
        o = self._orig = {"build_view": ch.build_view, "encode": ch.encode, "_act": ch.ChampionPolicy._act,
                          "act_batch": ch.ChampionPolicy.act_batch, "net_encode": ch.Network.encode}

        def build_view(turn, other_turn, memory, progression=None, city_work=None):
            if rec.names is None:
                rec.names = turn.names
            pending = {"turn": _turn_record(turn), "other": _turn_record(other_turn),
                       "memory": copy.deepcopy(memory),
                       "progression": None if progression is None else np.array(progression),
                       "city_work": None if city_work is None else np.array(city_work)}
            v = o["build_view"](turn, other_turn, memory, progression, city_work)
            rec._pending, rec._pending_v = pending, v
            return v

        def encode(v, size):
            board, glob = o["encode"](v, size)
            if rec._pending is not None and rec._pending_v is v:
                if rec.skipping:
                    rec._seen += 1
                elif not rec.full:
                    rec.states.append(rec._pending)
                    idx = len(rec.states) - 1
                    rec._board_rec[id(board)] = (board, idx)
                    rec._recent.append((board, glob, idx))
                    if len(rec._board_rec) > 4096:
                        for k in list(rec._board_rec)[:2048]:
                            del rec._board_rec[k]
                    rec._recent = rec._recent[-1024:]
                rec._pending = rec._pending_v = None
            return board, glob

        def _act(self, board, glob, cat, size):
            idx = rec._board_rec.get(id(board), (None, None))[1]
            state = copy.deepcopy(self.rng.bit_generator.state) if self.sample else None
            rec._depth += 1
            try:
                out = o["_act"](self, board, glob, cat, size)
            finally:
                rec._depth -= 1
            if idx is not None:
                rec.calls.append({"kind": "act", "states": [idx], "sample": self.sample, "rng": state,
                                  "size": size, "out": out})
            return out

        def act_batch(self, boards, globs, cats, size):
            ids = [rec._board_rec.get(id(b), (None, None))[1] for b in boards]
            state = copy.deepcopy(self.rng.bit_generator.state) if self.sample else None
            rec._depth += 1
            try:
                out = o["act_batch"](self, boards, globs, cats, size)
            finally:
                rec._depth -= 1
            if all(i is not None for i in ids):
                rec.calls.append({"kind": "act_batch", "states": ids, "sample": self.sample, "rng": state,
                                  "size": size, "out": out})
            return out

        def net_encode(self, board, glob):
            out = o["net_encode"](self, board, glob)
            if rec._depth == 0 and not rec.skipping:  # a direct call (the value head of --champion-value): match it to recent states
                ids = _match_recent(rec._recent, board, glob)
                rec.calls.append({"kind": "net", "states": ids, "out_value": np.array(out[2]),
                                  "raw": None if ids is not None else (np.array(board), np.array(glob))})
            return out

        ch.build_view, ch.encode = build_view, encode
        ch.ChampionPolicy._act, ch.ChampionPolicy.act_batch = _act, act_batch
        ch.Network.encode = net_encode

    def uninstall(self):
        o = self._orig
        ch.build_view, ch.encode = o["build_view"], o["encode"]
        ch.ChampionPolicy._act, ch.ChampionPolicy.act_batch = o["_act"], o["act_batch"]
        ch.Network.encode = o["net_encode"]

    def save(self, path: Path, meta: dict):
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema": "champion_calls_v1", "names": self.names, "states": self.states, "calls": self.calls,
                   "meta": meta}
        with gzip.open(path, "wb", compresslevel=6) as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)


def _match_recent(recent, board, glob):
    """The state indices of a stacked batch whose rows are recently encoded boards (in order), else None."""
    b = np.asarray(board)
    if b.ndim != 4:
        return None
    k = b.shape[0]
    pool = recent[-max(4 * k, 64):]
    out, j = [], 0
    for i in range(k):
        while j < len(pool) and not (np.array_equal(pool[j][0], b[i]) and np.array_equal(pool[j][1], glob[i])):
            j += 1
        if j == len(pool):
            return None
        out.append(pool[j][2])
        j += 1
    return out


def load_recording(path):
    with gzip.open(path, "rb") as f:
        d = pickle.load(f)
    if d.get("schema") != "champion_calls_v1":
        raise SystemExit(f"{path}: not a champion recording")
    return d


def _setups():
    # (learner policy, learner tribe, opponent): the champion on our seat against the champion / rush / heuristic
    return [("champion", "oumaji", "champion_polybots"), ("champion", "oumaji", "champion_polybots:sample"),
            ("champion:sample", "bardur", "rush"), ("champion", "imperius", "heuristic"),
            ("champion:sample", "oumaji", "champion_polybots")]


def cmd_record(args):
    if args.first_seed < DATA_SEED_BASE:
        raise SystemExit(f"--first-seed {args.first_seed}: positions come from data seeds {DATA_SEED_BASE}+ only")
    os.environ.update({"POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1", "POLYVISION_FOG_MEMORY": "0"})
    from pol_env.Tribes.py import polybots_env as pe
    from tools import evaluate_polybots as ev

    ef = pe.import_engine()
    game = pe.EngineGame(pe.make_batch(ef, args.size), ef)
    params = ch.load_params()
    rec = Recorder(args.max_calls)
    rec.install()
    tribes = {"oumaji": pe.TRIBE_OUMAJI, "bardur": pe.TRIBE_BARDUR, "imperius": pe.TRIBE_IMPERIUS}
    t0 = time.perf_counter()
    games = 0
    try:
        for seed in range(args.first_seed, args.first_seed + args.seeds):
            for lspec, ltribe, opp in _setups():
                for seat in (1, 2):
                    if rec.full:
                        raise StopIteration
                    learner = ch.ChampionSeat(ch.ChampionPolicy(params, sample=lspec.endswith("sample")))
                    if opp.startswith("champion_polybots"):
                        opponent = ch.ChampionSeat(ch.ChampionPolicy(params, sample=opp.endswith("sample")))
                        otribe = pe.TRIBE_BARDUR
                    else:
                        rng = np.random.default_rng(seed * 7 + seat)
                        opponent = (lambda f, r: (lambda turn: f(turn, r)))(pe.SCRIPTED[opp], rng)
                        otribe = pe.TRIBE_XIN_XI
                    g = ev.Game(opp, seed, seat, args.map, tribes[ltribe], otribe, games)
                    row = ev.play_game(game, g, learner, opponent, args.max_turns)
                    games += 1
                    print(f"seed {seed} seat {seat} {lspec}/{ltribe} vs {opp}: {row['outcome']} "
                          f"{row['decisions']} decisions; {len(rec.states)} states, {len(rec.calls)} calls, "
                          f"{time.perf_counter() - t0:.0f}s", flush=True)
    except StopIteration:
        pass
    finally:
        rec.uninstall()
    rec.save(Path(args.out), {"source": "games", "first_seed": args.first_seed, "seeds": args.seeds,
                              "games": games, "max_turns": args.max_turns})
    print(f"wrote {args.out}: {len(rec.states)} states, {len(rec.calls)} calls")


class _Enough(Exception):
    pass


def cmd_record_f3(args, rest):
    if "--first-seed" not in rest or int(rest[rest.index("--first-seed") + 1]) < DATA_SEED_BASE:
        raise SystemExit(f"pass --first-seed >= {DATA_SEED_BASE} to the search")
    from tools import search_champion_candidates as scc

    rec = Recorder(args.max_calls, skip=args.skip_states)
    rec.install()
    inner = ch.ChampionPolicy.act_batch

    def act_batch(self, *a, **k):
        if rec.full:
            raise _Enough()
        return inner(self, *a, **k)

    ch.ChampionPolicy.act_batch = act_batch
    t0 = time.perf_counter()
    try:
        scc.main(rest)
    except _Enough:
        pass
    finally:
        rec.uninstall()  # restores the original act_batch too
    rec.save(Path(args.out), {"source": "f3", "argv": rest, "skip_states": args.skip_states})
    print(f"wrote {args.out}: {len(rec.states)} states, {len(rec.calls)} calls in {time.perf_counter() - t0:.0f}s "
          f"({rec._seen} states skipped)")


# --- checking -----------------------------------------------------------------------------------------------------

class Mismatch(list):
    def add(self, where, what):
        if len(self) < 50:
            print(f"MISMATCH {where}: {what}", flush=True)
        self.append((where, what))


def _same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)


def _same_memory(m1, m2):
    if m1.embassy != m2.embassy or m1.built != m2.built or m1.monuments != m2.monuments:
        return False
    if list(m1.temple_turn.items()) != list(m2.temple_turn.items()):
        return False
    if list(m1.resource.items()) != list(m2.resource.items()):
        return False
    if list(m1.rewards) != list(m2.rewards):
        return False
    return all(_same(m1.rewards[k], m2.rewards[k]) for k in m1.rewards)


def _prepare(d, i, fast):
    """build_view + encode + catalog of recorded state i on one path: (v, board, glob, cat, memory after)."""
    s = d["states"][i]
    names = d["names"]
    turn, other = turn_from_record(s["turn"], names), turn_from_record(s["other"], names)
    memory = copy.deepcopy(s["memory"])
    with ch.fast_path(fast):
        v = ch.build_view(turn, other, memory, s["progression"], s["city_work"])
        board, glob = ch.encode(v, int(turn.size))
        cat = ch.catalog(turn)
    return v, board, glob, cat, memory


def _cmp_cat(c1, c2):
    return (list(c1.entries.items()) == list(c2.entries.items()) and c1.unmapped == c2.unmapped
            and list(c1.unmapped) == list(c2.unmapped) and c1.duplicates == c2.duplicates)


def _check_batched(d, grp, slow, mm, where):
    """prepare_many / build_views + encode_views of the states `grp` (fast) against the slow path's per-state
    results `slow` (v, board, glob, catalog, memory after)."""
    names = d["names"]
    items, seats = [], []
    for i in grp:
        s = d["states"][i]
        seat = ch.ChampionSeat(policy=_DUMMY_POLICY)
        seat.memory = copy.deepcopy(s["memory"])
        seats.append(seat)
        items.append((seat, turn_from_record(s["turn"], names), turn_from_record(s["other"], names),
                      s["progression"], s["city_work"]))
    with ch.fast_path(True):
        prepared = ch.ChampionSeat.prepare_many(items)
        mems = [copy.deepcopy(d["states"][i]["memory"]) for i in grp]
        views = ch.build_views([(t, o, m, p, w) for (_, t, o, p, w), m in zip(items, mems)])
        size = int(items[0][1].size)
        boards, globs = ch.encode_views(views, size)
    for k, i in enumerate(grp):
        v1, b1, g1, c1, m1 = slow[i]
        out = prepared[k]
        if not c1.entries:
            if not isinstance(out, int):
                mm.add(f"{where} #{i}", "prepare_many: expected the fallback move")
        elif isinstance(out, int):
            mm.add(f"{where} #{i}", "prepare_many: unexpected fallback")
        else:
            v2, b2, g2, c2 = out
            bad = [key for key in v1 if not (_same(v1[key], v2[key]) and type(v1[key]) is type(v2[key]))]
            if list(v1) != list(v2) or bad:
                mm.add(f"{where} #{i}", f"prepare_many view {bad}")
            if not (_same(b1, b2) and _same(g1, g2)):
                mm.add(f"{where} #{i}", "prepare_many planes")
            if not _cmp_cat(c1, c2):
                mm.add(f"{where} #{i}", "prepare_many catalog")
        if not _same_memory(m1, seats[k].memory) or not _same_memory(m1, mems[k]):
            mm.add(f"{where} #{i}", "batched memory")
        bad = [key for key in v1 if not (_same(v1[key], views[k][key]) and type(v1[key]) is type(views[k][key]))]
        if list(v1) != list(views[k]) or bad:
            mm.add(f"{where} #{i}", f"build_views {bad}")
        if not (_same(b1, boards[k]) and _same(g1, globs[k])):
            mm.add(f"{where} #{i}", "encode_views")


class _DummyPolicy:
    sample = False


_DUMMY_POLICY = _DummyPolicy()


def _policy(params, sample, rng_state):
    pol = ch.ChampionPolicy(params, sample=sample)
    if rng_state is not None:
        pol.rng.bit_generator.state = copy.deepcopy(rng_state)
    return pol


def cmd_check(args):
    params = ch.load_params()
    net = ch.Network(params)
    mm = Mismatch()
    totals = {"states": 0, "act": 0, "act_batch": 0, "act_batch_states": 0, "net": 0, "net_states": 0,
              "log_probs": 0, "masks": 0, "synthetic_batches": 0, "recorded_moves_matched": 0}
    for path in args.paths:
        d = load_recording(path)
        n = len(d["states"]) if args.limit is None else min(args.limit, len(d["states"]))
        t0 = time.perf_counter()
        slow, fast = {}, {}
        for i in range(n):
            a, b = _prepare(d, i, False), _prepare(d, i, True)
            slow[i], fast[i] = a, b
            where = f"{path}#{i}"
            v1, v2 = a[0], b[0]
            if list(v1) != list(v2):
                mm.add(where, f"view keys {list(v1)} != {list(v2)}")
            for k in v1:
                if k in v2 and not (_same(v1[k], v2[k]) and type(v1[k]) is type(v2[k])):
                    mm.add(where, f"view[{k}]")
            if not _same(a[1], b[1]):
                mm.add(where, "board")
            if not _same(a[2], b[2]):
                mm.add(where, "glob")
            if not _cmp_cat(a[3], b[3]):
                mm.add(where, "catalog")
            if not _same_memory(a[4], b[4]):
                mm.add(where, "memory")
            # masks on every legal (family, source)
            c1, c2 = a[3], b[3]
            size = int(d["states"][i]["turn"]["size"])
            nt = size * size
            with ch.fast_path(False):
                fm1 = c1.family_mask()
            with ch.fast_path(True):
                fm2 = c2.family_mask()
            if not _same(fm1, fm2):
                mm.add(where, "family_mask")
            for f in range(ch.FAMILIES):
                with ch.fast_path(False):
                    sm1 = c1.source_mask(f, nt)
                with ch.fast_path(True):
                    sm2 = c2.source_mask(f, nt)
                if not _same(sm1, sm2):
                    mm.add(where, f"source_mask {f}")
                for s in np.flatnonzero(sm1):
                    with ch.fast_path(False):
                        tm1 = c1.target_mask(f, int(s), nt)
                    with ch.fast_path(True):
                        tm2 = c2.target_mask(f, int(s), nt)
                    totals["masks"] += 1
                    if not _same(tm1, tm2):
                        mm.add(where, f"target_mask {f} {s}")
            if i < args.log_probs and c1.entries:
                with ch.fast_path(False):
                    lp1 = _policy(params, False, None).log_probs(a[1], a[2], c1, size)
                with ch.fast_path(True):
                    lp2 = _policy(params, False, None).log_probs(b[1], b[2], c2, size)
                totals["log_probs"] += 1
                if list(lp1.items()) != list(lp2.items()):
                    mm.add(where, "log_probs")
            totals["states"] += 1
        # recorded policy / network calls on both paths
        for j, call in enumerate(d["calls"]):
            ids = call["states"]
            if ids is None or any(i not in slow for i in ids):
                if call["kind"] == "net" and call.get("raw") is not None:
                    boards, globs = call["raw"]
                    with ch.fast_path(False):
                        o1 = net.encode(boards, globs)
                    with ch.fast_path(True):
                        o2 = net.encode(boards, globs)
                    totals["net"] += 1
                    totals["net_states"] += len(boards)
                    if not all(_same(x, y) for x, y in zip(o1, o2)):
                        mm.add(f"{path} call {j}", "net (raw)")
                continue
            where = f"{path} call {j} ({call['kind']}, {len(ids)} states)"
            size = call.get("size", int(d["states"][ids[0]]["turn"]["size"]))
            if call["kind"] == "act":
                i = ids[0]
                with ch.fast_path(False):
                    p1 = _policy(params, call["sample"], call["rng"])
                    o1 = p1.act(slow[i][1], slow[i][2], slow[i][3], size)
                with ch.fast_path(True):
                    p2 = _policy(params, call["sample"], call["rng"])
                    o2 = p2.act(fast[i][1], fast[i][2], fast[i][3], size)
                totals["act"] += 1
                if o1 != o2 or repr(o1) != repr(o2):
                    mm.add(where, f"act {o1} != {o2}")
                if p1.rng.bit_generator.state != p2.rng.bit_generator.state:
                    mm.add(where, "rng state")
                totals["recorded_moves_matched"] += int(tuple(o1[0]) == tuple(call["out"][0]))
            elif call["kind"] == "act_batch":
                with ch.fast_path(False):
                    p1 = _policy(params, call["sample"], call["rng"])
                    o1 = p1.act_batch([slow[i][1] for i in ids], [slow[i][2] for i in ids],
                                      [slow[i][3] for i in ids], size)
                with ch.fast_path(True):
                    p2 = _policy(params, call["sample"], call["rng"])
                    o2 = p2.act_batch([fast[i][1] for i in ids], [fast[i][2] for i in ids],
                                      [fast[i][3] for i in ids], size)
                totals["act_batch"] += 1
                totals["act_batch_states"] += len(ids)
                if o1 != o2:
                    mm.add(where, "act_batch moves")
                if p1.rng.bit_generator.state != p2.rng.bit_generator.state:
                    mm.add(where, "rng state")
                totals["recorded_moves_matched"] += int(list(map(tuple, o1)) == list(map(tuple, call["out"])))
                # the network outputs of the batch, exactly
                with ch.fast_path(False):
                    n1 = net.encode(np.stack([slow[i][1] for i in ids]), np.stack([slow[i][2] for i in ids]))
                with ch.fast_path(True):
                    n2 = net.encode(np.stack([fast[i][1] for i in ids]), np.stack([fast[i][2] for i in ids]))
                if not all(_same(x, y) for x, y in zip(n1, n2)):
                    mm.add(where, "net outputs of the batch")
            elif call["kind"] == "net":
                with ch.fast_path(False):
                    o1 = net.encode(np.stack([slow[i][1] for i in ids]), np.stack([slow[i][2] for i in ids]))
                with ch.fast_path(True):
                    o2 = net.encode(np.stack([fast[i][1] for i in ids]), np.stack([fast[i][2] for i in ids]))
                totals["net"] += 1
                totals["net_states"] += len(ids)
                if not all(_same(x, y) for x, y in zip(o1, o2)):
                    mm.add(where, "net outputs")
                if not _same(o1[2], call["out_value"]):
                    mm.add(where, "net value differs from the recorded one (slow path)")
        # synthetic batches (other batch sizes than those recorded), network outputs and act_batch moves
        ids = list(slow)
        sizes = {i: int(d["states"][i]["turn"]["size"]) for i in ids}
        if ids:  # one board size per batch (a recording is one game; keep the first state's size if it mixes)
            size0 = sizes[ids[0]]
            ids = [i for i in ids if sizes[i] == size0]
        for bs in (1, 2, 3, 7, 16, 32, 64, 128):
            for start in range(0, min(len(ids), 8 * bs), bs):
                grp = ids[start:start + bs]
                if not grp:
                    continue
                with ch.fast_path(False):
                    n1 = net.encode(np.stack([slow[i][1] for i in grp]), np.stack([slow[i][2] for i in grp]))
                    m1 = _policy(params, False, None).act_batch([slow[i][1] for i in grp], [slow[i][2] for i in grp],
                                                                [slow[i][3] for i in grp], size0)
                with ch.fast_path(True):
                    n2 = net.encode(np.stack([fast[i][1] for i in grp]), np.stack([fast[i][2] for i in grp]))
                    m2 = _policy(params, False, None).act_batch([fast[i][1] for i in grp], [fast[i][2] for i in grp],
                                                                [fast[i][3] for i in grp], size0)
                totals["synthetic_batches"] += 1
                if not all(_same(x, y) for x, y in zip(n1, n2)):
                    mm.add(f"{path} synthetic batch {bs}@{start}", "net outputs")
                if m1 != m2:
                    mm.add(f"{path} synthetic batch {bs}@{start}", "act_batch moves")
        # the batched prepare (ChampionSeat.prepare_many) and build_views / encode_views on the recorded batches
        # and on runs of consecutive states, against prepare / build_view / encode state by state (slow path)
        groups = [c["states"] for c in d["calls"] if c["states"] and len(c["states"]) > 1
                  and all(i in slow for i in c["states"])]
        for bs in (2, 5, 16, 64):
            groups += [ids[s:s + bs] for s in range(0, min(len(ids), 6 * bs), bs)]
        for gi, grp in enumerate(groups):
            mm_before = len(mm)
            _check_batched(d, grp, slow, mm, f"{path} batch {gi} ({len(grp)} states)")
            totals["batched_groups"] = totals.get("batched_groups", 0) + 1
            totals["batched_states"] = totals.get("batched_states", 0) + len(grp)
            if len(mm) > mm_before + 20:
                break
        print(f"{path}: {n} states, {len(d['calls'])} calls checked in {time.perf_counter() - t0:.0f}s; "
              f"{len(mm)} mismatches so far", flush=True)
    print({**totals, "mismatches": len(mm)})
    return 1 if mm else 0


# --- benchmark ----------------------------------------------------------------------------------------------------

def _timeit(fn, repeat):
    best = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        dt = time.perf_counter() - t0
        best = dt if best is None else min(best, dt)
    return best


def cmd_bench(args):
    params = ch.load_params()
    rows = {}
    for path in args.paths:
        d = load_recording(path)
        n = min(args.limit, len(d["states"]))
        names = d["names"]
        inputs = [(turn_from_record(s["turn"], names), turn_from_record(s["other"], names), s["memory"],
                   s["progression"], s["city_work"]) for s in d["states"][:n]]
        calls = [c for c in d["calls"] if c["kind"] == "act_batch" and all(i < n for i in c["states"])]
        for fast in (False, True):
            key = "fast" if fast else "slow"
            r = rows.setdefault(key, {k: [] for k in ("build_view", "encode", "catalog", "masks", "act1",
                                                       "prepare", "act_batch_per_state", "net_value_per_state",
                                                       "prepare_many_per_state", "reply_step_per_state",
                                                       "value_head_per_state")})
            with ch.fast_path(fast):
                pol = ch.ChampionPolicy(params)
                prepared = []
                for turn, other, mem, prog, cw in inputs:
                    m = copy.deepcopy(mem)  # build_view's memory updates are idempotent: m can be reused
                    r["build_view"].append(_timeit(lambda: ch.build_view(turn, other, m, prog, cw), args.repeat))
                    v = ch.build_view(turn, other, m, prog, cw)
                    r["encode"].append(_timeit(lambda: ch.encode(v, int(turn.size)), args.repeat))
                    board, glob = ch.encode(v, int(turn.size))
                    r["catalog"].append(_timeit(lambda: ch.catalog(turn), args.repeat))
                    cat = ch.catalog(turn)
                    prepared.append((board, glob, cat))
                    if cat.entries:
                        r["act1"].append(_timeit(lambda: pol.act(board, glob, ch.catalog(turn), int(turn.size)),
                                                 args.repeat) - r["catalog"][-1])
                    seat = ch.ChampionSeat(pol)
                    seat.memory = copy.deepcopy(mem)
                    r["prepare"].append(_timeit(lambda: seat.prepare(turn, other, prog, cw), args.repeat))
                for c in calls:
                    ids = c["states"]
                    b = [prepared[i][0] for i in ids]
                    g = [prepared[i][1] for i in ids]
                    cats = [ch.catalog(inputs[i][0]) for i in ids]
                    if not all(cc.entries for cc in cats):
                        continue
                    size = int(inputs[ids[0]][0].size)
                    dt = _timeit(lambda: pol.act_batch(b, g, cats, size), args.repeat)
                    r["act_batch_per_state"].append(dt / len(ids))
                    net = pol.net
                    dt = _timeit(lambda: net.encode(np.stack(b), np.stack(g)), args.repeat)
                    r["net_value_per_state"].append(dt / len(ids))
                    # one step of the lockstep reply: prepare every fork, the batched policy (memories are reused:
                    # build_view's memory updates are idempotent)
                    items = []
                    for i in ids:
                        seat = ch.ChampionSeat(pol)
                        seat.memory = copy.deepcopy(inputs[i][2])
                        items.append((seat,) + (inputs[i][0], inputs[i][1], inputs[i][3], inputs[i][4]))

                    def step():
                        prep = ch.ChampionSeat.prepare_many(items)
                        pol.act_batch([x[1] for x in prep], [x[2] for x in prep], [x[3] for x in prep], size)
                    dt = _timeit(lambda: ch.ChampionSeat.prepare_many(items), args.repeat)
                    r["prepare_many_per_state"].append(dt / len(ids))
                    r["reply_step_per_state"].append(_timeit(step, args.repeat) / len(ids))
                for c in [c for c in d["calls"] if c["kind"] == "net" and c["states"]
                          and all(i < n for i in c["states"])]:
                    ids = c["states"]
                    vin = [(inputs[i][0], inputs[i][1], copy.deepcopy(inputs[i][2]), inputs[i][3], inputs[i][4])
                           for i in ids]

                    size = int(inputs[ids[0]][0].size)

                    def value_head():  # tools/search_champion_candidates.py _champion_values, batched
                        views = ch.build_views(vin)
                        boards, globs = ch.encode_views(views, size)
                        return pol.net.encode(boards, globs)[2]
                    r["value_head_per_state"].append(_timeit(value_head, args.repeat) / len(ids))
    print(f"{'ms per call':24s} {'slow mean':>10s} {'slow p99':>10s} {'fast mean':>10s} {'fast p99':>10s} "
          f"{'speedup':>8s}")
    for k in rows["slow"]:
        s, f = np.asarray(rows["slow"][k]) * 1e3, np.asarray(rows["fast"][k]) * 1e3
        if not len(s):
            continue
        print(f"{k:24s} {s.mean():10.3f} {np.percentile(s, 99):10.3f} {f.mean():10.3f} {np.percentile(f, 99):10.3f} "
              f"{s.mean() / f.mean():8.2f}")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    rest = []
    if "--" in argv:
        i = argv.index("--")
        argv, rest = argv[:i], argv[i + 1:]
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record-champion")
    r.add_argument("--out", required=True)
    r.add_argument("--first-seed", type=int, default=DATA_SEED_BASE)
    r.add_argument("--seeds", type=int, default=2)
    r.add_argument("--size", type=int, default=11)
    r.add_argument("--map", type=int, default=1)
    r.add_argument("--max-turns", type=int, default=20)
    r.add_argument("--max-calls", type=int, default=6000)
    f = sub.add_parser("record-champion-f3")
    f.add_argument("--out", required=True)
    f.add_argument("--max-calls", type=int, default=4000, help="stop after recording this many states")
    f.add_argument("--skip-states", type=int, default=0,
                   help="first pass over this many champion states unrecorded (to record later turns)")
    c = sub.add_parser("check-champion")
    c.add_argument("paths", nargs="+")
    c.add_argument("--limit", type=int, default=None, help="at most this many states per file")
    c.add_argument("--log-probs", type=int, default=1000, help="also compare log_probs on this many states per file")
    b = sub.add_parser("bench-champion")
    b.add_argument("paths", nargs="+")
    b.add_argument("--limit", type=int, default=2000)
    b.add_argument("--repeat", type=int, default=3)
    args = p.parse_args(argv)
    if args.cmd == "record-champion":
        cmd_record(args)
    elif args.cmd == "record-champion-f3":
        cmd_record_f3(args, rest)
    elif args.cmd == "check-champion":
        sys.exit(cmd_check(args))
    else:
        cmd_bench(args)


if __name__ == "__main__":
    main()
