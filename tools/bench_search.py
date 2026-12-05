#!/usr/bin/env python
"""Search speed benchmarks for f3 (tools/search_champion_candidates.py). Diagnostic only (not canonical).

compare: f3 with the fast paths off (POLYVISION_FAST_CHAMPION=0 POLYVISION_FAST_ENCODER=0 POLYVISION_FAST_POLICY=0 POLYVISION_FAST_TURN_MEMO=0) and on (=1) on the
same games, one game per process (OMP_NUM_THREADS=1), slow and fast of a game queued next to each other. Reports the
search seconds per learner turn (mean, median, p99) per mode and slow/fast, and checks that each game is IDENTICAL in
both modes (every move of both seats, in order, and the outcome; the first divergence is printed).

  KEVINZ_BOT_SRC=... PYTHONPATH=<patched engine_fast> .venv/bin/python tools/bench_search.py compare --id NAME \
      --seeds 30000-30009 --seats 1 2 [--processes N] [--smoke-turns T] [--resume]

  writes outputs/evaluations/aws_bench_NAME/: bench_config.json, summary.json, per_turn.csv, transcripts/ (each
  game's moves, outcome, per-turn times), logs/, raw/ (the search's own output folder of each game). Exit 1 if a
  game failed or diverged. `report DIR` rebuilds summary.json and per_turn.csv from the transcripts.
  A learner turn's search seconds = the time inside TurnSearchSeat.move_game over that turn's decisions; its wall
  seconds = from the opponent's last move to our EndTurn. The search files are wrapped in-process, not edited.

profile (the default when no subcommand is given): where a search turn's time goes. Runs
tools/search_champion_candidates.py in this process with timers around the encoder, the translation, the policy
network, the champion and the engine, for the first N searched turns.

  KEVINZ_BOT_SRC=... PYTHONPATH=<patched engine_fast> OMP_NUM_THREADS=1 .venv/bin/python tools/bench_search.py \
      --bench-turns 6 --bench-json out.json -- <every tools/search_champion_candidates.py flag>

Buckets are exclusive (a wrapped call's time minus the wrapped calls inside it):
  translate       tools/arena_bot.translate
  encode          WrapperEncoder.encode (legal mask, legal-action features, observation vector)
  encode_array    WrapperEncoder.array (observation vector only: the critics' inputs)
  encoder_copy    WrapperEncoder.copy (one per candidate seat)
  policy          SnapshotOpponent.act / act_batch (our network)
  champion        tools/kevinz_bot/champion ChampionPolicy.act / act_batch / net.encode, ChampionSeat.move, encode,
                  build_view
  engine          engine_fast.Batch methods
  search_total    TurnSearchSeat.move_game (the whole decision; its exclusive part is the search's own Python)

The output folder goes to a scratch directory unless --output-root is given. Diagnostic only.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class Stop(Exception):
    pass


class Buckets:
    def __init__(self):
        self.total, self.calls, self._stack = {}, {}, []

    def wrap(self, bucket, fn):
        @functools.wraps(fn)
        def timed(*a, **k):
            self._stack.append([bucket, 0.0])
            t0 = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                dt = time.perf_counter() - t0
                _, nested = self._stack.pop()
                self.total[bucket] = self.total.get(bucket, 0.0) + dt - nested
                self.calls[bucket] = self.calls.get(bucket, 0) + 1
                if self._stack:
                    self._stack[-1][1] += dt
        return timed

    def patch(self, owner, name, bucket):
        if hasattr(owner, name):
            setattr(owner, name, self.wrap(bucket, getattr(owner, name)))


class TimedBatch:
    def __init__(self, batch, buckets):
        self._batch, self._b = batch, buckets

    def __len__(self):
        return len(self._batch)

    def __getattr__(self, name):
        attr = getattr(self._batch, name)
        if callable(attr):
            return self._b.wrap("engine", attr)
        return attr


def _flag_value(argv, flag):
    """The value of `flag` in an argv list ('--flag V' or '--flag=V'; the last one wins), or None."""
    value = None
    for i, a in enumerate(argv):
        if a == flag and i + 1 < len(argv):
            value = argv[i + 1]
        elif a.startswith(flag + "="):
            value = a[len(flag) + 1:]
    return value


def profile_main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bench-turns", type=int, default=6, help="stop after this many searched learner decisions turns")
    p.add_argument("--bench-json", type=Path, default=None)
    p.add_argument("--record-inputs", type=Path, default=None, metavar="DIR",
                   help="also pickle every --record-every-th encoder input (obs, legal actions, turns ended) the "
                        "search makes, for tools/check_fast_paths.py check-encoder --inputs DIR")
    p.add_argument("--record-every", type=int, default=10)
    p.add_argument("--champion-from-git", default=None, metavar="REV",
                   help="load tools/kevinz_bot/champion.py as of git REV (a stable champion while it is being edited)")
    if "--" in argv:
        i = argv.index("--")
        mine, rest = argv[:i], argv[i + 1:]
    else:
        mine, rest = [], argv
    args = p.parse_args(mine)
    first = _flag_value(rest, "--first-seed")
    try:
        first_seed = int(first) if first is not None else None
    except ValueError:
        first_seed = None
    if first_seed is None or first_seed < FIRST_DATA_SEED:
        raise SystemExit(f"profile: pass --first-seed >= {FIRST_DATA_SEED} after -- (data seeds only; got {first})")
    if "--output-root" not in rest:
        rest += ["--output-root", tempfile.mkdtemp(prefix="bench_search_")]

    if args.champion_from_git:
        import subprocess
        import types

        import tools.kevinz_bot as kb

        src = subprocess.run(["git", "-C", str(REPO_ROOT), "show", f"{args.champion_from_git}:tools/kevinz_bot/champion.py"],
                             check=True, capture_output=True, text=True).stdout
        mod = types.ModuleType("tools.kevinz_bot.champion")
        mod.__file__ = str(REPO_ROOT / "tools/kevinz_bot/champion.py")
        mod.__package__ = "tools.kevinz_bot"
        sys.modules[mod.__name__] = mod
        exec(compile(src, mod.__file__, "exec"), mod.__dict__)
        kb.champion = mod
    from pol_env.Tribes.py import polybots_env as pe
    from pol_env.Tribes.py import combat_selfplay as cs
    from tools import arena_bot as ab
    from tools import search_champion_candidates as scc
    from tools import search_polybots as sp
    from tools.kevinz_bot import champion as ch

    b = Buckets()
    b.patch(ab, "translate", "translate")
    b.patch(pe.WrapperEncoder, "encode", "encode")
    b.patch(pe.WrapperEncoder, "array", "encode_array")
    b.patch(pe.WrapperEncoder, "copy", "encoder_copy")
    b.patch(cs.SnapshotOpponent, "act", "policy")
    b.patch(cs.SnapshotOpponent, "act_batch", "policy")
    for name in ("act", "act_batch"):
        b.patch(ch.ChampionPolicy, name, "champion")
    for name in ("move", "prepare", "finish"):
        b.patch(ch.ChampionSeat, name, "champion")
    for name in ("encode", "build_view"):
        b.patch(ch, name, "champion")

    recorded = {"n": 0, "kept": [], "files": 0}
    if args.record_inputs:
        import pickle

        args.record_inputs.mkdir(parents=True, exist_ok=True)

        def flush():
            if recorded["kept"]:
                path = args.record_inputs / f"inputs_{os.getpid()}_{recorded['files']:04d}.pkl"
                with open(path, "wb") as fh:
                    pickle.dump(recorded["kept"], fh, protocol=pickle.HIGHEST_PROTOCOL)
                recorded["files"] += 1
                recorded["kept"] = []

        def keep(kind, obs, legal, te):
            recorded["n"] += 1
            if recorded["n"] % args.record_every == 0:
                recorded["kept"].append({"kind": kind, "obs": pickle.loads(pickle.dumps(obs)),
                                         "legal": pickle.loads(pickle.dumps(legal)), "turns_ended": int(te)})
                if len(recorded["kept"]) >= 500:
                    flush()

        enc0, arr0 = pe.WrapperEncoder.encode, pe.WrapperEncoder.array

        def encode(self, obs, legal, turns_ended):
            keep("encode", obs, legal, turns_ended)
            return enc0(self, obs, legal, turns_ended)

        def array(self, obs, turns_ended):
            keep("array", obs, [], turns_ended)
            return arr0(self, obs, turns_ended)
        pe.WrapperEncoder.encode, pe.WrapperEncoder.array = encode, array
    make_batch = pe.make_batch
    pe.make_batch = lambda *a, **k: TimedBatch(make_batch(*a, **k), b)
    orig_cached = sp.CachedBatch.__init__

    def cached_init(self, batch, _orig=orig_cached):
        _orig(self, batch if isinstance(batch, TimedBatch) else TimedBatch(batch, b))
    sp.CachedBatch.__init__ = cached_init

    turns = {"n": 0, "t": []}
    orig_move_game = sp.TurnSearchSeat.move_game
    timed_move_game = b.wrap("search_total", orig_move_game)

    def move_game(self, game):
        t0 = time.perf_counter()
        index = None
        try:
            index = timed_move_game(self, game)
            return index
        finally:
            turns["t"].append(time.perf_counter() - t0)
            turns.setdefault("moves", []).append(None if index is None else int(index))
    sp.TurnSearchSeat.move_game = move_game

    orig_play_game = sp.ev.play_game

    def play_game(game, g, learner, opponent, max_turns, *a, **k):
        orig_gplay = game.play

        def gplay(index):
            mover = game.mover()
            kind = orig_gplay(index)
            if mover == g.seat and kind == "EndTurn":
                turns["n"] += 1
                if turns["n"] >= args.bench_turns:
                    raise Stop()
            return kind
        game.play = gplay
        return orig_play_game(game, g, learner, opponent, max_turns, *a, **k)
    sp.ev.play_game = play_game

    t0 = time.perf_counter()
    try:
        scc.main(rest)
    except Stop:
        pass
    wall = time.perf_counter() - t0
    if args.record_inputs:
        flush()
    search = sum(turns["t"])
    total = {k: round(v, 3) for k, v in sorted(b.total.items(), key=lambda kv: -kv[1])}
    report = {"fast_encoder": os.environ.get("POLYVISION_FAST_ENCODER", "(default)"),
              "fast_policy": os.environ.get("POLYVISION_FAST_POLICY", "(default)"),
              "fast_champion": os.environ.get("POLYVISION_FAST_CHAMPION", "(default)"),
              "learner_turns": turns["n"], "learner_decisions": len(turns["t"]),
              "learner_moves": turns.get("moves", []), "wall_seconds": round(wall, 2),
              "search_seconds": round(search, 2), "seconds_per_turn": round(search / max(1, turns["n"]), 2),
              "exclusive_seconds": total, "calls": b.calls,
              "share_of_search": {k: round(v / search, 3) for k, v in b.total.items()} if search else {}}
    print(json.dumps(report, indent=2))
    if args.bench_json:
        args.bench_json.write_text(json.dumps(report, indent=2) + "\n")


# ---------------------------------------------------------------------------------------------------------------
# --- compare: f3 slow vs fast, one game per process -------------------------------------------------------------

# f3 (tools/search_champion_candidates.py; the search takes no --size / --max-turns: map preset 1 is 11x11 and the
# turn limit, 20, comes from the checkpoint). --model-path, --fog-critic, --seeds, --first-seed, --seats,
# --output-root and --eval-id are added per game.
F3_FLAGS = ("--learner-tribe", "oumaji", "--map", "1", "--k", "32", "--worlds", "4", "--reply", "--reply-model",
            "champion", "--terminal", "critic", "--replay-missing", "stop", "--replan-on", "decisions",
            "--champion-value", "mix", "--two-ply", "--opponents", "champion_polybots")
MODES = {"slow": {"POLYVISION_FAST_CHAMPION": "0", "POLYVISION_FAST_ENCODER": "0", "POLYVISION_FAST_POLICY": "0",
                  "POLYVISION_FAST_TURN_MEMO": "0", "POLYVISION_POLICY_TRIM": "0"},
         "fast": {"POLYVISION_FAST_CHAMPION": "1", "POLYVISION_FAST_ENCODER": "1", "POLYVISION_FAST_POLICY": "1",
                  "POLYVISION_FAST_TURN_MEMO": "1", "POLYVISION_POLICY_TRIM": "0"}}  # trim only via --fast-env
B0 = "runs/init/b0/model_checkpoint_6832896.cleanrl_model"
FOG_STANDIN = "runs/fog_standin/fog_critic_standin.pt"
FIRST_DATA_SEED = 30000  # equivalence data seeds only (never the evaluation / training seed ranges)
DIAGNOSTIC = ("DIAGNOSTIC (not canonical, CLAUDE.md rule 2): f3 search speed, POLYVISION_FAST_CHAMPION / "
              "POLYVISION_FAST_ENCODER / POLYVISION_FAST_POLICY / POLYVISION_FAST_TURN_MEMO off vs on, on data seeds; not a win-rate result")
# row fields that measure time, not play (left out of the identical-games check)
TIMING_KEY = ("duration", "seconds", "_ms_", "turn_ms")


def _default_path(rel: str):
    for root in (REPO_ROOT, Path.home() / "repos/polyAI"):
        if (root / rel).exists():
            return root / rel
    return None


def parse_seeds(spec: str) -> list:
    """'30000-30009' or '30000,30004,30010-30012'."""
    out = []
    for part in str(spec).split(","):
        part = part.strip()
        if "-" in part:
            a, b = (int(x) for x in part.split("-"))
            out.extend(range(a, b + 1))
        elif part:
            out.append(int(part))
    return out


def _job_name(mode, seed, seat):
    return f"{mode}_seed{seed}_seat{seat}"


def _write_json(path: Path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str) + "\n")
    os.replace(tmp, path)


def worker_main(argv):
    """One game of tools/search_champion_candidates.py in this process, recording every move played (both seats),
    the outcome, and the wall time of each of the learner's turns. Wraps the search's classes; edits nothing."""
    if "--" not in argv:
        raise SystemExit("worker: ... -- <tools/search_champion_candidates.py flags>")
    i = argv.index("--")
    mine, rest = argv[:i], argv[i + 1:]
    p = argparse.ArgumentParser(prog="bench_search.py worker")
    p.add_argument("--transcript", type=Path, required=True)
    p.add_argument("--mode", required=True)
    p.add_argument("--smoke-turns", type=int, default=0, help="smoke only: stop after this many learner turns")
    args = p.parse_args(mine)
    started = time.perf_counter()

    import numpy as np

    from pol_env.Tribes.py import polybots_env as pe
    from tools import search_champion_candidates as scc
    from tools import search_polybots as sp
    from tools.kevinz_bot import champion as ch

    acc = {"search": 0.0, "decisions": 0}
    base_move_game = sp.TurnSearchSeat.move_game  # the subclass scc.main makes inherits it

    def move_game(self, game):
        t0 = time.perf_counter()
        try:
            return base_move_game(self, game)
        finally:
            acc["search"] += time.perf_counter() - t0
            acc["decisions"] += 1
    sp.TurnSearchSeat.move_game = move_game

    rec = {"moves": [], "turns": [], "row": None, "games": 0, "truncated": False}
    base_play_game = sp.ev.play_game

    def play_game(game, g, learner, opponent, max_turns, *a, **k):
        rec["games"] += 1
        rec.update(seed=int(g.seed), seat=int(g.seat), opponent=str(g.opponent), map=int(g.map))
        # the turn's first decision is searched before its move reaches play(): take the counters as they were
        # when the previous move returned
        state = {"last": time.perf_counter(), "cur": None, "search": acc["search"], "dec": acc["decisions"]}
        base_play = game.play

        def play(index):
            mover = int(game.mover())
            desc = [int(x) for x in np.asarray(game.turn().moves)[int(index)][:5]]
            if mover == g.seat and state["cur"] is None:  # the learner's turn began when the last move returned
                state["cur"] = {"turn": int(game.turns_ended[mover]) + 1, "start": state["last"],
                                "search0": state["search"], "dec0": state["dec"], "moves": 0}
            kind = base_play(index)
            now = time.perf_counter()
            rec["moves"].append([mover, int(index), str(kind), desc])
            cur = state["cur"]
            if mover == g.seat:
                cur["moves"] += 1
                if kind == "EndTurn":
                    _close(cur, now, True)
                    state["cur"] = None
                    if args.smoke_turns and len(rec["turns"]) >= args.smoke_turns:
                        rec["truncated"] = True
                        raise Stop()
            state.update(last=now, search=acc["search"], dec=acc["decisions"])
            return kind

        def _close(cur, now, complete):
            rec["turns"].append({"turn": cur["turn"], "complete": bool(complete), "moves": cur["moves"],
                                 "decisions": acc["decisions"] - cur["dec0"],
                                 "search_seconds": round(acc["search"] - cur["search0"], 6),
                                 "wall_seconds": round(now - cur["start"], 6)})
        game.play = play
        try:
            row = base_play_game(game, g, learner, opponent, max_turns, *a, **k)
        finally:
            if state["cur"] is not None:  # the game ended inside our turn
                _close(state["cur"], time.perf_counter(), False)
                state["cur"] = None
            rec["history_ok"] = [int(m[1]) for m in rec["moves"]] == list(getattr(game, "history", []))
        rec["row"] = row
        return row
    sp.ev.play_game = play_game

    t_search = time.perf_counter()
    try:
        scc.main(rest)
    except Stop:
        pass
    end = time.perf_counter()
    if rec["games"] != 1:
        raise SystemExit(f"worker: expected one game, played {rec['games']}")
    try:
        from pol_env.Tribes.py import polybots_fast_encoder as fe

        enc_on, enc_stats = bool(fe.fast_encoder_enabled()), {k: list(v) for k, v in fe.STATS.items()}
    except Exception:  # an engine without the fast encoder
        enc_on, enc_stats = None, None
    try:
        from pol_env.Tribes.py import polybots_fast_policy as fp

        policy_stats = fp.stats()
    except Exception:  # a branch without the policy memo
        policy_stats = None
    try:
        from pol_env.Tribes.py import polybots_env as pe_mod

        turn_memo_stats = dict(pe_mod.TURN_MEMO_STATS, on=pe_mod.turn_memo_on())
    except Exception:  # a branch without the turn memo
        turn_memo_stats = None
    try:
        from pol_env.Tribes.py import polybots_trim_policy as tp

        trim_stats = dict(tp.STATS, on=tp.trim_on())
    except Exception:  # a branch without the trimmed head
        trim_stats = None
    row = rec["row"] or {}
    out = {"mode": args.mode, "argv": rest, "smoke_turns": args.smoke_turns, "truncated": rec["truncated"],
           "env": {k: os.environ.get(k) for k in ("POLYVISION_FAST_CHAMPION", "POLYVISION_FAST_ENCODER", "POLYVISION_FAST_POLICY",
                                                  "POLYVISION_FAST_TURN_MEMO", "POLYVISION_POLICY_TRIM",
                                                  "POLYVISION_FAST_POLICY_VERIFY", "OMP_NUM_THREADS", "PYTHONPATH")},
           "fast_champion_on": bool(ch._FAST[0]) if hasattr(ch, "_FAST") else None,
           # each fast-path gate's [passed, failed] calls (failed = the original code ran) and the trunk self-test
           "fast_champion_stats": ch.fast_stats() if hasattr(ch, "fast_stats") else None,
           "fast_encoder_on": enc_on, "fast_encoder_stats": enc_stats, "fast_policy_stats": policy_stats, "fast_turn_memo_stats": turn_memo_stats, "policy_trim_stats": trim_stats,
           "seed": rec.get("seed"), "seat": rec.get("seat"), "opponent": rec.get("opponent"), "map": rec.get("map"),
           "outcome": "truncated" if rec["truncated"] else row.get("outcome"),
           "row": row, "moves": rec["moves"], "turns": rec["turns"], "history_ok": rec.get("history_ok"),
           "startup_seconds": round(t_search - started, 3), "process_seconds": round(end - started, 3),
           "host": os.uname().nodename if hasattr(os, "uname") else None, "cpus": os.cpu_count()}
    args.transcript.parent.mkdir(parents=True, exist_ok=True)
    _write_json(args.transcript, out)
    print(f"worker {args.mode} seed {out['seed']} seat {out['seat']}: {out['outcome']}, {len(rec['moves'])} moves, "
          f"{len(rec['turns'])} learner turns, {sum(t['search_seconds'] for t in rec['turns']):.1f} s searching",
          flush=True)


def _stats(xs):
    import numpy as np

    if not xs:
        return {"n": 0}
    a = np.asarray(xs, dtype=np.float64)
    return {"n": int(a.size), "mean": round(float(a.mean()), 4), "median": round(float(np.median(a)), 4),
            "p90": round(float(np.percentile(a, 90)), 4), "p99": round(float(np.percentile(a, 99)), 4),
            "max": round(float(a.max()), 4), "total": round(float(a.sum()), 3)}


def _row_core(row):
    return {k: v for k, v in (row or {}).items() if not any(t in k for t in TIMING_KEY)}


def compare_games(slow: dict, fast: dict) -> dict:
    """Identical = the same moves (mover, index, kind, descriptor) in the same order and the same outcome."""
    res = {"identical": True}
    a, b = slow["moves"], fast["moves"]
    for i in range(max(len(a), len(b))):
        x, y = (a[i] if i < len(a) else None), (b[i] if i < len(b) else None)
        if x != y:
            res.update(identical=False, first_divergence={
                "move_number": i, "slow": x, "fast": y, "slow_moves": len(a), "fast_moves": len(b),
                "learner_turns_before": sum(1 for m in a[:i] if m[0] == slow["seat"] and m[2] == "EndTurn"),
                "context_before": a[max(0, i - 3):i]})
            break
    if slow["outcome"] != fast["outcome"]:
        res["identical"] = False
        res["outcome"] = {"slow": slow["outcome"], "fast": fast["outcome"]}
    ra, rb = _row_core(slow["row"]), _row_core(fast["row"])
    diff = {k: {"slow": ra.get(k), "fast": rb.get(k)} for k in sorted(set(ra) | set(rb)) if ra.get(k) != rb.get(k)}
    if diff:  # the search's own counts (replans, champion picks, ...): reported, not part of the verdict
        res["row_differences"] = diff
    return res


def report(bench: Path) -> dict:
    """summary.json + per_turn.csv from the transcripts in BENCH/transcripts."""
    import csv

    import numpy as np

    meta = json.loads((bench / "bench_config.json").read_text())
    tr = {}
    for path in sorted((bench / "transcripts").glob("*.json")):
        t = json.loads(path.read_text())
        tr[(t["mode"], t["seed"], t["seat"])] = t
    with open(bench / "per_turn.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["mode", "seed", "seat", "turn", "complete", "moves", "decisions", "search_seconds",
                    "wall_seconds"])
        for (mode, seed, seat), t in sorted(tr.items()):
            for row in t["turns"]:
                w.writerow([mode, seed, seat, row["turn"], int(row["complete"]), row["moves"], row["decisions"],
                            row["search_seconds"], row["wall_seconds"]])
    games = sorted({(s, k) for (_, s, k) in tr})
    by_mode = {}
    for mode in MODES:
        ts = [t for (m, _, _), t in tr.items() if m == mode]
        turns = [row for t in ts for row in t["turns"]]
        by_mode[mode] = {"games": len(ts),
                         "search_seconds_per_turn": _stats([r["search_seconds"] for r in turns]),
                         "wall_seconds_per_turn": _stats([r["wall_seconds"] for r in turns]),
                         "search_seconds_per_turn_excluding_first": _stats(
                             [r["search_seconds"] for r in turns if r["turn"] > 1]),
                         "process_seconds_per_game": _stats([t["process_seconds"] for t in ts]),
                         "startup_seconds": _stats([t["startup_seconds"] for t in ts]),
                         "fast_champion_on": sorted({str(t.get("fast_champion_on")) for t in ts}),
                         "fast_encoder_on": sorted({str(t.get("fast_encoder_on")) for t in ts}),
                         "fast_policy_on": sorted({str((t.get("fast_policy_stats") or {}).get("on")) for t in ts}),
                         "fast_policy_memo_hits": int(sum((t.get("fast_policy_stats") or {}).get("hits") or 0 for t in ts)),
                         "fast_policy_memo_calls": int(sum((t.get("fast_policy_stats") or {}).get("calls") or 0 for t in ts)),
                         "policy_trim_on": sorted({str((t.get("policy_trim_stats") or {}).get("on")) for t in ts}),
                         "fast_turn_memo_hits": int(sum((t.get("fast_turn_memo_stats") or {}).get("hits") or 0 for t in ts)),
                         "fast_turn_memo_calls": int(sum((t.get("fast_turn_memo_stats") or {}).get("calls") or 0 for t in ts)),
                         "fast_encoder_handbacks": int(sum(sum(v[1] for v in (t.get("fast_encoder_stats") or {}).values())
                                                           for t in ts)),
                         "fast_champion_gate_failures": int(sum(
                             sum(v[1] for v in ((t.get("fast_champion_stats") or {}).get("gates") or {}).values())
                             for t in ts)),
                         "fast_champion_trunk_selftest": sorted({f"{k}={v}" for t in ts for k, v in
                                                                 ((t.get("fast_champion_stats") or {})
                                                                  .get("trunk_selftest") or {}).items()}),
                         "outcomes": {o: sum(1 for t in ts if t["outcome"] == o)
                                      for o in sorted({t["outcome"] for t in ts})}}
    checks, paired = [], []
    for seed, seat in games:
        s, f = tr.get(("slow", seed, seat)), tr.get(("fast", seed, seat))
        if s is None or f is None:
            checks.append({"seed": seed, "seat": seat, "identical": None, "missing": "slow" if s is None else "fast"})
            continue
        c = compare_games(s, f)
        checks.append({"seed": seed, "seat": seat, "moves": len(s["moves"]), "outcome": s["outcome"], **c})
        if c["identical"]:
            paired += [a["search_seconds"] / b["search_seconds"] for a, b in zip(s["turns"], f["turns"])
                       if b["search_seconds"] > 0]
    sm, fm = (by_mode[m]["search_seconds_per_turn"] for m in ("slow", "fast"))
    ratio = {k: round(sm[k] / fm[k], 4) for k in ("mean", "median", "p90", "p99", "total")
             if sm.get(k) and fm.get(k)}
    compared = [c for c in checks if c["identical"] is not None]
    summary = {"label": DIAGNOSTIC + ("; SMOKE (games cut after %d learner turns)" % meta["smoke_turns"]
                                      if meta.get("smoke_turns") else ""),
               "config": meta, "by_mode": by_mode,
               "speedup_slow_over_fast_search_seconds_per_turn": ratio,
               "paired_turn_speedup": _stats(paired) if paired else {"n": 0},
               "identical_games": {"compared": len(compared), "identical": sum(bool(c["identical"]) for c in compared),
                                   "divergent": [c for c in compared if not c["identical"]],
                                   "missing": [c for c in checks if c["identical"] is None],
                                   "with_row_differences": [c for c in compared if c.get("row_differences")]},
               "games": checks, "written": datetime.now(timezone.utc).isoformat()}
    summary["all_identical"] = bool(compared) and summary["identical_games"]["identical"] == len(compared) \
        and not summary["identical_games"]["missing"]
    _write_json(bench / "summary.json", summary)
    return summary


def _print_summary(s):
    print(s["label"])
    for mode, m in s["by_mode"].items():
        x = m["search_seconds_per_turn"]
        if x.get("n"):
            print(f"  {mode}: {m['games']} games, {x['n']} learner turns, search s/turn mean {x['mean']:.2f} "
                  f"median {x['median']:.2f} p99 {x['p99']:.2f} (fast champion {m['fast_champion_on']}, "
                  f"fast encoder {m['fast_encoder_on']}, fast policy {m.get('fast_policy_on')} memo hits "
                  f"{m.get('fast_policy_memo_hits')}/{m.get('fast_policy_memo_calls')}, turn memo hits "
                  f"{m.get('fast_turn_memo_hits')}/{m.get('fast_turn_memo_calls')}, outcomes {m['outcomes']})")
    if s["speedup_slow_over_fast_search_seconds_per_turn"]:
        print(f"  slow / fast: {s['speedup_slow_over_fast_search_seconds_per_turn']}; paired per turn: "
              f"{s['paired_turn_speedup']}")
    ig = s["identical_games"]
    print(f"  identical games: {ig['identical']}/{ig['compared']} (missing {len(ig['missing'])})")
    for c in ig["divergent"]:
        print(f"  DIVERGENT seed {c['seed']} seat {c['seat']}: {json.dumps(c.get('first_divergence'))} "
              f"{json.dumps(c.get('outcome', ''))}")
    for c in ig["with_row_differences"]:
        print(f"  note: seed {c['seed']} seat {c['seat']} row fields differ: {json.dumps(c['row_differences'])}")


def _default_processes() -> int:
    n = os.cpu_count() or 1
    return min(4, n) if sys.platform == "darwin" else n


def compare_main(argv):
    p = argparse.ArgumentParser(prog="bench_search.py compare",
                                description="f3 slow (POLYVISION_FAST_CHAMPION=0 POLYVISION_FAST_ENCODER=0 POLYVISION_FAST_POLICY=0 POLYVISION_FAST_TURN_MEMO=0) vs fast "
                                            "(=1 =1) on the same games, one game per process.")
    p.add_argument("--id", required=True, help="writes outputs/evaluations/aws_bench_<id>/ (or under --output-root)")
    p.add_argument("--seeds", default="30000-30009", help="e.g. 30000-30009 (data seeds >= 30000 only)")
    p.add_argument("--seats", type=int, nargs="+", default=[1, 2], choices=[1, 2])
    p.add_argument("--modes", nargs="+", default=["slow", "fast"], choices=sorted(MODES))
    p.add_argument("--processes", type=int, default=_default_processes(),
                   help="games at a time (default: every CPU, but at most 4 on a Mac, which is shared)")
    p.add_argument("--model-path", type=Path, default=_default_path(B0))
    p.add_argument("--fog-critic", type=Path, default=_default_path(FOG_STANDIN))
    p.add_argument("--smoke-turns", type=int, default=0,
                   help="SMOKE ONLY: stop each game after this many learner turns (0 = the full game)")
    p.add_argument("--output-root", type=Path, default=REPO_ROOT / "outputs/evaluations")
    p.add_argument("--resume", action="store_true", help="keep finished games of an existing folder, run the rest")
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--fast-env", nargs="*", default=[], metavar="KEY=VALUE",
                   help="extra environment for the fast mode only, e.g. POLYVISION_POLICY_TRIM=1 (approximate: "
                        "games may then differ from slow; the identical-games count says how many)")
    p.add_argument("extra", nargs="*", help="after --: more flags for tools/search_champion_candidates.py")
    args = p.parse_args(argv)
    fast_env = {}
    for kv in args.fast_env:
        k, sep, v = kv.partition("=")
        if not sep or not k.startswith("POLYVISION_"):
            raise SystemExit(f"--fast-env takes POLYVISION_*=VALUE pairs (got {kv!r})")
        fast_env[k] = v
    if args.model_path is None or not Path(args.model_path).exists():
        raise SystemExit(f"--model-path not found ({args.model_path}); expected {B0}")
    if args.fog_critic is None or not Path(args.fog_critic).exists():
        raise SystemExit(f"--fog-critic not found ({args.fog_critic}); expected {FOG_STANDIN}")
    seeds = parse_seeds(args.seeds)
    if any(a.split("=")[0] in ("--seeds", "--first-seed", "--first", "--seed") for a in args.extra):
        raise SystemExit("give the seeds with --seeds, not after -- (they would bypass the data-seed check)")
    if not seeds or min(seeds) < FIRST_DATA_SEED:
        raise SystemExit(f"data seeds >= {FIRST_DATA_SEED} only (got {args.seeds})")
    for k in ("KEVINZ_BOT_SRC", "PYTHONPATH"):
        if not os.environ.get(k):
            print(f"warning: {k} is not set (the champion weights / the patched engine_fast)", file=sys.stderr)
    bench = args.output_root / f"aws_bench_{args.id}"
    if bench.exists() and not args.resume:
        raise SystemExit(f"{bench} exists (use --resume to finish it, or another --id)")
    (bench / "transcripts").mkdir(parents=True, exist_ok=True)
    (bench / "logs").mkdir(exist_ok=True)
    meta = {"label": DIAGNOSTIC, "search": "tools/search_champion_candidates.py (f3)", "f3_flags": list(F3_FLAGS),
            "extra_flags": args.extra, "model_path": str(Path(args.model_path).resolve()),
            "fog_critic": str(Path(args.fog_critic).resolve()), "seeds": seeds, "seats": args.seats,
            "modes": {m: {**MODES[m], **(fast_env if m == "fast" else {})} for m in args.modes},
            "processes": args.processes,
            "smoke_turns": args.smoke_turns, "host": os.uname().nodename, "cpus": os.cpu_count(),
            "platform": sys.platform, "python": args.python, "omp_num_threads": "1",
            "git_head": _git("rev-parse", "HEAD"), "git_dirty_files": _git("status", "--short").splitlines(),
            "source_sha256": _source_hashes(),
            "started": datetime.now(timezone.utc).isoformat()}
    if args.resume and (bench / "bench_config.json").exists():
        meta["started"] = json.loads((bench / "bench_config.json").read_text()).get("started", meta["started"])
        meta["resumed"] = datetime.now(timezone.utc).isoformat()
    _write_json(bench / "bench_config.json", meta)

    # slow and fast of one game next to each other (with 2 processes they run side by side, under the same load);
    # which of the two starts first alternates
    jobs = []
    for n, (seed, seat) in enumerate((s, k) for s in seeds for k in args.seats):
        order = list(args.modes) if n % 2 == 0 else list(reversed(args.modes))
        jobs += [(m, seed, seat) for m in order]
    todo = [j for j in jobs if not (bench / "transcripts" / f"{_job_name(*j)}.json").exists()]
    print(f"{len(jobs)} games ({len(jobs) - len(todo)} done), {args.processes} processes -> {bench}", flush=True)
    raw = bench / "raw"
    running, failed, t0 = [], [], time.perf_counter()
    while todo or running:
        while todo and len(running) < max(1, args.processes):
            mode, seed, seat = todo.pop(0)
            name = _job_name(mode, seed, seat)
            out_root = raw / mode
            if (out_root / f"seed{seed}_seat{seat}").exists():  # a run that did not finish (--resume)
                shutil.rmtree(out_root / f"seed{seed}_seat{seat}")
            out_root.mkdir(parents=True, exist_ok=True)
            cmd = [args.python, str(Path(__file__).resolve()), "worker", "--mode", mode,
                   "--transcript", str(bench / "transcripts" / f"{name}.json"),
                   "--smoke-turns", str(args.smoke_turns), "--",
                   "--model-path", str(args.model_path), "--fog-critic", str(args.fog_critic), *F3_FLAGS,
                   "--seeds", "1", "--first-seed", str(seed), "--seats", str(seat),
                   "--output-root", str(out_root), "--eval-id", f"seed{seed}_seat{seat}", *args.extra]
            env = {**os.environ, **MODES[mode], **(fast_env if mode == "fast" else {}), "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                   "OPENBLAS_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"}
            log = open(bench / "logs" / f"{name}.log", "w")
            running.append((name, subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                                   cwd=str(REPO_ROOT)), log, time.perf_counter()))
        time.sleep(2)
        for item in list(running):
            name, proc, log, started = item
            if proc.poll() is None:
                continue
            running.remove(item)
            log.close()
            ok = proc.returncode == 0
            if not ok:
                failed.append(name)
            print(f"  {'done' if ok else 'FAILED'} {name} in {time.perf_counter() - started:.0f} s "
                  f"(rc {proc.returncode}; {len(todo)} queued, {len(running)} running, "
                  f"{time.perf_counter() - t0:.0f} s elapsed)", flush=True)
    s = report(bench)
    s["failed_jobs"] = failed
    _write_json(bench / "summary.json", s)
    _print_summary(s)
    print(f"wrote {bench}")
    if failed or not s["all_identical"]:
        sys.exit(1)


def report_main(argv):
    p = argparse.ArgumentParser(prog="bench_search.py report")
    p.add_argument("bench", type=Path, help="an aws_bench_<id> folder")
    p.add_argument("--merge", type=Path, nargs="+", default=[],
                   help="first copy these aws_bench_* folders' transcripts and logs into BENCH (e.g. one per VM)")
    args = p.parse_args(argv)
    if args.merge:
        meta = json.loads((args.bench / "bench_config.json").read_text())
        for other in args.merge:
            for sub in ("transcripts", "logs"):
                (args.bench / sub).mkdir(exist_ok=True)
                for f in sorted((other / sub).glob("*")):
                    if (args.bench / sub / f.name).exists():
                        raise SystemExit(f"{args.bench / sub / f.name} exists already (the same game in both?)")
                    shutil.copy2(f, args.bench / sub / f.name)
            o = json.loads((other / "bench_config.json").read_text())
            if o.get("source_sha256") != meta.get("source_sha256") or o.get("modes") != meta.get("modes"):
                raise SystemExit(f"{other} ran other code or other modes than {args.bench}; not merging")
            meta["seeds"] = sorted(set(meta["seeds"]) | set(o["seeds"]))
            meta["seats"] = sorted(set(meta.get("seats") or []) | set(o.get("seats") or []))
            meta.setdefault("merged_from", []).append({"folder": other.name, "host": o.get("host"),
                                                       "git_head": o.get("git_head"), "seeds": o.get("seeds"),
                                                       "seats": o.get("seats")})
        _write_json(args.bench / "bench_config.json", meta)
    s = report(args.bench)
    _print_summary(s)
    sys.exit(0 if s["all_identical"] else 1)


def _source_hashes():
    """The files the two modes differ in (uncommitted edits included), to tell which version a bench ran."""
    import hashlib

    out = {}
    for rel in ("tools/kevinz_bot/champion.py", "pol_env/Tribes/py/polybots_env.py",
                "pol_env/Tribes/py/polybots_fast_encoder.py", "pol_env/Tribes/py/polybots_fast_policy.py",
                "pol_env/Tribes/py/polybots_trim_policy.py", "tools/search_polybots.py",
                "tools/search_champion_candidates.py", "tools/world_sampler.py"):
        path = REPO_ROOT / rel
        out[rel] = hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path.exists() else None
    return out


def _git(*a):
    try:
        return subprocess.run(["git", "-C", str(REPO_ROOT), *a], capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return ""


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    sub = argv[0] if argv else ""
    if sub == "compare":
        return compare_main(argv[1:])
    if sub == "worker":
        return worker_main(argv[1:])
    if sub == "report":
        return report_main(argv[1:])
    if sub == "profile":
        return profile_main(argv[1:])
    return profile_main(argv)  # the original interface: [--bench-turns N ...] -- <search flags>


if __name__ == "__main__":
    main()

