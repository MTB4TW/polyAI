#!/usr/bin/env python
"""Head to head on polybots-engine between two checkpoints that BOTH play with the f3 search.

    PYTHONPATH=<patched engine_fast> KEVINZ_BOT_SRC=... python tools/f3_h2h.py \
        --model-a A.cleanrl_model --model-b B.cleanrl_model --seeds 5001-5100 [--shard 0/4] --out DIR
    python tools/f3_h2h.py --summarize DIR        # merge every shard of DIR into DIR/summary.json

f3 is the search of tools/play_polybots.py `_f3_seat` and tools/real_game_bot.py (Devin's f3 config): K=32 policy
candidates, 4 worlds sampled from the mover's own view (tools/world_sampler.py, needs the patched engine), replies by
the argmax champion, two-ply, fog critic mixed with the champion's value, terminal=critic, replay_missing=stop,
replan_on=decisions. An extras checkpoint (CHANGELOG 117) gets tools/search_extras.py's subclass and the B0-view fog
critic; any other checkpoint whose observation is wider than B0's (unit status) reads the fog critic through the same
B0 column selection.

Why one process per seat: a checkpoint's interface is set in os.environ (use_checkpoint_interface refuses a second,
different one) and tools/search_extras.install() patches tools/search_polybots globally, so two different checkpoints
cannot share a process. The parent keeps the referee game and asks the seat to move; each seat worker keeps its own
replica of the game (the engine is deterministic: every move is applied to all three and the move kind and status
are checked to agree) and its f3 search reads that replica only through world_sampler.OwnView (its own view, legal
moves and public counters), as in real_game_bot.py / play_polybots.py. Neither seat sees the other's view.

Schedule: every seed is played twice, once with A in seat 1 (moves first) and once with A in seat 2; each checkpoint
keeps its tribe (--tribe-a / --tribe-b, default an Oumaji mirror), on 11x11 Drylands (map preset 1), might mode.
Each side plays at most --max-turns turns (default: the smaller of the two checkpoints' horizons); a seat ends its
turn after 200 decisions; the engine truncates at 3000 decisions; as tools/evaluate_polybots.py.

--shard i/n plays seeds[i::n] (both seat games of a seed stay in one shard, so they pair). Each shard appends to
DIR/episodes.shard<i>of<n>.jsonl and skips games already there (restart after an eviction resumes).

Score for A: win 1, timeout 0.5, loss 0 (stopped games are left out). The paired standard error pairs the two seat
games of each seed (seat-balanced) and is the SE of the mean over seeds.

Seeds: only the development seeds 1-100 and 5001-5200 are accepted (101-600, 1001-1360, 20000-29999 are held out).
No rule file is passed or read: engine_fast plays with the rules it carries. polybots diagnostic (not canonical).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SCHEMA = "polybots_f3_h2h_v1"
DEV_SEEDS = (range(1, 101), range(5001, 5201))  # the only seeds this tool plays
MAP_PRESET = 1
BOARD_SIZE = 11
ACTION_LIMIT = 3000
MAX_DECISIONS_PER_TURN = 200
TRIBES = {"bardur": 4, "imperius": 7, "xinxi": 13, "oumaji": 10}
DEFAULT_FOG_CRITIC = REPO_ROOT / "runs/init/b0/fog_critic_artifact/fog_critic_oumaji_s1.pt"
COUNT_KEYS = ("turn_ms_total", "turn_ms_max", "plans", "replans_view", "replans_missing", "unplanned_moves",
              "chose_champion", "kept_plan_at_cap")


def parse_seeds(spec: str):
    seeds = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = (int(x) for x in part.split("-", 1))
            seeds.extend(range(a, b + 1))
        else:
            seeds.append(int(part))
    bad = [s for s in seeds if not any(s in r for r in DEV_SEEDS)]
    if bad:
        raise SystemExit(f"seeds {bad[:10]}{'...' if len(bad) > 10 else ''} are not development seeds (1-100, 5001-5200)")
    return sorted(dict.fromkeys(seeds))


def parse_shard(spec: str):
    i, n = (int(x) for x in str(spec).split("/"))
    if not (n >= 1 and 0 <= i < n):
        raise SystemExit(f"--shard {spec}: want i/n with 0 <= i < n")
    return i, n


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --- the seat worker (its own process) ------------------------------------------------------------------------------

def _build_f3(model_path: Path, fog_critic_path: Path, k: int, worlds: int):
    """The checkpoint's interface in this process's environment, its encoder, and the f3 search seat."""
    from pol_env.Tribes.py import polybots_env as pe
    from pol_env.Tribes.py.environment_contract import read_checkpoint_metadata
    from tools.evaluate_combat import clear_training_only_environment, environment_settings

    for key in (pe.RULES_ENV_VAR, pe.RULES_JSON_ENV_VAR):  # never hand the engine (or the id tables) a rule file
        os.environ.pop(key, None)
    meta = read_checkpoint_metadata(str(model_path))
    rules, horizon, max_legal = environment_settings(meta, "polytopia_2_15", 20)
    clear_training_only_environment(os.environ)
    os.environ.update({"POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1", "POLYVISION_FOG_MEMORY": "0"})
    ef = pe.import_engine()
    pe.use_rule_ids(None)
    encoder = pe.WrapperEncoder(pe.start_tribes_wrapper(rules=rules, max_turns=horizon, max_legal_actions=max_legal,
                                                        meta=meta))
    import torch

    torch.set_num_threads(1)
    from tools import search_champion_candidates as scc  # noqa: F401  (imports search_polybots)
    from tools import search_extras as sx
    from tools import search_polybots as sp

    extras = sx.checkpoint_reads_extra(model_path)
    if extras:
        sx.install()  # this process only
    obs_dim = int(np.prod(encoder.observation_space.shape))
    _, b0_drop = sx.b0_observation_ranges()
    if b0_drop:
        fog = sx.load_fog_critic_b0_view(fog_critic_path, obs_dim)
        fog_input = "b0_view"
    else:
        fog = sp.load_fog_critic(fog_critic_path, obs_dim)
        fog_input = "plain"
    try:  # unused with a fog critic (scores come from it); kept when the checkpoint has one, as play_polybots
        critic = sp.load_critic(model_path, obs_dim)
    except SystemExit:
        critic = None
    cls = scc.make_class(0, "mix", (-1.0, 1.0), None, ("units", "capital"))
    snap = pe.load_snapshot(str(model_path), encoder)
    seat = cls(snap, encoder, critic, pe.load_combat_reward_weights(), horizon, ef, BOARD_SIZE, None, int(k),
               reply=True, max_turns=horizon, fog_critic=fog, reply_model="champion", worlds=int(worlds),
               max_replans=8, world_agg="mean", terminal="critic", terminal_values=(100.0, -30.0),
               replay_missing="stop", keep_argmax="never", replan_on="decisions", two_ply=True)
    info = {"horizon": int(horizon), "extras": bool(extras), "fog_critic_input": fog_input,
            "privileged_critic": critic is not None, "obs_dim": obs_dim,
            "environment_version": str(meta.get("phase1_environment_version", ""))}
    return pe, ef, seat, info


def seat_worker(conn, model_path: str, fog_critic_path: str, k: int, worlds: int, label: str):
    """Commands on `conn`: (reset, seed, tribes, seat, policy_seed), (move,), (play, index), (counts,), (stop,)."""
    try:
        pe, ef, f3, info = _build_f3(Path(model_path), Path(fog_critic_path), k, worlds)
        from tools.search_polybots import RecordingGame

        game = RecordingGame(pe.make_batch(ef, BOARD_SIZE), ef)
        my_seat = None
        seconds = 0.0
        conn.send(("ready", info))
        while True:
            msg = conn.recv()
            cmd = msg[0]
            if cmd == "reset":
                _, seed, tribes, my_seat, policy_seed = msg
                game.reset(int(seed), list(tribes), MAP_PRESET, pe.MODE_MIGHT, ACTION_LIMIT)
                f3.reset(int(policy_seed))
                f3.counts = {key: 0 for key in f3.counts}
                seconds = 0.0
                conn.send(("ok", None))
            elif cmd == "move":
                if not game.playing() or game.mover() != my_seat:
                    raise RuntimeError(f"{label}: asked to move but the mover is {game.mover()} (seat {my_seat})")
                t0 = time.perf_counter()
                index = int(f3.move_game(game))  # reads the game only through world_sampler.OwnView
                seconds += time.perf_counter() - t0
                conn.send(("index", index))
            elif cmd == "play":
                kind = game.play(int(msg[1]))
                conn.send(("played", str(kind), int(game.status)))
            elif cmd == "counts":
                counts = {key: int(f3.counts.get(key, 0)) for key in COUNT_KEYS if key in f3.counts}
                conn.send(("counts", {"seconds": round(seconds, 2), **counts}))
            elif cmd == "stop":
                conn.send(("stopped", None))
                return
            else:
                raise ValueError(f"unknown command {cmd!r}")
    except Exception as exc:  # noqa: BLE001
        try:
            conn.send(("error", f"{label}: {type(exc).__name__}: {exc}\n{traceback.format_exc()}"))
        except Exception:  # noqa: BLE001
            pass


class SeatClient:
    def __init__(self, ctx, model_path: Path, fog_critic: Path, k: int, worlds: int, label: str):
        self.label = label
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=seat_worker, args=(child, str(model_path), str(fog_critic), k, worlds, label),
                                daemon=True, name=f"f3-seat-{label}")
        self.proc.start()
        child.close()
        self.info = None

    def recv(self, want: str):
        msg = self.conn.recv()
        if msg[0] == "error":
            raise RuntimeError(msg[1])
        if msg[0] != want:
            raise RuntimeError(f"{self.label}: expected {want!r}, got {msg[0]!r}")
        return msg[1:]

    def ready(self):
        (self.info,) = self.recv("ready")
        return self.info

    def call(self, msg, want):
        self.conn.send(msg)
        return self.recv(want)

    def close(self):
        try:
            self.call(("stop",), "stopped")
        except Exception:  # noqa: BLE001
            pass
        self.proc.join(timeout=30)
        if self.proc.is_alive():
            self.proc.terminate()


# --- the referee ------------------------------------------------------------------------------------------------------

def play_one(pe, game, seats_by_label, seed: int, seat_a: int, tribe_a: int, tribe_b: int, max_turns: int) -> dict:
    """One game: A in seat `seat_a`. Returns the episode row."""
    started = time.perf_counter()
    label_of = {seat_a: "A", 3 - seat_a: "B"}
    tribes = [tribe_a, tribe_b] if seat_a == 1 else [tribe_b, tribe_a]
    game.reset(seed, tribes, MAP_PRESET, pe.MODE_MIGHT, ACTION_LIMIT)
    clients = list(seats_by_label.values())
    for seat, lab in label_of.items():  # policy seed as evaluate_polybots.play_game (seed * 2 + seat)
        seats_by_label[lab].conn.send(("reset", seed, tribes, seat, seed * 2 + seat))
    for c in clients:
        c.recv("ok")
    this_turn = 0
    while game.playing():
        mover = game.mover()
        if game.turns_ended[mover] >= max_turns:
            break
        turn = game.turn()
        if this_turn >= MAX_DECISIONS_PER_TURN:
            index = pe.end_turn_index(turn)
        else:
            (index,) = seats_by_label[label_of[mover]].call(("move",), "index")
        kind = game.play(index)
        for c in clients:
            c.conn.send(("play", index))
        for c in clients:
            k2, status = c.recv("played")
            if k2 != kind or status != game.status:
                raise RuntimeError(f"replica {c.label} diverged at decision {game.decisions}: {k2}/{status} vs "
                                   f"{kind}/{game.status}")
        this_turn = 0 if kind == "EndTurn" else this_turn + 1
    status = game.status
    winner = None
    if status == pe.STATUS_ENDED:
        winner = label_of[int(game.winner())]
        outcome_a = "win" if winner == "A" else "loss"
    elif status in (pe.STATUS_REFUSED, pe.STATUS_FAILED):
        outcome_a = "stopped"
    else:
        outcome_a = "timeout"
    counts = {lab: c.call(("counts",), "counts")[0] for lab, c in seats_by_label.items()}
    turn = game.turn() if game.playing() else None
    return {"schema_version": SCHEMA, "seed": int(seed), "seat_a": int(seat_a), "seat_b": int(3 - seat_a),
            "tribe_seat1": int(tribes[0]), "tribe_seat2": int(tribes[1]), "winner": winner,
            "winner_seat": int(game.winner()) if status == pe.STATUS_ENDED else None,
            "outcome_a": outcome_a, "score_a": {"win": 1.0, "loss": 0.0, "timeout": 0.5}.get(outcome_a),
            "turns_seat1": int(game.turns_ended.get(1, 0)), "turns_seat2": int(game.turns_ended.get(2, 0)),
            "game_turn": (int(turn.scalars[list(turn.names["scalar_fields"]).index("turn")]) if turn is not None
                          else None),
            "decisions": int(game.decisions), "kills_seat1": int(game.kills.get(1, 0)),
            "kills_seat2": int(game.kills.get(2, 0)), "status": int(status),
            "stop_reason": game.reason()[:200] if outcome_a == "stopped" else "",
            "duration_seconds": round(time.perf_counter() - started, 2),
            "search_a": counts["A"], "search_b": counts["B"], "max_turns": int(max_turns),
            "finished": datetime.now(timezone.utc).isoformat()}


def summarize(rows) -> dict:
    rows = [r for r in rows if r.get("schema_version") == SCHEMA]
    n = len(rows)
    out = {"schema_version": SCHEMA, "games": n}
    if not n:
        return out
    for o, key in (("win", "a_wins"), ("loss", "a_losses"), ("timeout", "timeouts"), ("stopped", "stopped")):
        out[key] = sum(r["outcome_a"] == o for r in rows)
    scored = [r for r in rows if r["score_a"] is not None]
    out["a_win_rate"] = out["a_wins"] / n
    out["b_win_rate"] = out["a_losses"] / n
    out["timeout_rate"] = out["timeouts"] / n
    out["a_score"] = float(np.mean([r["score_a"] for r in scored])) if scored else None
    for seat in (1, 2):
        ss = [r for r in rows if r["seat_a"] == seat]
        if ss:
            out[f"a_win_rate_when_seat{seat}"] = sum(r["outcome_a"] == "win" for r in ss) / len(ss)
    out["seat1_win_rate"] = sum(r["winner_seat"] == 1 for r in rows) / n
    by_seed = {}
    for r in scored:
        by_seed.setdefault(r["seed"], {})[r["seat_a"]] = r
    pairs = [v for v in by_seed.values() if len(v) == 2]
    out["paired_seeds"] = len(pairs)
    if pairs:
        score = np.array([(v[1]["score_a"] + v[2]["score_a"]) / 2 for v in pairs])
        wins = np.array([((v[1]["outcome_a"] == "win") + (v[2]["outcome_a"] == "win")) / 2 for v in pairs])
        losses = np.array([((v[1]["outcome_a"] == "loss") + (v[2]["outcome_a"] == "loss")) / 2 for v in pairs])
        se = (lambda x: float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else None)
        out["paired"] = {"a_score": float(score.mean()), "a_score_minus_half": float(score.mean() - 0.5),
                         "a_score_se": se(score), "a_win_rate": float(wins.mean()), "a_win_rate_se": se(wins),
                         "a_win_minus_loss": float((wins - losses).mean()), "a_win_minus_loss_se": se(wins - losses),
                         "seeds_a_won_both": int(sum(w == 1 for w in wins)),
                         "seeds_b_won_both": int(sum(x == 1 for x in losses))}
    out["mean_seconds_per_game"] = float(np.mean([r["duration_seconds"] for r in rows]))
    out["mean_search_seconds_a"] = float(np.mean([r["search_a"].get("seconds", 0) for r in rows]))
    out["mean_search_seconds_b"] = float(np.mean([r["search_b"].get("seconds", 0) for r in rows]))
    out["mean_decisions"] = float(np.mean([r["decisions"] for r in rows]))
    return out


def read_rows(out_dir: Path):
    rows = []
    for path in sorted(out_dir.glob("episodes*.jsonl")):
        rows.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return rows


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model-a", type=Path)
    p.add_argument("--model-b", type=Path)
    p.add_argument("--seeds", default="5001-5100", help="e.g. 5001-5100 or 1-100,5001-5200 (development seeds only)")
    p.add_argument("--shard", default="0/1", help="i/n: play seeds[i::n]")
    p.add_argument("--seats", type=int, nargs="+", default=[1, 2], choices=[1, 2], help="A's seats (default both)")
    p.add_argument("--tribe-a", choices=sorted(TRIBES), default="oumaji")
    p.add_argument("--tribe-b", choices=sorted(TRIBES), default="oumaji")
    p.add_argument("--max-turns", type=int, default=None, help="per side (default: the smaller checkpoint horizon)")
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--worlds", type=int, default=4)
    p.add_argument("--fog-critic", type=Path, default=Path(os.environ.get("F3_FOG_CRITIC", str(DEFAULT_FOG_CRITIC))))
    p.add_argument("--max-games", type=int, default=None, help="stop after this many new games (smoke tests)")
    p.add_argument("--out", type=Path, help="output folder (shards append to it)")
    p.add_argument("--summarize", type=Path, default=None, help="only merge DIR's shards into DIR/summary.json")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.summarize is not None:
        s = summarize(read_rows(args.summarize))
        (args.summarize / "summary.json").write_text(json.dumps(s, indent=2, sort_keys=True) + "\n")
        print(json.dumps(s, indent=2, sort_keys=True))
        return
    if not (args.model_a and args.model_b and args.out):
        raise SystemExit("--model-a, --model-b and --out are required (or --summarize DIR)")
    for m in (args.model_a, args.model_b):
        if not m.exists() or not Path(str(m) + ".action_interface.json").exists():
            raise SystemExit(f"{m}: checkpoint or its .action_interface.json sidecar is missing")
    seeds = parse_seeds(args.seeds)
    shard_i, shard_n = parse_shard(args.shard)
    my_seeds = seeds[shard_i::shard_n]
    args.out.mkdir(parents=True, exist_ok=True)
    shard_path = args.out / f"episodes.shard{shard_i}of{shard_n}.jsonl"
    done = set()
    if shard_path.exists():
        done = {(r["seed"], r["seat_a"]) for r in read_rows_file(shard_path)}
    todo = [(s, seat) for s in my_seeds for seat in sorted(args.seats) if (s, seat) not in done]
    if args.max_games is not None:
        todo = todo[:args.max_games]
    print(f"shard {shard_i}/{shard_n}: {len(my_seeds)} seeds, {len(todo)} games to play ({len(done)} done)",
          flush=True)
    if not todo:
        return

    import multiprocessing as mp

    from pol_env.Tribes.py import polybots_env as pe

    for key in (pe.RULES_ENV_VAR, pe.RULES_JSON_ENV_VAR):
        os.environ.pop(key, None)
    ctx = mp.get_context("spawn")
    t0 = time.perf_counter()
    seats = {"A": SeatClient(ctx, args.model_a.resolve(), args.fog_critic.resolve(), args.k, args.worlds, "A"),
             "B": SeatClient(ctx, args.model_b.resolve(), args.fog_critic.resolve(), args.k, args.worlds, "B")}
    try:
        infos = {lab: c.ready() for lab, c in seats.items()}
        print(f"seats ready in {time.perf_counter() - t0:.1f}s: {json.dumps(infos)}", flush=True)
        max_turns = int(args.max_turns or min(i["horizon"] for i in infos.values()))
        config = {"schema_version": SCHEMA, "model_a": str(args.model_a.resolve()),
                  "model_b": str(args.model_b.resolve()), "sha256_a": sha256_of(args.model_a),
                  "sha256_b": sha256_of(args.model_b), "seat_info": infos, "seeds": args.seeds,
                  "tribe_a": args.tribe_a, "tribe_b": args.tribe_b, "max_turns": max_turns, "k": args.k,
                  "worlds": args.worlds, "fog_critic": str(args.fog_critic),
                  "search": "f3: champion reply model, two-ply, fog critic mix, terminal=critic (100, -30), "
                            "replay_missing=stop, replan_on=decisions, max_replans 8",
                  "map_preset": MAP_PRESET, "mode": "might", "label": "polybots diagnostic (not canonical)"}
        cfg_path = args.out / "config.json"
        if cfg_path.exists():
            old = json.loads(cfg_path.read_text())
            for key in ("sha256_a", "sha256_b", "tribe_a", "tribe_b", "max_turns", "k", "worlds"):
                if old.get(key) != config[key]:
                    raise SystemExit(f"{cfg_path}: {key} is {old.get(key)!r} there, {config[key]!r} here; "
                                     "use another --out")
        else:
            cfg_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
        ef = pe.import_engine()
        pe.use_rule_ids(None)
        game = pe.EngineGame(pe.make_batch(ef, BOARD_SIZE), ef)
        rows = read_rows_file(shard_path) if shard_path.exists() else []
        with open(shard_path, "a") as fh:
            for n, (seed, seat_a) in enumerate(todo, 1):
                row = play_one(pe, game, seats, seed, seat_a, TRIBES[args.tribe_a], TRIBES[args.tribe_b], max_turns)
                fh.write(json.dumps(row, sort_keys=True) + "\n")
                fh.flush()
                rows.append(row)
                s = summarize(rows)
                print(f"[{n}/{len(todo)}] seed {seed} A seat {seat_a}: {row['outcome_a']} after "
                      f"{row['turns_seat1']}/{row['turns_seat2']} turns, {row['duration_seconds']:.1f}s "
                      f"(A {row['search_a'].get('seconds')}s, B {row['search_b'].get('seconds')}s) | "
                      f"A win {s['a_win_rate']:.3f} score {s['a_score']}", flush=True)
    finally:
        for c in seats.values():
            c.close()


def read_rows_file(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


if __name__ == "__main__":
    main()
