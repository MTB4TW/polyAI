#!/usr/bin/env python
"""Recover every human move from the live bot's saved states into behaviour-cloning shards, in one command.

    PYTHONPATH=$HOME/engine-fast-patched POLYVISION_ENGINE=polybots POLYVISION_UNIT_STATUS=1 POLYVISION_POLYBOTS_EXTRA=1 \\
    POLYVISION_COMBAT_RULES_OFF=city_wall_mask,unit2_backtrack,village_capture_freeze,village_forced_moves,village_progress_moves \\
    POLYVISION_COMBAT_EXTRA_ACTIONS=BUILD_ROAD,DISBAND,BURN_FOREST,DESTROY,MAKE_VETERAN,HEAL_OTHERS,CONVERT \\
    nice -n 19 .venv/bin/python tools/human_recover.py --out runs/human_bc/s11_recovered

Method (tools/human_replay.py, per game): the latest snapshot's command list is the game's full history; it is
replayed on engine_fast from the earliest snapshot that engine_fast can load (a state does not hold the initial
board, so the history alone cannot be replayed from command 0), each recorded command matched byte for byte to one
legal engine move. Every later snapshot is checked against the replay; on a mismatch or an unmatched command the
replay restarts from the next snapshot (the snapshot chain is the fallback). Each human-to-move position is encoded
from the human's own view with the checkpoint's encoder and labelled with the policy slot of the human's move.

Output, all under --out (mode 600 files in a mode 700 folder; keep it under runs/, which git ignores):
  g_<hash>.npz    one shard per game with positions (tools/human_replay.py fields; tools/human_bc.py reads them)
  manifest.json   per game: index (order of its first saved state), hash, snapshots, board, human seat, Elo
                  (games.jsonl opponent_rating_before), won/lost, decisions, labelled, unlabelled reasons, replay
                  counts; totals; the checkpoint and its environment version.

Idempotent and resumable: the manifest is rewritten after every game, and a game whose snapshot files (names and
sizes) and checkpoint are unchanged is skipped; a new state for a game rebuilds only that game; another checkpoint
environment version rebuilds everything (--rebuild forces it). Games are named by index and a sha256 prefix of the
game id only: no game ids, account ids or user names are written or printed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import human_replay as hr  # noqa: E402

MANIFEST_SCHEMA = "human_recover_v1"
DEFAULT_MODEL = REPO_ROOT / "runs/init/coach_s11_1500k/model_checkpoint_1500000.cleanrl_model"


def game_hash(game_key: str) -> str:
    return hashlib.sha256(game_key.encode()).hexdigest()[:12]


def first_ms(files: List[str]) -> int:
    """The earliest `<ms>_<hash>.bin` timestamp of a game's files (unknown names sort last)."""
    out = []
    for f in files:
        head = Path(f).name.split("_")[0]
        if head.isdigit() and len(head) >= 10:
            out.append(int(head))
    return min(out) if out else 1 << 62


def fingerprint(files: List[str]) -> str:
    h = hashlib.sha256()
    for f in sorted(files):
        try:
            size = os.path.getsize(f)
        except OSError:
            size = -1
        h.update(f"{Path(f).name}:{size}\n".encode())
    return h.hexdigest()[:16]


def order_games(games: Dict[str, List[str]]) -> List[str]:
    """Game keys in the order of their first saved state: a new game gets the next index, old indexes stay."""
    return sorted(games, key=lambda k: (first_ms(games[k]), game_hash(k)))


def _write_json(path: Path, obj) -> None:
    tmp = path.with_name(f".{path.name}.partial")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n")
    os.replace(tmp, path)


def _load_manifest(path: Path) -> dict:
    try:
        m = json.loads(path.read_text())
        return m if m.get("schema") == MANIFEST_SCHEMA else {}
    except (OSError, ValueError):
        return {}


def summarize(entries: List[dict]) -> dict:
    """Totals over the per-game entries (the manifest's top level)."""
    reasons: Counter = Counter()
    replay: Counter = Counter()
    kinds: Counter = Counter()
    for e in entries:
        reasons.update(e.get("unlabelled_reasons") or {})
        replay.update(e.get("replay") or {})
        kinds.update(e.get("labelled_by_kind") or {})
    # label rate per move kind: labelled / (labelled + unlabelled reasons that name the kind, e.g. not_translated:Build)
    missed: Counter = Counter()
    for r, n in reasons.items():
        if ":" in r:
            missed[r.split(":", 1)[1]] += n
    by_kind = {k: {"labelled": kinds.get(k, 0), "unlabelled": missed.get(k, 0),
                   "label_rate": round(kinds.get(k, 0) / (kinds.get(k, 0) + missed.get(k, 0)), 4)}
               for k in sorted(set(kinds) | set(missed), key=lambda k: -(kinds.get(k, 0) + missed.get(k, 0)))}
    decisions = sum(int(e.get("decisions") or 0) for e in entries)
    labelled = sum(int(e.get("labelled") or 0) for e in entries)
    with_pos = [e for e in entries if e.get("labelled")]
    elos = [e["elo"] for e in with_pos if isinstance(e.get("elo"), (int, float))]
    human_cmds = int(replay.get("human_commands", 0))
    return {"games": len(entries), "games_with_positions": len(with_pos), "human_decisions": decisions,
            "labelled": labelled, "labelled_fraction": round(labelled / decisions, 4) if decisions else None,
            "positions_from_won_games": sum(int(e["labelled"]) for e in with_pos if e.get("won")),
            "elo_min": min(elos) if elos else None, "elo_max": max(elos) if elos else None,
            "positions_elo_1500_plus": sum(int(e["labelled"]) for e in with_pos
                                           if isinstance(e.get("elo"), (int, float)) and e["elo"] >= 1500),
            "unlabelled_reasons": dict(reasons.most_common()), "label_rate_by_kind": by_kind,
            "memory_resets": sum(int(e.get("memory_resets") or 0) for e in entries),
            "replay": dict(sorted(replay.items())), "human_commands_replayed": human_cmds}


def recover(args, labeler_factory: Optional[Callable[[], object]] = None, engine=None,
            recover_game: Callable = hr.recover_real_game, log=print) -> dict:
    """Build or refresh the shards and manifest under args.out. `labeler_factory`/`engine`/`recover_game` are
    injectable (tests); by default the checkpoint's Labeler is started on the first game that needs labelling."""
    out = Path(args.out)
    hr.make_private_dir(out)
    os.chmod(out, 0o700)
    mpath = out / "manifest.json"
    old = {} if args.rebuild else _load_manifest(mpath)
    games = hr.discover_real_games(Path(args.states_dir) if args.states_dir else None,
                                   Path(args.unreadable_dir) if args.unreadable_dir else None)
    facts = hr.game_facts(Path(args.log), args.bot_account) if args.log else {}
    keys = order_games(games)
    if args.max_games:
        keys = keys[:args.max_games]

    state = {"labeler": None, "ef": engine, "pe": None}

    def labeler():
        if state["labeler"] is None:
            t0 = time.time()
            state["labeler"] = labeler_factory() if labeler_factory else hr.Labeler(args.model)
            log(f"[recover] encoder ready in {time.time() - t0:.1f}s "
                f"(environment {getattr(state['labeler'], 'environment_version', '?')})", flush=True)
        return state["labeler"]

    # The checkpoint's environment version decides whether old shards are reusable: read it from the sidecar
    # (no JVM) and compare with what the manifest recorded.
    model = str(Path(args.model).resolve()) if args.model else None
    side = Path(str(args.model) + ".action_interface.json") if args.model else None
    env_version = json.loads(side.read_text()).get("phase1_environment_version") if side and side.exists() else None
    reusable = bool(old) and old.get("checkpoint_environment_version") == env_version \
        and old.get("checkpoint") == model and bool(old.get("keep_passive_games")) == bool(args.keep_passive_games)
    old_games = {g["hash"]: g for g in old.get("per_game", [])} if reusable else {}
    if old and not reusable:
        log("[recover] checkpoint or settings changed: rebuilding every game", flush=True)
    if not reusable:
        for p in out.glob("g_*.npz"):
            p.unlink()

    entries: List[dict] = []
    t_start = time.time()
    built = cached = 0

    def manifest(done: bool) -> dict:
        tot = summarize(entries)
        return {"schema": MANIFEST_SCHEMA, "complete": done, "checkpoint": model,
                "checkpoint_environment_version": env_version,
                "keep_passive_games": bool(args.keep_passive_games),
                "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "method": "latest snapshot's full command history, replayed from the earliest loadable snapshot; "
                          "snapshot chain as the fallback after a mismatch (tools/human_replay.py)",
                "weight_formula_stored": "clip(10**((elo-1500)/400), 0.25, 4) * (1.0 if won else 0.5)",
                "games_found": len(games), **tot, "per_game": entries}

    for idx, key in enumerate(keys):
        files = games[key]
        h = game_hash(key)
        fp = fingerprint(files)
        shard = f"g_{h}.npz"
        prev = old_games.get(h)
        if prev and prev.get("fingerprint") == fp and (not prev.get("labelled") or (out / shard).exists()):
            entries.append({**prev, "index": idx})
            cached += 1
            log(f"[recover] {idx + 1}/{len(keys)} game #{idx} {h}: unchanged ({prev.get('labelled', 0)} positions)",
                flush=True)
            continue
        t0 = time.time()
        if state["pe"] is None and engine is None:
            from pol_env.Tribes.py import polybots_env as pe
            state["pe"] = pe
        lab = labeler()
        if state["ef"] is None:
            os.environ.pop("POLYVISION_POLYBOTS_ENGINE_MODULE", None)
            state["ef"] = state["pe"].import_engine()
        meta = {"schema": hr.SCHEMA, "format": "kevinz_distill_v1 fields + weight, elo, won, cmd, source",
                "label": "human imitation (one-hot on the human's slot), Elo- and result-weighted",
                "checkpoint": model, "game_hash": h, "game_index": idx,
                "built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        if lab is not None:
            meta.update(phase1_environment_version=getattr(lab, "environment_version", env_version),
                        action_catalog_fingerprint=getattr(lab, "catalog_fingerprint", None),
                        encoder_horizon=getattr(lab, "horizon", None))
        writer = hr.HumanShardWriter(out, 1 << 30, meta, name=shard)
        rep, gstats, snaps = recover_game(state["ef"], state["pe"], lab, key, files, hr.facts_for(facts, key),
                                          args.bot_account, writer, args.keep_passive_games, report_key=h)
        if (out / shard).exists() and not writer.pos["obs"]:
            (out / shard).unlink()  # an older shard of this game that now has no positions
        writer.flush()
        built += 1
        reasons = {k: v for k, v in rep.reasons.items() if not k.startswith("replay:")}
        n_cmds = max((s.n for s in snaps), default=0)
        entry = {"index": idx, "hash": h, "fingerprint": fp, "snapshots": len(files),
                 "snapshots_readable": len(snaps), "commands": n_cmds,
                 "commands_before_first_snapshot": int(gstats.get("commands_before_first_snapshot", 0)),
                 "board": rep.size, "human_seat": rep.human_seat, "elo": rep.elo, "elo_source": rep.elo_source,
                 "won": rep.won, "weight": round(rep.weight, 4), "decisions": rep.decisions,
                 "labelled": rep.labelled, "label_rate": round(rep.labelled / rep.decisions, 4) if rep.decisions else None,
                 "unlabelled_reasons": reasons, "labelled_by_kind": dict(getattr(rep, "labelled_kinds", {}) or {}),
                 "memory_resets": int(getattr(rep, "memory_resets", 0) or 0),
                 "replay": dict(gstats), "note": rep.note,
                 "shard": shard if (out / shard).exists() else None}
        entries.append(entry)
        _write_json(mpath, manifest(False))
        log(f"[recover] {idx + 1}/{len(keys)} game #{idx} {h}: {rep.labelled}/{rep.decisions} labelled "
            f"({len(snaps)} states, elo {rep.elo}, human {'won' if rep.won else 'lost' if rep.won is False else '?'}) "
            f"{time.time() - t0:.1f}s{' ' + rep.note if rep.note else ''}", flush=True)
    for p in out.glob("g_*.npz"):  # games no longer listed (or cut by --max-games)
        if p.name not in {e.get("shard") for e in entries}:
            p.unlink()
    m = manifest(True)
    _write_json(mpath, m)
    if state["labeler"] is not None and labeler_factory is None:
        try:
            state["labeler"].encoder.wrapper.close()
        except Exception:  # noqa: BLE001
            pass
    log(f"[recover] done in {time.time() - t_start:.0f}s: {built} game(s) rebuilt, {cached} unchanged; "
        f"{m['labelled']}/{m['human_decisions']} human decisions labelled ({m['labelled_fraction']}) "
        f"from {m['games_with_positions']} games", flush=True)
    return m


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, required=True, help="shard folder under runs/ (git-ignored), e.g. runs/human_bc/s11_recovered")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="checkpoint whose encoder labels the positions")
    p.add_argument("--states-dir", default=str(hr.STATE_ROOT / "states"), help="'' to skip")
    p.add_argument("--unreadable-dir", default=str(hr.STATE_ROOT / "unreadable"), help="'' to skip")
    p.add_argument("--log", default=str(hr.STATE_ROOT / "games.jsonl"), help="the bot's games.jsonl (Elo, results)")
    p.add_argument("--bot-account", default=hr.BOT_ACCOUNT_ID)
    p.add_argument("--keep-passive-games", action="store_true", help="keep games where the human only ended turns")
    p.add_argument("--rebuild", action="store_true", help="ignore the manifest and rebuild every game")
    p.add_argument("--max-games", type=int, default=0, help="only the first N games (by first saved state); 0 = all")
    args = p.parse_args(argv)
    out = args.out.resolve()
    if REPO_ROOT in out.parents and (REPO_ROOT / "runs") not in out.parents:
        p.error("--out inside the repository must be under runs/ (git-ignored): shards hold other players' games")
    return args


def main(argv=None):
    m = recover(parse_args(argv))
    brief = {k: m[k] for k in ("games", "games_with_positions", "human_decisions", "labelled", "labelled_fraction",
                               "positions_from_won_games", "positions_elo_1500_plus", "unlabelled_reasons")}
    print(json.dumps(brief, indent=1))
    return m


if __name__ == "__main__":
    main()
