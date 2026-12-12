#!/usr/bin/env python
"""Human games as Elo-weighted imitation examples for a polybots checkpoint (behaviour cloning on human moves).

    PYTHONPATH=$HOME/engine-fast-patched .venv/bin/python tools/human_replay.py --out runs/human_bc/latest

Two sources of human games, both replayed move by move on polybots-engine (engine_fast):

  A. play-page records (tools/play_polybots.py, record_version human_game_polybots_v1, outputs/human_games_polybots):
     reset(seed, tribes, map 1, Might) and step the recorded legal-move indices (deterministic; each recorded move
     row is checked against the engine's row at that index).
  B. real multiplayer games: the backend's state bytes that tools/real_game_bot.py keeps
     (~/.local/state/polyai-bot/states/<game>/<ncommands>.bin, and the older unreadable/<game8>_<hash>.bin). A state
     holds the CURRENT game and its command history, not the start: truncating its command list does not rewind it,
     and engine_fast's map generator does not reproduce the real game's map from its seeds. So a game is replayed
     forward from its earliest snapshot that engine_fast can play (the bot's or the human's account to move:
     Batch.load, export_state, import_state), each later command recovered as the one legal move whose
     `Batch.command` bytes equal the recorded bytes. Commands of player 255 (Nature) are the engine's own and are
     skipped. Every later snapshot the replay reaches is compared with the replayed game (the mover's legal moves
     and view); on a mismatch, or a command with no unique match, the replay restarts from the next snapshot.
     Positions before the first snapshot are lost: keep every state (real_game_bot writes one per command count).

These state files hold the whole game, fog included: they are private (mode 600), never committed or uploaded, and
nothing here prints their contents. A human position is encoded from the HUMAN's own view only (the engine's view of
the player to move, as Batch.load gives that player) and the policy's own translation and encoding of that view
(tools/arena_bot.translate, the checkpoint's wrapper, the extra inputs with the human seat's own memory). Only
positions where the human is to move are recorded: the bot's own moves are replayed but never become examples.

Label: the engine move the human played -> its translated legal action j (arena_index) -> the policy slot whose
global id maps to j (the inverse of polybots_env.PolicySeat._move). Moves the adapter cannot express (or that the
wrapper hides, such as village captures it defers to END_TURN) get no label; they are still applied and counted by
reason. Weight per position: clip(10 ** ((elo - 1500) / 400), 0.25, 4) * (1.0 if that player won else 0.5), with
the opponent's Elo from the bot's games.jsonl game_summary facts (opponent_rating_before, else the rating the game
list showed, else 1500; play-page games --play-page-elo, default 1500).

Shards: the tools/kevinz_distill format (generate.SHARD_FIELDS) with teacher = one-hot on the human's slot (value =
outcome, unexpressed = 0, role = 2: human), plus per position `weight` f32, `elo` f32, `won` i8, `cmd` i32 (the
command / move number in its game, to find the raw state again), `source` i8 (0 play page, 1 real game). Written
compressed under runs/human_bc/ (gitignored), mode 600, with stats.json (counts, unlabelled reasons) and games.json.
The raw states and records stay where they are: rebuild the shards from them whenever the encoding changes.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import struct
import sys
import time
import zlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SCHEMA = "human_bc_v1"
DEFAULT_MODEL = REPO_ROOT / "runs/play/allfeat_1m/model_checkpoint_1000000.cleanrl_model"
STATE_ROOT = Path("~/.local/state/polyai-bot").expanduser()
PLAY_PAGE_DIR = REPO_ROOT / "outputs/human_games_polybots"
BOT_ACCOUNT_ID = "03dbe843-0405-40f0-9e8d-39fd9630706a"  # polyAI#7317 (as tools/real_game_bot.BOT_ACCOUNT_ID)
NATURE = 255  # the player byte of Nature's commands (the engine plays Nature itself)
BOARD_SIZES = (11, 14, 16, 18)  # tried in this order when loading a state
POLICY_BOARD = 11  # the checkpoint's board: other sizes are replayed (checked) but not encoded
FORBIDDEN_SEEDS = (range(101, 601), range(1001, 1361), range(20000, 30000))  # held-out map seeds: never replayed
HUMAN_ROLE = 2  # role field: 0 teacher, 1 student (kevinz_distill), 2 human
SOURCE_PLAY_PAGE, SOURCE_REAL = 0, 1
MAX_DECISIONS_PER_TURN = 200

# Payload bytes after the u16 kind of each serialized command (the backend's command list; from the probes that
# matched every recorded command of the saved states against Batch.command).
COMMAND_PAYLOAD = {}
for _k in (15, 20, 22):
    COMMAND_PAYLOAD[_k] = 1
for _k in (8, 28):
    COMMAND_PAYLOAD[_k] = 3
COMMAND_PAYLOAD[35] = 4
for _k in (3, 4, 9, 10, 13, 14, 17, 18, 21, 24, 25, 26, 33, 36, 37, 38):
    COMMAND_PAYLOAD[_k] = 9
for _k in (27, 29, 30, 32):
    COMMAND_PAYLOAD[_k] = 10
for _k in (1, 5, 11, 16, 39):
    COMMAND_PAYLOAD[_k] = 11
COMMAND_PAYLOAD[7] = 13
for _k in (2, 6):
    COMMAND_PAYLOAD[_k] = 21


def position_weight(elo: Optional[float], won: bool) -> float:
    """clip(10 ** ((elo - 1500) / 400), 0.25, 4) * (1.0 if the player won else 0.5); no Elo counts as 1500."""
    e = 1500.0 if elo is None else float(elo)
    return float(np.clip(10.0 ** ((e - 1500.0) / 400.0), 0.25, 4.0) * (1.0 if won else 0.5))


def seed_forbidden(seed: int) -> bool:
    return any(int(seed) in r for r in FORBIDDEN_SEEDS)


# --- the backend's state bytes ----------------------------------------------------------------------------------

def parse_commands(state: bytes, n: int) -> Optional[List[bytes]]:
    """The game's n recorded commands (each u16 kind + payload, without the 4-byte rules version that
    Batch.command puts first), found by scanning from the end for a u16 count == n followed by n well-formed
    commands and the u16 count of queued actions. None if not found."""
    w = state[4:]
    for p in range(len(w) - 2, 0, -1):
        if struct.unpack_from("<H", w, p)[0] != n:
            continue
        q, out = p + 2, []
        for _ in range(n):
            if q + 2 > len(w):
                break
            k = struct.unpack_from("<H", w, q)[0]
            if k not in COMMAND_PAYLOAD or q + 2 + COMMAND_PAYLOAD[k] > len(w):
                break
            out.append(bytes(w[q:q + 2 + COMMAND_PAYLOAD[k]]))
            q += 2 + COMMAND_PAYLOAD[k]
        if len(out) != n or q + 2 > len(w):
            continue
        queued = struct.unpack_from("<H", w, q)[0]
        if (queued == 0 and q + 2 + 5 == len(w)) or queued > 0:
            return out
    return None


@dataclass
class Snapshot:
    path: str
    n: int                 # commands in the game so far
    size: int
    bot_seat: int
    mover_account: Optional[str]  # the account engine_fast plays this state for (None: nobody we know is to move)
    status: int            # for the bot's account
    commands: Optional[List[bytes]]
    data: bytes = field(repr=False, default=b"")
    winner: int = 0        # an ended game's winning seat (0: not ended, or no winner)


def load_state(ef, data: bytes, account: str, sizes=BOARD_SIZES):
    """(batch, size, seat, n) for the first board size engine_fast reads the state with, or None."""
    for s in sizes:
        b = ef.Batch(games=1, size=s)
        try:
            seat, n = b.load(0, data, account)
        except Exception:  # noqa: BLE001
            continue
        return b, s, int(seat), int(n)
    return None


def read_snapshot(ef, path: str, bot_account: str, human_account: Optional[str]) -> Optional[Snapshot]:
    data = Path(path).read_bytes()
    got = load_state(ef, data, bot_account)
    if got is None:
        return None
    b, size, seat, n = got
    status = int(np.asarray(b.status())[0])
    mover = bot_account if status == 1 else None
    if mover is None and human_account:
        try:
            hb = ef.Batch(games=1, size=size)
            hb.load(0, data, human_account)
            if int(np.asarray(hb.status())[0]) == 1:
                mover = human_account
        except Exception:  # noqa: BLE001
            pass
    winner = int(np.asarray(b.winner())[0]) if status == 2 else 0
    return Snapshot(path, n, size, seat, mover, status, parse_commands(data, n), data, winner)


# --- games.jsonl: who played, their Elo, the result ---------------------------------------------------------------

def game_facts(log_path: Path, bot_account: str = BOT_ACCOUNT_ID) -> Dict[str, dict]:
    """game id -> {human_account, elo, elo_source, result (the bot's: win/loss/draw), opponent} from the last
    game_summary of each game in the bot's log."""
    out: Dict[str, dict] = {}
    if not log_path.exists():
        return out
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("event") != "game_summary" or not r.get("game"):
            continue
        facts = r.get("facts") or {}
        human = None
        for p in (r.get("summary") or {}).get("participators") or []:
            uid = str(p.get("userId", ""))
            if uid and uid != bot_account and uid != "00000000-0000-0000-0000-000000000000":
                human = uid
        prev = out.get(str(r["game"]), {})
        elo, src = facts.get("opponent_rating_before"), "opponent_rating_before"
        if not isinstance(elo, (int, float)):
            elo, src = facts.get("opponent_rating"), "opponent_rating"
        if not isinstance(elo, (int, float)):
            elo, src = prev.get("elo"), prev.get("elo_source", "default_1500")
        out[str(r["game"])] = {"human_account": human or prev.get("human_account"), "elo": elo,
                               "elo_source": src if elo is not None else "default_1500",
                               "result": facts.get("result", prev.get("result")),
                               "opponent": facts.get("opponent", prev.get("opponent")),
                               "opponent_tribe": facts.get("opponent_tribe", prev.get("opponent_tribe"))}
    return out


def facts_for(facts: Dict[str, dict], game: str) -> dict:
    if game in facts:
        return facts[game]
    hits = [g for g in facts if g.startswith(game) or game.startswith(g)]
    return facts[hits[0]] if len(hits) == 1 else {}


def discover_real_games(states_dir: Path, unreadable_dir: Optional[Path]) -> Dict[str, List[str]]:
    """game key -> its snapshot files: states/<game>/*.bin, and unreadable/<game8>_*.bin (key: the 8-char prefix,
    merged into a states/ game whose id starts with it)."""
    games: Dict[str, List[str]] = {}
    if states_dir and states_dir.is_dir():
        for d in sorted(p for p in states_dir.iterdir() if p.is_dir()):
            files = sorted(glob.glob(str(d / "*.bin")))
            if files:
                games[d.name] = files
    if unreadable_dir and unreadable_dir.is_dir():
        for f in sorted(glob.glob(str(unreadable_dir / "*.bin"))):
            pre = Path(f).name.split("_")[0]
            key = next((g for g in games if g.startswith(pre)), pre)
            games.setdefault(key, []).append(f)
    return games


# --- one human decision -------------------------------------------------------------------------------------------

@dataclass
class Decision:
    """The human to move: their own view (an arena turn), the engine move they played, where it is in the game."""
    turn: object
    index: int
    turns_ended: int
    cmd: int
    seat: int
    round: int
    gap: bool = False  # the first human decision after a stretch of the game the replay could not follow


class _SlotGame:
    """An imported or reset slot read the way pol_env.Tribes.py.polybots_env.EngineGame reads it."""

    def __init__(self, pe, ef, batch):
        self.pe, self.ef, self.batch = pe, ef, batch
        self.game = pe.EngineGame(batch, ef)

    def fresh_turn(self):
        self.game._turn = self.game._other = None
        self.game.snapshot_ids()
        return self.game.turn()

    def mover(self) -> int:
        return int(self.fresh_turn().scalars[0])

    def turn_scalar(self, turn) -> int:
        return int(turn.scalars[list(turn.names["scalar_fields"]).index("turn")])

    def match(self, command: bytes) -> List[int]:
        offsets, _ = self.batch.moves()
        nl = int(offsets[1] - offsets[0])
        return [i for i in range(nl) if bytes(self.batch.command(0, i))[4:] == command]

    def step(self, index: int):
        applied = np.asarray(self.batch.step(np.array([int(index)], dtype=np.int32)))
        if int(applied[0]) != 1:
            raise RuntimeError(f"engine rejected move {index}")
        self.game._turn = self.game._other = None


def replay_real_game(ef, pe, snapshots: List[Snapshot], human_seat: int, stats: Counter,
                     decisions_out: Optional[list] = None) -> Iterator[Decision]:
    """Replay one real game forward from its snapshots, yielding the human's decisions (see the module doc)."""
    snapshots = sorted(snapshots, key=lambda s: s.n)
    with_cmds = [s for s in snapshots if s.commands is not None]
    if not with_cmds:
        stats["game_no_command_list"] += 1
        return
    master = max(with_cmds, key=lambda s: s.n).commands
    for s in with_cmds:
        if s.commands != master[:s.n]:
            stats["snapshot_history_differs"] += 1  # a stale or forked state: its own list wins up to its n
    starts = [s for s in snapshots if s.mover_account is not None]
    by_n = {s.n: s for s in starts}
    if not starts:
        stats["game_no_playable_snapshot"] += 1
        return
    k_done = -1  # commands below this index have been replayed (or skipped)
    for start in starts:
        if start.n <= k_done:
            continue
        b = ef.Batch(games=1, size=start.size)
        b.load(0, start.data, start.mover_account)
        js = b.export_state(0)
        r = pe.make_batch(ef, start.size)
        r.import_state(0, js)
        g = _SlotGame(pe, ef, r)
        if g.game.status != pe.STATUS_PLAYING:
            stats["import_refused"] += 1
            continue
        stats["replay_segments"] += 1
        own = start.commands
        cmds = master if own is None or master[:len(own)] == own else own  # a forked history: its own list
        k = start.n
        if k_done < 0:
            stats["commands_before_first_snapshot"] += start.n
        gap = k_done >= 0 and start.n > k_done + 1  # commands between the last segment and this one were skipped
        while k < len(cmds):
            if k in by_n and k != start.n:  # a later snapshot: does the replay agree with it?
                snap = by_n[k]
                chk = ef.Batch(games=1, size=snap.size)
                chk.load(0, snap.data, snap.mover_account)
                if g.game.playing() and np.array_equal(np.asarray(chk.moves()[1]), np.asarray(r.moves()[1])) \
                        and np.array_equal(np.asarray(chk.views()[0]), np.asarray(r.views()[0])):
                    stats["snapshot_checks_ok"] += 1
                else:
                    stats["snapshot_checks_failed"] += 1
                    break  # restart from that snapshot
            c = cmds[k]
            if c[2] == NATURE:
                stats["commands_nature_skipped"] += 1
                k += 1
                continue
            if not g.game.playing():
                stats["replay_stopped_not_playing"] += 1
                break
            turn = g.fresh_turn()
            mover = int(turn.scalars[0])
            if c[2] != mover:
                stats["replay_stopped_wrong_player"] += 1
                break
            hits = g.match(c)
            if len(hits) != 1:
                kind = struct.unpack_from("<H", c)[0]
                stats[f"replay_stopped_{'no_unique_match' if hits else 'no_match'}:kind{kind}"] += 1
                break
            tn = g.turn_scalar(turn)
            if mover == human_seat:
                stats["human_commands"] += 1
                yield Decision(turn, hits[0], tn, k, mover, tn, gap)
                gap = False
            else:
                stats["bot_commands"] += 1
            g.step(hits[0])
            stats["commands_replayed"] += 1
            k += 1
        k_done = max(k_done, k - 1) if k > start.n else k_done
        if k >= len(cmds):
            stats["segments_to_end"] += 1
            if not g.game.playing() and decisions_out is not None:
                decisions_out.append(("final_status", g.game.status, g.game.winner()))
            break


def replay_play_page(pe, ef, record: dict, stats: Counter) -> Iterator[Decision]:
    """Replay one play-page record (reset + recorded indices), yielding the human's decisions."""
    batch = pe.make_batch(ef, int(record.get("size", POLICY_BOARD)))
    game = pe.EngineGame(batch, ef)
    game.reset(int(record["seed"]), [int(t) for t in record["tribes"]], int(record.get("map_preset", 1)),
               pe.MODE_MIGHT, int(record.get("action_limit", 3000)))
    human = int(record["human_seat"])
    fields = list(ef.MOVE_FIELDS)
    for m in record["moves"]:
        if not game.playing():
            stats["record_moves_after_end"] += 1
            break
        game._turn = game._other = None
        game.snapshot_ids()
        turn = game.turn()
        mover = game.mover()
        idx = int(m["index"])
        if mover != int(m["seat"]) or not 0 <= idx < len(turn.moves):
            stats["record_desync"] += 1
            break
        row = dict(zip(fields, (int(v) for v in turn.moves[idx])))
        if m.get("move") and any(int(m["move"][k]) != row[k] for k in fields if k in m["move"]):
            stats["record_desync"] += 1
            break
        if mover == human:
            stats["human_commands"] += 1
            yield Decision(turn, idx, int(game.turns_ended[mover]), int(m["n"]), mover,
                           int(turn.scalars[list(turn.names["scalar_fields"]).index("turn")]))
        else:
            stats["bot_commands"] += 1
        game.play(idx)
        stats["commands_replayed"] += 1


# --- labelling ------------------------------------------------------------------------------------------------------

class Labeler:
    """The checkpoint's encoder: a human decision -> (encoded position, slot of the human's move) or a reason."""

    def __init__(self, model_path: Path):
        from pol_env.Tribes.py import polybots_env as pe
        from pol_env.Tribes.py.environment_contract import read_checkpoint_metadata
        from tools.evaluate_combat import clear_training_only_environment, environment_settings

        self.pe = pe
        self.model_path = Path(model_path).resolve()
        if not Path(str(self.model_path) + ".action_interface.json").exists():
            raise SystemExit(f"checkpoint sidecar missing: {self.model_path}.action_interface.json")
        for key in (pe.RULES_ENV_VAR, pe.RULES_JSON_ENV_VAR):  # engine_fast plays the rules it carries
            os.environ.pop(key, None)
        self.meta = read_checkpoint_metadata(str(self.model_path))
        rules, horizon, max_legal = environment_settings(self.meta, "polytopia_2_15", 20)
        self.horizon = int(horizon)
        clear_training_only_environment(os.environ)
        os.environ.update({"POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1", "POLYVISION_FOG_MEMORY": "0"})
        self.ef = pe.import_engine()
        pe.use_rule_ids(None)
        self.encoder = pe.WrapperEncoder(pe.start_tribes_wrapper(rules=rules, max_turns=horizon,
                                                                 max_legal_actions=max_legal, meta=self.meta),
                                         turn_memo=None)
        env_meta = self.encoder.metadata(actor_mode=self.meta["actor_mode"],
                                         max_legal_actions=self.meta["max_legal_actions"])
        self.environment_version = env_meta["phase1_environment_version"]
        self.catalog_fingerprint = env_meta.get("action_catalog_fingerprint")

    def label(self, d: Decision, memory: dict):
        """(record dict, None) or (None, reason). `memory`: the human seat's extra-input memory for this game,
        updated at every decision (labelled or not), in order, as PolicySeat does."""
        pe, ab = self.pe, self.pe.ab
        turns = min(int(d.turns_ended), self.horizon - 1)
        tr = ab.translate(d.turn, turns)
        pe.attach_extra(self.encoder, tr, d.turn, turns, memory)
        kind = pe.move_kind(d.turn, d.index)
        if not tr.legal:
            return None, "no_translated_actions"
        enc = self.encoder.encode(tr.obs, tr.legal, turns)
        if not enc.valid.any():
            return None, "no_valid_slot"
        js = [j for j, a in enumerate(tr.arena_index) if int(a) == int(d.index)]
        if not js:
            return None, f"not_translated:{kind}"
        slots = np.flatnonzero(enc.valid)
        raws = np.array([enc.id_to_raw.get(int(enc.ids[s]), -1) for s in slots])
        hit = np.flatnonzero(np.isin(raws, js))
        if not len(hit):
            if kind == "Capture" and enc.queued:
                return None, "deferred_village_capture"
            return None, f"not_in_policy_actions:{kind}"
        teacher = np.zeros(len(slots), np.float32)
        teacher[hit] = 1.0 / len(hit)  # a move two slots stand for (rare) shares its mass
        return {"obs": np.asarray(enc.vec, np.float32), "ids": enc.ids[slots].astype(np.int32),
                "feats": enc.feats[slots].astype(np.float32), "teacher": teacher, "chosen": int(hit[0]),
                "turn": int(d.turns_ended), "round": int(d.round), "seat": int(d.seat), "cmd": int(d.cmd),
                "kind": kind, "multi_slot": int(len(hit) > 1)}, None


# --- shards ---------------------------------------------------------------------------------------------------------

POSITION_FIELDS = ("obs", "value", "unexpressed", "outcome", "seat", "role", "turn", "round", "game", "chosen",
                   "weight", "elo", "won", "cmd", "source")


class HumanShardWriter:
    """Positions -> compressed shards h0000.npz, h0001.npz, ... (`name`: one fixed file name instead, for a writer
    that flushes once, as tools/human_recover.py does per game). Each file is written to a hidden temporary name
    and renamed into place, so an interrupted build never leaves a truncated *.npz behind."""

    def __init__(self, out: Path, limit: int, meta: dict, name: Optional[str] = None):
        self.out, self.limit, self.meta, self.name = Path(out), int(limit), meta, name
        self.index = self.positions = 0
        self.files: List[str] = []
        self._reset()

    def _reset(self):
        self.pos = {k: [] for k in POSITION_FIELDS}
        self.legal = {"ids": [], "feats": [], "teacher": []}

    def add(self, row: dict):
        for k in self.pos:
            self.pos[k].append(row[k])
        for k in self.legal:
            self.legal[k].append(row[k])
        if len(self.pos["obs"]) >= self.limit:
            self.flush()

    def flush(self):
        n = len(self.pos["obs"])
        if n == 0:
            return
        counts = np.array([len(x) for x in self.legal["ids"]], np.int64)
        p = self.pos
        data = {"obs": np.stack(p["obs"]).astype(np.float32), "value": np.asarray(p["value"], np.float32),
                "unexpressed": np.asarray(p["unexpressed"], np.float32), "outcome": np.asarray(p["outcome"], np.int8),
                "seat": np.asarray(p["seat"], np.int8), "role": np.asarray(p["role"], np.int8),
                "turn": np.asarray(p["turn"], np.int16), "round": np.asarray(p["round"], np.int16),
                "game": np.asarray(p["game"], np.int32), "chosen": np.asarray(p["chosen"], np.int16),
                "legal_start": np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
                "ids": np.concatenate(self.legal["ids"]).astype(np.int32),
                "feats": np.concatenate(self.legal["feats"]).astype(np.float32),
                "teacher": np.concatenate(self.legal["teacher"]).astype(np.float32),
                "weight": np.asarray(p["weight"], np.float32), "elo": np.asarray(p["elo"], np.float32),
                "won": np.asarray(p["won"], np.int8), "cmd": np.asarray(p["cmd"], np.int32),
                "source": np.asarray(p["source"], np.int8), "meta": np.array(json.dumps(self.meta))}
        make_private_dir(self.out)
        path = self.out / (self.name if self.name else f"h{self.index:04d}.npz")
        tmp = self.out / f".{path.name}.partial"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as fh:
            np.savez_compressed(fh, **data)
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
        self.files.append(path.name)
        self.positions += n
        self.index += 1
        self._reset()


def make_private_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)
    for p in [path, *path.parents]:
        if p == REPO_ROOT / "runs" or p == REPO_ROOT or p == Path(p.anchor):
            break
        try:
            os.chmod(p, 0o700)
        except OSError:
            break


def game_number(key: str) -> int:
    return zlib.crc32(key.encode()) & 0x7FFFFFFF


# --- building ---------------------------------------------------------------------------------------------------------

@dataclass
class GameReport:
    key: str
    source: str
    size: int = 0
    human_seat: int = 0
    elo: Optional[float] = None
    elo_source: str = "default_1500"
    won: Optional[bool] = None
    weight: float = 0.0
    decisions: int = 0
    labelled: int = 0
    reasons: Dict[str, int] = field(default_factory=dict)
    note: str = ""
    memory_resets: int = 0
    labelled_kinds: Dict[str, int] = field(default_factory=dict)  # labelled positions by move kind


def _label_game(labeler: Optional[Labeler], decisions: Iterator[Decision], rep: GameReport, writer, source: int,
                outcome_fn, keep_passive: bool = False) -> None:
    memory: dict = {}
    reasons: Counter = Counter()
    rows = []
    for d in decisions:
        rep.decisions += 1
        if getattr(d, "gap", False):
            memory.clear()  # the extra inputs must not claim a history the replay skipped
            rep.memory_resets += 1
        if labeler is None:
            continue
        row, why = labeler.label(d, memory)
        if row is None:
            reasons[why] += 1
            continue
        rows.append(row)
    rep.reasons = dict(reasons)
    won = outcome_fn()
    rep.won = won
    rep.weight = position_weight(rep.elo, bool(won))
    outcome = 0 if won is None else (1 if won else -1)
    if rows and not keep_passive and all(r["kind"] == "EndTurn" for r in rows):
        # a human who only ended turns (a test of the play page, an abandoned game) would teach "end the turn"
        rep.note = f"skipped: the human only ended turns ({len(rows)} positions; --keep-passive-games keeps them)"
        rep.reasons = {**rep.reasons, "passive_game": len(rows)}
        return
    rep.labelled_kinds = dict(Counter(str(r.get("kind")) for r in rows))
    for row in rows:
        row.update(value=float(outcome), unexpressed=0.0, outcome=outcome, role=HUMAN_ROLE, game=game_number(rep.key),
                   weight=rep.weight, elo=float(1500.0 if rep.elo is None else rep.elo), won=int(bool(won)),
                   source=source)
        if writer is not None:
            writer.add(row)
        rep.labelled += 1


def recover_real_game(ef, pe, labeler: Optional[Labeler], key: str, files: List[str], f: dict, bot_account: str,
                      writer, keep_passive: bool = False, report_key: Optional[str] = None):
    """Replay one real game (its snapshot files) and label the human's decisions into `writer` (anything with
    .add(row); None to count only). `f`: its games.jsonl facts (facts_for). Returns (GameReport, replay stats,
    snapshots). The report's key, and the `game` number of its positions, come from `report_key` (default `key`):
    pass a hash to keep game ids out of the outputs."""
    rep = GameReport(report_key or key, "real_game", elo=f.get("elo"), elo_source=f.get("elo_source", "default_1500"))
    gstats: Counter = Counter()
    snaps = [s for s in (read_snapshot(ef, p, bot_account, f.get("human_account")) for p in files) if s]
    if not snaps:
        rep.note = "no readable state"
        return rep, gstats, snaps
    gstats["snapshots_unreadable"] += len(files) - len(snaps)
    rep.size = snaps[0].size
    rep.human_seat = 3 - snaps[0].bot_seat
    if rep.size != POLICY_BOARD:
        rep.note = f"board {rep.size}x{rep.size}: replayed, not encoded"
    final: list = []
    result = f.get("result")
    decisions = replay_real_game(ef, pe, snaps, rep.human_seat, gstats, final)

    def outcome_fn():
        if result in ("win", "loss", "draw"):
            return result == "loss"  # the bot's result: its loss is the human's win
        for item in final:
            if item[0] == "final_status" and item[2] > 0:
                return item[2] == rep.human_seat
        ended = [s.winner for s in snaps if s.status == 2 and s.winner > 0]
        if ended:
            return ended[-1] == rep.human_seat
        return None

    lab = labeler if rep.size == POLICY_BOARD else None
    _label_game(lab, decisions, rep, writer, SOURCE_REAL, outcome_fn, keep_passive)
    if not rep.decisions and not rep.note:
        last = max(snaps, key=lambda s: s.n)
        rep.note = (f"{len(snaps)} snapshot(s), latest at command {last.n}: no human move after the earliest "
                    "playable snapshot")
    rep.reasons = {**rep.reasons, **{f"replay:{k}": v for k, v in gstats.items()}}
    return rep, gstats, snaps


def build(args, labeler: Optional[Labeler] = None) -> dict:
    """Replay every source, label the human's decisions, write the shards and stats.json. `labeler`: one already
    started (its JVM) for this checkpoint, kept open; else one is started here and closed at the end."""
    os.environ.pop("POLYVISION_POLYBOTS_ENGINE_MODULE", None)
    own_labeler = labeler is None and not args.replay_only
    if args.replay_only:
        labeler = None
    elif labeler is None:
        labeler = Labeler(args.model)
    from pol_env.Tribes.py import polybots_env as pe
    ef = pe.import_engine()
    meta = {"schema": SCHEMA, "format": "kevinz_distill_v1 fields + weight, elo, won, cmd, source",
            "label": "human imitation (one-hot on the human's slot), Elo- and result-weighted",
            "checkpoint": str(args.model), "built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "weight_formula": "clip(10**((elo-1500)/400), 0.25, 4) * (1.0 if won else 0.5)",
            "role": {"2": "human"}, "source": {"0": "play page", "1": "real game"}}
    if labeler is not None:
        meta.update(phase1_environment_version=labeler.environment_version,
                    action_catalog_fingerprint=labeler.catalog_fingerprint, encoder_horizon=labeler.horizon)
    writer = None if (args.replay_only or args.out is None) else HumanShardWriter(args.out, args.shard_positions, meta)
    reports: List[GameReport] = []
    stats: Counter = Counter()

    # A. play-page records
    for path in sorted(glob.glob(str(Path(args.play_page_dir) / "*.json"))) if args.play_page_dir else []:
        rec = json.loads(Path(path).read_text(encoding="utf-8"))
        rep = GameReport(Path(path).stem, "play_page", int(rec.get("size", 0)), int(rec.get("human_seat", 0)),
                         args.play_page_elo, "play_page_elo" if args.play_page_elo is not None else "default_1500")
        reports.append(rep)
        if rec.get("record_version") != "human_game_polybots_v1":
            rep.note = f"skipped: record_version {rec.get('record_version')}"
            continue
        if seed_forbidden(int(rec["seed"])):
            rep.note = "skipped: held-out map seed"
            continue
        if rep.size != POLICY_BOARD:
            rep.note = f"skipped: board {rep.size}"
            continue
        outcome = rec.get("outcome")
        _label_game(labeler, replay_play_page(pe, ef, rec, stats), rep, writer, SOURCE_PLAY_PAGE,
                    lambda: True if outcome == "win" else (False if outcome == "loss" else None),
                    args.keep_passive_games)

    # B. real games
    facts = game_facts(Path(args.log), args.bot_account) if args.log else {}
    games = discover_real_games(Path(args.states_dir) if args.states_dir else None,
                                Path(args.unreadable_dir) if args.unreadable_dir else None)
    for key, files in sorted(games.items()):
        rep, gstats, _ = recover_real_game(ef, pe, labeler, key, files, facts_for(facts, key), args.bot_account,
                                           writer, args.keep_passive_games, report_key=key[:8])
        reports.append(rep)
        stats.update(gstats)
    if writer is not None:
        writer.flush()

    reasons_total: Counter = Counter()
    for r in reports:
        reasons_total.update({k: v for k, v in r.reasons.items() if not k.startswith("replay:")})
    decisions = sum(r.decisions for r in reports)
    labelled = sum(r.labelled for r in reports)
    summary = {**meta, "games": len(reports), "games_with_positions": sum(1 for r in reports if r.labelled),
               "human_decisions": decisions, "labelled": labelled,
               "labelled_fraction": round(labelled / decisions, 4) if decisions else None,
               "weighted_positions": round(sum(r.labelled * r.weight for r in reports), 3),
               "unlabelled_reasons": dict(reasons_total.most_common()), "replay": dict(stats),
               "shards": writer.files if writer is not None else [],
               "per_game": [r.__dict__ for r in reports]}
    if args.out is not None and not args.replay_only:
        make_private_dir(Path(args.out))
        for name, obj in (("stats.json", summary),):
            p = Path(args.out) / name
            p.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n")
            os.chmod(p, 0o600)
    if own_labeler:
        try:
            labeler.encoder.wrapper.close()
        except Exception:  # noqa: BLE001
            pass
    return summary


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, default=REPO_ROOT / "runs/human_bc/latest",
                   help="shard folder (keep it under runs/, which git ignores)")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="the checkpoint whose encoding is used")
    p.add_argument("--play-page-dir", default=str(PLAY_PAGE_DIR), help="'' to skip the play-page records")
    p.add_argument("--play-page-elo", type=float, default=None, help="Elo of play-page players (default 1500)")
    p.add_argument("--states-dir", default=str(STATE_ROOT / "states"), help="'' to skip")
    p.add_argument("--unreadable-dir", default=str(STATE_ROOT / "unreadable"), help="'' to skip")
    p.add_argument("--log", default=str(STATE_ROOT / "games.jsonl"), help="the bot's games.jsonl (Elo, results)")
    p.add_argument("--bot-account", default=BOT_ACCOUNT_ID)
    p.add_argument("--shard-positions", type=int, default=4000)
    p.add_argument("--keep-passive-games", action="store_true",
                   help="keep games in which every human move was EndTurn (skipped by default)")
    p.add_argument("--replay-only", action="store_true", help="replay and count, no encoder (no JVM), no shards")
    args = p.parse_args(argv)
    out = args.out.resolve() if args.out is not None else None
    if out is not None and not args.replay_only and REPO_ROOT in out.parents and (REPO_ROOT / "runs") not in out.parents:
        p.error("--out inside the repository must be under runs/ (git-ignored): shards hold other players' games")
    return args


def main(argv=None):
    args = parse_args(argv)
    summary = build(args)
    brief = {k: summary[k] for k in ("games", "games_with_positions", "human_decisions", "labelled",
                                     "labelled_fraction", "weighted_positions", "unlabelled_reasons", "shards")}
    brief["per_game"] = [{k: g[k] for k in ("key", "source", "size", "human_seat", "elo", "won", "weight",
                                            "decisions", "labelled", "note")} for g in summary["per_game"]]
    print(json.dumps(brief, indent=1, default=str))


if __name__ == "__main__":
    main()
