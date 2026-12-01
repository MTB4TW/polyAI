"""Their bots as an opponent seat: starts tools/kevinz_bot/server.py in their virtualenv and plays its turns.

    seat = KevinzSeat(KevinzClient("champion", size=11, search="studio"))
    index = seat.move(game)        # game: polybots_env.EngineGame on tools.kevinz_bot.engine

Bots (their weights/ folder, read at run time, never copied): champion (2x64 CNN, 519,267 parameters, with the
fog-of-war value head search uses), hero-1v1 (4x128, 1.97M, no fog value head, so no search), plato (3.2M hybrid
transformer). Plato T3 ships only in a browser format (plato.bin for their WebAssembly runner) and is not loaded.

Settings: KEVINZ_BOT_SRC (their clone, default ~/repos/kevinz-bot/src), KEVINZ_BOT_PYTHON (their venv's python,
default ~/repos/kevinz-bot/.venv/bin/python).
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np

from tools.kevinz_bot import engine as ke

SERVER = Path(__file__).resolve().parent / "server.py"
BOTS = {"champion": "weights/champion/final.npz", "hero-1v1": "weights/hero-1v1/final.npz",
        "plato": "weights/plato/final.npz"}
SEARCHABLE = {"champion"}  # the only one whose value head was fitted on the fog-of-war view


def python_path() -> Path:
    return Path(os.environ.get("KEVINZ_BOT_PYTHON", str(Path.home() / "repos/kevinz-bot/.venv/bin/python"))).expanduser()


def checkpoint_path(bot: str) -> Path:
    if bot in BOTS:
        return ke.source_dir() / BOTS[bot]
    p = Path(bot).expanduser()
    if p.suffix == ".npz" and p.exists():
        return p
    raise SystemExit(f"unknown bot {bot!r}: one of {sorted(BOTS)} or a path to their .npz")


def parse_spec(spec: str) -> dict:
    """'champion', 'champion+search', 'hero-1v1', 'plato', with optional ':lanes=8:replies=16:sample'."""
    parts = spec.split(":")
    name, opts = parts[0], {}
    search = name.endswith("+search")
    name = name.removesuffix("+search")
    for p in parts[1:]:
        k, _, v = p.partition("=")
        opts[k] = int(v) if v else True
    return {"bot": name, "search": "studio" if search else "off", **opts}


class KevinzClient:
    """One server process (one bot, one board size)."""

    def __init__(self, bot: str = "champion", size: int = 11, search: str = "off", max_turns: int = 200,
                 lanes: Optional[int] = None, replies: Optional[int] = None, sample: bool = False,
                 no_peace: bool = False):
        if search != "off" and Path(bot).name not in SEARCHABLE and bot not in SEARCHABLE:
            raise SystemExit(f"{bot}: their search needs a fog-of-war value head, which only the champion has")
        self.bot, self.size, self.search = bot, int(size), search
        self.path = checkpoint_path(bot)
        py = python_path()
        if not py.exists():
            raise SystemExit(f"their virtualenv is not at {py}: see docs/kevinz-bot.md, or set KEVINZ_BOT_PYTHON")
        cmd = [str(py), "-I", str(SERVER), "--checkpoint", str(self.path), "--size", str(self.size), "--search",
               search, "--max-turns", str(int(max_turns))]
        if lanes:
            cmd += ["--lanes", str(int(lanes))]
        if replies:
            cmd += ["--replies", str(int(replies))]
        if sample:
            cmd.append("--sample")
        if no_peace:
            cmd.append("--no-peace")
        env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "POLYVISION", "WANDB"))}
        env.setdefault("JAX_PLATFORMS", "cpu")
        env.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr,
                                     cwd=str(ke.source_dir()), env=env)
        self.turns, self.seconds, self.errors = 0, 0.0, 0

    def label(self) -> str:
        return f"{self.bot}{'+search' if self.search != 'off' else ''}"

    def _send(self, payload: bytes):
        from tools.kevinz_bot.server import write_frame
        write_frame(self.proc.stdin, payload)

    def _recv(self) -> bytes:
        from tools.kevinz_bot.server import read_frame
        frame = read_frame(self.proc.stdout)
        if frame is None:
            raise RuntimeError(f"their policy server ({self.label()}) exited with {self.proc.poll()}")
        return frame

    def turn(self, state: dict, seed: int = 0) -> tuple[List[tuple], dict]:
        """Their bot's whole turn from `state` (Batch.export_state()): [(family, source, target)], info."""
        buf = io.BytesIO()
        np.savez(buf, cmd=np.array(json.dumps({"op": "turn", "seed": int(seed)})), **state)
        self._send(buf.getvalue())
        with np.load(io.BytesIO(self._recv()), allow_pickle=False) as data:
            actions = [tuple(int(v) for v in r) for r in data["actions"]]
            info = json.loads(str(data["info"]))
        self.turns += 1
        self.seconds += float(info.get("seconds", 0))
        return actions, info

    def teacher_label(self, state: dict) -> tuple[np.ndarray, np.ndarray, float, dict]:
        """Their policy's log-probability of every legal entry of their catalog at `state` (Batch.export_state()),
        for the side to move: (flat catalog indices, log-probabilities, value of the value head, info)."""
        buf = io.BytesIO()
        np.savez(buf, cmd=np.array(json.dumps({"op": "label"})), **state)
        self._send(buf.getvalue())
        with np.load(io.BytesIO(self._recv()), allow_pickle=False) as data:
            out = (np.asarray(data["index"]), np.asarray(data["logp"]), float(data["value"]),
                   json.loads(str(data["info"])))
        if out[3].get("error"):
            raise RuntimeError(f"their policy server ({self.label()}) failed to label: {out[3]['error']}")
        return out

    def close(self):
        if self.proc.poll() is None:
            try:
                buf = io.BytesIO()
                np.savez(buf, cmd=np.array(json.dumps({"op": "quit"})))
                self._send(buf.getvalue())
                self.proc.stdin.close()
                self.proc.wait(timeout=10)
            except Exception:
                self.proc.kill()
        if self.proc.stdout is not None:
            self.proc.stdout.close()


class KevinzSeat:
    """Plays one seat of a polybots_env.EngineGame whose batch is tools.kevinz_bot.engine.Batch: at the start of a
    turn it asks the server for the whole turn, then hands out its moves one at a time (as move-row indices).
    A planned move the game no longer offers (cannot happen when both engines agree) ends the plan: the server is
    asked again from the current state, and after 3 failures in a turn the seat ends its turn."""

    def __init__(self, client: KevinzClient, seed: int = 0):
        self.client, self.seed = client, int(seed)
        self.queue: List[tuple] = []
        self.counts = {"policy": 0, "replans": 0, "forced_end_turn": 0, "server_errors": 0}
        self._failures = 0
        self._turn_key = None

    def reset(self, seed: int = 0):
        self.seed, self.queue, self._failures, self._turn_key = int(seed), [], 0, None

    def move_game(self, game) -> int:
        return self.move(game)

    def move(self, game) -> int:
        b = game.batch
        if not getattr(b, "KEVINZ", False) and not hasattr(b, "move_triples"):
            raise TypeError("KevinzSeat needs tools.kevinz_bot.engine (POLYVISION_POLYBOTS_ENGINE_MODULE)")
        key = (b.mover(), b.turn_number())
        if key != self._turn_key:
            self._turn_key, self.queue, self._failures = key, [], 0
        triples = b.move_triples()
        while True:
            if not self.queue:
                if self._failures >= 3:
                    self.counts["forced_end_turn"] += 1
                    return pe_end_turn(game)
                actions, info = self.client.turn(b.export_state(), seed=self.seed * 1_000_003 + b.turn_number() * 7
                                                 + len(b.history))
                if info.get("error"):
                    self.counts["server_errors"] += 1
                    print(json.dumps({"event": "kevinz_server_error", "error": info["error"]}), file=sys.stderr)
                self.queue = list(actions)
                if not self.queue:
                    self._failures += 1
                    continue
            nxt = self.queue.pop(0)
            if nxt in triples:
                self.counts["policy"] += 1
                return triples.index(nxt)
            self.counts["replans"] += 1
            self._failures += 1
            self.queue = []


def pe_end_turn(game) -> int:
    from pol_env.Tribes.py import polybots_env as pe
    return pe.end_turn_index(game.turn())
