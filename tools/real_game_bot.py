#!/usr/bin/env python
"""Play a PolyAI polybots checkpoint in private multiplayer games of the real Polytopia, through polybots-client.

polybots-client (https://github.com/polybots-dev/polybots-client) logs in as the bot's own Steam account, fetches
each private game's serialized state from the game's backend and sends back the command the bot returns. This file
is the bot: engine_fast loads the state for the bot's seat only (its fogged view and legal moves, exactly what
training and evaluation give the policy), the checkpoint picks a legal move with PolicySeat (argmax, as evaluated),
and engine_fast turns that move into the command. It never reads the full state the backend sends, so the bot does
not see under the fog.

One command per call: polybots-client calls `decide` again once the backend has the move, so a turn is many calls,
ending with EndTurn (forced after MAX_DECISIONS_PER_TURN decisions, as in evaluation).

Before running (once):
  - a separate Steam account for the bot that owns the game, with "bot" in its name or profile; Steam running and
    logged in as it on this Mac (the game itself need not run)
  - .venv/bin/pip install <a clone of polybots-client>      (Python 3.11+)
  - the installed game's rules version must be the engine's (engine_fast.RULES, 124 for 0.2.0); check
    --semantic-version against the game's About screen

    PYTHONPATH=$HOME/engine-fast-patched .venv/bin/python tools/real_game_bot.py --name "polyai-bot#1234" --tribe 10

Then send the bot a friend request, invite it to a private 2-player game (persistent / 24 h turn timer). The
checkpoint was trained on 11x11 Drylands, Might, 2 players, at most 20 turns per side, playing Oumaji (tribe 10):
games outside that are refused (another board size) or played out of distribution (longer games, other tribes).
--dry-run plays nothing: it prints the move the bot would send each time.

Data: nothing is recorded but a per-game line on stdout (the client keeps its own journal of sent commands).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from pol_env.Tribes.py import polybots_env as pe  # noqa: E402

DEFAULT_MODEL = REPO_ROOT / "runs/play/allfeat_1m/model_checkpoint_1000000.cleanrl_model"
MAX_DECISIONS_PER_TURN = 200  # as tools/evaluate_polybots.play_game
BOARD_SIZE = 11


F3_FOG_CRITIC = Path(os.environ.get("F3_FOG_CRITIC",
                                   str(REPO_ROOT / "runs/init/b0/fog_critic_artifact/fog_critic_oumaji_s1.pt")))


class LoadedGame(pe.EngineGame):
    """An EngineGame over a slot filled by `Batch.load` (in tests: by `reset`), with what f3's OwnView reads
    (tools/world_sampler.OwnView): turn counts (the turn counter) and kills (ours from our own killing attacks,
    theirs = our units lost from our progression row) from the loaded seat's own view, and the game's public setup
    (both tribes by seat, map preset, mode: what the game's lobby and game list show every player) read once from
    the engine's checkpoint of the loaded game, `settings` and each player's `tribe` and nothing else, as
    OwnView.settings reads them from the reset arguments in evaluation. There is no seed or history: f3's worlds
    come from the view (import_state), never from replaying the game."""

    def __init__(self, batch, ef):
        super().__init__(batch, ef)
        self.seats, self.own_kills, self.reset_args, self.public = [1, 2], 0, None, None

    def refresh(self):
        self._turn = self._other = None
        self.snapshot_ids()
        if not self.playing():
            return
        t = self.turn()
        me = self.mover()
        other = 3 - me
        n = int(t.scalars[list(t.names["scalar_fields"]).index("turn")])
        self.turns_ended = {me: n, other: n + (1 if other < me else 0)}  # seat 1 moves first in a turn
        if self.public is None:
            self.public = public_setup(self.batch, self.slot)
        self.reset_args = (0, self.public["tribes"], self.public["map"], self.public["mode"], 3000)
        from tools import arena_bot as ab
        pl = ab.planes(t)
        own = (pl["unit_kind"] > 0) & (pl["unit_owner"] == me)
        lost = 0
        if hasattr(self.batch, "progression"):
            lost = max(int(np.asarray(self.batch.progression())[self.slot][0]), 0)
        self.kills = {me: max(self.own_kills, int(np.maximum(pl["unit_kills"][own], 0).sum())), other: lost}

    def note_move(self, index: int):
        """Before our move is sent: count it if its attack preview says it kills."""
        t = self.turn()
        if pe.move_kind(t, index) == "Attack" and len(t.previews) > index \
                and int(t.previews[index][3]) & pe.PREVIEW_KILLS:
            self.own_kills += 1


def public_setup(batch, slot: int) -> dict:
    """The game's public setup from the engine's checkpoint of a slot: settings and the players' tribes only."""
    st = json.loads(batch.export_state(slot))["game"]["state"]
    sets = st["settings"]
    return {"tribes": [int(pl["tribe"]) for pl in st["players"][:2]], "map": int(sets["map_preset"]),
            "mode": int(sets["base_mode"]), "size": int(sets["map_size"]), "opponents": int(sets["opponent_count"])}


TRAINED_SETUP = {"map": 1, "mode": pe.MODE_MIGHT, "size": BOARD_SIZE, "opponents": 1}


@dataclass
class GameSeat:
    """The bot's seat in one multiplayer game: its own PolicySeat (the extra inputs' memory lives there)."""
    seat: object
    game: Optional[LoadedGame] = None  # f3 only: its own loaded-game adapter (kills are counted per game)
    decisions: Dict[int, int] = field(default_factory=dict)  # game turn -> decisions made in it
    last_index: int = -1


class RealGameBot:
    def __init__(self, model_path: Path, account_id: Optional[str] = None, dry_run: bool = False, f3: bool = False):
        from pol_env.Tribes.py.environment_contract import read_checkpoint_metadata
        from tools.evaluate_combat import clear_training_only_environment, environment_settings

        self.model_path = model_path.resolve()
        if not Path(str(self.model_path) + ".action_interface.json").exists():
            raise SystemExit(f"checkpoint or its sidecar missing: {self.model_path}")
        for key in (pe.RULES_ENV_VAR, pe.RULES_JSON_ENV_VAR):  # engine_fast plays the rules it carries
            os.environ.pop(key, None)
        meta = read_checkpoint_metadata(str(self.model_path))
        rules, horizon, max_legal = environment_settings(meta, "polytopia_2_15", 20)
        self.horizon = int(horizon)
        clear_training_only_environment(os.environ)
        os.environ.update({"POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1", "POLYVISION_FOG_MEMORY": "0"})
        self.ef = pe.import_engine()
        pe.use_rule_ids(None)
        self.encoder = pe.WrapperEncoder(pe.start_tribes_wrapper(rules=rules, max_turns=horizon,
                                                                 max_legal_actions=max_legal, meta=meta))
        try:
            import torch
            torch.set_num_threads(1)
        except Exception:  # noqa: BLE001
            pass
        self.snap = pe.load_snapshot(str(self.model_path), self.encoder)
        self.snap.deterministic = True  # argmax, as evaluated
        self.batch = pe.make_batch(self.ef, BOARD_SIZE)
        self.game = pe.EngineGame(self.batch, self.ef)
        self.max_turns, self.max_legal, self.use_f3 = self.horizon, max_legal, f3
        if f3 and not hasattr(self.batch, "export_state"):
            raise SystemExit("--f3 needs the patched engine (PYTHONPATH=$HOME/engine-fast-patched)")
        self.account_id = account_id
        self.dry_run = dry_run
        self.games: Dict[str, GameSeat] = {}

    def _log(self, **row):
        print(json.dumps({"t": time.strftime("%H:%M:%S"), **row}), flush=True)

    def f3_seat(self):
        """Devin's f3 search with the flags of its evaluation (K=32, 4 worlds sampled from our own view, argmax
        champion replies, two-ply, fog critic mixed with the champion's value, terminal=critic, replay_missing=stop,
        replan_on=decisions), as tools/play_polybots.py; tools/search_extras.py for an extras checkpoint."""
        from tools import search_champion_candidates as scc
        from tools import search_extras as sx
        from tools import search_polybots as sp
        if sx.checkpoint_reads_extra(self.model_path) and not getattr(sp, "_extras_installed", False):
            sx.install()
            sp._extras_installed = True
        cls = scc.make_class(0, "mix", (-1.0, 1.0), None, ("units", "capital"))
        obs_dim = int(np.prod(self.encoder.observation_space.shape))
        snap = pe.load_snapshot(str(self.model_path), self.encoder)
        return cls(snap, self.encoder, sp.load_critic(self.model_path, obs_dim), pe.load_combat_reward_weights(),
                   self.horizon, self.ef, BOARD_SIZE, None, 32, reply=True, max_turns=self.horizon,
                   fog_critic=sp.load_fog_critic(F3_FOG_CRITIC, obs_dim), reply_model="champion", worlds=4,
                   max_replans=8, world_agg="mean", terminal="critic", terminal_values=(100.0, -30.0),
                   replay_missing="stop", keep_argmax="never", replan_on="decisions", two_ply=True)

    def new_seat(self, game_id: str) -> GameSeat:
        if self.use_f3:
            seat = self.f3_seat()
            seat.reset(zlib.crc32(str(game_id).encode()) % (2 ** 31))
            return GameSeat(seat, LoadedGame(self.batch, self.ef))
        seat = pe.PolicySeat(self.encoder.copy(), self.snap.act)
        seat.reset()
        return GameSeat(seat)

    def load(self, state: bytes):
        """Put the backend's state in slot 0 for the bot's account. Returns the index the command is sent with, or
        None when the bot is not to move (another player's turn, or the game is over)."""
        _, index = self.batch.load(0, state, self.account_id)
        self.game._turn = self.game._other = None
        self.game.snapshot_ids()
        if self.game.status != pe.STATUS_PLAYING:
            return None
        return int(index)

    def choose(self, game_id: str) -> int:
        """The checkpoint's move for the loaded turn (an index into its legal moves)."""
        turn = self.game.turn()
        names = list(turn.names["scalar_fields"])
        game_turn = int(turn.scalars[names.index("turn")])  # = the mover's turns ended (2 players)
        g = self.games.get(game_id)
        if g is None:
            g = self.games[game_id] = self.new_seat(game_id)
            try:
                setup = public_setup(self.batch, 0) if hasattr(self.batch, "export_state") else None
            except Exception:  # noqa: BLE001
                setup = None
            if setup is not None:
                off = {k: setup[k] for k, v in TRAINED_SETUP.items() if setup[k] != v}
                self._log(game=str(game_id), setup=setup,
                          note=("outside the training setup: " + json.dumps(off)) if off else "as trained")
        n = g.decisions.get(game_turn, 0)
        if n >= MAX_DECISIONS_PER_TURN:
            index = pe.end_turn_index(turn)
        elif g.game is not None:  # f3: the search reads the loaded game through world_sampler.OwnView
            g.game.refresh()
            index = int(g.seat.move_game(g.game))
            g.game.note_move(index)
        else:
            index = int(g.seat.move(turn, min(game_turn, self.horizon - 1)))
        g.decisions[game_turn] = n + 1
        return index

    def decide(self, game_id, state: bytes):
        """polybots-client's callback: None to wait, or (command, index)."""
        index = self.load(state)
        if index is None:
            return None
        g = self.games.get(game_id)
        if g is not None and index == g.last_index:  # the same state again (the command is still on its way)
            return None
        choice = self.choose(game_id)
        kind = pe.move_kind(self.game.turn(), choice)
        self._log(game=str(game_id), index=index, move=kind, legal=len(self.game.turn().moves),
                  turn=int(self.game.turn().scalars[1]), dry_run=self.dry_run)
        self.games[game_id].last_index = index
        if self.dry_run:
            return None
        return self.batch.command(0, choice), index


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--name", required=True, help="the bot account's in-game name; any other account is refused")
    p.add_argument("--tribe", type=int, default=pe.TRIBE_OUMAJI,
                   help="accept private invitations as this tribe (default Oumaji, the trained tribe)")
    p.add_argument("--journal", type=Path, default=Path("~/.local/state/polyai-bot/journal.json").expanduser())
    p.add_argument("--account-id", default=None,
                   help="the bot account's id; by default read from the line polybots-client prints at login")
    p.add_argument("--semantic-version", default="2.18.1.16768", help="your installed game's version")
    p.add_argument("--no-friends", action="store_true", help="do not accept friend requests automatically")
    p.add_argument("--dry-run", action="store_true", help="print the move it would send; send nothing")
    p.add_argument("--f3", action="store_true", help="play with Devin's f3 search (slow: tens of seconds per turn; "
                                                     "needs the patched engine)")
    args = p.parse_args(argv)
    from polybots_client import client  # pip install a clone of polybots-client

    bot = RealGameBot(args.model_path, args.account_id, args.dry_run, args.f3)
    print(f"checkpoint {bot.model_path.name}; engine rules {getattr(bot.ef, 'RULES', '?')}", flush=True)

    class AccountTee:
        """polybots-client prints {"event": "account", "id": ...} once at login, before any game: take the id."""
        def __init__(self, out):
            self.out = out

        def write(self, text):
            if bot.account_id is None and '"event": "account"' in text:
                try:
                    bot.account_id = json.loads(text.strip().splitlines()[-1])["id"]
                except (ValueError, KeyError, IndexError):
                    pass
            return self.out.write(text)

        def __getattr__(self, name):
            return getattr(self.out, name)

    sys.stdout = AccountTee(sys.stdout)

    def decide(game_id, state):
        if bot.account_id is None:
            raise RuntimeError("the bot's account id is unknown: pass --account-id")
        return bot.decide(game_id, state)

    client.run(decide, args.journal, name=args.name, tribe=args.tribe, friends=not args.no_friends,
               game_version=int(getattr(bot.ef, "RULES", 124)), semantic_version=args.semantic_version)


if __name__ == "__main__":
    main()
