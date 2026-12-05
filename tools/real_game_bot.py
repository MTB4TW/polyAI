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
            "mode": int(sets["base_mode"]), "size": int(sets["map_size"]),
            # players other than Nature (tribe 1), minus us (the settings' opponent_count is not this in multiplayer)
            "opponents": sum(1 for pl in st["players"] if int(pl["tribe"]) != 1) - 1}


TRAINED_SETUP = {"map": 1, "mode": pe.MODE_MIGHT, "size": BOARD_SIZE, "opponents": 1}


@dataclass
class GameSeat:
    """The bot's seat in one multiplayer game: its own PolicySeat or f3 search (the memory lives there)."""
    seat: object
    game: Optional[LoadedGame] = None  # f3 only: its own loaded-game adapter (kills are counted per game)
    decisions: Dict[int, int] = field(default_factory=dict)  # game turn -> decisions made in it
    last_index: int = -1
    turn_no: int = -1  # the turn the moves below belong to
    turn_moves: list = field(default_factory=list)  # kinds of our moves this turn
    turn_seconds: float = 0.0  # thinking time this turn


class RealGameBot:
    def __init__(self, model_path: Path, account_id: Optional[str] = None, dry_run: bool = False, f3: bool = False,
                 log_path: Optional[Path] = None):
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
        self.seat_id = -1
        self.dry_run = dry_run
        self.log_path = log_path
        self.games: Dict[str, GameSeat] = {}
        self.info: Dict[str, dict] = {}  # game -> who and what (opponent's name and tribe, our tribe and seat)
        self.seen: set = set()      # games we played (this run, or earlier runs from the log): their end is reported
        self.reported: set = set()  # games whose end was logged
        self._summarised: set = set()  # (game, ended): its game-list entry is logged when first seen and when it ends
        self.rating: Optional[int] = None  # the bot's multiplayer Elo, as the game list last showed it
        self._resume_from_log()

    def _resume_from_log(self):
        """The log keeps every game across runs: after a restart, know the games played before (their opponents, and
        which still need a result: a game that ended while the bot was stopped is reported once it sees the list)."""
        if self.log_path is None:
            return
        for ev in load_events(self.log_path):
            gid, kind = ev.get("game"), ev.get("event")
            if not gid:
                continue
            if kind == "game_found":
                self.seen.add(gid)
                self.info[gid] = {k: ev.get(k) for k in ("opponent", "opponent_tribe", "our_tribe", "seat")}
            elif kind in ("move", "turn_done"):
                self.seen.add(gid)
            elif kind == "game_over":
                self.reported.add(gid)
            elif kind == "game_summary":
                facts = ev.get("facts") or summary_facts(ev.get("summary"), self.account_id)
                self._summarised.add((gid, False))
                if facts.get("ended"):
                    self._summarised.add((gid, True))
                if facts.get("our_rating") is not None:
                    self.rating = facts["our_rating"]
                self.seen.add(gid)  # a private game of ours from the backend's list
        if self.seen:
            open_games = len(self.seen - self.reported)
            self.say(f"history: {len(self.seen)} games in the log ({len(self.reported)} finished, {open_games} open)")

    # --- output: one readable line per event on the console, the same as JSON in the log file -------------------

    def say(self, text: str):
        print(f"{time.strftime('%H:%M:%S')}  {text}", flush=True)

    def record(self, game_id: Optional[str], event: str, **row):
        if self.log_path is None:
            return
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a") as fh:
                fh.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "game": game_id, "event": event,
                                     **row}, default=str) + "\n")
        except OSError:
            return
        if event in ("game_found", "turn_done", "game_over", "game_summary"):
            try:
                write_dashboard(self.log_path, self.log_path.with_name("dashboard.html"))
            except Exception:  # noqa: BLE001  (the page is a convenience: never stop a game for it)
                pass

    def note_summaries(self, summaries):
        """The backend's game list (the client fetches it every pass): keep each of our games' entry once, and any
        rating-like field in it (Elo, rating, rank, trophies) for the console and the dashboard."""
        if not isinstance(summaries, list):
            return
        for row in summaries:
            if not isinstance(row, dict):
                continue
            gid = next((str(v) for k, v in row.items() if k.lower() == "gameid"), None)
            if not gid:
                continue
            facts = summary_facts(row, self.account_id)
            now = facts.get("our_rating")
            if now is not None and now != self.rating:
                was, self.rating = self.rating, now
                self.say(f"bot Elo: {now}" + (f" (was {was})" if was is not None else ""))
                self.record(None, "rating", rating=now, previous=was)
            key = (gid, bool(facts.get("ended")))
            if key in self._summarised:
                continue
            self._summarised.add(key)
            self.seen.add(gid)
            if gid not in self.info and facts.get("opponent"):
                self.info[gid] = {"opponent": facts["opponent"], "opponent_tribe": facts.get("opponent_tribe", "?"),
                                  "our_tribe": facts.get("our_tribe", "?"), "seat": "?"}
            self.record(gid, "game_summary", summary=row, facts=facts, ratings=rating_fields(row))
            opp = f"opponent Elo {facts['opponent_rating']}" if facts.get("opponent_rating") is not None else ""
            if facts.get("ended") and facts.get("result"):
                after, change = facts.get("rating_after"), facts.get("rating_change")
                elo = (f"bot Elo {after - change} -> {after} ({change:+d})" if isinstance(after, int)
                       and isinstance(change, int) else "")
                self.say(f"{self.tag(gid)} rated result: {facts['result'].upper()}, score {facts.get('our_score')} "
                         f"vs {facts.get('their_score')}; " + "; ".join(x for x in (elo, opp) if x))
            elif opp:
                self.say(f"{self.tag(gid)} in the game list: {opp} "
                         f"({facts.get('opponent_games', '?')} multiplayer games played)")

    def tag(self, game_id) -> str:
        i = self.info.get(str(game_id))
        short = str(game_id)[:8]
        return f"[{short} vs {i['opponent']} ({i['opponent_tribe']})]" if i else f"[{short}]"

    def _players(self) -> list:
        try:
            return json.loads(self.batch.export_state(0))["game"]["state"]["players"][:2]
        except Exception:  # noqa: BLE001
            return []

    def _meet(self, game_id: str):
        """First sight of a game in this run: who we play and how, from the game's public player list."""
        from tools.play_polybots import tribe_name
        pl = self._players()
        me = self.seat_id
        if len(pl) == 2 and me in (1, 2):
            opp = pl[2 - me]
            info = {"opponent": opp.get("user_name") or "?", "opponent_tribe": tribe_name(opp.get("tribe", -1)),
                    "our_tribe": tribe_name(pl[me - 1].get("tribe", -1)), "seat": me}
        else:
            info = {"opponent": "?", "opponent_tribe": "?", "our_tribe": "?", "seat": me}
        self.info[game_id] = info
        try:
            setup = public_setup(self.batch, 0)
        except Exception:  # noqa: BLE001
            setup = {}
        off = {k: setup[k] for k, v in TRAINED_SETUP.items() if k in setup and setup[k] != v}
        where = "Drylands 11x11, Might" if not off else f"setup {setup}"
        self.say(f"{self.tag(game_id)} game found: we play {info['our_tribe']}, seat {me} "
                 f"({'moves first' if me == 1 else 'moves second'}); {where}"
                 + (f"  [outside training: {off}]" if off else ""))
        self.record(game_id, "game_found", **info, setup=setup)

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
        seat, index = self.batch.load(0, state, self.account_id)
        self.seat_id = int(seat)
        self.game._turn = self.game._other = None
        self.game.snapshot_ids()
        if self.game.status != pe.STATUS_PLAYING:
            return None
        return int(index)

    def _save_unreadable(self, game_id: str, state: bytes, error: Exception):
        """A state engine_fast refused: keep its bytes (once each) to teach the engine what it holds. The bot never
        reads these files; they hold the whole game, fog included, so they stay private (mode 600)."""
        if self.log_path is None:
            return
        import hashlib
        folder = self.log_path.parent / "unreadable"
        path = folder / f"{game_id[:8]}_{hashlib.sha256(state).hexdigest()[:12]}.bin"
        if path.exists():
            return
        try:
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as fh:
                fh.write(state)
        except OSError:
            return
        self.say(f"{self.tag(game_id)} the engine cannot read this state ({str(error)[:80]}): saved it to {path}; "
                 f"the game waits until the state changes")
        self.record(game_id, "unreadable_state", error=str(error)[:200], file=str(path))

    def report_end(self, game_id: str, state: Optional[bytes] = None) -> bool:
        """Say once that a game is over and why (a resignation, a player wiped out, a capital taken), from its
        loaded state. With `state`, load it first. True if the game is over."""
        if state is not None:
            self.load(state)
        status = self.game.status
        if status in (pe.STATUS_EMPTY, pe.STATUS_PLAYING):
            return False
        game_id = str(game_id)
        if game_id in self.reported:
            return True
        self.reported.add(game_id)
        if self.info.get(game_id, {}).get("seat") in (None, "?"):  # known only from the game list: read the players
            self._meet(game_id)
        winner, me = self.game.winner(), self.seat_id
        result = "WIN" if winner == me else ("LOSS" if winner > 0 else "no winner")
        pl, why = self._players(), ""
        if len(pl) == 2 and me in (1, 2):
            ours, theirs = pl[me - 1], pl[2 - me]
            if int(theirs.get("resigned_at_command", -1)) >= 0:
                why = "the opponent resigned"
            elif int(ours.get("resigned_at_command", -1)) >= 0:
                why = "we resigned (the bot never does: resigned in the app?)"
            elif int(theirs.get("wiped_at_command", -1)) >= 0:
                why = "the opponent was eliminated (their capital or last city was taken)"
            elif int(ours.get("wiped_at_command", -1)) >= 0:
                why = "the bot was eliminated (its capital or last city was taken)"
        if not why:
            why = {pe.STATUS_TRUNCATED: "the action limit was reached", pe.STATUS_REFUSED: "the engine refused the game",
                   pe.STATUS_FAILED: "the engine failed"}.get(status, "capital taken" if winner > 0 else "game ended")
        self.say(f"{self.tag(game_id)} GAME OVER: {result}, {why}")
        self.record(game_id, "game_over", result=result.lower(), reason=why, our_seat=me, winner=winner,
                    status=status)
        return True

    def _turn_summary(self, game_id: str, g: GameSeat, turn):
        from tools import arena_bot as ab
        from collections import Counter
        p = ab.planes(turn)
        me = self.seat_id
        cities = sum(1 for x in range(p.size) for y in range(p.size)
                     if int(p["improvement"][x, y]) == ab.IMPROVEMENT_CITY and int(p["owner"][x, y]) == me
                     and ab.is_city(p, x, y))
        sc = {k: int(v) for k, v in zip(turn.names["scalar_fields"], np.asarray(turn.scalars).tolist())}
        pf = list(turn.names["player_fields"])
        rows = {int(r[pf.index("seat")]): int(r[pf.index("score")]) for r in np.asarray(turn.players)}
        score, opp_score = rows.get(me, -1), rows.get(3 - me)  # the opponent's once we have met them
        counts = Counter(k for k in g.turn_moves if k != "EndTurn")
        what = ", ".join(f"{n} {k}" for k, n in counts.most_common()) or "nothing"
        self.say(f"{self.tag(game_id)} turn {g.turn_no} done in {g.turn_seconds:.0f}s: {what}. "
                 f"Stars {sc.get('stars', '?')}, cities {cities}, score {score}"
                 + (f" vs {opp_score}" if opp_score is not None else ""))
        self.record(game_id, "turn_done", turn=g.turn_no, moves=dict(counts), seconds=round(g.turn_seconds, 1),
                    stars=sc.get("stars"), cities=cities, score=score, opponent_score=opp_score)

    def choose(self, game_id: str) -> int:
        """The checkpoint's move for the loaded turn (an index into its legal moves)."""
        turn = self.game.turn()
        names = list(turn.names["scalar_fields"])
        game_turn = int(turn.scalars[names.index("turn")])  # = the mover's turns ended (2 players)
        g = self.games.get(game_id)
        if g is None:
            g = self.games[game_id] = self.new_seat(game_id)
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
        game_id = str(game_id)
        self.seen.add(game_id)
        try:
            index = self.load(state)
        except Exception as e:  # noqa: BLE001
            self._save_unreadable(game_id, state, e)
            raise
        if game_id not in self.info and self.game.status != pe.STATUS_EMPTY:
            self._meet(game_id)
        if index is None:
            self.report_end(game_id)  # the opponent resigned or the game otherwise ended (said once)
            return None
        g = self.games.get(game_id)
        # polybots-client never calls again for a state it already answered (its journal), and after a dropped
        # ("stale") command the next state may hold the same command count: only a dry run, which answers
        # nothing, sees the same state again and must not move the seat twice on it.
        if self.dry_run and g is not None and index == g.last_index:
            return None
        turn = self.game.turn()
        game_turn = int(turn.scalars[list(turn.names["scalar_fields"]).index("turn")])
        t0 = time.perf_counter()
        choice = self.choose(game_id)
        g = self.games[game_id]
        if g.turn_no != game_turn:
            g.turn_no, g.turn_moves, g.turn_seconds = game_turn, [], 0.0
        g.turn_seconds += time.perf_counter() - t0
        kind = pe.move_kind(turn, choice)
        try:
            from tools.play_polybots import move_label
            label = move_label(turn, choice)
        except Exception:  # noqa: BLE001
            label = kind
        g.turn_moves.append(kind)
        self.say(f"{self.tag(game_id)} turn {game_turn}: {label}" + ("  (dry run: not sent)" if self.dry_run else ""))
        self.record(game_id, "move", turn=game_turn, kind=kind, label=label, legal=len(turn.moves), index=index,
                    dry_run=self.dry_run)
        if kind == "EndTurn":
            self._turn_summary(game_id, g, turn)
        g.last_index = index
        if self.dry_run:
            return None
        return self.batch.command(0, choice), index


BOT_ACCOUNT_ID = "03dbe843-0405-40f0-9e8d-39fd9630706a"  # polyAI#7317; the login line overrides it
RATING_WORDS = ("elo", "rating", "rank", "trophy", "trophies", "skill", "mmr")


def rating_fields(obj, path="") -> dict:
    """Every field whose name looks like a rating (Elo, rating, rank, trophies, skill, MMR), by path."""
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            here = f"{path}.{k}" if path else str(k)
            if any(w in str(k).lower() for w in RATING_WORDS) and not isinstance(v, (dict, list)):
                out[here] = v
            out.update(rating_fields(v, here))
    elif isinstance(obj, list):
        for i, v in enumerate(obj[:16]):
            out.update(rating_fields(v, f"{path}[{i}]"))
    return out


def _field(obj, name):
    return next((v for k, v in obj.items() if k.lower() == name.lower()), None) if isinstance(obj, dict) else None


def summary_names(data) -> Dict[str, str]:
    """Player names from a game-list entry's gameSummaryData: each player is its id ('$' + 36 characters) followed
    by a length-prefixed name."""
    import base64
    import re
    try:
        raw = base64.b64decode(data or "")
    except Exception:  # noqa: BLE001
        return {}
    names = {}
    for m in re.finditer(rb"\$([0-9a-f-]{36})", raw):
        at = m.end()
        if at < len(raw):
            n = raw[at]
            names[m.group(1).decode()] = raw[at + 1:at + 1 + n].decode("utf-8", "replace")
    return names


def _tribe(tribe_type) -> Optional[str]:
    """The game list numbers tribes as the engine does (10 Oumaji, 7 Imperius, 12 Vengir)."""
    if not isinstance(tribe_type, int):
        return None
    from tools.play_polybots import tribe_name
    return tribe_name(tribe_type)


def summary_facts(row, me: Optional[str]) -> dict:
    """What a game-list entry says about one game, from the bot's side: whether it ended, the opponent's name, Elo
    and games played, and once it ended the rank, scores, result and the bot's Elo after it and its change.
    Participants carry their current multiplayerRating; the result carries each player's rating after the game."""
    if not isinstance(row, dict):
        return {}
    me = me or BOT_ACCOUNT_ID
    facts = {"ended": _field(row, "dateEnded") is not None, "date_ended": _field(row, "dateEnded"),
             "date_created": _field(row, "dateCreated")}
    names = summary_names(_field(row, "gameSummaryData"))
    for p in _field(row, "participators") or []:
        uid = str(_field(p, "userId"))
        if uid == me:
            facts["our_rating"] = _field(p, "multiplayerRating")
        elif uid != "00000000-0000-0000-0000-000000000000":
            facts.update(opponent_id=uid, opponent=names.get(uid), opponent_rating=_field(p, "multiplayerRating"),
                         opponent_games=_field(p, "numberOfMultiplayerGames"))
    for r in _field(_field(row, "result"), "playerRankings") or []:
        if str(_field(r, "polytopiaUserId")) == me:
            facts.update(rank=_field(r, "rank"), our_score=_field(r, "score"), our_tribe=_tribe(_field(r, "tribeType")),
                         rating_after=_field(r, "resultingMultiplayerRating"),
                         rating_change=_field(r, "multiplayerRatingChange"))
        else:
            facts.update(their_rank=_field(r, "rank"), their_score=_field(r, "score"),
                         opponent_tribe=_tribe(_field(r, "tribeType")),
                         their_rating_after=_field(r, "resultingMultiplayerRating"),
                         their_rating_change=_field(r, "multiplayerRatingChange"))
    if isinstance(facts.get("their_rating_after"), int) and isinstance(facts.get("their_rating_change"), int):
        facts["opponent_rating_before"] = facts["their_rating_after"] - facts["their_rating_change"]
    if facts["ended"] and facts.get("rank") is not None and facts.get("their_rank") is not None:
        facts["result"] = "win" if facts["rank"] < facts["their_rank"] else (
            "loss" if facts["rank"] > facts["their_rank"] else "draw")
    return {k: v for k, v in facts.items() if v is not None}


def load_events(log_path: Path) -> list:
    rows = []
    try:
        with open(log_path) as fh:
            for line in fh:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass
    except OSError:
        pass
    return rows


def _svg_lines(series: dict, width=520, height=150, ylabel="", xlabel="turn", zero=True) -> str:
    """A small inline SVG line chart: series name -> (color, [(x, y), ...])."""
    pts = [pt for _, (_, xy) in series.items() for pt in xy if pt[1] is not None]
    if not pts:
        return '<p class="muted">no data yet</p>'
    x0, x1 = min(p[0] for p in pts), max(max(p[0] for p in pts), min(p[0] for p in pts) + 1)
    lo, hi = min(p[1] for p in pts), max(p[1] for p in pts)
    if zero:
        y0, y1 = min(0, lo), hi or 1
    else:  # a rating: frame the values with a margin
        pad = max(10, (hi - lo) * 0.15)
        y0, y1 = int(lo - pad), int(hi + pad)
    L, R, T, B = 44, 10, 10, 22

    def X(x):
        return L + (x - x0) / (x1 - x0) * (width - L - R)

    def Y(y):
        return height - B - (y - y0) / ((y1 - y0) or 1) * (height - T - B)

    parts = [f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" aria-label="{ylabel}">',
             f'<line x1="{L}" y1="{height-B}" x2="{width-R}" y2="{height-B}" class="axis"/>',
             f'<text x="{L-6}" y="{T+8}" class="tick" text-anchor="end">{y1:g}</text>',
             f'<text x="{L-6}" y="{height-B}" class="tick" text-anchor="end">{y0:g}</text>',
             f'<text x="{L}" y="{height-6}" class="tick">{xlabel} {x0}</text>',
             f'<text x="{width-R}" y="{height-6}" class="tick" text-anchor="end">{xlabel} {x1}</text>']
    for name, (color, xy) in series.items():
        xy = [p for p in xy if p[1] is not None]
        if not xy:
            continue
        d = " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in xy)
        parts.append(f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="2"/>')
        parts += [f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="2.5" fill="{color}"><title>{name}, {xlabel} {x}: {y}</title></circle>'
                  for x, y in xy]
    parts.append("</svg>")
    legend = " ".join(f'<span class="key"><i style="background:{c}"></i>{n}</span>' for n, (c, xy) in series.items()
                      if any(p[1] is not None for p in xy))
    return "".join(parts) + f'<div class="legend">{legend}</div>'


ELO_BAND = 200
ELO_BANDS = [(None, 1000)] + [(lo, lo + ELO_BAND) for lo in range(1000, 2000, ELO_BAND)] + [(2000, None)]


def opponent_elo(facts: dict) -> Optional[int]:
    """The opponent's Elo when the game was played: their rating after it minus their change, else their rating
    in the game list (which is their current one)."""
    v = facts.get("opponent_rating_before", facts.get("opponent_rating"))
    return v if isinstance(v, (int, float)) else None


def _svg_win_rate_by_band(games: list, width=520, height=170) -> str:
    """Bars of the bot's win rate against opponents in fixed Elo bands (finished games with a known opponent Elo),
    each labelled with the record; empty bands show as a stub so the scale stays the same from game to game."""
    counts = [[0, 0] for _ in ELO_BANDS]  # [wins, finished]
    for elo, result in games:
        if elo is None or result not in ("win", "loss", "draw"):
            continue
        i = next(j for j, (lo, hi) in enumerate(ELO_BANDS) if (lo is None or elo >= lo) and (hi is None or elo < hi))
        counts[i][1] += 1
        counts[i][0] += result == "win"
    if not any(n for _, n in counts):
        return '<p class="muted">no finished game with a known opponent Elo yet</p>'
    L, R, T, B = 36, 6, 18, 34
    plot_w, plot_h = width - L - R, height - T - B
    slot = plot_w / len(ELO_BANDS)
    bar = min(44.0, slot - 2)

    def Y(rate):
        return T + (1 - rate) * plot_h

    parts = [f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" aria-label="bot win rate by opponent Elo">']
    for rate in (0, 0.5, 1):
        parts.append(f'<line x1="{L}" y1="{Y(rate):.1f}" x2="{width-R}" y2="{Y(rate):.1f}" class="axis"/>'
                     f'<text x="{L-6}" y="{Y(rate)+3:.1f}" class="tick" text-anchor="end">{rate:.0%}</text>')
    for i, ((lo, hi), (w, n)) in enumerate(zip(ELO_BANDS, counts)):
        cx = L + slot * (i + 0.5)
        name = f"under {hi}" if lo is None else (f"{lo}+" if hi is None else f"{lo}-{hi - 1}")
        short = f"<{hi}" if lo is None else (f"{lo}+" if hi is None else f"{lo}")
        parts.append(f'<text x="{cx:.1f}" y="{height-B+14}" class="tick" text-anchor="middle">{short}</text>')
        if n == 0:
            parts.append(f'<rect x="{cx-bar/2:.1f}" y="{Y(0)-1:.1f}" width="{bar:.1f}" height="1" fill="var(--line)">'
                         f'<title>opponents {name}: no games</title></rect>')
            continue
        rate = w / n
        top, h = Y(rate), max(Y(0) - Y(rate), 2.0)
        r = min(4.0, h / 2, bar / 2)  # rounded at the data end, square at the baseline
        x0, x1, y0 = cx - bar / 2, cx + bar / 2, Y(0)
        d = (f"M{x0:.1f},{y0:.1f} V{y0-h+r:.1f} Q{x0:.1f},{y0-h:.1f} {x0+r:.1f},{y0-h:.1f} H{x1-r:.1f} "
             f"Q{x1:.1f},{y0-h:.1f} {x1:.1f},{y0-h+r:.1f} V{y0:.1f} Z")
        parts.append(f'<g><path d="{d}" fill="var(--us)"/><rect x="{cx-slot/2:.1f}" y="{T}" width="{slot:.1f}" '
                     f'height="{plot_h}" fill="transparent"><title>opponents {name}: {w} wins in {n} '
                     f'({rate:.0%})</title></rect></g>'
                     f'<text x="{cx:.1f}" y="{min(top, y0 - 2) - 4:.1f}" class="tick" text-anchor="middle">{w}/{n}</text>')
    parts.append(f'<text x="{L + plot_w / 2:.1f}" y="{height-4}" class="tick" text-anchor="middle">'
                 f'opponent Elo when the game was played (bands of {ELO_BAND})</text></svg>')
    return "".join(parts)


def write_dashboard(log_path: Path, out_path: Path):
    """One HTML page from the log: the record, a row per game (opponent, tribes, result, why, ratings if the game
    list has any) and per game charts of score, stars and cities by turn. It reloads itself every 20 s."""
    import html
    games: Dict[str, dict] = {}
    for ev in load_events(log_path):
        gid = ev.get("game")
        if not gid:
            continue
        g = games.setdefault(gid, {"id": gid, "turns": {}, "first": ev.get("time"), "last": ev.get("time")})
        g["last"] = ev.get("time")
        kind = ev.get("event")
        if kind == "game_found":
            g.update({k: ev.get(k) for k in ("opponent", "opponent_tribe", "our_tribe", "seat")})
        elif kind == "turn_done":
            g["turns"][int(ev.get("turn", 0))] = ev
        elif kind == "game_over":
            g["result"], g["reason"] = ev.get("result"), ev.get("reason")
        elif kind == "game_summary":
            g["facts"] = ev.get("facts") or summary_facts(ev.get("summary"), None)
            g["first"] = min(g["first"] or "", g["facts"].get("date_created") or g["first"] or "") or g["first"]
    for g in games.values():  # the game list fills what the bot did not see itself (games before logging, results)
        f = g.get("facts") or {}
        for k in ("opponent", "opponent_tribe", "our_tribe"):
            if g.get(k) in (None, "?") and f.get(k):
                g[k] = f[k]
        if g.get("result") in (None, "unknown") and f.get("result"):
            g["result"], g["reason"] = f["result"], g.get("reason") or "from the game list"
    played = [g for g in games.values() if g.get("opponent") or g["turns"] or g.get("result")]
    rated = sorted((g for g in played if (g.get("facts") or {}).get("rating_after") is not None),
                   key=lambda g: g["facts"].get("date_ended") or "")
    elo_pts = []
    if rated:
        f0 = rated[0]["facts"]
        elo_pts.append((0, f0["rating_after"] - (f0.get("rating_change") or 0)))
        elo_pts += [(i + 1, g["facts"]["rating_after"]) for i, g in enumerate(rated)]
    elo_now = next((ev.get("rating") for ev in reversed(load_events(log_path)) if ev.get("event") == "rating"),
                   elo_pts[-1][1] if elo_pts else None)
    elo_chart = _svg_lines({"bot Elo": ("var(--us)", elo_pts)}, ylabel="multiplayer Elo", xlabel="game", zero=False)
    bands = _svg_win_rate_by_band([(opponent_elo(g.get("facts") or {}), g.get("result")) for g in played])
    wins = sum(1 for g in played if g.get("result") == "win")
    losses = sum(1 for g in played if g.get("result") == "loss")
    live = sum(1 for g in played if not g.get("result"))
    rows, charts = [], []
    for g in sorted(played, key=lambda g: g.get("last") or "", reverse=True):
        e = html.escape
        res = g.get("result") or "playing"
        badge = {"win": "win", "loss": "loss"}.get(res, "live")
        last_turn = max(g["turns"]) if g["turns"] else "-"
        f = g.get("facts") or {}
        opp_elo = opponent_elo(f) if opponent_elo(f) is not None else "?"
        change = f.get("rating_change")
        elo = (f"{f['rating_after']} ({change:+d})" if f.get("rating_after") is not None and isinstance(change, int)
               else "-")
        rows.append(f"<tr><td>{e(str(g.get('opponent', '?')))}</td><td>{e(str(g.get('opponent_tribe', '?')))}</td>"
                    f"<td>{e(str(g.get('our_tribe', '?')))}, seat {e(str(g.get('seat', '?')))}</td>"
                    f"<td><span class='badge {badge}'>{e(res)}</span></td><td>{e(str(g.get('reason') or ''))}</td>"
                    f"<td>{last_turn}</td><td>{e(str(opp_elo))}</td><td>{e(elo)}</td><td class='muted'>{e(g['id'][:8])}</td>"
                    f"<td class='muted'>{e(str(g.get('last') or ''))}</td></tr>")
        t = sorted(g["turns"].items())
        score = _svg_lines({"our score": ("var(--us)", [(k, v.get("score")) for k, v in t]),
                            "their score": ("var(--them)", [(k, v.get("opponent_score")) for k, v in t])}, ylabel="score")
        econ = _svg_lines({"stars": ("var(--stars)", [(k, v.get("stars")) for k, v in t]),
                           "cities": ("var(--us)", [(k, v.get("cities")) for k, v in t])}, ylabel="stars and cities")
        think = _svg_lines({"seconds thinking": ("var(--muted-ink)", [(k, v.get("seconds")) for k, v in t])},
                           ylabel="seconds per turn")
        charts.append(f"<section class='card'><h3>vs {e(str(g.get('opponent', '?')))} "
                      f"({e(str(g.get('opponent_tribe', '?')))}) <span class='badge {badge}'>{e(res)}</span></h3>"
                      f"<div class='grid'><div><h4>Score</h4>{score}</div><div><h4>Stars and cities</h4>{econ}</div>"
                      f"<div><h4>Bot thinking time</h4>{think}</div></div></section>")
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta http-equiv="refresh" content="20">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>PolyAI Bot Games</title>
<style>
:root {{ --bg:#f6f5f1; --card:#fff; --ink:#1d1f24; --muted-ink:#6b6f76; --line:#e2e0da; --us:#2f6fdb; --them:#c8442f;
        --stars:#c99a06; --win:#1f8a4c; --loss:#b3261e; --live:#6b6f76; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#16171a; --card:#1f2125; --ink:#e8e6e1; --muted-ink:#9a9da3;
        --line:#33363b; --us:#6c9cf0; --them:#ec7a66; --stars:#e3b93a; --win:#4cc082; --loss:#f07067; }} }}
body {{ margin:0; padding:16px; background:var(--bg); color:var(--ink); font:14px/1.45 system-ui,-apple-system,sans-serif; }}
h1 {{ font-size:20px; margin:0 0 4px; }} h3 {{ margin:0 0 8px; font-size:15px; }} h4 {{ margin:0 0 4px; font-size:12px; color:var(--muted-ink); font-weight:600; }}
.muted {{ color:var(--muted-ink); }} .card {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px; margin:12px 0; }}
.stats {{ display:flex; gap:10px; flex-wrap:wrap; margin:10px 0; }} .stat {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:8px 14px; }}
.stat b {{ display:block; font-size:20px; }} table {{ width:100%; border-collapse:collapse; }} .wrap {{ overflow-x:auto; }}
th, td {{ text-align:left; padding:6px 8px; border-bottom:1px solid var(--line); white-space:nowrap; }} th {{ font-size:12px; color:var(--muted-ink); }}
.badge {{ padding:1px 8px; border-radius:99px; font-size:12px; color:#fff; }} .badge.win {{ background:var(--win); }} .badge.loss {{ background:var(--loss); }} .badge.live {{ background:var(--live); }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(260px, 1fr)); gap:12px; }}
.chart {{ width:100%; height:auto; }} .axis {{ stroke:var(--line); }} .tick {{ fill:var(--muted-ink); font-size:10px; }}
.legend {{ font-size:12px; color:var(--muted-ink); }} .key {{ margin-right:10px; }} .key i {{ display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:4px; vertical-align:-1px; }}
</style></head><body>
<h1>PolyAI bot games</h1><div class="muted">From {html.escape(str(log_path))}; updated {time.strftime('%Y-%m-%d %H:%M:%S')}; reloads every 20 s.</div>
<div class="stats"><div class="stat"><b>{len(played)}</b>games</div><div class="stat"><b>{wins}</b>wins</div>
<div class="stat"><b>{losses}</b>losses</div><div class="stat"><b>{live}</b>in progress</div>
<div class="stat"><b>{(f"{100*wins/(wins+losses):.0f}%" if wins + losses else "-")}</b>win rate (finished)</div>
<div class="stat"><b>{elo_now if elo_now is not None else "-"}</b>bot Elo now</div></div>
<div class="grid"><section class="card"><h3>Bot Elo after each rated game</h3>{elo_chart}</section>
<section class="card"><h3>Bot win rate by opponent Elo</h3>{bands}</section></div>
<div class="card wrap"><table><tr><th>Opponent</th><th>Their tribe</th><th>Bot</th><th>Result</th><th>Why</th><th>Last turn</th>
<th>Their Elo</th><th>Bot Elo after</th><th>Game</th><th>Last update</th></tr>{''.join(rows) or '<tr><td colspan=9 class=muted>no games yet</td></tr>'}</table></div>
{''.join(charts)}
</body></html>"""
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(page)
    tmp.replace(out_path)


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
    p.add_argument("--log", type=Path, default=Path("~/.local/state/polyai-bot/games.jsonl").expanduser(),
                   help="every event as one JSON line (games found, moves, turn summaries, results)")
    p.add_argument("--f3", action="store_true", help="play with Devin's f3 search (slow: tens of seconds per turn; "
                                                     "needs the patched engine)")
    args = p.parse_args(argv)
    from polybots_client import client  # pip install a clone of polybots-client

    bot = RealGameBot(args.model_path, args.account_id, args.dry_run, args.f3, args.log)
    bot.say(f"bot ready: {bot.model_path.name}{' with f3 search' if args.f3 else ''}"
            f"{' (DRY RUN: no moves sent)' if args.dry_run else ''}")
    dash = args.log.with_name("dashboard.html")
    try:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        write_dashboard(args.log, dash)
    except OSError:
        pass
    bot.say(f"all game data: {args.log}; live dashboard: {dash} (open it in a browser; it reloads itself)")

    class AccountTee:
        """Reads polybots-client's JSON lines: takes the account id from the login line, and turns its status lines
        into readable ones (the bot's own lines pass through)."""
        STATUS = {"waiting": "waiting for the opponent",
                  "unconfirmed": "move sent, waiting for the server to apply it",
                  "stale": "the game changed while the bot was thinking: move not sent, thinking again"}

        def __init__(self, out):
            self.out, self.buf = out, ""

        def write(self, text):
            self.buf += text
            while "\n" in self.buf:
                line, self.buf = self.buf.split("\n", 1)
                out = self.translate(line)
                if out is not None:
                    self.out.write(out + "\n")
            return len(text)

        def translate(self, line):
            if not line.startswith("{"):
                return line
            try:
                ev = json.loads(line)
            except ValueError:
                return line
            stamp = time.strftime("%H:%M:%S") + "  "
            kind = ev.get("event")
            if kind == "account":
                if bot.account_id is None:
                    bot.account_id = ev.get("id")
                return stamp + f"logged in as {args.name}"
            if kind == "game":
                status = str(ev.get("status"))
                if status == "sent":
                    return None  # our own move lines already say it
                bot.record(ev.get("game"), "client_status", status=status)
                return stamp + f"{bot.tag(ev.get('game'))} {self.STATUS.get(status, 'problem: ' + status)}"
            if kind == "connection_error":
                return stamp + f"connection problem ({ev.get('error_type')}); reconnecting"
            return line

        def flush(self):
            return self.out.flush()

        def __getattr__(self, name):
            return getattr(self.out, name)

    sys.stdout = AccountTee(sys.stdout)

    # The client stops calling decide for a game once the backend lists it as ended (a resignation ends a 2-player
    # game at once): fetch the final state of each game this run played, once, and log its end.
    list_games = client.games

    def games(a):
        captured = {}
        real_call = a.call

        def call(name, *rest, **kw):  # the client's own call, unchanged: just keep its reply
            out = real_call(name, *rest, **kw)
            if name == "GetGameSummariesByParticipation":
                captured["rows"] = out
            return out

        a.call = call
        try:
            playing, ended = list_games(a)
        finally:
            del a.call
        try:
            bot.note_summaries(captured.get("rows"))
        except Exception:  # noqa: BLE001
            pass
        for gid in ended:
            if gid in bot.seen and gid not in bot.reported and bot.account_id is not None:
                try:
                    if not bot.report_end(gid, client.state(a, gid)):
                        bot.say(f"{bot.tag(gid)} GAME OVER (the server lists it as ended; result unknown)")
                        bot.record(gid, "game_over", result="unknown")
                        bot.reported.add(gid)
                except Exception as e:  # noqa: BLE001
                    bot.say(f"{bot.tag(gid)} GAME OVER (could not read the final state: {type(e).__name__})")
                    bot.record(gid, "game_over", result="unknown", error=type(e).__name__)
                    bot.reported.add(gid)
        return playing, ended

    client.games = games

    def decide(game_id, state):
        if bot.account_id is None:
            raise RuntimeError("the bot's account id is unknown: pass --account-id")
        return bot.decide(game_id, state)

    client.run(decide, args.journal, name=args.name, tribe=args.tribe, friends=not args.no_friends,
               game_version=int(getattr(bot.ef, "RULES", 124)), semantic_version=args.semantic_version)


if __name__ == "__main__":
    main()
