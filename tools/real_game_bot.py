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
An invitation is declined (a plain No: the game's answer carries no reason) when its lobby shows a game the bot will
not play (lobby_problem): another board size, a player whose app is on an older rules version (a game is made with its
players' lowest version), or more players than engine_fast reads (ENGINE_MAX_PLAYERS entries with Nature: a host can
add computer players to a lobby); also when the lobby disables the bot's tribe (tribe_problem).
Games engine_fast cannot read are not played, and the reason is said once per run: from the game list
(unplayable_reasons: made with another rules version, which polybots-client refuses; too many players), or when the
engine stops reading a game mid-way (cannot_continue: after a resignation in a game of 3 or more players). With --f3, a
game of 3 or more players is played with the plain policy: f3 searches 2-player games only.
--dry-run plays nothing: it prints the move the bot would send each time. --unit-safety (off by default) adds the
play-time unit safety filter (tools/unit_safety.py, CHANGELOG 122): a MOVE onto a tile where the enemy units the bot
can see could kill the unit next turn is replaced by the policy's next choice (the unit's own best safe move if it
stands on a lethal tile) unless it gains something (with --f3: a vetoed planned move drops the plan, which is planned
again). It reads the bot's own fogged view only.

Data, next to --log (~/.local/state/polyai-bot/ by default): games.jsonl (every event), dashboard.html (built from it),
states/ (every distinct state, unless --no-capture) and unreadable/ (states the engine refused). The states hold the
whole game, fog included: private (mode 600), never committed or uploaded. The client keeps its own journal of sent
commands.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from pol_env.Tribes.py import polybots_env as pe  # noqa: E402

DEFAULT_MODEL = REPO_ROOT / "runs/play/allfeat_1m/model_checkpoint_1000000.cleanrl_model"
def model_label(model_path: Path, f3: bool) -> str:
    """How the log and the dashboard name the player: the checkpoint's folder (runs/play/NAME/X.cleanrl_model, the
    name it was downloaded under), plus the search when it is on."""
    return Path(model_path).parent.name + (" + f3" if f3 else "")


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
    fast: object = None  # the plain policy (no search), for moves the clock leaves no time to search
    f3_seconds: list = field(default_factory=list)  # how long this game's recent f3 decisions took
    turn_lengths: list = field(default_factory=list)  # decisions per finished turn in this game
    turn_fast_said: bool = False  # the console was told this turn that the clock forces moves without search
    fast_end: Optional[float] = None  # wall time our last move without search was chosen (this turn), else None
    turn_budgets: list = field(default_factory=list)  # seconds left at our first decision of recent known-clock turns
    guard: object = None  # --unit-safety: the filter of this game's real moves (unit_safety.UnitSafety), else None
    vetoes: int = 0  # moves the filter vetoed in this game (real moves: planned or chosen by the policy)
    turn_vetoes: int = 0  # the same this turn
    last_vetoes: int = 0  # the same at the last decision
    label: Optional[str] = None  # the model label of this game's moves when not the bot's (with --f3: the plain
    #                              policy in a game f3 does not search); the dashboard names a game by its moves' labels


class RealGameBot:
    def __init__(self, model_path: Path, account_id: Optional[str] = None, dry_run: bool = False, f3: bool = False,
                 log_path: Optional[Path] = None, unit_safety: bool = False):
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
        self.model_label = model_label(self.model_path, f3)  # on every log event: the dashboard splits by it
        self.unit_safety = bool(unit_safety)  # tools/unit_safety.py on every game's seat (off by default)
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
        self.claimed: set = set()   # games we won that were still open: EndMatch sent (said once per run)
        self.their_clock: Dict[str, tuple] = {}  # game -> (the opponent's turn deadline as epoch seconds, their
        #                                         time bank in seconds, the time limit), while the list shows one
        self.timeouts: set = set()  # (game, command index) of timed-out opponent turns ended (said once)
        self._summarised: set = set()  # (game, ended): its game-list entry is logged when first seen and when it ends
        self.rating: Optional[int] = None  # the bot's multiplayer Elo, as the game list last showed it
        self.clock: Dict[str, tuple] = {}  # game -> (our turn's deadline as epoch seconds or None, our time bank
        #                                   in seconds, the game's time limit: -1 live, else minutes per turn)
        self.our_turn: Dict[str, bool] = {}  # game -> whether its last state was ours to move
        self.turn_owner: Dict[str, tuple] = {}  # game -> ("ours" | "theirs", epoch since): said on each change
        self.playing: Optional[set] = None  # the open games the client plays, as its last game list showed
        self.listed_owner: Dict[str, Optional[str]] = {}  # game -> whose turn the game list shows (None: it doesn't)
        self._deferring: Optional[str] = None  # the live game the others wait for, said once
        self.worker = False  # a parallel worker (ParallelPlayer): it never holds a game back for another
        self._invitations: set = set()  # lobby invitations already logged
        self._captured: Dict[str, set] = {}  # game -> digests of the states kept (capture_state)
        self.unplayable: Dict[str, dict] = {}  # open game -> why the bot cannot play it (unplayable_reasons)
        self._filter_failed = False  # filter_invitations failed once this run (said once)
        self._declinable: list = []  # the last filtered list's refused lobbies to decline: (id, raw id, problem)
        self.declined: set = set()  # lobbies declined this run (decline_invitations: once each)
        self._decline_tries: Dict[str, int] = {}  # lobby -> failed declines this run (a lost connection: tried again)
        self._declined_at: Dict[str, float] = {}  # lobby -> when its last decline was sent (time.time())
        self._redeclines: Dict[str, int] = {}  # lobby -> declines sent again because it still waited (REDECLINE_SECONDS)
        self._waiting: set = set()  # lobbies said to wait for an invited player's answer (lobby_wait), once each
        self._refused_states: set = set()  # (game, state digest) the engine refused or failed on, said once each
        self._decide_failures: Dict[tuple, int] = {}  # (game, state digest) -> decisions that raised (decide_failed)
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
        with _RECORD_LOCK:  # the main loop and the parallel workers' reader thread both log
            self._record(game_id, event, row)

    def _record(self, game_id: Optional[str], event: str, row: dict):
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a") as fh:
                head = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "game": game_id, "event": event,
                        "model": getattr(self, "model_label", None)}
                if getattr(self, "dry_run", False):  # the dashboard credits no model with a dry run's events
                    head["dry_run"] = True
                fh.write(json.dumps({**head, **row}, default=str) + "\n")
        except OSError:
            return
        if event in ("game_found", "turn_done", "game_over", "game_summary"):
            try:
                write_dashboard(self.log_path, self.log_path.with_name("dashboard.html"))
            except Exception:  # noqa: BLE001  (the page is a convenience: never stop a game for it)
                pass

    def note_turn(self, game_id: str, owner: str, deadline: Optional[float] = None):
        """Say when a game's turn changes hands: the opponent's turn starting, and ending (with how long it took).
        `deadline` is the opponent's turn deadline (epoch seconds) when the game list shows one."""
        if self.worker:
            return
        game_id = str(game_id)
        was = self.turn_owner.get(game_id)
        if was is not None and was[0] == owner:
            return
        now = time.time()
        self.turn_owner[game_id] = (owner, now)
        if owner == "theirs":
            left = None if deadline is None else deadline - now
            self.say(f"{self.tag(game_id)} opponent's turn"
                     + (f" (their deadline in {_duration(left)})" if left is not None and left > 0 else ""))
            self.record(game_id, "turn_change", owner=owner)
        elif was is not None and was[0] == "theirs":
            self.say(f"{self.tag(game_id)} opponent ended their turn (took {_duration(now - was[1])}): our turn")
            self.record(game_id, "turn_change", owner=owner, their_seconds=round(now - was[1], 1))
        else:
            self.say(f"{self.tag(game_id)} our turn")
            self.record(game_id, "turn_change", owner=owner)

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
            self.clock[gid] = summary_clock(row, self.account_id)
            if not hasattr(self, "their_clock"):
                self.their_clock = {}
            self.their_clock[gid] = summary_their_clock(row, self.account_id)
            if not facts.get("ended"):
                self._check_playable(gid, row, facts)
                owner, deadline = summary_turn(row, self.account_id)
                self.listed_owner[gid] = owner
                if owner is not None:
                    self.note_turn(gid, owner, deadline)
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
            if facts.get("players_ranked") and facts.get("opponent"):
                # an ended game of 3 or more players: its lines name the best placed other human, the player whose
                # score and Elo they show (the open row and game_found name another); _meet keeps it
                self.info[gid].update(opponent=facts["opponent"], opponent_tribe=facts.get("opponent_tribe", "?"),
                                      ranked=True)
            self.record(gid, "game_summary", summary=row, facts=facts, ratings=rating_fields(row))
            opp = f"opponent Elo {facts['opponent_rating']}" if facts.get("opponent_rating") is not None else ""
            if facts.get("ended") and facts.get("result"):
                after, change = facts.get("rating_after"), facts.get("rating_change")
                elo = (f"bot Elo {after - change} -> {after} ({change:+d})" if isinstance(after, int)
                       and isinstance(change, int) else "")
                if facts.get("lost_to") == "computer":
                    opp = f"best placed human: rank {facts.get('their_rank', '?')}"
                self.say(f"{self.tag(gid)} rated result: {facts['result'].upper()}"
                         + (" (a computer player placed above the bot)" if facts.get("lost_to") == "computer" else "")
                         + f", score {facts.get('our_score')} vs {facts.get('their_score')}; "
                         + "; ".join(x for x in (elo, opp) if x))
            elif opp:
                self.say(f"{self.tag(gid)} in the game list: {opp} "
                         f"({facts.get('opponent_games', '?')} multiplayer games played)")

    def filter_invitations(self, reply, tribe=None):
        """The client's lobby-invitation list without the lobbies the bot will not join (lobby_problem: another map
        size, an accepted player's app on an older rules version, more players than the engine reads; tribe_problem:
        a lobby that disables the bot's tribe), judged while they wait for our answer (the list also holds lobbies we
        accepted). The refused lobbies the client would have answered are kept for decline_invitations. A lobby
        whose only problem is an invited player on an older app who has not answered (lobby_wait) is left out too,
        but not declined: it is judged again on every pass, and accepted if that player declines. Each
        invitation is logged once per run: its plain settings, its participants without names or ids, and the shape
        of its other fields (no values). It never raises: the client would reconnect the account on every pass (every
        game would wait), so a failure is said once and the list goes on unfiltered."""
        self._declinable = []
        try:
            return self._filter_invitations(reply, tribe)
        except Exception as e:  # noqa: BLE001
            if not getattr(self, "_filter_failed", False):
                self._filter_failed = True
                self.say(f"invitations could not be checked ({type(e).__name__}: {str(e)[:80]}): the client answers "
                         "them unfiltered")
            return reply

    def _filter_invitations(self, reply, tribe=None):
        lobbies = _field(reply, "Lobbies")
        if not isinstance(lobbies, list):
            return reply
        keep, declinable, pending = [], [], set()
        me = self.account_id or BOT_ACCOUNT_ID
        for lobby in lobbies:
            lid = str(_field(lobby, "Id"))
            size = _find_field(lobby, ("mapsize", "map_size"))
            ours = our_invitation_state(lobby, me)  # 1: waiting for our answer; None: our seat cannot be read
            if ours == 1:
                pending.add(lid)
            judged = ours in (None, 1)
            problem = ((lobby_problem(lobby, size, self.rules_version(), me) or tribe_problem(lobby, tribe))
                       if judged else None)
            wait = lobby_wait(lobby, self.rules_version(), me) if judged and problem is None else None
            decline = problem is not None and ours == 1 and _private(lobby)  # one the client would have answered
            first = lid not in self._invitations
            if first:
                self._invitations.add(lid)
                items = lobby.items() if isinstance(lobby, dict) else []
                self.record(None, "invitation", lobby=lid, map_size=size,
                            settings={k: v for k, v in items if not isinstance(v, (dict, list))},
                            participants=lobby_participants(lobby, me),
                            shape={k: _shape(v) for k, v in items if isinstance(v, (dict, list))},
                            refused=problem[0] if problem else None, waiting=wait[0] if wait else None)
                if problem and not decline:  # a declined one is said when its answer is sent
                    self.say(f"invitation {problem[0]}: not accepted ({problem[1]})")
            if wait and lid not in self._waiting:
                self._waiting.add(lid)
                self.say(f"invitation {wait[0]}: not answered yet ({wait[1]})")
                if not first:
                    self.record(None, "invitation_waiting", lobby=lid, waiting=wait[0])
            if problem:
                if decline:
                    declinable.append((lid, _field(lobby, "Id"), problem))
                continue
            if wait:
                continue  # neither accepted nor declined while that player may still join
            keep.append(lobby)
        # a lobby declined this run stays declined while it waits for our answer (a decline may take a pass to show);
        # once it has left that state (declined, gone), a new invitation to it is judged and answered again. One that
        # still waits REDECLINE_SECONDS after its decline was sent was most likely invited again before the next read
        # of the list: it is declined again, at most DECLINE_TRIES times a run
        now = time.time()
        for lid in self.declined & pending:
            sent = self._declined_at.get(lid)
            if sent is not None and now - sent >= REDECLINE_SECONDS and self._redeclines.get(lid, 0) < DECLINE_TRIES:
                self._redeclines[lid] = self._redeclines.get(lid, 0) + 1
                self.declined.discard(lid)
        self.declined &= pending
        self._decline_tries = {lid: n for lid, n in self._decline_tries.items() if lid in pending}
        self._declined_at = {lid: t for lid, t in self._declined_at.items() if lid in self.declined}
        self._redeclines = {lid: n for lid, n in self._redeclines.items() if lid in pending}
        self._declinable = declinable
        if len(keep) == len(lobbies):
            return reply
        key = next(k for k in reply if k.lower() == "lobbies")
        return {**reply, key: keep}

    def decline_invitations(self, call, tribe):
        """Answer No to the invitations of the last filtered list that the bot will not join (left unanswered, their
        hosts waited for an answer that never came). The game's answer has no text, so the host sees a plain decline,
        not the reason (the console and the log say it). Sent once per lobby per run, only
        for a private lobby whose seat of ours waits for our answer (those the client would have answered), never in
        a dry run. It never raises (the client would reconnect the account): an answer the backend refuses is said
        and logged, and not sent again this run; one lost with the connection (_connection_failed) stops this pass's
        declines and is sent again on a later pass, up to DECLINE_TRIES times."""
        todo, self._declinable = self._declinable, []
        try:
            self._decline(call, tribe, todo)
        except Exception as e:  # noqa: BLE001
            self.say(f"invitations could not be declined ({type(e).__name__}: {str(e)[:80]})")

    def _decline(self, call, tribe, todo):
        dry = bool(getattr(self, "dry_run", False))
        for lid, raw_id, (what, why) in todo:
            if lid in self.declined:
                continue
            self.declined.add(lid)
            try:
                if not dry:
                    call("RespondToLobbyInvitation", [{"LobbyId": str(uuid.UUID(str(raw_id))), "Accepted": False,
                                                        "TribeId": tribe, "TribeSkinId": 0}])
            except Exception as e:  # noqa: BLE001
                error = f"{type(e).__name__}: {str(e)[:160]}"
                tries = self._decline_tries[lid] = self._decline_tries.get(lid, 0) + 1
                if _connection_failed(e) and tries < DECLINE_TRIES:
                    self.declined.discard(lid)  # sent again on a later pass, once the client has reconnected
                    self.say(f"invitation {what}: declining it failed ({error[:100]}); trying again on a later pass")
                    self.record(None, "invitation_declined", lobby=lid, refused=what, error=error, again=True)
                    return  # the connection is down: the other declines wait for a later pass too
                self.say(f"invitation {what}: not accepted ({why}); declining it failed ({error[:100]})")
                self.record(None, "invitation_declined", lobby=lid, refused=what, error=error)
                if _connection_failed(e):
                    return  # given up for this lobby, but the connection is down: the others wait for a later pass
                continue
            if not dry:
                self._declined_at[lid] = time.time()
            self.say(f"invitation {what}: declined ({why})" + ("  (dry run: not sent)" if dry else ""))
            self.record(None, "invitation_declined", lobby=lid, refused=what)

    def rules_version(self) -> int:
        """The rules version engine_fast reads (the client is told it too, and refuses states of another)."""
        return int(getattr(getattr(self, "ef", None), "RULES", 124))

    def _check_playable(self, game_id: str, row: dict, facts: dict):
        """An open game of the list the bot cannot play (unplayable_reasons): said and logged once per run (again
        after a restart), and kept for urgent (it holds no other game back) and refuse. Kept for the run: a game's
        players do not change, and the 3 games of another rules version sent states of that version to the end."""
        if game_id in self.unplayable:
            return
        reasons = unplayable_reasons(row, self.rules_version())
        if not reasons:
            return
        self.unplayable[game_id] = reasons
        tag = (f"[{game_id[:8]} vs {facts['opponent']}]" if game_id not in self.info and facts.get("opponent")
               else self.tag(game_id))
        self.say(f"{tag} the bot cannot play this game: {'; '.join(reasons.values())}. It will not move in it, so "
                 "the game is lost on time (resign it in the app to end it sooner)")
        self.record(game_id, "unplayable_game", reasons=reasons)

    def refuse(self, game_id):
        """A game of more players than the engine reads, or one the engine gave up (cannot_continue: a resignation in
        a game of 3 or more players): raise
        ValueError with the reason (the client shows it and goes on with the other games) instead of loading states
        the engine refuses every time. A game of another rules version is not refused here: the client refuses its
        states before the bot sees them, so a state of it that gets here is on the engine's version, and is played."""
        reasons = self.unplayable.get(str(game_id), {})
        why = reasons.get("players") or reasons.get("engine")
        if why is not None:
            raise ValueError(f"cannot play: {why}")

    def cannot_continue(self, game_id: str, state: bytes = b""):
        """A loaded state that the engine refused (or failed on): no move, and not a game over (the engine cannot say
        who won). After a resignation or removal in a game of 3 or more players the engine refuses every later state
        ("resignation outcome beyond two players not implemented"): that game is given up for the run, said and
        logged once as an unplayable game; urgent skips it, refuse stops its later states before the engine (through a
        worker's record), and its end is logged when the server lists it as ended (game_over "unknown": the dashboard
        takes the result from the game list). Any other refusal or failure may belong to that state alone: it is said
        and logged once per state (engine_refused_state), and the game's next state is loaded as usual."""
        game_id = str(game_id)
        try:
            reason = self.game.reason()
        except Exception:  # noqa: BLE001
            reason = ""
        if not reason or reason == "None":
            reason = f"status {self.game.status}"
        if "resignation outcome" in reason:
            if "engine" in self.unplayable.get(game_id, {}):
                return
            why = "a player resigned or was removed, which the engine handles only in 2-player games"
            self.unplayable.setdefault(game_id, {})["engine"] = why
            self.say(f"{self.tag(game_id)} the bot cannot go on in this game: {why}. It will not move in it again, so "
                     "the game is lost on time (resign it in the app to end it sooner)")
            self.record(game_id, "unplayable_game", reasons={"engine": why})
            return
        import hashlib
        key = (game_id, hashlib.sha256(state or b"").hexdigest()[:12])
        if key in self._refused_states:
            return
        self._refused_states.add(key)
        verb = "failed on" if self.game.status == pe.STATUS_FAILED else "refused"
        self.say(f"{self.tag(game_id)} the engine {verb} this state ({reason[:120]}): no move on it; the game waits for "
                 "its next state")
        self.record(game_id, "engine_refused_state", status=int(self.game.status), reason=reason[:200])

    def decide_failed(self, game_id: str, state: bytes) -> int:
        """A decision raised in the main process (--workers 0, or every worker gone for good). An unreadable or
        refused state is already off our turn (decide). Any other error may not repeat (a sampled world refused), so
        the game keeps its place on the clock and is asked again, as a worker's error is, until the same state has
        failed ERROR_RETRIES times: from then on it holds no other game back. Returns the failures of this state."""
        import hashlib
        game_id = str(game_id)
        key = (game_id, hashlib.sha256(state or b"").hexdigest())
        n = self._decide_failures[key] = self._decide_failures.get(key, 0) + 1
        if n >= ERROR_RETRIES:
            self.our_turn[game_id] = False
        return n

    def seconds_left(self, game_id: str) -> Optional[float]:
        """Our turn's time left in a game (until its deadline, plus our time bank), or None when the game list
        shows no deadline of ours."""
        deadline, bank, _ = self.clock.get(game_id, (None, 0.0, None))
        return None if deadline is None else deadline - time.time() + bank

    def is_live(self, game_id: str) -> bool:
        return self.clock.get(game_id, (None, 0.0, None))[2] == -1

    def urgent(self) -> Dict[str, float]:
        """Games on our turn whose clock is short (every live game, any game under URGENT_SECONDS): game -> seconds
        left. While one is waiting for our moves the other games wait, as the client plays one move per game per
        pass and a search in another game would spend this game's clock."""
        out = {}
        for gid in self.clock:
            if self.playing is not None and gid not in self.playing:
                continue  # ended, or not a game the client plays (matchmaking, tournament)
            if gid in self.unplayable:
                continue  # the bot never moves in it (a live one would otherwise hold the others back)
            left = self.seconds_left(gid)
            if left is None or left < -30 or not self.our_turn.get(gid, True):
                continue
            if self.is_live(gid) or left < URGENT_SECONDS:
                out[gid] = left
        return out

    def tag(self, game_id) -> str:
        i = self.info.get(str(game_id))
        short = str(game_id)[:8]
        return f"[{short} vs {i['opponent']} ({i['opponent_tribe']})]" if i else f"[{short}]"

    def _players(self) -> list:
        try:
            return json.loads(self.batch.export_state(0))["game"]["state"]["players"][:2]
        except Exception:  # noqa: BLE001
            return []

    def _phase(self):
        """(phase, player id to move) of the loaded game, from its state: phase 3 is the final turn, which waits for
        EndMatch (the game list's state 3), 4 is ended. (None, None) when it cannot be read."""
        try:
            st = json.loads(self.batch.export_state(0))["game"]["state"]
            return int(st["current_state"]), int(st["players"][int(st["current_player_index"])]["action"]["id"])
        except Exception:  # noqa: BLE001
            return None, None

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
        old = self.info.get(game_id) or {}
        if old.get("ranked"):  # an ended game of 3+ players: the best placed other human (note_summaries) stays
            info.update(opponent=old["opponent"], opponent_tribe=old["opponent_tribe"], ranked=True)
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
        """The seat that plays a game, made at its first decision (the game is loaded). With --f3, a game of 3 or more
        players gets the plain policy: f3's search, world sampler and reply model know one opponent only. Said and
        logged once (plain_policy), and its moves are logged under the plain policy's label."""
        from tools import unit_safety as us
        players = self._player_count() if self.use_f3 else None
        if self.use_f3 and (players or 0) <= 2 and self.seat_id <= 2:
            seat = self.f3_seat()
            seat.reset(zlib.crc32(str(game_id).encode()) % (2 ** 31))
            guard = us.guard_search(seat).real if self.unit_safety else None
            return GameSeat(seat, LoadedGame(self.batch, self.ef), guard=guard)
        seat = pe.PolicySeat(self.encoder.copy(), self.snap.act)
        seat.reset()
        guard = us.guard_seat(seat) if self.unit_safety else None
        label = None
        if self.use_f3:
            label = model_label(self.model_path, False)
            what = (f"a game of {players} players" if players and players > 2
                    else f"seat {self.seat_id}, so a game of 3 or more players")
            self.say(f"{self.tag(game_id)} {what}: f3 searches 2-player games only, so the bot plays this one with the "
                     f"plain policy ({label})")
            self.record(game_id, "plain_policy", players=players, seat=self.seat_id, label=label)
        return GameSeat(seat, guard=guard, label=label)

    def _player_count(self) -> Optional[int]:
        """The loaded game's players, Nature not counted (public_setup), or None when its state cannot be read."""
        try:
            return int(public_setup(self.batch, 0)["opponents"]) + 1
        except Exception:  # noqa: BLE001
            return None

    def load(self, state: bytes):
        """Put the backend's state in slot 0 for the bot's account. Returns the index the command is sent with, or
        None when the bot is not to move (another player's turn, or the game is over)."""
        seat, index = self.batch.load(0, state, self.account_id)
        self.seat_id = int(seat)
        self.commands = int(index)  # the index a command is sent with, also once the game is over (EndMatch)
        self.game._turn = self.game._other = None
        self.game.snapshot_ids()
        if self.game.status != pe.STATUS_PLAYING:
            return None
        return int(index)

    def capture_state(self, game_id: str, state: bytes):
        """Keep every distinct state of our games (states/<game>/<ms>_<sha12>.bin), so finished games can be replayed
        into training examples (tools/human_replay.py). They hold the whole game, fog included: private (mode 600),
        never committed or uploaded, and never read by the bot while it plays."""
        if self.log_path is None or not state:
            return
        import hashlib
        digest = hashlib.sha256(state).hexdigest()[:12]
        seen = self._captured.setdefault(game_id, set())
        if digest in seen:
            return
        seen.add(digest)
        folder = self.log_path.parent / "states" / str(game_id)
        try:
            for d in (folder.parent, folder):  # both private (mkdir's parents=True would not apply the mode)
                d.mkdir(mode=0o700, parents=True, exist_ok=True)
                d.chmod(0o700)
            if any(folder.glob(f"*_{digest}.bin")):
                return
            path = folder / f"{int(time.time() * 1000)}_{digest}.bin"
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as fh:
                fh.write(state)
        except OSError:
            pass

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
        if status in (pe.STATUS_EMPTY, pe.STATUS_PLAYING, pe.STATUS_REFUSED, pe.STATUS_FAILED):
            return False  # refused or failed: the engine cannot tell whether the game is over (cannot_continue)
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
            why = {pe.STATUS_TRUNCATED: "the action limit was reached"}.get(
                status, "capital taken" if winner > 0 else "game ended")
        self.say(f"{self.tag(game_id)} GAME OVER: {result}, {why}")
        self.record(game_id, "game_over", result=result.lower(), reason=why, our_seat=me, winner=winner,
                    status=status)
        return True

    def check_missing(self, listed, read_state, capture: bool = True, now: Optional[float] = None) -> None:
        """Games we played (this run or earlier runs in the log) that have no result yet and that the backend's game
        list shows neither open nor ended. A game can leave the list without an ended row (Dec 19: a 2-player game
        after its third skipped turn), so its end was never reported. Each such game's state is read (by id, as the
        ended path does), captured, and its end reported from it (report_end: who won and why). A state that shows no
        end, or that cannot be read, is said and logged once per run (game_missing) and read again after
        MISSING_RECHECK_SECONDS. Never raises: the client would reconnect the account."""
        if self.account_id is None:
            return
        now = time.time() if now is None else float(now)
        checked = self.__dict__.setdefault("_missing_checked", {})
        noted = self.__dict__.setdefault("_missing_noted", set())
        listed = {str(g) for g in listed}
        for gid in sorted(str(g) for g in self.seen - self.reported):
            if gid in listed or now - checked.get(gid, float("-inf")) < MISSING_RECHECK_SECONDS:
                continue
            checked[gid] = now
            detail = {}
            try:
                state = read_state(gid)
                if capture:
                    self.capture_state(gid, state)
                if self.report_end(gid, state):
                    continue
                detail = {"status": getattr(self.game, "status", None)}
            except Exception as e:  # noqa: BLE001
                detail = {"error": type(e).__name__}
            if gid in noted:
                continue
            noted.add(gid)
            why = (f"its state could not be read ({detail['error']})" if "error" in detail
                   else f"its last state shows no end (status {detail.get('status')})")
            self.say(f"{self.tag(gid)} not in the game list any more and {why}: no result yet "
                     f"(checked again every {MISSING_RECHECK_SECONDS // 60} minutes)")
            self.record(gid, "game_missing", **detail)

    def claim_win(self, game_id: str):
        """A game we won that the server still lists as open: send EndMatch, as the app does when the winner sees the
        victory screen. After some resignations the backend keeps the game in its final turn (no DateEnded) until
        EndMatch arrives, so the rating change waits and the replay cannot be watched. Sent only in the final turn
        (phase 3, never again once ended) and only when we are the player to move: engine_fast writes the mover as a
        command's player, and a command the backend refuses costs the client a reconnect. The client calls decide
        only for games it lists as open, and its journal never sends the same command twice for one state."""
        if self.game.status != pe.STATUS_ENDED or self.seat_id <= 0 or self.game.winner() != self.seat_id:
            return None
        game_id = str(game_id)
        phase, mover = self._phase()
        if phase != FINAL_TURN_PHASE:
            return None
        first = (game_id, mover == self.seat_id) not in self.claimed
        self.claimed.add((game_id, mover == self.seat_id))
        if mover != self.seat_id:
            if first:
                self.say(f"{self.tag(game_id)} we won but the game is still open and the opponent is to move: "
                         "the bot cannot end it (open it in the app to end it)")
                self.record(game_id, "end_match_waiting", mover=mover)
            return None
        if first:
            self.say(f"{self.tag(game_id)} we won and the game is still open: ending it (EndMatch)"
                     + ("  (dry run: not sent)" if self.dry_run else ""))
            self.record(game_id, "end_match", index=self.commands, dry_run=self.dry_run)
        if self.dry_run:
            return None
        return end_match_command(int(self.ef.RULES), self.seat_id), self.commands

    def timeout_move(self, game_id: str, state: bytes):
        """The opponent's turn is over their deadline and time bank (by TIMEOUT_GRACE_SECONDS, from the game list):
        end it as the server ends a timed-out turn (timed_out_command), or EndMatch if the game is in its final
        turn. Said and logged once per state; the client's journal never sends the same command twice for one
        state, and a command the backend refuses leaves the game as it was. None otherwise (or in a dry run)."""
        game_id = str(game_id)
        clock = (getattr(self, "their_clock", None) or {}).get(game_id)
        if not clock or clock[0] is None:
            return None
        deadline, bank, _, holder = clock
        over = time.time() - (deadline + float(bank or 0.0))
        if over < TIMEOUT_GRACE_SECONDS:
            return None
        # games to kick a timed-out opponent in: game id prefixes (8+ characters), one per line, in kick_games.txt
        # beside the log, or in POLYAI_KICK_GAMES (comma separated)
        wanted = os.environ.get("POLYAI_KICK_GAMES", "").replace(",", "\n")
        if getattr(self, "log_path", None) is not None:
            try:
                wanted += "\n" + Path(self.log_path).with_name("kick_games.txt").read_text()
            except OSError:
                pass
        lines = [k.strip() for k in wanted.split("\n") if len(k.strip().split(":")[0]) >= 8]
        hits = [k for k in lines if game_id.startswith(k.split(":")[0])]
        kick, stamp_self = bool(hits), any(k.endswith(":self") for k in hits)
        if not kick and os.environ.get("POLYAI_END_TIMED_OUT_TURNS") != "1":
            return None  # off: the backend refused an EndTurn sent for a timed-out opponent (Dec 16, RuntimeError)
        found = timed_out_command(state, holder, getattr(self, "account_id", None), kick=kick, stamp_self=stamp_self)
        if found is None:
            return None
        command, index, what = found
        if not hasattr(self, "timeouts"):
            self.timeouts = set()
        if (game_id, index) not in self.timeouts:
            self.timeouts.add((game_id, index))
            self.say(f"{self.tag(game_id)} the opponent ran out of time ({_duration(over)} past their deadline): "
                     f"{what}" + ("  (dry run: not sent)" if self.dry_run else ""))
            self.record(game_id, "opponent_timeout", action=what, index=index, overdue_seconds=round(over),
                        dry_run=self.dry_run)
        if self.dry_run:
            return None
        return command, index

    def skip_timed_out(self, account, playing, read_state):
        """Skip the turn of an opponent past their deadline and time bank (by TIMEOUT_GRACE_SECONDS, from the game
        list), as a player does in the app (the player's timer, then Skip turn): the backend's SkipTurn call with the
        game, its current turn and IsAutoSkip false, not a game command (the backend refuses an EndTurn or a Resign
        sent for another player). Only when the game's player to move is the account whose deadline passed (never us,
        Nature or a computer player) and the game is being played. Tried once per state, said and logged; a refusal
        is caught here (no reconnect). Off with POLYAI_SKIP_TIMED_OUT=0."""
        if os.environ.get("POLYAI_SKIP_TIMED_OUT", "1") == "0" or self.account_id is None:
            return
        import hashlib
        tried = self.__dict__.setdefault("_skips_tried", set())
        only = None  # skip_games.txt beside the log (game id prefixes, one per line): only those games
        if getattr(self, "log_path", None) is not None:
            try:
                only = [k.strip() for k in Path(self.log_path).with_name("skip_games.txt").read_text().split() if k.strip()]
            except OSError:
                only = None
        for gid in list(playing):
            gid = str(gid)
            if only is not None and not any(gid.startswith(k) for k in only):
                continue
            clock = (getattr(self, "their_clock", None) or {}).get(gid)
            if not clock or clock[0] is None or gid in self.unplayable:
                continue
            deadline, bank, _, holder = clock
            over = time.time() - (deadline + float(bank or 0.0))
            if over < TIMEOUT_GRACE_SECONDS:
                continue
            try:
                state = read_state(gid)
            except Exception:  # noqa: BLE001
                continue
            key = (gid, hashlib.sha256(state).hexdigest())
            if key in tried:
                continue
            tried.add(key)
            found = timed_out_command(state, holder, self.account_id)
            if found is None or "EndMatch" in found[2]:
                continue
            from tools.human_games import binfmt
            turn = int(binfmt.read_blob(bytes(state), True).state.current_turn)
            try:
                # UserId: the player skipped (without it the backend answers "User not participating in game")
                skip_turn_call(account.hub, [{"GameId": gid, "UserId": holder, "TurnNumber": turn, "IsAutoSkip": False}])
            except Exception as e:  # noqa: BLE001
                self.say(f"{self.tag(gid)} the opponent ran out of time ({_duration(over)} past their deadline): "
                         f"Skip turn refused ({type(e).__name__}: {str(e)[:60]})")
                self.record(gid, "opponent_skip", ok=False, turn=turn, overdue_seconds=round(over),
                            error=f"{type(e).__name__}: {str(e)[:120]}")
                continue
            self.say(f"{self.tag(gid)} the opponent ran out of time ({_duration(over)} past their deadline): "
                     f"skipped their turn {turn}")
            self.record(gid, "opponent_skip", ok=True, turn=turn, overdue_seconds=round(over))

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
        score = rows.get(me, -1)
        # the opponent's (with 3 or more players, the best other score) once we have met them: unmet rows have seat -1
        opp_score = max((v for seat, v in rows.items() if seat > 0 and seat != me), default=None)
        counts = Counter(k for k in g.turn_moves if k != "EndTurn")
        what = ", ".join(f"{n} {k}" for k, n in counts.most_common()) or "nothing"
        self.say(f"{self.tag(game_id)} turn {g.turn_no} done in {g.turn_seconds:.0f}s: {what}. "
                 f"Stars {sc.get('stars', '?')}, cities {cities}, score {score}"
                 + (f" vs {opp_score}" if opp_score is not None else ""))
        extra = ({"unit_safety": True, "unit_safety_vetoes": g.turn_vetoes, "unit_safety_vetoes_game": g.vetoes}
                 if g.guard is not None else {})
        if g.label:
            extra["model"] = g.label  # the dashboard names the game by its moves' labels
        self.record(game_id, "turn_done", turn=g.turn_no, moves=dict(counts), seconds=round(g.turn_seconds, 1),
                    stars=sc.get("stars"), cities=cities, score=score, opponent_score=opp_score, **extra)

    def choose(self, game_id: str) -> int:
        """The checkpoint's move for the loaded turn (an index into its legal moves)."""
        turn = self.game.turn()
        names = list(turn.names["scalar_fields"])
        game_turn = int(turn.scalars[names.index("turn")])  # = the mover's turns ended (2 players)
        g = self.games.get(game_id)
        if g is None:
            g = self.games[game_id] = self.new_seat(game_id)
        now = time.time()
        if g.fast_end is not None and g.turn_no == game_turn:
            # the time from our last move without search to this call: one real round trip (send, the server, the
            # client's next look, a worker's pipe), measured instead of assumed
            self.trip_samples = (getattr(self, "trip_samples", []) + [min(now - g.fast_end, TRIP_SAMPLE_CAP)])[-16:]
        g.fast_end = None
        if g.turn_no != game_turn:  # a new turn of ours
            g.turn_no, g.turn_moves, g.turn_seconds, g.turn_fast_said = game_turn, [], 0.0, False
            g.turn_vetoes = 0
        vetoes0 = g.guard.counts["vetoes"] if g.guard is not None else 0
        n = g.decisions.get(game_turn, 0)
        left = self.seconds_left(game_id)
        guessed = left is None and self.is_live(game_id)
        if guessed:
            # our turn, but the game list fetched this pass still shows the opponent's: the turn has just begun.
            # Guess this game's shortest recent turn (a time bank shrinks), LIVE_TURN_GUESS_SECONDS before any
            left = min([LIVE_TURN_GUESS_SECONDS] + g.turn_budgets[-3:])
        elif left is not None and n == 0:
            g.turn_budgets = (g.turn_budgets + [left])[-6:]
        if g.game is None:
            fast, why = False, ""
        elif g.turn_fast_said:  # once a turn runs short it stays without search (the clock only runs down)
            fast, why = True, ""
        else:
            fast, why = self._clock_says_fast(g, n, left)
        searched = False
        if n >= MAX_DECISIONS_PER_TURN:
            index = pe.end_turn_index(turn)
        elif fast and getattr(g.seat, "worlds", 0):
            # no time for the search: the checkpoint's argmax, played through the search seat's own unplanned-move
            # path so its memories (the extra inputs', the world sampler's) see this move as they see searched ones
            if not g.turn_fast_said and not guessed:  # a verdict from the guessed clock is not kept for the turn
                g.turn_fast_said = True
                self.say(f"{self.tag(game_id)} {why}: the rest of this turn without search")
            s = g.seat
            s.plan_turn = game_turn
            s.replans_this_turn = max(int(s.replans_this_turn), int(s.max_replans) + 1)
            s.queue, s.queue_views, s.check_view = [], [], None
            g.game.refresh()
            index = int(s.move_game(g.game))
            g.game.note_move(index)
        elif g.game is not None:  # f3: the search reads the loaded game through world_sampler.OwnView
            t0 = time.perf_counter()
            g.game.refresh()
            index = int(g.seat.move_game(g.game))
            g.game.note_move(index)
            g.f3_seconds = (g.f3_seconds + [time.perf_counter() - t0])[-12:]
            searched = True
        else:
            index = int(g.seat.move(turn, min(game_turn, self.horizon - 1)))
        g.fast_end = None if searched else time.time()  # a search's own time is not a round trip
        g.decisions[game_turn] = n + 1
        g.last_vetoes = (g.guard.counts["vetoes"] - vetoes0) if g.guard is not None else 0
        g.vetoes += g.last_vetoes
        g.turn_vetoes += g.last_vetoes
        return index

    def _clock_says_fast(self, g: "GameSeat", n: int, left: Optional[float]):
        """Whether this move must skip the search to finish the turn in time, and why. A search cannot be stopped
        halfway, so one starts only if it should end with enough left to play the turn's remaining moves without
        search (each about a round trip to the server) plus a few seconds in hand; all other time goes to search.
        Time left = our turn's deadline plus our time bank, from the game list. The search's cost is this game's
        slowest recent search decision with a fifth again as margin."""
        if left is None:
            return False, ""
        usual = sum(g.turn_lengths[-6:]) / len(g.turn_lengths[-6:]) if g.turn_lengths else 10.0
        moves_after = max(usual - n - 1, 1.0)
        trip = WORKER_MOVE_ROUND_TRIP_SECONDS if self.worker else MOVE_ROUND_TRIP_SECONDS
        samples = sorted(getattr(self, "trip_samples", [])[-9:])
        if len(samples) >= 3:  # the measured round trip (median of the recent ones) when it is longer
            trip = max(trip, samples[len(samples) // 2])
        reserve = moves_after * trip + CLOCK_MARGIN_SECONDS
        need = 1.2 * max(g.f3_seconds[-6:]) if g.f3_seconds else F3_FIRST_GUESS_SECONDS
        if left - need < reserve:
            return True, f"{left:.0f}s left (a search takes ~{need:.0f}s; ~{reserve:.0f}s kept to finish the turn)"
        return False, ""

    def decide(self, game_id, state: bytes):
        """polybots-client's callback: None to wait, or (command, index)."""
        game_id = str(game_id)
        self.seen.add(game_id)
        urgent = {} if self.worker else self.urgent()  # a worker thinks for its games only: nothing to hold back
        if urgent and game_id not in urgent:
            first = min(urgent, key=urgent.get)
            if self._deferring != first:
                self._deferring = first
                self.say(f"{self.tag(first)} on the clock ({urgent[first]:.0f}s left): other games wait for it")
            return None
        self._deferring = None if not urgent else self._deferring
        try:
            index = self.load(state)
        except Exception as e:  # noqa: BLE001
            e._polyai_unreadable = True  # the same every time for this state (a worker's answer is kept)
            self.our_turn[game_id] = False  # it cannot be moved: never urgent, it holds no other game back
            self._save_unreadable(game_id, state, e)
            raise
        if self.game.status in (pe.STATUS_REFUSED, pe.STATUS_FAILED):  # read, but the engine cannot go on with it
            self.our_turn[game_id] = False
            self.cannot_continue(game_id, state)
            return None
        if game_id not in self.info and self.game.status != pe.STATUS_EMPTY:
            self._meet(game_id)
        self.our_turn[game_id] = index is not None
        if self.listed_owner.get(game_id) is None and self.game.status == pe.STATUS_PLAYING:
            self.note_turn(game_id, "ours" if index is not None else "theirs")  # the game list does not say
        if index is None:
            self.report_end(game_id)  # the opponent resigned or the game otherwise ended (said once)
            # None unless we won and the server still lists the game as open, or the opponent ran out of time
            return self.claim_win(game_id) or self.timeout_move(game_id, state)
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
        g.turn_seconds += time.perf_counter() - t0
        kind = pe.move_kind(turn, choice)
        try:
            from tools.play_polybots import move_label
            label = move_label(turn, choice)
        except Exception:  # noqa: BLE001
            label = kind
        g.turn_moves.append(kind)
        vetoed = f"  (unit safety: {g.last_vetoes} unsafe move(s) vetoed)" if g.last_vetoes else ""
        self.say(f"{self.tag(game_id)} turn {game_turn}: {label}" + vetoed
                 + ("  (dry run: not sent)" if self.dry_run else ""))
        extra = {"unit_safety_vetoes": g.last_vetoes} if g.guard is not None else {}
        if g.label:
            extra["model"] = g.label  # the dashboard names the game by its moves' labels
        self.record(game_id, "move", turn=game_turn, kind=kind, label=label, legal=len(turn.moves), index=index,
                    dry_run=self.dry_run, **extra)
        if kind == "EndTurn":
            self._turn_summary(game_id, g, turn)
            g.turn_lengths = (g.turn_lengths + [len(g.turn_moves)])[-12:]
        g.last_index = index
        if self.dry_run:
            return None
        return self.batch.command(0, choice), index


def pass_games(playing: list, urgent: Dict[str, float]) -> list:
    """The games the client visits this pass: the most urgent first, and while any game is on a short clock only
    those. decide holds every other game back then anyway, and the client would still download each one's state
    first (~0.2 s a request, one move per game per pass: ~3 s a move with a dozen open games)."""
    playing = sorted(playing, key=lambda gid: (gid not in urgent, urgent.get(gid, 0.0)))
    focus = [gid for gid in playing if gid in urgent]
    return focus or playing


CLOCK_MARGIN_SECONDS = 3  # kept in hand at the end of a turn on the clock
TRIP_SAMPLE_CAP = 15.0  # a measured round trip longer than this is clipped (a pass spent on other games)
MOVE_ROUND_TRIP_SECONDS = 1.5  # a move without search through the client: think (~0.1 s), read, read again, send
WORKER_MOVE_ROUND_TRIP_SECONDS = 2.0  # the same through a worker (the pipe both ways, the client's next look)
LIVE_TURN_GUESS_SECONDS = 60.0  # a live turn's time left when the game list does not show our deadline yet (81 s seen)
F3_FIRST_GUESS_SECONDS = 10.0  # a search decision's cost before the game has timed one
END_MATCH_COMMAND = 22  # engine_fast's command kind for EndMatch (batch/src/lib.rs); the final turn's first move
FINAL_TURN_PHASE = 3  # the game's current_state while it waits for EndMatch (4 once ended)
END_TURN_COMMAND = 15  # engine_fast's command kind for EndTurn; the server ends a timed-out turn with it
TIMEOUT_GRACE_SECONDS = 120  # past an opponent's deadline and time bank before the bot ends their turn
MISSING_RECHECK_SECONDS = 3600  # a game of ours missing from the game list: its state is read at most this often


def end_match_command(rules_version: int, seat: int) -> bytes:
    """EndMatch as the backend takes it: the rules version (int32), then the command as engine_fast's
    wire::encode writes it: its kind (uint16), the player (one byte) and, for EndMatch, nothing else. A finished
    game offers no legal moves through Batch, so it is written here."""
    import struct
    return struct.pack("<iHB", int(rules_version), END_MATCH_COMMAND, int(seat))
URGENT_SECONDS = 900  # a game on our turn with less than this (or any live game) makes the others wait
DECLINE_TRIES = 3  # declines of one lobby that may fail with the connection in a run (each tried again on a later pass)
REDECLINE_SECONDS = 120  # a declined lobby still waiting for our answer this long after it was invited again: declined again
_RECORD_LOCK = __import__("threading").RLock()
BOT_ACCOUNT_ID = "03dbe843-0405-40f0-9e8d-39fd9630706a"  # polyAI#7317; the login line overrides it
COMPUTER_ID = "00000000-0000-0000-0000-000000000000"  # the user id of computer players and of Nature
ENGINE_MAX_PLAYERS = 5  # player entries engine_fast reads, Nature included ("players: short list of 5 is full")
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


def summary_players(data) -> tuple:
    """(the rules version the game was made with, its players as (user id, name)) from a game-list entry's
    gameSummaryData: it starts with the version (int32, as the game's states do), and each player is its id ('$' +
    36 characters) followed by a length-prefixed name. Computer players and Nature have the all-zero id (COMPUTER_ID).
    (None, []) when it cannot be read."""
    import base64
    import re
    import struct
    try:
        raw = base64.b64decode(data or "")
    except Exception:  # noqa: BLE001
        return None, []
    version = struct.unpack("<i", raw[:4])[0] if len(raw) >= 4 else None
    players = []
    for m in re.finditer(rb"\$([0-9a-f-]{36})", raw):
        at = m.end()
        if at < len(raw):
            n = raw[at]
            players.append((m.group(1).decode(), raw[at + 1:at + 1 + n].decode("utf-8", "replace")))
    return version, players


def summary_names(data) -> Dict[str, str]:
    """Player names by user id from a game-list entry's gameSummaryData (summary_players)."""
    return dict(summary_players(data)[1])


def _versions(value, depth: int = 0) -> list:
    """App versions from a participant's gameVersion: a number, or a list of {platform, gameVersion} (one entry per
    platform the player has used). Nested lists are read 4 deep."""
    if isinstance(value, bool) or depth > 4:
        return []
    if isinstance(value, int):
        return [value]
    if isinstance(value, list):
        return [v for x in value
                for v in _versions(_field(x, "gameVersion") if isinstance(x, dict) else x, depth + 1)]
    return []


def unplayable_reasons(row, rules_version: int) -> Dict[str, str]:
    """Why the bot cannot play a game, from its game-list entry: {"version": why, "players": why}, the ones that
    apply. Empty when it can, or when the entry does not say (a layout the checks do not trust says nothing).
    - version: gameSummaryData starts with the rules version the game was made with, as its states do, and
      polybots-client refuses a state of another version before the bot sees it (1ea8f79b, a529fde4, cbcd6257: hosts
      on 122 and 123, lost on time). Trusted only when a participant's app is on that version.
    - players: more than engine_fast reads (ENGINE_MAX_PLAYERS entries, Nature included): a host can add computer
      players to a lobby (2c1553cd: 2 humans, 4 computer players and Nature). Fewer are read and played (eb38730a).
      Trusted only when the entries with a user id are as many as the participants (computer players and Nature
      have the all-zero id; participators lists the humans)."""
    if not isinstance(row, dict):
        return {}
    version, players = summary_players(_field(row, "gameSummaryData"))
    seats = _field(row, "participators")
    seats = seats if isinstance(seats, list) else []
    reasons = {}
    apps = {v for p in seats for v in _versions(_field(p, "gameVersion"))}
    if version is not None and version != rules_version and version in apps:
        reasons["version"] = f"made with game version {version}; the engine reads {rules_version}"
    zero = sum(1 for uid, _ in players if uid == COMPUTER_ID)
    humans = sum(1 for p in seats if str(_field(p, "userId")) != COMPUTER_ID)
    if len(players) > ENGINE_MAX_PLAYERS and len(players) - zero == humans:
        nature = 1 if zero else 0
        reasons["players"] = (f"{len(players) - nature} players ({zero - nature} computer players); "
                              f"the engine reads at most {ENGINE_MAX_PLAYERS - 1}")
    return reasons


def lobby_problem(lobby, size, rules_version: int, me: str = BOT_ACCOUNT_ID) -> Optional[tuple]:
    """(what, why) when an invitation shows the bot cannot play its game, else None:
    - another map size: the engine slot and the checkpoint are 11x11 only;
    - a player who has accepted (state 2, the host included) and whose app is older than the engine's rules version:
      a game is made with its players' lowest version (b5935eeb: host on 124, an accepted player on 123, made with
      123; all 65 games of the log agree), and the client refuses states of another version. A player is older when
      none of their apps shows rules_version or newer (_older); one who lists no version is not judged. Newer apps
      are fine: the bot's own seat is on rules_version, so the lowest is at most that. An invited player who has not
      answered is not a problem yet (lobby_wait).
    - more players than engine_fast reads (ENGINE_MAX_PLAYERS entries with Nature): the lobby's computer players (its
      `bots` list), the humans who have accepted (state 2, the host included) and the bot. Players who accept or are
      added after the bot answers cannot be counted here: the game list says those (unplayable_reasons)."""
    if isinstance(size, int) and size != BOARD_SIZE:
        return f"to a {size}x{size} map", f"the bot plays {BOARD_SIZE}x{BOARD_SIZE} only"
    seats = _field(lobby, "participators")
    seats = seats if isinstance(seats, list) else []
    others = [p for p in seats if str(_field(p, "userId")) != me]
    older = sorted({_older(p, rules_version) for p in others if _field(p, "invitationState") == 2} - {None})
    if older:
        return (f"with a player on game version {'/'.join(map(str, older))}",
                f"a game is made with its players' lowest version; the engine reads {rules_version} only")
    bots = _field(lobby, "bots")
    zero = [p for p in others if str(_field(p, "userId")) == COMPUTER_ID]  # computer seats (not seen in lobbies)
    computers = (len(bots) if isinstance(bots, list) else 0) + len(zero)
    players = computers + sum(1 for p in others if p not in zero and _field(p, "invitationState") == 2) + 1
    if players > ENGINE_MAX_PLAYERS - 1:
        return (f"to a game of {players} players ({computers} computer players)",
                f"the engine reads at most {ENGINE_MAX_PLAYERS - 1}")
    return None


def _older(seat, rules_version: int) -> Optional[int]:
    """A participant's newest app version when it is older than rules_version, else None (on it or newer, or no
    version listed)."""
    versions = _versions(_field(seat, "gameVersion"))
    return max(versions) if versions and max(versions) < rules_version else None


def lobby_wait(lobby, rules_version: int, me: str = BOT_ACCOUNT_ID) -> Optional[tuple]:
    """(what, why) when a lobby waits on an invited player whose app is older than rules_version (invitation state 1,
    or one not seen before; 5 is declined or left), else None. If they join, the game is made with their version and
    the bot cannot play it; if they decline, it can. The bot neither accepts nor declines until they answer."""
    seats = _field(lobby, "participators")
    seats = seats if isinstance(seats, list) else []
    older = sorted({_older(p, rules_version) for p in seats if str(_field(p, "userId")) != me
                    and _field(p, "invitationState") not in (2, 5)} - {None})
    if not older:
        return None
    return (f"with an invited player on game version {'/'.join(map(str, older))}",
            "waiting for their answer: a game is made with its players' lowest version")


def _connection_failed(error: BaseException) -> bool:
    """Whether a hub call failed with the connection (closed, broken or timed out: polybots-client's ProtocolError
    and HubTimeout, websocket-client's exceptions, OSError), which the client recovers from by reconnecting, rather
    than the backend refusing that call ("backend operation rejected", "Hub invocation failed")."""
    name = type(error).__name__
    if isinstance(error, OSError) or name.startswith("WebSocket"):
        return True
    return name in ("ProtocolError", "HubTimeout") and "invocation failed" not in str(error)


def tribe_problem(lobby, tribe) -> Optional[tuple]:
    """(what, why) when a lobby disables the bot's tribe (the client never joins it), else None."""
    disabled = _field(lobby, "disabledTribes")
    if tribe is None or not isinstance(disabled, list) or tribe not in disabled:
        return None
    try:
        name = _tribe(tribe) or str(tribe)
    except Exception:  # noqa: BLE001
        name = str(tribe)
    return "that disables the bot's tribe", f"the bot plays {name} only"


def _private(lobby) -> bool:
    """A lobby the client answers (polybots_client.client.private: persistent, outside matchmaking and tournaments).
    False when the client cannot be imported: nothing is declined then."""
    try:
        from polybots_client.client import private
    except Exception:  # noqa: BLE001
        return False
    return bool(private(lobby))


def our_invitation_state(lobby, me: str):
    """Our seat's invitationState in a lobby (1: waiting for our answer, 2: accepted), or None when the lobby does
    not show exactly one seat of ours (the client answers only that one)."""
    seats = _field(lobby, "participators")
    mine = [p for p in seats if str(_field(p, "userId")) == me] if isinstance(seats, list) else []
    return _field(mine[0], "invitationState") if len(mine) == 1 else None


def lobby_participants(lobby, me: str) -> list:
    """An invitation's participants for the log, without names or ids: who (us, the host, another player; computer
    for the all-zero id, which lobbies have not been seen to use), their invitation state and app versions."""
    owner = str(_field(lobby, "ownerId"))
    out = []
    seats = _field(lobby, "participators")
    for p in seats if isinstance(seats, list) else []:
        uid = str(_field(p, "userId"))
        who = ("us" if uid == me else "host" if uid == owner else "computer" if uid == COMPUTER_ID else "other")
        out.append({"who": who, "invitation_state": _field(p, "invitationState"),
                    "versions": _versions(_field(p, "gameVersion"))})
    return out


def _shape(value, depth: int = 0):
    """A value's structure without its values: key names, list lengths (with the first item's shape) and scalar
    types, 4 levels deep."""
    if isinstance(value, dict):
        return {str(k): _shape(v, depth + 1) for k, v in value.items()} if depth < 4 else "dict"
    if isinstance(value, list):
        return [len(value), _shape(value[0], depth + 1) if value else None] if depth < 4 else "list"
    return type(value).__name__


def _tribe(tribe_type) -> Optional[str]:
    """The game list numbers tribes as the engine does (10 Oumaji, 7 Imperius, 12 Vengir)."""
    if not isinstance(tribe_type, int):
        return None
    from tools.play_polybots import tribe_name
    return tribe_name(tribe_type)


def _find_field(obj, names, depth=0):
    """The first value whose key's lower case is one of `names`, searching nested dicts and lists."""
    if depth > 4:
        return None
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in names:
                return v
        for v in obj.values():
            found = _find_field(v, names, depth + 1)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for v in obj[:32]:
            found = _find_field(v, names, depth + 1)
            if found is not None:
                return found
    return None


def _seconds(text) -> float:
    """A .NET TimeSpan ("01:21", "00:01:09.7925698", "1.02:03:04") in seconds; 0 when absent."""
    if not isinstance(text, str) or not text:
        return 0.0
    sign = -1.0 if text.startswith("-") else 1.0
    text = text.lstrip("-")
    try:
        first, *rest = text.split(":")
        days = 0.0
        if "." in first and rest:  # "d.hh:..."
            d, first = first.split(".", 1)
            days = float(d)
        parts = [float(first)] + [float(x) for x in rest]
    except ValueError:
        return 0.0
    while len(parts) < 3:
        parts.insert(0, 0.0)
    return sign * (days * 86400 + parts[0] * 3600 + parts[1] * 60 + parts[2])


def _epoch(text) -> Optional[float]:
    """A backend timestamp (UTC, up to 7 fraction digits, no zone) as epoch seconds."""
    if not isinstance(text, str) or not text:
        return None
    from datetime import datetime, timezone
    import re
    text = re.sub(r"(Z|[+-]00:?00)$", "", text.strip())  # UTC either way
    head, _, frac = text.partition(".")
    try:
        t = datetime.strptime(head, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return None
    return t + (float("0." + frac[:6]) if frac[:6].isdigit() else 0.0)


def summary_clock(row, me: Optional[str]) -> tuple:
    """(our turn's deadline as epoch seconds or None, our time bank in seconds, the time limit) from a game-list
    entry: the backend sets a deadline on the player whose turn it is; live games have time limit -1."""
    me = me or BOT_ACCOUNT_ID
    for p in _field(row, "participators") or []:
        if str(_field(p, "userId")) == me:
            return _epoch(_field(p, "dateCurrentTurnDeadline")), _seconds(_field(p, "timeBank")), _field(row, "timeLimit")
    return None, 0.0, _field(row, "timeLimit")


def skip_turn_call(hub, arguments: list):
    """The backend's SkipTurn (what the app's Skip turn button sends) through the client's hub connection.
    polybots-client's invoke allows only the calls the client makes itself, so this one (approved by Kevin, Dec 16)
    is framed and awaited as that invoke does (same message, same 20 s reply wait). Raises RuntimeError when the
    backend refuses it."""
    hub.sequence += 1
    invocation = str(hub.sequence)
    hub.send({"type": 1, "invocationId": invocation, "target": "SkipTurn", "arguments": arguments})
    deadline = time.monotonic() + 20
    while True:
        msg = hub.receive(deadline)
        if msg.get("type") == 3 and msg.get("invocationId") == invocation:
            if "error" in msg:
                raise RuntimeError(f"hub error: {str(msg.get('error'))[:120]}")
            result = msg.get("result")
            ok = next((v for k, v in result.items() if k.lower() == "success"), None) if isinstance(result, dict) else None
            if ok is not True:
                raise RuntimeError(f"backend refused: {json.dumps(result)[:160]}")
            return result
        if msg.get("type") == 7:
            raise RuntimeError("server closed the hub connection")
        if msg.get("type") == 1:
            hub.activity_pending = True


def summary_their_clock(row, me: Optional[str]) -> Optional[tuple]:
    """(the opponent's turn deadline as epoch seconds, their time bank in seconds, the time limit, their account id)
    from a game-list entry while another player holds the turn's deadline, else None."""
    me = me or BOT_ACCOUNT_ID
    for p in _field(row, "participators") or []:
        deadline = _epoch(_field(p, "dateCurrentTurnDeadline"))
        if deadline is not None and str(_field(p, "userId")) != me:
            return deadline, _seconds(_field(p, "timeBank")), _field(row, "timeLimit"), str(_field(p, "userId"))
    return None


def _account_key(text) -> str:
    """An account id compared without case, dashes or braces."""
    return "".join(ch for ch in str(text or "").lower() if ch not in "-{} ")


RESIGN_COMMAND = 35  # Resign: the resigning player, the kicker (0: the server), kicked (a timed-out player removed)


def timed_out_command(state: bytes, holder: str, me: Optional[str] = None, kick: bool = False,
                      stamp_self: bool = False) -> Optional[tuple]:
    """For a game whose player to move has run out of time: (the command that ends their turn, the index it is
    sent with, what it does), or None. The command is the one the server itself writes when a live game's player
    runs out of time (the logs of our games: EndTurn stamped with that player, three of them and the player is
    kicked): EndTurn while the game goes on, EndMatch in its final turn (the game is decided and waits for it).
    Every command carries the player to move, not the sender. The state is read with the game-state reader of
    tools/human_games (no engine needed). Only when the player to move is the account `holder` whose deadline the
    game list showed as passed: the list is fetched once a pass and the state later, so the turn may have moved on
    to us or to another player meanwhile. None also for a state it cannot read to its end, a computer player or
    Nature to move (the server plays those), us to move, or a status other than playing (2) or final turn (3)."""
    from tools.human_games import binfmt
    try:
        blob = binfmt.read_blob(bytes(state), True)
    except Exception:  # noqa: BLE001
        return None
    if not blob.exact:
        return None
    st = blob.state
    try:
        mover = st.players[int(st.current_player_index)]
    except (IndexError, TypeError, ValueError):
        return None
    account = _account_key(getattr(mover, "account", ""))
    if (mover.id == binfmt.NATURE or mover.auto_play or not account or account != _account_key(holder)
            or account == _account_key(me or BOT_ACCOUNT_ID)):
        return None
    code = getattr(st, "status_code", -1)
    if kick and code == 2:
        ours = [p.id for p in st.players if _account_key(getattr(p, "account", "")) == _account_key(me or BOT_ACCOUNT_ID)]
        if len(ours) != 1:
            return None
        import struct
        version = struct.unpack("<i", bytes(state[:4]))[0]
        # as the server's own kick in our logs (Resign stamped with the kicked player, who is to move), kicker = us
        stamp = int(ours[0]) if stamp_self else int(mover.id)  # ":self" in the kick list: stamped with us instead
        command = struct.pack("<iHBBB?", version, RESIGN_COMMAND, stamp, int(mover.id), int(ours[0]), True)
        return command, len(blob.commands), "kicking them (Resign, kicked" + (", stamped with us)" if stamp_self else ")")
    if code == 2:
        kind, what = END_TURN_COMMAND, "ending their turn"
    elif code == 3:
        kind, what = END_MATCH_COMMAND, "ending the game (EndMatch)"
    else:
        return None
    import struct
    version = struct.unpack("<i", bytes(state[:4]))[0]
    return struct.pack("<iHB", version, kind, int(mover.id)), len(blob.commands), what


def summary_turn(row, me: Optional[str]) -> tuple:
    """(whose turn the game list shows: "ours", "theirs" or None, that turn's deadline as epoch seconds or None).
    The backend puts a deadline on the player whose turn it is; with no deadline on anyone (a list that does not
    show it, or a computer opponent's turn) it is None and the game state decides instead."""
    me = me or BOT_ACCOUNT_ID
    for p in _field(row, "participators") or []:
        deadline = _epoch(_field(p, "dateCurrentTurnDeadline"))
        if deadline is not None:
            return ("ours" if str(_field(p, "userId")) == me else "theirs"), deadline
    return None, None


def _duration(seconds: float) -> str:
    """12s, 3m05s, 5h10m."""
    s = int(round(max(seconds, 0.0)))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m{s % 60:02d}s"
    return f"{s // 3600}h{(s % 3600) // 60:02d}m"


def summary_facts(row, me: Optional[str]) -> dict:
    """What a game-list entry says about one game, from the bot's side: whether it ended, the opponent's name, Elo
    and games played, and once it ended the rank, scores, result and the bot's Elo after it and its change.
    Participants carry their current multiplayerRating; the result carries each player's rating after the game.
    With 3 or more players the result is a win only in 1st place (computer players count), and once the game has
    ended the opponent is the best placed other human, every fact about them (name, Elo, tribe, rank, score) from
    that one player (a computer player has no name or Elo); before that, the last other human listed. A loss where
    only computer players placed above the bot has lost_to "computer" (the human shown placed behind it)."""
    if not isinstance(row, dict):
        return {}
    me = me or BOT_ACCOUNT_ID
    facts = {"ended": _field(row, "dateEnded") is not None, "date_ended": _field(row, "dateEnded"),
             "date_created": _field(row, "dateCreated")}
    names = summary_names(_field(row, "gameSummaryData"))
    seats = {}
    for p in _field(row, "participators") or []:
        uid = str(_field(p, "userId"))
        if uid == me:
            facts["our_rating"] = _field(p, "multiplayerRating")
        elif uid != COMPUTER_ID:
            seats[uid] = p
            facts.update(opponent_id=uid, opponent=names.get(uid), opponent_rating=_field(p, "multiplayerRating"),
                         opponent_games=_field(p, "numberOfMultiplayerGames"))
    others = []
    for r in _field(_field(row, "result"), "playerRankings") or []:
        if str(_field(r, "polytopiaUserId")) == me:
            facts.update(rank=_field(r, "rank"), our_score=_field(r, "score"), our_tribe=_tribe(_field(r, "tribeType")),
                         rating_after=_field(r, "resultingMultiplayerRating"),
                         rating_change=_field(r, "multiplayerRatingChange"))
        else:
            others.append(r)
    best = min((_field(r, "rank") for r in others if isinstance(_field(r, "rank"), int)), default=None)
    humans = [r for r in others if str(_field(r, "polytopiaUserId") or COMPUTER_ID) != COMPUTER_ID]
    if humans:
        placed = [r for r in humans if isinstance(_field(r, "rank"), int)]
        r = min(placed, key=lambda x: _field(x, "rank")) if placed else humans[-1]
        uid, seat = str(_field(r, "polytopiaUserId")), seats.get(str(_field(r, "polytopiaUserId")))
        facts.update(their_rank=_field(r, "rank"), their_score=_field(r, "score"),
                     opponent_tribe=_tribe(_field(r, "tribeType")),
                     their_rating_after=_field(r, "resultingMultiplayerRating"),
                     their_rating_change=_field(r, "multiplayerRatingChange"),
                     opponent_id=uid, opponent=names.get(uid), opponent_rating=_field(seat, "multiplayerRating"),
                     opponent_games=_field(seat, "numberOfMultiplayerGames"))
    if len(others) > 1:
        facts["players_ranked"] = len(others) + 1
    if isinstance(facts.get("their_rating_after"), int) and isinstance(facts.get("their_rating_change"), int):
        facts["opponent_rating_before"] = facts["their_rating_after"] - facts["their_rating_change"]
    if facts["ended"] and facts.get("rank") is not None and best is not None:
        facts["result"] = "win" if facts["rank"] < best else ("loss" if facts["rank"] > best else "draw")
        ahead = [r for r in others if isinstance(_field(r, "rank"), int) and _field(r, "rank") < facts["rank"]]
        if ahead and all(str(_field(r, "polytopiaUserId") or COMPUTER_ID) == COMPUTER_ID for r in ahead):
            facts["lost_to"] = "computer"  # only computer players placed above the bot: no human opponent beat it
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
    """A small inline SVG line chart: series name -> (color, [(x, y), ...]); a None in a series' points breaks its
    line there (the series resumes as a new line after it)."""
    import html
    pts = [pt for _, (_, xy) in series.items() for pt in xy if pt is not None and pt[1] is not None]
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
        runs, run = [], []
        for p in list(xy) + [None]:
            if p is None:
                if run:
                    runs.append(run)
                run = []
            elif p[1] is not None:
                run.append(p)
        for run in runs:
            d = " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in run)
            parts.append(f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="2"/>')
            parts += [f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="2.5" fill="{color}"><title>{html.escape(str(name))}, '
                      f'{xlabel} {x}: {y}</title></circle>' for x, y in run]
    parts.append("</svg>")
    legend = " ".join(f'<span class="key"><i style="background:{c}"></i>{html.escape(str(n))}</span>'
                      for n, (c, xy) in series.items() if any(p is not None and p[1] is not None for p in xy))
    return "".join(parts) + f'<div class="legend">{legend}</div>'


ELO_BAND = 200
ELO_BANDS = [(None, 1000)] + [(lo, lo + ELO_BAND) for lo in range(1000, 2000, ELO_BAND)] + [(2000, None)]


def opponent_elo(facts: dict) -> Optional[int]:
    """The opponent's Elo when the game was played: their rating after it minus their change, else their rating
    in the game list (which is their current one). None for a loss to a computer player (lost_to): the human
    shown placed behind the bot, so the game says nothing about their band."""
    if facts.get("lost_to") == "computer":
        return None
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


MODEL_COLORS = ("var(--m1)", "var(--m2)", "var(--m3)", "var(--m4)", "var(--m5)")  # by first game; the 5th on share one
NO_BOT_MOVES = "no bot moves logged"  # a game the log has no move of ours for (over before logging, refused, new)
NO_MOVES_COLOR = "var(--m0)"  # gray: no model's color


def _model_timeline(events: list):
    """time -> the model playing then, from the "bot_started" events (each names its model). Events written before
    the log had a model field get the model of the latest start at or before them; before the first start, None."""
    starts = sorted((ev["time"], ev["model"]) for ev in events  # a --dry-run start sends nothing: not a boundary
                    if ev.get("event") == "bot_started" and ev.get("model") and ev.get("time") and not ev.get("dry_run"))

    def model_at(when: Optional[str]) -> Optional[str]:
        found = None
        for start, model in starts:
            if when and start <= when:
                found = model
            else:
                break
        return found
    return model_at


def write_dashboard(log_path: Path, out_path: Path):
    """One HTML page from the log: the record, a row per game (opponent, tribes, result, why, ratings if the game
    list has any) and per game charts of score, stars and cities by turn. It reloads itself every 20 s."""
    import html
    events = load_events(log_path)
    model_at = _model_timeline(events)
    games: Dict[str, dict] = {}
    for ev in events:
        gid = ev.get("game")
        if not gid:
            continue
        g = games.setdefault(gid, {"id": gid, "turns": {}, "first": ev.get("time"), "last": ev.get("time"),
                                   "models": []})
        g["last"] = ev.get("time")
        kind = ev.get("event")
        model = ev.get("model") or model_at(ev.get("time"))
        if kind in ("turn_done", "move") and model and model not in g["models"] and not ev.get("dry_run"):
            g["models"].append(model)  # the models that made this game's moves, in order
        if kind == "game_found":
            g.update({k: ev.get(k) for k in ("opponent", "opponent_tribe", "our_tribe", "seat")})
        elif kind == "turn_done":
            g["turns"][int(ev.get("turn", 0))] = ev
        if kind in ("turn_done", "move") and not ev.get("dry_run"):
            # a turn the game ended in (a resignation, a capture) logs moves but no turn_done
            g["played"] = max(g.get("played", -1), int(ev.get("turn") or 0))
        elif kind == "game_over":
            g["result"], g["reason"] = ev.get("result"), ev.get("reason")
        elif kind == "game_summary":
            g["facts"] = ev.get("facts") or summary_facts(ev.get("summary"), None)
            g["first"] = min(g["first"] or "", g["facts"].get("date_created") or g["first"] or "") or g["first"]
    for g in games.values():  # the game list fills what the bot did not see itself (games before logging, results)
        f = g.get("facts") or {}
        # an ended game of 3 or more players shows the game list's opponent (the best placed other human), so the name,
        # tribe and Elo shown are one player's (game_found names the other of seats 1 and 2)
        theirs = ("opponent", "opponent_tribe") if f.get("players_ranked") and f.get("opponent") else ()
        for k in ("opponent", "opponent_tribe", "our_tribe"):
            if (g.get(k) in (None, "?") or k in theirs) and f.get(k):
                g[k] = f[k]
        if g.get("result") in (None, "unknown") and f.get("result"):
            g["result"], g["reason"] = f["result"], g.get("reason") or "from the game list"
            if f.get("lost_to") == "computer":
                g["reason"] = "a computer player placed above the bot (from the game list)"
    played = [g for g in games.values() if g.get("opponent") or g["turns"] or g.get("result")]
    for g in played:  # a game is named by the models that made its moves ("A → B" when a restart switched them);
        # one without logged moves was not played by any model (yet): over before logging, or refused (map, rules)
        g["model"] = " → ".join(g["models"]) or NO_BOT_MOVES
    order = []  # each model's color follows the model, in the order the models first played
    for g in sorted(played, key=lambda g: g["first"] or ""):
        for m in g["models"] or [g["model"]]:
            if m not in order and m != NO_BOT_MOVES:  # that one stays gray (the last color)
                order.append(m)
    current = model_at("9999")  # the model of the latest bot start
    if current and current not in order:
        order.append(current)
    color = {m: MODEL_COLORS[min(i, len(MODEL_COLORS) - 1)] for i, m in enumerate(order)}
    rated = sorted((g for g in played if (g.get("facts") or {}).get("rating_after") is not None),
                   key=lambda g: g["facts"].get("date_ended") or "")
    elo_series: Dict[str, tuple] = {}
    if rated:  # one line per model; each line starts from the rating the previous game left, so the lines join
        f0 = rated[0]["facts"]
        prev = (0, f0["rating_after"] - (f0.get("rating_change") or 0))
        for i, g in enumerate(rated):
            last_model = (g["models"] or [g["model"]])[-1]
            pts = elo_series.setdefault(last_model, (color.get(last_model, NO_MOVES_COLOR), []))[1]
            if not pts or pts[-1] != prev:
                if pts:
                    pts.append(None)  # this model comes back after another one's games: a new line, no bridge
                pts.append(prev)
            prev = (i + 1, g["facts"]["rating_after"])
            pts.append(prev)
    elo_now = next((ev.get("rating") for ev in reversed(events) if ev.get("event") == "rating"),
                   prev[1] if rated else None)
    elo_chart = _svg_lines(elo_series or {"bot Elo": ("var(--m1)", [])}, ylabel="multiplayer Elo", xlabel="game",
                           zero=False)
    bands = _svg_win_rate_by_band([(opponent_elo(g.get("facts") or {}), g.get("result")) for g in played])
    wins = sum(1 for g in played if g.get("result") == "win")
    losses = sum(1 for g in played if g.get("result") == "loss")
    live = sum(1 for g in played if not g.get("result"))
    e = html.escape

    def swatch(m):
        return f'<i class="sw" style="background:{color.get(m.split(" → ")[-1], NO_MOVES_COLOR)}"></i>'

    by_model = []  # the record of each model (a game two models shared has its own row)
    for m in sorted({g["model"] for g in played}, key=lambda m: min(g["first"] or "" for g in played if g["model"] == m)):
        gs = [g for g in played if g["model"] == m]
        w = sum(1 for g in gs if g.get("result") == "win")
        lo = sum(1 for g in gs if g.get("result") == "loss")
        changes = [g["facts"]["rating_change"] for g in gs
                   if isinstance((g.get("facts") or {}).get("rating_change"), int)]
        by_model.append(f"<tr><td>{swatch(m)}{e(m)}{' <span class=muted>(playing now)</span>' if m == current else ''}"
                        f"</td><td>{len(gs)}</td><td>{w}</td><td>{lo}</td><td>{len(gs) - w - lo}</td>"
                        f"<td>{(f'{100 * w / (w + lo):.0f}%' if w + lo else '-')}</td>"
                        f"<td>{(f'{sum(changes):+d}' if changes else '-')}</td>"
                        f"<td class='muted'>{e(min(g['first'] or '' for g in gs)[:16].replace('T', ' '))}</td></tr>")
    rows, charts = [], []
    for g in sorted(played, key=lambda g: g.get("last") or "", reverse=True):
        res = g.get("result") or "playing"
        badge = {"win": "win", "loss": "loss"}.get(res, "live")
        last_turn = g["played"] if g.get("played", -1) >= 0 else "-"
        f = g.get("facts") or {}
        opp_elo = opponent_elo(f) if opponent_elo(f) is not None else "?"
        change = f.get("rating_change")
        elo = (f"{f['rating_after']} ({change:+d})" if f.get("rating_after") is not None and isinstance(change, int)
               else "-")
        rows.append(f"<tr><td>{e(str(g.get('opponent', '?')))}</td><td>{e(str(g.get('opponent_tribe', '?')))}</td>"
                    f"<td>{e(str(g.get('our_tribe', '?')))}, seat {e(str(g.get('seat', '?')))}</td>"
                    f"<td>{swatch(g['model'])}{e(g['model'])}</td>"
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
                      f"({e(str(g.get('opponent_tribe', '?')))}) <span class='badge {badge}'>{e(res)}</span> "
                      f"<span class='muted model'>{swatch(g['model'])}{e(g['model'])}</span></h3>"
                      f"<div class='grid'><div><h4>Score</h4>{score}</div><div><h4>Stars and cities</h4>{econ}</div>"
                      f"<div><h4>Bot thinking time</h4>{think}</div></div></section>")
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta http-equiv="refresh" content="20">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>PolyAI Bot Games</title>
<style>
:root {{ --bg:#f6f5f1; --card:#fff; --ink:#1d1f24; --muted-ink:#6b6f76; --line:#e2e0da; --us:#2f6fdb; --them:#c8442f;
        --stars:#c99a06; --win:#1f8a4c; --loss:#b3261e; --live:#6b6f76;
        --m1:#2f6fdb; --m2:#7a4fd0; --m3:#0f8a8a; --m4:#c26a00; --m5:#b0407a; --m0:#8a8d93; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#16171a; --card:#1f2125; --ink:#e8e6e1; --muted-ink:#9a9da3;
        --line:#33363b; --us:#6c9cf0; --them:#ec7a66; --stars:#e3b93a; --win:#4cc082; --loss:#f07067;
        --m1:#6c9cf0; --m2:#a988ec; --m3:#3fc1c1; --m4:#eb9a45; --m5:#e27fb0; --m0:#9a9da3; }} }}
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
.sw {{ display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:6px; vertical-align:-1px; }} .model {{ font-size:12px; font-weight:400; margin-left:6px; }}
</style></head><body>
<h1>PolyAI bot games</h1><div class="muted">From {html.escape(str(log_path))}; updated {time.strftime('%Y-%m-%d %H:%M:%S')}; reloads every 20 s.</div>
<div class="stats"><div class="stat"><b>{len(played)}</b>games</div><div class="stat"><b>{wins}</b>wins</div>
<div class="stat"><b>{losses}</b>losses</div><div class="stat"><b>{live}</b>in progress</div>
<div class="stat"><b>{(f"{100*wins/(wins+losses):.0f}%" if wins + losses else "-")}</b>win rate (finished)</div>
<div class="stat"><b>{elo_now if elo_now is not None else "-"}</b>bot Elo now</div>
<div class="stat"><b>{swatch(current) if current else ""}{e(current or "-")}</b>model playing now</div></div>
<div class="card wrap"><h3>Record by model</h3><table><tr><th>Model</th><th>Games</th><th>Wins</th><th>Losses</th>
<th>In progress</th><th>Win rate (finished)</th><th>Elo change</th><th>First game</th></tr>
{''.join(by_model) or '<tr><td colspan=8 class=muted>no games yet</td></tr>'}</table></div>
<div class="grid"><section class="card"><h3>Bot Elo after each rated game, by model</h3>{elo_chart}</section>
<section class="card"><h3>Bot win rate by opponent Elo (all models)</h3>{bands}</section></div>
<div class="card wrap"><table><tr><th>Opponent</th><th>Their tribe</th><th>Bot</th><th>Model</th><th>Result</th><th>Why</th><th>Last turn</th>
<th>Their Elo</th><th>Bot Elo after</th><th>Game</th><th>Last update</th></tr>{''.join(rows) or '<tr><td colspan=11 class=muted>no games yet</td></tr>'}</table></div>
{''.join(charts)}
</body></html>"""
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(page)
    tmp.replace(out_path)


# --- parallel games: one worker process per group of games, each with its own engine, model and search -------------

def _worker_main(conn, model_path: str, account_id: Optional[str], dry_run: bool, f3: bool, unit_safety: bool = False):
    """A worker: a whole RealGameBot (engine, encoder, checkpoint, f3) that thinks for the games assigned to it and
    sends back the move, its log lines and records. It never talks to the backend: the main loop fetches and sends."""
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C reaches the whole group; the main loop stops the workers
    bot = RealGameBot(Path(model_path), account_id, dry_run, f3, log_path=None, unit_safety=unit_safety)
    bot.worker = True
    records: list = []
    bot.record = lambda game_id, event, **row: records.append((game_id, event, row))
    conn.send(("ready",))
    while True:
        msg = conn.recv()
        if msg[0] == "stop":
            return
        if msg[0] == "forget":  # the server lists the game as ended: drop its seat (search memory, engine copy)
            bot.games.pop(msg[1], None)
            bot.clock.pop(msg[1], None)
            continue
        _, game_id, digest, state, clock, info = msg
        if clock is not None:
            bot.clock[game_id] = clock
        if info and game_id not in bot.info:
            bot.info[game_id] = dict(info)
        records.clear()
        move, error, kind = None, None, None
        try:
            move = bot.decide(game_id, state)
        except Exception as e:  # noqa: BLE001  (sent back: the main loop reports it)
            # a state the engine cannot read fails the same way every time; any other error may not (a sampled
            # world refused, a replay rejected), so only the first is kept for this state
            error = str(e)[:300]
            kind = ("unreadable:" if getattr(e, "_polyai_unreadable", False) else "") + type(e).__name__
        conn.send(("done", game_id, digest, move, bot.our_turn.get(game_id), list(records), error, kind))


WORKER_RESPAWNS = 3  # a worker that dies is started again this many times; after that its games go elsewhere
ERROR_RETRIES = 3  # a decision that failed (not an unreadable state) is asked again this many times for one state
URGENT_WAIT_SECONDS = 2.0  # a game on a short clock waits this long in the same pass for its worker's move
WORKER_CRASHES_PER_STATE = 2  # workers that may die on one state before that state is given up
WORKER_IDLE_SECONDS = 300.0  # --max-workers: a worker whose games all sat this long with nothing to think is stopped
SCALE_CHECK_SECONDS = 5.0  # --max-workers: how often decide looks for idle workers to stop
SCALE_MIN_CPU_LIMIT = 50  # --max-workers: no new worker while macOS limits the CPU below this (pmset -g therm)
SCALE_MAX_LOAD = 0.75  # --max-workers: no new worker while the 1-minute load average is above this share of the CPUs
WORKER_HUNG_SECONDS = 900.0  # a worker silent this long on one decision is stopped (searches take seconds to ~2 min)


class ParallelPlayer:
    """polybots-client's decide, answered by worker processes so games think at the same time.

    The client calls decide once per game per pass. A new state goes to the game's worker and decide returns None at
    once (the client waits); when the worker's move for that exact state is back, the next pass returns it and the
    client re-reads the state and sends it only if unchanged (its journal still sends each move at most once). A game
    on a short clock (bot.urgent) instead waits up to URGENT_WAIT_SECONDS for its move in the same pass, and the other
    games keep off its worker meanwhile. A game stays with one worker, which holds its search memory. A worker that
    dies is started again (its games lose their search memory); with no worker left the main bot decides itself.
    `ready` is set when a worker answers, to wake the client's wait for server activity."""

    def __init__(self, bot: "RealGameBot", workers: int, model_path: Path, dry_run: bool, f3: bool,
                 unit_safety: bool = False, max_workers: Optional[int] = None,
                 idle_seconds: float = WORKER_IDLE_SECONDS, scale_guard: bool = True):
        import multiprocessing as mp
        import threading
        self.bot, self.ready = bot, threading.Event()
        self.lock = threading.RLock()
        self.changed = threading.Condition(self.lock)  # notified when a worker answers or goes down
        self.ctx = mp.get_context("spawn")
        self.args = (str(model_path), bot.account_id, dry_run, f3, bool(unit_safety))  # workers: the same bot
        n = max(1, workers)
        self.conns: list = [None] * n
        self.procs: list = [None] * n
        self.busy: list = [None] * n
        self.up: list = [False] * n
        self.respawns = [0] * n
        self.assigned: Dict[str, int] = {}  # game -> worker
        self.pending: Dict[str, tuple] = {}  # game -> (digest, state) being thought about
        self.results: Dict[str, tuple] = {}  # game -> (digest, move, error, kind, state)
        self.failures: Dict[tuple, int] = {}  # (game, digest) -> failed decisions for that state
        self.crashes: Dict[tuple, int] = {}  # (game, digest) -> workers that died thinking about that state
        self.sent_at: Dict[str, float] = {}  # game -> when its pending state went to its worker
        self.announced = False
        self.stopping = False
        # auto-scaling (--max-workers above --workers): workers 0..n-1 always stay; more start while games wait for
        # a free worker, and a worker above n stops once its games have had nothing to think about for idle_seconds
        self.min_workers, self.max_workers = n, max(n, int(max_workers or n))
        self.idle_seconds, self.scale_guard = float(idle_seconds), bool(scale_guard)
        self.last_work: Dict[str, float] = {}  # game -> when a state of it last went to, or came back from, a worker
        self.idle_since: list = [time.monotonic()] * n  # worker -> when it last finished a decision
        self.retired: list = [False] * n  # worker slot stopped for being idle (reused by the next new worker)
        self._next_scale, self._guard_cache = 0.0, (0.0, True, "")
        try:
            for k in range(n):
                self._spawn(k)
        except BaseException:
            self.stop()
            raise
        threading.Thread(target=self._read, daemon=True).start()

    def _spawn(self, k: int):
        if self.stopping:
            return
        mine, theirs = self.ctx.Pipe()
        proc = self.ctx.Process(target=_worker_main, args=(theirs,) + self.args, daemon=True)
        proc.start()
        theirs.close()  # the worker's end lives in the worker: its exit then reads as EOF here
        self.conns[k], self.procs[k], self.busy[k], self.up[k] = mine, proc, None, False

    def _down(self, k: int, why: str, conn=None):
        """Worker k died or its pipe broke: free its games (they go to another worker, without their search memory)
        and start it again, a few times. A state its worker died on counts against that state: after
        WORKER_CRASHES_PER_STATE deaths it is given up (not handed to the next worker, nor to the main process)."""
        with self.lock:
            if self.conns[k] is None or (conn is not None and self.conns[k] is not conn) or self.stopping:
                return  # already handled (a second report of the same death), or shutting down
            game = self.busy[k]
            if game is not None:
                digest, state = self.pending.pop(game, (None, None))
                self.sent_at.pop(game, None)
                if digest is not None:
                    c = self.crashes[(game, digest)] = self.crashes.get((game, digest), 0) + 1
                    if c >= WORKER_CRASHES_PER_STATE:
                        self.results[game] = (digest, None, f"a worker died on this state {c} times", "crash:WorkerCrash",
                                              state)
            lost = [g for g, j in self.assigned.items() if j == k]
            for g in lost:
                del self.assigned[g]
            try:
                self.conns[k].close()
            except OSError:
                pass
            proc = self.procs[k]
            self.conns[k], self.busy[k], self.up[k] = None, None, False
            again = self.respawns[k] < WORKER_RESPAWNS
            if again:
                self.respawns[k] += 1
            self.changed.notify_all()
        if proc is not None and proc.is_alive():
            proc.terminate()
        self.bot.say(f"worker {k + 1} stopped ({why}); {len(lost)} game(s) move to another worker"
                     + (f"; starting it again ({self.respawns[k]}/{WORKER_RESPAWNS})" if again else "; not restarted"))
        if again and not self.stopping:
            try:
                with self.lock:
                    self._spawn(k)
            except Exception as e:  # noqa: BLE001
                self.bot.say(f"worker {k + 1} could not start again ({type(e).__name__})")
        self.ready.set()

    def alive(self) -> bool:
        return any(c is not None for c in self.conns)

    def _read(self):
        from multiprocessing.connection import wait
        while True:
            with self.lock:
                conns = [c for c in self.conns if c is not None]
            if self.stopping:
                return
            if not conns:
                time.sleep(1.0)
                continue
            try:
                ready = wait(conns, timeout=1.0)
            except OSError:
                continue
            for conn in ready:
                with self.lock:
                    if conn not in self.conns:
                        continue  # closed by _down meanwhile
                    k = self.conns.index(conn)
                try:
                    msg = conn.recv()
                except (EOFError, OSError) as e:
                    self._down(k, "it exited" if isinstance(e, EOFError) else f"pipe error {type(e).__name__}", conn)
                    continue
                if msg[0] == "ready":
                    with self.lock:
                        self.up[k] = True
                        live = [j for j, c in enumerate(self.conns) if c is not None]
                        everyone = all(self.up[j] for j in live)
                    if everyone and not self.announced:
                        self.announced = True
                        self.bot.say(f"{len(live)} workers ready: games think in parallel")
                    elif self.announced:
                        self.bot.say(f"worker {k + 1} ready ({len(live)} running)")
                    self.ready.set()
                    continue
                _, game_id, digest, move, our_turn, records, error, kind = msg
                ended = False
                for gid, event, row in records:
                    if event == "game_over":
                        if gid in self.bot.reported:
                            continue  # the main loop already logged its end (the server listed it as ended)
                        self.bot.reported.add(gid)
                        ended = True
                        with self.lock:
                            self.assigned.pop(gid, None)
                            try:
                                conn.send(("forget", gid))  # its seat (search memory, engine copy) is no longer needed
                            except (OSError, EOFError, ValueError):
                                pass
                    self.bot.record(gid, event, **row)
                    if event == "unplayable_game" and isinstance(row.get("reasons"), dict):
                        self.bot.unplayable.setdefault(gid, {}).update(row["reasons"])  # refuse and urgent read it
                    if event == "game_found":
                        self.bot.info[gid] = {x: row.get(x) for x in ("opponent", "opponent_tribe", "our_tribe", "seat")}
                with self.lock:
                    self.busy[k] = None
                    self.sent_at.pop(game_id, None)
                    now = time.monotonic()
                    if hasattr(self, "idle_since") and k < len(self.idle_since):
                        self.idle_since[k] = now
                    if hasattr(self, "last_work"):
                        self.last_work[game_id] = now
                    if our_turn is not None:
                        self.bot.our_turn[game_id] = our_turn
                    if error is not None:
                        self.bot.our_turn[game_id] = False  # cannot move it: never urgent, holds no worker back
                    state = self.pending.pop(game_id, (None, None))[1]
                    self.results[game_id] = (digest, move, error, kind, state)
                    self.changed.notify_all()
                # no turn line for a state the worker could not read (whose turn it is was not read), one the engine
                # refused, or a game the engine gave up
                quiet = (str(kind).startswith("unreadable:") or "engine" in self.bot.unplayable.get(game_id, {})
                         or any(event in ("unplayable_game", "engine_refused_state") for _, event, _ in records))
                if our_turn is not None and not ended and not quiet and game_id not in self.bot.reported \
                        and self.bot.listed_owner.get(game_id) is None:
                    self.bot.note_turn(game_id, "ours" if our_turn else "theirs")  # the game list does not say
                self.ready.set()  # a worker is free again, and maybe a move is back: wake the client

    def _worker_for(self, game_id: str, avoid: set) -> Optional[int]:
        """The game's worker; a new game goes to a free worker with the fewest games (None while all are busy).
        Workers in `avoid` (those holding a game on a short clock) take no new game."""
        k = self.assigned.get(game_id)
        if k is None or self.conns[k] is None:
            free = [j for j in range(len(self.conns))
                    if self.conns[j] is not None and self.up[j] and self.busy[j] is None and j not in avoid]
            if not free:
                return None
            load = [sum(1 for v in self.assigned.values() if v == j) for j in range(len(self.conns))]
            k = self.assigned[game_id] = min(free, key=lambda j: load[j])
        return k

    def _answer(self, game_id: str, digest: str):
        """The worker's answer for exactly this state, as decide returns it: ("move", move) or ("error", error,
        kind, state), or None when there is none yet."""
        r = self.results.get(game_id)
        if r is None or r[0] != digest:
            return None
        _, move, error, kind, saved = r
        if error is None:
            if move is not None:  # sent once: the next state is a new one
                del self.results[game_id]
            return ("move", move)  # None stays remembered for this state (not ours to move): not asked again
        return ("error", error, kind, saved)

    def decide(self, game_id, state: bytes):
        import hashlib
        game_id = str(game_id)
        self.bot.seen.add(game_id)
        digest = hashlib.sha256(state).hexdigest()
        if not self.alive():  # every worker is gone for good: think in the main process
            with self.lock:
                answer = self._answer(game_id, digest)
            if answer is not None and answer[0] == "error":
                raise ValueError(answer[1])  # a state a worker died on: never run it in the main process
            try:
                return self.bot.decide(game_id, state)
            except Exception as e:  # noqa: BLE001  (the client reconnects on anything but ValueError)
                self.bot.decide_failed(game_id, state)  # a repeated error holds no other game back
                if isinstance(e, ValueError):
                    raise
                raise ValueError(f"{type(e).__name__}: {e}"[:300]) from e
        timeout_move = getattr(self.bot, "timeout_move", None)  # the opponent ran out of time: no worker needed
        timed_out = timeout_move(game_id, state) if timeout_move is not None else None
        if timed_out is not None:
            return timed_out
        self._check_hung()
        self._retire_idle()
        urgent = self.bot.urgent()
        with self.lock:
            answer = self._answer(game_id, digest)
            if answer is None and game_id not in self.pending:
                # workers thinking right now for a game on a short clock take no other game meanwhile
                hot = {self.assigned[g] for g in urgent if g in self.assigned and g in self.pending and g != game_id}
                k = self.assigned.get(game_id)
                if game_id not in urgent and k is not None and k in hot:
                    return None  # its worker holds a game on a short clock: wait until that turn is done
                k = self._worker_for(game_id, set() if game_id in urgent else hot)
                if k is not None and self.busy[k] not in (None, game_id) and self.up[k]:
                    k = self._move_to_free_worker(game_id, k, hot)  # its worker is busy: an empty worker takes it
                if k is None or self.busy[k] is not None or not self.up[k]:
                    self._grow(game_id)  # every worker is busy or starting: maybe start one more
                    return None  # its worker is thinking for another game, or still starting
                conn = self.conns[k]
                try:
                    conn.send(("decide", game_id, digest, state, self.bot.clock.get(game_id),
                                        self.bot.info.get(game_id)))
                except (OSError, EOFError, ValueError, AttributeError) as e:
                    sent = False
                    why = f"send failed: {type(e).__name__}"
                else:
                    sent = True
                    self.busy[k] = game_id
                    self.pending[game_id] = (digest, state)
                    self.sent_at[game_id] = time.monotonic()
                    if hasattr(self, "last_work"):
                        self.last_work[game_id] = self.sent_at[game_id]
                    self.results.pop(game_id, None)
            else:
                sent = None
        if sent is False:
            self._down(k, why, conn)
            return None
        if answer is None and game_id in urgent:  # a short clock: wait a little for the move, to send it this pass
            with self.lock:
                # wait for the worker to finish (it stores its answer and drops pending under this lock), then take
                # the answer once: _answer consumes a move, so it must not be the wait's predicate (that deleted the
                # move before it was read, and the same state went back to the worker every pass)
                self.changed.wait_for(lambda: game_id not in self.pending, timeout=URGENT_WAIT_SECONDS)
                answer = self._answer(game_id, digest)
        if answer is None:
            return None
        if answer[0] == "move":
            return answer[1]
        _, error, kind, saved = answer
        if str(kind).startswith("crash:"):
            raise ValueError(error)  # stays for this state
        if str(kind).startswith("unreadable:"):
            # the worker could not read this state: keep it once and tell the client (the error stays for this state)
            self.bot._save_unreadable(game_id, saved or state, RuntimeError(error))
            raise ValueError(error)
        with self.lock:
            n = self.failures[(game_id, digest)] = self.failures.get((game_id, digest), 0) + 1
            if n < ERROR_RETRIES:
                self.results.pop(game_id, None)  # asked again on the next pass
        raise ValueError(f"{kind}: {error}" + (f" (trying again, {n}/{ERROR_RETRIES})" if n < ERROR_RETRIES else
                                                " (given up for this state)"))

    # ---- auto-scaling (--max-workers) ----------------------------------------------------------------------

    def _scaling(self) -> bool:
        return getattr(self, "max_workers", 0) > getattr(self, "min_workers", 0)

    def _live(self) -> list:
        return [j for j, c in enumerate(self.conns) if c is not None]

    def _guard(self) -> tuple:
        """(may a new worker start, why not): the Mac is not throttled and the load leaves room. Cached for 60 s."""
        if not getattr(self, "scale_guard", True):
            return True, ""
        t, ok, why = self._guard_cache
        now = time.monotonic()
        if now - t < 60.0 and t > 0:
            return ok, why
        ok, why = True, ""
        try:
            load = os.getloadavg()[0]
            cpus = os.cpu_count() or 1
            if load > SCALE_MAX_LOAD * cpus:
                ok, why = False, f"load {load:.1f} on {cpus} CPUs"
        except OSError:
            pass
        if ok and sys.platform == "darwin":
            import subprocess
            try:
                out = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True, timeout=5).stdout
                for line in out.splitlines():
                    if "CPU_Speed_Limit" in line:
                        limit = int(line.split("=")[-1].strip())
                        if limit < SCALE_MIN_CPU_LIMIT:
                            ok, why = False, f"the Mac is throttled (CPU_Speed_Limit {limit})"
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
        self._guard_cache = (now, ok, why)
        return ok, why

    def _grow(self, game_id: str):
        """A game has a state to think about and no worker is free: start one more worker, up to --max-workers, one
        at a time (a new worker takes about half a minute), unless the Mac is throttled or busy. Under the lock."""
        if not self._scaling() or self.stopping:
            return
        live = self._live()
        if len(live) >= self.max_workers or any(not self.up[j] for j in live):
            return  # at the cap, or a worker is still starting
        ok, why = self._guard()
        if not ok:
            if getattr(self, "_said_guard", "") != why:
                self._said_guard = why
                self.bot.say(f"games are waiting for a worker but no new worker starts: {why}")
            return
        self._said_guard = ""
        k = next((j for j, c in enumerate(self.conns) if c is None and self.retired[j]), None)
        if k is None:
            k = len(self.conns)
            for lst, v in ((self.conns, None), (self.procs, None), (self.busy, None), (self.up, False),
                           (self.respawns, 0), (self.idle_since, time.monotonic()), (self.retired, False)):
                lst.append(v)
        self.retired[k], self.respawns[k], self.idle_since[k] = False, 0, time.monotonic()
        try:
            self._spawn(k)
        except Exception as e:  # noqa: BLE001
            self.retired[k] = True
            self.bot.say(f"could not start another worker ({type(e).__name__})")
            return
        self.bot.say(f"starting worker {k + 1} ({len(live) + 1} of at most {self.max_workers}): "
                     f"game {str(game_id)[:8]} is waiting for a free worker")

    def _move_to_free_worker(self, game_id: str, k: int, hot: set) -> int:
        """The game's worker is thinking for another game: if a running worker holds no game at all, give this game
        to it (it starts without its search memory). Under the lock. Returns the worker the game now has."""
        if not self._scaling():
            return k
        held = set(self.assigned.values())
        empty = [j for j in self._live() if self.up[j] and self.busy[j] is None and j not in held and j not in hot]
        if not empty:
            return k
        j = empty[0]
        self.assigned[game_id] = j
        try:
            self.conns[k].send(("forget", game_id))  # the old worker drops the game's seat
        except (OSError, EOFError, ValueError, AttributeError):
            pass
        return j

    def _retire_idle(self):
        """Stop workers above --workers whose games have all had nothing to think about for idle_seconds: waiting
        on an opponent who is not moving, or a game the bot cannot move. Their games go to another worker when they
        get a new state (without their search memory). Checked every SCALE_CHECK_SECONDS."""
        if not self._scaling():
            return
        now = time.monotonic()
        if now < self._next_scale:
            return
        self._next_scale = now + SCALE_CHECK_SECONDS
        stopped = []
        with self.lock:
            live = self._live()
            for k in sorted(live, reverse=True):  # the newest first; workers 0..min-1 always stay
                if len(live) - len(stopped) <= self.min_workers:
                    break
                if k < self.min_workers or not self.up[k] or self.busy[k] is not None:
                    continue
                games = [g for g, j in self.assigned.items() if j == k]
                if any(g in self.pending for g in games):
                    continue
                last = max([self.idle_since[k]] + [self.last_work.get(g, 0.0) for g in games])
                if now - last < self.idle_seconds:
                    continue
                for g in games:
                    del self.assigned[g]
                conn, proc = self.conns[k], self.procs[k]
                self.conns[k], self.procs[k], self.up[k], self.busy[k] = None, None, False, None
                self.retired[k] = True
                stopped.append((k, conn, proc, len(games)))
            if stopped:
                self.changed.notify_all()
        for k, conn, proc, n_games in stopped:
            try:
                conn.send(("stop",))
            except (OSError, EOFError, ValueError):
                pass
            try:
                conn.close()
            except OSError:
                pass
            if proc is not None:
                import threading
                threading.Thread(target=lambda p=proc: (p.join(timeout=5), p.is_alive() and p.terminate()),
                                 daemon=True).start()
            left = len(self._live())
            self.bot.say(f"worker {k + 1} stopped: nothing to think about for {self.idle_seconds / 60:.0f} min"
                         f"{f' ({n_games} waiting game(s) move to another worker when they need one)' if n_games else ''}"
                         f"; {left} running")

    def _check_hung(self):
        """A worker that has not answered for WORKER_HUNG_SECONDS is stopped (it counts as a death on that state)."""
        now = time.monotonic()
        with self.lock:
            late = [(self.assigned.get(g), g) for g, t in self.sent_at.items() if now - t > WORKER_HUNG_SECONDS]
        for k, g in late:
            if k is None or self.conns[k] is None or self.busy[k] != g:
                continue
            proc = self.procs[k]
            if proc is not None and proc.is_alive():
                proc.terminate()
            self._down(k, f"no answer in {WORKER_HUNG_SECONDS:.0f}s", self.conns[k])

    def forget(self, game_id: str):
        """The server lists the game as ended: free its worker's seat and the cached answers."""
        with self.lock:
            self.results.pop(game_id, None)
            k = self.assigned.pop(game_id, None)
            if k is None or self.conns[k] is None:
                return
            try:
                self.conns[k].send(("forget", game_id))
            except (OSError, EOFError, ValueError):
                pass

    def thinking(self, game_id) -> bool:
        return str(game_id) in self.pending

    def stop(self):
        with self.lock:
            self.stopping = True
            pairs = list(zip(self.conns, self.procs))
        for conn, proc in pairs:
            if conn is not None:
                try:
                    conn.send(("stop",))
                except (OSError, EOFError, ValueError):
                    pass
            if proc is not None:
                proc.join(timeout=3)
                if proc.is_alive():
                    proc.terminate()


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
    p.add_argument("--no-capture", action="store_true",
                   help="do not keep the games' states (by default every distinct state is kept, mode 600, for replay)")
    p.add_argument("--no-friends", action="store_true", help="do not accept friend requests automatically")
    p.add_argument("--dry-run", action="store_true", help="print the move it would send; send nothing")
    p.add_argument("--log", type=Path, default=Path("~/.local/state/polyai-bot/games.jsonl").expanduser(),
                   help="every event as one JSON line (games found, moves, turn summaries, results)")
    p.add_argument("--f3", action="store_true", help="play with Devin's f3 search (slow: tens of seconds per turn; "
                                                     "needs the patched engine)")
    p.add_argument("--workers", type=int, default=4, help="games think in parallel in this many worker processes "
                                                          "(about 2 GB each); 0 thinks in the main loop, one game "
                                                          "after another")
    p.add_argument("--max-workers", type=int, default=None,
                   help="auto-scale: start more workers (up to this many) while games wait for a free one, and stop "
                        "the extra ones again once their games have had nothing to think about for "
                        "--worker-idle-minutes (opponent not moving, or a game the bot cannot move); --workers is "
                        "the minimum. No new worker while the Mac is throttled or the load is high")
    p.add_argument("--worker-idle-minutes", type=float, default=WORKER_IDLE_SECONDS / 60,
                   help="auto-scale: stop an extra worker after this long with nothing to think about")
    p.add_argument("--no-scale-guard", action="store_true",
                   help="auto-scale: start workers even while the Mac is throttled or the load is high")
    p.add_argument("--unit-safety", action="store_true",
                   help="veto moves onto tiles where the enemy units the bot can see could kill the unit next turn, "
                        "unless they gain something (tools/unit_safety.py; own view only; off by default)")
    args = p.parse_args(argv)
    from polybots_client import client  # pip install a clone of polybots-client
    from tools.polybots_retry import install_client as install_retries

    install_retries(say=lambda line: print(line, flush=True))  # one failed request no longer ends the session

    bot = RealGameBot(args.model_path, args.account_id, args.dry_run, args.f3, args.log, unit_safety=args.unit_safety)
    bot.say(f"bot ready: {bot.model_path.name}{' with f3 search' if args.f3 else ''}"
            f"{' with the unit safety filter' if args.unit_safety else ''}"
            f"{' (DRY RUN: no moves sent)' if args.dry_run else ''}")
    # from here on, events without a model field (logs written before it existed) belong to this model
    bot.record(None, "bot_started", checkpoint=bot.model_path.name, unit_safety=args.unit_safety, dry_run=args.dry_run)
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
            import threading
            self.out, self.buf, self.lock = out, "", threading.RLock()  # the workers' reader thread prints too

        def write(self, text):
            with self.lock:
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
                gid = str(ev.get("game"))
                if status == "waiting":
                    if bot.turn_owner.get(gid, (None,))[0] == "theirs":
                        bot.record(gid, "client_status", status=status)
                        return None  # the opponent's turn: its start and end are said from the game list
                    if player is not None and player.thinking(gid):
                        return stamp + f"{bot.tag(gid)} thinking"
                bot.record(ev.get("game"), "client_status", status=status)
                return stamp + f"{bot.tag(ev.get('game'))} {self.STATUS.get(status, 'problem: ' + status)}"
            if kind == "connection_error":
                return stamp + f"connection problem ({ev.get('error_type')}); reconnecting"
            if kind == "retry":  # tools/polybots_retry.py: one request failed and is tried again
                status = f" {ev.get('status')}" if ev.get("status") else ""
                return (stamp + f"server hiccup on {ev.get('op')} ({ev.get('error_type')}{status}); "
                        f"retry {ev.get('attempt')} in {ev.get('wait_s')} s")
            return line

        def flush(self):
            return self.out.flush()

        def __getattr__(self, name):
            return getattr(self.out, name)

    sys.stdout = AccountTee(sys.stdout)
    player: Optional[ParallelPlayer] = None

    # The client stops calling decide for a game once the backend lists it as ended (a resignation usually ends a 2-player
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
        bot.playing = set(playing)
        listed = set(playing) | set(ended)  # the whole list (pass_games below may keep only the urgent games)
        if player is not None:
            for gid in ended:
                player.forget(gid)
        if player is not None and not getattr(a.hub, "_polyai_wake", False):
            hub_wait = a.hub.wait_for_activity

            def wait_for_activity(seconds=2.0):  # also wake when a worker has answered
                end = time.monotonic() + seconds
                while time.monotonic() < end:
                    if player.ready.is_set():
                        player.ready.clear()
                        return True
                    if hub_wait(min(0.1, max(end - time.monotonic(), 0.0))):
                        return True
                return False

            a.hub.wait_for_activity = wait_for_activity
            a.hub._polyai_wake = True
        try:
            bot.note_summaries(captured.get("rows"))
            urgent = bot.urgent()  # the games on a short clock first
            playing = pass_games(playing, urgent)
        except Exception:  # noqa: BLE001
            urgent = {}
        if not urgent and not args.dry_run:
            bot.skip_timed_out(a, playing, lambda gid: client.state(a, gid))
        for gid in ended:
            if gid in bot.seen and gid not in bot.reported and bot.account_id is not None:
                try:
                    final = client.state(a, gid)
                    if not args.no_capture:
                        bot.capture_state(gid, final)
                    if not bot.report_end(gid, final):
                        bot.say(f"{bot.tag(gid)} GAME OVER (the server lists it as ended; result unknown)")
                        bot.record(gid, "game_over", result="unknown")
                        bot.reported.add(gid)
                except Exception as e:  # noqa: BLE001
                    bot.say(f"{bot.tag(gid)} GAME OVER (could not read the final state: {type(e).__name__})")
                    bot.record(gid, "game_over", result="unknown", error=type(e).__name__)
                    bot.reported.add(gid)
        # only after a real list (a failed fetch would make every game missing), and not while a game is on a short
        # clock (each missing game costs a state download)
        if captured.get("rows") is not None and not urgent:
            bot.check_missing(listed, lambda gid: client.state(a, gid), capture=not args.no_capture)
        return playing, ended

    client.games = games

    # Private invitations go through the bot's filter: the client answers the lobbies the bot can play, and the bot
    # declines the others (lobby_problem, tribe_problem) once the client is done.
    accept = client.accept_invitations

    def accept_invitations(a, tribe):
        real_call = a.call

        def call(name, *rest, **kw):
            out = real_call(name, *rest, **kw)
            return bot.filter_invitations(out, tribe) if name == "GetLobbiesInvitations" else out

        a.call = call
        try:
            out = accept(a, tribe)
        finally:
            del a.call
        bot.decline_invitations(real_call, tribe)
        return out

    def invitations_unless_urgent(a, tribe):
        if bot.urgent():  # a game on a short clock: its pass makes no other request (the lobbies wait one pass)
            return None
        return accept_invitations(a, tribe)

    client.accept_invitations = invitations_unless_urgent
    friends_tick = client.accept_friends

    def friends_unless_urgent(*a, **kw):
        if bot.urgent():
            return None
        return friends_tick(*a, **kw)

    client.accept_friends = friends_unless_urgent

    def decide(game_id, state):
        nonlocal player
        if bot.account_id is None:
            raise RuntimeError("the bot's account id is unknown: pass --account-id")
        if not args.no_capture:
            bot.capture_state(str(game_id), state)
        bot.refuse(game_id)  # a game the engine cannot read (said once from the game list): its state is not loaded
        if args.workers <= 0:
            try:
                return bot.decide(game_id, state)
            except Exception as e:  # noqa: BLE001  (the client reconnects on anything but ValueError: one game's
                bot.decide_failed(str(game_id), state)  # error must not stall the others (decide_failed))
                if isinstance(e, ValueError):
                    raise
                raise ValueError(f"{type(e).__name__}: {e}"[:300]) from e
        if player is None:  # started once the account id is known (the workers find the bot's seat with it)
            scaling = args.max_workers is not None and args.max_workers > args.workers
            extra = (dict(max_workers=args.max_workers, idle_seconds=args.worker_idle_minutes * 60,
                          scale_guard=not args.no_scale_guard) if scaling else {})
            player = ParallelPlayer(bot, args.workers, bot.model_path, args.dry_run, args.f3, args.unit_safety, **extra)
            scale = f", more as games need them, up to {args.max_workers}" if scaling else ""
            bot.say(f"starting {args.workers} workers{scale} (about half a minute)")
        return player.decide(game_id, state)

    try:
        client.run(decide, args.journal, name=args.name, tribe=args.tribe, friends=not args.no_friends,
                   game_version=int(getattr(bot.ef, "RULES", 124)), semantic_version=args.semantic_version)
    finally:
        if player is not None:
            player.stop()


if __name__ == "__main__":
    main()
