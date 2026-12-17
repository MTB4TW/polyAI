"""An opponent who runs out of time: the bot ends their turn as the server does for a live game (EndTurn stamped with
that player), or sends EndMatch when the game is in its final turn. Only past their deadline, their time bank and a
grace period, as the game list shows them."""
import struct
import time
from types import SimpleNamespace

import pytest

ME = "03dbe843-0405-40f0-9e8d-39fd9630706a"
THEM = "131d3b22-9dcd-4468-98f3-5151cef6d0f2"
OTHER = "5d56c12f-0000-4000-8000-000000000001"


def _iso(epoch):
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(epoch)) + ".5"


def _row(deadline_owner, deadline, bank="00:01:00", limit=1440):
    other = THEM
    ps = []
    for uid in (ME, other):
        holds = (deadline_owner == "me") == (uid == ME)
        ps.append({"userId": uid, "dateCurrentTurnDeadline": _iso(deadline) if holds else None, "timeBank": bank})
    return {"gameId": "g", "timeLimit": limit, "participators": ps}


def test_their_clock_only_while_the_opponent_holds_the_deadline():
    rgb = pytest.importorskip("tools.real_game_bot")
    t = time.time() + 3600
    deadline, bank, limit, holder = rgb.summary_their_clock(_row("them", t), ME)
    assert abs(deadline - t) < 1 and bank == 60.0 and limit == 1440 and holder == THEM
    assert rgb.summary_their_clock(_row("me", t), ME) is None


def _state(monkeypatch, code=2, mover=1, auto=False, exact=True, n=57):
    binfmt = pytest.importorskip("tools.human_games.binfmt")
    players = [SimpleNamespace(id=1, auto_play=False, account=THEM.upper().replace("-", "")),
               SimpleNamespace(id=2, auto_play=False, account=ME),
               SimpleNamespace(id=255, auto_play=True, account="00000000-0000-0000-0000-000000000000")]
    players[[1, 2, 255].index(mover)].auto_play = auto or mover == 255
    st = SimpleNamespace(players=players, current_player_index=[1, 2, 255].index(mover), status_code=code,
                         current_turn=9)
    monkeypatch.setattr(binfmt, "read_blob", lambda data, with_commands: SimpleNamespace(
        state=st, commands=[None] * n, exact=exact))
    return struct.pack("<i", 124) + b"\0" * 8


def test_timed_out_command_ends_the_movers_turn_or_the_game(monkeypatch):
    rgb = pytest.importorskip("tools.real_game_bot")
    cmd, index, what = rgb.timed_out_command(_state(monkeypatch), THEM, ME)  # ids match without case or dashes
    assert cmd == struct.pack("<iHB", 124, 15, 1) and index == 57 and "turn" in what
    cmd, _, what = rgb.timed_out_command(_state(monkeypatch, code=3), THEM, ME)
    assert cmd == struct.pack("<iHB", 124, 22, 1) and "EndMatch" in what
    assert rgb.timed_out_command(_state(monkeypatch), OTHER, ME) is None              # the turn moved on to another
    assert rgb.timed_out_command(_state(monkeypatch, mover=2), THEM, ME) is None      # ... or to us
    assert rgb.timed_out_command(_state(monkeypatch, mover=2), ME, ME) is None        # never our own turn
    assert rgb.timed_out_command(_state(monkeypatch, mover=255), THEM, ME) is None    # Nature
    assert rgb.timed_out_command(_state(monkeypatch, auto=True), THEM, ME) is None    # a computer player
    assert rgb.timed_out_command(_state(monkeypatch, code=4), THEM, ME) is None       # ended
    assert rgb.timed_out_command(_state(monkeypatch, code=0), THEM, ME) is None       # unknown status
    assert rgb.timed_out_command(_state(monkeypatch, exact=False), THEM, ME) is None  # not read to its end


def _bot(rgb, overdue, dry_run=False):
    bot = rgb.RealGameBot.__new__(rgb.RealGameBot)
    bot.their_clock = {"g": (time.time() - overdue, 60.0, 1440, THEM)}
    bot.account_id, bot.dry_run, bot.timeouts = ME, dry_run, set()
    bot.said, bot.records = [], []
    bot.say = bot.said.append
    bot.tag = lambda gid: f"[{gid}]"
    bot.record = lambda *a, **k: bot.records.append((a, k))
    return bot


def test_timeout_move_is_off_unless_asked(monkeypatch):
    rgb = pytest.importorskip("tools.real_game_bot")
    monkeypatch.delenv("POLYAI_END_TIMED_OUT_TURNS", raising=False)
    assert _bot(rgb, overdue=86400).timeout_move("g", _state(monkeypatch)) is None


def test_timeout_move_waits_for_deadline_bank_and_grace(monkeypatch):
    rgb = pytest.importorskip("tools.real_game_bot")
    monkeypatch.setenv("POLYAI_END_TIMED_OUT_TURNS", "1")
    state = _state(monkeypatch)
    assert _bot(rgb, overdue=60 + rgb.TIMEOUT_GRACE_SECONDS - 5).timeout_move("g", state) is None
    bot = _bot(rgb, overdue=60 + rgb.TIMEOUT_GRACE_SECONDS + 5)
    assert bot.timeout_move("g", state) == (struct.pack("<iHB", 124, 15, 1), 57)
    bot.timeout_move("g", state)
    assert len(bot.said) == 1 and "ran out of time" in bot.said[0]  # said once per state
    assert bot.records[0][0] == ("g", "opponent_timeout")
    dry = _bot(rgb, overdue=86400, dry_run=True)
    assert dry.timeout_move("g", state) is None and "dry run" in dry.said[0]
    none = _bot(rgb, overdue=86400)
    none.their_clock = {}
    assert none.timeout_move("g", state) is None  # the list shows no deadline of theirs


def test_skip_timed_out_calls_skip_turn_once_per_state(monkeypatch):
    rgb = pytest.importorskip("tools.real_game_bot")
    monkeypatch.delenv("POLYAI_SKIP_TIMED_OUT", raising=False)
    state = _state(monkeypatch)
    bot = _bot(rgb, overdue=86400)
    bot.unplayable = {}
    calls = []
    monkeypatch.setattr(rgb, "skip_turn_call", lambda hub, args: calls.append(("SkipTurn", args)))
    account = SimpleNamespace(hub=None)
    bot.skip_timed_out(account, ["g"], lambda gid: state)
    bot.skip_timed_out(account, ["g"], lambda gid: state)
    assert calls == [("SkipTurn", [{"GameId": "g", "UserId": THEM, "TurnNumber": 9, "IsAutoSkip": False}])]
    assert "skipped their turn 9" in bot.said[0]

    def refuse(hub, args):
        raise RuntimeError("backend refused")
    monkeypatch.setattr(rgb, "skip_turn_call", refuse)
    late = _bot(rgb, overdue=86400)
    late.unplayable = {}
    late.skip_timed_out(account, ["g"], lambda gid: state)  # caught: no reconnect
    monkeypatch.setattr(rgb, "skip_turn_call", lambda hub, args: calls.append(("SkipTurn", args)))
    assert "refused" in late.said[0]
    early = _bot(rgb, overdue=10)
    early.unplayable = {}
    early.skip_timed_out(account, ["g"], lambda gid: state)
    assert len(calls) == 1  # not yet past deadline, bank and grace


def test_skip_turn_call_frames_the_invocation_like_the_client():
    rgb = pytest.importorskip("tools.real_game_bot")
    sent = []
    replies = [{"type": 1}, {"type": 3, "invocationId": "8", "result": {"Success": True, "Data": None}}]
    hub = SimpleNamespace(sequence=7, send=sent.append, receive=lambda deadline: replies.pop(0), activity_pending=False)
    rgb.skip_turn_call(hub, [{"GameId": "g", "TurnNumber": 9, "IsAutoSkip": False}])
    assert sent == [{"type": 1, "invocationId": "8", "target": "SkipTurn",
                     "arguments": [{"GameId": "g", "TurnNumber": 9, "IsAutoSkip": False}]}]
    assert hub.activity_pending
    hub = SimpleNamespace(sequence=0, send=sent.append, activity_pending=False,
                          receive=lambda deadline: {"type": 3, "invocationId": "1", "result": {"Success": False}})
    with pytest.raises(RuntimeError):
        rgb.skip_turn_call(hub, [])
