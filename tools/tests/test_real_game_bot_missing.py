"""A game can leave the backend's game list without an ended row (e.g. after an opponent's third skipped turn), so the
bot never reported its end. check_missing reads such a game's state and reports it, or logs it once as missing."""
from types import SimpleNamespace

import pytest


def _bot(rgb, ended=None, seen=("a", "b", "c"), reported=()):
    """ended: game id -> True (report_end finds an end) / False (still going) / Exception (load fails)."""
    bot = rgb.RealGameBot.__new__(rgb.RealGameBot)
    bot.account_id = "me"
    bot.seen, bot.reported = set(seen), set(reported)
    bot.game = SimpleNamespace(status=1)
    bot.said, bot.records, bot.captured, bot.reads = [], [], [], []
    bot.say = bot.said.append
    bot.tag = lambda gid: f"[{gid}]"
    bot.record = lambda gid, event, **k: bot.records.append((gid, event, k))
    bot.capture_state = lambda gid, state: bot.captured.append(gid)
    ended = ended or {}

    def report_end(gid, state):
        out = ended.get(gid, False)
        if isinstance(out, Exception):
            raise out
        if out:
            bot.reported.add(gid)
        return out

    bot.report_end = report_end
    return bot


def _reader(bot, fail=()):
    def read(gid):
        bot.reads.append(gid)
        if gid in fail:
            raise ValueError("no such game")
        return b"state-" + gid.encode()
    return read


def test_listed_and_reported_games_are_not_read():
    rgb = pytest.importorskip("tools.real_game_bot")
    bot = _bot(rgb, seen=("a", "b", "c"), reported=("c",))
    bot.check_missing({"a", "b"}, _reader(bot), now=0)
    assert bot.reads == [] and bot.records == []


def test_a_missing_game_that_ended_is_reported_once():
    rgb = pytest.importorskip("tools.real_game_bot")
    bot = _bot(rgb, ended={"b": True})
    bot.check_missing({"a", "c"}, _reader(bot), now=0)
    assert bot.reads == ["b"] and bot.captured == ["b"] and "b" in bot.reported
    assert bot.records == []  # report_end logs the game_over itself
    bot.check_missing({"a", "c"}, _reader(bot), now=10**6)
    assert bot.reads == ["b"]  # reported: never read again


def test_a_missing_game_still_going_is_logged_once_and_rechecked_hourly():
    rgb = pytest.importorskip("tools.real_game_bot")
    bot = _bot(rgb)
    read = _reader(bot)
    bot.check_missing({"a", "c"}, read, now=0)
    assert bot.reads == ["b"]
    assert [(g, e) for g, e, _ in bot.records] == [("b", "game_missing")] and bot.records[0][2] == {"status": 1}
    assert len(bot.said) == 1 and "not in the game list" in bot.said[0]
    bot.check_missing({"a", "c"}, read, now=rgb.MISSING_RECHECK_SECONDS - 1)
    assert bot.reads == ["b"]  # not again within the hour
    bot.check_missing({"a", "c"}, read, now=rgb.MISSING_RECHECK_SECONDS)
    assert bot.reads == ["b", "b"] and len(bot.records) == 1 and len(bot.said) == 1  # read again, said once


def test_failures_never_raise():
    rgb = pytest.importorskip("tools.real_game_bot")
    bot = _bot(rgb, ended={"c": RuntimeError("engine")}, seen=("b", "c"))
    bot.check_missing(set(), _reader(bot, fail={"b"}), now=0)
    assert [(g, e, k) for g, e, k in bot.records] == [("b", "game_missing", {"error": "ValueError"}),
                                                      ("c", "game_missing", {"error": "RuntimeError"})]


def test_without_an_account_nothing_is_read():
    rgb = pytest.importorskip("tools.real_game_bot")
    bot = _bot(rgb)
    bot.account_id = None
    bot.check_missing(set(), _reader(bot), now=0)
    assert bot.reads == []
