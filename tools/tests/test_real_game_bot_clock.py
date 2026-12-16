"""RealGameBot's turn clock: a search starts only if the turn's remaining moves still fit after it. The moves without
search are budgeted at the measured round trip (median of recent ones) when it is longer than the assumed one, and a
turn whose deadline the game list does not show yet is guessed at the game's shortest recent turn, not 60 s.
Regression (Dec 15): moves took ~3.3 s against 2.0 s assumed, and a 28 s turn was guessed at 60 s, so turns ran out
before their End turn."""
import pytest


def _bot(worker=True, samples=()):
    rgb = pytest.importorskip("tools.real_game_bot")
    bot = rgb.RealGameBot.__new__(rgb.RealGameBot)
    bot.worker = worker
    bot.trip_samples = list(samples)
    return rgb, bot


def _seat(rgb, f3=(10.0,), lengths=(8,)):
    g = rgb.GameSeat(seat=None)
    g.f3_seconds, g.turn_lengths = list(f3), list(lengths)
    return g


def test_assumed_round_trip_without_samples():
    rgb, bot = _bot()
    g = _seat(rgb)  # 8 moves a turn, a search ~12 s; at decision 0: 7 moves after, 7 * 2.0 + 3 = 17 s kept
    assert bot._clock_says_fast(g, 0, 12 + 17 + 1)[0] is False
    assert bot._clock_says_fast(g, 0, 12 + 17 - 1)[0] is True


def test_measured_round_trip_widens_the_reserve():
    rgb, bot = _bot(samples=[3.2, 3.4, 3.3, 3.5])
    g = _seat(rgb)  # 7 * 3.4 + 3 = 26.8 s kept: 30 s left no longer allows a 12 s search
    fast, why = bot._clock_says_fast(g, 0, 12 + 17 + 1)
    assert fast is True and "27s kept" in why
    assert bot._clock_says_fast(g, 0, 12 + 27 + 1)[0] is False


def test_too_few_or_short_samples_keep_the_assumed_round_trip():
    rgb, bot = _bot(samples=[9.0, 9.0])  # fewer than 3: not used
    g = _seat(rgb)
    assert bot._clock_says_fast(g, 0, 12 + 17 + 1)[0] is False
    bot.trip_samples = [0.5, 0.6, 0.7]  # shorter than assumed: the assumed 2.0 s stays
    assert bot._clock_says_fast(g, 0, 12 + 17 + 1)[0] is False


def test_unknown_clock_never_forces_fast():
    rgb, bot = _bot()
    assert bot._clock_says_fast(_seat(rgb), 0, None) == (False, "")


def test_pass_visits_only_games_on_a_short_clock():
    rgb = pytest.importorskip("tools.real_game_bot")
    assert rgb.pass_games(["a", "b", "c"], {"c": 20.0, "b": 40.0}) == ["c", "b"]
    assert rgb.pass_games(["a", "b", "c"], {}) == ["a", "b", "c"]  # nothing urgent: every game, list order


def test_friends_and_invitations_wait_while_a_game_is_urgent():
    import inspect
    src = inspect.getsource(pytest.importorskip("tools.real_game_bot").main)
    assert "client.accept_friends = friends_unless_urgent" in src
    assert "client.accept_invitations = invitations_unless_urgent" in src
