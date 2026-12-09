"""ParallelPlayer.decide on a short clock (a live game): the move a worker answers within URGENT_WAIT_SECONDS is
returned in the same pass, once. Regression: the wait's predicate called the consuming _answer, so the move was
deleted before decide read it, decide returned None, nothing was sent, and the same state went back to the worker
every pass (the console logged the same move every ~1.5 s until the turn timed out)."""
import threading
import time

import pytest


def _player(urgent):
    rgb = pytest.importorskip("tools.real_game_bot")
    pp = rgb.ParallelPlayer.__new__(rgb.ParallelPlayer)

    class Bot:
        seen, clock, info = set(), {}, {}

        def urgent(self):
            return dict(urgent)

    class Conn:  # a worker that answers a no-search move in 0.1 s
        decisions = 0

        def send(self, msg):
            _, gid, digest, state, clock, info = msg
            Conn.decisions += 1

            def answer():
                time.sleep(0.1)
                with pp.lock:
                    pp.busy[0] = None
                    pp.pending.pop(gid, None)
                    pp.results[gid] = (digest, (b"cmd", 7), None, None, state)
                    pp.changed.notify_all()

            threading.Thread(target=answer, daemon=True).start()

    pp.bot, pp.lock = Bot(), threading.RLock()
    pp.changed, pp.ready = threading.Condition(pp.lock), threading.Event()
    pp.conns, pp.procs, pp.busy, pp.up = [Conn()], [None], [None], [True]
    pp.assigned, pp.pending, pp.results, pp.failures, pp.crashes, pp.sent_at = {}, {}, {}, {}, {}, {}
    pp.stopping = False
    return pp, Conn


def test_urgent_game_gets_its_move_in_the_same_pass_once():
    pp, conn = _player({"G": 30.0})
    assert pp.decide("G", b"state") == (b"cmd", 7)
    assert conn.decisions == 1
    assert "G" not in pp.results  # taken: the client sends it once; the next state is a new one


def test_game_without_a_short_clock_gets_its_move_on_the_next_pass():
    pp, conn = _player({})
    assert pp.decide("G", b"state") is None  # handed to the worker; the client waits
    time.sleep(0.3)
    assert pp.decide("G", b"state") == (b"cmd", 7)
    assert conn.decisions == 1
