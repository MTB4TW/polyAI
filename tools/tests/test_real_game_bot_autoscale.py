"""ParallelPlayer auto-scaling (--max-workers): a game with a state to think about and no free worker starts one more
worker (one at a time, up to the cap, not while the guard says no); a busy game's state goes to an empty worker; a
worker above --workers whose games have had nothing to think about for idle_seconds is stopped, and workers below
--workers never are. Fake workers: no processes."""
import threading
import time

import pytest


class Conn:
    def __init__(self, pp, k):
        self.pp, self.k, self.sent, self.closed = pp, k, [], False

    def send(self, msg):
        self.sent.append(msg)

    def close(self):
        self.closed = True


def _player(n=1, cap=3, idle=300.0, guard=(True, "")):
    rgb = pytest.importorskip("tools.real_game_bot")
    pp = rgb.ParallelPlayer.__new__(rgb.ParallelPlayer)

    class Bot:
        seen, clock, info, said = set(), {}, {}, []

        def urgent(self):
            return {}

        def say(self, text):
            Bot.said.append(text)

    pp.bot, pp.lock = Bot(), threading.RLock()
    pp.changed, pp.ready = threading.Condition(pp.lock), threading.Event()
    pp.conns, pp.procs, pp.busy, pp.up = [], [], [], []
    pp.respawns, pp.idle_since, pp.retired = [], [], []
    pp.assigned, pp.pending, pp.results, pp.failures, pp.crashes, pp.sent_at = {}, {}, {}, {}, {}, {}
    pp.stopping, pp.announced = False, True
    pp.min_workers, pp.max_workers, pp.idle_seconds, pp.scale_guard = n, cap, idle, True
    pp.last_work, pp._next_scale, pp._guard_cache = {}, 0.0, (0.0, True, "")
    pp.spawned = []

    def spawn(k):  # a fake worker that is ready at once
        pp.conns[k], pp.procs[k], pp.busy[k], pp.up[k] = Conn(pp, k), None, None, True
        pp.spawned.append(k)

    pp._spawn = spawn
    pp._guard = lambda: guard
    for k in range(n):
        for lst, v in ((pp.conns, None), (pp.procs, None), (pp.busy, None), (pp.up, False), (pp.respawns, 0),
                       (pp.idle_since, time.monotonic()), (pp.retired, False)):
            lst.append(v)
        spawn(k)
    pp.spawned.clear()
    return pp, Bot


def test_fixed_pool_never_grows():
    pp, _ = _player(n=1, cap=1)
    assert pp.decide("A", b"a1") is None
    assert pp.decide("B", b"b1") is None  # worker 0 busy with A: B waits, no new worker
    assert pp.spawned == [] and len(pp.conns) == 1


def test_waiting_game_starts_one_more_worker_up_to_the_cap():
    pp, bot = _player(n=1, cap=2)
    pp.decide("A", b"a1")  # worker 0 thinks for A
    assert pp.decide("B", b"b1") is None  # no free worker: worker 1 starts
    assert pp.spawned == [1]
    assert pp.decide("B", b"b1") is None  # handed to worker 1 now
    assert pp.busy[1] == "B"
    pp.decide("C", b"c1")  # both busy, at the cap: nothing more starts
    assert pp.spawned == [1]
    assert any("starting worker 2" in s for s in bot.said)


def test_guard_blocks_growth_and_says_why_once():
    pp, bot = _player(n=1, cap=3, guard=(False, "the Mac is throttled (CPU_Speed_Limit 30)"))
    pp.decide("A", b"a1")
    pp.decide("B", b"b1")
    pp.decide("B", b"b1")
    assert pp.spawned == []
    assert sum("throttled" in s for s in bot.said) == 1


def test_only_one_worker_starts_at_a_time():
    pp, _ = _player(n=1, cap=4)

    def slow_spawn(k):  # starting, not ready yet
        pp.conns[k], pp.procs[k], pp.busy[k], pp.up[k] = Conn(pp, k), None, None, False
        pp.spawned.append(k)

    pp._spawn = slow_spawn
    pp.decide("A", b"a1")
    pp.decide("B", b"b1")
    pp.decide("C", b"c1")
    assert pp.spawned == [1]


def test_game_whose_worker_is_busy_moves_to_an_empty_worker():
    pp, _ = _player(n=2, cap=3)  # rebalancing is part of auto-scaling
    pp.assigned["B"] = 0  # B's worker is 0, busy with A; worker 1 holds no game
    pp.busy[0], pp.pending["A"] = "A", ("d", b"a1")
    pp.assigned["A"] = 0
    assert pp.decide("B", b"b1") is None
    assert pp.assigned["B"] == 1 and pp.busy[1] == "B"
    assert ("forget", "B") in pp.conns[0].sent  # the old worker drops B's seat


def test_idle_extra_worker_stops_and_its_games_are_freed():
    pp, bot = _player(n=1, cap=3, idle=60.0)
    pp.decide("A", b"a1")
    pp.decide("B", b"b1")  # starts worker 1
    pp.decide("B", b"b1")  # B on worker 1
    with pp.lock:  # both answered long ago; opponents not moving since
        for k in (0, 1):
            pp.busy[k] = None
        pp.pending.clear()
        old = time.monotonic() - 120
        pp.last_work.update(A=old, B=old)
        pp.idle_since[0] = pp.idle_since[1] = old
    pp._next_scale = 0.0
    pp._retire_idle()
    assert pp.conns[1] is None and pp.retired[1] and "B" not in pp.assigned
    assert pp.conns[0] is not None and pp.assigned["A"] == 0  # the minimum stays, with its game
    assert any("worker 2 stopped" in s for s in bot.said)
    pp.decide("B", b"b2")  # B's opponent moved: it gets a worker again (0 is free)
    assert pp.assigned["B"] == 0


def test_worker_with_a_recently_active_game_stays():
    pp, _ = _player(n=1, cap=2, idle=60.0)
    pp.decide("A", b"a1")
    pp.decide("B", b"b1")
    pp.decide("B", b"b1")
    with pp.lock:
        pp.busy[0] = pp.busy[1] = None
        pp.pending.clear()
        pp.idle_since[1] = time.monotonic() - 120
        pp.last_work["B"] = time.monotonic() - 10  # B's opponent moved 10 s ago
    pp._next_scale = 0.0
    pp._retire_idle()
    assert pp.conns[1] is not None


def test_busy_worker_is_never_stopped():
    pp, _ = _player(n=1, cap=2, idle=0.0)
    pp.decide("A", b"a1")
    pp.decide("B", b"b1")
    pp.decide("B", b"b1")  # worker 1 is thinking for B
    pp._next_scale = 0.0
    pp._retire_idle()
    assert pp.conns[1] is not None


def test_stopped_slot_is_reused_by_the_next_new_worker():
    pp, _ = _player(n=1, cap=2, idle=0.0)
    pp.decide("A", b"a1")
    pp.decide("B", b"b1")
    with pp.lock:
        pp.busy[1] = None
        pp.idle_since[1] = time.monotonic() - 10
    pp._next_scale = 0.0
    pp._retire_idle()
    assert pp.conns[1] is None
    pp.decide("C", b"c1")  # worker 0 still busy with A: a new worker starts in slot 1
    assert pp.spawned == [1, 1] and len(pp.conns) == 2
