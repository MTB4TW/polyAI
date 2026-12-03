"""The champion's fast inference path (tools/kevinz_bot/champion.py, POLYVISION_FAST_CHAMPION) against the original
code, bit for bit: views, memory updates, feature planes, catalogs, masks, network outputs, head logits, moves.

Always run: random weights on synthetic positions (random planes covering the rare structures: temples, windmills,
sawmills, forges, markets, ruins, lighthouses; invisible units, peace, progression rows, city work, every move kind,
out-of-range ids) and batches with repeated states. With the champion's clone (KEVINZ_BOT_SRC) and engine_fast:
the real weights on positions of a short game on a data seed (30000+). tools/check_fast_champion.py check-champion
does the same on thousands of recorded calls.
"""

import copy
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.kevinz_bot import champion as ch  # noqa: E402
from tools.tests.test_kevinz_champion import KINDS, NAMES, TILE_PLANES, random_params  # noqa: E402

HAVE_CLONE = ch.weights_path().exists()
HAVE_ENGINE_FAST = HAVE_CLONE and importlib.util.find_spec("engine_fast") is not None
P = {name: i for i, name in enumerate(TILE_PLANES)}
IMPROVEMENTS = (-1, 0, 0, 0, 0, 1, 1, 2, 5, 5, 6, 12, 12, 13, 21, 21, 22, 47, 50, 50, 17, 18, 19, 20, 23, 24, 11, 3,
                201)


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)


def random_turn(rng, size=11, viewer=1):
    n = size * size
    tiles = np.zeros((len(TILE_PLANES), n), dtype=np.int16)

    def put(name, values, p=None):
        tiles[P[name]] = rng.choice(values, size=n, p=p)

    put("explored", [0, 1, 1, 1])
    put("terrain", list(range(-1, 9)))
    put("climate", list(range(0, 5)))
    put("resource", list(range(-1, 10)))
    put("improvement", list(IMPROVEMENTS))
    put("improvement_level", list(range(0, 7)))
    put("owner", [-1, 0, 0, 1, 2])
    put("capital_of", [-1, 0, 0, 0, 1, 2])
    tiles[P["ruling_city"]] = rng.integers(-1, n, n)
    put("road", [-1, 0, 0, 1])
    put("unit_kind", [0] * 6 + [1, 2, 3, 5, 8, 26, 39, 63])
    put("unit_owner", [0, 1, 2])
    tiles[P["unit_health"]] = rng.integers(-1, 41, n)
    put("unit_veteran", [-1, 0, 1])
    tiles[P["unit_effects"]] = rng.choice([-1, 0, 0, 0, 1, 2, 4, 8, 9, 15], n)
    put("unit_passenger", [-1, 0, 0, 3])
    put("unit_moved", [-1, 0, 1])
    put("unit_attacked", [-1, 0, 1])
    put("unit_kills", [-1, 0, 1, 2, 5])
    tiles[P["unit_home"]] = rng.integers(-1, n, n)
    put("city_population", list(range(-1, 6)))
    put("city_connected", [-1, 0, 1])
    put("city_progress", list(range(-1, 6)))
    put("city_wall", [0, 0, 1])
    put("city_parks", [-1, 0, 0, 1, 2])
    put("city_super_units", [-1, 0, 0, 1])
    other = 3 - viewer
    players = np.full((4, 4), -1, dtype=np.int64)
    players[0] = [viewer, 4, 0, 0]
    if rng.random() < 0.8:
        players[1] = [other, 2, int(rng.choice([0, 1, 1, 2])), 5]
    tech = np.full(51, -1, dtype=np.int16)
    t = rng.choice(np.arange(0, 45), size=int(rng.integers(0, 20)), replace=False)
    tech[:len(t)] = t
    names = list(KINDS)
    k = int(rng.integers(0, 60))
    moves = np.zeros((k, 6), dtype=np.int32)
    for i in range(k):
        kind = KINDS[str(rng.choice(names))]
        moves[i] = [kind, rng.integers(-1, n + 2), rng.integers(-1, n + 2),
                    rng.choice([-1, 0, 1, 2, 7, 9, 10, 11, 14, 15, 23, 25, 46, 17, 130]), -1, 0]
        if rng.random() < 0.1 and i:  # a duplicate row
            moves[i] = moves[i - 1]
    scalars = np.array([viewer, int(rng.integers(0, 40)), int(rng.integers(0, 60))], dtype=np.int32)
    return SimpleNamespace(game="slot0", seat=viewer, size=size, tiles=tiles, scalars=scalars, players=players,
                           tech=tech, moves=moves, previews=np.zeros((k, 4), np.int16), names=NAMES)


def random_memory(rng, n):
    m = ch.Memory()
    for t in rng.choice(n, size=int(rng.integers(0, 6)), replace=False).tolist():
        m.rewards[t] = rng.integers(0, 2, 9).astype(np.int32)
    m.embassy = bool(rng.random() < 0.2)
    for t in rng.choice(n, size=int(rng.integers(0, 4)), replace=False).tolist():
        m.temple_turn[t] = int(rng.integers(0, 20))
    m.built = set(rng.choice([17, 18, 23, 25, 27], size=int(rng.integers(0, 3)), replace=False).tolist())
    m.monuments = set(rng.choice([23, 24, 28], size=int(rng.integers(0, 2)), replace=False).tolist())
    for t in rng.choice(n, size=int(rng.integers(0, 40)), replace=False).tolist():
        m.resource[t] = int(rng.integers(0, 9))
    return m


def random_progression(rng):
    row = np.zeros(73, dtype=np.int32)
    row[3:11] = rng.choice([0, 0, 23, 25, 29], 8)
    tasks = row[11:41].reshape(10, 3)
    tasks[:, 0] = rng.integers(0, 9, 10)
    tasks[:, 1] = rng.integers(0, 2, 10)
    row[65:73] = rng.integers(0, 2, 8)
    return row


def prepare(turn, other, memory, progression, city_work, fast):
    with ch.fast_path(fast):
        v = ch.build_view(turn, other, memory, progression, city_work)
        board, glob = ch.encode(v, int(turn.size))
        cat = ch.catalog(turn)
    return v, board, glob, cat


def same_memory(a, b):
    return (a.embassy == b.embassy and a.built == b.built and a.monuments == b.monuments
            and list(a.temple_turn.items()) == list(b.temple_turn.items())
            and list(a.resource.items()) == list(b.resource.items()) and list(a.rewards) == list(b.rewards)
            and all(same(a.rewards[k], b.rewards[k]) for k in a.rewards))


class _NoPolicy:
    sample = False


class FastPathToggleTest(unittest.TestCase):
    def test_context_manager_restores(self):
        old = ch._FAST[0]
        with ch.fast_path(not old):
            self.assertEqual(ch._FAST[0], not old)
        self.assertEqual(ch._FAST[0], old)


class RobustnessTest(unittest.TestCase):
    """Inputs the engine never gives, the toggle's parsing, the trunk self-test, the catalog snapshot."""

    def test_names_with_only_kinds(self):
        """An engine_names dict with only 'kinds': the original code (which reads nothing else) on both paths."""
        turn = SimpleNamespace(size=11, names={"kinds": {"Move": 1, "EndTurn": 2, "Research": 3}},
                               moves=np.array([[1, 3, 4, -1, -1, -1], [2, -1, -1, -1, -1, -1],
                                               [3, -1, -1, 6, -1, 5]]))
        with ch.fast_path(False):
            slow = ch.catalog(turn)
        with ch.fast_path(True):
            fast = ch.catalog(turn)
            self.assertIsNone(fast.arrays)  # it took the original code
        self.assertEqual(list(slow.entries.items()), list(fast.entries.items()))
        self.assertEqual(slow.unmapped, fast.unmapped)
        for fast_on in (False, True):
            with ch.fast_path(fast_on):
                seat = ch.ChampionSeat(_NoPolicy())
                triple = next(iter(slow.entries))
                v = {"turn": 1}
                self.assertEqual(seat.finish(turn, v, slow, triple), slow.entries[triple])

    def test_toggle_parsing(self):
        import subprocess

        code = "from tools.kevinz_bot import champion as ch; print(ch._FAST[0])"
        for value, want in (("0", "False"), ("false", "False"), ("False", "False"), ("OFF", "False"),
                            (" No ", "False"), ("1", "True"), ("", "True"), ("on", "True")):
            env = {k: v for k, v in __import__("os").environ.items()}
            env["POLYVISION_FAST_CHAMPION"] = value
            out = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, env=env, capture_output=True,
                                 text=True, check=True).stdout.strip()
            self.assertEqual(out, want, repr(value))

    def test_trunk_selftest_passes_here_and_catches_a_difference(self):
        params = random_params(7)
        net = ch.Network(params)
        rng = np.random.default_rng(30002)
        board = rng.standard_normal((3, 9, 9, 138)).astype(np.float32)
        glob = rng.standard_normal((3, 397)).astype(np.float32)
        with ch.fast_path(True):
            self.assertTrue(ch._fast_trunk_ok(net, board, glob))
        self.assertTrue(ch.fast_stats()["trunk_selftest"]["9x9"])
        # a fast trunk that differs in one bit: the self-test refuses it and encode keeps the original code
        real = ch._encode_trunk_fast

        def broken(net_, board_, glob_, groups=None):
            tiles, g, value = real(net_, board_, glob_, groups)
            value = value.copy()
            value[-1] = np.nextafter(value[-1], np.float32(np.inf))
            return tiles, g, value
        ch._encode_trunk_fast = broken
        try:
            net2 = ch.Network(random_params(8))
            board2 = rng.standard_normal((2, 7, 7, 138)).astype(np.float32)
            glob2 = rng.standard_normal((2, 397)).astype(np.float32)
            with ch.fast_path(True):
                self.assertFalse(ch._fast_trunk_ok(net2, board2, glob2))
                out_fast = net2.encode(board2, glob2)
            with ch.fast_path(False):
                out_slow = net2.encode(board2, glob2)
            for x, y in zip(out_fast, out_slow):
                self.assertTrue(same(x, y))
        finally:
            ch._encode_trunk_fast = real
        self.assertFalse(ch.fast_stats()["trunk_selftest"]["7x7"])

    def test_catalog_snapshot_length_change(self):
        rng = np.random.default_rng(30003)
        turn = random_turn(rng)
        while len(ch.catalog(turn).entries) < 3:
            turn = random_turn(rng)
        with ch.fast_path(True):
            cat = ch.catalog(turn)
            self.assertIsNotNone(cat.arrays)
            dropped = next(iter(cat.entries))
            del cat.entries[dropped]  # a caller changing the entries afterwards: the masks follow the dict
            fam, src, _ = dropped
            fast = cat.family_mask(), cat.source_mask(fam, 121), cat.target_mask(fam, src, 121)
        with ch.fast_path(False):
            slow = cat.family_mask(), cat.source_mask(fam, 121), cat.target_mask(fam, src, 121)
        for x, y in zip(slow, fast):
            self.assertTrue(same(x, y))


class SyntheticPositionsTest(unittest.TestCase):
    """Views, memory, planes and catalogs on random positions, slow vs fast."""

    def compare(self, turn, other, memory, progression, city_work):
        m1, m2 = copy.deepcopy(memory), copy.deepcopy(memory)
        a = prepare(turn, other, m1, progression, city_work, False)
        b = prepare(turn, other, m2, progression, city_work, True)
        self.assertEqual(list(a[0]), list(b[0]))
        for k in a[0]:
            self.assertTrue(same(a[0][k], b[0][k]) and type(a[0][k]) is type(b[0][k]), k)
        self.assertTrue(same(a[1], b[1]), "board")
        self.assertTrue(same(a[2], b[2]), "glob")
        self.assertEqual(list(a[3].entries.items()), list(b[3].entries.items()))
        self.assertEqual(list(a[3].unmapped.items()), list(b[3].unmapped.items()))
        self.assertEqual(a[3].duplicates, b[3].duplicates)
        self.assertTrue(same_memory(m1, m2))
        n = int(turn.size) ** 2
        for cat_slow, cat_fast in ((a[3], b[3]),):
            with ch.fast_path(False):
                fm = cat_slow.family_mask()
                sm = {f: cat_slow.source_mask(f, n) for f in range(ch.FAMILIES)}
                tm = {(f, s): cat_slow.target_mask(f, s, n) for f in range(ch.FAMILIES) for s in np.flatnonzero(sm[f])}
            with ch.fast_path(True):
                self.assertTrue(same(fm, cat_fast.family_mask()))
                for f in range(ch.FAMILIES):
                    self.assertTrue(same(sm[f], cat_fast.source_mask(f, n)))
                for (f, s), m in tm.items():
                    self.assertTrue(same(m, cat_fast.target_mask(f, int(s), n)))
        return a, b

    def test_random_positions(self):
        rng = np.random.default_rng(30001)
        for i in range(300):
            size = 11 if i % 5 else int(rng.choice([8, 14]))
            viewer = 1 + i % 2
            turn = random_turn(rng, size, viewer)
            other = random_turn(rng, size, 3 - viewer) if rng.random() < 0.8 else None
            n = size * size
            prog = random_progression(rng) if rng.random() < 0.6 else None
            work = rng.integers(-1, 7, n).astype(np.int16) if rng.random() < 0.7 else None
            self.compare(turn, other, random_memory(rng, n), prog, work)

    def test_batched_prepare_and_views(self):
        """ChampionSeat.prepare_many, build_views and encode_views against prepare / build_view / encode."""
        rng = np.random.default_rng(30005)
        for size, k in ((11, 1), (11, 2), (11, 9), (11, 40), (8, 5)):
            n = size * size
            items, seats_slow, seats_fast = [], [], []
            for i in range(k):
                viewer = 1 + int(rng.integers(0, 2))
                turn = random_turn(rng, size, viewer)
                if i % 4 == 0:  # a catalog with nothing in it: the fallback move
                    turn.moves = np.array([[KINDS["Resign"], -1, -1, -1, -1, 0]], dtype=np.int32)
                other = random_turn(rng, size, 3 - viewer) if rng.random() < 0.8 else None
                prog = random_progression(rng) if rng.random() < 0.6 else None
                work = rng.integers(-1, 7, n).astype(np.int16) if rng.random() < 0.7 else None
                memory = random_memory(rng, n)
                a, b = ch.ChampionSeat(policy=_NoPolicy()), ch.ChampionSeat(policy=_NoPolicy())
                a.memory, b.memory = copy.deepcopy(memory), copy.deepcopy(memory)
                seats_slow.append(a)
                seats_fast.append(b)
                items.append((turn, other, prog, work))
            with ch.fast_path(False):
                slow = [s.prepare(*it) for s, it in zip(seats_slow, items)]
                slow_views = [ch.build_view(t, o, s.memory.copy(), p, w) for s, (t, o, p, w) in zip(seats_slow, items)]
            with ch.fast_path(True):
                fast = ch.ChampionSeat.prepare_many([(s,) + it for s, it in zip(seats_fast, items)])
                views = ch.build_views([(t, o, s.memory.copy(), p, w) for s, (t, o, p, w) in zip(seats_fast, items)])
                boards, globs = ch.encode_views(views, size)
            for x, y, a, b in zip(slow, fast, seats_slow, seats_fast):
                self.assertEqual(isinstance(x, int), isinstance(y, int))
                if isinstance(x, int):
                    self.assertEqual(x, y)
                else:
                    for key in x[0]:
                        self.assertTrue(same(x[0][key], y[0][key]), key)
                    self.assertTrue(same(x[1], y[1]) and same(x[2], y[2]))
                    self.assertEqual(list(x[3].entries.items()), list(y[3].entries.items()))
                self.assertTrue(same_memory(a.memory, b.memory))
                self.assertEqual(a.counts, b.counts)
            for v1, v2, b2, g2 in zip(slow_views, views, boards, globs):
                for key in v1:
                    self.assertTrue(same(v1[key], v2[key]), key)
                with ch.fast_path(False):
                    b1, g1 = ch.encode(v1, size)
                self.assertTrue(same(b1, b2) and same(g1, g2))

    def test_memory_copy_is_a_deepcopy(self):
        rng = np.random.default_rng(30006)
        for _ in range(20):
            m = random_memory(rng, 121)
            c = m.copy()
            self.assertTrue(same_memory(m, copy.deepcopy(m)) and same_memory(m, c))
            for t in c.rewards:
                c.rewards[t][0] += 5
                self.assertFalse(same(c.rewards[t], m.rewards[t]))

    def test_hand_built_catalog_has_no_arrays(self):
        cat = ch.Catalog({(ch.MOVE, 3, 4): 0, (ch.END, 0, 0): 1}, {}, 0)
        for fast in (False, True):
            with ch.fast_path(fast):
                self.assertEqual(np.flatnonzero(cat.family_mask()).tolist(), [ch.MOVE, ch.END])
                self.assertEqual(np.flatnonzero(cat.source_mask(ch.MOVE, 121)).tolist(), [3])
                self.assertEqual(np.flatnonzero(cat.target_mask(ch.MOVE, 3, 121)).tolist(), [4])


class NetworkTest(unittest.TestCase):
    """The trunk, heads and policy on random weights and random planes, with repeated states in a batch."""

    @classmethod
    def setUpClass(cls):
        cls.params = random_params(7)
        cls.net = ch.Network(cls.params)

    def boards(self, rng, k, size=11):
        b = (rng.random((k, size, size, ch.BOARD_CHANNELS)) < 0.06).astype(np.float32)
        b[..., 110:120] *= rng.random((k, size, size, 10)).astype(np.float32)
        g = (rng.random((k, ch.GLOBAL_ENTRIES)) < 0.1).astype(np.float32)
        return b, g

    def test_encode_batches_with_repeats(self):
        rng = np.random.default_rng(30002)
        for k in (1, 2, 3, 5, 16, 17, 33, 40):
            b, g = self.boards(rng, k)
            if k > 2:  # repeated states, as the search's forks give
                b[1], g[1] = b[0], g[0]
                b[-1], g[-1] = b[k // 2], g[k // 2]
            with ch.fast_path(False):
                slow = self.net.encode(b, g)
            with ch.fast_path(True):
                fast = self.net.encode(b, g)
            for x, y in zip(slow, fast):
                self.assertTrue(same(x, y), f"batch {k}")

    def test_threads_do_not_share_buffers(self):
        import threading

        rng = np.random.default_rng(30007)
        batches = [self.boards(rng, k) for k in (3, 20, 7, 16)]
        with ch.fast_path(False):
            want = [self.net.encode(b, g) for b, g in batches]
        got = [None] * len(batches)

        def run(i):
            for _ in range(5):
                got[i] = self.net.encode(*batches[i])

        with ch.fast_path(True):
            threads = [threading.Thread(target=run, args=(i,)) for i in range(len(batches))]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        for w, g in zip(want, got):
            for x, y in zip(w, g):
                self.assertTrue(same(x, y))

    def test_heads_and_policy(self):
        rng = np.random.default_rng(30003)
        b, g = self.boards(rng, 12)
        b[3], g[3] = b[2], g[2]
        tiles, gg, _ = self.net.encode(b, g)
        for f in range(ch.FAMILIES):
            for fast_first in (True, False):  # the key cache must not leak between calls
                with ch.fast_path(fast_first):
                    x = self.net.target_logits(tiles[0], gg[0], f, 5)
                with ch.fast_path(not fast_first):
                    y = self.net.target_logits(tiles[0], gg[0], f, 5)
                self.assertTrue(same(x, y), f)
        cats = []
        for i in range(12):
            entries = {}
            for j, (f, s, t) in enumerate(zip(rng.integers(0, 17, 40), rng.integers(0, 121, 40),
                                              rng.integers(0, 128, 40))):
                s = 0 if f in (ch.RESEARCH, ch.DIPLOMATIC, ch.END, ch.RESIGN) else int(s)
                entries.setdefault((int(f), s, int(t) % 121), j)
            cats.append(ch.Catalog(entries, {}, 0))
        cats[3] = cats[2]
        pol = ch.ChampionPolicy(self.params)
        with ch.fast_path(False):
            slow = pol.act_batch(list(b), list(g), cats, 11)
            slow1 = [pol.act(b[i], g[i], cats[i], 11) for i in range(12)]
        with ch.fast_path(True):
            fast = pol.act_batch(list(b), list(g), cats, 11)
            fast1 = [pol.act(b[i], g[i], cats[i], 11) for i in range(12)]
        self.assertEqual(slow, fast)
        self.assertEqual(slow1, fast1)

    def test_sampling_keeps_the_random_stream(self):
        rng = np.random.default_rng(30004)
        b, g = self.boards(rng, 6)
        cats = [ch.Catalog({(ch.MOVE, s, t): j for j, (s, t) in enumerate(zip(range(6), range(60, 66)))}
                           | {(ch.END, 0, 0): 7}, {}, 0) for _ in range(6)]
        out = {}
        for fast in (False, True):
            with ch.fast_path(fast):
                pol = ch.ChampionPolicy(self.params, sample=True, seed=3)
                out[fast] = (pol.act_batch(list(b), list(g), cats, 11),
                             [pol.act(b[i], g[i], cats[i], 11) for i in range(6)], pol.rng.bit_generator.state)
        self.assertEqual(out[False], out[True])


@unittest.skipUnless(HAVE_ENGINE_FAST, "needs the champion's weights (KEVINZ_BOT_SRC) and engine_fast")
class RealGameTest(unittest.TestCase):
    """The real weights on every champion decision of a short game (data seed 30007, both seats the champion)."""

    def test_game_positions(self):
        import os

        os.environ.update({"POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1"})
        from pol_env.Tribes.py import polybots_env as pe

        ef = pe.import_engine()
        game = pe.EngineGame(pe.make_batch(ef, 11), ef)
        params = ch.load_params()
        game.reset(30007, [pe.TRIBE_OUMAJI, pe.TRIBE_BARDUR])
        seats = {1: ch.ChampionSeat(ch.ChampionPolicy(params)), 2: ch.ChampionSeat(ch.ChampionPolicy(params))}
        boards, globs, cats = [], [], []
        decisions = 0
        while game.playing() and decisions < 160:
            seat = seats[game.mover()]
            turn, other = game.turn(), game.other_turn()
            prog, work = ch.progression_row(game), ch._output_row(game, "city_work")
            m1, m2 = copy.deepcopy(seat.memory), copy.deepcopy(seat.memory)
            a = prepare(turn, other, m1, prog, work, False)
            b = prepare(turn, other, m2, prog, work, True)
            for k in a[0]:
                self.assertTrue(same(a[0][k], b[0][k]), k)
            self.assertTrue(same(a[1], b[1]) and same(a[2], b[2]))
            self.assertEqual(list(a[3].entries.items()), list(b[3].entries.items()))
            self.assertTrue(same_memory(m1, m2))
            with ch.fast_path(False):
                index = seat.move(turn, other, prog, work)
            if a[3].entries:
                boards.append(a[1])
                globs.append(a[2])
                cats.append(a[3])
            game.play(index)
            decisions += 1
        self.assertGreater(len(boards), 50)
        pol = ch.ChampionPolicy(params)
        for k in (1, 7, 32, len(boards)):
            with ch.fast_path(False):
                slow = pol.act_batch(boards[:k], globs[:k], cats[:k], 11), pol.net.encode(np.stack(boards[:k]),
                                                                                            np.stack(globs[:k]))
            with ch.fast_path(True):
                fast = pol.act_batch(boards[:k], globs[:k], cats[:k], 11), pol.net.encode(np.stack(boards[:k]),
                                                                                            np.stack(globs[:k]))
            self.assertEqual(slow[0], fast[0])
            for x, y in zip(slow[1], fast[1]):
                self.assertTrue(same(x, y))


if __name__ == "__main__":
    unittest.main()
