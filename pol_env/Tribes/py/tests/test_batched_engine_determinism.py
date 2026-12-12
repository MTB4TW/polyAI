"""L0 (batched-pipeline plan, M0b): a recorded game replayed inside a large engine batch equals the trace.

Trace games are replayed at random slots of a 1024-slot, 8-worker EngineBatch whose other slots play random filler
games (reset as they finish), once through `step` (engine move rows) and once through `step_table` (the fixed
action table). Every state of every trace game must match:

- the committed engine fixture (pol_env/Tribes/py/tests/data/batched/engine_digests.npz: the smoke + edge games'
  moves and a digest of every state's raw arrays: views, moves, previews, other view, progression, city_work,
  status, winner), which needs only engine_fast;
- the committed smoke traces (pol_env/Tribes/py/tests/data/batched/smoke), compared array by array (or the set in
  POLYVISION_BATCHED_TRACES, e.g. runs/positions/batched/full);
- and, without any recorded data, a random game played alone in a 1-slot batch replayed inside the big batch.

Skipped without engine_fast (rules version 124) or with an engine whose pin differs from the traces'.

    POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots .venv/bin/python -m unittest -v \\
        pol_env.Tribes.py.tests.test_batched_engine_determinism
"""

import importlib
import os
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
BATCHED_ENV = {"POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots"}
FIXTURE_DIR = Path(__file__).resolve().parent / "data/batched"
G = int(os.environ.get("POLYVISION_BATCHED_L0_SLOTS", "1024"))
WORKERS = int(os.environ.get("POLYVISION_BATCHED_L0_WORKERS", "8"))


def _engine():
    try:
        import engine_fast
        engine_fast.Batch(games=1, size=11)
    except (ImportError, ValueError, OSError):
        return None
    return engine_fast if int(getattr(engine_fast, "RULES", 0)) == 124 else None


EF = _engine()


def _modules():
    with mock.patch.dict(os.environ, BATCHED_ENV):
        importlib.import_module("pol_env.Tribes.py.batched.spec")
        importlib.import_module("pol_env.Tribes.py.batched.engine_batch")
    from tools.batched import replay_parity, traces

    return traces, replay_parity


@unittest.skipIf(EF is None, "engine_fast (rules 124) is not installed")
class EngineDeterminismTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.T, cls.R = _modules()

    def _check(self, rep):
        self.assertTrue(rep.ok, str(rep))
        self.assertGreater(rep.checked, 0)

    def test_fixture_digests_in_large_batch_step(self):
        games = self.T.load_engine_fixture()
        self.assertGreaterEqual(len(games), 8)
        from pol_env.Tribes.py.batched.spec import check_engine_pin

        check_engine_pin(games[0].meta)
        rep = self.R.Report("engine", "vec", traces=len(games))
        self.R.replay_in_batch(games, rep, G=G, workers=WORKERS, seed=11, digests_only=True)
        self._check(rep)
        self.assertEqual(rep.checked, sum(g.n_states for g in games))
        self.assertGreater(int(rep.extra["filler_games"]), 0)

    def test_fixture_digests_in_large_batch_step_table(self):
        games = self.T.load_engine_fixture()
        rep = self.R.Report("engine", "vec", traces=len(games))
        self.R.replay_in_batch(games, rep, G=G, workers=WORKERS, seed=12, digests_only=True, use_table=True)
        self._check(rep)

    def test_traces_array_by_array(self):
        src = os.environ.get("POLYVISION_BATCHED_TRACES") or str(FIXTURE_DIR / "smoke")
        traces = list(self.T.iter_traces(src))
        if not traces:
            self.skipTest(f"no traces in {src}")
        rep = self.R.Report("engine", "vec", traces=len(traces))
        self.R.replay_in_batch(traces, rep, G=G, workers=WORKERS, seed=13)
        self._check(rep)
        alone = self.R.Report("engine", "legacy", traces=len(traces))
        for t in traces:
            self.R.replay_in_batch([t], alone, G=1, workers=1, fillers=False)
        self._check(alone)

    def test_random_game_alone_equals_in_batch(self):
        """No recorded data: a random game (data seed 30995) alone in a 1-slot batch vs inside the big batch."""
        from pol_env.Tribes.py.batched.engine_batch import EngineBatch

        rng = np.random.default_rng(5)
        one = EngineBatch(1, 1)
        one.reset([0], [30995], [10, 7], map=1, mode=4, action_limit=3000)
        never = np.array([int(dict(EF.KINDS)[k]) for k in ("Resign", "EndMatch")])
        rows, states = [], []
        for _ in range(400):
            t = one.fetch()
            states.append(self.R._slot_live(t, 0, other=True, extras=True))
            if int(t.status[0]) != 1:
                break
            r = int(self.R._random_rows(t, rng, never)[0])
            if r < 0:
                break
            rows.append(r)
            self.assertEqual(int(one.step(np.array([r]))[0]), 1)
        if len(states) == len(rows):  # the state after the last decision
            states.append(self.R._slot_live(one.fetch(), 0, other=True, extras=True))
        digests = np.stack([np.frombuffer(self.T.live_digest(s), np.uint8) for s in states])
        data = {"d_row": np.array(rows, np.int32), "s_digest": digests,
                "s_other_present": np.ones(len(states), bool), "s_status": np.array([s["status"] for s in states])}
        meta = {"map_seed": 30995, "tribes": [10, 7], "map": 1, "config": {"mode": 4, "action_limit": 3000}}
        game = self.T.Trace(Path("random_30995"), data, meta)
        rep = self.R.Report("engine", "vec", traces=1)
        self.R.replay_in_batch([game], rep, G=G, workers=WORKERS, seed=14, digests_only=True)
        self._check(rep)
        self.assertEqual(rep.checked, len(states))


@unittest.skipIf(EF is None, "engine_fast (rules 124) is not installed")
class EngineBatchTest(unittest.TestCase):
    """EngineBatch / SlotGame plumbing: the cache, staleness, grouped resets, and the legacy EngineGame facade."""

    @classmethod
    def setUpClass(cls):
        with mock.patch.dict(os.environ, BATCHED_ENV):
            cls.EB = importlib.import_module("pol_env.Tribes.py.batched.engine_batch")

    def test_forbidden_outputs(self):
        with self.assertRaises(ValueError):
            self.EB.EngineBatch(4, 1, outputs=("previews", "defence"))

    def test_cache_and_staleness(self):
        eb = self.EB.EngineBatch(8, 2)
        eb.reset(np.arange(8), np.arange(31000, 31008), [[10, 7]] * 4 + [[7, 10]] * 4)
        t = eb.fetch()
        self.assertIs(t, eb.fetch())
        self.assertEqual(t.tiles.shape, (8, 29, 121))
        self.assertFalse(t.tiles.flags.writeable)
        o = t.other()
        self.assertEqual(o.tiles.shape, (8, 29, 121))
        self.assertEqual(t.progression().shape[0], 8)
        rows = np.full(8, -1, np.int64)
        rows[3] = 0
        applied = eb.step(rows)
        self.assertEqual(int(applied[3]), 1)
        self.assertEqual(int(applied[0]), 0)
        t._other = None
        with self.assertRaises(RuntimeError):
            t.other()

    def test_slot_game_matches_engine_game(self):
        """The legacy EngineGame on its own batch and SlotGame on slot 5 of a shared batch play the same game, while
        the other 15 slots of the shared batch move too (a random legal row each, between slot 5's plays)."""
        from pol_env.Tribes.py import polybots_env as pe

        eb = self.EB.EngineBatch(16, 4)
        eb.reset(np.arange(16), np.arange(31100, 31116), [10, 7])
        sg = self.EB.SlotGame(eb, 5)
        sg.reset(31200, [10, 7], 1, pe.MODE_MIGHT, 3000)
        ref = pe.EngineGame(pe.make_batch(EF, 11), EF)
        ref.reset(31200, [10, 7], 1, pe.MODE_MIGHT, 3000)
        rng, other_rng, moved = np.random.default_rng(0), np.random.default_rng(1), 0
        kinds = pe.engine_names(EF)["kinds"]
        never = [int(kinds["Resign"]), int(kinds["EndMatch"])]
        for _ in range(150):
            if not ref.playing():
                break
            a, b = ref.turn(), sg.turn()
            for k in ("tiles", "scalars", "players", "tech", "moves", "previews"):
                self.assertTrue(np.array_equal(getattr(a, k), getattr(b, k)), k)
            self.assertTrue(np.array_equal(ref.other_turn().tiles, sg.other_turn().tiles))
            self.assertTrue(np.array_equal(np.asarray(ref.batch.progression())[0], sg.progression_row()))
            i = pe.random_move(a, rng)
            self.assertEqual(ref.play(i), sg.play(i))
            tick = eb.fetch()  # the neighbours move: slot 5 skips, every other playing slot takes a random row
            rows = np.full(16, -1, np.int64)
            for j in range(16):
                lo, hi = int(tick.moves_off[j]), int(tick.moves_off[j + 1])
                ok = np.flatnonzero(~np.isin(tick.moves[lo:hi, 0], never))  # not Resign / EndMatch
                if j != 5 and len(ok) and int(tick.status[j]) == 1:
                    rows[j] = int(other_rng.choice(ok))
            moved += int((rows >= 0).sum())
            applied = eb.step(rows)
            self.assertEqual(int(applied[5]), 0)
            self.assertTrue(np.all(applied[rows >= 0] == 1))
            self.assertEqual(ref.kills, sg.kills)
            self.assertEqual(ref.turns_ended, sg.turns_ended)
            self.assertEqual(ref._ids, sg._ids)
        self.assertEqual(ref.status, sg.status)
        self.assertGreater(moved, 1000)


if __name__ == "__main__":
    unittest.main()
