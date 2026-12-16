"""The turn search on sampled worlds (tools/world_sampler.py, tools/search_polybots.py --worlds) never reads the
true hidden state, and its worlds agree with our own view.

Needs engine_fast with the PolyAI patch (Batch.export_state / import_state, tools/engine_patches/); skipped without.
"""

import math
import unittest

import numpy as np

try:
    import engine_fast  # noqa: F401

    HAVE_PATCHED_ENGINE = hasattr(engine_fast.Batch(games=1, size=11), "import_state")
except Exception:  # pragma: no cover
    HAVE_PATCHED_ENGINE = False

if HAVE_PATCHED_ENGINE:
    from pol_env.Tribes.py import polybots_env as pe
    from tools import search_polybots as sp
    from tools import world_sampler as ws

SKIPPED = ("Resign", "EndMatch", "PeaceTreaty", "BreakPeace")


def random_index(turn, rng):
    kinds = pe.move_kinds(turn)
    ok = [i for i, k in enumerate(kinds) if k not in SKIPPED] or [0]
    # end the turn now and then, so games reach later turns
    if "EndTurn" in kinds and rng.random() < 0.08:
        return kinds.index("EndTurn")
    return int(rng.choice(ok))


def play_until(game, rng, memories, stop):
    """Random moves (both seats) until stop(game) is true; the mover's memory sees every one of its views."""
    while game.playing() and not stop(game):
        turn, me = game.turn(), game.mover()
        memories[me].observe(turn)
        index = random_index(turn, rng)
        memories[me].played(turn, index)
        game.play(index)


@unittest.skipUnless(HAVE_PATCHED_ENGINE, "needs engine_fast with Batch.import_state (tools/engine_patches)")
class WorldSamplerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ef = pe.import_engine()
        cls.sampler = ws.WorldSampler(cls.ef, 11)

    def new_game(self, seed, tribes):
        g = sp.RecordingGame(pe.make_batch(self.ef, 11), self.ef)
        g.reset(seed, tribes)
        return g

    def test_own_view_refuses_the_hidden_state(self):
        g = self.new_game(3, [10, 4])
        v = ws.OwnView(g)
        for name in ("other_turn", "history", "batch", "reset_args", "slot", "_fork"):
            with self.assertRaises(ws.LeakError, msg=name):
                getattr(v, name)
        with self.assertRaises(ws.LeakError):
            v.turns_ended = {}
        self.assertNotIn("seed", v.settings)
        self.assertEqual(v.turn().tiles.tolist(), g.turn().tiles.tolist())

    def test_world_shows_our_view_and_plays_on(self):
        sim = pe.make_batch(self.ef, 11)
        checks = move_differences = 0
        for seed in range(1, 7):
            g = self.new_game(seed, [10, 4] if seed % 2 else [4, 10])
            rng = np.random.default_rng(seed)
            memories = {1: ws.ViewMemory(), 2: ws.ViewMemory()}
            for until in (2, 5, 9):
                play_until(g, rng, memories, lambda g: g.turns_ended[g.mover()] >= until)
                if not g.playing():
                    break
                me = g.mover()
                memories[me].observe(g.turn())
                world = self.sampler.sample(ws.OwnView(g), memories[me], rng)
                sim.import_state(0, world.checkpoint)
                f = pe.EngineGame(sim, self.ef, 0)
                self.assertTrue(f.playing(), f.reason())
                self.assertEqual(ws.view_differences(g.turn(), f.turn()), {}, f"seed {seed} turn {until}")
                real = {tuple(r) for r in np.asarray(g.turn().moves)[:, :5].tolist()}
                fake = {tuple(r) for r in np.asarray(f.turn().moves)[:, :5].tolist()}
                # only moves into the clouds may differ (they depend on the terrain there)
                kinds = {int(v): k for k, v in pe.engine_names(self.ef)["kinds"].items()}
                self.assertTrue(all(kinds[m[0]] in ("Move", "Attack") for m in real ^ fake), real ^ fake)
                move_differences += int(real != fake)
                checks += 1
                for _ in range(120):  # the world keeps playing, through the opponent's turn
                    if not f.playing():
                        break
                    f.play(random_index(f.turn(), rng))
                self.assertNotIn(f.status, (pe.STATUS_REFUSED, pe.STATUS_FAILED), f.reason())
        self.assertGreater(checks, 10)

    def test_watched_moves_place_units_where_they_stopped(self):
        """A unit we see walk into the clouds is remembered exactly where it stopped (ViewMemory.watch)."""
        hits = total = 0
        for seed in range(1, 41):
            g = self.new_game(seed, [10, 4])
            rng = np.random.default_rng(seed)
            memory = ws.ViewMemory()  # seat 1's memory
            kinds = {int(v): k for k, v in pe.engine_names(self.ef)["kinds"].items()}
            while g.playing() and g.turns_ended[g.mover()] < 12:
                turn = g.turn()
                index = random_index(turn, rng)
                if g.mover() == 1:
                    memory.observe(turn)
                    for u in memory.hidden:
                        if u.exact and u.turn == memory.turn:
                            p = ws.planes(g.other_turn())
                            total += 1
                            hits += int(int(p["unit_kind"][u.tile]) == u.kind and int(p["unit_owner"][u.tile]) == 2)
                        u.exact = False  # checked once
                else:
                    memory.watch(g.other_turn(), np.asarray(turn.moves)[index], kinds)
                g.play(index)
        self.assertGreater(total, 5)
        self.assertGreaterEqual(hits / total, 0.9, (hits, total))

    def test_belief_hook_keeps_our_view(self):
        """With a belief model (here a stub with flat probabilities) worlds still show exactly our view."""
        class Flat:
            calls = 0

            def predict(self, turn, memory):
                Flat.calls += 1
                n = int(turn.size) ** 2
                return {"unit": np.full(n, 0.1), "city": np.full(n, 0.05), "capital": np.full(n, 1.0 / n)}

        sampler = ws.WorldSampler(self.ef, 11, belief=Flat())
        sim = pe.make_batch(self.ef, 11)
        g = self.new_game(4, [10, 4])
        rng = np.random.default_rng(4)
        memories = {1: ws.ViewMemory(), 2: ws.ViewMemory()}
        play_until(g, rng, memories, lambda g: g.turns_ended[g.mover()] >= 4)
        me = g.mover()
        memories[me].observe(g.turn())
        for _ in range(3):
            world = sampler.sample(ws.OwnView(g), memories[me], rng)
            sim.import_state(0, world.checkpoint)
            f = pe.EngineGame(sim, self.ef, 0)
            self.assertTrue(f.playing(), f.reason())
            self.assertEqual(ws.view_differences(g.turn(), f.turn()), {})
        self.assertEqual(Flat.calls, 1, "one prediction per decision")

    def test_world_depends_only_on_our_view(self):
        """Two true states with the same view (the real game, and a sampled world of it) give the same world."""
        g = self.new_game(5, [10, 4])
        rng = np.random.default_rng(0)
        memories = {1: ws.ViewMemory(), 2: ws.ViewMemory()}
        play_until(g, rng, memories, lambda g: g.turns_ended[g.mover()] >= 6)
        self.assertTrue(g.playing())
        me = g.mover()
        memories[me].observe(g.turn())
        first = self.sampler.sample(ws.OwnView(g), memories[me], np.random.default_rng(42))
        other = sp.RecordingGame(pe.make_batch(self.ef, 11), self.ef)
        other.batch.import_state(0, first.checkpoint)
        other.reset_args = g.reset_args  # the public settings (OwnView.settings drops the seed)
        other.seats, other.turns_ended, other.kills = list(g.seats), dict(g.turns_ended), dict(g.kills)
        hidden_differs = not np.array_equal(np.asarray(g.other_turn().tiles), np.asarray(other.other_turn().tiles))
        self.assertTrue(hidden_differs, "the test needs a world whose hidden part differs from the truth")
        again = self.sampler.sample(ws.OwnView(other), memories[me], np.random.default_rng(42))
        self.assertEqual(first.checkpoint, again.checkpoint)


class _RandomSeat:
    def __init__(self, rng):
        self.rng = rng

    def move(self, turn, turns_ended):
        return random_index(turn, self.rng)

    def move_game(self, game):
        return random_index(game.turn(), self.rng)


class _Snap:
    deterministic = True

    def reseed(self, seed):
        pass


class _StubSearch(sp.TurnSearchSeat if HAVE_PATCHED_ENGINE else object):
    """The world search with a random policy, a random reply model and a random critic (the plumbing only)."""

    def _candidate_seat(self, k):
        return _RandomSeat(self.world_rng)

    def _reply_seat(self):
        return _RandomSeat(self.world_rng)

    def _score(self, fork):
        return float(self.world_rng.normal())


@unittest.skipUnless(HAVE_PATCHED_ENGINE, "needs engine_fast with Batch.import_state (tools/engine_patches)")
class WorldSearchTests(unittest.TestCase):
    def test_search_never_reads_the_true_game(self):
        ef = pe.import_engine()
        weights = {"win": 30.0, "loss": -10.0}
        seat = _StubSearch.__new__(_StubSearch)
        # TurnSearchSeat.__init__ without the reward host (the stub's score does not use it)
        orig = pe.CombatReward
        pe.CombatReward = lambda *a, **k: None
        try:
            sp.TurnSearchSeat.__init__(seat, _Snap(), None, None, weights, 20, ef, 11, None, 3, reply=True,
                                       max_turns=6, reply_model="champion", worlds=2)
        finally:
            pe.CombatReward = orig
        seat.lockstep = False  # the stub reply model is random, not the batched champion
        game = sp.RecordingGame(pe.make_batch(ef, 11), ef)

        def leak(*_a, **_k):
            raise AssertionError("the world search read the true state")

        seat._fork = leak
        game.other_turn = leak
        game.batch = _NoOtherViews(game.batch)
        opponent = np.random.default_rng(1)
        for g_seed, learner in ((2, 1), (4, 2)):
            game.reset(g_seed, [10, 4] if learner == 1 else [4, 10])
            seat.reset(g_seed)
            while game.playing() and game.turns_ended[game.mover()] < 6:
                if game.mover() == learner:
                    index = seat.move_game(game)
                else:
                    index = random_index(game.turn(), opponent)
                game.play(index)
        c = seat.counts
        self.assertGreater(c["plans"], 4)
        self.assertGreaterEqual(c["plans"], c["turns"])
        self.assertEqual(c["world_view_mismatch"], 0)
        self.assertEqual(c["world_refused"], 0)
        self.assertGreater(c["replied"], 0)
        self.assertTrue(math.isfinite(sum(c.values())))


@unittest.skipUnless(HAVE_PATCHED_ENGINE, "needs engine_fast with Batch.import_state (tools/engine_patches)")
class StructuredCandidateTests(unittest.TestCase):
    def test_research_and_spend_openings(self):
        ef = pe.import_engine()
        g = sp.RecordingGame(pe.make_batch(ef, 11), ef)
        g.reset(3, [10, 4])
        rng = np.random.default_rng(0)
        turn = g.turn()
        kinds = pe.move_kinds(turn)
        research = [i for i, k in enumerate(kinds) if k == "Research"]
        self.assertTrue(research)
        firsts = {sp.StructuredSeat(_RandomSeat(rng), "research", j).move(turn, 0) for j in range(len(research))}
        self.assertEqual(firsts, set(research) & firsts)
        self.assertGreater(len(firsts), 1, "different j open with different techs")
        seat = sp.StructuredSeat(_RandomSeat(rng), "spend", 0)
        first = seat.move(turn, 0)
        if "Train" in kinds:
            self.assertEqual(kinds[first], "Train")


@unittest.skipUnless(HAVE_PATCHED_ENGINE, "needs engine_fast with Batch.import_state (tools/engine_patches)")
class PhaseBudgetTests(unittest.TestCase):
    def test_parse_and_switch(self):
        self.assertEqual(sp.parse_phase_budget("0-7:64x8,8-12:32x4,13-:16x2"),
                         [(0, 7, 64, 8), (8, 12, 32, 4), (13, None, 16, 2)])
        ef = pe.import_engine()
        seat = _StubSearch.__new__(_StubSearch)
        orig = pe.CombatReward
        pe.CombatReward = lambda *a, **k: None
        try:
            sp.TurnSearchSeat.__init__(seat, _Snap(), None, None, {"win": 30.0, "loss": -10.0}, 20, ef, 11, None, 3,
                                       reply=True, max_turns=5, reply_model="champion", worlds=2,
                                       phase_budget=[(0, 1, 3, 2), (2, None, 2, 1)])
        finally:
            pe.CombatReward = orig
        seat.lockstep = False
        game = sp.RecordingGame(pe.make_batch(ef, 11), ef)
        game.reset(6, [10, 4])
        seat.reset(6)
        rng = np.random.default_rng(2)
        seen = set()
        while game.playing() and game.turns_ended[game.mover()] < 5:
            if game.mover() == 1:
                index = seat.move_game(game)
                seen.add((seat.k, seat.worlds))
            else:
                index = random_index(game.turn(), rng)
            game.play(index)
        self.assertEqual(seen, {(3, 2), (2, 1)})


class _NoOtherViews:
    """A batch whose other_views (the other seat's view: the hidden state) raises."""

    def __init__(self, batch):
        self._batch = batch

    def other_views(self, *a, **k):
        raise AssertionError("the world search read the other seat's view of the real game")

    def __getattr__(self, name):
        return getattr(self._batch, name)

    def __len__(self):
        return len(self._batch)


if __name__ == "__main__":
    unittest.main()
