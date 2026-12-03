"""H1 tactical candidates (--tactical-all, TacticalSeat) never read hidden information: two true states that differ
only in an enemy unit's exact health within the same displayed ten (the view shows health in tens, rounded up) give
the same search plan and the same move.

Negative control: the real game's own attack previews are computed on the true state, so for the pair chosen here
their kill flag differs (a tactical rule run on the real turn would play differently); the worlds' previews must not.

Needs engine_fast with the PolyAI patch (Batch.export_state / import_state); skipped without.
"""

import json
import unittest

import numpy as np

from tools.tests.test_world_search import HAVE_PATCHED_ENGINE, _Snap, random_index

if HAVE_PATCHED_ENGINE:
    from pol_env.Tribes.py import polybots_env as pe
    from tools import search_polybots as sp

class _TacticalRandom:
    """TacticalSeat's rule (tactical_choice on attack_options of the turn it is given) over a random policy."""

    def __init__(self, rng, w):
        self.rng, self.w = rng, w

    def move(self, turn, turns_ended):
        forced, blocked = sp.tactical_choice(sp.attack_options(turn), self.w)
        if forced is not None:
            return forced
        for _ in range(20):
            i = random_index(turn, self.rng)
            if i not in blocked:
                return i
        return random_index(turn, self.rng)


class _StubTacticalSearch(sp.TurnSearchSeat if HAVE_PATCHED_ENGINE else object):
    def _candidate_seat(self, k):
        return _TacticalRandom(self.world_rng, self.tactical_all)

    def _fallback_seat(self):
        return _TacticalRandom(self.world_rng, self.tactical_all)  # stricter than the real one: still in the test

    def _score(self, fork):
        return float(self.world_rng.normal())


def _game_at(ef, state, seats, kills, turns_ended):
    batch = pe.make_batch(ef, 11)
    batch.import_state(0, state)
    g = pe.EngineGame(batch, ef, 0)
    g.seats, g.kills, g.turns_ended, g.decisions = list(seats), dict(kills), dict(turns_ended), 0
    return g


def _kill_flags(turn):
    return {(a["src"], a["dst"]): a["kills"] for a in sp.attack_options(turn)}


@unittest.skipUnless(HAVE_PATCHED_ENGINE, "needs engine_fast with Batch.import_state (tools/engine_patches)")
class TacticalFairness(unittest.TestCase):
    def _pair(self, ef):
        """A real game state at our decision and a twin where one attackable enemy unit's exact health differs
        within its displayed ten, chosen so the true previews' kill flag differs (the negative control)."""
        for seed in range(1, 40):
            game = sp.RecordingGame(pe.make_batch(ef, 11), ef)
            game.reset(seed, [10, 4])
            rng = np.random.default_rng(seed)
            while game.playing() and game.turns_ended[game.mover()] < 12:
                turn = game.turn()
                if game.mover() == 1 and sp.attack_options(turn):
                    state = json.loads(game.batch.export_state(game.slot))
                    size = int(turn.size)
                    base = _kill_flags(turn)
                    for (src, dst), _ in base.items():
                        x, y = dst % size, dst // size
                        for u in state["game"]["state"]["unit_graph"]["units"]:
                            if u["coordinates"] != {"x": x, "y": y} or u["health"] <= 0:
                                continue
                            h = int(u["health"])
                            top = 10 * ((h + 9) // 10)
                            for h2 in range(top - 9, top + 1):
                                if h2 == h or h2 <= 0:
                                    continue
                                twin = json.loads(json.dumps(state))
                                next(v for v in twin["game"]["state"]["unit_graph"]["units"]
                                     if v["id"] == u["id"])["health"] = h2
                                ga = _game_at(ef, json.dumps(state), game.seats, game.kills, game.turns_ended)
                                gb = _game_at(ef, json.dumps(twin), game.seats, game.kills, game.turns_ended)
                                ta, tb = ga.turn(), gb.turn()
                                if not np.array_equal(np.asarray(ta.tiles), np.asarray(tb.tiles)):
                                    continue  # the view must be the same (it is, within one displayed ten)
                                if _kill_flags(ta) != _kill_flags(tb):
                                    return ga, gb
                game.play(random_index(turn, rng))
        self.skipTest("no state found where hidden health flips a true preview's kill flag")

    def test_tactical_search_ignores_hidden_health(self):
        ef = pe.import_engine()
        ga, gb = self._pair(ef)
        # negative control: the real game's previews do see the hidden difference
        self.assertNotEqual(_kill_flags(ga.turn()), _kill_flags(gb.turn()))
        w = {x["name"]: x for x in sp.TACTICAL_NOMASK}["kill_only"]
        moves, queues = [], []
        for g in (ga, gb):
            orig = pe.CombatReward
            pe.CombatReward = lambda *a, **k: None
            try:
                seat = _StubTacticalSearch(_Snap(), None, None, {"win": 30.0, "loss": -10.0}, 20, ef, 11, None, 4,
                                           reply=False, max_turns=14, worlds=2, tactical_all="kill_only")
            finally:
                pe.CombatReward = orig
            self.assertEqual(seat.tactical_all, w)
            seat.lockstep = False
            seat.reset(7)
            moves.append(seat.move_game(g))
            queues.append(list(seat.queue))
        self.assertEqual(moves[0], moves[1], "the tactical search played differently on hidden health")
        self.assertEqual(queues[0], queues[1], "the tactical search planned differently on hidden health")


if __name__ == "__main__":
    unittest.main()
