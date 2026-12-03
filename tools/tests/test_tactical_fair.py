"""H1 tactical candidates (--tactical-all, TacticalSeat) read only what our view shows.

1. Health: the engine keeps unit health in tenths but every value is a multiple of 10 (damage and healing move in
   whole points), so the view's tens (`unit_health`, rounded up) are the exact health; the attack previews the rule
   reads (kill, attacker dies, damage) need both units visible, as the game's own hover readout.
2. Hidden units: two true states that differ only in a unit we cannot see (its health) give the same view, and the
   tactical search (worlds from our view, TacticalSeat's rule in every candidate) the same plan and move. Negative
   control: the two true states do differ (their exports are not equal).
Also: with --tactical-all the real game's unplanned moves use the plain argmax policy (`_fallback_seat`), so the rule
never runs on the real game's previews at all.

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
        return _TacticalRandom(self.world_rng, self.tactical_all)  # stricter than the real one: in the test too

    def _score(self, fork):
        return float(self.world_rng.normal())


def _units(state):
    return state["game"]["state"]["unit_graph"]["units"]


def _game_at(ef, state, game):
    """A game at `state` with `game`'s public bookkeeping (seats, kills, turns ended, reset settings)."""
    batch = pe.make_batch(ef, 11)
    batch.import_state(0, state)
    g = pe.EngineGame(batch, ef, 0)
    g.seats, g.kills, g.turns_ended, g.decisions = list(game.seats), dict(game.kills), dict(game.turns_ended), 0
    g.reset_args = game.reset_args
    return g


def _fighting_index(turn, rng):
    kinds = pe.move_kinds(turn)
    attacks = [i for i, k in enumerate(kinds) if k == "Attack"]
    return attacks[0] if attacks and rng.random() < 0.7 else random_index(turn, rng)


@unittest.skipUnless(HAVE_PATCHED_ENGINE, "needs engine_fast with Batch.import_state (tools/engine_patches)")
class TacticalFairness(unittest.TestCase):
    def test_health_is_whole_points(self):
        ef = pe.import_engine()
        seen = 0
        for seed in range(1, 9):
            game = sp.RecordingGame(pe.make_batch(ef, 11), ef)
            game.reset(seed, [10, 4])
            rng = np.random.default_rng(seed)
            while game.playing() and game.turns_ended[game.mover()] < 16:
                turn = game.turn()
                state = json.loads(game.batch.export_state(game.slot))
                hp, kind, owner = (sp._planes(turn, n) for n in ("unit_health", "unit_kind", "unit_owner"))
                size = int(turn.size)
                for u in _units(state):
                    if u["health"] <= 0:
                        continue
                    self.assertEqual(u["health"] % 10, 0, "health in tenths: the view's tens would hide it")
                    t = u["coordinates"]["y"] * size + u["coordinates"]["x"]
                    if int(kind[t]) > 0 and int(owner[t]) == u["owner"]:
                        self.assertEqual(int(hp[t]), u["health"] // 10)
                        seen += 1
                game.play(_fighting_index(turn, rng))
        self.assertGreater(seen, 100)

    def _hidden_twins(self, ef):
        for seed in range(1, 40):
            game = sp.RecordingGame(pe.make_batch(ef, 11), ef)
            game.reset(seed, [10, 4])
            rng = np.random.default_rng(seed)
            while game.playing() and game.turns_ended[game.mover()] < 12:
                turn = game.turn()
                if game.mover() == 1 and sp.attack_options(turn):
                    state = json.loads(game.batch.export_state(game.slot))
                    size = int(turn.size)
                    kind = sp._planes(turn, "unit_kind")
                    for u in _units(state):
                        t = u["coordinates"]["y"] * size + u["coordinates"]["x"]
                        if u["owner"] == 1 or u["health"] <= 10 or int(kind[t]) > 0:
                            continue  # a living enemy unit we cannot see
                        twin = json.loads(json.dumps(state))
                        next(v for v in _units(twin) if v["id"] == u["id"])["health"] = 10
                        ga = _game_at(ef, json.dumps(state), game)
                        gb = _game_at(ef, json.dumps(twin), game)
                        ta, tb = ga.turn(), gb.turn()
                        if all(np.array_equal(np.asarray(getattr(ta, f)), np.asarray(getattr(tb, f)))
                               for f in ("tiles", "scalars", "moves", "previews")):
                            return ga, gb, state, twin
                game.play(_fighting_index(turn, rng))
        self.skipTest("no state with an attack on offer and a hidden enemy unit")

    def test_tactical_search_ignores_hidden_units(self):
        ef = pe.import_engine()
        ga, gb, state, twin = self._hidden_twins(ef)
        self.assertNotEqual(state, twin, "negative control: the true states differ")
        moves, queues = [], []
        for g in (ga, gb):
            orig = pe.CombatReward
            pe.CombatReward = lambda *a, **k: None
            try:
                seat = _StubTacticalSearch(_Snap(), None, None, {"win": 30.0, "loss": -10.0}, 20, ef, 11, None, 4,
                                           reply=False, max_turns=14, worlds=2, tactical_all="kill_only")
            finally:
                pe.CombatReward = orig
            seat.lockstep = False
            seat.reset(7)
            moves.append(seat.move_game(g))
            queues.append(list(seat.queue))
        self.assertEqual(moves[0], moves[1], "the tactical search played differently on hidden information")
        self.assertEqual(queues[0], queues[1], "the tactical search planned differently on hidden information")

    def _tech_twins(self, ef):
        """A state at our decision and a twin where the enemy has every tech (defence bonuses on forest, mountain,
        water): the same view (tiles, scalars, players, legal moves) but different real-game attack previews."""
        for seed in range(1, 60):
            game = sp.RecordingGame(pe.make_batch(ef, 11), ef)
            game.reset(seed, [10, 4])
            rng = np.random.default_rng(seed)
            while game.playing() and game.turns_ended[game.mover()] < 14:
                turn = game.turn()
                if game.mover() == 1 and sp.attack_options(turn):
                    state = json.loads(game.batch.export_state(game.slot))
                    twin = json.loads(json.dumps(state))
                    for pl in twin["game"]["state"]["players"]:
                        if pl["action"]["id"] != 1:
                            pl["available_tech"] = sorted(set(pl["available_tech"]) | set(range(40)))
                    ga, gb = _game_at(ef, json.dumps(state), game), _game_at(ef, json.dumps(twin), game)
                    ta, tb = ga.turn(), gb.turn()
                    same = all(np.array_equal(np.asarray(getattr(ta, f)), np.asarray(getattr(tb, f)))
                               for f in ("tiles", "scalars", "players", "moves"))
                    if same and not np.array_equal(np.asarray(ta.previews), np.asarray(tb.previews)):
                        return ga, gb
                game.play(_fighting_index(turn, rng))
        self.skipTest("no state where a hidden enemy tech changes a preview")

    def test_tactical_search_ignores_enemy_techs(self):
        """Negative control: the real game's previews differ (the defence bonus reads the enemy's techs, which our
        view does not show); the tactical search, which reads previews only in worlds, plans the same."""
        ef = pe.import_engine()
        ga, gb = self._tech_twins(ef)
        self.assertFalse(np.array_equal(np.asarray(ga.turn().previews), np.asarray(gb.turn().previews)))
        moves, queues = [], []
        for g in (ga, gb):
            orig = pe.CombatReward
            pe.CombatReward = lambda *a, **k: None
            try:
                seat = _StubTacticalSearch(_Snap(), None, None, {"win": 30.0, "loss": -10.0}, 20, ef, 11, None, 4,
                                           reply=False, max_turns=14, worlds=2, tactical_all="kill_only")
            finally:
                pe.CombatReward = orig
            seat.lockstep = False
            seat.reset(7)
            moves.append(seat.move_game(g))
            queues.append(list(seat.queue))
        self.assertEqual(moves[0], moves[1], "the tactical search played differently on the enemy's techs")
        self.assertEqual(queues[0], queues[1], "the tactical search planned differently on the enemy's techs")

    def test_real_turn_fallback_sees_no_previews(self):
        """max_replans=-1: every move is an unplanned move played on the real game's turn, here by the tactical
        rule itself (stricter than the plain policy). OwnView hands out that turn with zero previews, so the
        enemy-tech twins play the same moves. Positive control: the real previews differ, and the rule on the true
        turn would read them (attack_options is not empty there)."""
        from tools.world_sampler import OwnView

        ef = pe.import_engine()
        ga, gb = self._tech_twins(ef)
        self.assertNotEqual(sp.attack_options(ga.turn()), sp.attack_options(gb.turn()), "positive control")
        self.assertEqual(sp.attack_options(OwnView(ga).turn()), [], "OwnView hides the real previews")
        played = []
        for g in (ga, gb):
            orig = pe.CombatReward
            pe.CombatReward = lambda *a, **k: None
            try:
                seat = _StubTacticalSearch(_Snap(), None, None, {"win": 30.0, "loss": -10.0}, 20, ef, 11, None, 4,
                                           reply=False, max_turns=14, worlds=2, tactical_all="kill_only",
                                           max_replans=-1)
            finally:
                pe.CombatReward = orig
            seat.lockstep = False
            seat.reset(7)
            moves, me = [], g.mover()
            while g.playing() and g.mover() == me and len(moves) < 40:
                i = seat.move_game(g)
                moves.append(i)
                if g.play(i) == "EndTurn":
                    break
            self.assertEqual(seat.counts["plans"], 0, "no plan: every move was a fallback")
            self.assertGreater(seat.counts.get("hidden_preview_reads", 0), 0)
            played.append(moves)
        self.assertEqual(played[0], played[1], "real-turn fallbacks played differently on the enemy's techs")

    def test_counter_candidates_refused_with_worlds(self):
        ef = pe.import_engine()
        orig = pe.CombatReward
        pe.CombatReward = lambda *a, **k: None
        try:
            with self.assertRaises(ValueError):
                sp.TurnSearchSeat(_Snap(), None, None, {"win": 30.0, "loss": -10.0}, 20, ef, 11, None, 4,
                                  reply=False, max_turns=14, worlds=2, counter_candidates=2)
        finally:
            pe.CombatReward = orig

    def test_fallback_is_the_plain_policy(self):
        seat = sp.TurnSearchSeat.__new__(sp.TurnSearchSeat)
        seat.tactical_all = {"name": "kill_only"}
        seat.encoder = type("E", (), {"copy": lambda self: self})()
        seat.snap, seat.temperature = _Snap(), 1.0
        self.assertIs(type(seat._fallback_seat()), pe.PolicySeat)


if __name__ == "__main__":
    unittest.main()
