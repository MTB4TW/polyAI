"""tools/coach_metrics.py (the plan's section-6 metrics) and the PolicySeat unit-safety filter (CHANGELOG 121).

Synthetic views only (engine_fast's plane names), so no engine, rule data or JVM is needed.
"""

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import arena_bot as ab  # noqa: E402
from tools import coach_metrics as cm  # noqa: E402
from tools import unit_safety as us  # noqa: E402
from pol_env.Tribes.py import polybots_env as pe  # noqa: E402

TILE_PLANES = ['explored', 'terrain', 'climate', 'resource', 'improvement', 'improvement_level', 'owner',
               'capital_of', 'ruling_city', 'road', 'route', 'effects', 'ruin_hint', 'unit_kind', 'unit_owner',
               'unit_health', 'unit_veteran', 'unit_effects', 'unit_passenger', 'unit_moved', 'unit_attacked',
               'unit_kills', 'unit_home', 'city_population', 'city_connected', 'city_progress', 'city_wall',
               'city_parks', 'city_super_units']
NAMES = {"tile_planes": TILE_PLANES, "scalar_fields": ["viewer", "turn", "stars"],
         "player_fields": ["seat", "tribe", "relation", "score"], "kinds": {"EndTurn": 0, "Move": 1, "Attack": 2}}
P = {n: i for i, n in enumerate(TILE_PLANES)}
FIELD, WARRIOR, RIDER, GIANT = 3, 2, 3, 12
ME, THEM, SIZE = 1, 2, 11


def view(units=(), cities=(), tech=(), monuments=(), moves=(), previews=()):
    """The viewer's (seat 1) view of an open explored field. units: (x, y, kind, owner[, hp]); cities: (x, y,
    owner, level); monuments: (x, y, owner, improvement)."""
    tiles = np.zeros((len(TILE_PLANES), SIZE * SIZE), np.int32)
    tiles[P["explored"]] = 1
    tiles[P["terrain"]] = FIELD
    tiles[P["ruling_city"]] = -1
    for u in units:
        x, y, kind, owner = u[:4]
        t = y * SIZE + x
        tiles[P["unit_kind"], t], tiles[P["unit_owner"], t] = kind, owner
        tiles[P["unit_health"], t] = u[4] if len(u) > 4 else 10
    for x, y, owner, level in cities:
        t = y * SIZE + x
        tiles[P["improvement"], t], tiles[P["owner"], t], tiles[P["improvement_level"], t] = 1, owner, level
        tiles[P["ruling_city"], t] = t
    for x, y, owner, imp in monuments:
        t = y * SIZE + x
        tiles[P["improvement"], t], tiles[P["owner"], t] = imp, owner
    tech = list(tech) + [-1] * (8 - len(tech))
    return SimpleNamespace(size=SIZE, tiles=tiles, scalars=np.array([ME, 3, 5]), names=NAMES,
                           players=np.array([[ME, 4, 0, 0], [THEM, 10, 0, 0]]), tech=np.array(tech),
                           moves=np.array(list(moves) or np.zeros((0, 3)), dtype=np.int64).reshape(-1, 3),
                           previews=np.array(list(previews) or np.zeros((0, 4)), dtype=np.int64).reshape(-1, 4))


def tile(x, y):
    return y * SIZE + x


def exposed(*rows):
    """A threat_fn stub: exposed_units rows (x, y, lethal, exempt, threatened)."""
    return lambda turn: [{"x": x, "y": y, "lethal": le, "exempt": ex, "threatened": th, "moved": True,
                          "damage": 10 if th else 0} for x, y, le, ex, th in rows]


class GameMetricsTest(unittest.TestCase):
    def test_loss_after_an_exposed_move(self):
        # (5, 5) arrives by a Move; (1, 1) was trained (no Move) and (8, 8) moved onto a threatened, survivable tile
        m = cm.GameMetrics(threat_fn=exposed((5, 5, True, False, True), (1, 1, True, False, True),
                                             (8, 8, False, False, True), (9, 1, True, True, True)))
        start = view(units=[(5, 3, RIDER, ME), (1, 1, WARRIOR, ME), (8, 7, WARRIOR, ME), (9, 1, WARRIOR, ME)],
                     moves=[(1, tile(5, 3), tile(5, 5)), (1, tile(8, 7), tile(8, 8))])
        m.observe(start, 0)
        m.on_move(start, 0, "Move")
        m.on_move(start, 1, "Move")
        end = view(units=[(5, 5, RIDER, ME), (1, 1, WARRIOR, ME), (8, 8, WARRIOR, ME), (9, 1, WARRIOR, ME)],
                   moves=[(0, -1, -1)])
        m.observe(end, 0)
        m.on_move(end, 0, "EndTurn")
        # our next turn: the rider at (5, 5) and the unit at (8, 8) are gone, the others still stand
        m.observe(view(units=[(1, 1, WARRIOR, ME), (9, 1, WARRIOR, ME)]), 1)
        r = m.finish("timeout")
        self.assertEqual(r["units_lost"], 2)
        self.assertEqual(r["units_lost_enemy_turn"], 2)
        self.assertEqual(r["threatened_moves"], 2)            # (5, 5) and (8, 8): units that made a Move
        self.assertEqual(r["lost_after_threatened_move"], 2)
        self.assertEqual(r["exposed_moves"], 1)               # only (5, 5) was lethal and not exempt
        self.assertEqual(r["lost_after_exposed_move"], 1)
        self.assertEqual(r["exposed_end_turn"], 2)            # (5, 5) and the trained unit at (1, 1)
        self.assertEqual(r["end_turns_measured"], 1)

    def test_attacker_dying_to_retaliation_counts(self):
        m = cm.GameMetrics(threat_fn=exposed())
        t = view(units=[(5, 5, WARRIOR, ME), (5, 6, WARRIOR, THEM)], moves=[(2, tile(5, 5), tile(5, 6)),
                                                                            (2, tile(5, 5), tile(5, 6))],
                 previews=[(0, 0, 0, ab.PREVIEW_ATTACKER_DIES), (0, 0, 0, ab.PREVIEW_KILLS)])
        m.observe(t, 0)
        m.on_move(t, 0, "Attack")
        m.on_move(t, 1, "Attack")  # a kill: our attacker lives
        r = m.finish("timeout")
        self.assertEqual((r["units_lost"], r["units_lost_enemy_turn"]), (1, 0))

    def test_economy_giants_and_monuments(self):
        m = cm.GameMetrics(threat_fn=exposed())
        org = next(k for k, v in ab.TECH_TO_OURS.items() if v == "ORGANIZATION")
        m.observe(view(cities=[(2, 2, ME, 1)]), 0)
        m.observe(view(cities=[(2, 2, ME, 1)], tech=[org]), 3)
        m.observe(view(cities=[(2, 2, ME, 2), (6, 6, ME, 1), (8, 8, THEM, 3)], tech=[org],
                       units=[(2, 2, GIANT, ME)]), 10)
        m.observe(view(cities=[(2, 2, ME, 2), (6, 6, ME, 1)], units=[(2, 2, GIANT, ME), (6, 6, GIANT, ME)],
                       monuments=[(3, 3, ME, 24), (4, 4, THEM, 25)]), 12)
        m.observe(view(cities=[(2, 2, ME, 3), (6, 6, ME, 2)], units=[(6, 6, GIANT, ME)]), 15)
        r = m.finish("win")
        self.assertEqual(r["organization_turn"], 3)
        self.assertEqual((r["cities_turn10"], r["cities_turn10_reached"]), (2, 1))  # the enemy's city not counted
        self.assertEqual((r["city_levels_turn15"], r["city_levels_turn15_reached"]), (5, 1))
        self.assertEqual((r["giants_gained"], r["giants_max"]), (2, 2))
        self.assertEqual(r["monuments"], 1)  # only the one on our territory

    def test_game_over_early(self):
        m = cm.GameMetrics(threat_fn=exposed())
        m.observe(view(cities=[(2, 2, ME, 2), (6, 6, ME, 1)]), 4)
        lost = m.finish("loss")
        self.assertEqual((lost["cities_turn10"], lost["city_levels_turn15"], lost["cities_turn10_reached"]), (0, 0, 0))
        self.assertIsNone(lost["organization_turn"])
        won = m.finish("win")
        self.assertEqual((won["cities_turn10"], won["city_levels_turn15"]), (2, 3))

    def test_real_threat_map(self):
        # two enemy warriors can each step next to (5, 5) and hit: lethal for a rider that walked there
        m = cm.GameMetrics()
        start = view(units=[(5, 2, RIDER, ME), (4, 7, WARRIOR, THEM), (6, 7, WARRIOR, THEM)],
                     moves=[(1, tile(5, 2), tile(5, 4)), (1, tile(5, 4), tile(5, 5))])
        m.observe(start, 0)
        m.on_move(start, 0, "Move")
        m.on_move(start, 1, "Move")  # followed through both moves
        end = view(units=[(5, 5, RIDER, ME), (4, 7, WARRIOR, THEM), (6, 7, WARRIOR, THEM)], moves=[(0, -1, -1)])
        m.on_move(end, 0, "EndTurn")
        m.observe(view(units=[(4, 7, WARRIOR, THEM), (5, 6, WARRIOR, THEM)]), 1)
        r = m.finish("timeout")
        self.assertEqual((r["exposed_moves"], r["lost_after_exposed_move"], r["exposed_end_turn"]), (1, 1, 1))


class SummaryTest(unittest.TestCase):
    def rows(self):
        base = dict.fromkeys(cm.FIELDS, 0)
        a = {**base, "units_lost": 4, "threatened_moves": 4, "lost_after_threatened_move": 2, "exposed_moves": 2,
             "lost_after_exposed_move": 2, "exposed_end_turn": 3, "end_turns_measured": 10, "organization_turn": 2,
             "cities_turn10": 3, "city_levels_turn15": 6, "giants_gained": 1}
        b = {**base, "units_lost": 2, "end_turns_measured": 5, "organization_turn": None, "cities_turn10": 1,
             "city_levels_turn15": 2}
        return a, b

    def test_summarize(self):
        a, b = self.rows()
        s = cm.summarize([a, b, {"opponent": "old row without the fields"}])
        self.assertEqual(s["coach_games"], 2)
        self.assertEqual(s["units_lost_per_game"], 3.0)
        self.assertEqual(s["lost_after_exposed_move_per_game"], 1.0)
        self.assertEqual(s["threatened_move_loss_rate"], 0.5)
        self.assertEqual(s["exposed_move_loss_rate"], 1.0)
        self.assertEqual(s["exposed_units_per_end_turn"], 3 / 15)
        self.assertEqual((s["organization_researched_rate"], s["organization_turn_mean"]), (0.5, 2.0))
        self.assertEqual((s["cities_turn10_mean"], s["city_levels_turn15_mean"]), (2.0, 4.0))
        self.assertEqual(s["giants_per_game"], 0.5)
        self.assertEqual(cm.summarize([]), {})

    def test_paired(self):
        a, b = self.rows()
        out = cm.paired([(a, b), (b, b)])
        self.assertEqual(out["units_lost"]["games"], 2)
        self.assertEqual(out["units_lost"]["difference"], 1.0)
        self.assertEqual(out["lost_after_exposed_move"]["difference"], 1.0)
        self.assertNotIn("organization_turn", out)

    def test_evaluator_summary_and_pairing_carry_the_metrics(self):
        from tools import evaluate_polybots as ev

        a, b = self.rows()
        key = {"opponent": "rush", "seed": 1, "seat": 1, "map": 1, "map_seed": 1}
        rows = [{**key, **a, "win": 1, "loss": 0, "timeout": 0, "stopped": 0, "decisions": 9, "learner_turns": 9}]
        base = [{**key, **b, "win": 0, "loss": 1, "timeout": 0, "stopped": 0, "decisions": 9, "learner_turns": 9}]
        self.assertEqual(ev.summarize(rows)["rush"]["units_lost_per_game"], 4.0)
        p = ev.paired(rows, base)["rush"]
        self.assertEqual(p["difference"], 1.0)
        self.assertEqual(p["metrics"]["units_lost"]["difference"], 2.0)


def move(sx, sy, dx, dy):
    return {"type": "MOVE", "unit_id": 1, "src_x": sx, "src_y": sy, "dst_x": dx, "dst_y": dy}


class UnitSafetyFilterTest(unittest.TestCase):
    # a rider at (5, 1); two enemy warriors at (4, 6) and (6, 6) can kill it on (5, 5), not on (5, 3)
    UNITS = [(5, 1, RIDER, ME), (4, 6, WARRIOR, THEM), (6, 6, WARRIOR, THEM)]
    LEGAL = [move(5, 1, 5, 5), move(5, 1, 5, 3), {"type": "END_TURN"}]

    def seat(self, level, prefer):
        calls = []

        def act(vec, ids, valid, feats):
            calls.append(np.asarray(valid).copy())
            gids = [int(g) for g, v in zip(ids, valid) if v]
            return next(g for g in prefer if g in gids)

        return pe.PolicySeat(encoder=None, act=act, unit_safety=level), calls

    def encoded(self, n):
        ids = np.arange(1, n + 1) * 10  # global ids 10, 20, 30 for raw rows 0, 1, 2
        return pe.Encoded(np.zeros(4, np.float32), ids, np.ones(n, bool), np.zeros((n, 2), np.float32),
                          {int(g): i for i, g in enumerate(ids)}, set())

    def test_veto_falls_back_to_the_best_safe_move(self):
        t = view(units=self.UNITS)
        tr = SimpleNamespace(legal=self.LEGAL, arena_index=[0, 1, 2])
        seat, calls = self.seat(1, prefer=[10, 20, 30])
        enc = self.encoded(3)
        gid, raw = seat._safe_choice(t, tr, enc, 10, 0)
        self.assertEqual((gid, raw), (20, 1))
        self.assertEqual(calls[0].tolist(), [False, True, True])
        self.assertTrue(enc.valid.all())  # the (possibly shared) Encoded is not changed
        self.assertEqual(seat.safety_counts["unit_safety_vetoes"], 1)
        # a safe choice is played as it is, with no second call
        seat, calls = self.seat(1, prefer=[20])
        self.assertEqual(seat._safe_choice(t, tr, enc, 20, 1), (20, 1))
        self.assertEqual((calls, seat.safety_counts["unit_safety_vetoes"]), ([], 0))

    def test_strict_also_moves_a_unit_already_in_reach_to_safety(self):
        doomed = [(5, 5, RIDER, ME), (4, 6, WARRIOR, THEM), (6, 6, WARRIOR, THEM)]
        legal = [move(5, 5, 5, 6), move(5, 5, 5, 3), {"type": "END_TURN"}]
        t = view(units=doomed)
        self.assertFalse(us.unsafe_moves(t, legal).any())  # basic: no worse than staying
        self.assertEqual(pe.unsafe_moves_strict(t, legal).tolist(), [True, False, False])
        # with no safe destination open, strict does not restrict the unit either
        self.assertFalse(pe.unsafe_moves_strict(t, [move(5, 5, 5, 6), {"type": "END_TURN"}]).any())
        # strict includes the basic rule
        self.assertEqual(pe.unsafe_moves_strict(view(units=self.UNITS), self.LEGAL).tolist(), [True, False, False])

    def test_levels_and_default_off(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(pe.UNIT_SAFETY_ENV_VAR, None)
            self.assertEqual(pe.PolicySeat(None, None).unit_safety, 0)
            os.environ[pe.UNIT_SAFETY_ENV_VAR] = "strict"
            self.assertEqual(pe.PolicySeat(None, None).unit_safety, 2)
            self.assertEqual(pe.PolicySeat(None, None, unit_safety=False).unit_safety, 0)  # explicit wins
            os.environ[pe.UNIT_SAFETY_ENV_VAR] = "maybe"
            with self.assertRaises(ValueError):
                pe.unit_safety_enabled()
        self.assertEqual([pe.unit_safety_level(v) for v in ("0", "1", "basic", "2", True, 0)], [0, 1, 1, 2, 1, 0])


if __name__ == "__main__":
    unittest.main()
