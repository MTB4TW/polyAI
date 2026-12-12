"""pol_env/Tribes/py/polybots_metrics.py: per-game polybots metrics for W&B (POLYVISION_POLYBOTS_METRICS).

Synthetic turns and the scripted fake engine (tools/tests/polybots_fakes.py): no engine build, no JVM.

    .venv/bin/python -m pytest pol_env/Tribes/py/tests/test_polybots_metrics.py
"""

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pol_env.Tribes.py import polybots_env as pe  # noqa: E402
from pol_env.Tribes.py import polybots_metrics as pm  # noqa: E402
from tools.tests.polybots_fakes import KINDS, FakeBatch, FakeEncoder, FakeEngine, tile  # noqa: E402

N = 11
NAMES = {"tile_planes": FakeEngine.TILE_PLANES, "scalar_fields": FakeEngine.SCALAR_FIELDS,
         "player_fields": FakeEngine.PLAYER_FIELDS, "move_fields": FakeEngine.MOVE_FIELDS,
         "preview_fields": FakeEngine.PREVIEW_FIELDS, "kinds": KINDS}


def make_turn(viewer, stars, units=(), cities=(), moves=(), previews=None, explored=1):
    """units: (x, y, owner, kind, health); cities: (x, y, owner, level); moves: rows of MOVE_FIELDS."""
    grids = {name: np.zeros((N, N), dtype=np.int16) for name in FakeEngine.TILE_PLANES}  # [y][x]
    grids["explored"][:] = explored
    grids["ruling_city"][:] = -1
    for x, y, owner, kind, health in units:
        grids["unit_kind"][y, x], grids["unit_owner"][y, x], grids["unit_health"][y, x] = kind, owner, health
    for x, y, owner, level in cities:
        grids["improvement"][y, x], grids["owner"][y, x], grids["improvement_level"][y, x] = 1, owner, level
    moves = np.asarray(list(moves) or [[KINDS["EndTurn"], -1, -1, -1, -1, -1]], dtype=np.int32)
    if previews is None:
        previews = np.zeros((len(moves), 4), dtype=np.int16)
    return SimpleNamespace(size=N, names=NAMES, tiles=np.stack([grids[n].reshape(-1) for n in FakeEngine.TILE_PLANES]),
                           scalars=np.array([viewer, 0, stars], dtype=np.int32), moves=moves,
                           previews=np.asarray(previews, dtype=np.int16))


def move(kind, src=-1, dst=-1, option=-1, price=-1):
    return [KINDS[kind], src, dst, option, -1, price]


class GameMetricsTest(unittest.TestCase):
    def setUp(self):
        self.m = pm.GameMetrics()
        self.m.start(1)

    def test_spending_training_and_economy(self):
        t = make_turn(1, 9, cities=[(2, 2, 1, 3), (4, 4, 1, 1)], units=[(3, 3, 1, 12, 40)], moves=[
            move("Train", tile(2, 2), -1, 3, 3), move("Research", option=1, price=5), move("Build", -1, tile(1, 1), 3, 2),
            move("Build", -1, tile(1, 2), 23, 0), move("CityReward", tile(2, 2), -1, 4), move("CityReward", option=6),
            move("Train", tile(2, 2), -1, 12, 20), move("EndTurn")])
        for i in range(len(t.moves)):
            self.m.before_move(t, i)
        out = self.m.finish({"combat_outcome": "win", "turn_count": 7})
        g = lambda k: out.get("pbm/" + k, 0.0)  # noqa: E731
        self.assertEqual(g("stars_spent"), 30)
        self.assertEqual((g("stars_spent/unit"), g("stars_spent/tech"), g("stars_spent/road")), (23, 5, 2))
        self.assertEqual((g("trained/rider"), g("trained/giant"), g("units_trained")), (1, 1, 2))
        self.assertEqual((g("giants_trained"), g("giants_gained"), g("giants_max_alive")), (1, 2, 1))
        self.assertEqual((g("techs"), g("roads"), g("monuments"), g("level_ups")), (1, 1, 1, 2))
        self.assertEqual((g("explorers"), g("explorers_late"), g("city_reward/explorer")), (1, 1, 1))
        self.assertEqual((g("city_level_max"), g("cities_max"), g("city_levels_sum_end")), (3, 2, 4))
        self.assertEqual((g("stars_start_mean"), g("stars_end_max"), g("explored_end")), (9, 9, 1.0))
        self.assertEqual((g("win"), g("loss"), g("turns"), g("failed")), (1, 0, 7, 0))

    def test_explorer_before_the_map_is_revealed_is_not_late(self):
        t = make_turn(1, 0, moves=[move("CityReward", option=4)], explored=0)
        self.m.before_move(t, 0)
        out = self.m.finish({})
        self.assertEqual((out["pbm/explorers"], out.get("pbm/explorers_late", 0.0)), (1, 0))

    def test_attacks_both_ways(self):
        # we (seat 1) attack: our rider at (3, 3) hits their warrior at (4, 3) for 4, takes 2 back
        ours = make_turn(1, 0, units=[(3, 3, 1, 3, 10), (4, 3, 2, 2, 10)],
                         moves=[move("Attack", tile(3, 3), tile(4, 3))], previews=[[1, 4, 2, 4]])
        self.m.before_move(ours, 0)
        # they attack: their warrior kills our rider (6 health left)
        theirs = make_turn(2, 0, units=[(3, 3, 1, 3, 6), (4, 3, 2, 2, 8)],
                           moves=[move("Attack", tile(4, 3), tile(3, 3))], previews=[[1, -1, -1, 1]])
        self.m.before_move(theirs, 0)
        out = self.m.finish({"combat_outcome": "loss"})
        g = lambda k: out.get("pbm/" + k, 0.0)  # noqa: E731
        self.assertEqual((g("attack/rider_vs_warrior_n"), g("attack/rider_vs_warrior_dmg")), (1, 4))
        self.assertEqual((g("attacked_by/warrior_vs_rider_n"), g("attacked_by/warrior_vs_rider_dmg")), (1, 6))
        self.assertEqual((g("dmg_dealt/rider"), g("dmg_taken/rider"), g("losses/rider")), (4, 8, 1))
        self.assertEqual((g("attacks"), g("kills"), g("losses"), g("dmg_dealt"), g("dmg_taken")), (1, 0, 1, 4, 8))
        self.assertEqual((g("opp_attacks"), g("opp_kills"), g("opp_dmg_dealt"), g("opp_dmg_taken")), (1, 1, 8, 4))
        self.assertFalse(any(k.startswith("pbm/opp_") and "/" in k[len("pbm/"):] for k in out))  # opponent: totals

    def test_mind_bender_converts_without_damage(self):
        t = make_turn(1, 0, units=[(3, 3, 1, 10, 10), (4, 3, 2, 2, 10)],
                      moves=[move("Attack", tile(3, 3), tile(4, 3))], previews=[[1, 0, 0, 0]])
        self.m.before_move(t, 0)
        out = self.m.finish({})
        self.assertEqual((out["pbm/converts"], out["pbm/attack/mind_bender_vs_warrior_n"]), (1, 1))
        self.assertNotIn("pbm/dmg_dealt", out)

    def test_economy_by_game_stage(self):
        # 7 learner turns, income 3 a turn, 1 star spent on turns 6 and 7: held at END_TURN 5, 8, 11, 14, 17, 19, 21
        stars = 2
        for k in range(1, 8):
            stars += 3  # income
            spend = 1 if k >= 6 else 0
            first = move("Research", option=1, price=spend) if spend else move("Move", 0, 1)
            self.m.before_move(make_turn(1, stars, moves=[first]), 0)
            stars -= spend
            self.m.before_move(make_turn(1, stars), 0)  # END_TURN
            self.m.before_move(make_turn(2, 0), 0)  # the opponent ends its turn
        out = self.m.finish({"combat_outcome": "timeout", "turn_count": 7}, truncation="turn_limit")
        g = lambda k: out.get("pbm/" + k)  # noqa: E731
        self.assertEqual(g("stage/stars_end_t01_05"), 11.0)  # mean of 5, 8, 11, 14, 17
        self.assertEqual(g("stage/stars_end_t06_10"), 20.0)  # mean of 19, 21
        self.assertEqual((g("stage/spent_t01_05"), g("stage/spent_t06_10")), (0.0, 1.0))
        self.assertAlmostEqual(g("stage/spend_share_t06_10"), (1 / 20 + 1 / 22) / 2)
        self.assertEqual(g("stage/income_t06_10"), 3.0)
        self.assertEqual(g("stage/income_t01_05"), 3.0)  # from turn 2
        self.assertEqual((g("reached_t01_05"), g("reached_t06_10"), g("reached_t11_15")), (1.0, 1.0, None))
        self.assertIsNone(g("stage/stars_end_t11_15"))  # not reached: missing, not 0
        self.assertEqual((g("opp_turns"), g("trunc/turn_limit")), (7.0, 1.0))
        self.assertFalse(any(k.startswith("pbm/opp_stage") for k in out))  # stages: the learner only

    def test_failed_game_reports_only_the_flag(self):
        self.m.failed = True
        self.assertEqual(self.m.finish({}), {"pbm/failed": 1.0})


class IntervalMeansTest(unittest.TestCase):
    def test_means_count_a_missing_field_as_zero(self):
        acc = pm.IntervalMeans()
        self.assertEqual(acc.flush(), {})
        self.assertTrue(acc.add({"pbm/failed": 0.0, "pbm/attack/a_vs_b_n": 4.0, "combat_outcome": "win"}))
        self.assertTrue(acc.add({"pbm/failed": np.float64(0.0)}))
        self.assertFalse(acc.add({"combat_outcome": "win"}))  # no metrics in that game
        self.assertFalse(acc.add(None))
        out = acc.flush()
        self.assertEqual(out, {"metrics/failed": 0.0, "metrics/attack/a_vs_b_n": 2.0, "metrics/games": 2.0})
        self.assertEqual(acc.flush(), {})

    def test_sparse_keys_stay_logged_and_failed_games_do_not_dilute(self):
        acc = pm.IntervalMeans()
        acc.add({"pbm/failed": 0.0, "pbm/attack/a_vs_b_n": 4.0})
        acc.flush()
        acc.add({"pbm/failed": 0.0, "pbm/turns": 10.0})
        acc.add({"pbm/failed": 1.0})
        out = acc.flush()
        self.assertEqual(out, {"metrics/failed": 0.5, "metrics/attack/a_vs_b_n": 0.0, "metrics/turns": 10.0,
                               "metrics/turns_max": 10.0, "metrics/games": 2.0})

    def test_stage_keys_average_over_the_games_that_reached_the_stage(self):
        acc = pm.IntervalMeans()
        acc.add({"pbm/failed": 0.0, "pbm/turns": 25.0, "pbm/opp_turns": 25.0, "pbm/reached_t21_30": 1.0,
                 "pbm/stage/stars_end_t21_30": 12.0, "pbm/stage/stars_end_t01_05": 2.0})
        acc.add({"pbm/failed": 0.0, "pbm/turns": 8.0, "pbm/opp_turns": 9.0, "pbm/stage/stars_end_t01_05": 4.0})
        out = acc.flush()
        self.assertEqual(out["metrics/stage/stars_end_t21_30"], 12.0)  # only the long game, not (12 + 0) / 2
        self.assertEqual(out["metrics/stage/stars_end_t01_05"], 3.0)
        self.assertEqual(out["metrics/reached_t21_30"], 0.5)  # the share of games that got there
        self.assertEqual((out["metrics/turns"], out["metrics/turns_max"], out["metrics/opp_turns_max"]),
                         (16.5, 25.0, 25.0))
        acc.add({"pbm/failed": 0.0, "pbm/turns": 5.0, "pbm/stage/stars_end_t01_05": 1.0})
        out = acc.flush()
        self.assertNotIn("metrics/stage/stars_end_t21_30", out)  # no game reached it: left out, not 0
        self.assertEqual((out["metrics/reached_t21_30"], out["metrics/turns_max"]), (0.0, 5.0))


def make_env():
    config = pe.PolybotsConfig(max_turns=5, swap_prob=0.0)
    return pe.PolybotsCombatEnv(engine=FakeEngine, batch=FakeBatch(), encoder=FakeEncoder(), config=config,
                                reward_weights=pe.load_combat_reward_weights({}))


def play_out(env, prefer=("SPAWN", "MOVE", "END_TURN")):
    _, info = env.reset(seed=3)
    for _ in range(200):
        legal = {a["type"]: gid for raw, a in enumerate(env._tr.legal)
                 for gid, r in env._enc.id_to_raw.items() if r == raw}
        gid = next(legal[k] for k in prefer if k in legal)
        _, _, term, trunc, info = env.step(gid)
        if term or trunc:
            return info
    raise AssertionError("the game did not end")


class EnvHookTest(unittest.TestCase):
    def test_off_by_default_changes_nothing(self):
        with mock.patch.dict(os.environ, {pm.ENV_VAR: ""}):
            env = make_env()
        self.assertIsNone(env.metrics)
        self.assertNotIn("step", env.__dict__)
        self.assertNotIn("play", env.game.__dict__)
        info = play_out(env)
        self.assertFalse(any(k.startswith("pbm/") for k in info))

    def test_on_fills_the_last_step_info_and_matches_off(self):
        rows = {}
        for flag in ("0", "1"):
            with mock.patch.dict(os.environ, {pm.ENV_VAR: flag}):
                env = make_env()
            info = play_out(env)
            rows[flag] = (info, list(env.game.batch.played))
        on, off = rows["1"][0], rows["0"][0]
        self.assertEqual(rows["1"][1], rows["0"][1])  # the same game
        self.assertEqual({k: v for k, v in on.items() if not k.startswith("pbm/")}.keys(), off.keys())
        self.assertEqual(on["pbm/failed"], 0.0)
        self.assertEqual(on["pbm/turns"], off["turn_count"])
        self.assertGreaterEqual(on["pbm/trained/warrior"], 1)
        self.assertEqual(on["pbm/stars_spent/unit"], 2 * on["pbm/trained/warrior"])
        self.assertGreater(on["pbm/stars_end_mean"], 0)
        self.assertIn("pbm/opp_units_trained", on)

    def test_a_metrics_error_never_stops_the_game(self):
        with mock.patch.dict(os.environ, {pm.ENV_VAR: "1"}):
            env = make_env()
        with mock.patch.object(pm.GameMetrics, "before_move", side_effect=ValueError("boom")):
            info = play_out(env)
        self.assertEqual(info["pbm/failed"], 1.0)
        self.assertNotIn("pbm/turns", info)
        info = play_out(env)  # the next game counts again
        self.assertEqual(info["pbm/failed"], 0.0)


if __name__ == "__main__":
    unittest.main()
