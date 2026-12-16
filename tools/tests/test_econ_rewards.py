"""econ_rewards.py (CHANGELOG 167): mid-game Roads / Farming, capital connections, attack roads, farms, capital levels.
Synthetic engine views only (engine_fast's plane names): no engine, rule data or JVM."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pol_env.Tribes.py import combat_shaping as cs  # noqa: E402
from pol_env.Tribes.py import econ_rewards as er  # noqa: E402
from tools import arena_bot as ab  # noqa: E402

TILE_PLANES = ['explored', 'terrain', 'climate', 'resource', 'improvement', 'improvement_level', 'owner',
               'capital_of', 'ruling_city', 'road', 'route', 'effects', 'ruin_hint', 'unit_kind', 'unit_owner',
               'unit_health', 'unit_veteran', 'unit_effects', 'unit_passenger', 'unit_moved', 'unit_attacked',
               'unit_kills', 'unit_home', 'city_population', 'city_connected', 'city_progress', 'city_wall',
               'city_parks', 'city_super_units']
P = {n: i for i, n in enumerate(TILE_PLANES)}
FIELD, WATER, ME, THEM, SIZE = 3, 1, 1, 2, 11
CROPS = next(k for k, v in ab.RESOURCE_TO_OURS.items() if v == "CROPS")
FARM = next(k for k, v in ab.IMPROVEMENT_TO_BUILDING.items() if v == "FARM")


def t(x, y):
    return y * SIZE + x


def view(cities=(), roads=(), crops=(), farms=(), water=(), territory=(), connected=None, with_connected=True):
    """cities: (x, y, owner, level, pop, capital); territory: (x, y, owner, ruling city (x, y))."""
    planes = TILE_PLANES if with_connected else [n for n in TILE_PLANES if n != "city_connected"]
    idx = {n: i for i, n in enumerate(planes)}
    tiles = np.zeros((len(planes), SIZE * SIZE), np.int32)
    tiles[idx["explored"]] = 1
    tiles[idx["terrain"]] = FIELD
    tiles[idx["ruling_city"]] = -1
    for x, y in water:
        tiles[idx["terrain"], t(x, y)] = WATER
    for x, y, owner, (cx, cy) in territory:
        tiles[idx["owner"], t(x, y)], tiles[idx["ruling_city"], t(x, y)] = owner, t(cx, cy)
    for x, y, owner, level, pop, cap in cities:
        k = t(x, y)
        tiles[idx["improvement"], k], tiles[idx["owner"], k], tiles[idx["improvement_level"], k] = 1, owner, level
        tiles[idx["ruling_city"], k], tiles[idx["city_population"], k] = k, pop
        if cap:
            tiles[idx["capital_of"], k] = owner
    for x, y in roads:
        tiles[idx["road"], t(x, y)] = 1
    for x, y in crops:
        tiles[idx["resource"], t(x, y)] = CROPS
    for x, y in farms:
        tiles[idx["improvement"], t(x, y)] = FARM
    if with_connected:
        for x, y in (connected or ()):
            tiles[idx["city_connected"], t(x, y)] = 1
    return SimpleNamespace(size=SIZE, tiles=tiles, scalars=np.array([ME, 5, 20]),
                           names={"tile_planes": planes, "scalar_fields": ["viewer", "turn", "stars"]},
                           tech=np.array([-1] * 8))


def obs(techs=()):
    researched = [1 if name in techs else 0 for name in cs.TECH_ORDER]
    return {"tribes": {"0": {"technology": {"researched": researched}}}}


W = {"econ_tech_first": 3.0, "econ_tech_second": 2.0, "econ_tech_farm_first": 1.0, "econ_tech_missed": 0.25,
     "econ_connect": 2.0, "econ_connect_progress": 0.15, "econ_road_attack": 0.25, "econ_farm": 0.3,
     "econ_farm_level": 0.2, "econ_farm_levelup": 0.5, "econ_capital_level": 0.5,
     **{k: er.DEFAULTS[k] for k in er.PARAMETERS}}
RESEARCH = {"type": "RESEARCH_TECH"}
LEGAL = [{"type": "RESEARCH_TECH", "tech_type": "ROADS", "star_cost": 8},
         {"type": "RESEARCH_TECH", "tech_type": "FARMING", "star_cost": 8}, {"type": "END_TURN"}]
# capital at (2, 5), a second city at (7, 5): five tiles apart
TWO_CITIES = [(2, 5, ME, 3, 2, True), (7, 5, ME, 2, 1, False)]


def run(action, *, v=None, turn=6, stars=20, techs=(), econ=None, pre=None, start=None, state=None, w=W,
        turn_end=None):
    a = dict(action)
    return er.event_rewards(w, pre or {"cities": []}, a, a["type"], LEGAL, obs(techs), v, turn - 1, stars,
                            start, state, econ if econ is not None else {}, 0, turn_end=turn_end)


class TechTest(unittest.TestCase):
    def test_roads_first_when_rich_in_the_middle_game(self):
        econ = {}
        r = run({**RESEARCH, "tech_type": "ROADS", "star_cost": 8}, v=view(cities=TWO_CITIES), econ=econ)
        self.assertEqual(r["econ_tech"], 3.0)
        again = run({**RESEARCH, "tech_type": "ROADS", "star_cost": 8}, v=view(cities=TWO_CITIES), econ=econ)
        self.assertEqual(again["econ_tech"], 0.0)  # once per game
        second = run({**RESEARCH, "tech_type": "FARMING", "star_cost": 8}, v=view(cities=TWO_CITIES), econ=econ,
                     techs=("ROADS",))
        self.assertEqual(second["econ_tech"], 2.0)

    def test_needs_two_x_price_and_the_window(self):
        roads = {**RESEARCH, "tech_type": "ROADS", "star_cost": 8}
        self.assertEqual(run(roads, v=view(cities=TWO_CITIES), stars=15)["econ_tech"], 0.0)
        self.assertEqual(run(roads, v=view(cities=TWO_CITIES), turn=3)["econ_tech"], 0.0)
        self.assertEqual(run(roads, v=view(cities=TWO_CITIES), turn=15)["econ_tech"], 0.0)
        self.assertEqual(run(roads, v=view(cities=TWO_CITIES), turn=14)["econ_tech"], 3.0)

    def test_bonus_multiple_lets_any_purchase_in_the_window_pay(self):
        roads = {**RESEARCH, "tech_type": "ROADS", "star_cost": 8}
        w1 = {**W, "econ_tech_bonus_multiple": 1.0}
        self.assertEqual(run(roads, v=view(cities=TWO_CITIES), stars=8, w=w1)["econ_tech"], 3.0)
        self.assertEqual(run(roads, v=view(cities=TWO_CITIES), stars=8)["econ_tech"], 0.0)  # default 2x
        w3 = {**W, "econ_tech_missed_multiple": 1.5}
        self.assertEqual(run({"type": "END_TURN"}, v=view(cities=TWO_CITIES), stars=12, w=w3)["econ_tech_missed"], -0.25)
        self.assertEqual(run({"type": "END_TURN"}, v=view(cities=TWO_CITIES), stars=12)["econ_tech_missed"], 0.0)

    def test_farming_first_pays_full_only_in_the_farm_case(self):
        farming = {**RESEARCH, "tech_type": "FARMING", "star_cost": 8}
        self.assertEqual(run(farming, v=view(cities=TWO_CITIES))["econ_tech"], 1.0)  # no crops: not the farm case
        own = [(x, y, ME, (2, 5)) for x in range(0, 5) for y in range(3, 8)]
        near = view(cities=TWO_CITIES, crops=[(1, 4), (1, 6), (3, 4), (3, 6)], territory=own)
        self.assertFalse(er.farm_case(W, er.Board(near)))  # 4 crops but the city is only 4 tiles away
        far = [(2, 5, ME, 3, 2, True), (9, 5, ME, 2, 1, False)]
        farm_case = view(cities=far, crops=[(1, 4), (1, 6), (3, 4), (3, 6)], territory=own)
        self.assertTrue(er.farm_case(W, er.Board(farm_case)))  # 4 crops and a gap of 6
        self.assertEqual(run(farming, v=farm_case)["econ_tech"], 3.0)

    def test_missed_penalty_at_end_turn_for_the_due_tech(self):
        end = {"type": "END_TURN"}
        forced = run({"type": "MOVE"}, v=view(cities=TWO_CITIES), turn_end=True)  # the env ended the turn
        self.assertEqual(forced["econ_tech_missed"], -0.25)
        self.assertEqual(run({"type": "MOVE"}, v=view(cities=TWO_CITIES))["econ_tech_missed"], 0.0)
        self.assertEqual(run(end, v=view(cities=TWO_CITIES))["econ_tech_missed"], -0.25)
        self.assertEqual(run(end, v=view(cities=TWO_CITIES), stars=15)["econ_tech_missed"], 0.0)
        self.assertEqual(run(end, v=view(cities=TWO_CITIES), techs=("ROADS", "FARMING"))["econ_tech_missed"], 0.0)
        self.assertEqual(run(end, v=view(cities=TWO_CITIES), turn=2)["econ_tech_missed"], 0.0)


    def test_missed_falls_back_to_the_offered_tech(self):
        only_farming = [{"type": "RESEARCH_TECH", "tech_type": "FARMING", "star_cost": 8}, {"type": "END_TURN"}]
        a = {"type": "END_TURN"}
        r = er.event_rewards(W, {"cities": []}, a, "END_TURN", only_farming, obs(), view(cities=TWO_CITIES), 5, 20)
        self.assertEqual(r["econ_tech_missed"], -0.25)  # Roads is due but not offered: Farming counts
        r = er.event_rewards(W, {"cities": []}, a, "END_TURN", only_farming, obs(("FARMING",)),
                             view(cities=TWO_CITIES), 5, 20)
        self.assertEqual(r["econ_tech_missed"], 0.0)  # Roads due, not offered, Farming owned: nothing


class RoadTest(unittest.TestCase):
    def test_gap_and_connection_by_roads(self):
        b = er.Board(view(cities=TWO_CITIES, with_connected=False))
        self.assertEqual(b.gaps(), {(7, 5): 4})  # tiles 3..6 between the two cities
        self.assertEqual(b.connected(), {(2, 5)})
        b2 = er.Board(view(cities=TWO_CITIES, roads=[(3, 5), (4, 5), (5, 5), (6, 5)], with_connected=False))
        self.assertEqual(b2.gaps(), {(7, 5): 0})
        self.assertEqual(b2.connected(), {(2, 5), (7, 5)})

    def test_unexplored_tiles_block_the_gap(self):
        v = view(cities=TWO_CITIES, with_connected=False)
        idx = TILE_PLANES.index("explored")
        tiles = v.tiles
        for y in range(SIZE):  # a fogged column between the cities: no path through it
            tiles[idx, t(4, y)] = 0
        self.assertGreaterEqual(er.Board(v).gaps()[(7, 5)], 10 ** 6)

    def test_water_and_enemy_territory_block_the_gap(self):
        wall = [(4, y) for y in range(SIZE)]
        b = er.Board(view(cities=TWO_CITIES, water=wall, with_connected=False))
        self.assertGreaterEqual(b.gaps()[(7, 5)], 10 ** 6)  # unreachable over land

    def test_connect_and_progress_paid_on_the_road_itself(self):
        econ = {}
        road = lambda x: {"type": "BUILD_ROAD", "target_x": x, "target_y": 5}  # noqa: E731
        r = run(road(3), v=view(cities=TWO_CITIES), econ=econ)
        self.assertAlmostEqual(r["econ_connect_progress"], 0.15)
        self.assertEqual(r["econ_connect"], 0.0)
        last = run(road(6), v=view(cities=TWO_CITIES, roads=[(3, 5), (4, 5), (5, 5)]), econ=econ)
        self.assertEqual(last["econ_connect"], 2.0)  # the road that closes the gap pays, not the next action
        self.assertAlmostEqual(last["econ_connect_progress"], 0.15)
        after = run({"type": "END_TURN"}, v=view(cities=TWO_CITIES, roads=[(3, 5), (4, 5), (5, 5), (6, 5)],
                                                 connected=[(7, 5)]), econ=econ)
        self.assertEqual(after["econ_connect"], 0.0)  # once per city
        self.assertEqual(after["econ_connect_progress"], 0.0)

    def test_connected_another_way_paid_late_once_and_not_for_captures(self):
        econ = {}
        self.assertEqual(run({"type": "MOVE"}, v=view(cities=TWO_CITIES), econ=econ)["econ_connect"], 0.0)
        v1 = view(cities=TWO_CITIES, connected=[(7, 5)])
        self.assertEqual(run({"type": "MOVE"}, v=v1, econ=econ)["econ_connect"], 2.0)
        self.assertEqual(run({"type": "MOVE"}, v=v1, econ=econ)["econ_connect"], 0.0)
        captured = TWO_CITIES + [(9, 9, ME, 1, 0, False)]  # arrives already connected
        v2 = view(cities=captured, connected=[(7, 5), (9, 9)])
        self.assertEqual(run({"type": "MOVE"}, v=v2, econ=econ)["econ_connect"], 0.0)
        self.assertEqual(run({"type": "MOVE"}, v=v2, econ=econ)["econ_connect"], 0.0)  # nor one decision later

    def test_progress_ignores_moves_captures_and_reveals(self):
        econ = {}
        run({"type": "MOVE"}, v=view(cities=TWO_CITIES), econ=econ)
        r = run({"type": "MOVE"}, v=view(cities=TWO_CITIES, roads=[(3, 5), (4, 5)]), econ=econ)
        self.assertEqual(r["econ_connect_progress"], 0.0)

    def test_attack_road_doubles_when_it_also_connects_and_is_capped(self):
        enemy = {"cities": [{"x": 2, "y": 5, "tribe": 0}, {"x": 9, "y": 5, "tribe": 1}]}
        v = view(cities=TWO_CITIES)
        econ = {}
        on_path = run({"type": "BUILD_ROAD", "target_x": 6, "target_y": 5}, v=v, pre=enemy, econ=econ)
        self.assertEqual(on_path["econ_road_attack"], 0.5)  # frontline (6,5) nearer (9,5) and shortens the gap
        off_path = run({"type": "BUILD_ROAD", "target_x": 8, "target_y": 9}, v=v, pre=enemy, econ=econ)
        self.assertEqual(off_path["econ_road_attack"], 0.25)
        home = run({"type": "BUILD_ROAD", "target_x": 3, "target_y": 5}, v=v, pre=enemy, econ=econ)
        self.assertEqual(home["econ_road_attack"], 0.0)  # not frontline
        for _ in range(2):
            run({"type": "BUILD_ROAD", "target_x": 8, "target_y": 9}, v=v, pre=enemy, econ=econ)
        capped = run({"type": "BUILD_ROAD", "target_x": 8, "target_y": 9}, v=v, pre=enemy, econ=econ)
        self.assertEqual(capped["econ_road_attack"], 0.0)  # 4 paid already


    def test_attack_road_doubles_on_a_gap_above_the_cap(self):
        far = [(0, 5, ME, 3, 2, True), (10, 5, ME, 2, 1, False)]  # gap 9, above the cap of 8
        enemy = {"cities": [{"x": 0, "y": 5, "tribe": 0}, {"x": 10, "y": 5, "tribe": 0}, {"x": 5, "y": 9, "tribe": 1}]}
        r = run({"type": "BUILD_ROAD", "target_x": 5, "target_y": 5}, v=view(cities=far), pre=enemy)
        self.assertEqual(r["econ_road_attack"], 0.5)  # 9 -> 8 still shortens a gap
        self.assertEqual(r["econ_connect_progress"], 0.0)  # capped 8 -> 8: no progress paid


class FarmAndCapitalTest(unittest.TestCase):
    def test_farm_scales_with_city_level_and_level_up(self):
        own = [(3, 5, ME, (2, 5)), (6, 5, ME, (7, 5))]
        v = view(cities=TWO_CITIES, territory=own)
        cap = run({"type": "BUILD", "building_type": "FARM", "target_x": 3, "target_y": 5}, v=v)
        self.assertAlmostEqual(cap["econ_farm"], 0.3 + 0.2 * 3 + 0.5)  # level 3, pop 2 -> 4 >= need 4
        small = run({"type": "BUILD", "building_type": "FARM", "target_x": 6, "target_y": 5}, v=v)
        self.assertAlmostEqual(small["econ_farm"], 0.3 + 0.2 * 2 + 0.5)  # level 2, pop 1 -> 3 >= need 3
        other = run({"type": "BUILD", "building_type": "MINE", "target_x": 3, "target_y": 5}, v=v)
        self.assertEqual(other["econ_farm"], 0.0)

    def test_capital_levels_from_three_up(self):
        start = {"cities": [{"id": 1, "tribe": 0, "level": 2, "capital": True},
                            {"id": 2, "tribe": 0, "level": 2, "capital": False}]}
        end = {"cities": [{"id": 1, "tribe": 0, "level": 4, "capital": True},
                          {"id": 2, "tribe": 0, "level": 4, "capital": False}]}
        r = run({"type": "END_TURN"}, v=view(cities=TWO_CITIES), start=start, state=end)
        self.assertEqual(r["econ_capital_level"], 1.0)  # levels 3 and 4 of the capital only


class RegistrationTest(unittest.TestCase):
    def test_off_by_default_and_registered(self):
        from pol_env.Tribes.py.register_env import TribesGymWrapper as Wr
        w = Wr._load_combat_reward_weights({})
        self.assertFalse(er.active(w))
        self.assertEqual(er.event_rewards(w, {}, {"type": "END_TURN"}, "END_TURN", [], {}, None, 5, 20), {})
        for k in er.TERMS:
            self.assertIn(k, Wr.COMBAT_EVENT_TERMS)
        for k in er.PARAMETERS:
            self.assertIn(k, Wr.COMBAT_REWARD_PARAMETERS)
        with self.assertRaises(ValueError):
            Wr._load_combat_reward_weights({"POLYVISION_COMBAT_REWARD_ECON_TECH_MISSED": "-1"})


if __name__ == "__main__":
    unittest.main()
