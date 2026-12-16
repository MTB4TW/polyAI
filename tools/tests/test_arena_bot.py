"""tools/arena_bot.py: arena turns translated to our combat observation and legal actions, on hand-built turns.

Nothing connects to the arena. The JVM checks (encoding through the wrapper's own code) are opt-in:
POLYVISION_RUN_JAVA_TESTS=1 python -m unittest tools.tests.test_arena_bot
"""

import contextlib
import io
import json
import os
import tempfile
import unittest
import unittest.mock
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tools import arena_bot as ab

ROOT = Path(__file__).resolve().parents[2]

# The names the arena's welcome message carries (polybots-engine view.rs, batch/src/lib.rs, batch/src/outputs.rs).
TILE_PLANES = ["explored", "terrain", "climate", "resource", "improvement", "improvement_level", "owner",
               "capital_of", "ruling_city", "road", "route", "effects", "ruin_hint", "unit_kind", "unit_owner",
               "unit_health", "unit_veteran", "unit_effects", "unit_passenger", "unit_moved", "unit_attacked",
               "unit_kills", "unit_home", "city_population", "city_connected", "city_progress", "city_wall",
               "city_parks", "city_super_units"]
KINDS = {"Build": 1, "Attack": 2, "Recover": 3, "HealOthers": 4, "Train": 5, "Move": 6, "Capture": 7,
         "Research": 8, "Destroy": 9, "Disband": 10, "CityReward": 11, "Promote": 13, "ExamineRuins": 14,
         "EndTurn": 15, "Upgrade": 16, "EndMatch": 22, "Decompose": 26, "PeaceTreaty": 27,
         "PeaceRequestResponse": 28, "BreakPeace": 29, "EstablishEmbassy": 30, "Resign": 35, "Disembark": 36,
         "FreezeArea": 17, "BreakIce": 18, "Explode": 24, "Boost": 25, "Swarm": 38, "ClearTileEffect": 39,
         "ClearForest": 102, "GrowForest": 103}  # the last two: kevinz engine shim kinds (tools/kevinz_bot/engine.py)
NAMES = {"type": "welcome", "protocol": 2, "tile_planes": TILE_PLANES, "scalar_fields": ["viewer", "turn", "stars"],
         "player_fields": ["seat", "tribe", "relation", "score"],
         "move_fields": ["kind", "source", "target", "option", "opponent", "price"],
         "preview_fields": ["present", "damage_dealt", "damage_taken", "flags"], "kinds": KINDS,
         "outputs": ["previews", "defence", "income", "max_health"]}
ME, THEM, N = 1, 2, 11


def tile(x, y):
    return y * N + x


class Board:
    """An 11x11 view for seat 1, everything explored except the columns x >= 8."""

    def __init__(self):
        self.planes = {name: np.full((N, N), -1, dtype=np.int16) for name in TILE_PLANES}  # [y][x]
        for name in ("explored", "improvement", "improvement_level", "owner", "capital_of", "road", "unit_kind",
                     "unit_owner", "resource"):
            self.planes[name][:, :8] = 0
        self.planes["explored"][:, :8] = 1
        self.planes["terrain"][:, :8] = 3  # field

    def set(self, name, x, y, value):
        self.planes[name][y, x] = value

    def city(self, x, y, owner, level, capital):
        self.set("improvement", x, y, ab.IMPROVEMENT_CITY)
        self.set("improvement_level", x, y, level)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if 0 <= x + dx < 8 and 0 <= y + dy < N:
                    self.set("owner", x + dx, y + dy, owner)
                    self.set("ruling_city", x + dx, y + dy, tile(x, y))
        if capital:
            self.set("capital_of", x, y, owner)
        if owner == ME:
            self.set("city_population", x, y, 1)
            self.set("city_wall", x, y, 0)

    def unit(self, x, y, kind, owner, health=10, home=-1, moved=0):
        for name, value in (("unit_kind", kind), ("unit_owner", owner), ("unit_health", health), ("unit_veteran", 0),
                            ("unit_kills", 0)):
            self.set(name, x, y, value)
        if owner == ME:
            self.set("unit_home", x, y, home)
            self.set("unit_moved", x, y, moved)
            self.set("unit_attacked", x, y, 0)

    def tiles(self):
        return np.stack([self.planes[name].reshape(-1) for name in TILE_PLANES])


def move(kind, source=-1, target=-1, option=-1, price=-1):
    return [KINDS[kind], source, target, option, -1, price]


def scenario():
    b = Board()
    b.set("terrain", 5, 5, 4)    # mountain
    b.set("terrain", 1, 1, 5)    # forest
    b.set("terrain", 0, 10, 1)   # water
    b.city(2, 2, ME, 2, True)     # our capital
    b.city(6, 6, THEM, 1, True)   # their capital
    b.set("improvement", 4, 1, ab.IMPROVEMENT_CITY)  # a village nobody owns
    b.set("improvement", 3, 3, ab.IMPROVEMENT_CITY)  # a village inside our borders (owned tile, ruled by 2,2)
    b.set("improvement", 0, 5, ab.IMPROVEMENT_RUIN)
    b.set("resource", 1, 2, 6)    # fruit, in our territory
    b.set("resource", 1, 3, 2)    # crop, in our territory
    b.set("improvement", 3, 2, 12)  # our lumber hut
    b.unit(2, 3, 2, ME, home=tile(2, 2))            # our warrior
    b.unit(4, 1, 3, ME, home=tile(2, 2), moved=1)   # our rider, on the village
    b.unit(3, 4, 2, THEM, health=8)                 # their warrior
    b.unit(7, 7, 99, THEM)                          # a unit kind we do not know
    moves = [
        move("EndTurn"),                                         # 0
        move("Move", tile(2, 3), tile(2, 4)),                    # 1
        move("Attack", tile(2, 3), tile(3, 4)),                  # 2
        move("Capture", tile(4, 1), tile(4, 1)),                 # 3
        move("Train", tile(2, 2), -1, 2, 2),                     # 4 warrior
        move("Train", tile(2, 2), -1, 15, 10),                   # 5 polytaur: not ours
        move("Research", -1, -1, 1, 5),                          # 6 riding
        move("Resign"),                                          # 7
        move("Build", tile(2, 2), tile(1, 2), 15, 2),            # 8 harvest fruit
        move("Disband", tile(2, 3)),                             # 9
        move("Recover", tile(2, 3)),                             # 10
        move("Build", tile(2, 2), tile(1, 3), 5, 5),             # 11 farm on the crop
        move("Build", tile(2, 2), tile(1, 3), 23, 20),           # 12 a monument: not mapped
    ]
    players = np.full((4, 4), -1, dtype=np.int64)
    players[0] = [ME, 4, 0, 1000]     # us: Bardur
    players[1] = [THEM, 3, 0, 900]    # them: Aquarion
    return SimpleNamespace(
        game="g1", seat=0, size=N, time_left=600.0, income=3, names=NAMES, tiles=b.tiles(),
        scalars=np.array([ME, 3, 7], dtype=np.int32), players=players, tech=np.array([0, 15, -1], dtype=np.int16),
        moves=np.array(moves, dtype=np.int32), previews=np.zeros((len(moves), 4), dtype=np.int16),
        defence=np.full(N * N, -1, dtype=np.int16), max_health=np.full(N * N, -1, dtype=np.int16))


class TranslateObservation(unittest.TestCase):
    def setUp(self):
        self.turn = scenario()
        self.tr = ab.translate(self.turn, turn_count=3)
        self.obs = self.tr.obs
        self.terrain = np.asarray(self.obs["board"]["terrain"])

    def test_board_is_x_major_and_fogged_where_unexplored(self):
        self.assertEqual(self.terrain.shape, (N, N))
        self.assertEqual(self.terrain[5, 5], ab.OUR_MOUNTAIN)
        self.assertEqual(self.terrain[1, 1], ab.OUR_FOREST)
        self.assertEqual(self.terrain[0, 10], ab.OUR_SHALLOW)
        self.assertEqual(self.terrain[0, 0], ab.OUR_PLAIN)
        self.assertTrue((self.terrain[8:, :] == ab.OUR_FOG).all())

    def test_cities_villages_and_territory(self):
        self.assertEqual(self.terrain[2, 2], ab.OUR_CITY)
        self.assertEqual(self.terrain[6, 6], ab.OUR_CITY)
        self.assertEqual(self.terrain[4, 1], ab.OUR_VILLAGE)
        self.assertEqual(self.terrain[3, 3], ab.OUR_VILLAGE)  # in our borders, still a village
        ours, theirs = str(ab.city_id_at(2, 2, N)), str(ab.city_id_at(6, 6, N))
        self.assertEqual(set(self.obs["city"]), {ours, theirs})
        mine = self.obs["city"][ours]
        self.assertEqual((mine["tribeID"], mine["level"], mine["isCapital"], mine["population"]), (0, 2, True, 1))
        self.assertEqual((mine["population_need"], mine["production"]), (3, 3))
        self.assertEqual(sorted(mine["units"]), sorted([ab.unit_id_at(2, 3, N), ab.unit_id_at(4, 1, N)]))
        self.assertEqual(self.obs["city"][theirs]["tribeID"], 1)
        grid = np.asarray(self.obs["board"]["cityID"])
        self.assertEqual(grid[1, 1], int(ours))
        self.assertEqual(grid[7, 7], int(theirs))
        self.assertEqual(grid[0, 0], -1)
        self.assertEqual(self.obs["tribes"]["0"]["citiesID"], [int(ours)])
        self.assertEqual(self.obs["tribes"]["0"]["capitalID"], int(ours))

    def test_units_resources_and_tech(self):
        units = self.obs["unit"]
        warrior = units[str(ab.unit_id_at(2, 3, N))]
        self.assertEqual((warrior["x"], warrior["y"], warrior["tribeId"], warrior["type"]), (2, 3, 0, 0))
        self.assertEqual(warrior["cityID"], ab.city_id_at(2, 2, N))
        self.assertEqual(units[str(ab.unit_id_at(4, 1, N))]["status"], "MOVED")
        self.assertEqual(units[str(ab.unit_id_at(4, 1, N))]["type"], ab.OUR_UNIT_KEYS["RIDER"])
        enemy = units[str(ab.unit_id_at(3, 4, N))]
        self.assertEqual((enemy["tribeId"], enemy["currentHP"], enemy["cityID"]), (1, 8, -1))
        self.assertEqual(units[str(ab.unit_id_at(7, 7, N))]["type"], ab.OUR_UNIT_KEYS["WARRIOR"])
        self.assertEqual(self.tr.notes.get("unit_99"), 1)
        self.assertEqual(self.tr.notes.get("tribe_3"), 1)  # Aquarion: shown as Bardur
        resource = np.asarray(self.obs["board"]["resource"])
        self.assertEqual(resource[1, 2], ab.OUR_RESOURCE_KEYS["FRUIT"])
        self.assertEqual(resource[1, 3], ab.OUR_RESOURCE_KEYS["CROPS"])
        building = np.asarray(self.obs["board"]["building"])
        self.assertEqual(building[3, 2], ab.SUPPORTED_BUILDINGS.index("LUMBER_HUT"))
        self.assertEqual(building[0, 0], -1)
        self.assertEqual(resource[0, 5], ab.OUR_RESOURCE_KEYS["RUINS"])
        researched = self.obs["tribes"]["0"]["technology"]["researched"]
        self.assertEqual([t for t, r in zip(ab.OUR_TECH_ORDER, researched) if r], ["HUNTING"])
        self.assertEqual((self.obs["tribes"]["0"]["star"], self.obs["tick"]), (7, 3))
        self.assertEqual(self.obs["tribes"]["0"]["type"], ab.TRIBE_TO_OURS[4])


class TranslateMoves(unittest.TestCase):
    def setUp(self):
        self.turn = scenario()
        self.tr = ab.translate(self.turn)
        self.by_index = dict(zip(self.tr.arena_index, self.tr.legal))

    def test_mapped_moves_point_at_their_arena_rows(self):
        self.assertEqual(sorted(self.by_index), [0, 1, 2, 3, 4, 6, 8, 9, 10, 11])
        self.assertEqual([a["idx"] for a in self.tr.legal], list(range(len(self.tr.legal))))
        self.assertEqual(self.by_index[0]["type"], "END_TURN")
        mv = self.by_index[1]
        self.assertEqual((mv["type"], mv["src_x"], mv["src_y"], mv["dst_x"], mv["dst_y"]), ("MOVE", 2, 3, 2, 4))
        self.assertEqual(mv["unit_id"], ab.unit_id_at(2, 3, N))
        at = self.by_index[2]
        self.assertEqual((at["type"], at["target_unit_id"]), ("ATTACK", ab.unit_id_at(3, 4, N)))
        cap = self.by_index[3]
        self.assertEqual((cap["type"], cap["capture_type"], cap["target_x"], cap["target_y"]), ("CAPTURE", "VILLAGE", 4, 1))
        sp = self.by_index[4]
        self.assertEqual((sp["type"], sp["unit_type"], sp["star_cost"], sp["city_x"], sp["city_y"]), ("SPAWN", "WARRIOR", 2, 2, 2))
        self.assertEqual(sp["city_tile"], 2 * N + 2)  # our engine's tile index is x * size + y
        self.assertEqual((self.by_index[6]["tech_type"], self.by_index[6]["star_cost"]), ("RIDING", 5))
        hv = self.by_index[8]
        self.assertEqual((hv["type"], hv["resource_type"], hv["city_id"]), ("RESOURCE_GATHERING", "FRUIT", ab.city_id_at(2, 2, N)))
        self.assertEqual((self.by_index[9]["type"], self.by_index[9]["src_x"], self.by_index[9]["src_y"]), ("DISBAND", 2, 3))
        self.assertEqual(self.by_index[10]["type"], "RECOVER")
        bd = self.by_index[11]
        self.assertEqual((bd["type"], bd["building_type"], bd["star_cost"], bd["target_x"], bd["target_y"]),
                         ("BUILD", "FARM", 5, 1, 3))
        self.assertEqual(bd["city_id"], ab.city_id_at(2, 2, N))

    def test_unmapped_moves_are_counted_and_resign_is_never_offered(self):
        self.assertEqual(self.tr.unmapped, {"Train": 1, "Resign": 1, "Build": 1})
        self.assertNotIn(7, self.tr.arena_index)

    def test_city_capture_is_a_city(self):
        turn = scenario()
        turn.moves = np.array([move("EndTurn"), move("Capture", tile(6, 6), tile(6, 6))], dtype=np.int32)
        cap = ab.translate(turn).legal[1]
        self.assertEqual((cap["capture_type"], cap["target_city_id"]), ("CITY", ab.city_id_at(6, 6, N)))

    def test_city_rewards_by_pair(self):
        turn = scenario()
        turn.moves = np.array([move("CityReward", -1, tile(2, 2), 1), move("CityReward", -1, tile(2, 2), 7),
                               move("EndTurn")], dtype=np.int32)
        names = [a.get("levelup_choice") for a in ab.translate(turn).legal]
        self.assertEqual(names, ["CITY_WALL", "RESOURCES", None])
        turn.moves = np.array([move("CityReward", -1, tile(2, 2), 7), move("CityReward", -1, tile(2, 2), 4)],
                              dtype=np.int32)
        names = [a["levelup_choice"] for a in ab.translate(turn).legal]
        self.assertEqual(names, ["RESOURCES", "EXPLORER"])  # polybots-engine src/menu.rs option ids
        turn.moves = np.array([move("CityReward", -1, tile(2, 2), 8), move("CityReward", -1, tile(2, 2), 5)],
                              dtype=np.int32)
        self.assertEqual([a["levelup_choice"] for a in ab.translate(turn).legal], ["POP_GROWTH", "BORDER_GROWTH"])


def set_tile_output(turn, name, x, y, value):
    getattr(turn, name)[tile(x, y)] = value


# The keys PythonEnv.java writes for each action type (buildActionJsonObject + addStructuredActionFields).
COMMON_KEYS = {"idx", "type", "repr", "schema_version", "star_cost"}
JAVA_KEYS = {
    "BUILD_ROAD": {"src_x", "src_y", "target_x", "target_y"},
    "BURN_FOREST": {"city_id", "city_x", "city_y", "city_tile", "src_x", "src_y", "target_x", "target_y", "target_tile"},
    "DESTROY": {"city_id", "city_x", "city_y", "city_tile", "src_x", "src_y", "target_x", "target_y", "target_tile"},
    "CLEAR_FOREST": {"city_id", "city_x", "city_y", "city_tile", "src_x", "src_y", "target_x", "target_y", "target_tile"},
    "GROW_FOREST": {"city_id", "city_x", "city_y", "city_tile", "src_x", "src_y", "target_x", "target_y", "target_tile"},
    "DISBAND": {"unit_id", "src_x", "src_y", "target_x", "target_y"},
    "HEAL_OTHERS": {"unit_id", "src_x", "src_y", "target_x", "target_y"},
    "MAKE_VETERAN": {"unit_id", "src_x", "src_y", "target_x", "target_y"},
    "CONVERT": {"unit_id", "target_unit_id", "src_x", "src_y", "target_x", "target_y"},
    "BREAK_PEACE": {"tribe_id", "target_tribe_id"},
}
ATTACK_OUTCOME_KEYS = {"attack_damage", "attack_retaliation", "attack_kills", "attack_attacker_dies"}


def extra_moves_scenario():
    """scenario() plus one of each move that maps to an extra action family or to BREAK_PEACE."""
    turn = scenario()
    b_moves = [
        move("EndTurn"),                                         # 0
        move("Build", tile(2, 2), tile(2, 1), 3, 3),             # 1 road
        move("Build", tile(2, 2), tile(1, 1), 11, 3),            # 2 burn forest
        move("Destroy", tile(3, 2), tile(3, 2)),                 # 3 destroy our lumber hut
        move("Disband", tile(2, 3)),                             # 4
        move("HealOthers", tile(2, 3)),                          # 5
        move("Promote", tile(2, 3)),                             # 6
        move("Attack", tile(1, 4), tile(3, 4)),                  # 7 our mind bender: convert
        move("BreakPeace", -1, -1, -1),                          # 8
    ]
    turn.moves = np.array(b_moves, dtype=np.int32)
    turn.previews = np.zeros((len(b_moves), 4), dtype=np.int16)
    tiles = turn.tiles.reshape(len(TILE_PLANES), N, N)
    for name, value in (("unit_kind", ab.UNIT_MIND_BENDER), ("unit_owner", ME), ("unit_health", 10),
                        ("unit_veteran", 0), ("unit_kills", 0), ("unit_moved", 0), ("unit_attacked", 0)):
        tiles[TILE_PLANES.index(name), 4, 1] = value
    turn.tiles = tiles.reshape(len(TILE_PLANES), -1)
    return turn


class ExtraMoves(unittest.TestCase):
    def setUp(self):
        self.tr = ab.translate(extra_moves_scenario())
        self.by_index = dict(zip(self.tr.arena_index, self.tr.legal))

    def test_each_maps_to_our_action_with_the_engines_fields(self):
        types = {i: a["type"] for i, a in self.by_index.items()}
        self.assertEqual(types, {0: "END_TURN", 1: "BUILD_ROAD", 2: "BURN_FOREST", 3: "DESTROY", 4: "DISBAND",
                                 5: "HEAL_OTHERS", 6: "MAKE_VETERAN", 7: "CONVERT", 8: "BREAK_PEACE"})
        for a in self.tr.legal[1:]:
            self.assertEqual(set(a), COMMON_KEYS | JAVA_KEYS[a["type"]], a["type"])

    def test_fields(self):
        road, burn, destroy = self.by_index[1], self.by_index[2], self.by_index[3]
        self.assertEqual((road["target_x"], road["target_y"], road["star_cost"], road["repr"]),
                         (2, 1, 3, "BUILD_ROAD by tribe 0 at location 2 : 1"))
        cid = ab.city_id_at(2, 2, N)
        self.assertEqual((burn["city_id"], burn["target_tile"], burn["star_cost"], burn["repr"]),
                         (cid, 1 * N + 1, 3, f"BURN_FOREST by city {cid} at 1 : 1"))
        self.assertEqual((destroy["city_id"], destroy["target_x"], destroy["target_y"]), (cid, 3, 2))
        convert = self.by_index[7]
        self.assertEqual((convert["unit_id"], convert["target_unit_id"]), (ab.unit_id_at(1, 4, N), ab.unit_id_at(3, 4, N)))
        self.assertNotIn("attack_damage", convert)
        self.assertEqual((self.by_index[8]["tribe_id"], self.by_index[8]["target_tribe_id"]), (0, 1))

    def test_clear_and_grow_forest_map_to_the_base_catalogs_city_actions(self):
        turn = extra_moves_scenario()
        turn.moves = np.array([move("EndTurn"), move("ClearForest", -1, tile(1, 1), -1, 0),
                               move("GrowForest", -1, tile(2, 1), -1, 5), move("ClearForest", -1, tile(7, 0), -1, 0)],
                              dtype=np.int32)
        tr = ab.translate(turn)
        by_index = dict(zip(tr.arena_index, tr.legal))
        cid = ab.city_id_at(2, 2, N)
        self.assertEqual({i: a["type"] for i, a in by_index.items()}, {0: "END_TURN", 1: "CLEAR_FOREST", 2: "GROW_FOREST"})
        for a in tr.legal[1:]:
            self.assertEqual(set(a), COMMON_KEYS | JAVA_KEYS[a["type"]], a["type"])
        clear, grow = by_index[1], by_index[2]
        self.assertEqual((clear["city_id"], clear["target_tile"], clear["star_cost"], clear["repr"]),
                         (cid, 1 * N + 1, 0, f"CLEAR_FOREST by city {cid} at 1 : 1"))
        self.assertEqual((grow["target_x"], grow["target_y"], grow["star_cost"]), (2, 1, 5))
        self.assertEqual(tr.unmapped, {"ClearForest": 1})  # (7, 0) is outside every city: skipped

    def test_road_without_a_ruling_city_is_still_a_road(self):
        turn = extra_moves_scenario()
        turn.moves = np.array([move("Build", tile(7, 0), tile(7, 0), 3, 3)], dtype=np.int32)
        self.assertEqual(ab.translate(turn).legal[0]["type"], "BUILD_ROAD")


class AttackOutcome(unittest.TestCase):
    """Real previews from recorded arena games (warrior 2, defender 5, mind bender 10, rider 3)."""

    def attack(self, attacker, a_hp, defender, d_hp, bonus, preview, a_max=None, d_max=None):
        turn = scenario()
        b = Board()
        b.unit(2, 3, attacker, ME, health=a_hp)
        b.unit(3, 4, defender, THEM, health=d_hp)
        turn.tiles = b.tiles()
        turn.moves = np.array([move("Attack", tile(2, 3), tile(3, 4))], dtype=np.int32)
        turn.previews = np.array([preview], dtype=np.int16)
        for x, y, m in ((2, 3, a_max), (3, 4, d_max)):
            if m is not None:
                set_tile_output(turn, "max_health", x, y, m)
        set_tile_output(turn, "defence", 3, 4, bonus)
        a = ab.translate(turn).legal[0]
        self.assertEqual(a["type"], "ATTACK")
        return {k: a[k] for k in ATTACK_OUTCOME_KEYS}, ab.battle(turn, ab.Planes(turn), (2, 3), (3, 4))

    def test_shown_damage_and_retaliation(self):
        out, computed = self.attack(2, 10, 5, 15, 10, (1, 4, 8, 4), 10, 15)
        self.assertEqual(out, {"attack_damage": 4, "attack_retaliation": 8, "attack_kills": False,
                               "attack_attacker_dies": False})
        self.assertEqual(computed, (4, 8))

    def test_kill_gets_the_uncapped_damage_and_no_retaliation(self):
        out, computed = self.attack(2, 5, 2, 4, 10, (1, -1, 0, 5), 10, 10)
        self.assertEqual(out, {"attack_damage": 5, "attack_retaliation": 0, "attack_kills": True,
                               "attack_attacker_dies": False})
        self.assertEqual(computed, (5, 4))

    def test_attacker_dies_gets_the_uncapped_retaliation(self):
        out, _ = self.attack(2, 5, 2, 10, 15, (1, 2, -1, 6), 10, 10)
        self.assertEqual(out, {"attack_damage": 2, "attack_retaliation": 7, "attack_kills": False,
                               "attack_attacker_dies": True})

    def test_no_retaliation_and_max_health_from_the_rule_data(self):
        out, computed = self.attack(3, 10, 10, 10, 15, (1, 5, -1, 0))  # no max_health output: from UNIT_STATS
        self.assertEqual(out, {"attack_damage": 5, "attack_retaliation": 0, "attack_kills": False,
                               "attack_attacker_dies": False})
        self.assertEqual(computed, (5, 2))

    def test_no_preview_no_outcome(self):
        turn = scenario()
        self.assertTrue(ATTACK_OUTCOME_KEYS.isdisjoint(ab.translate(turn).legal[2]))  # previews all zero

    def test_units_carry_max_health(self):
        turn = scenario()
        set_tile_output(turn, "max_health", 2, 3, 15)
        units = ab.translate(turn).obs["unit"]
        self.assertEqual(units[str(ab.unit_id_at(2, 3, N))]["maxHP"], 15)   # from the arena
        self.assertEqual(units[str(ab.unit_id_at(4, 1, N))]["maxHP"], 10)   # a rider, from the rule data


def sized_turn(n):
    """An n x n arena turn, all explored field: our capital and warrior, theirs, a few moves."""
    planes = {name: np.zeros((n, n), dtype=np.int16) for name in TILE_PLANES}
    planes["explored"][:] = 1
    planes["terrain"][:] = 3
    planes["ruling_city"][:] = -1
    planes["unit_home"][:] = -1

    def city(x, y, owner):
        planes["improvement"][y, x], planes["improvement_level"][y, x] = ab.IMPROVEMENT_CITY, 1
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                planes["owner"][y + dy, x + dx], planes["ruling_city"][y + dy, x + dx] = owner, y * n + x
        planes["capital_of"][y, x] = owner
        planes["city_population"][y, x] = 0

    def unit(x, y, owner, home):
        planes["unit_kind"][y, x], planes["unit_owner"][y, x], planes["unit_health"][y, x] = 2, owner, 10
        planes["unit_home"][y, x] = home

    city(2, 2, ME)
    city(n - 3, n - 3, THEM)
    unit(3, 3, ME, 2 * n + 2)
    unit(4, 4, THEM, -1)
    k = lambda x, y: y * n + x
    moves = [move("EndTurn"), move("Move", k(3, 3), k(3, 4)), move("Attack", k(3, 3), k(4, 4)),
             move("Train", k(2, 2), -1, 2, 2), move("Research", -1, -1, 1, 5)]
    players = np.full((4, 4), -1, dtype=np.int64)
    players[0], players[1] = [ME, 4, 0, 100], [THEM, 7, 0, 100]
    return SimpleNamespace(
        game=f"g{n}", seat=0, size=n, time_left=600.0, income=2, names=NAMES,
        tiles=np.stack([planes[name].reshape(-1) for name in TILE_PLANES]),
        scalars=np.array([ME, 3, 7], dtype=np.int32), players=players, tech=np.array([0], dtype=np.int16),
        moves=np.array(moves, dtype=np.int32), previews=np.zeros((len(moves), 4), dtype=np.int16),
        defence=np.full(n * n, -1, dtype=np.int16), max_health=np.full(n * n, -1, dtype=np.int16))


class OwnedCityCap(unittest.TestCase):
    def test_at_most_nine_of_our_cities_are_shown_and_offered(self):
        n = 20
        turn = sized_turn(n)
        tiles = turn.tiles.reshape(len(TILE_PLANES), n, n)
        ix = {name: TILE_PLANES.index(name) for name in TILE_PLANES}
        extra = [(x, y) for y in (6, 10, 14) for x in (2, 6, 10, 14)][:11]  # 11 more cities of ours: 12 in all
        moves = list(turn.moves)
        for i, (x, y) in enumerate(extra):
            tiles[ix["improvement"], y, x] = ab.IMPROVEMENT_CITY
            tiles[ix["improvement_level"], y, x] = 3 if i == 10 else 1
            tiles[ix["owner"], y, x], tiles[ix["ruling_city"], y, x] = ME, y * n + x
            moves.append(move("Train", y * n + x, -1, 2, 2))
        turn.tiles, turn.moves = tiles.reshape(len(TILE_PLANES), -1), np.array(moves, dtype=np.int32)
        tr = ab.translate(turn)
        mine = {int(k): c for k, c in tr.obs["city"].items() if c["tribeID"] == 0}
        self.assertEqual(len(mine), ab.MAX_OWNED_CITIES)
        self.assertIn(ab.city_id_at(2, 2, n), mine)                     # the capital
        self.assertIn(ab.city_id_at(*extra[10], n), mine)               # the level-3 city
        self.assertEqual(tr.notes["owned_city_over_cap"], 3)
        spawns = {a["city_id"] for a in tr.legal if a["type"] == "SPAWN"}
        self.assertTrue(spawns <= set(mine))
        self.assertEqual(len(spawns), ab.MAX_OWNED_CITIES)
        self.assertEqual([a["idx"] for a in tr.legal], list(range(len(tr.legal))))
        flat = {v for row in tr.obs["board"]["cityID"] for v in row}
        self.assertTrue(all(v in mine or v == -1 or str(v) in tr.obs["city"] for v in flat))


# The game's ids (rule data v28), pinned: a change here must be checked against the game's rule data.
PINNED_TECHS = {"riding": 1, "freespirit": 2, "chivalry": 3, "roads": 4, "trade": 5, "organization": 6,
                "shields": 7, "farming": 8, "construction": 9, "fishing": 10, "aquatism": 12, "sailing": 13,
                "navigation": 14, "hunting": 15, "forestry": 16, "mathematics": 17, "archery": 18,
                "spiritualism": 19, "climbing": 20, "meditation": 21, "philosophy": 22, "mining": 23,
                "smithery": 24, "diplomacy": 38}
PINNED_RESOURCES = {"game": 1, "crop": 2, "fish": 3, "whale": 4, "metal": 5, "fruit": 6}
PINNED_UNITS = {"warrior": 2, "rider": 3, "knight": 4, "defender": 5, "catapult": 8, "archer": 9, "mindbender": 10,
                "swordsman": 11, "giant": 12, "dagger": 37, "cloak": 38}
PINNED_TERRAIN = {"water": 1, "ocean": 2, "field": 3, "mountain": 4, "forest": 5, "ice": 6, "wetland": 7,
                  "mangrove": 8}
PINNED_IMPROVEMENTS = {"city": 1, "ruin": 2, "farm": 5, "windmill": 6, "fishing": 7, "port": 8, "hunting": 9,
                       "lumberhut": 12, "sawmill": 13, "harvestfruit": 15, "temple": 17, "foresttemple": 18,
                       "watertemple": 19, "mountaintemple": 20, "mine": 21, "forge": 22, "market": 50}
PINNED_ACTION_IMPROVEMENTS = {"road": 3, "burnforest": 11}  # Build moves that are actions of their own in ours
OURS = {  # the game's name -> ours
    "freespirit": "FREE_SPIRIT", "mindbender": "MIND_BENDER", "swordsman": "SWORDMAN", "giant": "SUPERUNIT",
    "game": "ANIMAL", "crop": "CROPS", "whale": "WHALES", "metal": "ORE", "lumberhut": "LUMBER_HUT",
    "foresttemple": "FOREST_TEMPLE", "watertemple": "WATER_TEMPLE", "mountaintemple": "MOUNTAIN_TEMPLE",
    "market": "CUSTOMS_HOUSE",
}
HARVESTS = {"hunting": "ANIMAL", "harvestfruit": "FRUIT", "fishing": "FISH"}  # improvement -> resource taken
SIM_RULES = Path("/Users/devin/repos/human-games/polytopia-sim/data/rules/v28.json")


def ours(name):
    return OURS.get(name, name.upper())


class IdTables(unittest.TestCase):
    def test_tables_are_the_pinned_game_ids(self):
        self.assertEqual(ab.TECH_TO_OURS, {i: ours(n) for n, i in PINNED_TECHS.items()})
        self.assertEqual(ab.RESOURCE_TO_OURS, {i: ours(n) for n, i in PINNED_RESOURCES.items()})
        self.assertEqual(ab.UNIT_TO_OURS, {i: ours(n) for n, i in PINNED_UNITS.items()})
        self.assertEqual(set(ab.TERRAIN_TO_OURS), set(PINNED_TERRAIN.values()))
        self.assertEqual((ab.IMPROVEMENT_CITY, ab.IMPROVEMENT_RUIN), (1, 2))
        self.assertEqual((ab.IMPROVEMENT_ROAD, ab.IMPROVEMENT_BURN_FOREST), (PINNED_ACTION_IMPROVEMENTS["road"],
                                                                         PINNED_ACTION_IMPROVEMENTS["burnforest"]))
        self.assertEqual(ab.UNIT_MIND_BENDER, PINNED_UNITS["mindbender"])
        self.assertEqual(ab.UNIT_STATS[PINNED_UNITS["warrior"]], (20, 20, 100))
        self.assertEqual(ab.HARVEST_TO_RESOURCE, {PINNED_IMPROVEMENTS[n]: r for n, r in HARVESTS.items()})
        self.assertEqual(ab.IMPROVEMENT_TO_BUILDING, {i: ours(n) for n, i in PINNED_IMPROVEMENTS.items()
                                                      if n not in set(HARVESTS) | {"city", "ruin"}})
        for name in list(ab.UNIT_TO_OURS.values()):
            self.assertIn(name, ab.OUR_UNIT_KEYS)
        for name in list(ab.TECH_TO_OURS.values()):
            self.assertIn(name, ab.OUR_TECH_ORDER)
        for name in list(ab.IMPROVEMENT_TO_BUILDING.values()):
            self.assertIn(name, ab.SUPPORTED_BUILDINGS)
        for name in list(ab.RESOURCE_TO_OURS.values()) + list(ab.HARVEST_TO_RESOURCE.values()):
            self.assertIn(name, ab.OUR_RESOURCE_KEYS)

    @unittest.skipUnless(SIM_RULES.is_file(), "needs a local Kenzim/polytopia-sim clone (rules data v28)")
    def test_pinned_ids_match_the_game_rule_data(self):
        rules = json.loads(SIM_RULES.read_text())
        for section, pinned in (("techs", PINNED_TECHS), ("resources", PINNED_RESOURCES), ("units", PINNED_UNITS),
                                ("terrains", PINNED_TERRAIN), ("improvements", PINNED_IMPROVEMENTS)):
            for name, idx in pinned.items():
                self.assertEqual(rules[section][name]["idx"], idx, f"{section}.{name}")
        for name, idx in PINNED_ACTION_IMPROVEMENTS.items():
            self.assertEqual(rules["improvements"][name]["idx"], idx, f"improvements.{name}")
        stats = {u["idx"]: (u["attack"], u["defence"], u["health"]) for u in rules["units"].values()
                 if isinstance(u, dict) and u.get("idx", 0) > 0}
        self.assertEqual(ab.UNIT_STATS, stats)


class Heuristic(unittest.TestCase):
    def test_capture_then_killing_attack_then_end_turn(self):
        turn = scenario()
        self.assertEqual(ab.heuristic_move(turn), 3)
        turn.moves = np.array([move("Resign"), move("Attack", tile(2, 3), tile(3, 4)), move("EndTurn")], dtype=np.int32)
        turn.previews = np.zeros((3, 4), dtype=np.int16)
        self.assertEqual(ab.heuristic_move(turn), 2)
        turn.previews[1] = [1, 8, 0, 1]
        self.assertEqual(ab.heuristic_move(turn), 1)
        turn.previews[1] = [1, 8, 0, 3]  # kills, but the attacker dies too
        self.assertEqual(ab.heuristic_move(turn), 2)

    def test_declines_peace_and_confirms_the_end_of_a_game(self):
        turn = scenario()
        turn.moves = np.array([move("PeaceRequestResponse", option=1), move("PeaceRequestResponse", option=0),
                               move("Resign")], dtype=np.int32)
        self.assertEqual(ab.heuristic_move(turn), 1)
        turn.moves = np.array([move("Resign"), move("EndMatch")], dtype=np.int32)
        self.assertEqual(ab.heuristic_move(turn), 1)


class Bot(unittest.TestCase):
    def test_policy_choice_maps_back_and_counts_turns(self):
        seen = []

        def choose(obs, legal, turn_count):
            seen.append(turn_count)
            return next(i for i, a in enumerate(legal) if a["type"] == ("END_TURN" if len(seen) > 1 else "ATTACK"))

        bot = ab.ArenaBot(choose, log=lambda _m: None)
        self.assertEqual(bot.decide(scenario()), 2)
        self.assertEqual(bot.decide(scenario()), 0)
        bot.decide(scenario())
        self.assertEqual(seen, [0, 0, 1])
        g = bot.games["g1"]
        self.assertEqual((g.turns_ended, g.policy_moves, g.fallback_moves), (2, 3, 0))
        self.assertEqual(g.unmapped["Resign"], 3)

    def test_encoding_errors_fall_back_to_the_heuristic(self):
        def broken(obs, legal, turn_count):
            raise RuntimeError("boom")

        logs = []
        bot = ab.ArenaBot(broken, log=logs.append)
        self.assertEqual(bot.decide(scenario()), 3)
        self.assertIn("encode_failed", logs[0])
        self.assertEqual(bot.games["g1"].fallback_moves, 1)

    def test_turn_cap_ends_the_turn(self):
        bot = ab.ArenaBot(lambda obs, legal, tc: 1, log=lambda _m: None)
        bot.games["g1"] = ab.GameState(decisions_this_turn=ab.MAX_DECISIONS_PER_TURN)
        self.assertEqual(bot.decide(scenario()), 0)

    def test_record_and_load(self):
        with tempfile.TemporaryDirectory() as d:
            bot = ab.ArenaBot(None, record_dir=Path(d))
            bot.decide(scenario())
            files = sorted(Path(d).glob("*.npz"))
            self.assertEqual(len(files), 1)
            back = ab.load_turn(files[0])
            self.assertEqual((back.chosen, back.source, back.size), (3, "heuristic", N))
            self.assertEqual(ab.translate(back).arena_index, ab.translate(scenario()).arena_index)

    def test_cli_accepts_what_the_open_table_needs_and_needs_a_model(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                ab.parse_args(["--version", "v1", "--model-path", "x", "--sizes", "11", "12"])  # not an arena size
            with self.assertRaises(SystemExit):
                ab.parse_args(["--version", "v1"])
        args = ab.parse_args(["--version", "v1", "--heuristic-only"])
        # The open table lists a bot only if it accepts the open tribe rule, every size and every map type.
        self.assertEqual((args.sizes, args.maps, args.tribe_rules),
                         ([11, 14, 16, 18, 20, 30], [1, 2, 3, 4, 5, 6], ["open"]))

    def test_tribe_pick(self):
        self.assertEqual(ab.pick_tribe(SimpleNamespace(tribes=list(range(2, 18)))), 4)   # Bardur
        self.assertEqual(ab.pick_tribe(SimpleNamespace(tribes=[3, 13, 7])), 7)          # then Imperius
        self.assertEqual(ab.pick_tribe(SimpleNamespace(tribes=[16, 17])), 16)           # none we trained: the first

    def test_low_time_and_the_turn_cap_scale(self):
        bot = ab.ArenaBot(lambda *a: self.fail("the policy must not be asked"), log=self.fail)
        turn = scenario()
        turn.time_left = ab.LOW_TIME_SECONDS - 1
        self.assertEqual(bot.decide(turn), ab.heuristic_move(turn))
        self.assertEqual(bot.games["g1"].low_time_moves, 1)
        self.assertEqual((ab.turn_cap(11), ab.turn_cap(30)), (200, int(200 * (30 / 11) ** 2)))

    def test_main_hands_the_arena_client_an_open_table_hello_and_our_tribe_pick(self):
        """Offline, against the installed polybots_arena (0.3.0+): main's call builds a hello the server's own parser
        takes, accepting every size, map type and the open tribe rule, and the pick answer names Bardur."""
        try:
            from polybots_arena import client, protocol
        except ImportError:
            self.skipTest("polybots_arena is not installed")
        if int(getattr(protocol, "VERSION", 0)) < 3:
            self.skipTest("polybots_arena older than 0.3.0")
        calls = []

        def fake_play(decide, url, token, version, games=1, **options):
            calls.append(client.Client(decide, url, token, version, games, **options))

        token = "t" * 20  # a well-formed fake: nothing connects
        with unittest.mock.patch.dict(os.environ, {ab.TOKEN_ENV_VAR: token}), \
                unittest.mock.patch.object(client, "play", fake_play), contextlib.redirect_stdout(io.StringIO()):
            ab.main(["--version", "riders8m-open1", "--heuristic-only"])
        hello = protocol.parse_hello(json.dumps(calls[0].entry))
        self.assertEqual(protocol.accepts(hello), {"sizes": list(protocol.SIZES), "maps": sorted(protocol.MAPS),
                                                   "tribe_rules": ["open"]})
        pick = {"type": "pick", "match": "m1", "size": 16, "map": 4, "mode": 4, "tribes": list(protocol.TRIBES),
                "opponent": ["someone", "v1"], "time": 30.0}
        answer = protocol.parse_tribe(calls[0].pick(pick))
        self.assertEqual((answer["match"], answer["tribe"], protocol.TRIBES[answer["tribe"]]), ("m1", 4, "bardur"))

    def test_token_comes_only_from_the_environment(self):
        env = {k: v for k, v in os.environ.items() if k != ab.TOKEN_ENV_VAR}
        with unittest.mock.patch.dict(os.environ, env, clear=True):
            with self.assertRaisesRegex(SystemExit, ab.TOKEN_ENV_VAR):
                ab.main(["--version", "v1", "--heuristic-only"])


class UniformAgent:
    """Equal logits for every slot: argmax is the first valid slot."""

    def get_action_distribution(self, x, legal_global_ids, legal_action_valid_mask, legal_action_features):
        import torch

        return SimpleNamespace(logits=torch.zeros(legal_action_valid_mask.shape))


class EnvParity:
    def test_encode_matches_the_env_on_its_own_states(self):
        """The bot's encoding path is the env's: on the env's own observation and legal list it gives the env's
        observation vector, legal ids and features."""
        env = self.encoder.wrapper
        obs, info = env.reset(seed=3)
        rng = np.random.default_rng(0)
        for _ in range(self.PARITY_STEPS):
            raw_obs = env.tribes_env._last_obs
            vec, ids, valid, feats, _ = self.encoder.encode(raw_obs, env._current_legal_actions, env._turn_count)
            np.testing.assert_array_equal(vec, obs)
            np.testing.assert_array_equal(ids, info["legal_global_ids_padded"])
            np.testing.assert_array_equal(valid, info["legal_action_valid_mask"])
            np.testing.assert_allclose(feats, info["legal_action_features_padded"])
            slots = np.flatnonzero(info["legal_action_valid_mask"])
            obs, _r, term, trunc, info = env.step(int(info["legal_global_ids_padded"][int(rng.choice(slots))]))
            if term or trunc:
                obs, info = env.reset(seed=4)



@unittest.skipUnless(os.environ.get("POLYVISION_RUN_JAVA_TESTS") == "1", "requires the local Java gateway")
class EncodeThroughTheWrapper(EnvParity, unittest.TestCase):
    PARITY_STEPS = 25

    @classmethod
    def setUpClass(cls):
        saved = dict(os.environ)
        cls.addClassCleanup(lambda: (os.environ.clear(), os.environ.update(saved)))
        cls.encoder = ab.PolicyEncoder(None, agent=UniformAgent())
        cls.addClassCleanup(cls.encoder.close)

    def test_translated_turn_encodes_to_the_checkpoint_layout(self):
        tr = ab.translate(scenario(), turn_count=3)
        vec, ids, valid, feats, id_to_raw = self.encoder.encode(tr.obs, tr.legal, 3)
        self.assertEqual(vec.shape, self.encoder.wrapper.observation_space.shape)
        self.assertTrue(np.isfinite(vec).all())
        offered = sorted(tr.legal[id_to_raw[int(g)]]["type"] for g in ids[valid])
        self.assertIn("END_TURN", offered)
        self.assertIn("ATTACK", offered)
        self.assertIn("BUILD", offered)
        self.assertIn("RESOURCE_GATHERING", offered)
        # With one city the env holds village captures back from the policy and plays them at END_TURN.
        self.assertNotIn("CAPTURE", offered)
        self.assertEqual(self.encoder.queued_village_captures(), {ab.unit_id_at(4, 1, N)})
        raw = self.encoder.choose(tr.obs, tr.legal, 3)
        self.assertIn(tr.arena_index[raw], tr.arena_index)

    def test_bot_plays_a_mapped_move(self):
        bot = ab.ArenaBot(self.encoder.choose, log=self.fail, queued_captures=self.encoder.queued_village_captures)
        index = bot.decide(scenario())
        self.assertIn(index, ab.translate(scenario()).arena_index)
        g = bot.games["g1"]
        self.assertEqual((g.policy_moves + g.deferred_captures, g.fallback_moves), (1, 0))

    def test_end_turn_plays_the_held_back_village_capture_first(self):
        def end_turn(obs, legal, turn_count):
            self.encoder.encode(obs, legal, turn_count)
            return next(i for i, a in enumerate(legal) if a["type"] == "END_TURN")

        bot = ab.ArenaBot(end_turn, log=self.fail, queued_captures=self.encoder.queued_village_captures)
        self.assertEqual(bot.decide(scenario()), 3)  # the rider's village capture
        after = scenario()
        after.moves = after.moves[[0, 1, 2]]  # the capture is gone once played
        self.assertEqual(bot.decide(after), 0)       # then the END_TURN the policy chose
        g = bot.games["g1"]
        self.assertEqual((g.deferred_captures, g.turns_ended, g.pending_captures), (1, 1, None))

RIDERS_INTERFACE = Path(__file__).resolve().parent / "data" / "riders8m_action_interface.json"


@unittest.skipUnless(os.environ.get("POLYVISION_RUN_JAVA_TESTS") == "1", "requires the local Java gateway")
class EncodeRidersInterface(EnvParity, unittest.TestCase):
    """The riders 8M checkpoint's interface (from its .action_interface.json, weights not needed): unit status,
    every wrapper rule off, the extra action families."""
    PARITY_STEPS = 150

    @classmethod
    def setUpClass(cls):
        saved = dict(os.environ)
        cls.addClassCleanup(lambda: (os.environ.clear(), os.environ.update(saved)))
        cls.meta = json.loads(RIDERS_INTERFACE.read_text())
        cls.encoder = ab.PolicyEncoder(None, agent=UniformAgent(), meta=cls.meta)  # validates the interface
        cls.addClassCleanup(cls.encoder.close)

    def test_interface_is_the_checkpoints(self):
        e = self.encoder
        self.assertTrue(e.unit_status)
        self.assertEqual(len(e.rules_off), 6)
        self.assertIn("BUILD_ROAD", e.extra_actions)
        self.assertEqual(e.wrapper.observation_space.shape, (int(self.meta["observation_dim"]),))
        self.assertEqual(int(e.wrapper.action_space.n), int(self.meta["action_space_n"]))

    def test_extra_moves_get_ids_in_the_checkpoints_catalog(self):
        tr = ab.translate(extra_moves_scenario(), turn_count=3)
        vec, ids, valid, feats, id_to_raw = self.encoder.encode(tr.obs, tr.legal, 3)
        offered = {tr.legal[id_to_raw[int(g)]]["type"] for g in ids[valid]}
        # BREAK_PEACE needs a treaty in the observation, BURN_FOREST and DESTROY are city actions our mask checks
        # against the city; every family the move list can carry must at least get a global id.
        _mask, id_to_raw_all, diag = self.encoder.wrapper._build_action_mask_and_mapping(tr.legal, obs=tr.obs)
        mapped = {tr.legal[r]["type"] for r in id_to_raw_all.values()}
        for t in ("BUILD_ROAD", "BURN_FOREST", "DESTROY", "DISBAND", "HEAL_OTHERS", "MAKE_VETERAN", "CONVERT"):
            self.assertIn(t, mapped, diag)
        self.assertIn("END_TURN", offered)

    def test_clear_and_grow_forest_get_ids_in_the_checkpoints_catalog(self):
        turn = extra_moves_scenario()
        turn.moves = np.array([move("EndTurn"), move("ClearForest", -1, tile(1, 1), -1, 0),
                               move("GrowForest", -1, tile(2, 1), -1, 5)], dtype=np.int32)
        tr = ab.translate(turn, turn_count=3)
        _mask, id_to_raw_all, diag = self.encoder.wrapper._build_action_mask_and_mapping(tr.legal, obs=tr.obs)
        mapped = {tr.legal[r]["type"] for r in id_to_raw_all.values()}
        self.assertIn("CLEAR_FOREST", mapped, diag)
        self.assertIn("GROW_FOREST", mapped, diag)

    def test_attack_outcome_reaches_the_features_and_unit_status_the_observation(self):
        turn = scenario()
        turn.previews[2] = (1, -1, 0, 5)  # our warrior's attack kills
        tr = ab.translate(turn, turn_count=3)
        vec, ids, valid, feats, id_to_raw = self.encoder.encode(tr.obs, tr.legal, 3)
        base = len(type(self.encoder.wrapper).LEGAL_ACTION_FEATURE_NAMES)
        slot = next(s for s in np.flatnonzero(valid) if tr.legal[id_to_raw[int(ids[s])]]["type"] == "ATTACK")
        np.testing.assert_allclose(feats[slot, base:base + 4], [0.8, 0.0, 1.0, 0.0])  # no defence output: the kill is the 8 HP it takes
        plain = ab.translate(scenario(), turn_count=3)
        plain_vec = self.encoder.encode(plain.obs, plain.legal, 3)[0]
        np.testing.assert_array_equal(vec, plain_vec)  # previews change features only
        for u in plain.obs["unit"].values():
            u["currentHP"] = 1
        self.assertFalse(np.array_equal(self.encoder.encode(plain.obs, plain.legal, 3)[0], plain_vec))



def random_composed_agent(meta, wrapper):
    """The riders checkpoint's network with untrained weights (no weights file needed)."""
    from py_rl.cleanrl.cleanrl.agent_factory import make_agent

    adapter = SimpleNamespace(single_observation_space=wrapper.observation_space, single_action_space=wrapper.action_space)
    return make_agent(adapter, network_arch=meta["network_arch"], actor_mode=meta["actor_mode"],
                      max_legal_actions=int(meta["max_legal_actions"]),
                      legal_action_feature_dim=int(meta["legal_action_feature_dim"])).eval()


@unittest.skipUnless(os.environ.get("POLYVISION_RUN_JAVA_TESTS") == "1", "requires the local Java gateway")
class LargerBoards(unittest.TestCase):
    """The riders interface on boards above 11x11, with the riders network's architecture (untrained weights)."""

    @classmethod
    def setUpClass(cls):
        import torch

        torch.manual_seed(0)
        saved = dict(os.environ)
        cls.addClassCleanup(lambda: (os.environ.clear(), os.environ.update(saved)))
        cls.meta = json.loads(RIDERS_INTERFACE.read_text())
        cls.encoder = ab.PolicyEncoder(None, agent=UniformAgent(), meta=cls.meta)
        cls.addClassCleanup(cls.encoder.close)
        cls.encoder.agent = random_composed_agent(cls.meta, cls.encoder.wrapper)

    def test_sized_policy_is_the_agent_on_11x11(self):
        import torch

        tr = ab.translate(scenario(), turn_count=3)
        vec, ids, valid, feats, _ = self.encoder.encode(tr.obs, tr.legal, 3)
        own = self.encoder.logits(11, vec, ids, valid, feats)
        sized = ab.SizedPolicy(self.encoder.agent, 11, int(self.encoder.wrapper.action_space.n),
                               self.encoder.extra_actions, torch.device("cpu"))
        with torch.inference_mode():
            out = sized.logits(torch.as_tensor(vec).reshape(1, -1), torch.as_tensor(ids, dtype=torch.long).reshape(1, -1),
                               torch.as_tensor(valid).reshape(1, -1), torch.as_tensor(feats).unsqueeze(0))[0].numpy()
        out = out[valid] - np.log(np.exp(out[valid].astype(np.float64)).sum())  # Categorical normalises its logits
        np.testing.assert_allclose(out, own[valid], rtol=0, atol=1e-5)
        self.assertEqual(int(np.argmax(out)), int(np.argmax(own[valid])))

    def test_larger_boards_encode_and_play(self):
        for n in (14, 30):
            self.assertTrue(self.encoder.supports_size(n))
            tr = ab.translate(sized_turn(n), turn_count=3)
            vec, ids, valid, feats, id_to_raw = self.encoder.encode(tr.obs, tr.legal, 3)
            w = self.encoder.wrapper_for(n)
            self.assertEqual(vec.shape, w.observation_space.shape)
            c = self.encoder.agent.spatial_channels
            self.assertEqual(vec.shape[0] - c * n * n, self.encoder.wrapper.observation_space.shape[0] - c * 121)
            offered = {tr.legal[id_to_raw[int(g)]]["type"] for g in ids[valid]}
            self.assertTrue({"END_TURN", "MOVE", "ATTACK", "SPAWN", "RESEARCH_TECH"} <= offered, offered)
            logits = self.encoder.logits(n, vec, ids, valid, feats)
            self.assertTrue(np.isfinite(logits[valid]).all())
            self.assertIn(self.encoder.choose(tr.obs, tr.legal, 3), range(len(tr.legal)))

    def test_other_architectures_leave_larger_boards_to_the_heuristic(self):
        enc = SimpleNamespace(meta={"network_arch": "mlp"}, agent=None)
        self.assertTrue(ab.PolicyEncoder.supports_size(enc, 11))
        self.assertFalse(ab.PolicyEncoder.supports_size(enc, 14))


# --- monuments (POLYVISION_POLYBOTS_MONUMENTS=1, CHANGELOG 121) ---------------------------------------------------

MONUMENT_NAMES = ("ALTAR_OF_PEACE", "EMPERORS_TOMB", "EYE_OF_GOD", "GATE_OF_POWER", "GRAND_BAZAR", "PARK_OF_FORTUNE",
                  "TOWER_OF_WISDOM")
POLYBOTS_ENV = {"POLYVISION_ENGINE": "polybots", "POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1"}


def monument_scenario():
    """scenario() with a Gate of Power (27) built at (1, 1) in our territory; row 12 offers improvement 23 at (1, 3)."""
    turn = scenario()
    turn.tiles = turn.tiles.copy()
    turn.tiles[TILE_PLANES.index("improvement"), tile(1, 1)] = 27
    return turn


class Monuments(unittest.TestCase):
    def setUp(self):
        patcher = unittest.mock.patch.dict(os.environ, {"POLYVISION_POLYBOTS_MONUMENTS": ""})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_table_is_a_one_to_one_map_of_the_seven_monuments(self):
        self.assertEqual(sorted(ab.MONUMENT_TO_BUILDING), list(range(23, 30)))
        self.assertEqual(sorted(ab.MONUMENT_TO_BUILDING.values()), list(MONUMENT_NAMES))
        self.assertTrue(set(MONUMENT_NAMES) <= set(ab.SUPPORTED_BUILDINGS))
        self.assertTrue(set(ab.IMPROVEMENT_TO_BUILDING).isdisjoint(ab.MONUMENT_TO_BUILDING))  # off by default
        self.assertEqual((ab.MONUMENT_TO_BUILDING[27], ab.MONUMENT_TO_BUILDING[28], ab.MONUMENT_TO_BUILDING[29]),
                         ("GATE_OF_POWER", "PARK_OF_FORTUNE", "EYE_OF_GOD"))  # what the engine shows (RealEngine below)

    def test_off_by_default_nothing_changes(self):
        tr = ab.translate(monument_scenario())
        self.assertNotIn(12, tr.arena_index)
        self.assertEqual(tr.unmapped.get("Build"), 1)
        self.assertEqual(tr.obs["board"]["building"][1][1], -1)
        self.assertEqual(tr.notes.get("improvement_27"), 1)
        self.assertEqual(ab.translate(monument_scenario(), monuments=False).arena_index, tr.arena_index)

    def test_flag_offers_the_build_and_shows_the_building(self):
        tr = ab.translate(monument_scenario(), monuments=True)
        by_index = dict(zip(tr.arena_index, tr.legal))
        a = by_index[12]
        self.assertEqual((a["type"], a["building_type"], a["star_cost"], a["target_x"], a["target_y"], a["city_id"]),
                         ("BUILD", "ALTAR_OF_PEACE", 20, 1, 3, ab.city_id_at(2, 2, N)))
        self.assertNotIn("Build", tr.unmapped)
        self.assertEqual(tr.obs["board"]["building"][1][1], ab.SUPPORTED_BUILDINGS.index("GATE_OF_POWER"))
        self.assertNotIn("improvement_27", tr.notes)
        # everything else is what the translation without monuments gives
        off = ab.translate(monument_scenario())
        self.assertEqual([i for i in tr.arena_index if i != 12], off.arena_index)

    def test_the_environment_variable_decides_by_default(self):
        with unittest.mock.patch.dict(os.environ, {**POLYBOTS_ENV, "POLYVISION_POLYBOTS_MONUMENTS": "1"}):
            self.assertTrue(ab.monuments_enabled())
            self.assertIn(12, ab.translate(monument_scenario()).arena_index)
            self.assertNotIn(12, ab.translate(monument_scenario(), monuments=False).arena_index)
        with unittest.mock.patch.dict(os.environ, {"POLYVISION_POLYBOTS_MONUMENTS": "yes"}):
            with self.assertRaises(ValueError):
                ab.translate(monument_scenario())
        with unittest.mock.patch.dict(os.environ, {"POLYVISION_ENGINE": "tribes", "POLYVISION_POLYBOTS_MONUMENTS": "1"}):
            with self.assertRaises(ValueError):
                ab.monuments_enabled()

    def test_version_suffix_follows_the_engine_marker(self):
        from pol_env.Tribes.py import polybots_env as pe

        base = "combat_v5_x+unit_status_v1+wrapper_rules_off_unit2_backtrack+rules_polytopia_2_15_r2"
        on = pe.polybots_environment_version(base, monuments=True)
        self.assertEqual(on, "combat_v5_x+unit_status_v1" + pe.VERSION_MARKER + "+monuments_v1"
                         "+wrapper_rules_off_unit2_backtrack+rules_polytopia_2_15_r2")
        self.assertEqual(pe.polybots_environment_version(on, monuments=True), on)  # loading back keeps it
        off = pe.polybots_environment_version(on, monuments=False)
        self.assertEqual(off, pe.polybots_environment_version(base, monuments=False))
        self.assertEqual(pe.without_monuments_version(on), off)
        with unittest.mock.patch.dict(os.environ, {**POLYBOTS_ENV, "POLYVISION_POLYBOTS_MONUMENTS": "1"}):
            self.assertEqual(pe.polybots_environment_version(base), on)
        self.assertEqual(pe.polybots_environment_version(base), off)

    def test_checkpoint_interface_carries_monuments_and_a_warm_start_may_add_them(self):
        from pol_env.Tribes.py import polybots_env as pe
        from pol_env.Tribes.py.environment_contract import MONUMENTS_ENV_VAR

        old = {"phase1_environment_version": "combat_v5_x" + pe.VERSION_MARKER + "+rules_polytopia_2_15_r2"}
        new = {"phase1_environment_version": "combat_v5_x" + pe.VERSION_MARKER + "+monuments_v1+rules_polytopia_2_15_r2"}
        self.assertEqual(pe.checkpoint_interface(old)[MONUMENTS_ENV_VAR], "0")
        self.assertEqual(pe.checkpoint_interface(new)[MONUMENTS_ENV_VAR], "1")
        quiet = contextlib.redirect_stdout(io.StringIO())
        with quiet:
            env = {}
            pe.use_checkpoint_interface(new, environ=env)  # the bot / an evaluator: set from the checkpoint
            self.assertEqual(env[MONUMENTS_ENV_VAR], "1")
            env = {}
            pe.use_checkpoint_interface(old, environ=env)
            self.assertEqual(env[MONUMENTS_ENV_VAR], "0")
            with self.assertRaises(SystemExit):  # an old checkpoint is never evaluated with monuments
                pe.use_checkpoint_interface(old, environ={MONUMENTS_ENV_VAR: "1"})
            with self.assertRaises(SystemExit):  # nor a monuments checkpoint without them
                pe.use_checkpoint_interface(new, environ={MONUMENTS_ENV_VAR: "0"})
            env = {MONUMENTS_ENV_VAR: "1"}
            wanted = pe.use_checkpoint_interface(old, environ=env, growable=(MONUMENTS_ENV_VAR,))  # --init-from
            self.assertEqual((env[MONUMENTS_ENV_VAR], wanted[MONUMENTS_ENV_VAR]), ("1", "1"))

    def test_ppo_warm_start_lists_monuments_as_growable_and_init_from_keeps_the_critic(self):
        from py_rl.cleanrl.cleanrl import init_from

        src = (ROOT / "py_rl/cleanrl/cleanrl/ppo.py").read_text()
        start = src.index("def _polybots_interface_from_init")
        self.assertIn("MONUMENTS_ENV_VAR", src[start:src.index("\ndef ", start + 10)])
        v = "combat_v5_x+polybots_r124_v1+rules_polytopia_2_15_r2"
        self.assertEqual(init_from._reward_version(v.replace("_v1+", "_v1+monuments_v1+", 1)), init_from._reward_version(v))

    def test_turn_memo_key_depends_on_the_flag(self):
        from pol_env.Tribes.py import polybots_env as pe

        turn = monument_scenario()
        off = pe._turn_key(turn, 3)
        with unittest.mock.patch.dict(os.environ, {**POLYBOTS_ENV, "POLYVISION_POLYBOTS_MONUMENTS": "1"}):
            self.assertNotEqual(pe._turn_key(turn, 3), off)

    def test_old_snapshot_is_never_offered_a_monument_build(self):
        from pol_env.Tribes.py import polybots_env as pe

        # catalog stand-in: BUILD block at 100, 4 tiles, buildings sorted as the wrapper's catalog sorts them
        names = sorted(ab.SUPPORTED_BUILDINGS)
        cat = SimpleNamespace(total_size=100 + 4 * len(names) + 10, offsets={"BUILD": 100}, n_tiles=4,
                              building_to_idx={k: i for i, k in enumerate(names)})
        wrapper = SimpleNamespace(_catalog=cat)
        mask = pe.monument_build_mask(wrapper)
        self.assertEqual(int(mask.sum()), 7 * 4)
        gate = 100 + names.index("GATE_OF_POWER") * 4 + 2
        farm = 100 + names.index("FARM") * 4 + 2
        self.assertTrue(mask[gate])
        self.assertFalse(mask[farm] or mask[:100].any())
        snap = pe.hide_monument_builds(SimpleNamespace(id_map=None), wrapper)
        ids, keep = snap.id_map(np.array([0, gate, farm, 0]))
        np.testing.assert_array_equal(ids, [0, gate, farm, 0])
        np.testing.assert_array_equal(keep, [True, False, True, True])
        # on top of a snapshot's own id map (fewer extra action families)
        inner = SimpleNamespace(id_map=lambda run: (np.asarray(run) + 1, np.asarray(run) != farm))
        ids, keep = pe.hide_monument_builds(inner, wrapper).id_map(np.array([5, gate, farm]))
        np.testing.assert_array_equal(ids, [6, gate + 1, farm + 1])
        np.testing.assert_array_equal(keep, [True, False, False])


def _engine_and_champion():
    try:
        import importlib.util

        from tools.kevinz_bot import champion

        if importlib.util.find_spec("engine_fast") is None or not champion.weights_path().exists():
            return None
        import engine_fast

        engine_fast.Batch(games=1, size=11)
        return engine_fast
    except Exception:  # noqa: BLE001
        return None


@unittest.skipUnless(_engine_and_champion() is not None, "engine_fast 0.2.0+ and the champion's weights (KEVINZ_BOT_SRC)")
class MonumentsOnTheEngine(unittest.TestCase):
    """A real game (champion self-play, dev seed 3) up to the first legal monument Build: translated with the flag it
    is a BUILD of GATE_OF_POWER (the kill task's counter has just reached 10), without it nothing; played, the engine
    builds it and the building channel shows it. With POLYVISION_RUN_JAVA_TESTS=1 the wrapper's encoder offers it."""

    @classmethod
    def setUpClass(cls):
        from pol_env.Tribes.py import polybots_env as pe
        from tools.kevinz_bot.champion import ChampionSeat, parse_progression, progression_row

        ef = pe.import_engine()
        cls.game = g = pe.EngineGame(pe.make_batch(ef, 11), ef)
        build = int(dict(ef.KINDS)["Build"])
        g.reset(3, [pe.TRIBE_OUMAJI, pe.TRIBE_IMPERIUS], map_preset=1)
        seats = {1: ChampionSeat(sample=True), 2: ChampionSeat(sample=True)}
        for k, v in seats.items():
            v.reset(30 + k)
        cls.found = None
        while g.playing() and min(g.turns_ended.values()) < 20:
            t = g.turn()
            mv = np.asarray(t.moves)
            rows = np.flatnonzero((mv[:, 0] == build) & (mv[:, 3] >= 23) & (mv[:, 3] <= 29))
            if len(rows):
                prog = parse_progression(progression_row(g))
                cls.found = (t, g.mover(), g.turns_ended[g.mover()], int(rows[0]), prog)
                break
            g.play(seats[g.mover()].move_game(g))

    def test_first_monument_is_the_gate_of_power_after_ten_kills(self):
        self.assertIsNotNone(self.found, "no monument offered within 20 turns on dev seed 3")
        t, me, te, row, prog = self.found
        self.assertEqual(int(np.asarray(t.moves)[row, 3]), 27)
        counters = [(int(k), int(done), int(n)) for k, done, n in prog["tasks"] if int(k) > 0 and int(n) >= 0]
        self.assertIn(10, [n for _, done, n in counters if done])

    def test_translated_offered_and_applied(self):
        t, me, te, row, _ = self.found
        self.assertNotIn(row, ab.translate(t, te, monuments=False).arena_index)
        tr = ab.translate(t, te, monuments=True)
        a = tr.legal[tr.arena_index.index(row)]
        self.assertEqual((a["type"], a["building_type"]), ("BUILD", "GATE_OF_POWER"))
        if os.environ.get("POLYVISION_RUN_JAVA_TESTS") == "1":
            self._encoder_offers(t, te, tr, tr.arena_index.index(row))
        g = self.game
        g.play(row)
        self.assertEqual(g.mover(), me)
        after = ab.translate(g.turn(), te, monuments=True)
        self.assertEqual(after.obs["board"]["building"][a["target_x"]][a["target_y"]],
                         ab.SUPPORTED_BUILDINGS.index("GATE_OF_POWER"))

    def _encoder_offers(self, t, te, tr, raw):
        from pol_env.Tribes.py import polybots_env as pe
        from pol_env.Tribes.py import polybots_fast_encoder as fe

        saved = dict(os.environ)
        self.addCleanup(lambda: (os.environ.clear(), os.environ.update(saved)))
        os.environ.update({**POLYBOTS_ENV, "POLYVISION_POLYBOTS_MONUMENTS": "1", "POLYVISION_FOG_MEMORY": "0"})
        encoder = pe.WrapperEncoder(pe.start_tribes_wrapper(max_turns=20, max_legal_actions=512))
        self.addCleanup(encoder.wrapper.close)
        self.assertIn("+monuments_v1", encoder.info_metadata()["phase1_environment_version"])
        enc = encoder.encode(tr.obs, tr.legal, te)
        slots = [s for s in np.flatnonzero(enc.valid) if enc.id_to_raw[int(enc.ids[s])] == raw]
        self.assertEqual(len(slots), 1)
        self.assertTrue(pe.monument_build_mask(encoder.wrapper)[int(enc.ids[slots[0]])])
        with unittest.mock.patch.object(fe, "fast_encoder_enabled", return_value=False):  # fast path == slow path
            slow = encoder.encode(tr.obs, tr.legal, te)
        np.testing.assert_array_equal(slow.vec, enc.vec)
        np.testing.assert_array_equal(slow.ids, enc.ids)
        np.testing.assert_allclose(slow.feats, enc.feats)


if __name__ == "__main__":
    unittest.main()
