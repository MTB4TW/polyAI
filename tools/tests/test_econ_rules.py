"""econ_rules (CHANGELOG 182): Devin's Dec 17 masks, reward terms and stats."""
import unittest
from types import SimpleNamespace

import numpy as np

from pol_env.Tribes.py import econ_rules as er
from pol_env.Tribes.py.polybots_env import Encoded
from tools import arena_bot as ab
from tools.unit_safety import attack_damage

PLANES = ["explored", "terrain", "resource", "improvement", "improvement_level", "owner", "ruling_city", "unit_kind",
          "unit_owner", "unit_health", "unit_veteran", "unit_kills", "city_population", "unit_moved", "unit_attacked"]
SIZE = 7
ME = 1
WARRIOR, RIDER = 2, 3
BONUS_NONE, BONUS_FORTIFIED = 10, 15


def make_view(explored_all=False, **grids):
    tiles = np.zeros((len(PLANES), SIZE * SIZE), dtype=np.int64)
    tiles[PLANES.index("ruling_city")] = -1
    tiles[PLANES.index("explored")] = 1 if explored_all else 0
    for name, cells in grids.items():
        for (x, y), v in cells.items():
            tiles[PLANES.index(name), y * SIZE + x] = v
    return SimpleNamespace(size=SIZE, tiles=tiles, scalars=np.array([ME]),
                           names={"tile_planes": PLANES, "scalar_fields": ["viewer"]})


def attack(src, dst, damage, kills=False, dies=False, retaliation=0):
    return {"type": "ATTACK", "src_x": src[0], "src_y": src[1], "target_x": dst[0], "target_y": dst[1],
            "attack_damage": damage, "attack_kills": kills, "attack_attacker_dies": dies,
            "attack_retaliation": retaliation}


END = {"type": "END_TURN"}


class ExplorerRuleTest(unittest.TestCase):
    def legal(self):
        return [END, {"type": "LEVEL_UP", "levelup_choice": "EXPLORER"},
                {"type": "LEVEL_UP", "levelup_choice": "WORKSHOP"}]

    def test_masked_once_all_four_lighthouses_found(self):
        view = make_view(explored_all=True)
        self.assertEqual(er.lighthouses_found(view), 4)
        self.assertEqual(er.forbidden(view, self.legal(), ("explorer",)).tolist(), [False, True, False])

    def test_allowed_with_a_corner_unexplored(self):
        corners = {(0, 0): 1, (0, SIZE - 1): 1, (SIZE - 1, 0): 1}  # three of four
        view = make_view(explored=corners)
        self.assertEqual(er.lighthouses_found(view), 3)
        self.assertFalse(er.forbidden(view, self.legal(), ("explorer",)).any())

    def test_rule_off_changes_nothing(self):
        self.assertFalse(er.forbidden(make_view(explored_all=True), self.legal(), ()).any())


class SuicideRuleTest(unittest.TestCase):
    def test_attacker_dies_without_killing_is_masked(self):
        legal = [END, attack((1, 1), (2, 2), 3, dies=True), attack((1, 1), (2, 1), 4, kills=True),
                 attack((3, 3), (2, 2), 2)]
        self.assertEqual(er.forbidden(None, legal, ("no_suicide",)).tolist(), [False, True, False, False])

    def test_never_empties_the_position(self):
        legal = [attack((1, 1), (2, 2), 3, dies=True)]  # no END_TURN listed: nothing is masked
        self.assertFalse(er.forbidden(None, legal, er.ALL_RULES).any())


class AttackOrderTest(unittest.TestCase):
    def test_strongest_attacker_first(self):
        # a 10-hp and a 4-hp warrior can both hit the same target: the 10-hp one (more damage) goes first
        legal = [END, attack((1, 1), (2, 2), 4), attack((3, 3), (2, 2), 2), attack((3, 3), (4, 4), 1)]
        out = er.forbidden(None, legal, ("attack_order",))
        self.assertEqual(out.tolist(), [False, False, True, False])  # the weak unit may still hit another target

    def test_kill_outright_when_possible(self):
        legal = [END, attack((1, 1), (2, 2), 6), attack((3, 3), (2, 2), 3, kills=True)]
        self.assertEqual(er.forbidden(None, legal, ("attack_order",)).tolist(), [False, True, False])

    def test_ties_stay_legal(self):
        legal = [END, attack((1, 1), (2, 2), 4), attack((3, 3), (2, 2), 4)]
        self.assertFalse(er.forbidden(None, legal, ("attack_order",)).any())

    def test_suicide_removed_before_ordering(self):
        legal = [END, attack((1, 1), (2, 2), 5, dies=True), attack((3, 3), (2, 2), 3)]
        self.assertEqual(er.forbidden(None, legal, ("no_suicide", "attack_order")).tolist(), [False, True, False])


class KillPlanTest(unittest.TestCase):
    """The engine's battle formula (tools/unit_safety.attack_damage, tested equal to the engine's previews in
    test_unit_safety.py), applied attack after attack."""

    def test_three_warriors_kill_a_defence_boosted_warrior(self):
        hits, hp = [], 10
        while hp > 0:
            hits.append(attack_damage(WARRIOR, 10, 10, WARRIOR, hp, 10, BONUS_FORTIFIED))
            hp -= hits[-1]
        self.assertEqual(len(hits), 3)  # 4, 5, then the kill
        self.assertEqual(sum(hits[:2]), 9)
        self.assertEqual(er.kill_plan([(WARRIOR, 10, 10)] * 3, WARRIOR, 10, 10, BONUS_FORTIFIED), [0, 1, 2])
        self.assertIsNone(er.kill_plan([(WARRIOR, 10, 10)] * 2, WARRIOR, 10, 10, BONUS_FORTIFIED))
        self.assertEqual(er.kill_plan([(RIDER, 10, 10)] * 3, WARRIOR, 10, 10, BONUS_FORTIFIED), [0, 1, 2])

    def test_unboosted_warrior_takes_two(self):
        self.assertEqual(er.kill_plan([(WARRIOR, 10, 10)] * 3, WARRIOR, 10, 10, BONUS_NONE), [0, 1])

    def test_higher_health_attacks_first(self):
        plan = er.kill_plan([(WARRIOR, 4, 10), (WARRIOR, 10, 10), (WARRIOR, 7, 10)], WARRIOR, 10, 10, BONUS_FORTIFIED)
        self.assertEqual(plan[0], 1)
        self.assertEqual(plan[1], 2)


class FilterEncodedTest(unittest.TestCase):
    def test_valid_slots_stay_a_prefix(self):
        legal = [END, attack((1, 1), (2, 2), 3, dies=True), attack((1, 1), (2, 1), 4)]
        enc = Encoded(np.zeros(3, np.float32), np.array([10, 11, 12, 0]), np.array([True, True, True, False]),
                      np.arange(8, dtype=np.float32).reshape(4, 2), {10: 0, 11: 1, 12: 2}, set())
        out = er.filter_encoded(enc, legal, er.forbidden(None, legal, er.ALL_RULES))
        self.assertEqual(out.ids.tolist(), [10, 12, 0, 0])
        self.assertEqual(out.valid.tolist(), [True, True, False, False])
        self.assertEqual(out.feats.tolist(), [[0, 1], [4, 5], [0, 0], [0, 0]])
        self.assertEqual(out.id_to_raw, {10: 0, 12: 2})
        self.assertIs(er.filter_encoded(enc, legal, np.zeros(3, bool)), enc)


def cstate(*cities):
    return {"cities": [{"id": i + 1, "tribe": 0, "x": i, "y": 0, "level": lv, "population": pop}
                       for i, (lv, pop) in enumerate(cities)]}


W = {"hanging_stuck": 0.3, "giant_progress": 0.5, "giant_missed": 1.0, "monument_level3": 2.0,
     "monument_giant": 6.0, "monument_waste": 2.0, "kill_veteran_threat": 1.0, "giant_near_pop": 3.0}


class HangingTest(unittest.TestCase):
    def test_progress(self):
        self.assertEqual([er.level_threshold(lv) for lv in (1, 2, 3, 4, 5, 6)], [0, 2, 5, 9, 14, 20])
        self.assertEqual(er.progress({"level": 3, "population": 7}), 2)
        self.assertEqual(er.progress({"level": 2, "population": 2}), 0)

    def test_stuck_over_the_whole_turn(self):
        start = cstate((3, 7), (2, 3), (2, 2))
        end = cstate((3, 7), (2, 4), (2, 3))  # city 1 hung, city 2 grew but still hangs, city 3 started hanging
        self.assertEqual(er.hanging_stuck(start, end), 2 + 2)
        levelled = cstate((4, 9), (2, 4), (2, 3))
        self.assertEqual(er.hanging_stuck(start, levelled), 2)
        out = er.event_rewards(W, end, None, END, "END_TURN", [], None, start)
        self.assertAlmostEqual(out["hanging_stuck"], -0.3 * 4)


class GiantTest(unittest.TestCase):
    def test_progress_beyond_level4(self):
        self.assertEqual(er.giant_progress(cstate((3, 7), (4, 10)), cstate((4, 9), (4, 12))), 0 + 2)

    def test_missed_when_a_pop_action_is_left(self):
        pre = cstate((4, 12))  # level 4, 2 short of the giant at 14
        farm = {"type": "BUILD", "building_type": "FARM", "city_x": 0, "city_y": 0}
        temple = {"type": "BUILD", "building_type": "TEMPLE", "city_x": 0, "city_y": 0}
        self.assertTrue(er.giant_action_left(pre, [END, farm], None, 3))
        self.assertFalse(er.giant_action_left(pre, [END, temple], None, 3))
        self.assertFalse(er.giant_action_left(cstate((4, 9)), [END, farm], None, 3))  # 5 short: not close
        out = er.event_rewards(W, pre, None, END, "END_TURN", [END, farm], None, pre)
        self.assertEqual(out["giant_missed"], -1.0)

    def test_missed_when_an_unlocking_tech_is_offered(self):
        crops = next(k for k, v in ab.RESOURCE_TO_OURS.items() if v == "CROPS")
        view = make_view(explored_all=True, ruling_city={(1, 0): 0, (0, 0): 0}, resource={(1, 0): crops})
        research = {"type": "RESEARCH_TECH", "tech_type": "FARMING"}
        self.assertTrue(er.giant_action_left(cstate((4, 12)), [END, research], view, 3))
        hunting = {"type": "RESEARCH_TECH", "tech_type": "HUNTING"}
        self.assertFalse(er.giant_action_left(cstate((4, 12)), [END, hunting], view, 3))


class MonumentTest(unittest.TestCase):
    def build(self):
        return {"type": "BUILD", "building_type": "EYE_OF_GOD", "city_x": 0, "city_y": 0}

    def test_valued_by_the_level_reached(self):
        to3 = er.event_rewards(W, cstate((2, 3)), cstate((3, 6)), self.build(), "BUILD", [], None, None)
        giant = er.event_rewards(W, cstate((4, 12)), cstate((5, 15)), self.build(), "BUILD", [], None, None)
        two = er.event_rewards(W, cstate((5, 18)), cstate((6, 21)), self.build(), "BUILD", [], None, None)
        waste = er.event_rewards(W, cstate((3, 5)), cstate((3, 8)), self.build(), "BUILD", [], None, None)
        self.assertEqual(to3["monument_placement"], 2.0)
        self.assertEqual(giant["monument_placement"], 6.0)
        self.assertEqual(two["monument_placement"], 6.0)
        self.assertEqual(waste["monument_placement"], -2.0)
        self.assertGreater(giant["monument_placement"], to3["monument_placement"])


class VeteranThreatTest(unittest.TestCase):
    def test_kill_of_a_unit_on_two_kills(self):
        view = make_view(unit_kills={(2, 2): 2, (3, 3): 1, (4, 4): 2}, unit_veteran={(4, 4): 1})
        hit = lambda x, y: er.event_rewards(W, {}, None, attack((1, 1), (x, y), 10, kills=True), "ATTACK", [], view,
                                            None)
        self.assertEqual(hit(2, 2)["kill_veteran_threat"], 1.0)
        self.assertEqual(hit(3, 3)["kill_veteran_threat"], 0.0)
        self.assertEqual(hit(4, 4)["kill_veteran_threat"], 0.0)  # already a veteran


class StatsTest(unittest.TestCase):
    def test_counts(self):
        s = er.RuleStats()
        view = make_view(explored_all=True)
        s.on_action(view, {"type": "LEVEL_UP", "levelup_choice": "EXPLORER"})
        s.on_action(make_view(), {"type": "LEVEL_UP", "levelup_choice": "EXPLORER"})
        s.on_action(view, attack((1, 1), (2, 2), 3, dies=True))
        s.on_action(view, attack((1, 1), (2, 2), 3, kills=True, dies=False))
        s.on_action(view, {"type": "BUILD", "building_type": "EYE_OF_GOD", "city_x": 0, "city_y": 0},
                    cstate((2, 3)), cstate((3, 6)))
        s.on_action(view, END, cstate((3, 7), (2, 2)), None, cstate((3, 6), (2, 2)))
        v = s.v
        self.assertEqual((v["explorers_taken"], v["explorers_after_lighthouses"]), (2, 1))
        self.assertEqual(v["suicide_attacks"], 1)
        self.assertEqual((v["monuments_built"], v["monument_level3"], v["monument_no_level"]), (1, 1, 0))
        self.assertEqual((v["hanging_city_turns"], v["hanging_stuck_turns"]), (1, 1))
        info = s.end_info()
        self.assertEqual(info["combat_end_raw_suicide_attacks"], 1.0)

    def test_parse_rules(self):
        self.assertEqual(er.parse_rules("1"), er.ALL_RULES)
        self.assertEqual(er.parse_rules(""), ())
        self.assertEqual(er.parse_rules("attack_order,explorer"), ("explorer", "attack_order"))
        with self.assertRaises(ValueError):
            er.parse_rules("nope")


def battle_view(units):
    """units: {(x, y): (owner, kind, hp, kills)}."""
    g = {"unit_owner": {}, "unit_kind": {}, "unit_health": {}, "unit_kills": {}}
    for xy, (owner, kind, hp, kills) in units.items():
        g["unit_owner"][xy], g["unit_kind"][xy], g["unit_health"][xy], g["unit_kills"][xy] = owner, kind, hp, kills
    return make_view(explored_all=True, **g)


def real_attack(view, src, dst, bonus):
    """An ATTACK row whose preview numbers are the battle formula's (as the engine's preview gives them)."""
    p = ab.planes(view)
    k, hp = int(p["unit_kind"][src]), int(p["unit_health"][src])
    dk, dhp = int(p["unit_kind"][dst]), int(p["unit_health"][dst])
    d = attack_damage(k, hp, 10, dk, dhp, 10, bonus)
    return attack(src, dst, d, kills=d >= dhp)


class VeteranRuleTest(unittest.TestCase):
    ENEMY = 2

    def test_near_veteran_takes_the_kill(self):
        # target warrior on 3 hp: both of ours kill it; the one on 2 kills must take it
        view = battle_view({(1, 1): (ME, RIDER, 10, 0), (1, 3): (ME, RIDER, 10, 2), (2, 2): (self.ENEMY, WARRIOR, 3, 0)})
        legal = [END, real_attack(view, (1, 1), (2, 2), BONUS_NONE), real_attack(view, (1, 3), (2, 2), BONUS_NONE)]
        self.assertTrue(legal[1]["attack_kills"] and legal[2]["attack_kills"])
        out = er.forbidden(view, legal, er.ALL_RULES)
        self.assertEqual(out.tolist(), [False, True, False])
        self.assertFalse(er.forbidden(view, legal, ("attack_order",)).any())  # without the rule both may

    def test_higher_health_softens_then_the_near_veteran_finishes(self):
        # a defence-boosted warrior on 7 hp: neither rider kills it alone; the 0-kill rider's hit leaves it where the
        # 2-kill rider's hit (battle formula at the lowered health) kills it
        view = battle_view({(1, 1): (ME, RIDER, 10, 0), (1, 3): (ME, RIDER, 10, 2), (2, 2): (self.ENEMY, WARRIOR, 7, 0)})
        legal = [END, real_attack(view, (1, 1), (2, 2), BONUS_FORTIFIED),
                 real_attack(view, (1, 3), (2, 2), BONUS_FORTIFIED)]
        self.assertFalse(legal[1]["attack_kills"] or legal[2]["attack_kills"])
        first = legal[1]["attack_damage"]
        follow = attack_damage(RIDER, 10, 10, WARRIOR, 7 - first, 10, BONUS_FORTIFIED)
        self.assertGreaterEqual(follow, 7 - first)  # the softened target dies to the near-veteran's hit
        self.assertEqual(er.defence_bonus(view, legal[1]), BONUS_FORTIFIED)
        out = er.forbidden(view, legal, er.ALL_RULES)
        self.assertEqual(out.tolist(), [False, False, True])  # the 0-kill rider goes first, the veteran waits

    def test_no_softening_plan_falls_back_to_attack_order(self):
        view = battle_view({(1, 1): (ME, WARRIOR, 4, 0), (1, 3): (ME, WARRIOR, 10, 2), (2, 2): (self.ENEMY, WARRIOR, 10, 0)})
        legal = [END, real_attack(view, (1, 1), (2, 2), BONUS_FORTIFIED),
                 real_attack(view, (1, 3), (2, 2), BONUS_FORTIFIED)]
        out = er.forbidden(view, legal, er.ALL_RULES)
        self.assertEqual(out.tolist(), [False, True, False])  # strongest first: the 10-hp near-veteran

    def test_kill_promotes_reward_and_stats(self):
        view = battle_view({(1, 3): (ME, RIDER, 10, 2), (2, 2): (self.ENEMY, WARRIOR, 3, 0)})
        a = real_attack(view, (1, 3), (2, 2), BONUS_NONE)
        w = dict(W, kill_promotes=1.5)
        self.assertEqual(er.event_rewards(w, {}, None, a, "ATTACK", [], view, None)["kill_promotes"], 1.5)
        s = er.RuleStats()
        s.on_action(view, a)
        s.on_action(view, {"type": "MAKE_VETERAN", "src_x": 1, "src_y": 3})
        self.assertEqual((s.v["promoting_kills"], s.v["promotions"], s.v["promotions_RIDER"]), (1, 1, 1))


class SafeHealTest(unittest.TestCase):
    def setUp(self):
        from tools import unit_safety
        self._orig = unit_safety.threat_map
        unit_safety.threat_map = lambda view: SimpleNamespace(threatened=lambda x, y: (x, y) == (5, 5),
                                                              attackers=[], cover=None,
                                                              damage=lambda *a, **k: 99, bonus=lambda *a, **k: 10)

    def tearDown(self):
        from tools import unit_safety
        unit_safety.threat_map = self._orig

    def test_damaged_idle_safe_units_heal(self):
        view = make_view(explored_all=True,
                         unit_owner={(1, 1): ME, (2, 2): ME, (3, 3): ME, (4, 4): ME, (5, 5): ME},
                         unit_kind={(1, 1): WARRIOR, (2, 2): WARRIOR, (3, 3): WARRIOR, (4, 4): WARRIOR,
                                    (5, 5): WARRIOR},
                         unit_health={(1, 1): 5, (2, 2): 9, (3, 3): 10, (4, 4): 5, (5, 5): 5},
                         owner={(1, 1): ME}, unit_moved={(4, 4): 1})
        # (1,1) own territory +4; (2,2) elsewhere, 1 short of full; (3,3) full; (4,4) moved; (5,5) in enemy reach
        self.assertEqual(sorted(er.safe_healers(view)), [(1, 1, 4), (2, 2, 1)])
        w = dict(W, safe_heal=0.25)
        self.assertEqual(er.event_rewards(w, {}, None, END, "END_TURN", [], view, None)["safe_heal"], 1.25)

    def heal_view(self):
        return make_view(explored_all=True, unit_owner={(1, 1): ME, (5, 5): ME, (6, 6): ME},
                         unit_kind={(1, 1): WARRIOR, (5, 5): WARRIOR, (6, 6): WARRIOR},
                         unit_health={(1, 1): 5, (5, 5): 5, (6, 6): 10},
                         improvement={(2, 1): ab.IMPROVEMENT_CITY}, owner={(1, 1): ME, (2, 1): 2})

    def move(self, sx, sy, tx, ty):
        return {"type": "MOVE", "src_x": sx, "src_y": sy, "target_x": tx, "target_y": ty}

    def test_moving_a_safe_healer_forfeits_its_heal(self):
        view, w = self.heal_view(), dict(W, safe_heal=0.25)
        rew = lambda a: er.event_rewards(w, {}, None, a, "MOVE", [], view, None)["safe_heal"]
        self.assertEqual(rew(self.move(1, 1, 1, 2)), -1.0)  # 4 HP of healing in our territory given up
        self.assertEqual(rew(self.move(5, 5, 5, 6)), 0.0)   # in enemy reach: it would not heal anyway
        self.assertEqual(rew(self.move(6, 6, 6, 7)), 0.0)   # full health
        self.assertEqual(rew(self.move(1, 1, 2, 1)), 0.0)   # onto an enemy city: a capture, not a forfeit
        s = er.RuleStats()
        s.on_action(view, self.move(1, 1, 1, 2))
        s.on_action(view, self.move(6, 6, 6, 7))
        self.assertEqual(s.v["heal_forfeit_moves"], 1)


class SiegePriorityTest(unittest.TestCase):
    """A damaged unit in reach still heals if it cannot be killed and every enemy in reach can hit our sieging unit."""

    def view(self):
        return make_view(explored_all=True, unit_owner={(1, 1): ME, (4, 4): ME, (3, 3): 2},
                         unit_kind={(1, 1): WARRIOR, (4, 4): WARRIOR, (3, 3): WARRIOR},
                         unit_health={(1, 1): 6, (4, 4): 10, (3, 3): 10},
                         improvement={(4, 4): ab.IMPROVEMENT_CITY}, owner={(4, 4): 2})

    def threat(self, covers_siege, lethal=False):
        cover = np.zeros((1, SIZE, SIZE), bool)
        cover[0, 1, 1] = True
        cover[0, 4, 4] = covers_siege
        dmg = 6 if lethal else 3
        return SimpleNamespace(attackers=[object()], cover=cover, threatened=lambda x, y: bool(cover[0, x, y]),
                               damage=lambda *a, **k: dmg, bonus=lambda *a, **k: 10)

    def run_with(self, threat):
        from tools import unit_safety
        orig = (unit_safety.threat_map, unit_safety.lethal_for)
        unit_safety.threat_map = lambda view: threat
        unit_safety.lethal_for = lambda u, t, x=None, y=None: t.damage() >= u.hp
        try:
            return er.safe_healers(self.view())
        finally:
            unit_safety.threat_map, unit_safety.lethal_for = orig

    def test_enemy_prefers_the_siege(self):
        self.assertEqual(self.run_with(self.threat(covers_siege=True)), [(1, 1, 2)])

    def test_no_siege_in_reach(self):
        self.assertEqual(self.run_with(self.threat(covers_siege=False)), [])

    def test_killable_unit_never_counts(self):
        self.assertEqual(self.run_with(self.threat(covers_siege=True, lethal=True)), [])


class MindbenderTest(unittest.TestCase):
    """Item 9: no ending a turn where an enemy mind bender converts the unit next turn (no dash: adjacent only)."""
    MB = ab.UNIT_MIND_BENDER
    W9 = dict(W, mindbender_reach=1.0)

    def view(self, units):
        return battle_view({xy: (o, k, 10, 0) for xy, (o, k) in units.items()})

    def penalty(self, view):
        return er.event_rewards(self.W9, {}, None, END, "END_TURN", [], view, None)["mindbender_reach"]

    def test_unit_next_to_a_live_mindbender_is_penalised(self):
        view = self.view({(3, 3): (2, self.MB), (4, 4): (ME, WARRIOR), (2, 3): (ME, RIDER), (5, 5): (ME, WARRIOR)})
        self.assertEqual(er.in_mindbender_reach(view), [(2, 3), (4, 4)])  # (5, 5) is two tiles away
        self.assertEqual(self.penalty(view), -2.0)

    def test_mindbender_killed_first_is_not(self):
        # the warrior killed the mind bender and stepped into its tile: no mind bender left in the view
        view = self.view({(3, 3): (ME, WARRIOR), (4, 4): (ME, WARRIOR)})
        self.assertEqual(self.penalty(view), 0.0)

    def test_rider_hits_and_escapes_is_not(self):
        # the rider attacked from (4, 4), then escaped to (5, 6): two tiles from the surviving mind bender
        view = self.view({(3, 3): (2, self.MB), (5, 6): (ME, RIDER)})
        self.assertEqual(self.penalty(view), 0.0)

    def test_stats_count_reach_and_conversions(self):
        s = er.RuleStats()
        before = self.view({(3, 3): (2, self.MB), (4, 4): (ME, WARRIOR), (0, 0): (ME, RIDER)})
        s.on_action(before, END, {"cities": []}, None, None)
        after = self.view({(3, 3): (2, self.MB), (4, 4): (2, WARRIOR), (0, 0): (ME, RIDER)})  # converted
        s.on_action(after, {"type": "MOVE"})
        self.assertEqual((s.v["mindbender_reach_units"], s.v["units_converted"]), (1, 1))

    def test_same_kind_kill_out_of_reach_is_not_a_conversion(self):
        # an enemy rider killed our rider at (0, 0) and moved onto its tile; no mind bender was next to it
        s = er.RuleStats()
        before = self.view({(3, 3): (2, self.MB), (0, 0): (ME, RIDER)})
        s.on_action(before, END, {"cities": []}, None, None)
        after = self.view({(3, 3): (2, self.MB), (0, 0): (2, RIDER)})
        s.on_action(after, {"type": "MOVE"})
        self.assertEqual(s.v["units_converted"], 0)


if __name__ == "__main__":
    unittest.main()
