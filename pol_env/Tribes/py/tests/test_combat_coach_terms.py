"""Coaching reward terms (CHANGELOG 120): unit_exposed, exposed_loss, organization_first, wasted_harvest, city_level,
train_rider_max_turn and POLYVISION_COMBAT_REWARD_OVERRIDES. Pure functions and the reward hosts; no JVM, no engine."""
import os
import subprocess
import unittest
from pathlib import Path

from pol_env.Tribes.py import combat_shaping as cs
from pol_env.Tribes.py.register_env import TribesGymWrapper

REPO = Path(__file__).resolve().parents[4]


def unit(uid, tribe, kind, x, y, hp=10, max_hp=10, mov=1, rng=1, cost=2):
    return {"id": uid, "tribe": tribe, "type": kind, "x": x, "y": y, "hp": hp, "maxHp": max_hp,
            "mov": mov, "range": rng, "cost": cost}


def rider(uid, tribe, x, y, hp=10):
    return unit(uid, tribe, "RIDER", x, y, hp=hp, mov=2, cost=3)


def city(cid, tribe, x, y, level=1, progress=0, wall=False):
    return {"id": cid, "tribe": tribe, "x": x, "y": y, "capital": False, "level": level, "population": 9,
            "populationNeed": level + 1, "progress": progress, "wall": wall}


def state(units, cities=(), size=11, my_cities=None):
    cities = list(cities)
    n0 = sum(1 for c in cities if c["tribe"] == 0) if my_cities is None else my_cities
    return {"size": size, "tick": 0, "units": list(units), "cities": cities,
            "tileCity": [[-1] * size for _ in range(size)], "road": [[False] * size for _ in range(size)],
            "tribes": {"0": {"cities": n0, "score": 0, "kills": 0},
                       "1": {"cities": sum(1 for c in cities if c["tribe"] == 1), "score": 0, "kills": 0}}}


def obs_with_units(units, stars=0):
    return {"unit": {str(u["id"]): {"x": u["x"], "y": u["y"], "tribeId": u["tribe"]} for u in units},
            "tribes": {"0": {"star": stars}}}


def wrapper(**weights):
    w = TribesGymWrapper.__new__(TribesGymWrapper)
    env = {f"POLYVISION_COMBAT_REWARD_{k.upper()}": str(v) for k, v in weights.items()}
    w._combat_reward_weights = TribesGymWrapper._load_combat_reward_weights(env)
    w._turn_count = 0
    w._combat_turn_start_state = None
    w._combat_reset_turn_trackers()
    return w


class DamageAndThreatTests(unittest.TestCase):
    def test_damage_formula_matches_the_game(self):
        # warrior (2/2) on a full rider (def 1): 2/(2+1) * 2 * 4.5 = 6
        self.assertEqual(cs.attack_damage(unit(1, 1, "WARRIOR", 0, 0), rider(2, 0, 0, 1)), 6)
        # swordsman (3) on a rider: 3/(3+1) * 3 * 4.5 = 10.1 -> 10, a kill
        self.assertEqual(cs.attack_damage(unit(1, 1, "SWORDMAN", 0, 0, hp=15, max_hp=15), rider(2, 0, 0, 1)), 10)
        # warrior on a warrior: 2/(2+2) * 9 = 4.5 -> 5 (rounds half up)
        self.assertEqual(cs.attack_damage(unit(1, 1, "WARRIOR", 0, 0), unit(2, 0, "WARRIOR", 0, 1)), 5)
        # city defence bonus 1.5: 2/(2+3) * 9 = 3.6 -> 4
        self.assertEqual(cs.attack_damage(unit(1, 1, "WARRIOR", 0, 0), unit(2, 0, "WARRIOR", 0, 1), defence_bonus=1.5), 4)
        # a mind bender does no damage
        self.assertEqual(cs.attack_damage(unit(1, 1, "MIND_BENDER", 0, 0), rider(2, 0, 0, 1)), 0)

    def test_two_warriors_kill_a_rider_one_does_not(self):
        target = rider(1, 0, 5, 5)
        one = state([target, unit(2, 1, "WARRIOR", 5, 7)])
        two = state([target, unit(2, 1, "WARRIOR", 5, 7), unit(3, 1, "WARRIOR", 7, 5)])
        self.assertFalse(cs.killable_next_turn(one, 0, target))
        self.assertTrue(cs.killable_next_turn(two, 0, target))

    def test_reach_is_movement_plus_range(self):
        target = rider(1, 0, 5, 5, hp=5)
        self.assertTrue(cs.killable_next_turn(state([target, unit(2, 1, "WARRIOR", 5, 7)]), 0, target))  # 2 = 1 + 1
        self.assertFalse(cs.killable_next_turn(state([target, unit(2, 1, "WARRIOR", 5, 8)]), 0, target))  # 3
        self.assertTrue(cs.killable_next_turn(state([target, rider(2, 1, 5, 8)]), 0, target))  # rider: 2 + 1
        self.assertTrue(cs.killable_next_turn(state([target, unit(2, 1, "ARCHER", 5, 8, rng=2)]), 0, target))

    def test_hidden_enemies_do_not_count(self):
        target = rider(1, 0, 5, 5)
        s = state([target, unit(2, 1, "WARRIOR", 5, 7), unit(3, 1, "WARRIOR", 7, 5)])
        self.assertTrue(cs.killable_next_turn(s, 0, target, visible_tiles=None))
        self.assertFalse(cs.killable_next_turn(s, 0, target, visible_tiles={(5, 7)}))
        self.assertEqual(cs.visible_enemy_tiles(obs_with_units([target, s["units"][1]])), {(5, 7)})
        self.assertIsNone(cs.visible_enemy_tiles({}))

    def test_cities_protect(self):
        target = unit(1, 0, "WARRIOR", 5, 5)
        foes = [unit(2, 1, "WARRIOR", 5, 7), unit(3, 1, "WARRIOR", 7, 5)]
        # open field: 5, then at 5 hp 2/(2+1) * 9 = 6: dead
        self.assertTrue(cs.killable_next_turn(state([target] + foes), 0, target))
        # in our city (x1.5): 2/(2+3) * 9 = 3.6 -> 4, then at 6 hp 2/(2+1.8) * 9 = 4.7 -> 5: 9 < 10, alive
        self.assertFalse(cs.killable_next_turn(state([target] + foes, [city(50, 0, 5, 5)]), 0, target))
        self.assertFalse(cs.killable_next_turn(state([target] + foes, [city(50, 0, 5, 5, wall=True)]), 0, target))
        # an enemy city gives us no bonus
        self.assertTrue(cs.killable_next_turn(state([target] + foes, [city(50, 1, 5, 5)]), 0, target))

    def test_exposed_cost_weights_by_cost(self):
        r = rider(1, 0, 5, 5)
        giant = unit(4, 0, "SUPERUNIT", 1, 1, hp=40, max_hp=40, cost=10)
        s = state([r, giant, unit(2, 1, "WARRIOR", 5, 7), unit(3, 1, "WARRIOR", 7, 5)])
        self.assertEqual(cs.exposed_cost(s, 0), 3.0)  # the giant is out of reach
        self.assertEqual(cs.lost_cost([r], state([giant]), 0), 3.0)
        self.assertEqual(cs.lost_cost([r], s, 0), 0.0)


class HarvestTests(unittest.TestCase):
    def test_pop_gain_and_completion(self):
        self.assertEqual(cs.pop_gain({"type": "RESOURCE_GATHERING", "resource_type": "FRUIT"}), 1)
        self.assertEqual(cs.pop_gain({"type": "RESOURCE_GATHERING", "resource_type": "WHALES"}), 0)
        self.assertEqual(cs.pop_gain({"type": "BUILD", "building_type": "FARM"}), 2)
        self.assertEqual(cs.pop_gain({"type": "BUILD", "building_type": "TEMPLE"}), 0)
        self.assertTrue(cs.completes_level(city(1, 0, 0, 0, level=1, progress=1), 1))
        self.assertFalse(cs.completes_level(city(1, 0, 0, 0, level=2, progress=1), 1))
        self.assertTrue(cs.completes_level(city(1, 0, 0, 0, level=2, progress=1), 2))
        # Tribes states have no `progress`: population is the progress there
        self.assertTrue(cs.completes_level({"level": 1, "population": 1, "populationNeed": 2}, 1))

    def gather(self, cx, cy, tx, ty, cost=2):
        return {"type": "RESOURCE_GATHERING", "resource_type": "FRUIT", "star_cost": cost, "city_id": cx * 100 + cy,
                "city_x": cx, "city_y": cy, "target_x": tx, "target_y": ty}

    def test_wasted_harvest(self):
        a = city(300, 0, 3, 0, level=2, progress=0)   # needs 3: one fruit does not level it
        b = city(800, 0, 8, 0, level=1, progress=1)   # needs 2: one fruit levels it
        s = state([], [a, b])
        bad, good = self.gather(3, 0, 3, 1), self.gather(8, 0, 8, 1)
        legal = [bad, good]
        self.assertEqual(cs.wasted_harvest(s, bad, legal, stars=3), 1.0)   # 3 - 2 = 1 star left: good unaffordable
        self.assertEqual(cs.wasted_harvest(s, bad, legal, stars=4), 0.0)   # both affordable: order does not matter
        self.assertEqual(cs.wasted_harvest(s, good, legal, stars=3), 0.0)  # the level-up itself
        self.assertEqual(cs.wasted_harvest(s, bad, [bad], stars=3), 0.0)   # no alternative
        self.assertEqual(cs.wasted_harvest(s, bad, legal, stars=1), 0.0)   # alternative was never affordable

    def test_wasted_harvest_event(self):
        w = wrapper(wasted_harvest=0.5)
        a, b = city(300, 0, 3, 0, level=2), city(800, 0, 8, 0, level=1, progress=1)
        s = state([], [a, b])
        bad, good = self.gather(3, 0, 3, 1), self.gather(8, 0, 8, 1)
        out = w._combat_event_rewards(s, s, bad, "RESOURCE_GATHERING", [bad, good], {"tribes": {"0": {"star": 3}}})
        self.assertEqual(out, {"wasted_harvest": -0.5})


class EventTests(unittest.TestCase):
    def test_off_by_default(self):
        w = wrapper()
        r = rider(1, 0, 5, 5)
        s = state([r, unit(2, 1, "WARRIOR", 5, 7), unit(3, 1, "WARRIOR", 7, 5)], [city(1, 0, 0, 0), city(2, 0, 0, 2)])
        for action in ({"type": "END_TURN"}, {"type": "RESEARCH_TECH", "tech_type": "ORGANIZATION"},
                       {"type": "CAPTURE", "capture_type": "VILLAGE"}):
            self.assertEqual(w._combat_event_rewards(s, s, action, action["type"]), {})
        self.assertNotIn("city_level", w._combat_phi_terms(s))

    def test_unit_exposed_and_bounce_loss(self):
        w = wrapper(unit_exposed=0.3, exposed_loss=1.0)
        start = state([rider(1, 0, 5, 2), rider(9, 0, 0, 0), unit(2, 1, "WARRIOR", 5, 7), unit(3, 1, "WARRIOR", 7, 5)])
        # the rider bounces from (5, 2) to (5, 5), next to two warriors; rider 9 stays far away
        move = {"type": "MOVE", "unit_id": 1, "dst_x": 5, "dst_y": 5}
        self.assertEqual(w._combat_event_rewards(start, start, move, "MOVE"), {})
        pre = state([rider(55, 0, 5, 5), rider(9, 0, 0, 0), unit(2, 1, "WARRIOR", 5, 7), unit(3, 1, "WARRIOR", 7, 5)])
        post = state([rider(9, 0, 0, 0), unit(2, 1, "WARRIOR", 5, 6), unit(3, 1, "WARRIOR", 6, 5)])  # rider 55 died
        seen = obs_with_units(pre["units"])
        out = w._combat_event_rewards(pre, post, {"type": "END_TURN"}, "END_TURN", [], seen)
        self.assertAlmostEqual(out["unit_exposed"], -0.9)   # 0.3 x 3 stars
        self.assertAlmostEqual(out["exposed_loss"], -3.0)   # 1.0 x 3 stars, it moved there this turn
        # a unit that did not move there this turn is exposed but its loss is not a bounce
        w2 = wrapper(unit_exposed=0.3, exposed_loss=1.0)
        out2 = w2._combat_event_rewards(pre, post, {"type": "END_TURN"}, "END_TURN", [], seen)
        self.assertAlmostEqual(out2["unit_exposed"], -0.9)
        self.assertEqual(out2["exposed_loss"], 0.0)
        # if only one warrior can be seen, the rider is not judged exposed
        w3 = wrapper(unit_exposed=0.3)
        out3 = w3._combat_event_rewards(pre, post, {"type": "END_TURN"}, "END_TURN", [],
                                        obs_with_units(pre["units"][:3]))
        self.assertEqual(out3["unit_exposed"], 0.0)

    def test_moved_tiles_reset_each_turn(self):
        w = wrapper(exposed_loss=1.0)
        s = state([rider(1, 0, 5, 2)])
        w._combat_event_rewards(s, s, {"type": "MOVE", "unit_id": 1, "dst_x": 5, "dst_y": 5}, "MOVE")
        self.assertEqual(w._combat_turn_moved_tiles, {(5, 5)})
        w._combat_reset_turn_trackers()  # what both envs do after END_TURN
        self.assertEqual(w._combat_turn_moved_tiles, set())

    def test_organization_first(self):
        w = wrapper(organization_first=2.0)
        org = {"type": "RESEARCH_TECH", "tech_type": "ORGANIZATION", "star_cost": 5}
        capture = {"type": "CAPTURE", "capture_type": "VILLAGE"}
        two = state([], [city(1, 0, 0, 0), city(2, 0, 0, 3)])
        three = state([], [city(1, 0, 0, 0), city(2, 0, 0, 3), city(3, 0, 0, 6)])
        one = state([], [city(1, 0, 0, 0)])
        self.assertEqual(w._combat_event_rewards(two, two, org, "RESEARCH_TECH"), {"organization_first": 2.0})
        self.assertEqual(w._combat_event_rewards(three, three, org, "RESEARCH_TECH"), {})
        rich, poor = {"tribes": {"0": {"star": 5}}}, {"tribes": {"0": {"star": 4}}}
        self.assertEqual(w._combat_event_rewards(two, two, capture, "CAPTURE", [org, capture], rich),
                         {"organization_first": -2.0})
        self.assertEqual(w._combat_event_rewards(two, two, capture, "CAPTURE", [org, capture], poor), {})
        self.assertEqual(w._combat_event_rewards(two, two, capture, "CAPTURE", [capture], rich), {})  # already owned
        self.assertEqual(w._combat_event_rewards(one, one, capture, "CAPTURE", [org, capture], rich), {})
        city_capture = {"type": "CAPTURE", "capture_type": "CITY"}
        self.assertEqual(w._combat_event_rewards(two, two, city_capture, "CAPTURE", [org, city_capture], rich), {})

    def test_train_rider_max_turn(self):
        spawn = {"type": "SPAWN", "unit_type": "RIDER"}
        s = state([])
        always = wrapper(train_rider=0.5)
        always._turn_count = 12
        self.assertEqual(always._combat_event_rewards(s, s, spawn, "SPAWN"), {"train_rider": 0.5})
        early = wrapper(train_rider=0.5, train_rider_max_turn=3)
        early._turn_count = 3
        self.assertEqual(early._combat_event_rewards(s, s, spawn, "SPAWN"), {"train_rider": 0.5})
        early._turn_count = 4
        self.assertEqual(early._combat_event_rewards(s, s, spawn, "SPAWN"), {})

    def test_city_level_potential(self):
        w = wrapper(city_level=0.5)
        s = state([], [city(1, 0, 0, 0, level=3), city(2, 0, 0, 3, level=2), city(3, 1, 9, 9, level=2)])
        self.assertAlmostEqual(w._combat_phi_terms(s)["city_level"], 0.5 * (5 - 2))

    def test_giant_is_a_potential(self):
        w = wrapper(giant=4)
        g = unit(1, 0, "SUPERUNIT", 0, 0, hp=40, max_hp=40, cost=10)
        self.assertEqual(w._combat_phi_terms(state([g]))["giant"], 4.0)
        self.assertEqual(w._combat_phi_terms(state([]))["giant"], 0.0)


class WeightLoadingTests(unittest.TestCase):
    def test_new_defaults_are_off(self):
        d = TribesGymWrapper.COMBAT_REWARD_DEFAULTS
        for k in ("unit_exposed", "exposed_loss", "organization_first", "wasted_harvest", "city_level"):
            self.assertEqual(d[k], 0.0)
        self.assertEqual(d["train_rider_max_turn"], -1.0)

    def test_overrides_win_over_the_per_term_variables(self):
        w = TribesGymWrapper._load_combat_reward_weights({
            "POLYVISION_COMBAT_REWARD_HANGING_POPULATION": "0.1", "POLYVISION_COMBAT_REWARD_GIANT": "0.5",
            "POLYVISION_COMBAT_REWARD_OVERRIDES": " hanging_population=1.0, giant=4 ,"})
        self.assertEqual(w["hanging_population"], 1.0)
        self.assertEqual(w["giant"], 4.0)
        for bad in ("nosuchterm=1", "giant", "giant=lots"):
            with self.assertRaises(ValueError, msg=bad):
                TribesGymWrapper._load_combat_reward_weights({"POLYVISION_COMBAT_REWARD_OVERRIDES": bad})

    def test_parameter_is_not_scaled_and_penalties_are_positive(self):
        w = TribesGymWrapper._load_combat_reward_weights({
            "POLYVISION_COMBAT_REWARD_TRAIN_RIDER_MAX_TURN": "3", "POLYVISION_COMBAT_REWARD_TRAIN_RIDER": "0.5",
            "POLYVISION_COMBAT_REWARD_SHAPING_SCALE": "0.5"})
        self.assertEqual(w["train_rider_max_turn"], 3.0)
        self.assertEqual(w["train_rider"], 0.25)
        with self.assertRaises(ValueError):
            TribesGymWrapper._load_combat_reward_weights({"POLYVISION_COMBAT_REWARD_UNIT_EXPOSED": "-1"})


class PolybotsRewardHostTests(unittest.TestCase):
    """The polybots env reuses the Tribes reward methods through a small host class."""

    def test_host_runs_the_new_terms_and_logs_them_from_zero(self):
        from pol_env.Tribes.py.polybots_env import CombatReward

        weights = TribesGymWrapper._load_combat_reward_weights({
            "POLYVISION_COMBAT_REWARD_UNIT_EXPOSED": "0.3", "POLYVISION_COMBAT_REWARD_ORGANIZATION_FIRST": "2",
            "POLYVISION_COMBAT_REWARD_CITY_LEVEL": "0.5"})
        r = CombatReward(weights, max_turns=20)
        s0 = state([], [city(1, 0, 0, 0), city(2, 0, 0, 3)])
        r.reset(s0)
        self.assertEqual(r.components["unit_exposed"], 0.0)
        self.assertEqual(r.components["organization_first"], 0.0)
        self.assertEqual(r.components["phi_city_level"], 0.0)
        out = r.step(s0, {"type": "RESEARCH_TECH", "tech_type": "ORGANIZATION"}, [], {}, "ongoing", False, False, 0)
        self.assertAlmostEqual(out["events"], 2.0)
        self.assertEqual(r.components["organization_first"], 2.0)


class RecipeTests(unittest.TestCase):
    def test_recipe_sets_the_terms_and_survives_the_cap_all_chain(self):
        """Sourced as train.sh does (RECIPE first, then combat_selfplay_v2.env and its chain), the coach weights
        still come out of the loader."""
        script = ("set -e; source cluster/combat_coach_v1.env; source cluster/combat_selfplay_v2.env; "
                  "env | grep -E '^POLYVISION_(COMBAT_REWARD|MAX_TURNS)' | sort")
        env = {k: v for k, v in os.environ.items() if not k.startswith(("POLYVISION_", "LEAGUE_", "INIT_FROM"))}
        out = subprocess.run(["bash", "-c", script], cwd=REPO, env=env, capture_output=True, text=True, check=True)
        values = dict(line.split("=", 1) for line in out.stdout.splitlines() if "=" in line)
        self.assertEqual(values["POLYVISION_COMBAT_REWARD_HANGING_POPULATION"], "0.1")  # the chain's value...
        w = TribesGymWrapper._load_combat_reward_weights(values)
        self.assertEqual(w["hanging_population"], 1.0)                                  # ...overridden
        self.assertEqual(w["giant"], 4.0)
        self.assertGreater(w["unit_exposed"], 0)
        self.assertGreater(w["exposed_loss"], 0)
        self.assertGreater(w["organization_first"], 0)
        self.assertGreater(w["wasted_harvest"], 0)
        self.assertGreater(w["city_level"], 0)
        self.assertEqual(w["train_rider_max_turn"], 3.0)
        self.assertEqual(w["win"], 60.0)  # combat_cap_all_v2's outcome weights are kept
        self.assertNotIn("POLYVISION_MAX_TURNS", values)  # horizon left at train.sh's 20


if __name__ == "__main__":
    unittest.main()
