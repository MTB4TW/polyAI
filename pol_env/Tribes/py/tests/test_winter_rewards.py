"""Tests for the opt-in winter reward terms (pol_env/Tribes/py/winter_rewards.py): fake states and views, and the
polybots env on the scripted fake engine (no rule data, no engine build, no JVM)."""
import unittest
from types import SimpleNamespace

import numpy as np

from pol_env.Tribes.py import winter_rewards as wr
from pol_env.Tribes.py.register_env import TribesGymWrapper as W
from tools.tests.polybots_fakes import TILE_PLANES, FakeBatch, FakeEncoder, FakeEngine

N = 11


def unit(uid, tribe, kind, x, y, hp=10):
    return {"id": uid, "tribe": tribe, "type": kind, "x": x, "y": y, "hp": hp, "maxHp": 10, "mov": 1, "range": 1,
            "cost": 2}


def city(cid, tribe, x, y, level=1):
    return {"id": cid, "tribe": tribe, "x": x, "y": y, "capital": False, "level": level, "population": 0,
            "populationNeed": level + 1}


def state(units=(), cities=()):
    return {"size": N, "tick": 0, "units": list(units), "cities": list(cities),
            "tileCity": [[-1] * N for _ in range(N)], "road": [[False] * N for _ in range(N)],
            "tribes": {"0": {"cities": 1, "score": 0, "kills": 0}, "1": {"cities": 1, "score": 0, "kills": 0}}}


def view(viewer=1, monuments=(), explored=1.0, city_level=1):
    """A polybots turn of `viewer`: its city at (2, 2) rules the 3x3 around it; `monuments` are (x, y, owner)."""
    planes = {n: np.full((N, N), -1, dtype=np.int16) for n in TILE_PLANES}  # [y][x]
    planes["improvement"][:] = 0
    planes["owner"][:] = 0
    planes["explored"][:] = 0
    planes["explored"].reshape(-1)[:int(round(explored * N * N))] = 1
    planes["improvement"][2, 2] = 1
    planes["improvement_level"][2, 2] = city_level
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            planes["owner"][2 + dy, 2 + dx] = viewer
            planes["ruling_city"][2 + dy, 2 + dx] = 2 * N + 2
    for x, y, owner in monuments:
        planes["improvement"][y, x] = 25
        planes["owner"][y, x] = owner
    tiles = np.stack([planes[n].reshape(-1) for n in TILE_PLANES])
    names = {"tile_planes": TILE_PLANES, "scalar_fields": ["viewer", "turn", "stars"]}
    return SimpleNamespace(size=N, tiles=tiles, scalars=np.array([viewer, 0, 5]), names=names)


def wrapper(**weights):
    w = W.__new__(W)
    w._combat_reward_weights = W._load_combat_reward_weights(
        {f"POLYVISION_COMBAT_REWARD_{k.upper()}": str(v) for k, v in weights.items()})
    w._turn_count = 0
    w._combat_turn_start_state = None
    w._combat_reset_turn_trackers()
    return w


NAMES = ("monument", "monument_city_level", "explorer_waste", "unit_diversity", "unit_types", "giant_use",
         "giant_kill", "star_spend", "frontline_road")


class DefaultsTests(unittest.TestCase):
    def test_all_off_by_default(self):
        w = W._load_combat_reward_weights({})
        for name in NAMES:
            self.assertEqual(w[name], 0.0, name)
        self.assertEqual(w["explorer_waste_threshold"], 0.85)
        self.assertFalse(wr.active(w))
        s = state([unit(1, 0, "SUPERUNIT", 2, 2), unit(2, 1, "WARRIOR", 2, 3)], [city(1, 0, 0, 0), city(2, 1, 9, 9)])
        host = wrapper()
        actions = [{"type": "SPAWN", "unit_type": "ARCHER", "star_cost": 3}, {"type": "END_TURN"},
                   {"type": "BUILD_ROAD", "target_x": 8, "target_y": 8, "star_cost": 2},
                   {"type": "ATTACK", "unit_id": 1, "target_unit_id": 2}, {"type": "LEVEL_UP", "levelup_choice": "EXPLORER"}]
        for a in actions:
            self.assertEqual(host._combat_event_rewards(s, state(), a, a["type"]), {})
        self.assertNotIn("unit_types", host._combat_phi_terms(s))

    def test_negative_weights_rejected_and_threshold_not_scaled(self):
        for name in NAMES:
            with self.assertRaises(ValueError):
                W._load_combat_reward_weights({f"POLYVISION_COMBAT_REWARD_{name.upper()}": "-1"})
        w = W._load_combat_reward_weights({"POLYVISION_COMBAT_REWARD_STAR_SPEND": "0.2",
                                           "POLYVISION_COMBAT_REWARD_SHAPING_SCALE": "0.5"})
        self.assertAlmostEqual(w["star_spend"], 0.1)
        self.assertEqual(w["explorer_waste_threshold"], 0.85)

    def test_on_terms_are_logged_when_they_do_not_fire(self):
        host = wrapper(star_spend=0.1, giant_use=0.1)
        out = host._combat_event_rewards(state(), state(), {"type": "END_TURN"}, "END_TURN")
        self.assertEqual(out, {"star_spend": 0.0, "giant_use": 0.0})


class MonumentTests(unittest.TestCase):
    def test_monument_tiles_reads_owner_and_ruling_city_level(self):
        v = view(monuments=[(3, 3, 1), (9, 9, 2)], city_level=4)
        self.assertEqual(wr.monument_tiles(v), {(3, 3): (25, 4)})
        self.assertEqual(wr.monument_tiles(None), {})

    def test_new_monument_pays_flat_plus_city_level(self):
        host = wrapper(monument=2.0, monument_city_level=0.5)
        host._combat_learner_view = view(city_level=3)
        host._combat_learner_post_view = view(monuments=[(1, 2, 1)], city_level=3)
        build = {"type": "BUILD", "building_type": "MONUMENT"}
        out = host._combat_event_rewards(state(), state(), build, "BUILD")
        self.assertAlmostEqual(out["monument"], 2.0 + 0.5 * 3)
        # already there before the action: nothing new
        host._combat_learner_view = host._combat_learner_post_view
        self.assertEqual(host._combat_event_rewards(state(), state(), build, "BUILD")["monument"], 0.0)

    def test_monument_from_a_capture_or_end_turn_pays_nothing(self):
        host = wrapper(monument=2.0)
        host._combat_learner_view = view()
        host._combat_learner_post_view = view(monuments=[(1, 2, 1)])
        for a in ({"type": "CAPTURE", "capture_type": "CITY"}, {"type": "END_TURN"}):
            self.assertEqual(host._combat_event_rewards(state(), state(), a, a["type"])["monument"], 0.0)

    def test_no_views_on_tribes(self):
        host = wrapper(monument=2.0)
        self.assertEqual(host._combat_event_rewards(state(), state(), {"type": "BUILD"}, "BUILD")["monument"], 0.0)


class ExplorerTests(unittest.TestCase):
    def test_penalty_only_above_threshold(self):
        host = wrapper(explorer_waste=1.0)
        explorer = {"type": "LEVEL_UP", "levelup_choice": "EXPLORER"}
        host._combat_learner_view = view(explored=0.9)
        self.assertEqual(host._combat_event_rewards(state(), state(), explorer, "LEVEL_UP")["explorer_waste"], -1.0)
        host._combat_learner_view = view(explored=0.5)
        self.assertEqual(host._combat_event_rewards(state(), state(), explorer, "LEVEL_UP")["explorer_waste"], 0.0)
        host._combat_learner_view = view(explored=0.9)
        workshop = {"type": "LEVEL_UP", "levelup_choice": "WORKSHOP"}
        self.assertEqual(host._combat_event_rewards(state(), state(), workshop, "LEVEL_UP")["explorer_waste"], 0.0)
        host = wrapper(explorer_waste=1.0, explorer_waste_threshold=0.4)
        host._combat_learner_view = view(explored=0.5)
        self.assertEqual(host._combat_event_rewards(state(), state(), explorer, "LEVEL_UP")["explorer_waste"], -1.0)

    def test_explored_fraction_from_the_board_without_a_view(self):
        fog = wr.FOG_TERRAIN
        obs = {"board": {"terrain": [[0, fog], [fog, fog]]}}
        self.assertAlmostEqual(wr.explored_fraction(None, obs), 0.25)
        self.assertEqual(wr.explored_fraction(None, None), 0.0)
        host = wrapper(explorer_waste=0.5)
        obs = {"board": {"terrain": [[0] * 10] * 10}}
        out = host._combat_event_rewards(state(), state(), {"type": "SPAWN", "unit_type": "EXPLORER"}, "SPAWN",
                                         start_obs=obs)
        self.assertEqual(out["explorer_waste"], -0.5)


class UnitTests(unittest.TestCase):
    def test_unit_diversity_on_spawn(self):
        host = wrapper(unit_diversity=0.3)
        for kind, paid in (("ARCHER", 0.3), ("DEFENDER", 0.3), ("CATAPULT", 0.3), ("SUPERUNIT", 0.3),
                           ("WARRIOR", 0.0), ("RIDER", 0.0)):
            out = host._combat_event_rewards(state(), state(), {"type": "SPAWN", "unit_type": kind}, "SPAWN")
            self.assertAlmostEqual(out["unit_diversity"], paid, msg=kind)

    def test_unit_types_potential(self):
        s = state([unit(1, 0, "WARRIOR", 0, 0), unit(2, 0, "WARRIOR", 1, 0), unit(3, 0, "ARCHER", 2, 0),
                   unit(4, 1, "KNIGHT", 5, 5)])
        self.assertEqual(wr.distinct_unit_types(s, 0), 2.0)
        self.assertAlmostEqual(wrapper(unit_types=0.2)._combat_phi_terms(s)["unit_types"], 0.4)

    def test_giant_use_counts_its_attack_only(self):
        host = wrapper(giant_use=0.1, giant_kill=1.0)
        pre = state([unit(1, 0, "SUPERUNIT", 2, 2, hp=40), unit(2, 1, "WARRIOR", 2, 3, hp=10),
                     unit(3, 1, "WARRIOR", 3, 3, hp=10)])
        hit = state([unit(1, 0, "SUPERUNIT", 2, 2, hp=38), unit(2, 1, "WARRIOR", 2, 3, hp=4),
                     unit(3, 1, "WARRIOR", 3, 3, hp=10)])
        kill = state([unit(1, 0, "SUPERUNIT", 2, 2, hp=40), unit(3, 1, "WARRIOR", 3, 3, hp=10)])
        attack = {"type": "ATTACK", "unit_id": 1, "target_unit_id": 2}
        self.assertAlmostEqual(host._combat_event_rewards(pre, hit, attack, "ATTACK")["giant_use"], 0.6)
        self.assertAlmostEqual(host._combat_event_rewards(pre, kill, attack, "ATTACK")["giant_use"], 1.0 + 1.0)
        # a warrior's attack, or an enemy giant, pays nothing
        pre2 = state([unit(1, 0, "WARRIOR", 2, 2), unit(2, 1, "WARRIOR", 2, 3)])
        self.assertEqual(host._combat_event_rewards(pre2, state(), attack, "ATTACK")["giant_use"], 0.0)
        self.assertEqual(wr.giant_attack(state([unit(1, 1, "SUPERUNIT", 2, 2)]), state(), attack, 0), (0.0, 0.0))


class StarAndRoadTests(unittest.TestCase):
    def test_star_spend_uses_the_action_cost(self):
        host = wrapper(star_spend=0.05)
        for a, paid in (({"type": "RESEARCH_TECH", "tech_type": "RIDING", "star_cost": 5}, 0.25),
                        ({"type": "SPAWN", "unit_type": "RIDER", "star_cost": 3}, 0.15),
                        ({"type": "BUILD_ROAD", "star_cost": 2}, 0.1), ({"type": "MOVE"}, 0.0),
                        ({"type": "END_TURN", "star_cost": 9}, 0.0)):
            self.assertAlmostEqual(host._combat_event_rewards(state(), state(), a, a["type"])["star_spend"], paid)

    def test_frontline_road(self):
        cities = [city(1, 0, 0, 0), city(2, 1, 10, 10)]
        self.assertTrue(wr.frontline_road(state(cities=cities), 7, 6, 0))
        self.assertFalse(wr.frontline_road(state(cities=cities), 5, 5, 0))  # a tie is not the front
        self.assertFalse(wr.frontline_road(state(cities=cities), 2, 1, 0))
        self.assertFalse(wr.frontline_road(state(cities=cities[:1]), 9, 9, 0))  # no enemy city known
        host = wrapper(frontline_road=0.4)
        road = {"type": "BUILD_ROAD", "target_x": 8, "target_y": 9, "star_cost": 2}
        self.assertAlmostEqual(host._combat_event_rewards(state(cities=cities), state(), road, "BUILD_ROAD")["frontline_road"], 0.4)


class MonumentBatch(FakeBatch):
    """The fake game, where seat 1's training a unit also raises a monument at (1, 2) in its capital's territory."""

    def _view(self, viewer):
        tiles, scalars, players, tech = super()._view(viewer)
        if viewer == 1 and self.trained and self.mover == 1:
            tiles = tiles.copy()
            tiles[TILE_PLANES.index("improvement"), 2 * N + 1] = 25
            tiles[TILE_PLANES.index("improvement_level"), 2 * N + 2] = 3
        return tiles, scalars, players, tech


class PolybotsEnvTests(unittest.TestCase):
    def make(self, batch, **over):
        from pol_env.Tribes.py import polybots_env as pe

        w = pe.load_combat_reward_weights({})
        w.update(over)
        return pe.PolybotsCombatEnv(engine=FakeEngine, batch=batch, encoder=FakeEncoder(),
                                    config=pe.PolybotsConfig(max_turns=5), reward_weights=w)

    def gid(self, env, kind):
        from tools.tests.polybots_fakes import legal_slots

        gid_of_raw = {raw: gid for gid, raw in env._enc.id_to_raw.items()}
        offered = set(legal_slots(env._info()))
        for raw, a in enumerate(env._tr.legal):
            if a["type"] == kind and gid_of_raw.get(raw) in offered:
                return gid_of_raw[raw]
        raise AssertionError(kind)

    def test_train_pays_star_spend_and_monument_through_the_env(self):
        env = self.make(MonumentBatch(capture_seat=0), star_spend=0.5, monument=1.0, monument_city_level=0.25)
        env.reset(seed=0)
        env.step(self.gid(env, "SPAWN"))  # a warrior: 2 stars, and the fake raises the monument
        self.assertAlmostEqual(env.reward.components["star_spend"], 1.0)
        self.assertAlmostEqual(env.reward.components["monument"], 1.0 + 0.25 * 3)
        _, _, term, trunc, info = env.step(self.gid(env, "END_TURN"))
        self.assertAlmostEqual(env.reward.components["monument"], 1.75)  # paid once
        while not (term or trunc):
            _, _, term, trunc, info = env.step(self.gid(env, "END_TURN"))
        self.assertAlmostEqual(info["combat_end_component_monument"], 1.75)
        self.assertIn("combat_end_component_star_spend", info)

    def test_off_by_default_through_the_env(self):
        env = self.make(MonumentBatch(capture_seat=0))
        env.reset(seed=0)
        env.step(self.gid(env, "SPAWN"))
        for k in wr.EVENT_TERMS:
            self.assertNotIn(k, env.reward.components)


if __name__ == "__main__":
    unittest.main()


def test_unit_diversity_and_monument_pay_once_per_kind_per_game(monkeypatch):
    from pol_env.Tribes.py import winter_rewards as wr

    w = {"unit_diversity": 0.3, "monument": 2.0}
    paid = set()
    spawn = {"type": "SPAWN", "unit_type": "ARCHER"}
    first = wr.event_rewards(w, {}, {}, spawn, "SPAWN", paid=paid)
    again = wr.event_rewards(w, {}, {}, spawn, "SPAWN", paid=paid)
    other = wr.event_rewards(w, {}, {}, {"type": "SPAWN", "unit_type": "DEFENDER"}, "SPAWN", paid=paid)
    assert (first["unit_diversity"], again["unit_diversity"], other["unit_diversity"]) == (0.3, 0.0, 0.3)
    assert wr.event_rewards(w, {}, {}, spawn, "SPAWN")["unit_diversity"] == 0.3  # paid=None: every time

    builds = iter([[(27, 3)], [(27, 3)], [(28, 1)]])
    monkeypatch.setattr(wr, "monuments_built", lambda pre, post: next(builds))
    got = [wr.event_rewards(w, {}, {}, {"type": "BUILD"}, "BUILD", pre_view=1, post_view=1, paid=paid)["monument"]
           for _ in range(3)]
    assert got == [2.0, 0.0, 2.0]
