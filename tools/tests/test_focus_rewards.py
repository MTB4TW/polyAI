"""focus_rewards (CHANGELOG 177): ruins, city-level focus, focus builds, village bounces."""
import os
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from pol_env.Tribes.py import focus_rewards as fr
from tools import arena_bot as ab

PLANES = ["explored", "terrain", "resource", "improvement", "improvement_level", "owner", "ruling_city", "unit_owner"]
SIZE = 7
ME = 1


def make_view(**grids):
    """A fake learner view: planes given as {name: {(x, y): value}} (default 0; ruling_city -1)."""
    tiles = np.zeros((len(PLANES), SIZE * SIZE), dtype=np.int64)
    tiles[PLANES.index("ruling_city")] = -1
    tiles[PLANES.index("explored")] = 1
    for name, cells in grids.items():
        for (x, y), v in cells.items():
            tiles[PLANES.index(name), y * SIZE + x] = v
    return SimpleNamespace(size=SIZE, tiles=tiles, scalars=np.array([ME]),
                           names={"tile_planes": PLANES, "scalar_fields": ["viewer"]})


def city(x, y, owner=ME, level=1):
    """Planes for a city ruling its own tile."""
    return {"improvement": {(x, y): ab.IMPROVEMENT_CITY}, "owner": {(x, y): owner},
            "ruling_city": {(x, y): y * SIZE + x}, "improvement_level": {(x, y): level}}


def merge(*dicts):
    out = {}
    for d in dicts:
        for k, v in d.items():
            out.setdefault(k, {}).update(v)
    return out


W = {"ruin_step": 0.5, "ruin_examine": 1.0, "city_level_focus": 0.5, "focus_build": 0.3, "village_bounce": 1.0,
     "village_bounce_radius": 3.0}


class LevelFocusTest(unittest.TestCase):
    def test_convex_in_level(self):
        start = {"cities": [{"id": 1, "tribe": 0, "level": 2}, {"id": 2, "tribe": 0, "level": 4}]}
        end = {"cities": [{"id": 1, "tribe": 0, "level": 3}, {"id": 2, "tribe": 0, "level": 5},
                          {"id": 3, "tribe": 0, "level": 6}]}  # city 3 captured this turn: not paid
        self.assertEqual(fr.level_focus(start, end, 0), 1.0 + 9.0)
        self.assertEqual(fr.level_focus(start, start, 0), 0.0)
        out = fr.event_rewards(W, end, {}, "END_TURN", None, None, start, set())
        self.assertEqual(out, {"city_level_focus": 5.0})

    def test_concentration_beats_spreading(self):
        one = fr.level_focus({"cities": [{"id": 1, "tribe": 0, "level": 1}]},
                             {"cities": [{"id": 1, "tribe": 0, "level": 5}]}, 0)
        two = fr.level_focus({"cities": [{"id": 1, "tribe": 0, "level": 1}, {"id": 2, "tribe": 0, "level": 1}]},
                             {"cities": [{"id": 1, "tribe": 0, "level": 3}, {"id": 2, "tribe": 0, "level": 4}]}, 0)
        self.assertGreater(one, two)  # 14 population into one city vs 14 split (5 + 9)


class RuinTest(unittest.TestCase):
    def test_step_once_per_tile_and_examine(self):
        view = make_view(improvement={(2, 3): ab.IMPROVEMENT_RUIN})
        paid = set()
        mv = {"src_x": 1, "src_y": 3, "dst_x": 2, "dst_y": 3}
        self.assertEqual(fr.event_rewards(W, {}, mv, "MOVE", view, None, None, paid), {"ruin_step": 0.5})
        self.assertEqual(fr.event_rewards(W, {}, mv, "MOVE", view, None, None, paid), {})
        other = {"src_x": 1, "src_y": 3, "dst_x": 1, "dst_y": 4}
        self.assertEqual(fr.event_rewards(W, {}, other, "MOVE", view, None, None, set()), {})
        self.assertEqual(fr.event_rewards(W, {}, {"src_x": 2, "src_y": 3}, "EXAMINE", view, None, None, set()),
                         {"ruin_examine": 1.0})


class FocusBuildTest(unittest.TestCase):
    def test_sign_follows_city_level(self):
        view = make_view(**merge(city(1, 1, level=5), city(5, 5, level=1)))
        big = {"city_x": 1, "city_y": 1, "building_type": "FARM"}
        small = {"city_x": 5, "city_y": 5, "building_type": "FARM"}
        self.assertAlmostEqual(fr.event_rewards(W, {}, big, "BUILD", view, None, None, set())["focus_build"], 0.6)
        self.assertAlmostEqual(fr.event_rewards(W, {}, small, "BUILD", view, None, None, set())["focus_build"], -0.6)

    def test_single_city_is_zero(self):
        view = make_view(**city(1, 1, level=5))
        out = fr.event_rewards(W, {}, {"city_x": 1, "city_y": 1}, "RESOURCE_GATHERING", view, None, None, set())
        self.assertEqual(out["focus_build"], 0.0)


class VillageBounceTest(unittest.TestCase):
    def village(self, owner=0):
        # a village: city improvement that does not rule its own tile
        return {"improvement": {(3, 3): ab.IMPROVEMENT_CITY}, "owner": {(3, 3): owner}}

    def bounce(self, view, start_obs=None, w=W):
        return fr.event_rewards(w, {}, {"src_x": 3, "src_y": 3, "dst_x": 4, "dst_y": 3}, "MOVE", view, start_obs,
                                None, set())

    def test_penalised_with_no_enemy_near(self):
        self.assertEqual(self.bounce(make_view(**self.village())), {"village_bounce": -1.0})

    def test_not_penalised_with_visible_enemy_near(self):
        view = make_view(**merge(self.village(), {"unit_owner": {(5, 4): 2}}))
        self.assertEqual(self.bounce(view), {})

    def test_far_enemy_ignored_unless_radius_zero(self):
        view = make_view(**merge(self.village(), {"unit_owner": {(0, 0): 2}}))  # 3 tiles away: inside radius 3
        self.assertEqual(self.bounce(view), {})
        view = make_view(**merge(self.village(), {"unit_owner": {(3, 3): ME}, "owner": {}}))
        self.assertEqual(self.bounce(view), {"village_bounce": -1.0})  # our own unit does not count
        far = make_view(**merge({"improvement": {(5, 5): ab.IMPROVEMENT_CITY}}, {"unit_owner": {(0, 0): 2}}))
        mv = {"src_x": 5, "src_y": 5, "dst_x": 6, "dst_y": 5}
        self.assertEqual(fr.event_rewards(W, {}, mv, "MOVE", far, None, None, set()), {"village_bounce": -1.0})
        self.assertEqual(fr.event_rewards(dict(W, village_bounce_radius=0.0), {}, mv, "MOVE", far, None, None,
                                          set()), {})

    def test_fog_memory_counts(self):
        from pol_env.Tribes.py import polybots_extra

        names = polybots_extra.plane_names()
        planes = np.zeros((len(names), SIZE, SIZE), np.float32)
        planes[names.index("memory.enemy_ghost"), 4, 4] = 0.5
        self.assertEqual(self.bounce(make_view(**self.village()), {"_polybots_extra": {"planes": planes}}), {})

    def test_own_village_or_city_not_penalised(self):
        self.assertEqual(self.bounce(make_view(**self.village(owner=ME))), {})
        self.assertEqual(self.bounce(make_view(**city(3, 3, owner=2))), {})  # an enemy city, not a village


class WiringTest(unittest.TestCase):
    def test_weights_load_and_default_off(self):
        from pol_env.Tribes.py.register_env import TribesGymWrapper as Wr

        w = Wr._load_combat_reward_weights({})
        self.assertTrue(all(w[k] == 0.0 for k in fr.TERMS))
        self.assertFalse(fr.active(w))
        w = Wr._load_combat_reward_weights({"POLYVISION_COMBAT_REWARD_VILLAGE_BOUNCE": "1.0"})
        self.assertEqual(w["village_bounce"], 1.0)
        self.assertIn("village_bounce_radius", Wr.COMBAT_REWARD_PARAMETERS)
        with self.assertRaises(ValueError):
            Wr._load_combat_reward_weights({"POLYVISION_COMBAT_REWARD_RUIN_STEP": "-1"})

    def test_terms_classified_act_time(self):
        with mock.patch.dict(os.environ, {"POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots"}):
            from pol_env.Tribes.py.batched.kernels import reward_split as RS

        self.assertTrue(set(fr.TERMS) <= set(RS.ACT_TERMS))

    def test_launcher_preset(self):
        from tools.batched import launch_lever_run as L

        self.assertEqual(set(L.FOCUS[1]), {k.upper() for k in fr.DEFAULTS})


if __name__ == "__main__":
    unittest.main()
