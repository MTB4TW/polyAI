"""Unit tests for the Phase 2 combat reward: outcome weights and potential-based shaping."""
import unittest

from pol_env.Tribes.py.register_env import TribesGymWrapper

W = TribesGymWrapper.COMBAT_REWARD_DEFAULTS


def tribe(cities=1, score=0, kills=0):
    return {"citiesID": list(range(cities)), "score": score, "nKills": kills}


class CombatRewardWeightsTests(unittest.TestCase):
    def test_defaults(self):
        self.assertEqual(TribesGymWrapper._load_combat_reward_weights({}), W)

    def test_environment_overrides(self):
        weights = TribesGymWrapper._load_combat_reward_weights(
            {"POLYVISION_COMBAT_REWARD_CITY": "2.5", "POLYVISION_COMBAT_REWARD_WIN": "20"})
        self.assertEqual(weights["city"], 2.5)
        self.assertEqual(weights["win"], 20.0)
        self.assertEqual(weights["kill"], W["kill"])

    def test_rejects_bad_values(self):
        for env in ({"POLYVISION_COMBAT_REWARD_KILL": "lots"},
                    {"POLYVISION_COMBAT_REWARD_SCORE_PER_1000": "nan"},
                    {"POLYVISION_COMBAT_REWARD_WIN": "-1"},
                    {"POLYVISION_COMBAT_REWARD_LOSS": "5"},
                    {"POLYVISION_COMBAT_REWARD_TIMEOUT": "-10"},
                    {"POLYVISION_COMBAT_REWARD_TIMEOUT": "30"},  # must stay below the win reward
                    {"POLYVISION_COMBAT_REWARD_TERMINAL_POTENTIAL": "1.5"}):
            with self.assertRaises(ValueError, msg=str(env)):
                TribesGymWrapper._load_combat_reward_weights(env)

    def test_timeout_as_loss(self):
        # CHANGELOG 227: opt-in, a timeout pays the loss weight (overrides _TIMEOUT); off/unset: unchanged
        base = {"POLYVISION_COMBAT_REWARD_LOSS": "-15", "POLYVISION_COMBAT_REWARD_TIMEOUT": "-10"}
        self.assertEqual(TribesGymWrapper._load_combat_reward_weights(base)["timeout"], -10.0)
        self.assertEqual(TribesGymWrapper._load_combat_reward_weights(
            dict(base, POLYVISION_COMBAT_REWARD_TIMEOUT_AS_LOSS="0"))["timeout"], -10.0)
        w = TribesGymWrapper._load_combat_reward_weights(dict(base, POLYVISION_COMBAT_REWARD_TIMEOUT_AS_LOSS="1"))
        self.assertEqual((w["timeout"], w["loss"]), (-15.0, -15.0))
        self.assertNotIn("timeout_as_loss", w)
        # an explicit timeout equal to the loss is still refused without the switch
        with self.assertRaises(ValueError):
            TribesGymWrapper._load_combat_reward_weights(dict(base, POLYVISION_COMBAT_REWARD_TIMEOUT="-15"))
        with self.assertRaises(ValueError):
            TribesGymWrapper._load_combat_reward_weights(dict(base, POLYVISION_COMBAT_REWARD_TIMEOUT_AS_LOSS="maybe"))
        # the shaping scale never touches it (an outcome term)
        w = TribesGymWrapper._load_combat_reward_weights(dict(base, POLYVISION_COMBAT_REWARD_TIMEOUT_AS_LOSS="1",
                                                              POLYVISION_COMBAT_REWARD_SHAPING_SCALE="0"))
        self.assertEqual(w["timeout"], -15.0)


class CombatPotentialTests(unittest.TestCase):
    def test_new_terms(self):
        # unit 0.1, unit_value 0.05 per star, giant 0.5, tile 0.05, road 0.05 (defaults), ours minus theirs.
        me = {"units": 5, "unitValue": 14, "giants": 1, "tiles": 18, "roads": 4}
        them = {"units": 3, "unitValue": 6, "giants": 0, "tiles": 9, "roads": 0}
        expected = 0.1 * 2 + 0.05 * 8 + 0.5 * 1 + 0.05 * 9 + 0.05 * 4
        got = TribesGymWrapper._combat_potential({"tribes": {"0": me, "1": them}}, W)
        self.assertAlmostEqual(got, expected)
        self.assertAlmostEqual(TribesGymWrapper._combat_potential({"tribes": {"0": them, "1": me}}, W), -expected)

    def test_new_term_overrides(self):
        weights = TribesGymWrapper._load_combat_reward_weights(
            {"POLYVISION_COMBAT_REWARD_TILE": "0", "POLYVISION_COMBAT_REWARD_GIANT": "2"})
        self.assertEqual((weights["tile"], weights["giant"]), (0.0, 2.0))

    def potential(self, me, *others):
        tribes = {"0": me, **{str(i + 1): t for i, t in enumerate(others)}}
        return TribesGymWrapper._combat_potential({"tribes": tribes}, W)

    def test_even_position_is_zero(self):
        self.assertEqual(self.potential(tribe(2, 1500, 1), tribe(2, 1500, 1)), 0.0)

    def test_each_term(self):
        self.assertAlmostEqual(self.potential(tribe(cities=3), tribe(cities=1)), 2 * W["city"])
        self.assertAlmostEqual(self.potential(tribe(score=2500), tribe(score=500)), 2 * W["score_per_1000"])
        self.assertAlmostEqual(self.potential(tribe(kills=4), tribe(kills=0)), 4 * W["kill"])

    def test_symmetric(self):
        a, b = tribe(3, 2000, 2), tribe(1, 800, 0)
        self.assertAlmostEqual(self.potential(a, b), -self.potential(b, a))

    def test_sums_over_several_opponents(self):
        self.assertAlmostEqual(self.potential(tribe(cities=4), tribe(cities=1), tribe(cities=1)), 2 * W["city"])

    def test_missing_data_is_zero(self):
        self.assertEqual(TribesGymWrapper._combat_potential({}, W), 0.0)
        self.assertEqual(TribesGymWrapper._combat_potential({"tribes": None}, W), 0.0)
        self.assertEqual(TribesGymWrapper._combat_potential({"tribes": {"0": None, "1": {}}}, W), 0.0)

    def test_shaping_telescopes_to_final_advantage(self):
        states = [(tribe(1), tribe(1)), (tribe(2), tribe(1)), (tribe(2, 900), tribe(1)), (tribe(1, 900), tribe(2))]
        potentials = [self.potential(*s) for s in states]
        shaping = [b - a for a, b in zip(potentials, potentials[1:])]
        self.assertAlmostEqual(sum(shaping), potentials[-1] - potentials[0])


if __name__ == "__main__":
    unittest.main()
