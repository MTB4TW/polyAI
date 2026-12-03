"""H1 tactical candidates (tools/search_polybots.py --tactical-candidates): the choice from exact attack previews.
Pure logic on hand-made attack lists; the seat itself only reads the turn it is given (the fork's own view)."""

import unittest

from tools import search_polybots as sp


def att(i, src, dst, dealt, taken, kills=False, dies=False, ahp=10, amax=10, acost=2, dhp=10, dmax=10, dcost=2):
    return {"index": i, "src": src, "dst": dst, "dealt": dealt, "taken": taken, "flags": 0, "kills": kills,
            "dies": dies, "akind": 1, "ahp": ahp, "amax": amax, "acost": acost, "dkind": 1, "dhp": dhp,
            "dmax": dmax, "dcost": dcost}


W = {w["name"]: w for w in sp.TACTICAL_WEIGHTINGS}


class TacticalChoiceTests(unittest.TestCase):
    def test_takes_the_most_valuable_kill(self):
        attacks = [att(0, 1, 9, 3, 0, kills=True, dhp=3, dcost=2), att(1, 2, 8, 5, 0, kills=True, dhp=5, dcost=8)]
        self.assertEqual(sp.tactical_choice(attacks, W["kill"])[0], 1)

    def test_blocks_suicide_and_losing_trades(self):
        attacks = [att(0, 1, 9, 2, 10, dies=True), att(1, 2, 9, 2, 6), att(2, 3, 9, 5, 2)]
        forced, blocked = sp.tactical_choice(attacks, W["filter"])
        self.assertIsNone(forced)
        self.assertEqual(blocked, {0, 1})

    def test_soften_then_kill(self):
        # nobody kills now; unit 1 leaves 4 health, which unit 2's attack (5) finishes
        attacks = [att(0, 1, 9, 6, 2), att(1, 2, 9, 5, 3)]
        forced, _ = sp.tactical_choice(attacks, W["kill_soften"])
        self.assertIn(forced, (0, 1))
        self.assertIsNone(sp.tactical_choice(attacks, W["kill"])[0])

    def test_damaged_unit_leaves_the_target_to_a_healthy_one(self):
        attacks = [att(0, 1, 9, 4, 1, ahp=3), att(1, 2, 9, 4, 1, ahp=10)]
        _, blocked = sp.tactical_choice(attacks, W["filter"])
        self.assertEqual(blocked, {0})

    def test_nomask_kills_but_never_masks(self):
        w = {x["name"]: x for x in sp.TACTICAL_NOMASK}["kill_only"]
        attacks = [att(0, 1, 9, 2, 10, dies=True), att(1, 2, 8, 4, 0, kills=True, dhp=4)]
        self.assertEqual(sp.tactical_choice(attacks, w), (1, set()))
        self.assertEqual(sp.tactical_choice(attacks[:1], w), (None, set()))

    def test_suicide_only_mask(self):
        w = {x["name"]: x for x in sp.TACTICAL_NOMASK}["suicide_only"]
        # 0 dies and no one can finish (masked); 1 is a losing trade but survives (kept); 3 dies but 4 finishes it after
        attacks = [att(0, 1, 9, 2, 10, dies=True), att(1, 2, 9, 1, 8), att(3, 3, 7, 6, 10, dies=True),
                   att(4, 4, 7, 5, 1)]
        self.assertEqual(sp.tactical_choice(attacks, w), (None, {0}))

    def test_kill_suicide(self):
        w = {x["name"]: x for x in sp.TACTICAL_NOMASK}["kill_suicide"]
        attacks = [att(0, 1, 9, 2, 10, dies=True), att(1, 2, 8, 4, 0, kills=True, dhp=4)]
        self.assertEqual(sp.tactical_choice(attacks, w), (1, {0}))

    def test_no_attacks(self):
        self.assertEqual(sp.tactical_choice([], W["kill"]), (None, set()))


if __name__ == "__main__":
    unittest.main()
