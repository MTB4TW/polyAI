"""H4 forced composition plan (tools/search_champion_candidates.py forced_composition_index), on synthetic turns."""

import unittest
from types import SimpleNamespace

import numpy as np

from tools import search_champion_candidates as scc

KINDS = {"Research": 8, "Train": 5, "Move": 6, "EndTurn": 15}
FIELDS = ["kind", "source", "target", "option", "opponent", "price"]


def turn(rows, stars):
    return SimpleNamespace(moves=np.asarray(rows, dtype=np.int64),
                           names={"move_fields": FIELDS, "kinds": KINDS, "scalar_fields": ["viewer", "turn", "stars"]},
                           scalars=np.asarray([1, 3, stars]))


class ForcedComposition(unittest.TestCase):
    rows = [[6, 36, 37, -1, -1, -1],          # 0 move
            [8, -1, -1, scc.HUNTING, -1, 6],  # 1 research hunting
            [5, -1, 36, scc.WARRIOR, -1, 2],  # 2 train warrior in city 36
            [5, -1, 36, scc.RIDER, -1, 3],    # 3 train rider in city 36
            [5, -1, 36, scc.ARCHER, -1, 3],   # 4 train archer in city 36
            [5, -1, 50, scc.WARRIOR, -1, 2],  # 5 train warrior in city 50 (no archer there)
            [15, -1, -1, -1, -1, -1]]         # 6 end turn

    def test_research_when_affordable_from_start(self):
        self.assertEqual(scc.forced_composition_index(turn(self.rows, 6), 0, 1), 1)
        self.assertIsNone(scc.forced_composition_index(turn(self.rows, 5), 0, 1), "not affordable")
        self.assertIsNone(scc.forced_composition_index(turn(self.rows, 9), 1, 3), "before the start turn")
        self.assertEqual(scc.forced_composition_index(turn(self.rows, 9), 2, 3), 1)

    def test_archery_after_hunting(self):
        rows = [r for r in self.rows if r[0] != 8] + [[8, -1, -1, scc.ARCHERY, -1, 7]]
        self.assertEqual(scc.forced_composition_index(turn(rows, 7), 4, 1), len(rows) - 1)

    def test_archer_instead_of_warrior_or_rider(self):
        t = turn(self.rows, 3)
        self.assertEqual(scc.forced_composition_index(t, 4, 1, 2), 4)
        self.assertEqual(scc.forced_composition_index(t, 4, 1, 3), 4)
        self.assertEqual(scc.forced_composition_index(t, 4, 1, 5), 5, "no archer in that city")
        self.assertEqual(scc.forced_composition_index(t, 4, 1, 0), 0, "not a train move")
        self.assertEqual(scc.forced_composition_index(turn(self.rows, 2), 4, 1, 2), 2, "archer not affordable")


if __name__ == "__main__":
    unittest.main()
