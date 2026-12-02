"""tools/mission_ratings.py: Bradley-Terry fit and paired differences on synthetic games."""

import unittest

from tools import mission_ratings as mr


def games(a, b, wins, losses, draws, seed0=1):
    out, seed = [], seed0
    for outcome, n in (("win", wins), ("loss", losses), ("timeout", draws)):
        for _ in range(n):
            out.append({"a": a, "b": b, "seed": seed, "seat": 1, "s": mr.SCORE[outcome], "outcome": outcome})
            seed += 1
    return out


class RatingsTest(unittest.TestCase):
    def test_even_and_75_percent(self):
        g = games("A", "C", 50, 50, 0) + games("B", "C", 75, 25, 0)
        elo = mr.fit_bt(g, ["A", "B", "C"], "A", prior=1e-6)
        self.assertAlmostEqual(elo["C"], 1000, delta=1)
        self.assertAlmostEqual(elo["B"] - elo["C"], 400 * 0.47712, delta=2)  # 3:1 odds = 191 Elo

    def test_draws_are_half(self):
        elo = mr.fit_bt(games("A", "B", 0, 0, 10), ["A", "B"], "A", prior=1e-6)
        self.assertAlmostEqual(elo["B"], 1000, delta=1)

    def test_paired_difference(self):
        g = games("A", "X", 3, 1, 0) + games("B", "X", 1, 3, 0)
        mean, se, n = mr.paired_diff(g, "A", "B", "X")
        self.assertEqual((mean, n), (0.5, 4))


if __name__ == "__main__":
    unittest.main()
