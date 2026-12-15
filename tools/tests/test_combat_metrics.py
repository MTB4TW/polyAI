"""combat_metrics.CombatMetrics (CHANGELOG 168): ppo.py's per-game combat charts for the ragged trainer, and the
league tracker's loss / timeout / tribe keys."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from py_rl.cleanrl.cleanrl import combat_metrics as cm  # noqa: E402


def game(outcome, **kw):
    info = {"combat_outcome": outcome, "combat_potential": 0.5, "combat_end_enemy_cities": 2,
            "combat_end_own_cities": 3, "combat_end_enemy_capitals_held": 0,
            "combat_end_min_unit_dist_to_enemy_capital": 1 if outcome == "timeout" else 3,
            "combat_first_contact_tick": 4, "combat_end_raw_kills": 2.0,
            "combat_end_component_win": 60.0 if outcome == "win" else 0.0, "combat_end_component_kill": -2.0,
            "combat_end_raw_note": "text is ignored"}
    info.update(kw)
    return info


class CombatMetricsTest(unittest.TestCase):
    def test_keys_and_values_match_ppo_py(self):
        m = cm.CombatMetrics()
        self.assertEqual(m.add_games([(0, game("win")), (1, game("timeout")), (2, {"combat_outcome": None})]), 2)
        m.add_episode(10.0, 30)
        out = m.scalars()
        self.assertEqual(out["combat/win_rate"], 0.5)
        self.assertEqual(out["combat/timeout_rate_last100"], 0.5)
        self.assertEqual(out["combat/games_completed"], 2.0)
        self.assertEqual(out["combat_outcome/win_rate_last500"], 0.5)
        self.assertEqual(out["combat_end_raw/kills_last100"], 2.0)
        self.assertNotIn("combat_end_raw/note_last100", out)
        self.assertAlmostEqual(out["combat_outcome/win_rate_ema"], (1 - cm.ALPHA) * 1.0)
        self.assertEqual(out["combat_reward_component/win_last100"], 30.0)
        self.assertAlmostEqual(out["combat_reward_share/win_last100"], (60 / 62 + 0.0) / 2)
        self.assertEqual(out["combat_reward_component/total_last100"], (58.0 - 2.0) / 2)
        self.assertEqual(out["combat/timeout_within_1_tile_of_enemy_capital_rate_last100"], 1.0)
        self.assertEqual(out["combat/enemy_contact_rate_last100"], 1.0)
        self.assertEqual(out["combat/end_enemy_cities_last100"], 2.0)
        self.assertEqual(out["charts/episodic_return"], 10.0)
        self.assertEqual(out["charts/episodic_length"], 30.0)

    def test_per_rollout_keys_clear_windows_stay(self):
        m = cm.CombatMetrics()
        m.add_games([(0, game("loss"))])
        m.scalars()
        out = m.scalars()  # a rollout with no finished game: no per-rollout or windowed keys (as ppo.py)
        self.assertNotIn("combat/loss_rate", out)
        self.assertNotIn("combat/loss_rate_last100", out)
        m.add_games([(0, game("win"))])
        out = m.scalars()
        self.assertEqual(out["combat/win_rate"], 1.0)
        self.assertEqual(out["combat/win_rate_last100"], 0.5)


class LeagueTrackerTest(unittest.TestCase):
    def test_loss_timeout_and_tribe_rates(self):
        from pol_env.Tribes.py.combat_selfplay import LeagueStatsTracker
        t = LeagueStatsTracker()
        rows = [("win", 1.0, 4), ("loss", 0.0, 4), ("timeout", 0.0, 7), ("loss", 0.0, None)]
        for o, won, tribe in rows:
            r = {"combat_league_opponent": "champion", "combat_league_learner_won": won, "combat_outcome": o}
            if tribe is not None:
                r["polybots_opponent_tribe"] = tribe
            t.add(r)
        out = t.scalars()
        self.assertEqual(out["league/loss_rate/champion"], 0.5)
        self.assertEqual(out["league/timeout_rate/champion"], 0.25)
        self.assertEqual(out["league/tribe_share/bardur"], 0.5)
        self.assertEqual(out["league/tribe_win_rate/bardur"], 0.5)
        self.assertEqual(out["league/tribe_timeout_rate/imperius"], 1.0)


if __name__ == "__main__":
    unittest.main()
