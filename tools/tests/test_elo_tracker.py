"""Running Elo from training games against fixed-rating league opponents (CHANGELOG 179)."""
import math

from py_rl.cleanrl.cleanrl.combat_metrics import EloTracker, elo_from_games, parse_elo_anchors

CHAMP, E11 = "champion_polybots", "kevin_lev_econ11_3/model_checkpoint_5002649"


def _infos(opp, outcomes):
    return [(i, {"combat_league_opponent": opp, "combat_outcome": o}) for i, o in enumerate(outcomes)]


def test_parse():
    assert parse_elo_anchors(f"{CHAMP}=1000, {E11}=1055") == {CHAMP: 1000.0, E11: 1055.0}
    assert parse_elo_anchors("") == {}


def test_even_record_is_anchor_rating_and_matches_logistic():
    assert abs(elo_from_games([(1000, 1.0), (1000, 0.0)] * 50) - 1000) < 0.5
    # 75% against a 1000 anchor (prior negligible at 400 games) -> 1000 + 400 log10(3) = 1190.8
    x = elo_from_games([(1000, 1.0)] * 300 + [(1000, 0.0)] * 100)
    assert abs(x - (1000 + 400 * math.log10(3))) < 2


def test_perfect_record_is_finite():
    assert math.isfinite(elo_from_games([(1000, 1.0)] * 20))


def test_tracker_ignores_other_opponents_and_scores_timeouts_half():
    t = EloTracker({CHAMP: 1000.0, E11: 1055.0}, window=10)
    assert t.scalars() == {}
    assert t.add(_infos("self/latest", ["win"] * 5) + _infos("simple", ["win"])) == 0
    t.add(_infos(CHAMP, ["win", "loss", "timeout", "ongoing"]))
    t.add(_infos(E11, ["timeout", "timeout"]))
    s = t.scalars()
    assert s["elo/games_champion_polybots"] == 3 and s["elo/score_champion_polybots"] == 0.5
    assert s["elo/games_kevin_lev_econ11_3"] == 2 and s["elo/score_kevin_lev_econ11_3"] == 0.5
    assert 1000 < s["elo/estimate"] < 1055


def test_window_keeps_recent_games():
    t = EloTracker({CHAMP: 1000.0}, window=10)
    t.add(_infos(CHAMP, ["loss"] * 50))
    t.add(_infos(CHAMP, ["win"] * 10))
    assert t.scalars()["elo/score_champion_polybots"] == 1.0


def test_from_env():
    assert EloTracker.from_env({}) is None
    assert EloTracker.from_env({"POLYVISION_ELO_ANCHORS": f"{CHAMP}=1000"}).anchors == {CHAMP: 1000.0}


def test_save_and_load_keep_the_window(tmp_path):
    t = EloTracker({CHAMP: 1000.0, E11: 1055.0}, window=5)
    t.add(_infos(CHAMP, ["win", "loss", "win", "win", "loss", "win", "timeout"]))
    t.add(_infos(E11, ["loss"]))
    p = str(tmp_path / "elo_window.json")
    t.save(p)
    u = EloTracker({CHAMP: 1000.0, "other": 900.0}, window=5)
    assert u.load(p) == 5  # the 5 champion games in the window; u does not track econ11
    assert list(u.games[CHAMP]) == list(t.games[CHAMP])
    assert u.scalars()["elo/games_in_window"] == 5
    assert EloTracker({CHAMP: 1000.0}).load(str(tmp_path / "missing.json")) == 0
