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


# --- CHANGELOG 223: per-tribe Elo and the wall clock ---------------------------------------------------------------
def _tribe_infos(tribe, outcomes):
    return [(i, {"combat_league_opponent": CHAMP, "combat_outcome": o, "polybots_learner_tribe": tribe})
            for i, o in enumerate(outcomes)]


def test_per_tribe_estimates_only_in_a_tribe_mix():
    t = EloTracker({CHAMP: 1000.0}, window=100)
    t.add(_tribe_infos(10, ["win"] * 30))
    assert not any(k.startswith("elo_tribe") for k in t.scalars())  # one tribe: elo/estimate says it all
    t.add(_tribe_infos(4, ["loss"] * 30))
    s = t.scalars()
    assert s["elo_tribe/Oumaji"] > 1000 > s["elo_tribe/Bardur"]
    assert s["elo_tribe_games/Oumaji"] == 30.0
    t.add(_tribe_infos(7, ["win"] * 5))  # below ELO_TRIBE_MIN_GAMES: count only
    s = t.scalars()
    assert "elo_tribe/Imperius" not in s and s["elo_tribe_games/Imperius"] == 5.0


def test_tribe_names_match_the_contract():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pol_env" / "Tribes" / "py"))
    from environment_contract import GAME_TRIBE_NAMES
    from py_rl.cleanrl.cleanrl.combat_metrics import tribe_label
    assert {i: tribe_label(i) for i in GAME_TRIBE_NAMES} == GAME_TRIBE_NAMES
    assert tribe_label(None) is None and tribe_label("x") is None and tribe_label(99) == "tribe99"


def test_tribe_windows_survive_save_and_load(tmp_path):
    t = EloTracker({CHAMP: 1000.0}, window=100)
    t.add(_tribe_infos(10, ["win"] * 25) + _tribe_infos(4, ["loss"] * 25))
    t.save(str(tmp_path / "elo.json"))
    u = EloTracker({CHAMP: 1000.0}, window=100)
    assert u.load(str(tmp_path / "elo.json")) == 50
    assert u.scalars() == t.scalars()


def test_wall_clock_survives_resume(tmp_path):
    from py_rl.cleanrl.cleanrl.combat_metrics import WallClock
    now = [100.0]
    w = WallClock(str(tmp_path / "wall.json"), now=lambda: now[0])
    now[0] += 3600
    w.save()
    now[0] += 9999  # downtime before the restart is not counted
    w2 = WallClock(str(tmp_path / "wall.json"), now=lambda: now[0])
    assert abs(w2.resume() - 1.0) < 1e-9
    now[0] += 1800
    assert abs(w2.hours() - 1.5) < 1e-9
    assert WallClock(str(tmp_path / "missing.json")).resume() == 0.0


def test_layout_for_dim_ignores_the_strategy_z_columns(monkeypatch):
    from pol_env.Tribes.py.environment_contract import observation_layout
    from py_rl.cleanrl.cleanrl.strategy_z import STRATZ_DIM
    from py_rl.cleanrl.cleanrl.tribe_guess import layout_for_dim
    import pytest
    monkeypatch.setenv("POLYVISION_ANY_SIZE", "1")
    monkeypatch.setenv("POLYVISION_COMBAT_MODE", "1")
    monkeypatch.setenv("POLYVISION_TRIBE_INPUTS", "1")
    lay = observation_layout(16, 16, any_size=True)
    monkeypatch.setenv("POLYVISION_STRATZ", "0")
    with pytest.raises(RuntimeError):
        layout_for_dim(lay.expected_obs_dim + STRATZ_DIM)
    monkeypatch.setenv("POLYVISION_STRATZ", "1")
    assert layout_for_dim(lay.expected_obs_dim + STRATZ_DIM).expected_obs_dim == lay.expected_obs_dim
    assert layout_for_dim(lay.expected_obs_dim).expected_obs_dim == lay.expected_obs_dim
