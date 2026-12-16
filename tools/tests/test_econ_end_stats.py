"""econ_end_stats (CHANGELOG 178): per-game economy stats logged to W&B as combat_end_raw_* keys."""
from pol_env.Tribes.py.polybots_env import CombatReward, econ_end_stats


def _state():
    cid = 1000
    return {
        "size": 3, "tick": 0,
        "tribes": {"0": {"cities": 3, "score": 0, "kills": 0}, "1": {"cities": 1, "score": 0, "kills": 0}},
        "units": [{"tribe": 0, "type": "SUPERUNIT"}, {"tribe": 0, "type": "RIDER"}, {"tribe": 1, "type": "SUPERUNIT"}],
        "cities": [{"id": cid, "tribe": 0, "level": 5}, {"id": cid + 1, "tribe": 0, "level": 2},
                   {"id": cid + 2, "tribe": 0, "level": 2}, {"id": cid + 3, "tribe": 1, "level": 7}],
        "tileCity": [[cid, cid, -1], [cid + 1, -1, -1], [-1, -1, cid + 3]],
        "road": [[True, True, False], [True, False, False], [False, False, True]],
    }


def test_end_stats_from_state():
    out = econ_end_stats(_state(), None, {"ruins_examined": 2})
    assert out["combat_end_raw_numCities_ours"] == 3
    assert out["combat_end_raw_roads_ours"] == 3  # the enemy's road is not ours
    assert out["combat_end_raw_giants_ours"] == 1
    assert out["combat_end_raw_city_level_mean_ours"] == 3.0
    assert out["combat_end_raw_city_level_max_ours"] == 5
    assert out["combat_end_raw_city_level_sum_ours"] == 9
    assert out["combat_end_raw_cities_level5plus_ours"] == 1
    assert out["combat_end_raw_ruins_examined_ours"] == 2
    assert out["combat_end_raw_connected_ours"] == 0  # no view


def test_no_cities_and_bad_view_do_not_raise():
    s = _state()
    s["cities"] = [c for c in s["cities"] if c["tribe"] == 1]
    out = econ_end_stats(s, view=object())
    assert out["combat_end_raw_numCities_ours"] == 0
    assert out["combat_end_raw_city_level_mean_ours"] == 0.0
    assert out["combat_end_raw_connected_ours"] == 0


def test_combat_reward_counts_examines_and_resets():
    from pol_env.Tribes.py.polybots_env import load_combat_reward_weights

    r = CombatReward(load_combat_reward_weights({}), 30)
    r.reset(_state())
    for t in ("EXAMINE", "MOVE", "EXAMINE"):
        r.step(_state(), {"type": t}, [], {}, "ongoing", False, False, 1, view=None)
    assert r.game_counts["ruins_examined"] == 2
    r.reset(_state())
    assert r.game_counts["ruins_examined"] == 0 and r.last_view is None
