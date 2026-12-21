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


# --- CHANGELOG 228: snapshot anchors, step window, uncertainty, rates, splits ---------------------------------------
import json
import os
import threading

from py_rl.cleanrl.cleanrl.combat_metrics import (elo_fit, read_snapshot_ratings, snapshot_rating_path,
                                                  snapshot_stem, write_snapshot_rating)


def _g(opp, outcome, **kw):
    return dict({"combat_league_opponent": opp, "combat_outcome": outcome}, **kw)


def _pool(tmp_path, ratings):
    pool = tmp_path / "pool"
    pool.mkdir(exist_ok=True)
    for stem, r in ratings.items():
        write_snapshot_rating(str(pool / f"{stem}.cleanrl_model"), r, step=1)
    return str(pool)


def test_snapshot_stem_labels(tmp_path):
    pool = str(tmp_path / "pool")
    assert snapshot_stem("pool/main_250000", pool) == "main_250000"
    assert snapshot_stem("pool/mexp_c3", pool + "/") == "mexp_c3"
    for label in ("self/latest", "main/latest", "pool/latest", "self/model_checkpoint_5", CHAMP, "simple",
                  "otherrun/main_1", None):
        assert snapshot_stem(label, pool) is None, label


def test_rating_sidecars_round_trip_and_skip_bad(tmp_path):
    pool = tmp_path / "pool"
    pool.mkdir()
    p = write_snapshot_rating(str(pool / "main_10.cleanrl_model"), 1042.5, step=10, role="main")
    assert p == snapshot_rating_path(str(pool / "main_10.cleanrl_model")) == str(pool / "main_10.elo.json")
    assert json.load(open(p))["role"] == "main"
    assert write_snapshot_rating(str(pool / "main_20.cleanrl_model"), float("nan")) is None
    (pool / "broken.elo.json").write_text("{not json")
    (pool / "norating.elo.json").write_text("{}")
    assert read_snapshot_ratings(str(pool)) == {"main_10": 1042.5}
    assert not list(pool.glob("*.cleanrl_model*"))  # never matches the league's *.cleanrl_model globs


def test_concurrent_rating_writes_never_tear(tmp_path):
    pool = tmp_path / "pool"
    pool.mkdir()
    stems = [f"{p}_{i}" for p in ("main", "mexp_c", "lexp_c") for i in range(20)]
    errors = []

    def writer(stem):  # each snapshot has one writer, but many write at once and one rewrites repeatedly
        for k in range(10):
            if write_snapshot_rating(str(pool / f"{stem}.cleanrl_model"), 1000 + k) is None:
                errors.append(stem)

    def reader():
        for _ in range(50):
            for r in read_snapshot_ratings(str(pool)).values():
                assert 1000 <= r <= 1009

    threads = [threading.Thread(target=writer, args=(s,)) for s in stems] + [threading.Thread(target=reader)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert read_snapshot_ratings(str(pool)) == {s: 1009.0 for s in stems}
    assert not [f for f in os.listdir(pool) if ".tmp" in f]


def test_snapshot_anchors_scored_latest_and_unrated_ignored(tmp_path):
    pool = _pool(tmp_path, {"main_100": 1200.0})
    t = EloTracker({CHAMP: 1000.0}, window=100, snapshot_dir=pool)
    n = t.add([(0, _g("pool/main_100", "win")), (1, _g("pool/main_200", "win")),  # unrated: ignored
               (2, _g("self/latest", "win")), (3, _g("main/latest", "loss")), (4, _g(CHAMP, "loss"))], step=10)
    assert n == 2
    s = t.scalars()
    assert s["elo/games_snapshots"] == 1 and s["elo/games_in_window"] == 2
    assert s["elo/estimate_fixed_only"] < 1000 and s["elo/snapshots_rated"] == 1
    # a snapshot named like a fixed anchor stays the fixed anchor (fixed anchors are the scale)
    u = EloTracker({"pool/main_100": 900.0}, snapshot_dir=pool)
    u.add([(0, _g("pool/main_100", "win"))])
    assert list(u.games["pool/main_100"])[0][0] == 1.0 and not u.snapshot_games
    # off: snapshot games are ignored, the scalars are the old ones
    v = EloTracker({CHAMP: 1000.0}, window=100)
    v.add([(0, _g("pool/main_100", "win")), (1, _g(CHAMP, "loss"))], step=10)
    assert set(v.scalars()) == {"elo/estimate", "elo/games_in_window", "elo/score_champion_polybots",
                                "elo/games_champion_polybots"}


def test_ratings_reloaded_every_n_rollouts(tmp_path):
    pool = _pool(tmp_path, {})
    t = EloTracker({CHAMP: 1000.0}, snapshot_dir=pool, snapshot_reload=3)
    assert t.add([(0, _g("pool/mexp_c1", "win"))]) == 0  # rollout 0: rescanned, nothing rated
    write_snapshot_rating(os.path.join(pool, "mexp_c1.cleanrl_model"), 1100.0)
    assert t.add([(0, _g("pool/mexp_c1", "win"))]) == 0  # rollouts 1, 2: not rescanned yet
    assert t.add([(0, _g("pool/mexp_c1", "win"))]) == 0
    assert t.add([(0, _g("pool/mexp_c1", "win"))]) == 1  # rollout 3: rescanned


def test_snapshot_only_role_gets_an_estimate_and_publishes(tmp_path):
    """The main exploiter never plays the champion: its estimate comes from main's rated snapshots."""
    pool = _pool(tmp_path, {"main_250000": 1100.0})
    t = EloTracker({CHAMP: 1000.0}, snapshot_dir=pool, snapshot_min_games=20)
    t.add([(i, _g("pool/main_250000", "win" if i % 4 else "loss")) for i in range(10)], step=5)
    assert math.isfinite(t.scalars()["elo/estimate"]) and "elo/estimate_fixed_only" not in t.scalars()
    assert t.publish_rating(os.path.join(pool, "mexp_c1.cleanrl_model"), 6, "main_exploiter") is None  # 10 < 20
    t.add([(i, _g("pool/main_250000", "win" if i % 4 else "loss")) for i in range(10)], step=7)
    p = t.publish_rating(os.path.join(pool, "mexp_c1.cleanrl_model"), 8, "main_exploiter")
    rec = json.load(open(p))
    assert rec["role"] == "main_exploiter" and rec["step"] == 8 and rec["games"] == 20
    assert abs(rec["rating"] - t.scalars()["elo/estimate"]) < 1e-9 and rec["rating"] > 1100
    assert t.snapshot_ratings["mexp_c1"] == rec["rating"]  # rated at once, no rescan needed
    off = EloTracker({CHAMP: 1000.0})
    off.add([(0, _g(CHAMP, "win"))] * 30)
    assert off.publish_rating(os.path.join(pool, "main_9.cleanrl_model")) is None


def test_step_window_drops_old_games_and_keeps_maxlen():
    t = EloTracker({CHAMP: 1000.0}, window=50, window_steps=1000)
    t.add([(0, _g(CHAMP, "loss", polybots_learner_tribe=10))] * 10, step=100)
    t.add([(0, _g(CHAMP, "win", polybots_learner_tribe=4))] * 10, step=900)
    s = t.scalars()
    assert s["elo/games_champion_polybots"] == 20 and s["elo/window_oldest_step"] == 100
    t.add([(0, _g(CHAMP, "win", polybots_learner_tribe=4))] * 5, step=1500)  # cutoff 500: the step-100 games go
    s = t.scalars()
    assert s["elo/games_champion_polybots"] == 15 and s["elo/score_champion_polybots"] == 1.0
    assert s["elo/window_oldest_step"] == 900
    assert "Oumaji" not in t.tribe_games or not t.tribe_games["Oumaji"]  # the tribe windows too
    t.add([(0, _g(CHAMP, "loss"))] * 100, step=1600)
    assert t.scalars()["elo/games_champion_polybots"] == 50  # the count cap still holds


def test_step_window_prunes_snapshot_games(tmp_path):
    pool = _pool(tmp_path, {"main_1": 1000.0})
    t = EloTracker({CHAMP: 1000.0}, snapshot_dir=pool, window_steps=100)
    t.add([(0, _g("pool/main_1", "win"))], step=0)
    t.add([(0, _g(CHAMP, "win"))], step=500)
    assert not t.snapshot_games and t.scalars()["elo/games_snapshots"] == 0


def test_fisher_ci_matches_formula_and_shrinks():
    games = [(1000, 1.0)] * 30 + [(1000, 0.0)] * 10
    est, se = elo_fit(games)
    p = 1 / (1 + 10 ** ((1000 - est) / 400))
    assert abs(se - 1 / math.sqrt(41 * p * (1 - p) * (math.log(10) / 400) ** 2)) < 1e-9  # 40 games + 1 prior
    assert elo_fit(games * 4)[1] < se
    assert all(math.isnan(x) for x in elo_fit([]))
    t = EloTracker({CHAMP: 1000.0}, detail=True)
    t.add([(0, _g(CHAMP, o)) for o in ["win"] * 30 + ["loss"] * 10])
    s = t.scalars()
    assert abs(s["elo/ci95_low"] - (est - 1.96 * se)) < 1e-6 and abs(s["elo/ci95_high"] - (est + 1.96 * se)) < 1e-6
    assert "elo/ci95_low" not in EloTracker({CHAMP: 1000.0}).scalars()


def test_per_anchor_outcome_rates():
    t = EloTracker({CHAMP: 1000.0}, detail=True)
    t.add([(0, _g(CHAMP, o)) for o in ["win", "win", "timeout", "loss"]])
    s = t.scalars()
    assert (s["elo/win_rate_champion_polybots"], s["elo/timeout_rate_champion_polybots"],
            s["elo/loss_rate_champion_polybots"], s["elo/score_champion_polybots"]) == (0.5, 0.25, 0.25, 0.625)


def test_champion_splits_with_minimum_count():
    t = EloTracker({CHAMP: 1000.0}, window=500, detail=True)
    t.add([(0, _g(CHAMP, "win", polybots_board_size=11, polybots_learner_seat=0, polybots_learner_tribe=10))] * 25)
    t.add([(0, _g(CHAMP, "loss", polybots_board_size=16, combat_end_raw_learner_seat=1.0,
                  polybots_learner_tribe=4))] * 25)
    t.add([(0, _g(CHAMP, "loss", polybots_board_size=14, polybots_learner_seat=1, polybots_learner_tribe=4))] * 5)
    s = t.scalars()
    assert s["elo_split/size11"] > 1000 > s["elo_split/size16"]
    assert "elo_split/size14" not in s and s["elo_split_games/size14"] == 5
    assert s["elo_split_games/seat1"] == 30 and s["elo_split/seat0"] > 1000
    assert s["elo_split/oumaji"] > 1000 > s["elo_split/non_oumaji"] and s["elo_split_games/non_oumaji"] == 30
    assert not any(k.startswith("elo_split") for k in EloTracker({CHAMP: 1000.0}).scalars())


def test_save_load_carries_steps_snapshots_and_details(tmp_path):
    pool = _pool(tmp_path, {"main_1": 1150.0})
    kw = dict(window=100, window_steps=1000, snapshot_dir=pool, detail=True)
    t = EloTracker({CHAMP: 1000.0}, **kw)
    t.add([(0, _g(CHAMP, "win", polybots_board_size=11, polybots_learner_seat=0, polybots_learner_tribe=10))] * 25
          + [(1, _g("pool/main_1", "loss", polybots_learner_tribe=4))] * 25, step=400)
    path = str(tmp_path / "elo_window.json")
    t.save(path)
    saved = json.load(open(path))
    assert saved["games"][CHAMP] == [1.0] * 25  # the older keys keep their shapes
    assert all(len(g) == 2 for g in saved["tribe_games"]["Oumaji"])
    u = EloTracker({CHAMP: 1000.0}, **kw)
    assert u.load(path, step=400) == 50
    assert u.scalars() == t.scalars()
    w = EloTracker({CHAMP: 1000.0}, window=100)  # snapshot anchors off: snapshot games (and their tribe games) left out
    assert w.load(path) == 25 and "Bardur" not in w.tribe_games
    x = EloTracker({CHAMP: 1000.0}, **kw)  # a file newer than the checkpoint: steps clamped to the resume step
    x.load(path, step=300)
    assert x.latest_step == 300 and {r[1] for r in x.games[CHAMP]} == {300}


def test_load_old_file_dates_games_at_the_resume_step(tmp_path):
    path = str(tmp_path / "old.json")
    json.dump({"anchors": {CHAMP: 1000.0}, "games": {CHAMP: [1.0, 0.0, 0.5]},
               "tribe_games": {"Oumaji": [[1000.0, 1.0], [1000.0, 0.0]]}}, open(path, "w"))
    t = EloTracker({CHAMP: 1000.0}, window_steps=1000)
    assert t.load(path, step=5000) == 3
    assert [r[1] for r in t.games[CHAMP]] == [5000] * 3 and [g[2] for g in t.tribe_games["Oumaji"]] == [5000] * 2
    t.add([(0, _g(CHAMP, "win"))], step=6500)  # 1000 steps later the old games are gone
    assert t.scalars()["elo/games_champion_polybots"] == 1 and not t.tribe_games["Oumaji"]
    u = EloTracker({CHAMP: 1000.0})  # no step given: undated, kept as before
    assert u.load(path) == 3 and [r[1] for r in u.games[CHAMP]] == [None] * 3


def test_from_env_new_settings(tmp_path):
    base = {"POLYVISION_ELO_ANCHORS": f"{CHAMP}=1000"}
    t = EloTracker.from_env(base)
    assert (t.snapshot_dir, t.window_steps, t.detail) == (None, 0, False)
    env = dict(base, POLYVISION_ELO_SNAPSHOT_ANCHORS="1", POLYVISION_ELO_WINDOW_STEPS="200000",
               POLYVISION_ELO_DETAIL="1", POLYVISION_ELO_SNAPSHOT_RELOAD="4", POLYVISION_ELO_SNAPSHOT_MIN_GAMES="7")
    t = EloTracker.from_env(env, pool_dir=str(tmp_path / "pool"))
    assert (t.snapshot_dir, t.window_steps, t.detail, t.snapshot_reload, t.snapshot_min_games) == (
        str(tmp_path / "pool"), 200000, True, 4, 7)
    assert EloTracker.from_env(dict(env, POLYVISION_ELO_SNAPSHOT_DIR="/x/pool")).snapshot_dir == "/x/pool"
    assert EloTracker.from_env(env).snapshot_dir is None  # no pool folder: off (with a warning)
    assert EloTracker.from_env({"POLYVISION_ELO_SNAPSHOT_ANCHORS": "1"}) is None  # fixed anchors stay required


def test_snapshots_share_one_prior():
    """CHANGELOG 228: many lightly played snapshot anchors do not shrink the estimate toward them (one prior shared by
    the snapshots, the fixed anchors keep one each), and the interval does not count a virtual draw per snapshot."""
    p = 1.0 / (1.0 + 10 ** (-200 / 400.0))  # a 1300 player against 1100
    many = [(1100.0 + 0.1 * k, p) for k in range(60) for _ in range(2)]
    one = [(1100.0, p)] * 120
    old_est, old_se = elo_fit(many)  # a prior per anchor: pulled toward 1100
    est, se = elo_fit(many, fixed_ratings=[1000.0])
    one_est, one_se = elo_fit(one, fixed_ratings=[1000.0])
    assert old_est < 1240 and abs(est - 1300) < 5 and abs(est - one_est) < 5
    assert se > old_se and abs(se - one_se) < 1.0
    # the fixed anchors keep a prior each: without snapshots the fit is unchanged
    fixed = [(1000.0, 1.0)] * 30 + [(1055.0, 0.0)] * 10
    assert elo_fit(fixed, fixed_ratings=[1000.0, 1055.0]) == elo_fit(fixed)
    assert math.isfinite(elo_from_games([(1100.0, 1.0)] * 20, fixed_ratings=[1000.0]))  # still finite


def test_tracker_uses_the_shared_prior(tmp_path):
    ratings = {f"main_{k}": 1100.0 + 0.1 * k for k in range(60)}
    pool = _pool(tmp_path, ratings)
    t = EloTracker({CHAMP: 1000.0}, snapshot_dir=pool, snapshot_min_games=1)
    t.add([(0, _g(f"pool/{s}", o)) for s in ratings for o in ("win", "win", "win", "loss")], step=1)
    est = t.scalars()["elo/estimate"]
    assert abs(est - elo_fit(t.snapshot_pairs(), fixed_ratings=[1000.0])[0]) < 1e-9
    assert est > elo_fit(t.snapshot_pairs())[0] + 20
    rec = json.load(open(t.publish_rating(os.path.join(pool, "main_99.cleanrl_model"), 2, "main")))
    assert abs(rec["rating"] - est) < 1e-9


def test_main_self_checkpoints_count_as_pool_copies(tmp_path):
    pool = _pool(tmp_path, {"main_250140": 1100.0})
    assert snapshot_stem("self/model_checkpoint_250140", pool, "main") == "main_250140"
    for label in ("self/latest", "self/model_checkpoint_x", "otherrun/model_checkpoint_250140"):
        assert snapshot_stem(label, pool, "main") is None, label
    t = EloTracker({CHAMP: 1000.0}, snapshot_dir=pool, self_alias="main")
    assert t.add([(0, _g("self/model_checkpoint_250140", "win")), (1, _g("self/model_checkpoint_9", "win")),
                  (2, _g("pool/main_250140", "loss"))]) == 2  # checkpoint 9 has no rated pool copy
    assert len(t.snapshot_games["main_250140"]) == 2
    exp = EloTracker({CHAMP: 1000.0}, snapshot_dir=pool)  # no alias (the exploiters): self/ never counts
    assert exp.add([(0, _g("self/model_checkpoint_250140", "win"))]) == 0
    env = {"POLYVISION_ELO_ANCHORS": f"{CHAMP}=1000"}
    assert EloTracker.from_env(env, pool_dir=pool, self_alias="main").self_alias is None  # snapshot anchors off
    env["POLYVISION_ELO_SNAPSHOT_ANCHORS"] = "1"
    assert EloTracker.from_env(env, pool_dir=pool, self_alias="main").self_alias == "main"


def test_reset_windows_forgets_the_old_agent(tmp_path):
    pool = _pool(tmp_path, {"main_1": 1100.0})
    t = EloTracker({CHAMP: 1000.0}, snapshot_dir=pool, snapshot_min_games=5, window_steps=1000)
    t.add([(0, _g("pool/main_1", "win", polybots_learner_tribe=4)), (1, _g(CHAMP, "win"))] * 10, step=50)
    t.reset_windows()
    assert t.publish_rating(os.path.join(pool, "mexp_c4.cleanrl_model"), 60) is None  # no games left
    assert not t.snapshot_pairs() and not t.fixed_pairs() and not t.tribe_games and t.latest_step == 50
    t.add([(0, _g("pool/main_1", "loss"))] * 6, step=70)
    rec = json.load(open(t.publish_rating(os.path.join(pool, "mexp_c4.cleanrl_model"), 80)))
    assert rec["games"] == 6 and rec["rating"] < 1100
    t.save(str(tmp_path / "elo_window.json"))
    t2 = EloTracker({CHAMP: 1000.0}, snapshot_dir=pool)
    t2.load(str(tmp_path / "elo_window.json"), step=80)
    assert len(t2.snapshot_pairs()) == 6 and not t2.fixed_pairs()


# --- CHANGELOG 229: Elo change per wall-clock hour --------------------------------------------------------------------
def test_elo_rate_off_by_default_and_parses():
    from py_rl.cleanrl.cleanrl.combat_metrics import EloRate

    assert EloRate.from_env({}) is None
    assert EloRate.from_env({"POLYVISION_ELO_RATE_HOURS": "0"}) is None
    assert EloRate.from_env({"POLYVISION_ELO_RATE_HOURS": "x"}) is None
    assert EloRate.from_env({"POLYVISION_ELO_RATE_HOURS": "2"}).hours == 2.0


def test_elo_rate_slope_window_and_since_start():
    from py_rl.cleanrl.cleanrl.combat_metrics import EloRate

    r = EloRate(2.0)
    r.add(0.0, 500.0)
    assert "elo/per_hour" not in r.scalars() and r.scalars()["elo/change_since_start"] == 0.0
    r.add(0.1, 510.0)
    assert "elo/per_hour_since_start" not in r.scalars()  # under 0.25 h
    for i in range(2, 41):  # 0.2 .. 4.0 h: +100 Elo/h for the first 2 h, then flat at 700
        h = i / 10
        r.add(h, 500.0 + 100.0 * min(h, 2.0))
    s = r.scalars()
    assert abs(s["elo/per_hour"]) < 1e-6  # the last 2 h are flat
    assert abs(s["elo/per_hour_since_start"] - 50.0) < 1e-6 and s["elo/change_since_start"] == 200.0
    assert r.samples[0][0] >= 2.0 - 1e-9  # pruned to the window
    r2 = EloRate(10.0)
    for i in range(0, 31):
        r2.add(i / 10, 1000.0 + 30.0 * i / 10)
    assert abs(r2.scalars()["elo/per_hour"] - 30.0) < 1e-6
    r2.add(float("nan"), 1.0)
    r2.add(3.1, float("nan"))
    assert len(r2.samples) == 31


def test_elo_rate_clock_going_back_starts_over():
    from py_rl.cleanrl.cleanrl.combat_metrics import EloRate

    r = EloRate(2.0)
    for i in range(10):
        r.add(5 + i / 10, 600.0 + i)
    r.add(0.0, 400.0)
    assert list(r.samples) == [(0.0, 400.0)] and r.first == (0.0, 400.0)


def test_elo_rate_save_load_keeps_first_sample(tmp_path):
    from py_rl.cleanrl.cleanrl.combat_metrics import EloRate

    r = EloRate(1.0)
    for i in range(30):
        r.add(i / 10, 500.0 + 10.0 * i / 10)
    path = str(tmp_path / "elo_rate.json")
    r.save(path)
    r2 = EloRate(1.0)
    assert r2.load(path) == len(r.samples) and r2.first == (0.0, 500.0)
    assert r2.scalars() == r.scalars()
    assert EloRate(1.0).load(str(tmp_path / "missing.json")) == 0
    (tmp_path / "bad.json").write_text("{")
    assert EloRate(1.0).load(str(tmp_path / "bad.json")) == 0
