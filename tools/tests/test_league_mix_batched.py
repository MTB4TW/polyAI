"""CHANGELOG 161: the AlphaStar main-agent league mix (winter CHANGELOG 130) on the batched ragged trainer.

The CombatLeague / env tests are winter's tools/tests/test_winter_a1.py (commit b67cea9d) for the ported parts;
the rest covers the batched plumbing: one PFSP table per shard (share_stats / slot_machine.share_league_stats),
SnapshotPool reloading latest.cleanrl_model when it changes, ppo_ragged's league_mix_setup and latest writer.
No Java, no engine.

    .venv/bin/python -m pytest -q tools/tests/test_league_mix_batched.py
"""

import contextlib
import glob
import io
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

# combat env for the imports and this module's tests only: set at import, restored right after the imports and again
# after the module's tests, so it no longer leaks into the other modules pytest collects in the same process
_COMBAT_ENV = {"POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots"}
_SAVED_ENV = {k: os.environ.get(k) for k in _COMBAT_ENV}


def _restore_env():
    for k, v in _SAVED_ENV.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def setUpModule():
    for k, v in _COMBAT_ENV.items():
        os.environ.setdefault(k, v)


def tearDownModule():
    _restore_env()


setUpModule()

from pol_env.Tribes.py import combat_selfplay as S  # noqa: E402
from pol_env.Tribes.py import polybots_env as pe  # noqa: E402
from py_rl.cleanrl.cleanrl import ppo_ragged as ppo_mod  # noqa: E402
from py_rl.cleanrl.cleanrl.ppo_ragged import write_latest_weights  # noqa: E402
from tools.tests.polybots_fakes import FakeBatch, FakeEncoder, FakeEngine  # noqa: E402
from tools.tests.test_polybots_env import gid_of, weights  # noqa: E402

_restore_env()

MIX = "0.35,0.50,0.15"


def make_snapshots(folder, n, start=0):
    paths = []
    for i in range(start, start + n):
        p = os.path.join(folder, f"model_checkpoint_{(i + 1) * 1000}.cleanrl_model")
        for f in (p, p + ".action_interface.json"):
            open(f, "w").close()
        os.utime(p, (i, i))
        paths.append(p)
    return paths


def fake_loader(path, _wrapper):
    return SimpleNamespace(path=path)


def write_latest(folder):
    """latest.cleanrl_model and its sidecar, as ppo.py --league-latest-every writes them."""
    p = os.path.join(folder, S.LATEST_NAME)
    for f in (p, p + ".action_interface.json"):
        with open(f, "w") as fh:
            fh.write("x")
    return p


def old_choose(league, wrapper):
    """CombatLeague.choose before the league mix (reference for the unchanged random stream)."""
    if league._games_since_refresh >= league.refresh_every:
        league.refresh()
    league._games_since_refresh += 1
    if league.scripted is not None and league.rng.random() < league.scripted_prob:
        return league.scripted
    if not league.pool or league.rng.random() < league.simple_prob:
        return None
    while league.pool:
        path = league.pool[int(league.rng.choice(len(league.pool), p=league.weights(league.pool)))]
        if path in league.loaded:
            return league.loaded[path]
        league.loaded[path] = league.loader(path, wrapper)
        for old in [p for p in league.loaded if p not in league.pool]:
            del league.loaded[old]
        return league.loaded[path]
    return None


class LeagueMixTests(unittest.TestCase):
    def league(self, tmp, mix=MIX, **env):
        environ = {"POLYVISION_COMBAT_LEAGUE_SELF_DIR": tmp, "POLYVISION_COMBAT_LEAGUE_SIMPLE_PROB": "0",
                   "POLYVISION_COMBAT_LEAGUE_MAX_SELF": "2", **env}
        if mix is not None:
            environ[S.LEAGUE_MIX_ENV_VAR] = mix
        league = S.CombatLeague(environ, rng=np.random.default_rng(0), loader=fake_loader)
        league._announced = True  # no startup line in the test output
        return league

    def test_parse(self):
        self.assertIsNone(S.parse_league_mix(None))
        self.assertIsNone(S.parse_league_mix(" "))
        self.assertEqual(S.parse_league_mix("0.35,0.50,0.15"), (0.35, 0.5, 0.15))
        for bad in ("0.5,0.5", "0.5,0.6,0.1", "-0.1,0.6,0.5", "a,b,c"):
            with self.assertRaisesRegex(ValueError, "SELF,PFSP,VERIFY"):
                S.parse_league_mix(bad)

    def test_unset_mix_keeps_the_old_random_stream(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_snapshots(tmp, 5)
            env = {"POLYVISION_COMBAT_LEAGUE_SIMPLE_PROB": "0.3", "POLYVISION_COMBAT_LEAGUE_MAX_SELF": "3",
                   S.LEAGUE_ANCESTOR_ENV_VAR: os.path.join(tmp, "model_checkpoint_1000.cleanrl_model")}
            new, ref = self.league(tmp, mix=None, **env), self.league(tmp, mix=None, **env)
            self.assertIsNone(new.mix)
            for i in range(300):
                a, b = new.choose(None), old_choose(ref, None)
                self.assertEqual(getattr(a, "path", None), getattr(b, "path", None))
                won = bool(i % 3)
                new.record(getattr(a, "path", None), won)
                ref.record(getattr(b, "path", None), won)
            self.assertEqual(new.rng.random(), ref.rng.random())
            self.assertEqual(new.stats, ref.stats)
            self.assertNotIn(S.SIMPLE_KEY, new.stats)
            self.assertEqual(new.fixed_bots, {})

    def test_remove_monotonic_suffix_matches_alphastar(self):
        f = S.remove_monotonic_suffix
        self.assertEqual(f([], []), ([], []))
        self.assertEqual(f([0.4], ["a"]), ([], []))                       # one player: nothing left
        self.assertEqual(f([0.9, 0.8, 0.7], "abc"), ([], []))             # all decreasing: nothing left
        self.assertEqual(f([0.5, 0.5], "ab"), ([], []))                   # never strictly increasing
        self.assertEqual(f([0.2, 0.3], "ab"), ([0.2, 0.3], ["a", "b"]))
        self.assertEqual(f([0.5, 0.6, 0.4, 0.3], "abcd"), ([0.5, 0.6], ["a", "b"]))
        self.assertEqual(f([0.1, 0.9, 0.2, 0.8], "abcd"), ([0.1, 0.9, 0.2, 0.8], list("abcd")))

    def test_pfsp_probs(self):
        np.testing.assert_allclose(S.pfsp_probs([0.0, 0.5], "squared"), [0.8, 0.2])
        np.testing.assert_allclose(S.pfsp_probs([0.5, 0.9], "variance"), [0.25 / 0.34, 0.09 / 0.34])
        np.testing.assert_allclose(S.pfsp_probs([1.0, 1.0], "squared"), [0.5, 0.5])  # all ~0: uniform
        np.testing.assert_allclose(S.pfsp_probs([0.0, 0.5], "squared", power=1), [2 / 3, 1 / 3])

    def test_pool_is_every_historical_player(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as other:
            own = make_snapshots(tmp, 5)  # MAX_SELF=2 does not cap the mix's pool
            glob_paths = make_snapshots(other, 2)
            league = self.league(tmp, POLYVISION_COMBAT_LEAGUE_GLOB=os.path.join(other, "*.cleanrl_model"),
                                 POLYVISION_COMBAT_LEAGUE_SIMPLE_PROB="0.35",
                                 **{S.LEAGUE_ANCESTOR_ENV_VAR: glob_paths[0]})  # the ancestor is also a GLOB match
            league.add_fixed_bot(S.CHAMPION_KEY, S.CHAMPION)
            league.refresh()
            self.assertEqual(league.pool, [glob_paths[0]] + own + [glob_paths[1], S.SIMPLE_KEY, S.CHAMPION_KEY])
            self.assertEqual(league.own_history(), [glob_paths[0]] + own)
            # latest.cleanrl_model never becomes a historical player
            write_latest(tmp)
            league.refresh()
            self.assertNotIn(os.path.join(tmp, S.LATEST_NAME), league.pool)

    def test_own_history_is_ordered_by_step_not_mtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for step, mtime in ((20000, 1), (3000, 2), (100000, 0)):
                p = os.path.join(tmp, f"model_checkpoint_{step}.cleanrl_model")
                for f in (p, p + ".action_interface.json"):
                    open(f, "w").close()
                os.utime(p, (mtime, mtime))
                paths.append(p)
            open(os.path.join(tmp, "model_checkpoint_5.cleanrl_model"), "w").close()  # no sidecar: skipped
            league = self.league(tmp)
            self.assertEqual(league.own_history(), [paths[1], paths[0], paths[2]])

    def test_branch_frequencies(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = make_snapshots(tmp, 3)
            write_latest(tmp)
            league = self.league(tmp, POLYVISION_COMBAT_LEAGUE_SIMPLE_PROB="0.5")
            # learner win rates vs own history rise oldest -> newest (1/12, 6/12, 11/12): verification has players
            for path, wins in zip(paths, (0, 5, 10)):
                for g in range(10):
                    league.record(path, g < wins)
            counts = {}
            for _ in range(4000):
                opp = league.choose(None)
                counts[league.last_branch] = counts.get(league.last_branch, 0) + 1
                if league.last_branch == "self":
                    self.assertEqual(opp.path, os.path.join(tmp, S.LATEST_NAME))
                if league.last_branch == "verify":
                    self.assertIn(opp.path, paths)
            self.assertAlmostEqual(counts["pfsp"] / 4000, 0.50, delta=0.03)
            self.assertAlmostEqual(counts["verify"] / 4000, 0.15, delta=0.02)
            self.assertAlmostEqual(counts["self"] / 4000, 0.35, delta=0.03)
            self.assertEqual(set(counts), {"pfsp", "verify", "self"})

    def test_verification_needs_a_win_rate_below_07_and_falls_through(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = make_snapshots(tmp, 3)
            write_latest(tmp)
            league = self.league(tmp, mix="0,0,1")
            for path, wins in zip(paths, (8, 9, 10)):  # rising, but the lowest is 9/12 = 0.75
                for g in range(10):
                    league.record(path, g < wins)
            self.assertIsNone(league._verification_branch(None))
            league.choose(None)
            self.assertEqual(league.last_branch, "self")
            # with no results every rate is 0.5: no rising suffix, nothing to verify either
            fresh = self.league(tmp, mix="0,0,1")
            self.assertIsNone(fresh._verification_branch(None))
            # one rising pair below 0.7: verification plays
            for g in range(10):
                fresh.record(paths[0], False)
            fresh.choose(None)
            self.assertEqual(fresh.last_branch, "verify")

    def test_self_play_reloads_latest_when_it_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            league = self.league(tmp, mix="1,0,0")
            loads = []
            league.loader = lambda path, _w: loads.append(path) or SimpleNamespace(path=path, n=len(loads))
            latest = write_latest(tmp)
            a, b = league.choose(None), league.choose(None)
            self.assertEqual(league.last_branch, "self")
            self.assertIs(a, b)
            self.assertEqual(loads, [latest])
            st = os.stat(latest)
            os.utime(latest, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))  # the trainer rewrote it
            c = league.choose(None)
            self.assertIsNot(c, a)
            self.assertEqual((len(loads), league.latest_loads), (2, 2))

    def test_self_play_fallbacks(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as other:
            glob_paths = make_snapshots(other, 1)
            league = self.league(tmp, mix="1,0,0", POLYVISION_COMBAT_LEAGUE_GLOB=glob_paths[0])
            opp = league.choose(None)  # no latest, no own history: PFSP
            self.assertEqual((league.last_branch, opp.path), ("self_fallback_pfsp", os.path.abspath(glob_paths[0])))
            paths = make_snapshots(tmp, 2)
            league.refresh()
            opp = league.choose(None)  # no latest: the newest own checkpoint
            self.assertEqual((league.last_branch, opp.path), ("self_fallback_newest", paths[-1]))
            latest = write_latest(tmp)

            def loader(path, _w):
                if path == latest:
                    raise RuntimeError("half-written")
                return SimpleNamespace(path=path)

            league.loader = loader
            with contextlib.redirect_stdout(io.StringIO()) as out:
                for _ in range(3):  # an unloadable latest never crashes the worker and is tried once per version
                    opp = league.choose(None)
                    self.assertEqual(league.last_branch, "self_fallback_newest")
            self.assertEqual(out.getvalue().count("latest weights not loadable"), 1)
            self.assertNotIn(latest, league.rejected)

    def test_curriculum_when_latest_wins_too_often(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = make_snapshots(tmp, 3)
            latest = write_latest(tmp)
            league = self.league(tmp, mix="1,0,0")
            for won in [True] * 15 + [False] * 35:  # 16/52 = 0.31 > 0.3: the current weights
                league.record(latest, won)
            league.choose(None)
            self.assertEqual(league.last_branch, "self")
            league.record(latest, False)  # rolling window of 50: one win drops out -> 15/52 = 0.29
            self.assertEqual(len(league.latest_results), S.LATEST_WINDOW)
            self.assertLessEqual(league.latest_win_rate(), 0.3)
            seen = set()
            for _ in range(20):
                opp = league.choose(None)
                self.assertEqual(league.last_branch, "self_curriculum")
                seen.add(opp.path)
            self.assertEqual(seen, set(paths))
            self.assertNotIn(latest, league.stats)  # games vs latest are not a PFSP member's stats

    def test_curriculum_needs_min_games_and_is_not_absorbing(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_snapshots(tmp, 3)
            latest = write_latest(tmp)
            league = self.league(tmp, mix="1,0,0")
            for _ in range(S.MIN_LATEST_GAMES - 1):  # many straight losses, but too few games to trust them
                league.record(latest, False)
            self.assertLessEqual(league.latest_win_rate(), 0.3)
            league.choose(None)
            self.assertEqual(league.last_branch, "self")
            for _ in range(S.LATEST_WINDOW):  # a full window of losses
                league.record(latest, False)
            branches = []
            for _ in range(50):  # 'latest' comes back: each curriculum game forgets one old result
                league.choose(None)
                branches.append(league.last_branch)
                if branches[-1] == "self":
                    break
            self.assertEqual(branches[0], "self_curriculum")
            self.assertEqual(branches[-1], "self")
            # a worker that keeps losing to latest alternates, it never stops measuring latest
            counts = {}
            for _ in range(400):
                league.choose(None)
                counts[league.last_branch] = counts.get(league.last_branch, 0) + 1
                if league.last_branch == "self":
                    league.record(latest, False)
            self.assertGreater(counts["self"], 100)
            # and once it beats latest again the curriculum stops
            for _ in range(S.LATEST_WINDOW):
                league.record(latest, 0.5)  # timeouts are draws (0.5), not losses
            league.choose(None)
            self.assertEqual(league.last_branch, "self")

    def test_mix_scores_timeouts_as_half(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = make_snapshots(tmp, 1)
            latest = write_latest(tmp)
            league = self.league(tmp, mix=MIX)
            for _ in range(4):
                league.record(paths[0], 0.5)
                league.record(latest, 0.5)
            self.assertEqual(league.stats[paths[0]], [4, 2.0])
            self.assertAlmostEqual(league.win_rate(paths[0]), 0.5)
            self.assertAlmostEqual(league.latest_win_rate(), 0.5)
            plain = self.league(tmp, mix=None)  # without a mix: a bool, as before
            plain.record(paths[0], True)
            self.assertEqual(plain.stats[paths[0]], [1, 1])
            self.assertIsInstance(plain.stats[paths[0]][1], int)

    def test_empty_fallback_is_not_recorded_when_simple_is_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            league = self.league(tmp, mix=MIX)  # SIMPLE_PROB 0: simple is not a member
            league.record(None, False)
            self.assertNotIn(S.SIMPLE_KEY, league.stats)

    def test_fixed_bots_are_pfsp_members_with_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_snapshots(tmp, 1)
            league = self.league(tmp, mix="0,1,0", POLYVISION_COMBAT_LEAGUE_SIMPLE_PROB="0.35")
            league.add_fixed_bot(S.CHAMPION_KEY, S.CHAMPION)
            for _ in range(40):
                league.record(None, True)            # the simple opponent: always beaten
                league.record(S.CHAMPION_KEY, False)  # the champion: never
            self.assertEqual(league.stats[S.SIMPLE_KEY], [40, 40])
            self.assertEqual(league.stats[S.CHAMPION_KEY], [40, 0])
            picks = {"simple": 0, "champion": 0, "snapshot": 0}
            for _ in range(2000):
                opp = league.choose(None)
                self.assertEqual(league.last_branch, "pfsp")
                picks["simple" if opp is None else "champion" if opp is S.CHAMPION else "snapshot"] += 1
            # weights (1-x)^2: simple (1/42)^2, champion (41/42)^2, snapshot 0.25
            self.assertGreater(picks["champion"], 1500)
            self.assertLess(picks["simple"], 10)
            self.assertGreater(picks["snapshot"], 200)
            no_simple = self.league(tmp, POLYVISION_COMBAT_LEAGUE_SIMPLE_PROB="0")
            no_simple.refresh()
            self.assertNotIn(S.SIMPLE_KEY, no_simple.pool)

    def test_fixed_bots_need_a_mix_and_polyfish_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                self.league(tmp, mix=None).add_fixed_bot(S.CHAMPION_KEY, S.CHAMPION)
            with self.assertRaises(ValueError):
                self.league(tmp, POLYVISION_COMBAT_LEAGUE_SCRIPTED="polyfish")

    def test_snapshot_cache_is_lru_capped(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_snapshots(tmp, 10)
            league = self.league(tmp, mix="0,1,0", POLYVISION_COMBAT_LEAGUE_CACHE="3")
            league.refresh()
            for _ in range(200):
                opp = league.choose(None)
                self.assertLessEqual(len(league.loaded), 3)
                self.assertEqual(next(reversed(league.loaded)), opp.path)  # the last used is the newest entry

    def test_unloadable_history_snapshot_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = make_snapshots(tmp, 3)
            league = self.league(tmp, mix="0,0,1")
            for g in range(10):
                league.record(paths[0], False)
                league.record(paths[1], g < 5)

            def loader(path, _w):
                if path == paths[0]:
                    raise ValueError("bad")
                return SimpleNamespace(path=path)

            league.loader = loader
            with contextlib.redirect_stdout(io.StringIO()):
                for _ in range(30):
                    league.choose(None)
            self.assertIn(paths[0], league.rejected)
            self.assertNotIn(paths[0], league.own_history())

    def test_tracker_branch_share(self):
        tracker = S.LeagueStatsTracker()
        tracker.add({"combat_league_opponent": "simple", "combat_league_learner_won": 1.0})
        self.assertFalse(any(k.startswith("league/branch_share") for k in tracker.scalars()))
        for b, opp in (("self", "self/latest"), ("self", "self/latest"), ("pfsp", "x"), ("verify", "x")):
            tracker.add({"combat_league_opponent": opp, "combat_league_learner_won": 0.0, "combat_league_branch": b})
        out = tracker.scalars()
        self.assertAlmostEqual(out["league/branch_share/self"], 0.5)
        self.assertAlmostEqual(out["league/branch_share/verify"], 0.25)
        self.assertNotIn("league/pfsp_weight/self/latest", out)
        self.assertIn("league/pfsp_weight/x", out)
        self.assertIn("league/pfsp_weight/simple", out)  # with a mix the simple opponent is a PFSP member
        plain = S.LeagueStatsTracker()
        for opp in ("simple", "x"):
            plain.add({"combat_league_opponent": opp, "combat_league_learner_won": 0.0})
        self.assertNotIn("league/pfsp_weight/simple", plain.scalars())




class LeagueBranchInfoTests(unittest.TestCase):
    def run_game(self, mix, recorded=None):
        class League:
            pool = ["a"]
            last_branch = "verify"

            def __init__(self):
                self.mix = mix

            def choose(self, wrapper):
                return None

            def choose_seat(self):
                return 0

            def record(self, path, won):
                if recorded is not None:
                    recorded.append(won)

            def label(self, path):
                return "simple"

        env = pe.PolybotsCombatEnv(engine=FakeEngine, batch=FakeBatch(capture_seat=0), encoder=FakeEncoder(),
                                   config=pe.PolybotsConfig(max_turns=2), reward_weights=weights(), league=League())
        env.reset(seed=0)
        done = False
        while not done:
            _, _, term, trunc, info = env.step(gid_of(env, "END_TURN"))
            done = term or trunc
        return info

    def test_branch_in_end_info_only_with_a_mix(self):
        self.assertNotIn("combat_league_branch", self.run_game(None))
        self.assertEqual(self.run_game((0.35, 0.5, 0.15))["combat_league_branch"], "verify")

    def test_timeout_is_recorded_as_half_only_with_a_mix(self):
        mixed, plain = [], []
        self.assertEqual(self.run_game((0.35, 0.5, 0.15), mixed)["combat_outcome"], "timeout")
        self.run_game(None, plain)
        self.assertEqual(mixed, [0.5])
        self.assertEqual(plain, [False])



class FakeChampionSeat:
    """Stands in for kevinz917's champion (make_kevinz_seat): plays the rush bot's moves on the fake engine."""

    def __init__(self):
        self.counts = {"moves": 0}

    def reset(self, seed):
        self.seed = seed

    def move_game(self, game):
        self.counts["moves"] += 1
        return pe.rush_move(game.turn(), np.random.default_rng(0))


class ChampionInLeagueTests(unittest.TestCase):
    def make(self, tmp, mix="0,1,0", scripted_prob="0.5"):
        environ = {"POLYVISION_COMBAT_LEAGUE_SELF_DIR": tmp, "POLYVISION_COMBAT_LEAGUE_SIMPLE_PROB": "0",
                   S.LEAGUE_MIX_ENV_VAR: mix}
        league = S.CombatLeague(environ, rng=np.random.default_rng(0), loader=fake_loader)
        league._announced = True
        with mock.patch.dict(os.environ, {pe.LEAGUE_SCRIPTED_ENV_VAR: "champion_polybots",
                                          pe.LEAGUE_SCRIPTED_PROB_ENV_VAR: scripted_prob}), \
                mock.patch.object(pe, "make_kevinz_seat", lambda *a, **k: FakeChampionSeat()):
            env = pe.PolybotsCombatEnv(engine=FakeEngine, batch=FakeBatch(capture_seat=0), encoder=FakeEncoder(),
                                       config=pe.PolybotsConfig(max_turns=2), reward_weights=weights(),
                                       league=league)
        return env, league

    def test_reset_plays_the_champion_sentinel_and_records_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            env, league = self.make(tmp)
            self.assertEqual(env.league_scripted_prob, 0.0)  # no separate fixed share with a mix
            self.assertIn(S.CHAMPION_KEY, league.fixed_bots)
            env.reset(seed=0)  # the champion is the only member: PFSP picks it
            self.assertIsNone(env.snapshot)
            self.assertTrue(env.kevinz_game)
            self.assertEqual(env.league_branch, "pfsp")
            done = False
            while not done:
                _, _, term, trunc, info = env.step(gid_of(env, "END_TURN"))
                done = term or trunc
            self.assertEqual(info["combat_league_opponent"], "champion_polybots")
            self.assertEqual(info["combat_league_branch"], "pfsp")
            self.assertEqual(league.stats[S.CHAMPION_KEY][0], 1)

    def test_scripted_prob_zero_leaves_the_champion_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            env, league = self.make(tmp, scripted_prob="0")
            self.assertNotIn(S.CHAMPION_KEY, league.fixed_bots)
            env.reset(seed=0)
            self.assertFalse(env.kevinz_game)
            self.assertEqual(league.last_branch, "empty")  # nothing in the pool: the simple opponent


class LatestWeightsTests(unittest.TestCase):
    def test_writer_is_atomic_and_never_a_checkpoint(self):
        model = torch.nn.Linear(3, 2)
        meta = {"actor_mode": "legal_features", "n": 1}
        with tempfile.TemporaryDirectory() as tmp:
            moves = []
            real_replace = os.replace

            def spy(src, dst):
                self.assertTrue(os.path.isfile(src))
                self.assertFalse(src.endswith(".cleanrl_model"))  # written under a temporary name first
                moves.append(os.path.basename(dst))
                real_replace(src, dst)

            with mock.patch.object(ppo_mod.os, "replace", spy):
                path = write_latest_weights(tmp, model.state_dict(), meta)
            self.assertEqual(moves, [S.LATEST_NAME + ".action_interface.json", S.LATEST_NAME])  # sidecar first
            self.assertEqual(path, os.path.join(tmp, S.LATEST_NAME))
            self.assertEqual(ppo_mod.LEAGUE_LATEST_NAME, S.LATEST_NAME)
            with open(path + ".action_interface.json") as f:
                self.assertEqual(json.load(f), meta)
            state = torch.load(path, map_location="cpu", weights_only=True)
            self.assertTrue(torch.equal(state["weight"], model.weight))
            self.assertEqual(sorted(os.listdir(tmp)), [S.LATEST_NAME, S.LATEST_NAME + ".action_interface.json"])
            self.assertEqual(glob.glob(os.path.join(tmp, "model_checkpoint_*.cleanrl_model")), [])
            write_latest_weights(tmp, model.state_dict(), meta)  # rewriting replaces in place
            self.assertEqual(len(os.listdir(tmp)), 2)
            ppo_mod.remove_latest_weights(tmp)  # end of training: tools picking the newest *.cleanrl_model
            self.assertEqual(os.listdir(tmp), [])
            ppo_mod.remove_latest_weights(tmp)  # never raises



class SharedStatsTests(unittest.TestCase):
    """One PFSP table per shard (CHANGELOG 161): slot_machine.share_league_stats over the slots' leagues."""

    def leagues(self, tmp, n, mix=MIX):
        environ = {"POLYVISION_COMBAT_LEAGUE_SELF_DIR": tmp, "POLYVISION_COMBAT_LEAGUE_SIMPLE_PROB": "0.35"}
        if mix is not None:
            environ[S.LEAGUE_MIX_ENV_VAR] = mix
        return [S.CombatLeague(environ, rng=np.random.default_rng(i), loader=fake_loader) for i in range(n)]

    def test_share_stats_needs_a_mix(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = self.leagues(tmp, 2, mix=None)
            with self.assertRaises(ValueError):
                b.share_stats(a)

    def test_shard_shares_one_table_and_one_latest_window(self):
        from pol_env.Tribes.py.batched import slot_machine as SM

        with tempfile.TemporaryDirectory() as tmp:
            lgs = self.leagues(tmp, 3)
            slots = [SimpleNamespace(league=lg) for lg in lgs] + [SimpleNamespace(league=None)]
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(SM.share_league_stats(slots, environ={}), 3)
            self.assertIn("share one PFSP win-rate table", out.getvalue())
            snap = os.path.join(tmp, "model_checkpoint_1000.cleanrl_model")
            lgs[1].record(snap, 1.0)
            lgs[2].record(None, 0.0)  # the simple opponent
            lgs[0].record(os.path.join(tmp, S.LATEST_NAME), 0.5)
            for lg in lgs:
                self.assertIs(lg.stats, lgs[0].stats)
                self.assertEqual(lg.stats[snap], [1, 1.0])
                self.assertEqual(lg.stats[S.SIMPLE_KEY], [1, 0.0])
                self.assertEqual(list(lg.latest_results), [0.5])
                self.assertAlmostEqual(lg.win_rate(snap), 2.0 / 3.0)

    def test_slot_mode_and_no_mix_change_nothing(self):
        from pol_env.Tribes.py.batched import slot_machine as SM

        with tempfile.TemporaryDirectory() as tmp:
            lgs = self.leagues(tmp, 2)
            slots = [SimpleNamespace(league=lg) for lg in lgs]
            self.assertEqual(SM.share_league_stats(slots, environ={SM.LEAGUE_SHARED_STATS_ENV_VAR: "slot"}), 0)
            self.assertIsNot(lgs[0].stats, lgs[1].stats)
            plain = self.leagues(tmp, 2, mix=None)
            self.assertEqual(SM.share_league_stats([SimpleNamespace(league=lg) for lg in plain], environ={}), 0)
            self.assertIsNot(plain[0].stats, plain[1].stats)
            with self.assertRaises(ValueError):
                SM.share_league_stats(slots, environ={SM.LEAGUE_SHARED_STATS_ENV_VAR: "global"})


class SnapshotPoolLatestTests(unittest.TestCase):
    """SnapshotPool keys latest.cleanrl_model by (mtime, size) and reloads it when the trainer rewrites it."""

    def test_latest_reloads_other_paths_load_once(self):
        from pol_env.Tribes.py.batched.opponents import snapshot_pool as SP

        self.assertEqual(SP.LATEST_NAME, S.LATEST_NAME)
        loads = []

        def fake_load(path, encoder, memo=True):
            loads.append(os.path.basename(path))
            return SimpleNamespace(path=path, n=len(loads), generator=None)

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(pe, "load_snapshot", fake_load):
            latest = write_latest(tmp)
            other = make_snapshots(tmp, 1)[0]
            pool = SP.SnapshotPool(None)
            a = pool.loader(latest)
            b = pool.loader(latest)
            self.assertIs(a._pool_base, b._pool_base)  # unchanged file: one shared model
            self.assertIsNot(a, b)                     # each slot its own copy (own Generator)
            pool.loader(other)
            pool.loader(other)
            with open(latest, "w") as fh:              # the trainer rewrites it (new size and mtime)
                fh.write("xyz")
            os.utime(latest, ns=(os.stat(latest).st_mtime_ns + 10**9,) * 2)
            c = pool.loader(latest)
            self.assertIsNot(c._pool_base, a._pool_base)
            self.assertEqual(loads, [S.LATEST_NAME, os.path.basename(other), S.LATEST_NAME])
            self.assertEqual(pool.latest_loads, 2)
            self.assertNotIn(latest, pool.base)        # never cached by path alone


class LeagueMixSetupTests(unittest.TestCase):
    """ppo_ragged.league_mix_setup: environment defaults before the shards are built."""

    def args(self, init_from=""):
        return SimpleNamespace(init_from=init_from)

    def test_no_mix_changes_nothing_and_refuses_latest_every(self):
        env = {"POLYVISION_COMBAT_LEAGUE": "1"}
        self.assertEqual(ppo_mod.league_mix_setup(self.args(), {}, "runs/x", environ=env), (None, None))
        self.assertEqual(env, {"POLYVISION_COMBAT_LEAGUE": "1"})
        with self.assertRaises(SystemExit):
            ppo_mod.league_mix_setup(self.args(), {"league_latest_every": 2}, "runs/x", environ=env)

    def test_mix_sets_self_dir_and_ancestor(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {"POLYVISION_COMBAT_LEAGUE": "1", S.LEAGUE_MIX_ENV_VAR: MIX}
            with contextlib.redirect_stdout(io.StringIO()):
                mix, latest_dir = ppo_mod.league_mix_setup(self.args("init/m.cleanrl_model"),
                                                           {"league_latest_every": 3}, tmp, environ=env)
            self.assertEqual(mix, (0.35, 0.5, 0.15))
            self.assertEqual(latest_dir, os.path.abspath(tmp))
            self.assertEqual(env["POLYVISION_COMBAT_LEAGUE_SELF_DIR"], os.path.abspath(tmp))
            self.assertEqual(env[S.LEAGUE_ANCESTOR_ENV_VAR], os.path.abspath("init/m.cleanrl_model"))
            env2 = {"POLYVISION_COMBAT_LEAGUE": "1", S.LEAGUE_MIX_ENV_VAR: MIX,
                    "POLYVISION_COMBAT_LEAGUE_SELF_DIR": "/elsewhere", S.LEAGUE_ANCESTOR_ENV_VAR: "/a.cleanrl_model"}
            with contextlib.redirect_stdout(io.StringIO()):
                _, latest_dir = ppo_mod.league_mix_setup(self.args("i"), {}, tmp, environ=env2)
            self.assertIsNone(latest_dir)  # no --league-latest-every
            self.assertEqual(env2["POLYVISION_COMBAT_LEAGUE_SELF_DIR"], "/elsewhere")
            self.assertEqual(env2[S.LEAGUE_ANCESTOR_ENV_VAR], "/a.cleanrl_model")

    def test_mix_needs_the_league_and_valid_shares(self):
        with self.assertRaises(SystemExit):
            ppo_mod.league_mix_setup(self.args(), {}, "r", environ={S.LEAGUE_MIX_ENV_VAR: MIX})
        with self.assertRaises(SystemExit):
            ppo_mod.league_mix_setup(self.args(), {}, "r", environ={"POLYVISION_COMBAT_LEAGUE": "1",
                                                                    S.LEAGUE_MIX_ENV_VAR: "0.5,0.5"})

    def test_mix_log_counts(self):
        log = ppo_mod.LeagueMixLog()
        nb, no = log.add([(0, {"combat_league_opponent": "champion_polybots", "combat_league_branch": "pfsp",
                               "combat_league_learner_won": 0.0}),
                          (1, {"combat_league_opponent": "self/latest", "combat_league_branch": "self",
                               "combat_league_learner_won": 1.0}),
                          (2, {"combat_outcome": "win"})])
        self.assertEqual(dict(nb), {"pfsp": 1, "self": 1})
        self.assertEqual(log.fmt(no), "champion_polybots:1,self/latest:1")
        self.assertIn("league/branch_share/self", log.tracker.scalars())


class BatchedFlagTests(unittest.TestCase):
    def test_flag_is_ragged_only_and_recorded_only_when_given(self):
        from py_rl.cleanrl.cleanrl import ppo_batched as PB

        base = ["--scheduler", "ragged", "--slots", "4", "--num-envs", "4"]
        with mock.patch.dict(os.environ):  # prepare() exports the batched options
            self._check(PB, base)

    def _check(self, PB, base):
        _, opts = PB.prepare(base)
        self.assertNotIn("league_latest_every", opts)
        _, opts = PB.prepare(base + ["--league-latest-every", "5"])
        self.assertEqual(opts["league_latest_every"], 5)
        _, opts = PB.prepare(base + ["--league-latest-every", "0"])
        self.assertNotIn("league_latest_every", opts)
        with self.assertRaises(SystemExit):
            PB.prepare(["--num-envs", "4", "--league-latest-every", "5"])
