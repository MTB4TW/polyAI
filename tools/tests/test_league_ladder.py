"""tools/league_ladder.py: Bradley-Terry fit, anchoring, draws, caching and the roster (no engine needed)."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tools import league_ladder as ll


def roster(*specs, held=()):
    return [ll.Player(name, spec, name in held) for name, spec in specs]


PLAYERS = roster(("m1", "model:runs/x/a.cleanrl_model"), ("champ", "champion_polybots"), ("heur", "heuristic"),
                 ("m2", "model:/abs/b.cleanrl_model"), ("rush", "rush"), held=("rush",))


def synthetic_games(elos, n_games, rng, draw_rate=0.0):
    games = {}
    for i in range(len(elos)):
        for j in range(i + 1, len(elos)):
            p = ll.expected_score(elos[i], elos[j])
            draws = rng.random(n_games) < draw_rate
            wins = rng.random(n_games) < (p - draw_rate / 2) / (1 - draw_rate)
            games[(i, j)] = np.where(draws, 0.5, wins.astype(float))
    return games


def write_pair(games_dir: Path, learner, opp, outcomes, finished=True, meta=True):
    folder = games_dir / ll.pair_id(learner, opp)
    folder.mkdir(parents=True)
    with open(folder / "episodes.jsonl", "w") as fh:
        for o in outcomes:
            fh.write(json.dumps({"outcome": o, **{k: int(o == k) for k in ("win", "loss", "timeout", "stopped")}}) + "\n")
    if finished:
        (folder / "summary.json").write_text(json.dumps({"finished": "2026-12-12T00:00:00", "games": len(outcomes)}))
    if meta:
        (folder / "ladder_pair.json").write_text(json.dumps({"learner": {"name": learner}, "opponent": {"name": opp}}))
    return folder


class BradleyTerryTest(unittest.TestCase):
    def test_recovers_known_strengths(self):
        true = np.array([1000.0, 1200.0, 800.0, 1100.0, 950.0])
        games = synthetic_games(true, 2000, np.random.default_rng(3))
        W, N = ll.totals(games, len(true))
        elo = ll.fit_bt(W, N, anchor=0, prior_draws=0)
        self.assertAlmostEqual(elo[0], 1000.0, places=6)
        np.testing.assert_allclose(elo, true, atol=25)

    def test_draws_count_as_half(self):
        true = np.array([1000.0, 1150.0, 900.0])
        games = synthetic_games(true, 3000, np.random.default_rng(5), draw_rate=0.3)
        W, N = ll.totals(games, 3)
        np.testing.assert_allclose(ll.fit_bt(W, N, 0, prior_draws=0), true, atol=25)
        all_draws = {(0, 1): np.full(50, 0.5)}
        W, N = ll.totals(all_draws, 2)
        np.testing.assert_allclose(ll.fit_bt(W, N, 0), [1000.0, 1000.0], atol=1e-6)
        three_quarters = {(0, 1): np.array([1.0, 0.5, 1.0, 0.5] * 50)}  # player 0 scores 75% vs the anchor 1
        W, N = ll.totals(three_quarters, 2)
        elo = ll.fit_bt(W, N, 1, prior_draws=0)
        self.assertAlmostEqual(elo[0] - 1000.0, 400 * np.log10(3), places=4)

    def test_anchor_moves_the_scale_only(self):
        true = np.array([1000.0, 1300.0, 700.0])
        games = synthetic_games(true, 500, np.random.default_rng(1))
        W, N = ll.totals(games, 3)
        a, b = ll.fit_bt(W, N, 0, prior_draws=0), ll.fit_bt(W, N, 2, prior_draws=0)  # the prior follows the anchor
        self.assertAlmostEqual(a[0], 1000.0, places=6)
        self.assertAlmostEqual(b[2], 1000.0, places=6)
        np.testing.assert_allclose(np.diff(a), np.diff(b), atol=1e-3)

    def test_perfect_record_and_no_games(self):
        games = {(0, 1): np.ones(20), (1, 2): np.full(20, 0.5)}  # 0 never loses; 3 never plays
        W, N = ll.totals(games, 4)
        elo = ll.fit_bt(W, N, anchor=1)
        self.assertTrue(np.isfinite(elo[0]) and elo[0] > 1300)
        self.assertTrue(np.isnan(elo[3]))
        self.assertAlmostEqual(elo[1], 1000.0, places=6)

    def test_bootstrap_is_seeded_and_brackets(self):
        true = np.array([1000.0, 1200.0])
        games = synthetic_games(true, 200, np.random.default_rng(2))
        a = ll.bootstrap(games, 2, 0, reps=50, seed=7)
        b = ll.bootstrap(games, 2, 0, reps=50, seed=7)
        np.testing.assert_array_equal(a, b)
        lo, hi = np.percentile(a[:, 1], [2.5, 97.5])
        self.assertLess(lo, 1200.0)
        self.assertGreater(hi, 1200.0)
        self.assertTrue(np.all(a[:, 0] == 1000.0))


class PairsTest(unittest.TestCase):
    def test_orientation_and_skipped_bot_pairs(self):
        pairs = [(a.name, b.name) for a, b in ll.all_pairs(PLAYERS)]
        self.assertEqual(len(pairs), 10 - 1)  # 5 players, heuristic-rush skipped
        self.assertNotIn(("heur", "rush"), pairs)
        self.assertNotIn(("rush", "heur"), pairs)
        self.assertIn(("m1", "m2"), pairs)  # two models: roster order
        self.assertIn(("m2", "champ"), pairs)  # a model is the learner
        self.assertIn(("champ", "heur"), pairs)  # else the champion
        self.assertIn(("m1", "rush"), pairs)

    def test_monuments_model_is_the_learner(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            players = roster(("old", "model:old.cleanrl_model"), ("new", "model:new.cleanrl_model"),
                             ("champ", "champion_polybots"))
            base = "combat_v5+polybots_r124_v1"
            for name, version in (("old", base), ("new", base + "+monuments_v1")):
                (root / f"{name}.cleanrl_model").write_bytes(b"")
                (root / f"{name}.cleanrl_model.action_interface.json").write_text(
                    json.dumps({"phase1_environment_version": version}))
            self.assertTrue(ll.has_monuments(players[1], root) and not ll.has_monuments(players[0], root))
            pairs = [(a.name, b.name) for a, b in ll.all_pairs(players, root)]
            self.assertIn(("new", "old"), pairs)  # monuments first, despite roster order
            self.assertIn(("old", "champ"), pairs)
            self.assertEqual([(a.name, b.name) for a, b in ll.missing_pairs(players, root / "games", root=root)],
                             pairs)
            # no readable sidecars: roster order
            self.assertIn(("old", "new"), [(a.name, b.name) for a, b in ll.all_pairs(players, root / "nowhere")])

    def test_missing_pairs_caching(self):
        with tempfile.TemporaryDirectory() as tmp:
            games = Path(tmp)
            self.assertEqual(len(ll.missing_pairs(PLAYERS, games)), 9)
            write_pair(games, "m1", "champ", ["win"])
            write_pair(games, "heur", "champ", ["loss"])  # the other orientation counts too
            write_pair(games, "m2", "champ", ["win"], finished=False)  # unfinished: still missing
            missing = {(a.name, b.name) for a, b in ll.missing_pairs(PLAYERS, games)}
            self.assertEqual(len(missing), 7)
            self.assertNotIn(("m1", "champ"), missing)
            self.assertNotIn(("champ", "heur"), missing)
            self.assertIn(("m2", "champ"), missing)
            only = {(a.name, b.name) for a, b in ll.missing_pairs(PLAYERS, games, only="m2")}
            self.assertEqual(only, {("m1", "m2"), ("m2", "champ"), ("m2", "heur"), ("m2", "rush")})

    def test_build_command(self):
        args = SimpleNamespace(seeds=40, seed_start=5001, max_turns=20, nice=None)
        root = Path("/repo")
        cmd = ll.build_command(PLAYERS[0], PLAYERS[3], args, Path("/out/games"), python="py", root=root)
        self.assertEqual(cmd[:4], ["py", "/repo/tools/evaluate_polybots.py", "--model-path", "/repo/runs/x/a.cleanrl_model"])
        self.assertIn("snapshot:/abs/b.cleanrl_model", cmd)
        for flag, value in (("--learner-tribe", "oumaji"), ("--policy", "argmax"), ("--device", "cpu"),
                            ("--seeds", "40"), ("--seed-start", "5001"), ("--eval-id", "m1__vs__m2"),
                            ("--output-root", "/out/games"), ("--max-turns", "20"), ("--unit-safety", "off")):
            self.assertEqual(cmd[cmd.index(flag) + 1], value)
        self.assertEqual(cmd[cmd.index("--seats") + 1:cmd.index("--seats") + 3], ["1", "2"])
        champ = ll.build_command(PLAYERS[1], PLAYERS[2], args, Path("/g"), python="py", root=root)
        self.assertEqual(champ[2:4], ["--learner", "champion_polybots"])
        self.assertEqual(champ[champ.index("--opponents") + 1], "heuristic")
        self.assertEqual(champ[champ.index("--unit-safety") + 1], "off")  # the evaluator accepts off for any learner

    def test_play_pair_error_is_a_failed_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            games = Path(tmp) / "games"
            games.mkdir()
            (games / "_logs").write_text("a file where the log folder should be")
            args = SimpleNamespace(seeds=1, seed_start=5001, max_turns=20, nice=None)
            self.assertEqual(ll.play_pair(PLAYERS[1], PLAYERS[2], args, games), ("champ__vs__heur", -1))


class FitTest(unittest.TestCase):
    def test_collect_and_ladder(self):
        with tempfile.TemporaryDirectory() as tmp:
            games_dir = Path(tmp)
            write_pair(games_dir, "m1", "champ", ["win"] * 6 + ["loss"] * 2 + ["timeout"] * 2)
            write_pair(games_dir, "m1", "rush", ["win"] * 10)
            write_pair(games_dir, "champ", "heur", ["win"] * 8 + ["loss"] * 2 + ["stopped"], meta=False)
            write_pair(games_dir, "m2", "champ", ["loss"] * 3, finished=False)  # ignored
            names = [p.name for p in PLAYERS]
            games, stopped = ll.collect_games(games_dir, names)
            self.assertEqual(sorted(games), [(0, 1), (0, 4), (1, 2)])
            self.assertAlmostEqual(games[(0, 1)].mean(), 0.7)
            self.assertEqual(stopped[(1, 2)], 1)
            ladder = ll.build_ladder(PLAYERS, games, stopped, "champ", reps=30, seed=0)
            rows = {r["name"]: r for r in ladder["players"]}
            self.assertEqual(rows["champ"]["elo"], 1000.0)
            self.assertGreater(rows["m1"]["elo"], 1000.0)
            self.assertIsNone(rows["m2"]["elo"])
            self.assertEqual(rows["m2"]["games"], 0)
            self.assertAlmostEqual(rows["m1"]["win_rate_vs_anchor"], 0.7)
            self.assertEqual(rows["m1"]["min_win_rate_vs"], "champ")  # rush is held out
            self.assertAlmostEqual(rows["m1"]["win_rate_vs_held_out"], 1.0)
            self.assertAlmostEqual(rows["champ"]["min_win_rate"], 0.3)
            self.assertEqual(rows["champ"]["min_win_rate_vs"], "m1")
            self.assertTrue(np.isfinite(rows["rush"]["elo"]))  # zero wins, kept finite by the prior
            self.assertLessEqual(rows["m1"]["elo_low"], rows["m1"]["elo"])
            self.assertGreaterEqual(rows["m1"]["elo_high"], rows["m1"]["elo"])
            self.assertEqual(ladder["stopped_games"], 1)
            self.assertTrue(rows["rush"]["one_sided"] and not rows["m1"]["one_sided"])
            self.assertIn("not canonical", ladder["label"])
            self.assertAlmostEqual(ladder["payoff"]["champ"]["m1"]["win_rate"], 0.3)
            md = ll.render_markdown(ladder, PLAYERS)
            self.assertIn("polybots diagnostic (not canonical)", md)
            self.assertIn("rush (H)", md)
            with self.assertRaises(ValueError):
                ll.build_ladder(PLAYERS, games, stopped, "nobody")


class RosterTest(unittest.TestCase):
    def test_parse_and_add(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "roster.json"
            ll.add_player(path, "s11", "model:runs/s11.cleanrl_model")
            ll.add_player(path, "rush", "rush", held_out=True, note="validation")
            players = ll.load_roster(path)
            self.assertEqual([p.name for p in players], ["s11", "rush"])
            self.assertTrue(players[1].held_out and players[1].is_fixed_bot and not players[0].held_out)
            self.assertTrue(players[0].is_model)
            self.assertIn("not canonical", json.loads(path.read_text())["label"])
            with self.assertRaises(ValueError):
                ll.add_player(path, "s11", "heuristic")  # duplicate name
        for bad in ([{"name": "x", "spec": "random"}], [{"name": "x", "spec": "model:foo.pt"}],
                    [{"name": "a__vs__b", "spec": "rush"}], [{"name": "_probe", "spec": "rush"}],
                    [{"name": ".x", "spec": "rush"}], [{"name": "x", "spec": "rush"}, {"name": "x", "spec": "heuristic"}]):
            with self.assertRaises(ValueError):
                ll.parse_roster(bad)
        self.assertEqual(len(ll.parse_roster({"players": [{"name": "c", "spec": "champion_polybots"}]})), 1)

    def test_committed_roster_parses(self):
        players = ll.load_roster(ll.REPO_ROOT / "outputs/league/roster.json")
        self.assertIn("champion_polybots", [p.spec for p in players])
        self.assertTrue(any(p.held_out for p in players))

    def test_dev_seeds_only(self):
        ll.parse_args(["play", "--seeds", "200", "--seed-start", "5001"])
        ll.parse_args(["play", "--seeds", "100", "--seed-start", "1"])
        for bad in (["--seed-start", "101"], ["--seed-start", "5001", "--seeds", "201"], ["--seed-start", "20000"]):
            with self.assertRaises(SystemExit):
                ll.parse_args(["play", *bad])


if __name__ == "__main__":
    unittest.main()
