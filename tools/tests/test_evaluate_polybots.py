"""tools/evaluate_polybots.py on the scripted fake engine (no rule data, no engine build, no JVM)."""

import unittest

from pol_env.Tribes.py import polybots_env as pe
from tools import evaluate_polybots as ev
from tools.tests.polybots_fakes import FakeBatch, FakeEncoder, FakeEngine


class ScheduleTest(unittest.TestCase):
    def test_games_are_keyed_and_tribes_cycle(self):
        games = ev.schedule(["rush", "heuristic"], range(1, 4))
        self.assertEqual(len(games), 2 * 3 * 2)
        self.assertEqual([g.opponent_tribe for g in games[:6:2]], [7, 13, 10])
        self.assertEqual(len({g.key for g in games}), len(games))
        self.assertTrue(all(g.learner_tribe == pe.TRIBE_BARDUR for g in games))

    def test_training_seeds_are_refused(self):
        with self.assertRaises(ValueError):
            ev.schedule(["rush"], [pe.TRAINING_SEED_BASE])


class PlayGameTest(unittest.TestCase):
    def play(self, batch, seat, max_turns=4, trace=False):
        game = pe.EngineGame(batch, FakeEngine)
        g = ev.Game("rush", 3, seat, 1, pe.TRIBE_BARDUR, pe.TRIBE_IMPERIUS, 0)
        tr_cache = {}

        def act(vec, ids, valid, feats):
            legal = tr_cache["legal"]
            gids = [int(x) for x in ids[valid]]
            caps = [x for x in gids if legal[x - 1]["type"] == "CAPTURE"]
            ends = [x for x in gids if legal[x - 1]["type"] == "END_TURN"]
            return caps[0] if caps else ends[0]

        enc = FakeEncoder()
        real_encode = enc.encode

        def encode(obs, legal, turns):
            tr_cache["legal"] = legal
            return real_encode(obs, legal, turns)

        enc.encode = encode
        learner = pe.PolicySeat(enc, act)
        return ev.play_game(game, g, learner, lambda turn: pe.rush_move(turn, None), max_turns, trace=trace)

    def test_win_when_the_learner_captures(self):
        row = self.play(FakeBatch(capture_seat=1, capture_turn=1), seat=1)
        self.assertEqual(row["outcome"], "win")
        self.assertEqual(row["learner_turns"], 1)
        self.assertEqual(row["own_cities"], 1)
        self.assertNotIn("trace", row)

    def test_trace(self):
        row = self.play(FakeBatch(capture_seat=0), seat=1, max_turns=3, trace=True)
        self.assertEqual([t[0] for t in row["trace"]], [0, 1, 2])
        self.assertTrue(all(len(t) == len(ev.TRACE_FIELDS) for t in row["trace"]))

    def test_loss_and_timeout_and_seat_two(self):
        self.assertEqual(self.play(FakeBatch(capture_seat=2, capture_turn=1), seat=1)["outcome"], "loss")
        row = self.play(FakeBatch(capture_seat=0), seat=2, max_turns=3)
        self.assertEqual(row["outcome"], "timeout")
        self.assertEqual((row["learner_turns"], row["opponent_turns"]), (3, 3))
        self.assertEqual(row["seat"], 2)

    def test_stopped(self):
        row = self.play(FakeBatch(refuse=True), seat=1)
        self.assertEqual(row["outcome"], "stopped")
        self.assertIn("outside scope", row["stop_reason"])


class SummaryTest(unittest.TestCase):
    def rows(self, wins):
        return [{"opponent": "rush", "seed": i // 2 + 1, "seat": i % 2 + 1, "map": 1, "win": w, "loss": 1 - w,
                 "timeout": 0, "stopped": 0, "decisions": 10, "learner_turns": 5} for i, w in enumerate(wins)]

    def test_summarize(self):
        s = ev.summarize(self.rows([1, 0, 1, 1]))["rush"]
        self.assertEqual((s["games"], s["win_rate"], s["win_rate_seat1"], s["win_rate_seat2"]), (4, 0.75, 1.0, 0.5))

    def test_paired(self):
        p = ev.paired(self.rows([1, 0, 1, 1]), self.rows([0, 0, 1, 0]))["rush"]
        self.assertEqual((p["games"], p["difference"], p["candidate_only_wins"], p["baseline_only_wins"]), (4, 0.5, 2, 0))

    def test_cli_defaults(self):
        a = ev.parse_args(["--model-path", "x.cleanrl_model"])
        self.assertEqual((a.opponents, a.seeds, a.seats, a.map, a.policy), (["rush", "heuristic"], 100, [1, 2], 1, "argmax"))
        self.assertEqual((a.first_seed, a.trace), (1, False))
        self.assertEqual(ev.parse_args(["--model-path", "x", "--first-seed", "20001"]).first_seed, 20001)


if __name__ == "__main__":
    unittest.main()
