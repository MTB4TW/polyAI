"""tools/evaluate_polybots.py: the 12-tribe sweep, the checkpoint-sidecar interface (any size), N-seat games with
placements, and bit-identity with the 1v1 evaluator when none of them is asked for. No rule data, engine or JVM."""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from pol_env.Tribes.py import environment_contract as EC
from pol_env.Tribes.py import polybots_env as pe
from tools import evaluate_polybots as ev
from tools.tests.polybots_fakes import FakeBatch, FakeEncoder, FakeEngine

REPO = Path(__file__).resolve().parents[2]
BASE_COMMIT = "6272e6de"  # exp/kevin-econ-12tribes before the evaluator port (the 1v1, 4-tribe evaluator)

# The environment version of the 12-tribe main run's checkpoints (tribe inputs, 11x11, no any size).
TRIBES12_VERSION = ("combat_v5_scaled_scalars_horizon_20+unit_status_v1+polybots_extra_v1+tribe_inputs_v3+extra_actions_"
                    "build_road-disband-burn_forest-destroy-make_veteran-heal_others-convert+polybots_r124_v1+"
                    "monuments_v1+wrapper_rules_off_city_wall_mask-unit2_backtrack-village_capture_freeze-village_"
                    "forced_moves-village_progress_moves+rules_polytopia_2_15_r2")


def any_size_version(version, n_players=False):
    from pol_env.Tribes.py.any_size import any_size_version as asv
    v = asv(version)
    return EC.n_players_version(v) if n_players else v


def clean_env(**extra):
    """os.environ without any interface setting the tests probe, plus `extra`."""
    keys = [k for k in os.environ if k.startswith("POLYVISION_")]
    env = {k: v for k, v in os.environ.items() if k not in keys}
    env.update(extra)
    return env


class LearnerTribesTest(unittest.TestCase):
    def test_the_twelve_standard_tribes(self):
        # the table of exp/kevin-allfeat-f3's 12-tribe sweep (polyAI-wt-f3 tools/evaluate_polybots.py)
        f3 = {"aimo": 2, "bardur": pe.TRIBE_BARDUR, "hoodrick": 6, "imperius": pe.TRIBE_IMPERIUS, "kickoo": 8,
              "luxidoor": 9, "oumaji": pe.TRIBE_OUMAJI, "quetzali": 11, "vengir": 12, "xinxi": pe.TRIBE_XIN_XI,
              "yadakk": 14, "zebasi": 15}
        self.assertEqual(ev.LEARNER_TRIBES, f3)
        self.assertFalse(set(ev.LEARNER_TRIBES.values()) & {3, 5, 16, 17})

    def test_cli(self):
        a = ev.parse_args(["--model-path", "x.cleanrl_model"])
        self.assertEqual((a.learner_tribe, a.learner_tribes), ("bardur", ["bardur"]))
        a = ev.parse_args(["--model-path", "x.cleanrl_model", "--learner-tribe", "all"])
        self.assertEqual(a.learner_tribe, "all")
        self.assertEqual([ev.LEARNER_TRIBES[t] for t in a.learner_tribes], [2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15])
        a = ev.parse_args(["--model-path", "x.cleanrl_model", "--learner-tribe", "aimo", "xinxi", "aimo"])
        self.assertEqual((a.learner_tribe, a.learner_tribes), ("aimo,xinxi", ["aimo", "xinxi"]))
        with self.assertRaises(SystemExit):
            ev.parse_args(["--model-path", "x.cleanrl_model", "--learner-tribe", "polaris"])
        with self.assertRaises(SystemExit):  # their engine is Bardur only
            ev.parse_args(["--learner", "kevinz:champion", "--engine", "kevinz", "--learner-tribe", "aimo"])

    def test_sweep_games_are_the_single_tribe_games(self):
        seeds = range(5001, 5004)
        sweep = ev.schedule_tribes(["rush", "champion_polybots"], seeds, (1, 2), 1, (2, 4, 6))
        self.assertEqual(len(sweep), 3 * 2 * 3 * 2)
        for tribe in (2, 4, 6):
            alone = ev.schedule(["rush", "champion_polybots"], seeds, (1, 2), 1, learner_tribe=tribe)
            self.assertEqual([g for g in sweep if g.learner_tribe == tribe], alone)

    def test_summary_by_tribe(self):
        rows = [{"opponent": "rush", "seed": 1, "seat": 1, "map": 1, "learner_tribe": t, "win": w, "loss": 1 - w,
                 "timeout": 0, "stopped": 0, "decisions": 5, "learner_turns": 3} for t, w in ((2, 1), (2, 0), (4, 1))]
        s = ev.summarize_by_learner_tribe(rows)
        self.assertEqual(set(s), {"aimo", "bardur"})
        self.assertEqual((s["aimo"]["games"], s["aimo"]["win_rate"], s["bardur"]["win_rate"]), (2, 0.5, 1.0))
        self.assertEqual(s["aimo"]["by_opponent"]["rush"]["games"], 2)

    def test_pairing_keeps_tribes_apart(self):
        def row(tribe, win, **kw):
            return {"opponent": "rush", "seed": 1, "seat": 1, "map": 1, "learner_tribe": tribe, "win": win, **kw}
        p = ev.paired([row(2, 1), row(4, 0)], [row(2, 0), row(4, 0)])["rush"]
        self.assertEqual((p["games"], p["difference"]), (2, 0.5))
        # a row written before learner_tribe existed is a Bardur row
        legacy = {"opponent": "rush", "seed": 1, "seat": 1, "map": 1, "win": 1}
        self.assertEqual(ev.paired([row(4, 0)], [legacy])["rush"]["games"], 1)
        self.assertNotIn("rush", ev.paired([row(2, 0)], [legacy]))
        # and a 3-seat game never pairs with a 1v1 game
        self.assertNotIn("rush", ev.paired([row(4, 0, n_seats=3, placement=2.0)], [row(4, 0)]))


class NSeatScheduleTest(unittest.TestCase):
    def test_seats_and_tribes(self):
        games = ev.schedule(["rush"], [5001], seats=(1, 2, 3), n_seats=3)
        self.assertEqual(len(games), 3)
        for g in games:
            self.assertEqual(g.n_seats, 3)
            self.assertEqual(g.opponent_tribe, ev.OPPONENT_TRIBES[(5001 - 1) % 3])
            self.assertEqual(g.extra_opponent_tribes, (ev.OPPONENT_TRIBES[(5001 - 1 + 1) % 3],))
            tribes = g.seat_tribes()
            self.assertEqual(tribes[g.seat - 1], pe.TRIBE_BARDUR)
            self.assertEqual(tribes[g.seat % 3], g.opponent_tribe)  # the next seat is opponent 0
            self.assertEqual(sorted(tribes), sorted([pe.TRIBE_BARDUR, g.opponent_tribe, *g.extra_opponent_tribes]))
        g4 = ev.schedule(["rush"], [7], seats=(4,), n_seats=4)[0]
        self.assertEqual(g4.seat_tribes(), [g4.opponent_tribe, *g4.extra_opponent_tribes, pe.TRIBE_BARDUR])

    def test_two_seat_games_are_the_1v1_games(self):
        g = ev.schedule(["rush"], [3], seats=(2,))[0]
        self.assertEqual(g.seat_tribes(), [g.opponent_tribe, g.learner_tribe])
        self.assertEqual(list(g.row_fields()), ["opponent", "seed", "seat", "map", "learner_tribe", "opponent_tribe",
                                                "index"])

    def test_refusals(self):
        with self.assertRaisesRegex(ValueError, "1v1 only"):
            ev.schedule(["champion_polybots"], [1], seats=(1,), n_seats=3)
        with self.assertRaisesRegex(ValueError, "seat 3"):
            ev.schedule(["rush"], [1], seats=(3,))
        with self.assertRaises(ValueError):
            ev.schedule(["rush"], [1], n_seats=5)

    def test_cli(self):
        a = ev.parse_args(["--model-path", "x.cleanrl_model", "--n-seats", "3"])
        self.assertEqual((a.n_seats, a.seats), (3, [1, 2, 3]))
        self.assertEqual(ev.parse_args(["--model-path", "x.cleanrl_model"]).seats, [1, 2])
        for bad in (["--seats", "3"], ["--n-seats", "3", "--opponents", "champion_polybots"],
                    ["--n-seats", "5"], ["--n-seats", "3", "--engine", "kevinz"], ["--size", "9"],
                    ["--size", "14", "--engine", "kevinz"]):
            with self.assertRaises(SystemExit):
                ev.parse_args(["--model-path", "x.cleanrl_model", *bad])
        with self.assertRaises(SystemExit):
            ev.parse_args(["--learner", "champion_polybots", "--n-seats", "3"])
        self.assertEqual(ev.parse_args(["--model-path", "x.cleanrl_model", "--size", "16"]).size, 16)


class CheckpointSettingsTest(unittest.TestCase):
    def meta(self, version, **kw):
        return {"phase1_environment_version": version, **kw}

    def test_an_11x11_checkpoint(self):
        s = ev.checkpoint_settings(self.meta(TRIBES12_VERSION), clean_env())
        self.assertEqual((s["any_size"], s["env"]), (False, {}))
        self.assertEqual(s["interface"][EC.TRIBE_INPUTS_ENV_VAR], "1")  # the tribe inputs come from the sidecar
        with self.assertRaisesRegex(SystemExit, "11x11 only"):
            ev.checkpoint_settings(self.meta(TRIBES12_VERSION), clean_env(), size=14)
        with self.assertRaisesRegex(SystemExit, "POLYVISION_ANY_SIZE"):
            ev.checkpoint_settings(self.meta(TRIBES12_VERSION), clean_env(POLYVISION_ANY_SIZE="1"))
        self.assertFalse(ev.checkpoint_settings(self.meta(TRIBES12_VERSION), clean_env(POLYVISION_ANY_SIZE="0"))
                         ["any_size"])
        with self.assertRaises(SystemExit):  # a hand-set interface flag that differs from the sidecar
            ev.checkpoint_settings(self.meta(TRIBES12_VERSION), clean_env(POLYVISION_TRIBE_INPUTS="0"))
        with self.assertRaises(SystemExit):
            ev.checkpoint_settings(self.meta(TRIBES12_VERSION), clean_env(POLYVISION_N_PLAYERS="1"))

    def test_an_any_size_checkpoint(self):
        meta = self.meta(any_size_version(TRIBES12_VERSION), supported_sizes=[11, 14], any_size_padded_size=14)
        env = clean_env()
        s = ev.checkpoint_settings(meta, env, size=11)
        self.assertNotIn("POLYVISION_ANY_SIZE", env)  # nothing set in the caller's environment
        self.assertEqual(s["env"], {"POLYVISION_ANY_SIZE": "1"})
        self.assertEqual((s["padded_size"], s["supported_sizes"], s["size_in_training_mix"]), (14, [11, 14], True))
        s = ev.checkpoint_settings(meta, env, size=20)
        self.assertEqual((s["padded_size"], s["size_in_training_mix"]), (20, False))
        self.assertFalse(s["n_player_inputs"])
        with self.assertRaisesRegex(SystemExit, "POLYVISION_ANY_SIZE"):
            ev.checkpoint_settings(meta, clean_env(POLYVISION_ANY_SIZE="0"))
        bare = ev.checkpoint_settings(self.meta(any_size_version(TRIBES12_VERSION)), env, size=16)
        self.assertEqual((bare["padded_size"], bare["size_in_training_mix"]), (16, None))

    def test_an_n_player_checkpoint(self):
        meta = self.meta(any_size_version(TRIBES12_VERSION, n_players=True))
        s = ev.checkpoint_settings(meta, clean_env(), n_seats=3)
        self.assertTrue(s["n_player_inputs"])
        self.assertEqual(s["interface"][EC.N_PLAYERS_ENV_VAR], "1")

    def test_baseline_mismatch(self):
        self.assertEqual(ev.baseline_mismatch({"size": 11, "n_seats": 2}, {"size": 11}), [])
        self.assertEqual(len(ev.baseline_mismatch({"size": 14, "n_seats": 3}, {"size": 11})), 2)


class FakeNGame:
    """A duck-typed EngineGame for N seats: every move ends the turn. `eliminate` [(round, seat)]: the seat is out from
    that round (its turns are skipped); `win` (round, seat): the game ends there with that winner."""

    def __init__(self, eliminate=(), win=None):
        self.eliminate, self.win = list(eliminate), win
        self.batch = SimpleNamespace()

    def reset(self, seed, tribes, map_preset, mode, action_limit):
        self.seats = list(range(1, len(tribes) + 1))
        self.tribes = {s: int(t) for s, t in zip(self.seats, tribes)}
        self.turns_ended = {s: 0 for s in self.seats}
        self.kills = {s: 0 for s in self.seats}
        self.eliminated, self.decisions, self._mover, self.round = [], 0, 1, 0
        self.status, self._winner = pe.STATUS_PLAYING, 0

    def playing(self):
        return self.status == pe.STATUS_PLAYING

    def mover(self):
        return self._mover

    def turn(self):
        return SimpleNamespace()

    def other_turn(self):
        return None

    def tribe_pair(self, seat):
        return (self.tribes[seat], None)

    def winner(self):
        return self._winner

    def reason(self):
        return ""

    def play(self, index):
        self.decisions += 1
        self.turns_ended[self._mover] += 1
        nxt = self._mover
        while True:
            nxt = nxt % len(self.seats) + 1
            if nxt == 1:
                self.round += 1
                for r, s in self.eliminate:
                    if r <= self.round and s not in self.eliminated:
                        self.eliminated.append(s)
            if nxt not in self.eliminated:
                break
        if self.win is not None and self.round >= self.win[0]:
            self.status, self._winner = pe.STATUS_ENDED, self.win[1]
        self._mover = nxt
        return "EndTurn"


class NSeatPlayTest(unittest.TestCase):
    def play(self, game, seat, n=3, max_turns=5):
        g = ev.schedule(["rush"], [5001], seats=(seat,), n_seats=n)[0]
        learner = SimpleNamespace(move=lambda turn, turns_ended: 0)
        state = {"tribes": {"0": {"cities": 1}, "1": {"cities": 2}}}
        with mock.patch.object(pe, "combat_state_from_views", lambda *a: state):
            return ev.play_game(game, g, learner, lambda turn: 0, max_turns, metrics=False)

    def test_timeout_ranks_the_survivors_equal(self):
        row = self.play(FakeNGame(), seat=2)
        self.assertEqual((row["outcome"], row["placement"], row["placement_reward"]), ("timeout", 2.0, 0.0))
        self.assertEqual((row["n_seats"], row["learner_eliminated"], row["eliminated_seats"]), (3, 0, []))
        self.assertEqual(row["learner_turns"], 5)

    def test_learner_eliminated_first_places_last(self):
        row = self.play(FakeNGame(eliminate=[(2, 1)]), seat=1, n=4)
        self.assertEqual((row["outcome"], row["placement"], row["placement_reward"]), ("loss", 4.0, -1.0))
        self.assertEqual(row["learner_eliminated"], 1)
        self.assertEqual(row["learner_turns"], 2)  # it stopped when the learner was out

    def test_win_after_an_elimination(self):
        row = self.play(FakeNGame(eliminate=[(1, 3)], win=(3, 2)), seat=2)
        self.assertEqual((row["outcome"], row["win"], row["placement"]), ("win", 1, 1.0))
        self.assertEqual(row["eliminated_seats"], [3])
        row = self.play(FakeNGame(eliminate=[(1, 3)], win=(3, 1)), seat=2)
        self.assertEqual((row["outcome"], row["placement"]), ("loss", 2.0))  # beaten by seat 1, ahead of seat 3

    def test_summary_and_pairing_report_placement(self):
        rows = [self.play(FakeNGame(), seat=2), self.play(FakeNGame(eliminate=[(2, 1)]), seat=1),
                self.play(FakeNGame(eliminate=[(1, 1)], win=(3, 3)), seat=3)]
        s = ev.summarize(rows)["rush"]
        self.assertAlmostEqual(s["mean_placement"], (2.0 + 3.0 + 1.0) / 3)
        self.assertAlmostEqual(s["first_place_rate"], 1 / 3)
        self.assertAlmostEqual(s["last_place_rate"], 1 / 3)
        self.assertAlmostEqual(s["win_rate"], 1 / 3)
        self.assertIn("mean_placement_reward", s)
        better = [dict(r, placement=1.0, win=1) for r in rows]
        p = ev.paired(better, rows)["rush"]
        self.assertAlmostEqual(p["placement_difference"], (-1.0 - 2.0 + 0.0) / 3)

    def test_each_seat_gets_its_own_policy(self):
        g = ev.schedule(["rush"], [5001], seats=(1,), n_seats=4)[0]
        seen = []
        policies = [lambda turn, k=k: seen.append(k) or 0 for k in range(3)]
        learner = SimpleNamespace(move=lambda turn, turns_ended: 0)
        with mock.patch.object(pe, "combat_state_from_views", lambda *a: None):
            ev.play_game(FakeNGame(), g, learner, policies[0], 2, metrics=False, extra_opponents=policies[1:])
        self.assertEqual(seen, [0, 1, 2, 0, 1, 2])  # seats 2, 3, 4 in turn order


def _base_module():
    """tools/evaluate_polybots.py as it was before the port (BASE_COMMIT), or None without git history."""
    try:
        src = subprocess.run(["git", "show", f"{BASE_COMMIT}:tools/evaluate_polybots.py"], cwd=REPO,
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "evaluate_polybots_base.py")
    with open(path, "w") as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location("evaluate_polybots_base", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


BASE = _base_module()


@unittest.skipIf(BASE is None, f"needs git history with {BASE_COMMIT}")
class FlagsOffBitIdenticalTest(unittest.TestCase):
    """With none of the new options, the schedule, every episode row (but its wall-clock duration), the summary and the
    pairing are exactly the pre-port evaluator's."""

    def play(self, mod, batch, seat, max_turns=4, metrics=False):
        game = pe.EngineGame(batch, FakeEngine)
        g = mod.schedule(["rush"], [3], seats=(seat,))[0]
        tr_cache = {}

        def act(vec, ids, valid, feats):
            legal = tr_cache["legal"]
            gids = [int(x) for x in ids[valid]]
            caps = [x for x in gids if legal[x - 1]["type"] == "CAPTURE"]
            trains = [x for x in gids if legal[x - 1]["type"] != "END_TURN"]
            ends = [x for x in gids if legal[x - 1]["type"] == "END_TURN"]
            return caps[0] if caps else (trains[0] if trains else ends[0])

        enc = FakeEncoder()
        real_encode = enc.encode

        def encode(obs, legal, turns):
            tr_cache["legal"] = legal
            return real_encode(obs, legal, turns)

        enc.encode = encode
        learner = pe.PolicySeat(enc, act)
        row = mod.play_game(game, g, learner, lambda turn: pe.rush_move(turn, None), max_turns, metrics=metrics)
        row.pop("duration_seconds")
        return row

    def test_schedule(self):
        for args in ((["rush", "heuristic", "champion_polybots"], range(1, 7)),
                     (["rush"], range(5001, 5005), (2,), 1, pe.TRIBE_OUMAJI, (7, 4))):
            self.assertEqual(ev.schedule(*args), [ev.Game(**BASE.asdict(g)) for g in BASE.schedule(*args)])
            self.assertEqual([g.row_fields() for g in ev.schedule(*args)],
                             [BASE.asdict(g) for g in BASE.schedule(*args)])

    def test_rows_summary_pairing(self):
        cases = [(dict(capture_seat=1, capture_turn=1), 1, 4), (dict(capture_seat=2, capture_turn=1), 1, 4),
                 (dict(capture_seat=0), 2, 3), (dict(refuse=True), 1, 4), (dict(capture_seat=2, capture_turn=2), 2, 5)]
        new, old = [], []
        for kw, seat, turns in cases:
            for metrics in (False, True):
                a = self.play(ev, FakeBatch(**kw), seat, turns, metrics)
                b = self.play(BASE, FakeBatch(**kw), seat, turns, metrics)
                self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))
                new.append(a)
                old.append(b)
        self.assertEqual(json.dumps(ev.summarize(new), sort_keys=True), json.dumps(BASE.summarize(old), sort_keys=True))
        flipped = [dict(r, win=1 - r["win"]) for r in old]
        self.assertEqual(json.dumps(ev.paired(new, flipped), sort_keys=True),
                         json.dumps(BASE.paired(old, flipped), sort_keys=True))

    def test_cli_defaults(self):
        argv = ["--model-path", "x.cleanrl_model", "--seed-start", "5001", "--seeds", "4", "--opponents", "rush"]
        a, b = vars(ev.parse_args(argv)), vars(BASE.parse_args(argv))
        new_only = {"n_seats", "learner_tribes"}
        self.assertEqual(set(a) - set(b), new_only)
        a.pop("output_root"), b.pop("output_root")  # the copy of the old module lives outside the repository
        self.assertEqual({k: v for k, v in a.items() if k not in new_only}, b)


if __name__ == "__main__":
    unittest.main()
