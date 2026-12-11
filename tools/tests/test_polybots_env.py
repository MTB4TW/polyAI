"""pol_env/Tribes/py/polybots_env.py: combat training on polybots-engine.

Most tests use a scripted fake engine and a fake encoder (tools/tests/polybots_fakes.py): no engine build, no JVM.
Opt-in tests:
- POLYVISION_RUN_JAVA_TESTS=1: the real Tribes wrapper encodes the fake engine's turns (observation shapes).
- engine_fast installed with its rules (0.2.0+ carries them; older builds need ENGINE_FAST_RULES): real engine
  games with the scripted bots; with POLYVISION_RUN_JAVA_TESTS=1 as well, a short real rollout of the training env
  with random legal actions.

    .venv/bin/python -m unittest tools.tests.test_polybots_env
"""

import json
import os
import unittest
import unittest.mock
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pol_env.Tribes.py import polybots_env as pe
from tools import arena_bot as ab
from tools.tests.polybots_fakes import KINDS, FakeBatch, FakeEncoder, FakeEngine, legal_slots, tile

RUN_JAVA = os.environ.get("POLYVISION_RUN_JAVA_TESTS") == "1"


def weights(**over):
    w = pe.load_combat_reward_weights({})
    w.update(over)
    return w


def make_env(batch=None, encoder=None, **cfg):
    config = pe.PolybotsConfig(**{"max_turns": 5, **cfg})
    return pe.PolybotsCombatEnv(engine=FakeEngine, batch=batch or FakeBatch(), encoder=encoder or FakeEncoder(),
                                config=config, reward_weights=weights())


def gid_of(env, kind, **match):
    """The global id of a legal action the policy is offered (by type and fields)."""
    gid_of_raw = {raw: gid for gid, raw in env._enc.id_to_raw.items()}
    offered = set(legal_slots(env._info()))
    for raw, a in enumerate(env._tr.legal):
        if a["type"] == kind and all(a.get(k) == v for k, v in match.items()) and gid_of_raw.get(raw) in offered:
            return gid_of_raw[raw]
    raise AssertionError(f"no legal {kind} {match}: {[a['type'] for a in env._tr.legal]}")


class EngineGameTest(unittest.TestCase):
    def setUp(self):
        self.game = pe.EngineGame(FakeBatch(), FakeEngine)
        self.game.reset(5, [4, 7])

    def test_turn_is_the_arena_turn_of_the_mover(self):
        t = self.game.turn()
        self.assertEqual(self.game.mover(), 1)
        self.assertEqual(t.tiles.shape, (len(FakeEngine.TILE_PLANES), 121))
        self.assertEqual(pe.move_kinds(t), ["Train", "Move", "EndTurn"])  # sorted by kind id, as the engine
        tr = ab.translate(t, 0)
        self.assertIn("END_TURN", [a["type"] for a in tr.legal])
        self.assertEqual(self.game.other_turn().seat, 2)

    def test_play_counts_turns_and_switches_mover(self):
        self.game.play(pe.end_turn_index(self.game.turn()))
        self.assertEqual(self.game.turns_ended, {1: 1, 2: 0})
        self.assertEqual(self.game.mover(), 2)

    def test_unit_ids_follow_moves_until_the_next_snapshot(self):
        t = self.game.turn()
        move = pe.move_kinds(t).index("Move")
        self.game.play(move)  # (3, 3) -> (4, 4)
        self.assertEqual(self.game.unit_id(4, 4), ab.unit_id_at(3, 3, 11))
        self.assertNotIn(self.game.unit_id(3, 3), (ab.unit_id_at(3, 3, 11), ab.unit_id_at(4, 4, 11)))
        self.game.snapshot_ids()
        self.assertEqual(self.game.unit_id(4, 4), ab.unit_id_at(4, 4, 11))

    def test_rejected_move_raises(self):
        with self.assertRaises(RuntimeError):
            self.game.play(99)


class ScriptedBotTest(unittest.TestCase):
    def test_rush_trains_moves_toward_a_target_captures_then_ends(self):
        game = pe.EngineGame(FakeBatch(capture_seat=0, village_capture=True), FakeEngine)
        game.reset(1, [4, 7])
        rng = np.random.default_rng(0)
        kinds = [game.play(pe.rush_move(game.turn(), rng)) for _ in range(4)]
        self.assertEqual(kinds, ["Train", "Move", "Capture", "EndTurn"])
        self.assertEqual(game.batch.units[1]["xy"], (5, 2))  # onto the village, the nearest target

    def test_rush_ends_the_turn_when_no_move_gets_closer(self):
        game = pe.EngineGame(FakeBatch(capture_seat=0), FakeEngine)
        game.reset(1, [4, 7])  # the only move does not get the warrior closer to the village at (5, 2)
        self.assertEqual([game.play(pe.rush_move(game.turn(), None)) for _ in range(2)], ["Train", "EndTurn"])

    def test_rush_captures_first(self):
        game = pe.EngineGame(FakeBatch(capture_seat=1, capture_turn=0), FakeEngine)
        game.reset(1, [4, 7])
        self.assertEqual(game.play(pe.rush_move(game.turn(), None)), "Capture")
        self.assertEqual(game.status, pe.STATUS_ENDED)
        self.assertEqual(game.winner(), 1)

    def test_rush_attacks_by_preview(self):
        game = pe.EngineGame(FakeBatch(capture_seat=0), FakeEngine)
        game.reset(1, [4, 7])
        t = game.turn()
        attack = [KINDS["Attack"], tile(3, 3), tile(4, 4), -1, -1, -1]
        t.moves = np.vstack([t.moves, attack]).astype(np.int32)
        t.previews = np.vstack([t.previews, [1, 5, 2, 4]]).astype(np.int16)  # deals 5, takes 2
        self.assertEqual(pe.rush_move(t, None), len(t.moves) - 1)
        t.previews[-1] = [1, 2, 9, 4 | 2]  # the attacker would die
        self.assertNotEqual(pe.rush_move(t, None), len(t.moves) - 1)

    def test_random_never_resigns(self):
        game = pe.EngineGame(FakeBatch(), FakeEngine)
        game.reset(1, [4, 7])
        t = game.turn()
        t.moves = np.vstack([t.moves, [KINDS["Resign"], -1, -1, -1, -1, -1]]).astype(np.int32)
        rng = np.random.default_rng(0)
        self.assertTrue(all(pe.move_kinds(t)[pe.random_move(t, rng)] != "Resign" for _ in range(50)))


class StateTest(unittest.TestCase):
    def setUp(self):
        self.game = pe.EngineGame(FakeBatch(capture_seat=0), FakeEngine)
        self.game.reset(1, [4, 7])

    def test_combat_state_counts_each_side_from_its_own_view(self):
        s = pe.combat_state_from_views(self.game.turn(), self.game.other_turn(), {1: 2, 2: 0}, tick=3)
        self.assertEqual(s["tribes"]["0"], {"cities": 1, "score": 1000, "kills": 2})
        self.assertEqual(s["tribes"]["1"], {"cities": 1, "score": 900, "kills": 0})
        self.assertEqual(sorted((u["tribe"], u["x"], u["y"]) for u in s["units"]), [(0, 3, 3), (1, 7, 7)])
        self.assertEqual(sum(c != -1 for col in s["tileCity"] for c in col), 18)  # two 3x3 territories
        self.assertEqual(s["units"][0]["cost"], 2)

    def test_merge_views_fills_what_the_learner_cannot_see(self):
        mine = self.game.turn()
        merged = pe.merge_views(mine, self.game.other_turn())
        names = FakeEngine.TILE_PLANES
        ex, kind = names.index("explored"), names.index("unit_kind")
        self.assertEqual(int(mine.tiles[ex][tile(9, 9)]), -1)
        self.assertEqual(int(merged.tiles[ex][tile(9, 9)]), 1)
        self.assertEqual(int(merged.tiles[kind][tile(7, 7)]), 2)  # their warrior, outside our sight
        self.assertEqual(int(mine.tiles[kind][tile(7, 7)]), -1)
        obs = ab.translate(merged, 0).obs
        self.assertEqual(sorted(c["tribeID"] for c in obs["city"].values()), [0, 1])


class RewardTest(unittest.TestCase):
    def state(self, my_cities=1, their_cities=1, kills=(0, 0)):
        cities = [{"id": i, "tribe": 0, "x": 0, "y": i, "capital": i == 0, "level": 1, "population": 0,
                   "populationNeed": 2} for i in range(my_cities)]
        cities += [{"id": 50 + i, "tribe": 1, "x": 9, "y": i, "capital": i == 0, "level": 1, "population": 0,
                    "populationNeed": 2} for i in range(their_cities)]
        return {"size": 11, "tick": 0, "units": [], "cities": cities, "tileCity": [[-1] * 11 for _ in range(11)],
                "road": [[False] * 11 for _ in range(11)],
                "tribes": {"0": {"cities": my_cities, "score": 0, "kills": kills[0]},
                           "1": {"cities": their_cities, "score": 0, "kills": kills[1]}}}

    def test_potential_change_and_outcome(self):
        r = pe.CombatReward(weights(), max_turns=20)
        r.reset(self.state())
        end = {"type": "END_TURN"}
        step = r.step(self.state(my_cities=2), end, [end], {"tribes": {"0": {"star": 0}}}, "ongoing", False, False, 1)
        self.assertAlmostEqual(step["reward"], 1.0)  # one city of advantage
        step = r.step(self.state(my_cities=2, kills=(1, 0)), end, [end], {}, "win", True, False, 2)
        self.assertAlmostEqual(step["reward"], 30.0 + 0.25)
        self.assertAlmostEqual(r.components["outcome"], 30.0)

    def test_star_hoard_event_uses_the_wrapper_code(self):
        r = pe.CombatReward(weights(star_hoard=0.1), max_turns=20)
        r.reset(self.state())
        end = {"type": "END_TURN"}
        step = r.step(self.state(), end, [end], {"tribes": {"0": {"star": 15}}}, "ongoing", False, False, 1)
        self.assertAlmostEqual(step["events"], -0.5)


class EnvTest(unittest.TestCase):
    def test_reset_info_has_the_policy_inputs_and_contract(self):
        env = make_env()
        obs, info = env.reset(seed=3)
        self.assertEqual(obs.shape, (6,))
        for k in ("legal_global_ids_padded", "legal_action_valid_mask", "legal_action_features_padded",
                  "phase1_environment_version", "map_width"):
            self.assertIn(k, info)
        self.assertIn(pe.VERSION_MARKER, info["phase1_environment_version"])
        self.assertEqual(info["polybots_learner_seat"], 1)
        self.assertEqual(env.batch.resets[-1]["tribes"][0], pe.TRIBE_BARDUR)
        self.assertGreaterEqual(env.batch.resets[-1]["seeds"][0], pe.TRAINING_SEED_BASE)
        self.assertEqual(env.batch.resets[-1]["mode"], pe.MODE_MIGHT)

    def test_seed_reproduces_the_game_setup(self):
        a, b = make_env(), make_env()
        a.reset(seed=11)
        b.reset(seed=11)
        self.assertEqual(a.batch.resets, b.batch.resets)

    def test_capturing_the_capital_wins(self):
        env = make_env(batch=FakeBatch(capture_seat=1, capture_turn=1))
        env.reset(seed=0)
        _, r, term, trunc, info = env.step(gid_of(env, "END_TURN"))
        self.assertFalse(term or trunc)
        self.assertEqual(info["combat_outcome"], "ongoing")
        _, r, term, trunc, info = env.step(gid_of(env, "CAPTURE", capture_type="CITY"))
        self.assertTrue(term)
        self.assertFalse(trunc)
        self.assertEqual(info["combat_outcome"], "win")
        self.assertEqual(info["combat_win"], 1)
        self.assertGreaterEqual(r, 30.0 - 2.0)
        self.assertIn("combat_end_own_cities", info)

    def test_opponent_capture_is_a_loss(self):
        env = make_env(batch=FakeBatch(capture_seat=2, capture_turn=1), opponent="rush")
        env.reset(seed=0)
        term = False
        for _ in range(5):
            _, r, term, trunc, info = env.step(gid_of(env, "END_TURN"))
            if term or trunc:
                break
        self.assertTrue(term)
        self.assertEqual(info["combat_outcome"], "loss")
        self.assertLess(r, -9.0)

    def test_turn_limit_truncates_with_each_side_playing_its_turns(self):
        for seat_prob in (0.0, 1.0):
            env = make_env(batch=FakeBatch(capture_seat=0), max_turns=3, swap_prob=seat_prob)
            _, info = env.reset(seed=1)
            steps, done = 0, False
            while not done:
                _, r, term, trunc, info = env.step(gid_of(env, "END_TURN"))
                done, steps = term or trunc, steps + 1
            self.assertTrue(trunc)
            self.assertEqual(info["combat_outcome"], "timeout")
            self.assertEqual(steps, 3)
            self.assertEqual(env.game.turns_ended[env.learner_seat], 3)
            self.assertLessEqual(env.game.turns_ended[env.opponent_seat], 3)

    def test_learner_in_seat_two_moves_after_the_opponent(self):
        env = make_env(batch=FakeBatch(capture_seat=0), swap_prob=1.0)
        _, info = env.reset(seed=2)
        self.assertEqual(info["polybots_learner_seat"], 2)
        self.assertEqual(env.batch.resets[-1]["tribes"][1], pe.TRIBE_BARDUR)
        self.assertEqual(env.game.mover(), 2)
        self.assertEqual(env.game.turns_ended[1], 1)
        self.assertIn((1, KINDS["EndTurn"], -1, -1), env.batch.played)

    def test_deferred_village_capture_is_played_at_end_turn(self):
        env = make_env(batch=FakeBatch(capture_seat=0, village_capture=True), encoder=FakeEncoder(queue_villages=True))
        env.reset(seed=0)
        env.step(gid_of(env, "MOVE"))        # onto the village
        self.assertNotIn("CAPTURE", [env._tr.legal[env._enc.id_to_raw[g]]["type"] for g in legal_slots(env._info())])
        _, _, _, _, info = env.step(gid_of(env, "END_TURN"))
        self.assertEqual(env.batch.village_owner, 1)
        self.assertEqual(env.counts["deferred_capture"], 1)

    def test_refused_game_raises_at_reset(self):
        env = make_env(batch=FakeBatch(refuse=True))
        with self.assertRaisesRegex(RuntimeError, "tribe outside scope"):
            env.reset(seed=0)

    def test_privileged_obs_uses_the_merged_view(self):
        env = make_env()
        env.privileged_obs = True
        obs, info = env.reset(seed=0)
        self.assertEqual(obs[4], 0)       # the learner sees no enemy unit
        self.assertEqual(info["privileged_obs"][4], 1)  # the critic does

    def test_a_move_costs_no_damage_trade(self):
        env = pe.PolybotsCombatEnv(engine=FakeEngine, batch=FakeBatch(capture_seat=0), encoder=FakeEncoder(),
                                   config=pe.PolybotsConfig(max_turns=5), reward_weights=weights(damage_trade=1.0))
        env.reset(seed=0)
        env.step(gid_of(env, "MOVE"))
        self.assertEqual(env.reward.components.get("damage_trade", 0.0), 0.0)
        env.step(gid_of(env, "END_TURN"))  # the opponent moves its warrior too
        self.assertEqual(env.reward.components.get("damage_trade", 0.0), 0.0)
        # action lookups see tile ids at the decision: our warrior's id is its tile's
        mine = [u for u in env._state["units"] if u["tribe"] == 0 and (u["x"], u["y"]) == env.batch.units[1]["xy"]]
        self.assertEqual(mine[0]["id"], ab.unit_id_at(*env.batch.units[1]["xy"], 11))

    def test_illegal_action_raises(self):
        env = make_env()
        env.reset(seed=0)
        with self.assertRaises(RuntimeError):
            env.step(999)

    def test_league_snapshot_plays_the_opponent_seat(self):
        class Snap:
            path = "/runs/x/model_checkpoint_1.cleanrl_model"

            def reseed(self, s):
                self.seed = s

            def act(self, vec, ids, valid, feats):
                return int(ids[valid][0])  # any legal action

        class League:
            pool = ["a"]

            def __init__(self):
                self.records = []

            def choose(self, wrapper):
                return Snap()

            def choose_seat(self):
                return 1

            def record(self, path, won):
                self.records.append((path, won))

            def label(self, path):
                return "x/model_checkpoint_1"

        league = League()
        env = pe.PolybotsCombatEnv(engine=FakeEngine, batch=FakeBatch(capture_seat=0), encoder=FakeEncoder(),
                                   config=pe.PolybotsConfig(max_turns=2), reward_weights=weights(), league=league)
        _, info = env.reset(seed=0)
        self.assertEqual(env.learner_seat, 2)
        done = False
        while not done:
            _, _, term, trunc, info = env.step(gid_of(env, "END_TURN"))
            done = term or trunc
        self.assertEqual(info["combat_league_opponent"], "x/model_checkpoint_1")
        self.assertEqual(info["combat_end_raw_learner_seat"], 1.0)
        self.assertEqual(league.records, [(Snap.path, False)])


class PolicySeatTest(unittest.TestCase):
    def test_policy_move_and_deferred_capture(self):
        b = FakeBatch(capture_seat=0, village_capture=True)
        game = pe.EngineGame(b, FakeEngine)
        game.reset(0, [4, 7])
        enc = FakeEncoder(queue_villages=True)
        tr = ab.translate(game.turn(), 0)
        move_gid = next(i + 1 for i, a in enumerate(tr.legal) if a["type"] == "MOVE")
        seat = pe.PolicySeat(enc, lambda v, ids, valid, f: move_gid)
        game.play(seat.move(game.turn(), 0))
        self.assertEqual(b.units[1]["xy"], (5, 2))
        tr = ab.translate(game.turn(), 0)
        end_gid = next(i + 1 for i, a in enumerate(tr.legal) if a["type"] == "END_TURN")
        seat.act = lambda v, ids, valid, f: end_gid
        self.assertEqual(game.play(seat.move(game.turn(), 0)), "Capture")
        self.assertEqual(game.play(seat.move(game.turn(), 0)), "EndTurn")
        self.assertEqual(seat.counts["deferred_capture"], 1)


class VersionTest(unittest.TestCase):
    BASE = "combat_v5_scaled_scalars_horizon_20+rules_polytopia_2_15_r2"

    def meta(self, version):
        from pol_env.Tribes.py.environment_contract import CHECKPOINT_REQUIRED_FIELDS

        m = {k: 1 for k in CHECKPOINT_REQUIRED_FIELDS}
        m["phase1_environment_version"] = version
        return m

    def test_marker_sits_before_the_rules_suffix(self):
        v = pe.polybots_environment_version(self.BASE)
        self.assertEqual(v, "combat_v5_scaled_scalars_horizon_20+polybots_r124_v1+rules_polytopia_2_15_r2")
        self.assertEqual(pe.polybots_environment_version(v), v)
        self.assertEqual(pe.tribes_base_version(v), self.BASE)
        from py_rl.cleanrl.cleanrl.init_from import legacy_scalar_scales, rules_of_version

        self.assertEqual(rules_of_version(v), "polytopia_2_15")
        self.assertEqual(legacy_scalar_scales(v), legacy_scalar_scales(self.BASE))
        self.assertEqual(pe.polybots_environment_version("combat_v5_x"), "combat_v5_x" + pe.VERSION_MARKER)

    def test_marker_survives_a_snapshot_reload(self):
        from pol_env.Tribes.py.environment_contract import rules_off_of_version, with_rules_off

        meta = json.loads(CheckpointInterfaceTest.RIDERS.read_text())
        v = pe.polybots_environment_version(meta["phase1_environment_version"])
        self.assertLess(v.index(pe.VERSION_MARKER), v.index("+wrapper_rules_off_"))
        self.assertEqual(with_rules_off(v, rules_off_of_version(v)), v)  # what SnapshotOpponent compares
        self.assertEqual(pe.polybots_environment_version(v), v)
        self.assertEqual(pe.tribes_base_version(v), meta["phase1_environment_version"])

    def test_checkpoint_origin(self):
        env_meta = self.meta(pe.polybots_environment_version(self.BASE))
        self.assertEqual(pe.checkpoint_origin(self.meta(self.BASE), env_meta), "tribes")
        self.assertEqual(pe.checkpoint_origin(env_meta, env_meta), "polybots")
        with self.assertRaises(Exception):
            pe.checkpoint_origin(self.meta("combat_v5_scaled_scalars_horizon_30"), env_meta)
        from pol_env.Tribes.py.environment_contract import validate_checkpoint_compatibility

        with self.assertRaises(Exception):  # the Tribes tools refuse a polybots checkpoint
            validate_checkpoint_compatibility(env_meta, self.meta(self.BASE))

    def test_marker_sits_before_the_rules_off_part(self):
        v = "combat_v5_x+unit_status_v1+wrapper_rules_off_a-b+rules_polytopia_2_15_r2"
        self.assertEqual(pe.polybots_environment_version(v, pe.KEVINZ_VERSION_MARKER),
                         "combat_v5_x+unit_status_v1+kevinz_r123_v1+wrapper_rules_off_a-b+rules_polytopia_2_15_r2")

    def test_kevinz_marker(self):
        k = pe.polybots_environment_version(self.BASE, pe.KEVINZ_VERSION_MARKER)
        self.assertEqual(k, "combat_v5_scaled_scalars_horizon_20+kevinz_r123_v1+rules_polytopia_2_15_r2")
        self.assertEqual(pe.tribes_base_version(k), self.BASE)
        self.assertEqual(pe.version_marker({"POLYVISION_POLYBOTS_ENGINE_MODULE": "tools.kevinz_bot.engine"}),
                         pe.KEVINZ_VERSION_MARKER)
        self.assertEqual(pe.version_marker({}), pe.VERSION_MARKER)
        kevinz_env = self.meta(k)
        self.assertEqual(pe.checkpoint_origin(self.meta(self.BASE), kevinz_env), "tribes")
        self.assertEqual(pe.checkpoint_origin(kevinz_env, kevinz_env), "kevinz")
        r124 = self.meta(pe.polybots_environment_version(self.BASE, pe.VERSION_MARKER))
        self.assertEqual(pe.checkpoint_origin(r124, kevinz_env), "polybots")  # trained on the other engine
        self.assertEqual(pe.checkpoint_origin(kevinz_env, r124), "kevinz")


class CheckpointInterfaceTest(unittest.TestCase):
    RIDERS = Path(__file__).resolve().parent / "data" / "riders8m_action_interface.json"

    def test_default_interface(self):
        meta = {"phase1_environment_version": VersionTest.BASE}
        self.assertEqual(pe.checkpoint_interface(meta), {"POLYVISION_UNIT_STATUS": "0", "POLYVISION_COMBAT_RULES_OFF": "",
                                                         "POLYVISION_COMBAT_EXTRA_ACTIONS": "",
                                                         "POLYVISION_POLYBOTS_EXTRA": "0",
                                                         "POLYVISION_POLYBOTS_MONUMENTS": "0"})
        env = {}
        pe.use_checkpoint_interface(meta, env)
        self.assertEqual(env["POLYVISION_UNIT_STATUS"], "0")

    def test_riders_interface(self):
        meta = json.loads(self.RIDERS.read_text())
        want = pe.checkpoint_interface(meta)
        self.assertEqual(want["POLYVISION_UNIT_STATUS"], "1")
        self.assertIn("village_forced_moves", want["POLYVISION_COMBAT_RULES_OFF"].split(","))
        self.assertEqual(len(want["POLYVISION_COMBAT_RULES_OFF"].split(",")), 6)
        self.assertIn("SEND_STARS", want["POLYVISION_COMBAT_EXTRA_ACTIONS"].split(","))
        env = {"POLYVISION_UNIT_STATUS": "1"}  # the same value given explicitly is fine
        pe.use_checkpoint_interface(meta, env)
        self.assertEqual(env, want)
        from pol_env.Tribes.py.environment_contract import (
            resolve_combat_extra_actions, resolve_combat_rules_off, resolve_unit_status,
        )
        env.update({"POLYVISION_COMBAT_MODE": "1"})  # what the wrapper reads back
        self.assertTrue(resolve_unit_status(env))
        self.assertEqual(len(resolve_combat_rules_off(env)), 6)
        self.assertEqual(len(resolve_combat_extra_actions(env)), 9)

    def test_conflicting_setting_is_refused(self):
        meta = json.loads(self.RIDERS.read_text())
        with self.assertRaises(SystemExit):
            pe.use_checkpoint_interface(meta, {"POLYVISION_UNIT_STATUS": "0"})
        with self.assertRaises(SystemExit):
            pe.use_checkpoint_interface({"phase1_environment_version": VersionTest.BASE},
                                        {"POLYVISION_COMBAT_EXTRA_ACTIONS": "DISBAND"})


def play_end_turns(env, seed=1):
    """END_TURN every decision until the game stops: (steps, last info, truncated)."""
    _, info = env.reset(seed=seed)
    steps = 0
    while True:
        _, _, term, trunc, info = env.step(gid_of(env, "END_TURN"))
        steps += 1
        if term or trunc:
            return steps, info, trunc


class BlankingEncoder(FakeEncoder):
    """A FakeEncoder that offers the policy nothing (all slots invalid) at the learner turns in `blank`: the
    state the real adapter gives for a turn with only unmapped moves (e.g. a level-up reward it does not map)."""

    def __init__(self, blank=(), **kw):
        super().__init__(**kw)
        self.blank = set(blank)

    def encode(self, obs, legal, turns_ended):
        e = super().encode(obs, legal, turns_ended)
        if turns_ended in self.blank:
            return pe.Encoded(e.vec, np.zeros_like(e.ids), np.zeros_like(e.valid), e.feats, {}, set())
        return e

    def copy(self):
        return BlankingEncoder(self.blank, max_legal=self.max_legal, queue_villages=self.queue_villages)


class NoLegalActionTest(unittest.TestCase):
    """Run B's crash (CHANGELOG 127): the env must never hand the trainer a decision with no valid legal action."""

    def setUp(self):
        pe.PolybotsCombatEnv._no_legal_count = 0

    def test_reset_ends_a_first_turn_with_nothing_to_express(self):
        for seat_prob in (0.0, 1.0):
            enc = BlankingEncoder(blank={0})
            env = make_env(batch=FakeBatch(capture_seat=0), encoder=enc, max_turns=5, swap_prob=seat_prob)
            _, info = env.reset(seed=1)
            self.assertTrue(info["legal_action_valid_mask"].any())  # before the fix: all False
            self.assertEqual(info["turn_count"], 1)
            self.assertEqual(env.counts["auto_end_turn"], 1)
            self.assertEqual(env.game.mover(), env.learner_seat)
            self.assertEqual(info["polybots_reset_attempts"], 1)

    def test_reset_retries_another_map_when_the_learner_never_has_a_move(self):
        enc = BlankingEncoder(blank=set(range(10)))
        env = make_env(batch=FakeBatch(capture_seat=0), encoder=enc, max_turns=3)
        with self.assertRaisesRegex(RuntimeError, "no legal action at the learner's first decision"):
            env.reset(seed=1)
        self.assertEqual(len(env.batch.resets), pe.PolybotsCombatEnv.RESET_ATTEMPTS)

    def test_step_ends_a_later_turn_with_nothing_to_express(self):
        enc = BlankingEncoder(blank={1})
        env = make_env(batch=FakeBatch(capture_seat=0), encoder=enc, max_turns=5)
        env.reset(seed=1)
        _, _, term, trunc, info = env.step(gid_of(env, "END_TURN"))
        self.assertFalse(term or trunc)
        self.assertTrue(info["legal_action_valid_mask"].any())
        self.assertEqual((info["turn_count"], env.counts["auto_end_turn"]), (2, 1))

    def test_step_that_would_leave_the_learner_without_a_decision_ends_as_no_legal(self):
        """The opponent's seat stops at its turn limit while the learner's turns remain (the stale return): the
        game ends as a timeout, reported, instead of returning a decision the learner cannot take."""
        env = make_env(batch=FakeBatch(capture_seat=0), max_turns=5)
        env.reset(seed=1)
        env.game.turns_ended[env.opponent_seat] = env.config.turn_limit  # an anomaly no known path produces
        with unittest.mock.patch("builtins.print") as printed:
            _, _, term, trunc, info = env.step(gid_of(env, "END_TURN"))
        self.assertFalse(term)
        self.assertTrue(trunc)
        self.assertEqual((info["combat_outcome"], info["polybots_truncation"]), ("timeout", "no_legal"))
        self.assertTrue(any("no legal action for the learner" in str(c) for c in printed.call_args_list))

    def test_empty_decision_at_the_turn_limit_still_truncates(self):
        enc = BlankingEncoder(blank={3})
        env = make_env(batch=FakeBatch(capture_seat=0), encoder=enc, max_turns=3)
        steps, info, trunc = play_end_turns(env)
        self.assertEqual((steps, trunc, info["combat_outcome"]), (3, True, "timeout"))
        self.assertNotIn("polybots_truncation", info)  # the ordinary turn limit, unchanged

    def test_policy_seat_plays_the_game_move_on_an_empty_decision(self):
        b = FakeBatch(capture_seat=0)
        game = pe.EngineGame(b, FakeEngine)
        game.reset(0, [4, 7])
        calls = []
        seat = pe.PolicySeat(BlankingEncoder(blank={0}), lambda *a: calls.append(a) or 0)
        self.assertEqual(game.play(seat.move(game.turn(), 0)), "EndTurn")
        self.assertEqual((calls, seat.counts["heuristic"]), ([], 1))


class GameTurnsTest(unittest.TestCase):
    """POLYVISION_POLYBOTS_GAME_TURNS: the game's turn limit apart from the encoder's horizon (max_turns)."""

    def test_unset_is_the_horizon_and_the_old_limits(self):
        c = pe.PolybotsConfig.from_environ({"POLYVISION_MAX_TURNS": "20"})
        self.assertEqual((c.game_turns, c.turn_limit, c.action_limit, c.max_decisions), (None, 20, 3000, 1000))
        c = pe.PolybotsConfig.from_environ({"POLYVISION_MAX_TURNS": "20", pe.GAME_TURNS_ENV_VAR: ""})
        self.assertEqual((c.game_turns, c.turn_limit), (None, 20))
        env = make_env(batch=FakeBatch(capture_seat=0), max_turns=3)
        steps, info, trunc = play_end_turns(env)
        self.assertEqual((steps, trunc), (3, True))
        self.assertNotIn("polybots_truncation", info)  # default games' info is unchanged

    def test_encoder_turn_stays_in_the_horizon_only_in_long_games(self):
        c = pe.PolybotsConfig.from_environ({"POLYVISION_MAX_TURNS": "20"})
        self.assertEqual([c.encoder_turn(t) for t in (0, 19, 25)], [0, 19, 25])
        c = pe.PolybotsConfig.from_environ({"POLYVISION_MAX_TURNS": "20", pe.GAME_TURNS_ENV_VAR: "60"})
        self.assertEqual([c.encoder_turn(t) for t in (0, 19, 25, 59)], [0, 19, 19, 19])

    def test_long_game_scales_the_decision_limits_unless_set(self):
        c = pe.PolybotsConfig.from_environ({"POLYVISION_MAX_TURNS": "20", pe.GAME_TURNS_ENV_VAR: "60"})
        self.assertEqual((c.max_turns, c.turn_limit, c.action_limit, c.max_decisions), (20, 60, 10000, 6000))
        c = pe.PolybotsConfig.from_environ({pe.GAME_TURNS_ENV_VAR: "60", "POLYVISION_POLYBOTS_ACTION_LIMIT": "5000",
                                            "POLYVISION_POLYBOTS_MAX_DECISIONS": "2000"})
        self.assertEqual((c.action_limit, c.max_decisions), (5000, 2000))
        for off in ("0", "off", "OFF", "none"):
            c = pe.PolybotsConfig.from_environ({pe.GAME_TURNS_ENV_VAR: off})
            self.assertEqual(c.turn_limit, pe.GAME_TURNS_SAFETY_STOP)
        with self.assertRaises(ValueError):
            pe.PolybotsConfig.from_environ({pe.GAME_TURNS_ENV_VAR: "-3"})
        c = pe.PolybotsConfig.from_environ({pe.GAME_TURNS_ENV_VAR: "30"})
        self.assertEqual(c.action_limit, 7500)
        with self.assertRaises(ValueError):  # the engine refuses more than 10000
            pe.PolybotsConfig.from_environ({"POLYVISION_POLYBOTS_ACTION_LIMIT": "15000"})

    def test_games_run_past_the_horizon(self):
        for seat_prob in (0.0, 1.0):
            env = make_env(batch=FakeBatch(capture_seat=0), max_turns=3, game_turns=8, swap_prob=seat_prob)
            self.assertEqual(env.reward.host.MAX_TURNS, 3)  # the reward's turn scale stays on the horizon
            steps, info, trunc = play_end_turns(env)
            self.assertEqual((steps, trunc, info["combat_outcome"]), (8, True, "timeout"))
            self.assertEqual(info["turn_count"], 8)
            self.assertEqual(info["polybots_truncation"], "turn_limit")
            self.assertLessEqual(env.game.turns_ended[env.opponent_seat], 8)

    def test_a_win_after_the_horizon_still_ends_the_game(self):
        env = make_env(batch=FakeBatch(capture_seat=1, capture_turn=6), max_turns=3, game_turns=10)
        _, info = env.reset(seed=1)
        for _ in range(50):
            legal = {env._tr.legal[env._enc.id_to_raw[g]]["type"]: g for g in legal_slots(info)}
            _, _, term, trunc, info = env.step(legal.get("CAPTURE", legal["END_TURN"]))
            if term or trunc:
                break
        self.assertTrue(term)
        self.assertEqual(info["combat_outcome"], "win")
        self.assertGreater(info["turn_count"], 3)
        self.assertEqual(info["polybots_truncation"], "")

    def test_off_stops_at_the_safety_stop(self):
        with unittest.mock.patch.object(pe, "GAME_TURNS_SAFETY_STOP", 12):
            c = pe.PolybotsConfig.from_environ({"POLYVISION_MAX_TURNS": "3", pe.GAME_TURNS_ENV_VAR: "off"})
        env = pe.PolybotsCombatEnv(engine=FakeEngine, batch=FakeBatch(capture_seat=0), encoder=FakeEncoder(),
                                   config=c, reward_weights=weights())
        steps, info, trunc = play_end_turns(env)
        self.assertEqual((steps, trunc, info["polybots_truncation"]), (12, True, "turn_limit"))

    def test_legal_overflow_ends_a_long_game_and_raises_when_unset(self):
        for game_turns in (50, None):
            enc = FakeEncoder()
            real = enc.encode

            def encode(obs, legal, turns, real=real):
                if turns >= 2:
                    raise pe.LegalOverflowError("legal_action_count=521 exceeded max_legal_actions=512")
                return real(obs, legal, turns)

            enc.encode = encode
            env = make_env(batch=FakeBatch(capture_seat=0), encoder=enc, max_turns=3, game_turns=game_turns)
            if game_turns is None:
                with self.assertRaises(pe.LegalOverflowError):
                    play_end_turns(env)
                continue
            steps, info, trunc = play_end_turns(env)
            self.assertEqual((steps, trunc, info["polybots_truncation"]), (2, True, "legal_overflow"))
            self.assertEqual(info["combat_outcome"], "timeout")

    def test_the_learner_decision_limit_is_reported(self):
        env = make_env(batch=FakeBatch(capture_seat=0), max_turns=3, game_turns=50, max_decisions=5)
        steps, info, trunc = play_end_turns(env)
        self.assertEqual((steps, trunc, info["polybots_truncation"]), (5, True, "max_decisions"))


class ConfigTest(unittest.TestCase):
    def test_from_environ(self):
        c = pe.PolybotsConfig.from_environ({"POLYVISION_POLYBOTS_MAP": "1,6", "POLYVISION_POLYBOTS_OPPONENT": "heuristic",
                                            "POLYVISION_MAX_TURNS": "30", "ENGINE_FAST_RULES": "/r.json"})
        self.assertEqual((c.maps, c.opponent, c.max_turns, c.rules_path, c.size), ((1, 6), "heuristic", 30, "/r.json", 11))
        self.assertEqual(c.opponent_tribes, (7, 13, 10))
        for bad in ({"POLYVISION_POLYBOTS_MAP": "9"}, {"POLYVISION_POLYBOTS_OPPONENT": "simple"},
                    {"POLYVISION_POLYBOTS_SIZE": "10"}, {"POLYVISION_POLYBOTS_LEARNER_TRIBES": "1"}):
            with self.assertRaises(ValueError):
                pe.PolybotsConfig.from_environ(bad)

    def test_switch(self):
        self.assertFalse(pe.polybots_enabled({}))
        self.assertFalse(pe.polybots_enabled({"POLYVISION_ENGINE": "tribes"}))
        self.assertTrue(pe.polybots_enabled({"POLYVISION_ENGINE": "Polybots"}))
        with self.assertRaises(ValueError):
            pe.polybots_enabled({"POLYVISION_ENGINE": "rust"})


class RuleIdsTest(unittest.TestCase):
    RULES = {
        "unitData": {"warrior": {"idx": 2, "cost": 2, "health": 100, "movement": 1, "range": 1},
                     "rider": {"idx": 5, "cost": 3, "health": 100, "movement": 2, "range": 1},
                     "giant": {"idx": 12, "cost": 10, "health": 400, "movement": 1, "range": 1},
                     "swordsman": {"idx": 6, "cost": 5, "health": 150, "movement": 1, "range": 1},
                     "polytaur": {"idx": 15, "cost": 3, "health": 150, "movement": 1, "range": 1}},
        "techData": {"riding": {"idx": 3}, "freespirit": {"idx": 9}, "climbing": {"idx": 7}},
        "resourceData": {"game": {"idx": 1}, "fruit": {"idx": 2}, "fish": {"idx": 4}, "metal": {"idx": 6}},
        "tribeData": {"bardur": {"idx": 4}, "imperius": {"idx": 7}, "aquarion": {"idx": 3}},
    }

    def setUp(self):
        self.saved = {a: dict(getattr(ab, a)) for a in pe.ADAPTER_TABLES.values()}
        self.saved_stats = dict(pe.UNIT_STATS)

    def tearDown(self):
        for a, v in self.saved.items():
            getattr(ab, a).clear()
            getattr(ab, a).update(v)
        pe.UNIT_STATS.clear()
        pe.UNIT_STATS.update(self.saved_stats)

    def test_ids_by_name_and_health_in_tenths(self):
        d = pe.ids_from_rules(self.RULES)
        self.assertEqual(d["units"], {2: "WARRIOR", 5: "RIDER", 12: "SUPERUNIT", 6: "SWORDMAN"})
        self.assertEqual(d["techs"], {3: "RIDING", 9: "FREE_SPIRIT", 7: "CLIMBING"})
        self.assertEqual(d["resources"][1], "ANIMAL")
        self.assertEqual(d["tribes"], {4: 2, 7: 1})
        self.assertEqual(d["unit_stats"]["SUPERUNIT"], (10, 40, 1, 1))

    def test_compare_and_apply(self):
        diff = pe.compare_ids(pe.ids_from_rules(self.RULES))
        self.assertIn("5: adapter 'DEFENDER', rule data 'RIDER'", diff["units"])
        pe.apply_rule_ids(self.RULES)
        self.assertEqual(ab.UNIT_TO_OURS[5], "RIDER")
        self.assertNotIn(3, ab.UNIT_TO_OURS)
        self.assertEqual(pe.UNIT_STATS["SWORDMAN"], (5, 15, 1, 1))

    def test_engine_format(self):
        """engine_fast 0.2.0's rules/rules-124.json: sections by plain name, "id", snake_case tribe fields."""
        rules = {"format": "engine-fast-rules-1",
                 "units": {"warrior": {"id": 2, "cost": 2, "health": 100, "movement": 1, "range": 1}},
                 "techs": {"hunting": {"id": 15}},
                 "resources": {"fish": {"id": 3}, "whale": {"id": 4}},
                 "tribes": {"bardur": {"id": 4, "starting_unit": "warrior", "starting_tech": ["basic", "hunting"]}}}
        d = pe.ids_from_rules(rules)
        self.assertEqual(d["units"], {2: "WARRIOR"})
        self.assertEqual(d["techs"], {15: "HUNTING"})
        self.assertEqual(d["resources"], {3: "FISH", 4: "WHALES"})
        self.assertEqual(d["tribes"], {4: 2})
        self.assertEqual(pe.rule_section(rules, "tribes")["bardur"]["startingTech"], ["basic", "hunting"])

    def test_no_rule_file_keeps_adapter_ids(self):
        saved = {k: os.environ.pop(k) for k in (pe.RULES_ENV_VAR, pe.RULES_JSON_ENV_VAR) if k in os.environ}
        try:
            self.assertEqual(pe.use_rule_ids(), {})
            self.assertEqual(ab.UNIT_TO_OURS, self.saved["UNIT_TO_OURS"])
        finally:
            os.environ.update(saved)


class PpoHookTest(unittest.TestCase):
    def test_gym_id_and_switch(self):
        from py_rl.cleanrl.cleanrl import ppo

        self.assertEqual(ppo._gym_make_id("Tribes-v0"), "Tribes-v0")
        self.assertEqual(ppo._gym_make_id(ppo.POLYBOTS_ENV_ID), pe.GYM_MAKE_ID)
        args = SimpleNamespace(env_id="Tribes-v0", actor_mode="legal_features", teacher=None, capture_video=False,
                               validate_action_interface=True)
        saved = dict(os.environ)
        try:
            os.environ.pop("POLYVISION_ENGINE", None)
            self.assertFalse(ppo._configure_polybots_engine(args))
            self.assertEqual(args.env_id, "Tribes-v0")
            os.environ.update({"POLYVISION_ENGINE": "polybots", "POLYVISION_COMBAT_MODE": "0", "POLYVISION_PHASE": "1"})
            with self.assertRaises(SystemExit):
                ppo._configure_polybots_engine(args)
            os.environ["POLYVISION_COMBAT_MODE"] = "1"
            self.assertTrue(ppo._configure_polybots_engine(args))
            self.assertEqual(args.env_id, pe.ENV_ID)
            self.assertFalse(args.validate_action_interface)
        finally:
            os.environ.clear()
            os.environ.update(saved)


@unittest.skipUnless(RUN_JAVA, "set POLYVISION_RUN_JAVA_TESTS=1 (starts the JVM)")
class WrapperEncoderJavaTest(unittest.TestCase):
    """The real Tribes wrapper encodes the fake engine's turns: the observation matches the wrapper's space."""

    @classmethod
    def setUpClass(cls):
        cls.saved = dict(os.environ)
        os.environ.update({"POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1"})
        cls.encoder = pe.WrapperEncoder(pe.start_tribes_wrapper(max_turns=5))

    @classmethod
    def tearDownClass(cls):
        cls.encoder.wrapper.close()
        os.environ.clear()
        os.environ.update(cls.saved)

    def test_env_on_the_fake_engine(self):
        env = pe.PolybotsCombatEnv(engine=FakeEngine, batch=FakeBatch(capture_seat=1, capture_turn=1),
                                   encoder=self.encoder, config=pe.PolybotsConfig(max_turns=5),
                                   reward_weights=weights(), privileged_obs=True)
        obs, info = env.reset(seed=0)
        self.assertEqual(obs.shape, env.observation_space.shape)
        self.assertEqual(info["privileged_obs"].shape, obs.shape)
        self.assertGreater(info["legal_action_count"], 0)
        meta = self.encoder.metadata()
        self.assertEqual(info["phase1_environment_version"], meta["phase1_environment_version"])
        _, r, term, trunc, info = env.step(gid_of(env, "END_TURN"))
        cap = next((g for g in legal_slots(info) if env._tr.legal[env._enc.id_to_raw[g]]["type"] == "CAPTURE"), None)
        self.assertIsNotNone(cap, "the policy must be offered the capital capture")
        _, r, term, _, info = env.step(cap)
        self.assertTrue(term)
        self.assertEqual(info["combat_outcome"], "win")


    def test_long_game_keeps_the_version_and_the_observation(self):
        meta = self.encoder.metadata()
        env = pe.PolybotsCombatEnv(engine=FakeEngine, batch=FakeBatch(capture_seat=0), encoder=self.encoder,
                                   config=pe.PolybotsConfig(max_turns=5, game_turns=12), reward_weights=weights())
        obs, info = env.reset(seed=0)
        self.assertIn("horizon_5", info["phase1_environment_version"])  # the horizon, not the game length
        self.assertEqual(info["phase1_environment_version"], meta["phase1_environment_version"])
        steps, trunc = 0, False
        while not trunc:
            obs, _, term, trunc, info = env.step(gid_of(env, "END_TURN"))
            self.assertEqual(obs.shape, env.observation_space.shape)
            self.assertTrue(np.isfinite(obs).all())
            self.assertFalse(term)
            steps += 1
        self.assertEqual((steps, info["turn_count"], info["polybots_truncation"]), (12, 12, "turn_limit"))


def _real_engine():
    """engine_fast when it is installed and has rules to play (carried since 0.2.0, else ENGINE_FAST_RULES)."""
    try:
        import engine_fast
        engine_fast.Batch(games=1, size=11, rules=os.environ.get(pe.RULES_ENV_VAR) or None)
    except (ImportError, ValueError, OSError):
        return None
    return engine_fast


@unittest.skipUnless(_real_engine() is not None, "install engine_fast 0.2.0+ (or set ENGINE_FAST_RULES)")
class RealEngineTest(unittest.TestCase):
    """Real polybots-engine games."""

    def test_rule_ids_and_scripted_games(self):
        ef = _real_engine()
        saved = {a: dict(getattr(ab, a)) for a in pe.ADAPTER_TABLES.values()}
        try:
            diff = pe.use_rule_ids()
            print(f"\n[ids] differences between the adapter and the rule data: {diff}")
            batch = pe.make_batch(ef, 11, rules=os.environ.get(pe.RULES_ENV_VAR) or None)
            game = pe.EngineGame(batch, ef)
            for seed in (1, 2, 3, 4):
                game.reset(seed, [pe.TRIBE_BARDUR, pe.TRIBE_IMPERIUS], 1, pe.MODE_MIGHT, 3000)
                rng = np.random.default_rng(seed)
                while game.playing() and game.decisions < 1500:
                    t = game.turn()
                    if game.mover() == 1:
                        tr = ab.translate(t, game.turns_ended[1])  # must not raise
                        self.assertTrue(tr.legal)
                        pe.combat_state_from_views(t, game.other_turn(), game.kills)
                        game.play(pe.rush_move(t, rng))
                    else:
                        game.play(pe.SCRIPTED["heuristic"](t, rng))
                self.assertIn(game.status, (pe.STATUS_ENDED, pe.STATUS_PLAYING, pe.STATUS_TRUNCATED), game.reason())
        finally:
            for a, v in saved.items():
                getattr(ab, a).clear()
                getattr(ab, a).update(v)

    @unittest.skipUnless(RUN_JAVA, "also set POLYVISION_RUN_JAVA_TESTS=1 for the full env rollout")
    def test_short_training_rollout(self):
        saved = dict(os.environ)
        saved_tables = {a: dict(getattr(ab, a)) for a in pe.ADAPTER_TABLES.values()}
        try:
            os.environ.update({"POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1", "POLYVISION_MAX_TURNS": "3",
                               "POLYVISION_PRIVILEGED_OBS": "1"})
            env = pe.PolybotsCombatEnv()
            rng = np.random.default_rng(0)
            for episode in range(2):
                obs, info = env.reset(seed=episode)
                done, steps = False, 0
                while not done:
                    self.assertEqual(obs.shape, env.observation_space.shape)
                    obs, r, term, trunc, info = env.step(int(rng.choice(legal_slots(info))))
                    self.assertTrue(np.isfinite(r))
                    done, steps = term or trunc, steps + 1
                self.assertIn(info["combat_outcome"], ("win", "loss", "timeout"))
                print(f"\n[rollout] episode {episode}: {steps} steps, {info['combat_outcome']}, "
                      f"engine decisions {info['polybots_decisions']}, unmapped moves {info['polybots_unmapped_moves']}")
            env.close()
        finally:
            os.environ.clear()
            os.environ.update(saved)
            for a, v in saved_tables.items():
                getattr(ab, a).clear()
                getattr(ab, a).update(v)


if __name__ == "__main__":
    unittest.main()
