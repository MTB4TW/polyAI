"""Combat tribe inputs (POLYVISION_TRIBE_INPUTS=1, CHANGELOG 123) and the opponent-tribe guess head.

The inputs: a one-hot of our tribe, one of the opponent's (zero until first contact), a met bit and the opponent's
score (zero until contact). Pure tests always run (contract, the encoder on hand-built observations, the arena
translation, warm starts with identical logits, the privileged critic, the league adapter, the guess head and its
loss). The engine tests are opt-in: POLYVISION_RUN_JAVA_TESTS=1 (Tribes engine), and engine_fast for polybots-engine.
"""

import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from pol_env.Tribes.py import environment_contract as C

RUN_JAVA = os.environ.get("POLYVISION_RUN_JAVA_TESTS") == "1"
COMBAT = "combat_v5_scaled_scalars_horizon_20"
RULES_SUFFIX = "+rules_polytopia_2_15_r2"  # last, as the wrapper builds the version
DIM = C.TRIBE_INPUTS_SCALAR_DIM  # 50


def tribe_block(obs, layout):
    """(own one-hot, opponent one-hot, met, opponent score) of an observation."""
    block = np.asarray(obs, dtype=np.float32).reshape(-1)[layout.tribe_scalar_start:layout.tribe_scalar_end]
    return block[:16], block[16:32], float(block[32]), float(block[33])


def climate_block(obs, layout):
    return np.asarray(obs, dtype=np.float32).reshape(-1)[layout.tribe_scalar_start + 34:layout.tribe_scalar_end]


def game_id_of(one_hot):
    hits = np.flatnonzero(np.asarray(one_hot) == 1.0)
    assert len(hits) <= 1 and set(np.unique(one_hot)) <= {0.0, 1.0}, one_hot
    return C.GAME_TRIBE_IDS[int(hits[0])] if len(hits) else None


def layout_215(unit_status=False, tribe_inputs=True):
    return C.observation_layout(11, 11, "polytopia_2_15", False, unit_status, tribe_inputs=tribe_inputs)


class ContractTests(unittest.TestCase):
    def test_layout_appends_the_block_at_the_end(self):
        for us in (False, True):
            off, on = layout_215(us, False), layout_215(us, True)
            self.assertEqual(on.expected_obs_dim - off.expected_obs_dim, DIM)
            self.assertEqual((on.tribe_scalar_start, on.tribe_scalar_end), (off.expected_obs_dim, on.expected_obs_dim))
            self.assertEqual(on.spatial_channels, off.spatial_channels)
            self.assertEqual(off.tribe_scalar_start, off.tribe_scalar_end)
        self.assertEqual(DIM, 50)
        self.assertEqual(layout_215(False, False).expected_obs_dim, 6695)
        self.assertEqual(layout_215(False, True).expected_obs_dim, 6745)
        self.assertEqual(layout_215(True, True).expected_obs_dim, 7350)
        self.assertEqual(C.TRIBE_INPUTS_SCALARS[C.TRIBE_CLIMATE_OFFSET], "climate_seen_Ai-Mo")
        self.assertEqual(C.TRIBE_INPUTS_SCALARS[C.TRIBE_MET_OFFSET], "opponent_met")
        self.assertEqual(C.TRIBE_INPUTS_SCALARS[C.TRIBE_SCORE_OFFSET], "opponent_score")

    def test_tribe_inputs_follow_the_polybots_extra_scalars(self):
        # Both opt-in blocks on (merge with CHANGELOG 117): the tribe inputs stay the very last values, so a snapshot
        # without them drops the tail and every other index (the extra planes and scalars included) is unchanged.
        extra = C.observation_layout(11, 11, "polytopia_2_15", False, True, True, tribe_inputs=False)
        both = C.observation_layout(11, 11, "polytopia_2_15", False, True, True, tribe_inputs=True)
        self.assertGreater(both.polybots_extra_scalar_end, both.polybots_extra_scalar_start)
        self.assertEqual(both.tribe_scalar_start, both.polybots_extra_scalar_end)
        self.assertEqual(both.tribe_scalar_end, both.expected_obs_dim)
        self.assertEqual(both.tribe_scalar_start, extra.expected_obs_dim)
        self.assertEqual((both.polybots_extra_start, both.polybots_extra_scalar_start),
                         (extra.polybots_extra_start, extra.polybots_extra_scalar_start))

    def test_version_suffix_and_combat_only(self):
        v = C.versioned_for_tribe_inputs("combat_v5_x", True)
        self.assertEqual(v, "combat_v5_x+tribe_inputs_v3")
        self.assertTrue(C.tribe_inputs_of_version(v))
        for old in ("v1", "v2"):  # smoke-test layouts without the contact rule / the climate: refused
            self.assertFalse(C.tribe_inputs_of_version(f"combat_v5_x+tribe_inputs_{old}"))
        self.assertEqual(C.versioned_for_tribe_inputs("combat_v5_x", False), "combat_v5_x")
        self.assertTrue(C.resolve_tribe_inputs({"POLYVISION_TRIBE_INPUTS": "1", "POLYVISION_PHASE": "2"}))
        self.assertFalse(C.resolve_tribe_inputs({}))
        with self.assertRaises(ValueError):
            C.resolve_tribe_inputs({"POLYVISION_TRIBE_INPUTS": "1"})  # Phase 1 stays unchanged

    def test_tribe_tables_agree_with_the_arena_and_the_engine(self):
        from pol_env.Tribes.py import polybots_env as pe
        from tools import arena_bot as ab

        self.assertEqual(len(C.GAME_TRIBE_IDS), 16)
        self.assertEqual(C.TRIBES_ENGINE_TO_GAME_TRIBE, {ours: gid for gid, ours in ab.TRIBE_TO_OURS.items()})
        for ours, aliases in pe.TRIBE_RULE_NAMES.items():
            name = C.GAME_TRIBE_NAMES[C.TRIBES_ENGINE_TO_GAME_TRIBE[ours]]
            self.assertIn(name.lower().replace("-", ""), aliases)
        names = tuple(C.GAME_TRIBE_NAMES[t] for t in (pe.TRIBE_BARDUR, pe.TRIBE_IMPERIUS, pe.TRIBE_XIN_XI, pe.TRIBE_OUMAJI))
        self.assertEqual(names, ("Bardur", "Imperius", "Xin-xi", "Oumaji"))

    def test_game_tribe_prefers_the_game_id(self):
        self.assertEqual(C.game_tribe_of({"type": 2}), 4)
        self.assertEqual(C.game_tribe_of({"type": 2, "gameTribe": 16}), 16)
        self.assertIsNone(C.game_tribe_of({"type": 99}))
        self.assertIsNone(C.game_tribe_of({"gameTribe": 1}))


class EncoderTests(unittest.TestCase):
    """TribesGymWrapper._tribe_input_scalars on the observation dicts both engines produce."""

    def scalars(self, tribes, controlled, reveal=False):
        from pol_env.Tribes.py.register_env import TribesGymWrapper
        v = TribesGymWrapper._tribe_input_scalars(tribes, controlled, reveal)
        self.assertEqual(len(v), 34)
        return game_id_of(v[:16]), game_id_of(v[16:32]), v[32], v[33]

    def test_climate_seen(self):
        from pol_env.Tribes.py.register_env import TribesGymWrapper
        counts = [0] * 16
        counts[2], counts[8] = 22, 11  # Bardur and Oumaji land
        v = TribesGymWrapper._climate_seen_scalars(counts, 121)
        self.assertEqual((v[2], v[8], sum(v)), (1.0, 1.0, 2.0))  # seen or not
        self.assertEqual(TribesGymWrapper._climate_seen_scalars(None, 121), [0.0] * 16)  # Tribes engine: no climate

    def test_tribes_engine_dict_hides_the_opponent_until_contact_in_both_seats(self):
        unmet = {"0": {"type": 3, "score": 400, "tribesMet": []}, "1": {"type": 1, "score": 700, "tribesMet": []}}
        met = {"0": {"type": 3, "score": 400, "tribesMet": [1]}, "1": {"type": 1, "score": 700, "tribesMet": [0]}}
        self.assertEqual(self.scalars(unmet, 0), (10, None, 0.0, 0.0))
        self.assertEqual(self.scalars(unmet, 1), (7, None, 0.0, 0.0))
        self.assertEqual(self.scalars(met, 0), (10, 7, 1.0, 0.7))
        self.assertEqual(self.scalars(met, 1), (7, 10, 1.0, 0.4))
        self.assertEqual(self.scalars(unmet, 0, reveal=True), (10, 7, 0.0, 0.7))  # the privileged view
        with self.assertRaises(Exception):  # no contact state: fail closed
            self.scalars({"0": {"type": 3}, "1": {"type": 1}}, 0)

    def test_tribes_2020_self_meeting_is_not_contact(self):
        # Under tribes_2020 a tribe meets itself while the level loads, so tribesMet holds our own id from turn 0.
        selfmet = {"0": {"type": 3, "score": 400, "tribesMet": [0]}, "1": {"type": 1, "score": 700, "tribesMet": [1]}}
        self.assertEqual(self.scalars(selfmet, 0), (10, None, 0.0, 0.0))
        self.assertEqual(self.scalars(selfmet, 1), (7, None, 0.0, 0.0))
        both = {"0": {"type": 3, "score": 400, "tribesMet": [0, 1]}, "1": {"type": 1, "score": 700, "tribesMet": [1, 0]}}
        self.assertEqual(self.scalars(both, 0), (10, 7, 1.0, 0.7))
        self.assertEqual(self.scalars(both, 1), (7, 10, 1.0, 0.4))


    def test_arena_translation(self):
        from tools import arena_bot as ab
        from tools.tests.test_arena_bot import scenario

        with patch.dict(os.environ, {"POLYVISION_TRIBE_INPUTS": "0"}):
            plain = ab.translate(scenario(), with_moves=False).obs
        self.assertNotIn("gameTribe", plain["tribes"]["0"])  # the translated dict without the flag is unchanged
        self.assertNotIn("met", plain["tribes"]["1"])
        for seat_tribes in ((4, 3), (10, 13), (16, 17)):
            turn = scenario()
            turn.players[0][1], turn.players[1][1] = seat_tribes
            with patch.dict(os.environ, {"POLYVISION_TRIBE_INPUTS": "1"}):
                obs = ab.translate(turn, with_moves=False).obs
            # Met (the opponent's row is in the player table): its tribe and score (900 / 1000).
            self.assertEqual(self.scalars(obs["tribes"], 0), seat_tribes + (1.0, 0.9))
        self.assertNotIn("climateSeen", plain)
        # Climate of explored tiles only (columns x >= 8 are unexplored in the scenario).
        turn = scenario()
        names = list(turn.names["tile_planes"])
        climate = np.full((11, 11), -1, dtype=np.int16)  # [y][x]
        climate[:, :4] = 4
        climate[:, 4:] = 10
        turn.tiles[names.index("climate")] = climate.reshape(-1)
        with patch.dict(os.environ, {"POLYVISION_TRIBE_INPUTS": "1"}):
            seen = ab.translate(turn, with_moves=False).obs["climateSeen"]
        self.assertEqual((seen[C.GAME_TRIBE_IDS.index(4)], seen[C.GAME_TRIBE_IDS.index(10)], sum(seen)), (44, 44, 88))
        # Not met yet: no opponent row. Even with the setup's tribes given, only the privileged view shows it.
        turn = scenario()
        turn.players[1][:] = -1
        with patch.dict(os.environ, {"POLYVISION_TRIBE_INPUTS": "1"}):
            obs = ab.translate(turn, with_moves=False, game_tribes=(4, 10)).obs
        self.assertEqual(self.scalars(obs["tribes"], 0), (4, None, 0.0, 0.0))
        self.assertEqual(self.scalars(obs["tribes"], 0, reveal=True)[:3], (4, 10, 0.0))


class PrivilegedObsFlagTests(unittest.TestCase):
    """--privileged-critic must set POLYVISION_PRIVILEGED_OBS whatever the tribe-guess flags (review of #53)."""

    def run_config(self, privileged, aux=0.0, env=None):
        import types
        from unittest import mock
        from py_rl.cleanrl.cleanrl.ppo import _configure_privileged_obs_and_tribe_guess
        from pol_env.Tribes.py.environment_contract import PRIVILEGED_OBS_ENV_VAR
        args = types.SimpleNamespace(privileged_critic=privileged, actor_mode="legal_only",
                                     opponent_tribe_aux_coef=aux, network_arch="spatial_resnet")
        with mock.patch.dict(os.environ, env or {}, clear=False):
            os.environ.pop(PRIVILEGED_OBS_ENV_VAR, None) if env is None else None
            _configure_privileged_obs_and_tribe_guess(args, True)
            return os.environ.get(PRIVILEGED_OBS_ENV_VAR)

    def test_privileged_critic_alone_keeps_the_variable(self):
        self.assertEqual(self.run_config(True), "1")

    def test_stray_variable_is_cleared_without_the_flag(self):
        self.assertIsNone(self.run_config(False, env={"POLYVISION_PRIVILEGED_OBS": "1"}))


class _Combat215(unittest.TestCase):
    def setUp(self):
        p = patch.dict(os.environ, {"POLYVISION_RULES": "polytopia_2_15", "POLYVISION_PHASE": "2",
                                    "POLYVISION_COMBAT_MODE": "1"})
        p.start()
        self.addCleanup(p.stop)

    def meta(self, n, tribe_inputs, arch="spatial_resnet_composed"):
        layout = layout_215(False, tribe_inputs)
        return {"network_arch": arch, "actor_mode": "legal_features", "observation_dim": str(layout.expected_obs_dim),
                "legal_action_feature_dim": 47, "map_width": "11", "map_height": "11",
                "legal_action_feature_version": "v1_4_parity_spatial_and_cost", "action_space_n": str(n),
                "phase1_environment_version": C.versioned_for_tribe_inputs(COMBAT, tribe_inputs) + RULES_SUFFIX}

    def n_actions(self):
        from py_rl.cleanrl.cleanrl.action_types import build_global_action_catalog
        return int(build_global_action_catalog(11, 11, True, "polytopia_2_15").total_size)

    def save(self, agent, meta):
        path = os.path.join(tempfile.mkdtemp(), "src.cleanrl_model")
        torch.save(agent.state_dict(), path)
        with open(path + ".action_interface.json", "w") as fh:
            json.dump(meta, fh)
        return path

    def batch(self, n, rows=4, seed=0):
        rng = np.random.default_rng(seed)
        old_dim = layout_215(False, False).expected_obs_dim
        x_old = torch.as_tensor(rng.normal(size=(rows, old_dim)), dtype=torch.float32)
        block = torch.zeros(rows, DIM)
        for i in range(rows):
            block[i, int(rng.integers(0, 16))] = 1.0
            if i % 2:
                block[i, 16 + int(rng.integers(0, 16))] = 1.0
                block[i, 32], block[i, 33] = 1.0, float(rng.random())
        legal = dict(legal_global_ids=torch.as_tensor(rng.integers(0, n, size=(rows, 64)), dtype=torch.long),
                     legal_action_valid_mask=torch.as_tensor(rng.random((rows, 64)) < 0.7),
                     legal_action_features=torch.as_tensor(rng.normal(size=(rows, 64, 47)), dtype=torch.float32))
        legal["legal_action_valid_mask"][:, 0] = True
        return x_old, torch.cat([x_old, block], dim=1), legal


class WarmStartTests(_Combat215):
    """--init-from a checkpoint without tribe inputs (and without the guess head): identical logits."""

    def warm(self, target_arch):
        from py_rl.cleanrl.cleanrl.agent_factory import make_agent
        from py_rl.cleanrl.cleanrl.init_from import apply_init_from
        from py_rl.cleanrl.cleanrl.spatial_agent import SpatialResNetAgent

        n = self.n_actions()
        torch.manual_seed(0)
        with patch.dict(os.environ, {"POLYVISION_TRIBE_INPUTS": "0"}):
            src = SpatialResNetAgent(envs=None, action_space_n=n, composed_actions=True)
        path = self.save(src, self.meta(n, False))
        with patch.dict(os.environ, {"POLYVISION_TRIBE_INPUTS": "1"}):
            torch.manual_seed(1)
            envs = SimpleNamespace(single_observation_space=None,
                                   single_action_space=SimpleNamespace(n=n))
            tgt = make_agent(envs, network_arch=target_arch, actor_mode="legal_features", max_legal_actions=64)
            report = apply_init_from(tgt, path, target_meta=self.meta(n, True, target_arch), network_arch=target_arch)
        return n, src, tgt, report

    def assert_same(self, n, src, tgt):
        x_old, x_new, legal = self.batch(n)
        with torch.no_grad():
            a = src.get_action_distribution(x_old, **legal).logits
            b = tgt.get_action_distribution(x_new, **legal).logits
            torch.testing.assert_close(a, b, rtol=0, atol=1e-6)
            torch.testing.assert_close(src.get_value(x_old), tgt.get_value(x_new), rtol=0, atol=1e-6)

    def test_logits_and_value_are_identical(self):
        n, src, tgt, report = self.warm("spatial_resnet_composed")
        self.assertIn("scalar_backbone.0.weight", report["remapped"])
        self.assertEqual(report["reset_prefixes"], [], "gaining tribe inputs must keep the critic")
        self.assertEqual(report["kept_fresh"], [])
        self.assert_same(n, src, tgt)

    def test_adding_the_guess_head_keeps_the_logits(self):
        n, src, tgt, report = self.warm("spatial_resnet_composed+tribe_guess")
        self.assertEqual(sorted(report["kept_fresh"]), ["tribe_guess_head.0.bias", "tribe_guess_head.0.weight",
                                                        "tribe_guess_head.2.bias", "tribe_guess_head.2.weight",
                                                        "tribe_guess_input.weight"])
        self.assert_same(n, src, tgt)

    def test_privileged_critic_grows_its_scalar_inputs(self):
        from py_rl.cleanrl.cleanrl.privileged_critic import (
            PrivilegedCritic, load_privileged_critic_for_init, privileged_critic_path,
        )

        old_dim = layout_215(False, False).expected_obs_dim
        torch.manual_seed(0)
        with patch.dict(os.environ, {"POLYVISION_TRIBE_INPUTS": "0"}):
            old = PrivilegedCritic(old_dim)
        model = os.path.join(tempfile.mkdtemp(), "src.cleanrl_model")
        torch.save(old.state_dict(), privileged_critic_path(model))
        with patch.dict(os.environ, {"POLYVISION_TRIBE_INPUTS": "1"}):
            new = PrivilegedCritic(old_dim + DIM)
            self.assertTrue(load_privileged_critic_for_init(new, model))
        x = torch.randn(3, old_dim)
        x_new = torch.cat([x, torch.rand(3, DIM)], dim=1)
        with torch.no_grad():
            torch.testing.assert_close(old(x), new(x_new), rtol=0, atol=1e-6)

    def test_league_adapter_drops_the_tribe_inputs_for_an_old_snapshot(self):
        from pol_env.Tribes.py.combat_selfplay import without_tribe_inputs

        wrapper = SimpleNamespace(TRIBE_INPUTS=True, UNIT_STATUS=False, FOG_MEMORY=False, RULES_VERSION="polytopia_2_15")
        run, old = self.meta(100, True), self.meta(100, False)
        env_meta, space, (start, end) = without_tribe_inputs(wrapper, old, run)
        self.assertEqual(env_meta["phase1_environment_version"], old["phase1_environment_version"])
        self.assertEqual(int(env_meta["observation_dim"]), int(old["observation_dim"]))
        self.assertEqual(space.shape, (int(old["observation_dim"]),))
        self.assertEqual((end - start, end), (DIM, int(run["observation_dim"])))
        self.assertIsNone(without_tribe_inputs(wrapper, run, run))
        self.assertIsNone(without_tribe_inputs(SimpleNamespace(TRIBE_INPUTS=False), old, old))


class GuessHeadTests(_Combat215):
    def make(self, arch="spatial_resnet_composed+tribe_guess"):
        from py_rl.cleanrl.cleanrl.agent_factory import make_agent
        envs = SimpleNamespace(single_observation_space=None, single_action_space=SimpleNamespace(n=self.n_actions()))
        with patch.dict(os.environ, {"POLYVISION_TRIBE_INPUTS": "1"}):
            return make_agent(envs, network_arch=arch, actor_mode="legal_features", max_legal_actions=64)

    def test_architecture_names(self):
        from py_rl.cleanrl.cleanrl.agent_factory import split_network_arch
        self.assertEqual(split_network_arch("spatial_resnet_composed+tribe_guess"), ("spatial_resnet_composed", True))
        self.assertEqual(split_network_arch("spatial_resnet_composed"), ("spatial_resnet_composed", False))
        self.assertTrue(self.make().opponent_tribe_guess)
        self.assertFalse(self.make("spatial_resnet_composed").opponent_tribe_guess)
        self.assertFalse(any(k.startswith("tribe_guess") for k in self.make("spatial_resnet_composed").state_dict()))
        with self.assertRaises(ValueError):
            self.make("mlp+tribe_guess")

    def test_the_guess_feeds_the_policy_and_the_head_learns(self):
        agent = self.make()
        x_old, x, legal = self.batch(self.n_actions(), rows=8)
        with torch.no_grad():
            before = agent.get_action_distribution(x, **legal).logits.clone()
            self.assertTrue(torch.all(agent.last_tribe_guess_logits == 0))  # uniform guess at first
            agent.tribe_guess_input.weight.normal_()
            agent.tribe_guess_head[2].weight.normal_()
            after = agent.get_action_distribution(x, **legal).logits
        self.assertFalse(torch.allclose(before, after))  # a non-zero guess changes the policy
        # The cross-entropy reaches the head and the shared trunk, but not through the (detached) guess input.
        agent.zero_grad()
        agent.get_action_distribution(x, **legal)
        target = torch.arange(8) % 16
        torch.nn.functional.cross_entropy(agent.last_tribe_guess_logits, target).backward()
        self.assertGreater(float(agent.tribe_guess_head[2].weight.grad.abs().sum()), 0)
        # It reads the tribe inputs (contact, climate) directly too, not only through the trunk.
        self.assertGreater(float(agent.tribe_guess_head[0].weight.grad[:, -DIM:].abs().sum()), 0)
        self.assertGreater(float(agent.spatial_backbone.stem[0].weight.grad.abs().sum()), 0)
        self.assertIsNone(agent.tribe_guess_input.weight.grad)

    def test_init_from_never_drops_the_head(self):
        from py_rl.cleanrl.cleanrl.init_from import InitFromError, apply_init_from

        n = self.n_actions()
        path = self.save(self.make(), self.meta(n, True, "spatial_resnet_composed+tribe_guess"))
        with self.assertRaises(InitFromError):
            with patch.dict(os.environ, {"POLYVISION_TRIBE_INPUTS": "1"}):
                apply_init_from(self.make("spatial_resnet_composed"), path, target_meta=self.meta(n, True),
                                network_arch="spatial_resnet_composed")

    def test_aux_loss_and_accuracy_by_contact_and_turn(self):
        from py_rl.cleanrl.cleanrl.tribe_guess import TribeGuessAux, precontact_accuracy

        layout = layout_215()
        n = 6
        b_obs = torch.zeros(n, layout.expected_obs_dim)
        b_priv = torch.zeros(n, layout.expected_obs_dim)
        t0 = layout.tribe_scalar_start
        truth = [3, 3, 8, 8, 1, 1]
        for i, t in enumerate(truth):
            b_priv[i, t0 + 16 + t] = 1.0
            b_obs[i, t0 + C.TRIBE_MET_OFFSET] = 1.0 if i >= 4 else 0.0
            b_obs[i, layout.economy_scalar_start + 2] = (i // 2 + 1) / 20.0  # turns 1, 1, 2, 2, 3, 3
        b_priv[5] = 0.0  # one step without a label
        with patch.dict(os.environ, {"POLYVISION_TRIBE_INPUTS": "1"}):
            aux = TribeGuessAux(b_obs, b_priv, max_turns=20)
        logits = torch.full((n, 16), -5.0)
        for i, guess in enumerate([3, 0, 8, 8, 1, 1]):
            logits[i, guess] = 5.0
        ce = aux.loss(logits, np.arange(n), record=True)
        self.assertGreater(float(ce), 0.0)
        got = dict(aux.scalars())
        self.assertAlmostEqual(got["tribe_guess/acc_precontact"], 3 / 4)
        self.assertAlmostEqual(got["tribe_guess/acc_precontact_turn_01"], 0.5)
        self.assertAlmostEqual(got["tribe_guess/acc_precontact_turn_02"], 1.0)
        self.assertAlmostEqual(got["tribe_guess/acc_postcontact"], 1.0)
        self.assertEqual(got["tribe_guess/steps_postcontact"], 1.0)
        self.assertAlmostEqual(precontact_accuracy(aux.scalars()), 0.75)

    def test_aux_reads_the_any_size_layout(self):
        """CHANGELOG 192: under POLYVISION_ANY_SIZE the tribe block moves (planes padded to P, mask plane); the aux loss
        must find it from the observation's size and refuse a size no layout has."""
        from py_rl.cleanrl.cleanrl.tribe_guess import TribeGuessAux

        env = {"POLYVISION_TRIBE_INPUTS": "1", "POLYVISION_ANY_SIZE": "1", "POLYVISION_FULL_GAME": "0",
               "POLYVISION_N_PLAYERS": "0"}
        with patch.dict(os.environ, env):
            layout = C.observation_layout(16, 16, any_size=True)
            plain = C.observation_layout(11, 11)
            self.assertNotEqual(layout.tribe_scalar_start, plain.tribe_scalar_start)
            b_obs = torch.zeros(2, layout.expected_obs_dim)
            b_priv = torch.zeros(2, layout.expected_obs_dim)
            t0 = layout.tribe_scalar_start
            b_priv[0, t0 + 16 + 5] = 1.0
            b_priv[1, t0 + 16 + 12] = 1.0
            b_obs[1, t0 + C.TRIBE_MET_OFFSET] = 1.0
            b_obs[:, layout.economy_scalar_start + 2] = 4 / 20.0
            aux = TribeGuessAux(b_obs, b_priv, max_turns=20)
            self.assertEqual(aux.label.tolist(), [5, 12])
            self.assertEqual(aux.met.tolist(), [False, True])
            self.assertEqual(aux.turn.tolist(), [4, 4])
            with self.assertRaises(RuntimeError):
                TribeGuessAux(torch.zeros(2, layout.expected_obs_dim + 1), b_priv, max_turns=20)


@unittest.skipUnless(RUN_JAVA, "requires local Java gateway (POLYVISION_RUN_JAVA_TESTS=1)")
class TribesEngineTests(unittest.TestCase):
    def make_env(self, tribe_inputs: bool, **extra):
        from pol_env.Tribes.py.register_env import TribesGymWrapper

        settings = dict(POLYVISION_PHASE="2", POLYVISION_COMBAT_MODE="1", POLYVISION_SOLO_NO_OPPONENT_MODE="0",
                        POLYVISION_MAX_TURNS="20", POLYVISION_INFO_MODE="fast", POLYVISION_RULES="polytopia_2_15",
                        POLYVISION_LEVEL_POOL_GLOB="levels/phase2_pool_1v1/train/*.csv",
                        POLYVISION_TRIBE_INPUTS="1" if tribe_inputs else "0", POLYVISION_MAX_LEGAL_ACTIONS="512")
        settings.update(extra)
        p = patch.dict(os.environ, settings)
        p.start()
        self.addCleanup(p.stop)
        env = TribesGymWrapper()
        self.addCleanup(env.close)
        return env

    def test_tribes_2020_hides_the_opponent_at_reset(self):
        # Under tribes_2020 each tribe meets itself while the level loads; that is not contact (review of #53).
        env = self.make_env(True, POLYVISION_RULES="tribes_2020", POLYVISION_COMBAT_LEAGUE="1",
                            POLYVISION_COMBAT_LEAGUE_SIMPLE_PROB="1", POLYVISION_COMBAT_LEAGUE_SWAP_PROB="0.5")
        layout = C.observation_layout(11, 11, "tribes_2020", False, False, tribe_inputs=True)
        seats, hidden, self_met = set(), 0, 0
        for seed in range(10):
            obs, _ = env.reset(seed=seed)
            seat = int(env.tribes_env.learner_seat)
            seats.add(seat)
            raw = env.tribes_env.get_observation(relabel=False)["tribes"]
            # the self-meeting this guards against; not every reset has it (seat 1 can list only [0]: real contact)
            self_met += int(seat in raw[str(seat)]["tribesMet"])
            met = (1 - seat) in raw[str(seat)]["tribesMet"]  # real contact (capitals in sight)
            _, opp, met_bit, score = tribe_block(obs, layout)
            self.assertEqual(met_bit, 1.0 if met else 0.0, f"seed {seed}")
            if not met:
                hidden += 1
                self.assertEqual((game_id_of(opp), score), (None, 0.0), f"seed {seed}")
        self.assertEqual(seats, {0, 1})
        self.assertGreater(hidden, 0)
        self.assertGreater(self_met, 0)

    def test_opponent_hidden_until_contact_then_true_in_both_seats(self):
        env = self.make_env(True, POLYVISION_COMBAT_LEAGUE="1", POLYVISION_COMBAT_LEAGUE_SIMPLE_PROB="1",
                            POLYVISION_COMBAT_LEAGUE_SWAP_PROB="0.5", POLYVISION_PRIVILEGED_OBS="1")
        self.assertTrue(C.tribe_inputs_of_version(env.PHASE1_ENVIRONMENT_VERSION))
        layout = layout_215()
        rng = np.random.default_rng(0)
        seen = set()  # (seat, met)
        for seed in range(10):
            obs, info = env.reset(seed=seed)
            self.assertEqual(np.asarray(obs).shape, (layout.expected_obs_dim,))
            seat = int(env.tribes_env.learner_seat)
            for _ in range(400):
                raw = env.tribes_env.get_observation(relabel=False)["tribes"]
                want_own = C.TRIBES_ENGINE_TO_GAME_TRIBE[int(raw[str(seat)]["type"])]
                want_opp = C.TRIBES_ENGINE_TO_GAME_TRIBE[int(raw[str(1 - seat)]["type"])]
                met = (1 - seat) in raw[str(seat)]["tribesMet"]
                own, opp, met_bit, score = tribe_block(obs, layout)
                self.assertEqual(game_id_of(own), want_own)
                self.assertEqual(met_bit, 1.0 if met else 0.0)
                if met:
                    self.assertEqual(game_id_of(opp), want_opp)
                    self.assertAlmostEqual(score, raw[str(1 - seat)]["score"] / 1000.0, places=5)
                else:
                    self.assertEqual((game_id_of(opp), score), (None, 0.0))
                p_own, p_opp, _, _ = tribe_block(info["privileged_obs"], layout)
                self.assertEqual((game_id_of(p_own), game_id_of(p_opp)), (want_own, want_opp))  # always shown
                self.assertFalse(climate_block(obs, layout).any())  # the Tribes engine has no climate
                seen.add((seat, met))
                ids = np.asarray(info["legal_global_ids_padded"]).reshape(-1)
                valid = np.flatnonzero(np.asarray(info["legal_action_valid_mask"], dtype=bool).reshape(-1))
                obs, _r, term, trunc, info = env.step(int(ids[int(rng.choice(valid))]))
                if term or trunc or (met and (seat, True) in seen and len(seen) >= 2):
                    break
        self.assertEqual(seen, {(0, False), (0, True), (1, False), (1, True)}, f"before and after, both seats: {seen}")

    def test_flag_off_has_no_tribe_inputs(self):
        env = self.make_env(False)
        obs, _ = env.reset(seed=1)
        self.assertEqual(np.asarray(obs).shape[0], layout_215(False, False).expected_obs_dim)
        self.assertFalse(C.tribe_inputs_of_version(env.PHASE1_ENVIRONMENT_VERSION))
        self.assertNotIn("tribesMet", env.tribes_env.get_observation()["tribes"]["0"])


def _real_engine():
    try:
        import engine_fast
        from pol_env.Tribes.py import polybots_env as pe
        engine_fast.Batch(games=1, size=11, rules=os.environ.get(pe.RULES_ENV_VAR) or None)
    except (ImportError, ValueError, OSError):
        return None
    return engine_fast


@unittest.skipUnless(RUN_JAVA and _real_engine() is not None, "needs engine_fast and POLYVISION_RUN_JAVA_TESTS=1")
class PolybotsEngineTests(unittest.TestCase):
    def test_opponent_hidden_until_contact_then_true_in_both_seats(self):
        from pol_env.Tribes.py import polybots_env as pe
        from tools import arena_bot as ab

        saved = dict(os.environ)
        try:
            os.environ.update({"POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1", "POLYVISION_MAX_TURNS": "12",
                               "POLYVISION_TRIBE_INPUTS": "1", "POLYVISION_POLYBOTS_LEARNER_TRIBES": "10,4",
                               "POLYVISION_POLYBOTS_OPPONENT_TRIBES": "7,13,10", "POLYVISION_POLYBOTS_SWAP_PROB": "0.5",
                               "POLYVISION_PRIVILEGED_OBS": "1"})
            env = pe.PolybotsCombatEnv()
            self.assertTrue(C.tribe_inputs_of_version(env.encoder.metadata()["phase1_environment_version"]))
            layout = layout_215()
            seen, rng, climate_seen = set(), np.random.default_rng(0), set()
            for episode in range(10):
                obs, info = env.reset(seed=episode)
                ei = env.episode_info
                want_own, want_opp, seat = ei["polybots_learner_tribe"], ei["polybots_opponent_tribe"], ei["polybots_learner_seat"]
                for _ in range(600):
                    rows = [r for r in np.asarray(env._turn.players)
                            if int(ab._field(env._turn, "player_fields", r, "seat")) not in (seat, -1)]
                    met = bool(rows)
                    own, opp, met_bit, score = tribe_block(obs, layout)
                    self.assertEqual(game_id_of(own), want_own)
                    self.assertEqual(met_bit, 1.0 if met else 0.0)
                    if met:
                        self.assertEqual(game_id_of(opp), want_opp)
                        self.assertAlmostEqual(score, int(ab._field(env._turn, "player_fields", rows[0], "score")) / 1000.0,
                                               places=5)
                    else:
                        self.assertEqual((game_id_of(opp), score), (None, 0.0))
                    p_own, p_opp, _, _ = tribe_block(info["privileged_obs"], layout)
                    self.assertEqual((game_id_of(p_own), game_id_of(p_opp)), (want_own, want_opp))
                    names = list(env._turn.names["tile_planes"])
                    tiles = np.asarray(env._turn.tiles)
                    explored_cl = tiles[names.index("climate")][tiles[names.index("explored")] == 1]
                    want_cl = np.array([float((explored_cl == t).any()) for t in C.GAME_TRIBE_IDS])
                    np.testing.assert_allclose(climate_block(obs, layout), want_cl, atol=1e-6)
                    climate_seen.add(bool(want_cl[C.GAME_TRIBE_IDS.index(want_opp)] > 0) and not met
                                     and want_opp != want_own)
                    seen.add((seat, met))
                    ids = np.asarray(info["legal_global_ids_padded"]).reshape(-1)
                    valid = np.flatnonzero(np.asarray(info["legal_action_valid_mask"], dtype=bool).reshape(-1))
                    obs, _r, term, trunc, info = env.step(int(ids[int(rng.choice(valid))]))
                    if term or trunc:
                        break
            self.assertEqual(seen, {(1, False), (1, True), (2, False), (2, True)}, f"before and after, both seats: {seen}")
            self.assertIn(True, climate_seen, "the opponent's land should show before contact in some game")

            # A league snapshot without tribe inputs loads (pe.load_snapshot, as the league and evaluate_polybots do)
            # and plays on this env's observations.
            from py_rl.cleanrl.cleanrl.spatial_agent import SpatialResNetAgent

            meta = dict(env.encoder.metadata(max_legal_actions=512), network_arch="spatial_resnet_composed",
                        actor_mode="legal_features")
            meta["phase1_environment_version"] = meta["phase1_environment_version"].replace(
                C.TRIBE_INPUTS_VERSION_SUFFIX, "")
            meta["observation_dim"] = int(meta["observation_dim"]) - DIM
            with patch.dict(os.environ, {"POLYVISION_TRIBE_INPUTS": "0"}):
                old = SpatialResNetAgent(envs=None, action_space_n=int(meta["action_space_n"]), composed_actions=True)
            path = os.path.join(tempfile.mkdtemp(), "old.cleanrl_model")
            torch.save(old.state_dict(), path)
            with open(path + ".action_interface.json", "w") as fh:
                json.dump(meta, fh, default=str)
            snap = pe.load_snapshot(path, env.encoder)
            obs, info = env.reset(seed=99)
            ids = np.asarray(info["legal_global_ids_padded"]).reshape(-1)
            valid = np.asarray(info["legal_action_valid_mask"], dtype=bool).reshape(-1)
            feats = np.asarray(info["legal_action_features_padded"], dtype=np.float32).reshape(ids.size, -1)
            self.assertIn(snap.act(obs, ids, valid, feats), set(ids[valid].tolist()))
            env.close()
        finally:
            os.environ.clear()
            os.environ.update(saved)


if __name__ == "__main__":
    unittest.main()
