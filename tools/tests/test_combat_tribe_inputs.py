"""Combat tribe inputs (POLYVISION_TRIBE_INPUTS=1): one-hots of our tribe and the opponent's (CHANGELOG 112).

Pure tests always run (contract, the encoder on hand-built observations, the arena translation, warm start with
identical logits, the privileged critic, the league adapter). The engine tests are opt-in:
POLYVISION_RUN_JAVA_TESTS=1 (Tribes engine), and engine_fast installed as well for polybots-engine.
"""

import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import torch

from pol_env.Tribes.py import environment_contract as C

RUN_JAVA = os.environ.get("POLYVISION_RUN_JAVA_TESTS") == "1"
COMBAT = "combat_v5_scaled_scalars_horizon_20"
RULES_SUFFIX = "+rules_polytopia_2_15_r2"  # last, as the wrapper builds the version


def tribe_block(obs, layout):
    block = np.asarray(obs, dtype=np.float32).reshape(-1)[layout.tribe_scalar_start:layout.tribe_scalar_end]
    return block[:16], block[16:]


def game_id_of(one_hot):
    hits = np.flatnonzero(np.asarray(one_hot) == 1.0)
    assert len(hits) <= 1 and set(np.unique(one_hot)) <= {0.0, 1.0}, one_hot
    return C.GAME_TRIBE_IDS[int(hits[0])] if len(hits) else None


class ContractTests(unittest.TestCase):
    def test_layout_appends_32_scalars_at_the_end(self):
        for us in (False, True):
            off = C.observation_layout(11, 11, "polytopia_2_15", False, us, False)
            on = C.observation_layout(11, 11, "polytopia_2_15", False, us, True)
            self.assertEqual(on.expected_obs_dim - off.expected_obs_dim, 32)
            self.assertEqual((on.tribe_scalar_start, on.tribe_scalar_end), (off.expected_obs_dim, on.expected_obs_dim))
            self.assertEqual(on.spatial_channels, off.spatial_channels)
            self.assertEqual(on.scalar_dim, off.scalar_dim + 32)
            self.assertEqual(off.tribe_scalar_start, off.tribe_scalar_end)
        # The sizes the report quotes: 6,695 -> 6,727 (7,300 -> 7,332 with unit status).
        self.assertEqual(C.observation_layout(11, 11, "polytopia_2_15", False, False, False).expected_obs_dim, 6695)
        self.assertEqual(C.observation_layout(11, 11, "polytopia_2_15", False, False, True).expected_obs_dim, 6727)
        self.assertEqual(C.observation_layout(11, 11, "polytopia_2_15", False, True, True).expected_obs_dim, 7332)

    def test_version_suffix_and_combat_only(self):
        v = C.versioned_for_tribe_inputs("combat_v5_x", True)
        self.assertEqual(v, "combat_v5_x+tribe_inputs_v1")
        self.assertTrue(C.tribe_inputs_of_version(v))
        self.assertFalse(C.tribe_inputs_of_version("combat_v5_x"))
        self.assertEqual(C.versioned_for_tribe_inputs("combat_v5_x", False), "combat_v5_x")
        self.assertTrue(C.resolve_tribe_inputs({"POLYVISION_TRIBE_INPUTS": "1", "POLYVISION_PHASE": "2"}))
        self.assertFalse(C.resolve_tribe_inputs({}))
        with self.assertRaises(ValueError):
            C.resolve_tribe_inputs({"POLYVISION_TRIBE_INPUTS": "1"})  # Phase 1 stays unchanged
        with self.assertRaises(ValueError):
            C.resolve_tribe_inputs({"POLYVISION_TRIBE_INPUTS": "yes", "POLYVISION_COMBAT_MODE": "1"})

    def test_tribe_tables_agree_with_the_arena_and_the_engine(self):
        from pol_env.Tribes.py import polybots_env as pe
        from tools import arena_bot as ab

        self.assertEqual(len(C.GAME_TRIBE_IDS), 16)
        self.assertEqual(C.TRIBES_ENGINE_TO_GAME_TRIBE, {ours: gid for gid, ours in ab.TRIBE_TO_OURS.items()})
        # Same tribe names as the rule data's (polybots_env.TRIBE_RULE_NAMES, by our engine key).
        for ours, aliases in pe.TRIBE_RULE_NAMES.items():
            name = C.GAME_TRIBE_NAMES[C.TRIBES_ENGINE_TO_GAME_TRIBE[ours]]
            self.assertIn(name.lower().replace("-", ""), aliases)
        names = tuple(C.GAME_TRIBE_NAMES[t] for t in (pe.TRIBE_BARDUR, pe.TRIBE_IMPERIUS, pe.TRIBE_XIN_XI, pe.TRIBE_OUMAJI))
        self.assertEqual(names, ("Bardur", "Imperius", "Xin-xi", "Oumaji"))

    def test_game_tribe_prefers_the_game_id(self):
        self.assertEqual(C.game_tribe_of({"type": 2}), 4)  # Tribes BARDUR -> game 4
        self.assertEqual(C.game_tribe_of({"type": 2, "gameTribe": 16}), 16)  # Polaris: no Tribes engine tribe
        self.assertIsNone(C.game_tribe_of({"type": 99}))
        self.assertIsNone(C.game_tribe_of({"gameTribe": 1}))
        self.assertEqual(C.tribe_one_hot(None), [0.0] * 16)
        self.assertEqual(C.tribe_one_hot(17)[-1], 1.0)


class EncoderTests(unittest.TestCase):
    """TribesGymWrapper._tribe_input_scalars on the observation dicts both engines produce."""

    def scalars(self, tribes, controlled):
        from pol_env.Tribes.py.register_env import TribesGymWrapper
        values = TribesGymWrapper._tribe_input_scalars(tribes, controlled)
        self.assertEqual(len(values), 32)
        return game_id_of(values[:16]), game_id_of(values[16:])

    def test_both_seats_on_a_tribes_engine_dict(self):
        tribes = {"0": {"type": 3}, "1": {"type": 1}}  # Oumaji, Imperius
        self.assertEqual(self.scalars(tribes, 0), (10, 7))
        self.assertEqual(self.scalars(tribes, 1), (7, 10))

    def test_arena_translation_carries_the_game_ids_only_with_the_flag(self):
        from tools import arena_bot as ab
        from tools.tests.test_arena_bot import scenario

        with patch.dict(os.environ, {"POLYVISION_TRIBE_INPUTS": "0"}):
            plain = ab.translate(scenario(), with_moves=False).obs
        self.assertNotIn("gameTribe", plain["tribes"]["0"])  # the translated dict without the flag is unchanged
        for seat_tribes in ((4, 3), (10, 13), (16, 17)):
            turn = scenario()
            turn.players[0][1], turn.players[1][1] = seat_tribes
            with patch.dict(os.environ, {"POLYVISION_TRIBE_INPUTS": "1"}):
                obs = ab.translate(turn, with_moves=False).obs
            # Our seat is always "0" in the translation; special tribes (3 Aquarion, 16, 17) keep their own id.
            self.assertEqual(self.scalars(obs["tribes"], 0), seat_tribes)


class WarmStartTests(unittest.TestCase):
    """--init-from a checkpoint without tribe inputs: zero weights on the new inputs, identical logits."""

    def setUp(self):
        p = patch.dict(os.environ, {"POLYVISION_RULES": "polytopia_2_15", "POLYVISION_PHASE": "2",
                                    "POLYVISION_COMBAT_MODE": "1"})
        p.start()
        self.addCleanup(p.stop)

    def meta(self, n, tribe_inputs, arch="spatial_resnet_composed"):
        layout = C.observation_layout(11, 11, "polytopia_2_15", False, False, tribe_inputs)
        return {"network_arch": arch, "actor_mode": "legal_features", "observation_dim": str(layout.expected_obs_dim),
                "legal_action_feature_dim": 47, "map_width": "11", "map_height": "11",
                "legal_action_feature_version": "v1_4_parity_spatial_and_cost", "action_space_n": str(n),
                "phase1_environment_version": C.versioned_for_tribe_inputs(COMBAT, tribe_inputs) + RULES_SUFFIX}

    def test_logits_and_value_are_identical(self):
        from py_rl.cleanrl.cleanrl.action_types import build_global_action_catalog
        from py_rl.cleanrl.cleanrl.init_from import apply_init_from
        from py_rl.cleanrl.cleanrl.spatial_agent import SpatialResNetAgent

        n = int(build_global_action_catalog(11, 11, True, "polytopia_2_15").total_size)
        torch.manual_seed(0)
        with patch.dict(os.environ, {"POLYVISION_TRIBE_INPUTS": "0"}):
            src = SpatialResNetAgent(envs=None, action_space_n=n, composed_actions=True)
        tmp = tempfile.mkdtemp()
        path = os.path.join(tmp, "src.cleanrl_model")
        torch.save(src.state_dict(), path)
        with open(path + ".action_interface.json", "w") as fh:
            json.dump(self.meta(n, False), fh)
        with patch.dict(os.environ, {"POLYVISION_TRIBE_INPUTS": "1"}):
            torch.manual_seed(1)
            tgt = SpatialResNetAgent(envs=None, action_space_n=n, composed_actions=True)
            report = apply_init_from(tgt, path, target_meta=self.meta(n, True), network_arch="spatial_resnet_composed")
        self.assertIn("scalar_backbone.0.weight", report["remapped"])
        self.assertEqual(report["reset_prefixes"], [], "gaining tribe inputs must keep the critic")
        self.assertEqual(report["kept_fresh"], [])

        rng = np.random.default_rng(0)
        old_dim = C.observation_layout(11, 11, "polytopia_2_15", False, False, False).expected_obs_dim
        x_old = torch.as_tensor(rng.normal(size=(4, old_dim)), dtype=torch.float32)
        onehots = torch.zeros(4, 32)
        for i in range(4):
            onehots[i, int(rng.integers(0, 16))] = 1.0
            onehots[i, 16 + int(rng.integers(0, 16))] = 1.0
        x_new = torch.cat([x_old, onehots], dim=1)
        ids = torch.as_tensor(rng.integers(0, n, size=(4, 64)), dtype=torch.long)
        valid = torch.as_tensor(rng.random((4, 64)) < 0.7)
        valid[:, 0] = True
        feats = torch.as_tensor(rng.normal(size=(4, 64, 47)), dtype=torch.float32)
        with torch.no_grad():
            a = src.get_action_distribution(x_old, legal_global_ids=ids, legal_action_valid_mask=valid,
                                            legal_action_features=feats).logits
            b = tgt.get_action_distribution(x_new, legal_global_ids=ids, legal_action_valid_mask=valid,
                                            legal_action_features=feats).logits
            torch.testing.assert_close(a, b, rtol=0, atol=1e-6)
            torch.testing.assert_close(src.get_value(x_old), tgt.get_value(x_new), rtol=0, atol=1e-6)

    def test_privileged_critic_grows_its_scalar_inputs(self):
        from py_rl.cleanrl.cleanrl.privileged_critic import (
            PrivilegedCritic, load_privileged_critic_for_init, privileged_critic_path,
        )

        old_dim = C.observation_layout(11, 11, "polytopia_2_15", False, False, False).expected_obs_dim
        torch.manual_seed(0)
        with patch.dict(os.environ, {"POLYVISION_TRIBE_INPUTS": "0"}):
            old = PrivilegedCritic(old_dim)
        tmp = tempfile.mkdtemp()
        model = os.path.join(tmp, "src.cleanrl_model")
        torch.save(old.state_dict(), privileged_critic_path(model))
        with patch.dict(os.environ, {"POLYVISION_TRIBE_INPUTS": "1"}):
            new = PrivilegedCritic(old_dim + 32)
            self.assertTrue(load_privileged_critic_for_init(new, model))
        x = torch.randn(3, old_dim)
        x_new = torch.cat([x, torch.eye(16)[[0, 3, 8]], torch.eye(16)[[1, 1, 15]]], dim=1)
        with torch.no_grad():
            torch.testing.assert_close(old(x), new(x_new), rtol=0, atol=1e-6)

    def test_league_adapter_drops_the_tribe_inputs_for_an_old_snapshot(self):
        from pol_env.Tribes.py.combat_selfplay import without_tribe_inputs

        wrapper = SimpleNamespace(TRIBE_INPUTS=True, UNIT_STATUS=False, FOG_MEMORY=False, RULES_VERSION="polytopia_2_15")
        run = self.meta(100, True)
        old = self.meta(100, False)
        env_meta, space, (start, end) = without_tribe_inputs(wrapper, old, run)
        self.assertEqual(env_meta["phase1_environment_version"], old["phase1_environment_version"])
        self.assertEqual(int(env_meta["observation_dim"]), int(old["observation_dim"]))
        self.assertEqual(space.shape, (int(old["observation_dim"]),))
        self.assertEqual((end - start, end), (32, int(run["observation_dim"])))
        self.assertIsNone(without_tribe_inputs(wrapper, run, run))  # a snapshot with the inputs plays as is
        self.assertIsNone(without_tribe_inputs(SimpleNamespace(TRIBE_INPUTS=False), old, old))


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

    def test_one_hots_match_the_engine_tribes_in_both_seats(self):
        env = self.make_env(True, POLYVISION_COMBAT_LEAGUE="1", POLYVISION_COMBAT_LEAGUE_SIMPLE_PROB="1",
                            POLYVISION_COMBAT_LEAGUE_SWAP_PROB="0.5")
        self.assertTrue(C.tribe_inputs_of_version(env.PHASE1_ENVIRONMENT_VERSION))
        layout = C.observation_layout(11, 11, "polytopia_2_15", False, False, True)
        seats, pairs = set(), set()
        for seed in range(12):
            obs, info = env.reset(seed=seed)
            self.assertEqual(np.asarray(obs).shape, (layout.expected_obs_dim,))
            seat = int(env.tribes_env.learner_seat)
            raw = env.tribes_env.get_observation(relabel=False)["tribes"]
            want_own = C.TRIBES_ENGINE_TO_GAME_TRIBE[int(raw[str(seat)]["type"])]
            want_opp = C.TRIBES_ENGINE_TO_GAME_TRIBE[int(raw[str(1 - seat)]["type"])]
            own, opp = tribe_block(obs, layout)
            self.assertEqual((game_id_of(own), game_id_of(opp)), (want_own, want_opp), f"seed {seed} seat {seat}")
            # Unchanged within the game.
            ids = np.asarray(info["legal_global_ids_padded"]).reshape(-1)
            valid = np.asarray(info["legal_action_valid_mask"], dtype=bool).reshape(-1)
            obs2, *_ = env.step(int(ids[np.flatnonzero(valid)[0]]))
            self.assertTrue(np.array_equal(np.concatenate(tribe_block(obs2, layout)), np.concatenate((own, opp))))
            seats.add(seat)
            pairs.add((want_own, want_opp))
        self.assertEqual(seats, {0, 1}, "both seats must be checked")
        self.assertTrue(any(a != b for a, b in pairs), f"the maps should give the two seats different tribes: {pairs}")

    def test_flag_off_has_no_tribe_inputs(self):
        env = self.make_env(False)
        obs, _ = env.reset(seed=1)
        self.assertEqual(np.asarray(obs).shape[0], C.observation_layout(11, 11, "polytopia_2_15", False, False, False).expected_obs_dim)
        self.assertFalse(C.tribe_inputs_of_version(env.PHASE1_ENVIRONMENT_VERSION))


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
    def test_one_hots_match_the_game_tribes_in_both_seats(self):
        from pol_env.Tribes.py import polybots_env as pe

        saved = dict(os.environ)
        try:
            os.environ.update({"POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1", "POLYVISION_MAX_TURNS": "3",
                               "POLYVISION_TRIBE_INPUTS": "1", "POLYVISION_POLYBOTS_LEARNER_TRIBES": "10,4",
                               "POLYVISION_POLYBOTS_OPPONENT_TRIBES": "7,13,10", "POLYVISION_POLYBOTS_SWAP_PROB": "0.5",
                               "POLYVISION_PRIVILEGED_OBS": "1"})
            env = pe.PolybotsCombatEnv()
            self.assertTrue(C.tribe_inputs_of_version(env.encoder.metadata()["phase1_environment_version"]))
            layout = C.observation_layout(11, 11, "polytopia_2_15", False, False, True)
            seats, pairs = set(), set()
            rng = np.random.default_rng(0)
            for episode in range(10):
                obs, info = env.reset(seed=episode)
                ei = env.episode_info
                want = (ei["polybots_learner_tribe"], ei["polybots_opponent_tribe"])
                for vec in (obs, info["privileged_obs"]):
                    own, opp = tribe_block(vec, layout)
                    self.assertEqual((game_id_of(own), game_id_of(opp)), want, f"episode {episode}: {ei}")
                # A few random steps: still the same tribes.
                for _ in range(5):
                    ids = np.asarray(info["legal_global_ids_padded"]).reshape(-1)
                    valid = np.flatnonzero(np.asarray(info["legal_action_valid_mask"], dtype=bool).reshape(-1))
                    obs, _r, term, trunc, info = env.step(int(ids[int(rng.choice(valid))]))
                    if term or trunc:
                        break
                    own, opp = tribe_block(obs, layout)
                    self.assertEqual((game_id_of(own), game_id_of(opp)), want)
                seats.add(ei["polybots_learner_seat"])
                pairs.add(want)
            self.assertEqual(seats, {1, 2}, "both seats must be checked")
            self.assertGreater(len(pairs), 2)

            # A league snapshot without tribe inputs loads (pe.load_snapshot, as the league and evaluate_polybots do)
            # and plays on this env's observations.
            from py_rl.cleanrl.cleanrl.spatial_agent import SpatialResNetAgent

            meta = dict(env.encoder.metadata(max_legal_actions=512), network_arch="spatial_resnet_composed",
                        actor_mode="legal_features")
            meta["phase1_environment_version"] = meta["phase1_environment_version"].replace(
                C.TRIBE_INPUTS_VERSION_SUFFIX, "")
            meta["observation_dim"] = int(meta["observation_dim"]) - 32
            with patch.dict(os.environ, {"POLYVISION_TRIBE_INPUTS": "0"}):
                old = SpatialResNetAgent(envs=None, action_space_n=int(meta["action_space_n"]), composed_actions=True)
            tmp = tempfile.mkdtemp()
            path = os.path.join(tmp, "old.cleanrl_model")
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
