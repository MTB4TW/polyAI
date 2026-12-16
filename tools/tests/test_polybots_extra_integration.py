"""POLYVISION_POLYBOTS_EXTRA=1 wiring (CHANGELOG 117): layout, encoder, B0 as a league snapshot, critic-keeping
versions. Needs the polybots engine and the Java wrapper (skipped otherwise); B0 at runs/init/b0 for the snapshot
test. Data seeds 30400+ only."""

import os
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
B0 = REPO_ROOT / "runs/init/b0/model_checkpoint_6832896.cleanrl_model"
RUN_ENV = {"POLYVISION_ENGINE": "polybots", "POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1",
           "POLYVISION_UNIT_STATUS": "1", "POLYVISION_POLYBOTS_EXTRA": "1", "POLYVISION_POLYBOTS_OPPONENT": "rush",
           "POLYVISION_POLYBOTS_LEARNER_TRIBES": "10", "POLYVISION_MAX_TURNS": "20",
           "POLYVISION_COMBAT_RULES_OFF": "village_capture_freeze,village_forced_moves,village_progress_moves,"
                                          "unit2_backtrack,city_wall_mask",
           "POLYVISION_COMBAT_EXTRA_ACTIONS": "MAKE_VETERAN,BUILD_ROAD,DISBAND,BURN_FOREST,DESTROY,HEAL_OTHERS,CONVERT"}


def engine_available():
    try:
        import engine_fast  # noqa: F401
        return (REPO_ROOT / "pol_env/Tribes/out").is_dir()
    except ImportError:
        return False


class VersionTests(unittest.TestCase):
    def test_reward_version_keeps_critic(self):
        from py_rl.cleanrl.cleanrl.init_from import _reward_version
        b0 = "combat_v5_scaled_scalars_horizon_20+polybots_r124_v1+rules_polytopia_2_15_r2"
        run = ("combat_v5_scaled_scalars_horizon_20+unit_status_v1+polybots_extra_v1+extra_actions_build_road-convert"
               "+wrapper_rules_off_city_wall_mask-village_forced_moves+polybots_r124_v1+rules_polytopia_2_15_r2")
        self.assertEqual(_reward_version(b0), _reward_version(run))

    def test_extra_needs_polybots(self):
        from pol_env.Tribes.py.environment_contract import resolve_polybots_extra
        with self.assertRaises(ValueError):
            resolve_polybots_extra({"POLYVISION_POLYBOTS_EXTRA": "1", "POLYVISION_ENGINE": "tribes"})
        self.assertFalse(resolve_polybots_extra({}))

    def test_layout_sizes(self):
        from pol_env.Tribes.py import polybots_extra
        from pol_env.Tribes.py.environment_contract import observation_layout
        off = observation_layout(11, 11, "polytopia_2_15", False, True, False)
        on = observation_layout(11, 11, "polytopia_2_15", False, True, True)
        n_planes, n_scalars = len(polybots_extra.plane_names()), len(polybots_extra.scalar_names())
        self.assertEqual(on.expected_obs_dim - off.expected_obs_dim, n_planes * 121 + n_scalars)
        self.assertEqual(on.polybots_extra_start, off.legacy_scalar_start)
        self.assertEqual(on.polybots_extra_scalar_end, on.expected_obs_dim)


@unittest.skipUnless(engine_available(), "needs engine_fast and the Java build")
class EnvTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = {k: os.environ.get(k) for k in RUN_ENV}
        os.environ.update(RUN_ENV)
        from pol_env.Tribes.py import polybots_env as pe
        cls.pe = pe
        cls.encoder = pe.WrapperEncoder(pe.start_tribes_wrapper(rules="polytopia_2_15", max_turns=20,
                                                                max_legal_actions=512))

    @classmethod
    def tearDownClass(cls):
        for k, v in cls.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_encoder_fills_extras(self):
        from pol_env.Tribes.py import polybots_extra
        from pol_env.Tribes.py.environment_contract import observation_layout
        env = self.pe.PolybotsCombatEnv(encoder=self.encoder)
        obs, info = env.reset(seed=30400, options={"map_seed": 30400})
        self.assertEqual(obs.shape, self.encoder.observation_space.shape)
        lay = observation_layout(11, 11, "polytopia_2_15", False, True, True)
        self.assertGreater(np.abs(obs[lay.polybots_extra_start:lay.polybots_extra_end]).sum(), 0)
        feats = np.asarray(info["legal_action_features_padded"])
        self.assertEqual(feats.shape[1], self.encoder.wrapper.ACTION_FEATURE_DIM)
        n_extra = len(polybots_extra.legal_names())
        self.assertEqual(feats.shape[1], 47 + 4 + n_extra)
        rng = np.random.default_rng(0)
        for _ in range(60):  # a few steps with memory
            ids, valid = np.asarray(info["legal_global_ids_padded"]), np.asarray(info["legal_action_valid_mask"], bool)
            obs, r, term, trunc, info = env.step(int(rng.choice(ids[valid])))
            self.assertTrue(np.isfinite(obs).all())
            if term or trunc:
                obs, info = env.reset(seed=30401, options={"map_seed": 30401})

    @unittest.skipUnless(B0.is_file(), "needs B0")
    def test_b0_snapshot_plays(self):
        snap = self.pe.load_snapshot(str(B0), self.encoder)
        self.assertIsNotNone(snap.strip)
        seat = self.pe.PolicySeat(self.encoder.copy(), snap.act)
        ef = self.pe.import_engine()
        game = self.pe.EngineGame(self.pe.make_batch(ef, 11), ef)
        game.reset(30402, [10, 4], 1, self.pe.MODE_MIGHT, 3000)
        for _ in range(80):
            if not game.playing():
                break
            game.play(seat.move(game.turn(), game.turns_ended[game.mover()]))
        self.assertGreater(seat.counts["policy"], 0)


if __name__ == "__main__":
    unittest.main()
