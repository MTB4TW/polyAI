"""Combat tribe inputs on the batched path (POLYVISION_TRIBE_INPUTS=1; CHANGELOG 182).

- spec: the 50 tribe scalars sit after the coach-v1 observation (`spec.TRIBE_SCALARS`, the layout's tribe block);
  `obs_dim` / `obs_dim_from_env` size the scheduler rows and shared memory; the wiring accepts that width.
- kernels/tribe.py on hand-built arrays: own tribe always shown, opponent hidden until met (unless revealed), the
  game's setup overriding the player table, unknown ids at zero, climate flags over explored tiles only.
- On real polybots games (engine_fast): the vec block equals the legacy translation's at every learner decision of
  the legacy env, both seats, before and after contact, for the actor (hidden) and the privileged merged view
  (revealed); special tribes included.
- L3 (POLYVISION_RUN_JAVA_TESTS=1, the allfeat 1M checkpoint): the wired vector env with every kernel vec equals the
  legacy vector env bitwise with tribe inputs on (rush with special tribes; the league with an allfeat 1M snapshot
  that has no tribe inputs), with zero fallbacks.
Dev seeds only (5001-5040).
"""
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pol_env.Tribes.py import environment_contract as C  # noqa: E402

with patch.dict(os.environ, {"POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots"}):
    # the batched package refuses to import outside combat on polybots: switches set for the imports only
    from pol_env.Tribes.py.batched import spec  # noqa: E402
    from pol_env.Tribes.py.batched.kernels import base_obs as _B  # noqa: E402,F401
    from pol_env.Tribes.py.batched.kernels import privileged as _PV  # noqa: E402,F401
    from pol_env.Tribes.py.batched.kernels import tribe as _T  # noqa: E402,F401

RUN_JAVA = os.environ.get("POLYVISION_RUN_JAVA_TESTS") == "1"
REPO = Path(__file__).resolve().parents[4]


def _engine():
    try:
        import engine_fast  # noqa: F401
    except ImportError:
        return False
    return True


class SpecTest(unittest.TestCase):
    def test_tribe_block_follows_the_coach_layout(self):
        lay = C.observation_layout(11, 11, "polytopia_2_15", False, True, True, tribe_inputs=True)
        self.assertEqual((lay.tribe_scalar_start, lay.tribe_scalar_end),
                         (spec.TRIBE_SCALARS.start, spec.TRIBE_SCALARS.stop))
        self.assertEqual(lay.expected_obs_dim, spec.OBS_DIM_TRIBE)
        self.assertEqual(spec.obs_dim(False), spec.OBS_DIM)
        self.assertEqual(spec.obs_dim(True), spec.OBS_DIM + 50)
        base = C.observation_layout(11, 11, "polytopia_2_15", False, True, True)
        self.assertEqual(base.expected_obs_dim, spec.OBS_DIM)
        env = {"POLYVISION_COMBAT_MODE": "1"}
        self.assertEqual(spec.obs_dim_from_env(env), spec.OBS_DIM)
        self.assertEqual(spec.obs_dim_from_env(dict(env, POLYVISION_TRIBE_INPUTS="1")), spec.OBS_DIM_TRIBE)


def _arrays(seats, tribes, scores, explored, climate, me=1):
    tiles = np.zeros((1, 29, 121), np.int16)
    from pol_env.Tribes.py.batched.kernels import base_obs as B
    tiles[0, B._P["explored"]] = explored
    tiles[0, B._P["climate"]] = climate
    players = np.full((1, 4, 4), -1, np.int64)
    for k, (s, t, sc) in enumerate(zip(seats, tribes, scores)):
        players[0, k] = (s, t, 0, sc)
    scalars = np.array([[me, 3, 5]], np.int64)
    return tiles, scalars, players


class KernelTest(unittest.TestCase):
    def block(self, *a, game_tribes=None, reveal=False, **kw):
        from pol_env.Tribes.py.batched.kernels.tribe import tribe_block
        tiles, scalars, players = _arrays(*a, **kw)
        gt = None if game_tribes is None else np.asarray([game_tribes], np.int64)
        return tribe_block(tiles, scalars, players, np.array([0]), gt, reveal)[0]

    def test_hidden_until_met_and_revealed(self):
        explored = np.zeros(121, np.int16)
        climate = np.zeros(121, np.int16)
        b = self.block([1], [10], [700], explored, climate)                    # only our row: not met
        self.assertEqual(int(np.argmax(b[:16])) + 2, 10)
        self.assertEqual(b[16:32].sum(), 0.0)
        self.assertEqual((b[32], b[33]), (0.0, 0.0))
        b = self.block([1], [10], [700], explored, climate, game_tribes=(10, 7), reveal=True)
        self.assertEqual(int(np.argmax(b[16:32])) + 2, 7)                       # revealed: setup's tribe, score 0
        self.assertEqual((b[32], b[33]), (0.0, 0.0))
        b = self.block([1, 2], [10, 13], [700, 1250], explored, climate)       # met
        self.assertEqual(int(np.argmax(b[16:32])) + 2, 13)
        self.assertAlmostEqual(float(b[33]), 1.25, places=6)
        self.assertEqual(b[32], 1.0)
        b = self.block([1, 2], [10, 13], [700, 1250], explored, climate, game_tribes=(4, 17))
        self.assertEqual((int(np.argmax(b[:16])) + 2, int(np.argmax(b[16:32])) + 2), (4, 17))
        b = self.block([1, 2], [10, 99], [700, 1], explored, climate)          # unknown id: zeros
        self.assertEqual(b[16:32].sum(), 0.0)

    def test_climate_flags_over_explored_tiles(self):
        explored = np.zeros(121, np.int16)
        climate = np.full(121, 7, np.int16)
        climate[:5] = 13
        explored[:3] = 1
        b = self.block([1], [10], [0], explored, climate)
        flags = b[34:50]
        self.assertEqual(flags[13 - 2], 1.0)
        self.assertEqual(flags[7 - 2], 0.0)                                     # never explored
        self.assertEqual(flags.sum(), 1.0)


@unittest.skipUnless(_engine(), "needs engine_fast")
class LegacyParityTest(unittest.TestCase):
    """The vec block against the legacy env's own observation and privileged view at every learner decision."""

    def test_vec_block_equals_the_legacy_translation(self):
        from pol_env.Tribes.py import polybots_env as pe
        from pol_env.Tribes.py.batched.kernels.privileged import merge_tiles
        from pol_env.Tribes.py.batched.kernels.tribe import game_tribes_array, tribe_block

        env_vars = {"POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots",
                    "POLYVISION_COMBAT_LEAGUE": "0", "POLYVISION_POLYBOTS_OPPONENT": "rush",
                    "POLYVISION_MAX_TURNS": "12", "POLYVISION_TRIBE_INPUTS": "1", "POLYVISION_PRIVILEGED_OBS": "1",
                    "POLYVISION_UNIT_STATUS": "1", "POLYVISION_POLYBOTS_EXTRA": "1",
                    "POLYVISION_POLYBOTS_LEARNER_TRIBES": "10,4,3,16",
                    "POLYVISION_POLYBOTS_OPPONENT_TRIBES": "7,13,17,5", "POLYVISION_POLYBOTS_SWAP_PROB": "0.5"}
        with patch.dict(os.environ, env_vars):
            env = pe.PolybotsCombatEnv()
            sl = spec.TRIBE_SCALARS
            rng = np.random.default_rng(0)
            seen, n = set(), 0
            for seed in range(5001, 5013):
                obs, info = env.reset(seed=seed, options={"map_seed": seed})
                for _ in range(300):
                    turn, other = env._turn, env.game.other_turn()
                    gt = game_tribes_array([env.game.tribe_pair(env.learner_seat)])
                    vec = tribe_block(np.asarray(turn.tiles)[None], np.asarray(turn.scalars)[None],
                                      np.asarray(turn.players)[None], np.array([0]), gt, False)[0]
                    np.testing.assert_array_equal(vec, np.asarray(obs, np.float32)[sl])
                    their = np.array([int(np.asarray(other.scalars)[0])])
                    merged = merge_tiles(np.asarray(turn.tiles)[None], np.asarray(other.tiles)[None], their)
                    pv = tribe_block(merged, np.asarray(turn.scalars)[None], np.asarray(turn.players)[None],
                                     np.array([0]), gt, True)[0]
                    np.testing.assert_array_equal(pv, np.asarray(info[C.PRIVILEGED_OBS_INFO_KEY], np.float32)[sl])
                    seen.add((int(env.learner_seat), bool(vec[C.TRIBE_MET_OFFSET] > 0)))
                    n += 1
                    ids = np.asarray(info["legal_global_ids_padded"]).reshape(-1)
                    valid = np.flatnonzero(np.asarray(info["legal_action_valid_mask"], bool).reshape(-1))
                    obs, _r, term, trunc, info = env.step(int(ids[int(rng.choice(valid))]))
                    if term or trunc:
                        break
            env.close()
        self.assertEqual(seen, {(1, False), (1, True), (2, False), (2, True)}, seen)
        self.assertGreater(n, 200)


@unittest.skipUnless(RUN_JAVA and _engine() and (REPO / "runs/init/allfeat_1m").is_dir(),
                     "needs engine_fast, the allfeat 1M checkpoint and POLYVISION_RUN_JAVA_TESTS=1")
class WiredTribeParityTest(unittest.TestCase):
    def setUp(self):
        self._environ = dict(os.environ)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._environ)

    def _run(self, config, steps):
        from tools.batched import vecenv_parity as V
        os.environ["POLYVISION_BATCHED_KERNELS"] = "all=vec"
        out = V.run(config, n=4, steps=steps, seed=5021, league_seed=5022, verbose=False)
        self.assertIsNone(out["mismatch"], out["mismatch"])
        self.assertIsNone(out["rng_leak"])
        self.assertGreater(out["episodes"], 0)
        k = out["batched_stats"][0]["kernels"]
        self.assertIn("tribe", k["pipeline"]["seconds_kernels"])
        for name, v in k["fallback"].items():
            self.assertEqual(v["fallback"], 0, name)
        return out

    def test_l3_rush_tribes_all_vec(self):
        self._run("rush_tribes", int(os.environ.get("POLYVISION_WIRING_L3_STEPS", "60")))

    def test_l3_league_tribes_all_vec(self):
        out = self._run("league_tribes", int(os.environ.get("POLYVISION_WIRING_L3_STEPS", "80")))
        self.assertGreater(out["kinds"].get("snapshot", 0), 0, out["kinds"])

    def test_l3_league_with_a_tribe_input_snapshot(self):
        """A league snapshot that has tribe inputs itself (the league's own future members): its seat gets the game's
        tribes (seat_move / policy_seat_move_gen game_tribes), bitwise. The snapshot is allfeat 1M warm-started into
        spatial_resnet_composed+tribe_guess with random weights on the tribe columns, so they change its moves."""
        import json
        import tempfile

        import torch
        from types import SimpleNamespace

        from tools.batched import vecenv_parity as V
        from tools.batched.record_traces import ALLFEAT_1M
        from pol_env.Tribes.py import polybots_env as pe
        from py_rl.cleanrl.cleanrl.agent_factory import make_agent
        from py_rl.cleanrl.cleanrl.init_from import apply_init_from

        V.setup("rush_tribes")
        os.environ.update({"POLYVISION_COMBAT_LEAGUE": "0", "POLYVISION_MAX_TURNS": "20"})
        env = pe.PolybotsCombatEnv()
        arch = "spatial_resnet_composed+tribe_guess"
        meta = dict(env.encoder.metadata(actor_mode="legal_features", max_legal_actions=512), network_arch=arch)
        env.close()
        envs = SimpleNamespace(single_observation_space=None,
                               single_action_space=SimpleNamespace(n=int(meta["action_space_n"])))
        torch.manual_seed(5)
        agent = make_agent(envs, network_arch=arch, actor_mode="legal_features", max_legal_actions=512,
                           legal_action_feature_dim=int(meta["legal_action_feature_dim"]))
        apply_init_from(agent, str(ALLFEAT_1M), target_meta=meta, network_arch=arch)
        with torch.no_grad():
            agent.scalar_backbone[0].weight[:, -spec.TRIBE_DIM:].normal_(0, 0.5)
        path = os.path.join(tempfile.mkdtemp(), "model_checkpoint_1.cleanrl_model")
        torch.save(agent.state_dict(), path)
        with open(path + ".action_interface.json", "w") as fh:
            json.dump(meta, fh, default=str)
        os.environ.clear()
        os.environ.update(self._environ)
        saved = dict(V.CONFIGS["league_tribes"])
        V.CONFIGS["league_tribes"]["POLYVISION_COMBAT_LEAGUE_GLOB"] = path
        try:
            out = self._run("league_tribes", int(os.environ.get("POLYVISION_WIRING_L3_STEPS", "80")))
        finally:
            V.CONFIGS["league_tribes"] = saved
        self.assertGreater(out["kinds"].get("snapshot", 0), 0, out["kinds"])


if __name__ == "__main__":
    unittest.main()
