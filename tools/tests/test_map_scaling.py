"""Map-scaled environment settings (pol_env/Tribes/py/map_scaling.py, CHANGELOG 205-210).

Pure tests (no engine, no JVM): the flags and their contract (all off by default, any-size combat only, version
suffixes), the episode-cap / game-length / shaping formulas, PolybotsConfig with every flag off equal to before, the
relative per-action features on a hand-built catalog position, and tools/arena_bot.translate's city cap with
POLYVISION_UNCAPPED_CITIES off (unchanged) and on (the hidden cities keep their actions).

Real games (engine_fast + the JVM wrapper on econ11's interface; skipped otherwise): at 11x11 with 2 seats, an env
with every new setting on plays the same game as one with every setting off (same observations, wrapper features,
integer columns and rewards; only the appended relative columns and the version strings differ), and a 16x16 env
with the settings on reports the scaled caps and game length. Dev map seeds 5001-5010 only (diagnostic).
"""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from tools.tests.test_any_size import ECON11, REAL_OK, _catalog, _clean_env, _real_env

COMBAT = {"POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots"}
ANY = dict(COMBAT, POLYVISION_ANY_SIZE="1")
ALL_ON = {"POLYVISION_SCALE_EPISODE_CAPS": "1", "POLYVISION_AREA_SHAPING": "1", "POLYVISION_UNCAPPED_CITIES": "1",
          "POLYVISION_GAME_TURNS": "side", "POLYVISION_RELATIVE_FEATURES": "1"}


class FlagContractTest(unittest.TestCase):
    def test_off_by_default_and_any_size_only(self):
        from pol_env.Tribes.py import environment_contract as C
        for env in ({}, COMBAT, ANY):
            self.assertFalse(C.resolve_scale_episode_caps(env))
            self.assertFalse(C.resolve_uncapped_cities(env))
            self.assertFalse(C.resolve_relative_features(env))
            self.assertEqual(C.resolve_area_shaping(env), 0.0)
            self.assertEqual(C.resolve_game_turns(env), "")
        for name, value in ALL_ON.items():
            for env in ({}, COMBAT):  # needs POLYVISION_ANY_SIZE=1
                with self.assertRaises(ValueError):
                    {"POLYVISION_SCALE_EPISODE_CAPS": C.resolve_scale_episode_caps,
                     "POLYVISION_AREA_SHAPING": C.resolve_area_shaping,
                     "POLYVISION_UNCAPPED_CITIES": C.resolve_uncapped_cities,
                     "POLYVISION_GAME_TURNS": C.resolve_game_turns,
                     "POLYVISION_RELATIVE_FEATURES": C.resolve_relative_features}[name](dict(env, **{name: value}))
        self.assertEqual(C.resolve_area_shaping(dict(ANY, POLYVISION_AREA_SHAPING="0.5")), 0.5)
        for bad in ("3", "-1"):
            with self.assertRaises(ValueError):
                C.resolve_area_shaping(dict(ANY, POLYVISION_AREA_SHAPING=bad))
        with self.assertRaises(ValueError):
            C.resolve_relative_features(dict(ANY, POLYVISION_RELATIVE_FEATURES="2"))
        with self.assertRaises(ValueError):
            C.resolve_uncapped_cities(dict(ANY, POLYVISION_ENGINE="tribes", POLYVISION_UNCAPPED_CITIES="1"))

    def test_version_suffixes(self):
        from pol_env.Tribes.py import environment_contract as C
        from pol_env.Tribes.py import map_scaling as MS
        v = "combat_v5_scaled_scalars_horizon_20+any_size_v1+rules_polytopia_2_15_r2"
        self.assertEqual(MS.version_suffixes(v, ANY), v)  # all off: unchanged
        on = MS.version_suffixes(v, dict(ANY, **ALL_ON))
        self.assertEqual(on, "combat_v5_scaled_scalars_horizon_20+any_size_v1+episode_caps_v1+uncapped_cities_v1"
                             "+game_turns_v1+relative_features_v1+rules_polytopia_2_15_r2")
        self.assertEqual(MS.version_suffixes(on, dict(ANY, **ALL_ON)), on)  # idempotent
        # reward-only: no suffix
        self.assertEqual(MS.version_suffixes(v, dict(ANY, POLYVISION_AREA_SHAPING="1")), v)
        # a checkpoint without the suffix is refused by the environment with it
        meta = {k: "x" for k in C.CHECKPOINT_REQUIRED_FIELDS}
        meta["phase1_environment_version"] = v
        env = dict(meta, phase1_environment_version=MS.version_suffixes(v, dict(ANY, POLYVISION_GAME_TURNS="40")))
        with self.assertRaises(C.CheckpointCompatibilityError):
            C.validate_checkpoint_compatibility(meta, env)
        C.validate_checkpoint_compatibility(meta, dict(meta))

    def test_checkpoint_interface(self):
        from pol_env.Tribes.py import map_scaling as MS
        from pol_env.Tribes.py import polybots_env as pe
        v = "combat_v5_scaled_scalars_horizon_20+any_size_v1+rules_polytopia_2_15_r2"
        old = pe.checkpoint_interface({"phase1_environment_version": v})
        self.assertFalse(any(k in old for k in ALL_ON))  # an older checkpoint's interface is unchanged
        new = pe.checkpoint_interface({"phase1_environment_version": MS.version_suffixes(v, dict(ANY, **ALL_ON))})
        self.assertEqual({k: new[k] for k in ALL_ON if k in new},
                         {"POLYVISION_SCALE_EPISODE_CAPS": "1", "POLYVISION_UNCAPPED_CITIES": "1",
                          "POLYVISION_RELATIVE_FEATURES": "1"})


class FormulaTest(unittest.TestCase):
    def test_caps(self):
        from pol_env.Tribes.py import map_scaling as MS
        self.assertEqual(MS.area_factor(11), 1.0)
        self.assertEqual(MS.area_factor(8), 1.0)  # never below the configured caps
        self.assertEqual(MS.scaled_decisions(1000, 11), 1000)
        self.assertEqual(MS.scaled_decisions(1000, 20), round(1000 * 400 / 121))
        self.assertEqual(MS.scaled_decisions(1000, 30, 2.0), round(1000 * 900 / 121 * 2))
        self.assertEqual(MS.scaled_action_limit(3000, 11, 2), 3000)
        self.assertEqual(MS.scaled_action_limit(3000, 11, 4), 6000)
        self.assertEqual(MS.scaled_action_limit(3000, 20, 3), round(3000 * 400 / 121 * 1.5))

    def test_game_turns(self):
        from pol_env.Tribes.py import map_scaling as MS
        self.assertIsNone(MS.game_turns_for(20, 20, ANY))
        side = dict(ANY, POLYVISION_GAME_TURNS="side")
        self.assertEqual([MS.game_turns_for(s, 20, side) for s in (8, 11, 14, 16, 20, 30)], [20, 20, 25, 29, 36, 55])
        table = dict(ANY, POLYVISION_GAME_TURNS="11:20,20:45")
        self.assertEqual([MS.game_turns_for(s, 20, table) for s in (11, 16, 20)], [20, 20, 45])
        self.assertEqual(MS.game_turns_for(11, 20, dict(ANY, POLYVISION_GAME_TURNS="30")), 30)
        for bad in ("0", "201", "11:20,11:30", "x"):
            with self.assertRaises(ValueError):
                MS.parse_game_turns(bad)

    def test_area_shaping(self):
        from pol_env.Tribes.py import environment_contract as C
        from pol_env.Tribes.py import map_scaling as MS
        from pol_env.Tribes.py import polybots_env as pe
        with patch.dict(os.environ, {}, clear=False):
            w = pe.load_combat_reward_weights({})
        self.assertIs(MS.area_scaled_weights(w, 22, ANY), w)  # off: the same dict
        on = dict(ANY, POLYVISION_AREA_SHAPING="1")
        self.assertEqual(MS.area_scaled_weights(w, 11, on), w)  # 11x11: exactly the same weights
        big = MS.area_scaled_weights(w, 22, on)
        self.assertIsNot(big, w)
        for k, v in w.items():
            if k in C.MAP_SCALED_SHAPING_TERMS:
                self.assertAlmostEqual(big[k], v * 0.25)
            else:
                self.assertEqual(big[k], v, k)  # outcome terms, events, parameters untouched
        half = MS.area_scaled_weights(w, 22, dict(ANY, POLYVISION_AREA_SHAPING="0.5"))
        self.assertAlmostEqual(half["city"], w["city"] * 0.5)


class ConfigTest(unittest.TestCase):
    FIELDS = ("size", "max_turns", "action_limit", "max_decisions", "max_decisions_per_turn", "game_turns", "cap_base")

    def _cfg(self, env, size=None):
        from pol_env.Tribes.py import any_size as AS
        from pol_env.Tribes.py import polybots_env as pe
        with _clean_env(env):
            c = pe.PolybotsConfig.from_environ()
            return AS.config_for_size(c, size) if size else c

    def test_all_off_is_unchanged(self):
        for env in (COMBAT, ANY):
            c = self._cfg(env)
            self.assertEqual((c.max_turns, c.action_limit, c.max_decisions, c.game_turns, c.cap_base),
                             (20, 3000, 1000, None, ()))
            self.assertEqual(c.turn_limit, 20)
        for size in (11, 16, 30):
            c = self._cfg(ANY, size)
            self.assertEqual((c.action_limit, c.max_decisions, c.game_turns, c.cap_base, c.turn_limit),
                             (3000, 1000, None, (), 20))
        from pol_env.Tribes.py import map_scaling as MS
        self.assertEqual(MS.game_action_limit(self._cfg(ANY, 20), 4), 3000)

    def test_scaled_caps(self):
        from pol_env.Tribes.py import map_scaling as MS
        env = dict(ANY, POLYVISION_SCALE_EPISODE_CAPS="1", POLYVISION_POLYBOTS_MAX_DECISIONS="800")
        c11 = self._cfg(env, 11)
        self.assertEqual((c11.max_decisions, c11.action_limit), (800, 3000))
        c20 = self._cfg(env, 20)
        self.assertEqual(c20.max_decisions, round(800 * 400 / 121))
        self.assertEqual(MS.game_action_limit(c20, 2), round(3000 * 400 / 121))
        # 19835 for 4 seats: above the engine's ceiling, which refuses the game; clamped only on request (CHANGELOG 224)
        self.assertEqual(MS.game_action_limit(c20, 4, {}), round(3000 * 400 / 121 * 2))
        self.assertEqual(MS.game_action_limit(c20, 4, {MS.ENGINE_ACTION_LIMIT_CLAMP_ENV: "1"}),
                         MS.ENGINE_ACTION_LIMIT_MAX)
        self.assertEqual(MS.game_action_limit(c20, 2, {MS.ENGINE_ACTION_LIMIT_CLAMP_ENV: "1"}), round(3000 * 400 / 121))
        # idempotent: 20 then back to 11 gives the configured caps again
        from pol_env.Tribes.py import any_size as AS
        with _clean_env(env):
            back = AS.config_for_size(c20, 11)
        self.assertEqual((back.max_decisions, back.action_limit), (800, 3000))

    def test_game_turns_and_caps(self):
        from pol_env.Tribes.py import map_scaling as MS
        env = dict(ANY, POLYVISION_SCALE_EPISODE_CAPS="1", POLYVISION_GAME_TURNS="side")
        c = self._cfg(env, 20)
        self.assertEqual((c.max_turns, c.game_turns, c.turn_limit), (20, 36, 36))  # the horizon stays 20
        self.assertEqual(c.max_decisions, round(1000 * 400 / 121 * 36 / 20))
        self.assertEqual(MS.scaled_action_limit(3000, 20, 3, MS.turn_factor(c)),
                         round(3000 * 400 / 121 * 1.5 * 36 / 20))
        self.assertEqual(MS.game_action_limit(c, 3, {}), round(3000 * 400 / 121 * 1.5 * 36 / 20))
        self.assertEqual(MS.game_action_limit(c, 3, {MS.ENGINE_ACTION_LIMIT_CLAMP_ENV: "1"}),
                         MS.ENGINE_ACTION_LIMIT_MAX)  # 26777: clamped (CHANGELOG 224)
        c11 = self._cfg(env, 11)
        self.assertEqual((c11.turn_limit, c11.max_decisions), (20, 1000))


def _spec(size):
    from pol_env.Tribes.py import any_size as AS
    return AS.size_spec(_catalog(size))


class RelativeFeatureTest(unittest.TestCase):
    def test_hand_built_position(self):
        from pol_env.Tribes.py import environment_contract as C
        from pol_env.Tribes.py import map_scaling as MS
        size = 14
        spec = _spec(size)
        H = size
        t_move = spec.type_names.index("MOVE")
        tile_types = [i for i, n in enumerate(spec.type_names) if spec.has_tile[i] and not spec.pair[i]]
        none_types = [i for i, n in enumerate(spec.type_names) if not spec.has_tile[i]]
        obs = {"city": {"a": {"x": 2, "y": 3, "tribeID": 0, "isCapital": True},
                        "b": {"x": 5, "y": 5, "tribeID": 0, "isCapital": False},
                        "c": {"x": 10, "y": 12, "tribeID": 1, "isCapital": True},
                        "d": {"x": 13, "y": 0, "tribeID": 1, "isCapital": False}}}
        ids = [spec.encode(t_move, 2 * H + 4, 3 * H + 5),      # (2,4) -> (3,5)
               spec.encode(tile_types[0], 12 * H + 1),          # (12,1)
               spec.encode(none_types[0], 0),
               0]
        valid = np.array([True, True, True, False])
        rel = MS.relative_features(spec, ids, valid, obs)
        self.assertEqual(rel.shape, (4, C.RELATIVE_FEATURE_DIM))
        s = size - 1
        np.testing.assert_allclose(rel[0], [1, 1, 1, 1 / s, 2 / s, 8 / s, 7 / s], atol=1e-7)
        np.testing.assert_allclose(rel[1], [1, 1, 1, 10 / s, 10 / s, 1 / s, 1 / s], atol=1e-7)
        np.testing.assert_allclose(rel[2], [0, 1, 1, 0, 0, 0, 0])
        np.testing.assert_allclose(rel[3], 0)
        # no capital, no enemy city seen: only the tile flag
        rel2 = MS.relative_features(spec, ids, valid, {"city": {}})
        np.testing.assert_allclose(rel2[:, 1:], 0)
        np.testing.assert_allclose(rel2[:, 0], [1, 1, 0, 0])
        # the decode agrees with the integer columns on pair rows (the columns are x * H + y)
        src, tgt = MS.action_tiles(spec, ids, valid)
        self.assertEqual((int(src[0]), int(tgt[0])), (2 * H + 4, 3 * H + 5))
        self.assertEqual((int(src[3]), int(tgt[3])), (-1, -1))


class UncappedCitiesTranslateTest(unittest.TestCase):
    def _turn(self):
        from tools import arena_bot as ab
        from tools.tests.test_arena_bot import ME, TILE_PLANES, move, sized_turn
        n = 20
        turn = sized_turn(n)
        tiles = turn.tiles.reshape(len(TILE_PLANES), n, n)
        ix = {name: TILE_PLANES.index(name) for name in TILE_PLANES}
        extra = [(x, y) for y in (6, 10, 14) for x in (2, 6, 10, 14)][:11]  # 12 cities of ours in all
        moves = list(turn.moves)
        for i, (x, y) in enumerate(extra):
            tiles[ix["improvement"], y, x] = ab.IMPROVEMENT_CITY
            tiles[ix["improvement_level"], y, x] = 3 if i == 10 else 1
            tiles[ix["owner"], y, x], tiles[ix["ruling_city"], y, x] = ME, y * n + x
            moves.append(move("Train", y * n + x, -1, 2, 2))
        turn.tiles, turn.moves = tiles.reshape(len(TILE_PLANES), -1), np.array(moves, dtype=np.int32)
        return turn

    def test_off_unchanged_on_keeps_actions(self):
        from pol_env.Tribes.py import environment_contract as C
        from tools import arena_bot as ab
        with _clean_env({}):
            off = ab.translate(self._turn())
            default = ab.translate(self._turn(), uncapped_cities=False)
        self.assertEqual(off.legal, default.legal)
        self.assertEqual(off.obs, default.obs)
        self.assertNotIn(C.UNCAPPED_CITIES_TOTAL_FIELD, off.obs["tribes"]["0"])
        spawns = lambda tr: [a for a in tr.legal if a["type"] == "SPAWN"]  # noqa: E731
        self.assertEqual(len(spawns(off)), ab.MAX_OWNED_CITIES)
        with _clean_env(dict(ANY, POLYVISION_UNCAPPED_CITIES="1")):
            on = ab.translate(self._turn())
        self.assertEqual(len(spawns(on)), 12)  # every city keeps its actions
        self.assertEqual(on.notes["owned_city_over_cap"], 3)
        self.assertEqual(sum(c["tribeID"] == 0 for c in on.obs["city"].values()), ab.MAX_OWNED_CITIES)  # slots as before
        self.assertEqual(on.obs["tribes"]["0"][C.UNCAPPED_CITIES_TOTAL_FIELD], 12)
        self.assertEqual([a["idx"] for a in on.legal], list(range(len(on.legal))))
        # apart from the count and the kept actions, the observation dict is the one without the flag
        obs = {k: v for k, v in on.obs.items()}
        obs["tribes"] = {k: dict(v) for k, v in on.obs["tribes"].items()}
        del obs["tribes"]["0"][C.UNCAPPED_CITIES_TOTAL_FIELD]
        self.assertEqual(obs, off.obs)

    def test_cities_scalar_counts_all(self):
        from pol_env.Tribes.py import any_size as AS
        from pol_env.Tribes.py import environment_contract as C
        obs = {"tribes": {"0": {"citiesID": list(range(9)), C.UNCAPPED_CITIES_TOTAL_FIELD: 12}}}
        enc = SimpleNamespace(size=20, uncapped_cities=True, _context=lambda: (2, 1))
        got = AS.AnySizeEncoder.scalars(enc, obs, 5)
        k = 4 + C.ANY_SIZE_MAP_PRESETS + 2
        self.assertAlmostEqual(float(got[k]), 12 / (6 * 400 / 121), places=5)
        enc.uncapped_cities = False
        self.assertAlmostEqual(float(AS.AnySizeEncoder.scalars(enc, obs, 5)[k]), 9 / (6 * 400 / 121), places=5)


class RaggedArgsTest(unittest.TestCase):
    def test_feature_width(self):
        from pol_env.Tribes.py import environment_contract as C
        from py_rl.cleanrl.cleanrl import ppo_ragged
        argv = ["--network-arch", "spatial_resnet_any", "--actor-mode", "legal_features"]
        base = dict(ANY, POLYVISION_RULES="polytopia_2_15")
        with _clean_env(base):
            off = ppo_ragged.build_args(argv).legal_action_feature_dim
        with _clean_env(dict(base, POLYVISION_RELATIVE_FEATURES="1")):
            on = ppo_ragged.build_args(argv).legal_action_feature_dim
        self.assertEqual(on - off, C.RELATIVE_FEATURE_DIM)


@unittest.skipUnless(REAL_OK, "needs the econ11 checkpoint (for its interface) and engine_fast")
class RealMapScalingTest(unittest.TestCase):
    """Every new setting on at 11x11 / 2 seats plays the same game as every setting off."""

    @classmethod
    def setUpClass(cls):
        from pol_env.Tribes.py import environment_contract as C
        from pol_env.Tribes.py import polybots_env as pe

        cls._env = _clean_env(_real_env({"POLYVISION_POLYBOTS_SIZES": "11,16"}))
        cls._env.start()
        meta = C.read_checkpoint_metadata(ECON11)
        pe.use_checkpoint_interface(meta, source="--init-from checkpoint", growable=(C.TRIBE_INPUTS_ENV_VAR,))
        cls.base = pe.WrapperEncoder(pe.start_tribes_wrapper(max_turns=20))

    @classmethod
    def tearDownClass(cls):
        cls._env.stop()

    def _play(self, extra, size=11, steps=120, seed=5003):
        from pol_env.Tribes.py import any_size as AS
        from pol_env.Tribes.py import polybots_env as pe
        with patch.dict(os.environ, extra):
            cfg = AS.config_for_size(pe.PolybotsConfig.from_environ(), size)
            env = pe.PolybotsCombatEnv(encoder=self.base.copy(), config=cfg)
            obs, info = env.reset(seed=seed, options={"map_seed": seed, "learner_tribe": 3, "opponent_tribe": 7})
            rng = np.random.default_rng(seed)
            rows = []
            for _ in range(steps):
                ids = np.asarray(info["legal_global_ids_padded"]).reshape(-1)
                valid = np.asarray(info["legal_action_valid_mask"], bool).reshape(-1)
                feats = np.asarray(info["legal_action_features_padded"], np.float32)
                a = int(ids[int(rng.choice(np.flatnonzero(valid)))])
                rows.append((obs.copy(), ids.copy(), valid.copy(), feats.copy()))
                obs, r, te, tr, info = env.step(a)
                rows[-1] = rows[-1] + (float(r),)
                if te or tr:
                    break
            meta = env.encoder.metadata(actor_mode="legal_features", max_legal_actions=512)
            return env, rows, meta

    def test_same_game_at_11(self):
        from pol_env.Tribes.py import environment_contract as C
        _, off, m_off = self._play({})
        _, on, m_on = self._play(ALL_ON)
        self.assertEqual(len(off), len(on))
        D = m_off["legal_action_feature_dim"] - 3
        for (o0, i0, v0, f0, r0), (o1, i1, v1, f1, r1) in zip(off, on):
            np.testing.assert_array_equal(o0, o1)
            np.testing.assert_array_equal(i0, i1)
            np.testing.assert_array_equal(v0, v1)
            np.testing.assert_array_equal(f0[:, :D], f1[:, :D])
            np.testing.assert_array_equal(f0[:, D:], f1[:, -3:])
            self.assertEqual(r0, r1)
            rel = f1[:, D:D + C.RELATIVE_FEATURE_DIM]
            self.assertTrue((rel[~v1] == 0).all())
            self.assertTrue((rel[v1, 1] == 1).all())  # our capital is always known
            self.assertTrue(((rel >= 0) & (rel <= 1)).all())
        self.assertEqual(m_on["legal_action_feature_dim"], m_off["legal_action_feature_dim"] + C.RELATIVE_FEATURE_DIM)
        self.assertEqual(m_on["legal_action_feature_version"],
                         m_off["legal_action_feature_version"] + C.RELATIVE_FEATURES_VERSION_SUFFIX)
        v = m_on["phase1_environment_version"]
        for suffix in (C.EPISODE_CAPS_VERSION_SUFFIX, C.UNCAPPED_CITIES_VERSION_SUFFIX, C.GAME_TURNS_VERSION_SUFFIX,
                       C.RELATIVE_FEATURES_VERSION_SUFFIX):
            self.assertIn(suffix, v)
            self.assertNotIn(suffix, m_off["phase1_environment_version"])
        stripped = v
        for suffix in (C.EPISODE_CAPS_VERSION_SUFFIX, C.UNCAPPED_CITIES_VERSION_SUFFIX, C.GAME_TURNS_VERSION_SUFFIX,
                       C.RELATIVE_FEATURES_VERSION_SUFFIX):
            stripped = stripped.replace(suffix, "")
        self.assertEqual(stripped, m_off["phase1_environment_version"])

    def test_16_reports_scaled_settings(self):
        env, rows, _ = self._play(ALL_ON, size=16, steps=30, seed=5004)
        c = env.config
        self.assertEqual((c.max_turns, c.game_turns, c.turn_limit), (20, 29, 29))
        self.assertEqual(c.max_decisions, round(1000 * 256 / 121 * 29 / 20))
        self.assertEqual(env._game_action_limit([3, 7]), round(3000 * 256 / 121 * 29 / 20))
        self.assertGreater(len(rows), 5)
        # the shaping weights shrink by 121 / 256
        w_off = self._weights({}, 16)
        w_on = self._weights(ALL_ON, 16)
        self.assertAlmostEqual(w_on["city"], w_off["city"] * 121 / 256)
        self.assertEqual(w_on["win"], w_off["win"])

    def _weights(self, extra, size):
        from pol_env.Tribes.py import any_size as AS
        from pol_env.Tribes.py import polybots_env as pe
        with patch.dict(os.environ, extra):
            env = pe.PolybotsCombatEnv(encoder=self.base.copy(),
                                       config=AS.config_for_size(pe.PolybotsConfig.from_environ(), size))
            return env.reward.weights

    def test_econ11_warm_start_unchanged_with_relative_features(self):
        """econ11 warm-started into spatial_resnet_any with the relative columns: init_from starts them at zero, so
        the logits on 11x11 positions are econ11's."""
        import torch

        from pol_env.Tribes.py import any_size as AS
        from pol_env.Tribes.py import environment_contract as C
        from pol_env.Tribes.py import polybots_env as pe
        from py_rl.cleanrl.cleanrl.agent_factory import make_agent
        from py_rl.cleanrl.cleanrl.init_from import apply_init_from

        arch = "spatial_resnet_any+nseat_value+tribe_guess"
        env, rows, meta = self._play(ALL_ON, size=11, steps=160, seed=5001)
        rows = rows[::3]
        enc = env.encoder
        dim = int(meta["legal_action_feature_dim"])
        self.assertEqual(dim, 164 + C.RELATIVE_FEATURE_DIM)
        meta = dict(meta, network_arch=arch)
        src_layout = C.observation_layout(11, 11, enc.wrapper.RULES_VERSION, False, True, True, tribe_inputs=True)

        def unpad(x):
            v = AS.unpad_observation(x, src_layout, enc.layout)
            a, b = src_layout.tribe_scalar_start, src_layout.tribe_scalar_end
            return np.concatenate([v[:a], v[b:]])

        econ = C.read_checkpoint_metadata(ECON11)
        with patch.dict(os.environ, {"POLYVISION_TRIBE_INPUTS": "0", "POLYVISION_ANY_SIZE": "0"}):
            src = make_agent(SimpleNamespace(single_observation_space=None,
                                             single_action_space=SimpleNamespace(n=int(econ["action_space_n"]))),
                             network_arch="spatial_resnet_composed", actor_mode="legal_features",
                             max_legal_actions=512, legal_action_feature_dim=161)
        src.load_state_dict(torch.load(ECON11, map_location="cpu", weights_only=True))
        spaces = SimpleNamespace(single_observation_space=env.observation_space, single_action_space=env.action_space)
        torch.manual_seed(7)
        tgt = make_agent(spaces, network_arch=arch, actor_mode="legal_features", max_legal_actions=16384,
                         legal_action_feature_dim=dim)
        report = apply_init_from(tgt, ECON11, target_meta=meta, network_arch=arch)
        self.assertTrue(any(k.endswith("action_feature_encoder.0.weight") for k in report["extended"]))
        src.eval(), tgt.eval()
        ids = torch.as_tensor(np.stack([r[1] for r in rows])).long()
        valid = torch.as_tensor(np.stack([r[2] for r in rows]))
        feats = torch.as_tensor(np.stack([r[3] for r in rows]))
        x_old = torch.as_tensor(np.stack([unpad(r[0]) for r in rows]))
        x_new = torch.as_tensor(np.stack([r[0] for r in rows]))
        with torch.no_grad():
            a = src.get_action_distribution(x_old, legal_global_ids=ids, legal_action_valid_mask=valid,
                                            legal_action_features=feats[..., :161]).logits
            b = tgt.get_action_distribution(x_new, legal_global_ids=ids, legal_action_valid_mask=valid,
                                            legal_action_features=feats).logits
        torch.testing.assert_close(a[valid], b[valid], rtol=0, atol=1e-5)

    def test_uncapped_cities_encode_outside_the_full_game(self):
        """A real 16x16 position with 12 cities of ours (tools/tests/test_full_game._overflow_turn), translated without
        the full game: with POLYVISION_UNCAPPED_CITIES the base (econ) wrapper encodes the hidden cities' TRAIN ids as
        legal, the cities scalar counts every city, and the relative columns are written."""
        from pol_env.Tribes.py import any_size as AS
        from pol_env.Tribes.py import environment_contract as C
        from tools import arena_bot as ab
        from tools.tests.test_full_game import _game, _overflow_turn

        g, _ = _game(16, 11, [4, 7], 1)
        t, picks = _overflow_turn(g, 12)
        with patch.dict(os.environ, ALL_ON):
            self.assertFalse(ab.full_game_enabled())
            enc = AS.wrap_encoder(self.base.copy(), 16)
            self.assertFalse(enc.full_game)
            tr = ab.translate(t, 3)
            e = enc.encode(tr.obs, tr.legal, 3)
        with patch.dict(os.environ, {}):
            off = ab.translate(t, 3)
            e_off = AS.wrap_encoder(self.base.copy(), 16).encode(off.obs, off.legal, 3)
        n_hidden = off.notes.get("owned_city_over_cap", 0)
        self.assertGreaterEqual(n_hidden, 3)
        cat = enc.wrapper._catalog
        legal = set(np.asarray(e.ids)[np.asarray(e.valid)].tolist())
        legal_off = set(np.asarray(e_off.ids)[np.asarray(e_off.valid)].tolist())
        shown = {(c["x"], c["y"]) for c in tr.obs["city"].values() if c["tribeID"] == 0}
        hidden = [(i % 16, i // 16) for i in picks if (i % 16, i // 16) not in shown]
        self.assertEqual(len(hidden), n_hidden)
        for x, y in hidden:
            gid = cat.id_train("WARRIOR", cat.tile_id(x, y))
            self.assertIn(gid, legal)
            self.assertNotIn(gid, legal_off)
        lay = enc.layout
        k = lay.any_size_scalar_start + 4 + C.ANY_SIZE_MAP_PRESETS + 2
        total = tr.obs["tribes"]["0"][C.UNCAPPED_CITIES_TOTAL_FIELD]
        self.assertEqual(total, C.MAX_OWNED_CITIES + n_hidden)
        self.assertAlmostEqual(float(e.vec[k]), total / (6 * 256 / 121), places=5)
        self.assertAlmostEqual(float(e_off.vec[k]), C.MAX_OWNED_CITIES / (6 * 256 / 121), places=5)
        self.assertEqual(e.feats.shape[1], e_off.feats.shape[1] + C.RELATIVE_FEATURE_DIM)

    def test_any_size_checkpoint_grows_relative_columns(self):
        """An any-size checkpoint without the relative columns warm-starts into a run with them: the encoder (legal
        width - 3) keeps its columns, the new ones start at zero, and the logits are unchanged."""
        import json
        import tempfile

        import torch

        from pol_env.Tribes.py import environment_contract as C
        from py_rl.cleanrl.cleanrl.agent_factory import make_agent
        from py_rl.cleanrl.cleanrl.init_from import apply_init_from

        arch = "spatial_resnet_any"
        env, off, m_off = self._play({}, steps=60, seed=5002)
        _, on, m_on = self._play(ALL_ON, steps=60, seed=5002)
        spaces = SimpleNamespace(single_observation_space=env.observation_space, single_action_space=env.action_space)
        torch.manual_seed(3)
        src = make_agent(spaces, network_arch=arch, actor_mode="legal_features", max_legal_actions=16384,
                         legal_action_feature_dim=int(m_off["legal_action_feature_dim"])).eval()
        with torch.no_grad():  # the int columns' type embedding starts at zero: give the source a non-trivial one
            for p_ in src.parameters():
                p_.add_(0.01 * torch.randn_like(p_))
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "src.cleanrl_model")
            torch.save(src.state_dict(), path)
            with open(path + ".action_interface.json", "w") as fh:
                json.dump(dict(m_off, network_arch=arch, actor_mode="legal_features"), fh, default=str)
            torch.manual_seed(4)
            tgt = make_agent(spaces, network_arch=arch, actor_mode="legal_features", max_legal_actions=16384,
                             legal_action_feature_dim=int(m_on["legal_action_feature_dim"]))
            report = apply_init_from(tgt, path, target_meta=dict(m_on, network_arch=arch, actor_mode="legal_features"),
                                     network_arch=arch)
        tgt.eval()
        self.assertTrue(any(k.endswith("action_feature_encoder.0.weight") for k in report["extended"]))
        w = tgt.action_feature_encoder[0].weight.detach()
        D = int(m_off["legal_action_feature_dim"]) - 3
        self.assertEqual(float(w[:, D:].abs().sum()), 0.0)
        torch.testing.assert_close(w[:, :D], src.action_feature_encoder[0].weight, rtol=0, atol=0)

        def batch(rows):
            return (torch.as_tensor(np.stack([r[0] for r in rows])),
                    dict(legal_global_ids=torch.as_tensor(np.stack([r[1] for r in rows])).long(),
                         legal_action_valid_mask=torch.as_tensor(np.stack([r[2] for r in rows])),
                         legal_action_features=torch.as_tensor(np.stack([r[3] for r in rows]))))
        x0, l0 = batch(off[::4])
        x1, l1 = batch(on[::4])
        with torch.no_grad():
            a = src.get_action_distribution(x0, **l0).logits
            b = tgt.get_action_distribution(x1, **l1).logits
        v = l0["legal_action_valid_mask"]
        torch.testing.assert_close(a[v], b[v], rtol=0, atol=1e-5)
        self.assertEqual(int(m_on["legal_action_feature_dim"]) - int(m_off["legal_action_feature_dim"]),
                         C.RELATIVE_FEATURE_DIM)


@unittest.skipUnless(REAL_OK, "needs the econ11 checkpoint (for its interface) and engine_fast")
class RaggedMapScalingRolloutTest(unittest.TestCase):
    """The ragged trainer's sharded scheduler (slot machines, one shard per size 11 / 14) with every map-scaled
    setting on: the rows carry the relative columns, the slots the scaled caps, and the stored logprobs recompute."""

    def test_rollout(self):
        import torch

        from pol_env.Tribes.py import environment_contract as C
        from pol_env.Tribes.py import polybots_env as pe
        from tools.tests.test_any_size import _policy_for

        with _clean_env(_real_env(dict(ALL_ON, POLYVISION_POLYBOTS_SIZES="11,14"))):
            meta = C.read_checkpoint_metadata(ECON11)
            pe.use_checkpoint_interface(meta, source="--init-from checkpoint", growable=(C.TRIBE_INPUTS_ENV_VAR,))
            from pol_env.Tribes.py.batched.scheduler import ShardedRaggedScheduler
            from py_rl.cleanrl.cleanrl.agent_factory import make_agent

            dim = 164 + C.RELATIVE_FEATURE_DIM
            sched = ShardedRaggedScheduler(4, 2, {"privileged": True}, legal_trim=32, max_legal=16384, priv=True)
            try:
                sched.reset(seed=5005)
                infos = sched.settle()
                self.assertTrue(all(C.RELATIVE_FEATURES_VERSION_SUFFIX in str(i["phase1_environment_version"])
                                    for i in infos))
                spaces = SimpleNamespace(single_observation_space=sched.observation_space,
                                         single_action_space=sched.action_space)
                torch.manual_seed(1)
                agent = make_agent(spaces, network_arch="spatial_resnet_any+nseat_value", actor_mode="legal_features",
                                   max_legal_actions=16384, legal_action_feature_dim=dim).eval()
                batch = sched.collect(_policy_for(agent), 48)
            finally:
                sched.close()
            store = batch.store
            n = len(store)
            self.assertGreaterEqual(n, 48)
            mb = store.minibatch(np.arange(n), "cpu", multiple=32, cap=16384)
            self.assertEqual(mb["legal_features"].shape[-1], dim)
            with torch.no_grad():
                _g, _s, logp, _e, _v = agent.get_action_and_value(
                    mb["obs"], legal_global_ids=mb["legal_ids"].long(), legal_action_valid_mask=mb["legal_valid"],
                    legal_action_features=mb["legal_features"], selected_slot=mb["selected_slot"])
            torch.testing.assert_close(logp, mb["logprob"].float(), rtol=0, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
