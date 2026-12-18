"""Any board size (POLYVISION_ANY_SIZE=1, CHANGELOG 184, docs/tribes-maps/DESIGN.md section 2).

Pure tests (no engine, no JVM): the size mix and shard split, the per-turn decision cap, the any-size layout and the
observation padding round trip, the per-size catalog / action-type table / global-id decode round trip for sizes
11/14/16/20/30, the integer legal columns against spatial_any.derive_legal_columns, the geometry-exempt checkpoint
compatibility, init_from's padded index map, the batched Spec factory and the legal_features kernel's board side.

Real games (engine_fast + the JVM wrapper; skipped otherwise): an any-size env per size 11/14/16/20/30 (one shared
JVM wrapper, no level of that size) whose legal rows' integer columns agree with the catalog decode of their global
id, with padded observations and the size scalars; econ11 warm-started into spatial_resnet_any on the any-size
interface (P = 14) gives econ11's logits and value on 11x11 positions; a short rollout through the ragged trainer's
sharded scheduler on a mixed 11 + 14 config with spatial_resnet_any as the (untrained) policy. Dev map seeds
5001-5010 only (diagnostic).
"""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

ECON11 = os.environ.get(
    "ECON11_CHECKPOINT",
    "/Users/kevinlai/repos/polyAI-wt-f3/runs/play/lev_econ11_5002k/model_checkpoint_5002649.cleanrl_model")
SIZES = (11, 14, 16, 20, 30)
COMBAT = {"POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots"}
EXTRA = ("BUILD_ROAD", "DISBAND", "BURN_FOREST", "DESTROY", "MAKE_VETERAN", "HEAL_OTHERS", "CONVERT")


def _clean_env(extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("POLYVISION_")}
    env.update(extra)
    return patch.dict(os.environ, env, clear=True)


def _have_engine():
    try:
        import engine_fast  # noqa: F401
    except ImportError:
        return False
    return True


def _catalog(size):
    from py_rl.cleanrl.cleanrl.action_types import build_global_action_catalog
    return build_global_action_catalog(size, size, True, "polytopia_2_15", EXTRA)


class SizeMixTest(unittest.TestCase):
    def test_parse_and_shards(self):
        from pol_env.Tribes.py import any_size as AS
        self.assertEqual(AS.parse_sizes("14:2, 11,16"), [(11, 1.0), (14, 2.0), (16, 1.0)])
        for bad in ("10", "31", "11,11", "11:0", "11:-1"):
            with self.assertRaises(ValueError):
                AS.parse_sizes(bad)
        mix = AS.parse_sizes("11,14:2,16")
        self.assertEqual(AS.pad_size(mix), 16)
        self.assertEqual(AS.assign_shard_sizes(mix, 3), [11, 14, 16])
        self.assertEqual(AS.assign_shard_sizes(mix, 7), [11, 11, 14, 14, 14, 16, 16])
        self.assertEqual(sorted(AS.assign_shard_sizes(mix, 4)), [11, 14, 14, 16])
        with self.assertRaises(ValueError):
            AS.assign_shard_sizes(mix, 2)
        with _clean_env({}):
            self.assertEqual(AS.size_mix(), [(11, 1.0)])
        with _clean_env({"POLYVISION_POLYBOTS_SIZES": "16,11"}):
            self.assertEqual(AS.supported_sizes(AS.size_mix()), [11, 16])

    def test_decisions_per_turn(self):
        from pol_env.Tribes.py import any_size as AS
        from tools import arena_bot as ab
        self.assertEqual(AS.decisions_per_turn(11), ab.MAX_DECISIONS_PER_TURN)
        self.assertEqual(AS.decisions_per_turn(8), 200)
        self.assertEqual(AS.decisions_per_turn(14), round(200 * 196 / 121))
        self.assertEqual(AS.decisions_per_turn(30), round(200 * 900 / 121))

    def test_config_flags_off_and_on(self):
        from pol_env.Tribes.py import polybots_env as pe
        with _clean_env(COMBAT):
            c = pe.PolybotsConfig.from_environ()
            self.assertEqual((c.size, c.max_decisions_per_turn), (11, 200))
            with self.assertRaises(ValueError):
                with _clean_env({"POLYVISION_ANY_SIZE": "1"}):  # combat-only
                    pe.PolybotsConfig.from_environ()
        with _clean_env(dict(COMBAT, POLYVISION_ANY_SIZE="1", POLYVISION_POLYBOTS_SIZES="14,20")):
            c = pe.PolybotsConfig.from_environ()
            self.assertEqual((c.size, c.max_decisions_per_turn), (14, round(200 * 196 / 121)))
        with _clean_env(dict(COMBAT, POLYVISION_ANY_SIZE="1", POLYVISION_POLYBOTS_SIZES="14,20",
                             POLYVISION_POLYBOTS_SIZE="20")):
            self.assertEqual(pe.PolybotsConfig.from_environ().size, 20)


class LayoutTest(unittest.TestCase):
    def test_flags_off_layout_unchanged(self):
        from pol_env.Tribes.py import environment_contract as C
        a = C.observation_layout(11, 11, "polytopia_2_15", False, True, True)
        self.assertEqual(a.expected_obs_dim, 22423)
        self.assertFalse(a.any_size)
        self.assertIsNone(a.n_seats_scalar)
        self.assertEqual(a.board_mask_start, a.board_mask_end)  # empty range, as every block that is off
        with _clean_env({"POLYVISION_ANY_SIZE": "1", **COMBAT}):  # never read from the environment
            self.assertEqual(C.observation_layout(11, 11, "polytopia_2_15", False, True, True).expected_obs_dim, 22423)

    def test_any_size_layout_and_padding_round_trip(self):
        from pol_env.Tribes.py import any_size as AS
        from pol_env.Tribes.py import environment_contract as C
        for size, pad in ((11, 11), (11, 14), (14, 16), (20, 30)):
            src = C.observation_layout(size, size, "polytopia_2_15", False, True, True, tribe_inputs=True)
            dst = C.observation_layout(pad, pad, "polytopia_2_15", False, True, True, tribe_inputs=True, any_size=True)
            self.assertEqual(dst.spatial_channels, src.spatial_channels + 1)  # the mask plane, last
            self.assertEqual(dst.scalar_dim, src.scalar_dim + C.ANY_SIZE_SCALAR_DIM)
            self.assertEqual(dst.n_seats_scalar, dst.any_size_scalar_start + 3)
            rng = np.random.default_rng(size)
            vec = rng.standard_normal(src.expected_obs_dim).astype(np.float32)
            sc = AS.any_size_scalars(size, size, 2, 3, 7, cities=4, score=1500, kills=3)
            out = AS.pad_observation(vec, src, dst, sc)
            self.assertEqual(out.shape, (dst.expected_obs_dim,))
            np.testing.assert_array_equal(AS.unpad_observation(out, src, dst), vec)
            mask = out[dst.board_mask_start:dst.board_mask_end].reshape(pad, pad)
            self.assertEqual(mask.sum(), size * size)
            self.assertTrue((mask[:size, :size] == 1).all())
            planes = out[: dst.board_mask_start].reshape(src.spatial_channels, pad, pad)
            self.assertTrue((planes[:, size:, :] == 0).all() and (planes[:, :, size:] == 0).all())
            np.testing.assert_array_equal(out[dst.any_size_scalar_start:], sc)

    def test_size_scalars(self):
        from pol_env.Tribes.py import any_size as AS
        from pol_env.Tribes.py import environment_contract as C
        s = AS.any_size_scalars(30, 30, 4, 5, 90, cities=12, score=6000, kills=20)
        names = dict(zip(C.ANY_SIZE_SCALARS, s.tolist()))
        self.assertAlmostEqual(names["board_width"], 1.0)
        self.assertAlmostEqual(names["board_area"], 1.0)
        self.assertAlmostEqual(names["n_seats"], 1.0)
        self.assertEqual(names["map_preset_5"], 1.0)
        self.assertAlmostEqual(names["turn_linear"], 3.0, places=5)  # never clipped
        self.assertGreater(names["turn_log"], 1.0)
        self.assertAlmostEqual(names["cities_per_area"], 12 / (6 * 900 / 121), places=5)
        self.assertAlmostEqual(AS.any_size_scalars(11, 11, 2, 1, 60)[C.ANY_SIZE_SCALARS.index("turn_log")], 1.0,
                               places=6)

    def test_version_suffix(self):
        from pol_env.Tribes.py import any_size as AS
        v = "combat_v5_x+polybots_r124_v1+wrapper_rules_off_city_wall_mask+rules_polytopia_2_15_r2"
        out = AS.any_size_version(v)
        self.assertEqual(out, "combat_v5_x+polybots_r124_v1+any_size_v1+wrapper_rules_off_city_wall_mask"
                              "+rules_polytopia_2_15_r2")
        self.assertEqual(AS.any_size_version(out), out)
        from py_rl.cleanrl.cleanrl.init_from import rules_of_version
        self.assertEqual(rules_of_version(out), "polytopia_2_15")


class CatalogTest(unittest.TestCase):
    """Per-size catalog, action types and the global-id decode, sizes 11/14/16/20/30."""

    def test_per_size_catalog_types_and_decode_round_trip(self):
        from pol_env.Tribes.py import any_size as AS
        base = _catalog(11)
        names = None
        for size in SIZES:
            cat = AS.sized_catalog(base, size)
            self.assertEqual(cat.fingerprint(), _catalog(size).fingerprint())  # = the JVM-free builder's catalog
            spec = AS.SizeSpec(cat)
            n = size * size
            if names is None:
                names = spec.type_names
            self.assertEqual(spec.type_names, names, size)  # the type table is the same at every size
            self.assertEqual(spec.n_actions, cat.total_size)
            self.assertEqual(spec.type_of([spec.n_actions - 1])[0], len(names) - 1)
            rng = np.random.default_rng(size)
            for t in range(len(names)):
                start, block = int(spec.starts[t]), int(spec.block[t])
                for gid in {start, start + block - 1, start + int(rng.integers(0, block))}:
                    tt, a, b = spec.decode(gid)
                    self.assertEqual(tt, t)
                    self.assertEqual(spec.encode(tt, a, b), gid)
                    if spec.pair[t]:
                        self.assertTrue(0 <= a < n and 0 <= b < n)
                    elif spec.has_tile[t]:
                        self.assertTrue(0 <= a < n and b == -1)
            # catalog helpers agree with the decode
            x, y = size - 1, size // 2
            tile = cat.tile_id(x, y)
            self.assertEqual(tile, x * size + y)
            t, a, b = spec.decode(cat.id_move(tile, 0))
            self.assertEqual((names[t], a, b), ("MOVE", tile, 0))
            t, a, b = spec.decode(cat.id_attack(3, tile))
            self.assertEqual((names[t], a, b), ("ATTACK", 3, tile))
            t, a, _ = spec.decode(cat.id_extra("BUILD_ROAD", tile=tile))
            self.assertEqual((names[t], a), ("BUILD_ROAD", tile))
            with self.assertRaises(ValueError):
                spec.decode(spec.n_actions)

    def test_legal_int_columns_match_derive_legal_columns_at_11(self):
        from pol_env.Tribes.py import any_size as AS
        from py_rl.cleanrl.cleanrl.spatial_any import derive_legal_columns
        spec = AS.SizeSpec(_catalog(11))
        rng = np.random.default_rng(3)
        K = 400
        ids = rng.integers(0, spec.n_actions, K).astype(np.int64)
        feats = rng.random((K, 161)).astype(np.float32)
        feats[:, 43:47] = rng.integers(0, 11, (K, 4)) / np.float32(10.0)
        valid = rng.random(K) < 0.8
        ours = AS.legal_int_columns(spec, ids, valid, feats)
        t, s, g = derive_legal_columns(torch.as_tensor(ids)[None], torch.as_tensor(feats)[None],
                                       torch.as_tensor(spec.starts), torch.as_tensor(spec.has_tile))
        ref = torch.stack([t, s, g], dim=-1)[0].numpy()
        np.testing.assert_array_equal(ours[valid], ref[valid])
        np.testing.assert_array_equal(ours[~valid], np.tile([0, -1, -1], ((~valid).sum(), 1)))

    def test_legal_int_columns_other_sizes(self):
        from pol_env.Tribes.py import any_size as AS
        for size in SIZES:
            cat = AS.sized_catalog(_catalog(11), size)
            spec = AS.SizeSpec(cat)
            sx, sy, tx, ty = 0, size - 1, size - 1, 1
            gid = cat.id_move(cat.tile_id(sx, sy), cat.tile_id(tx, ty))
            f = np.zeros((2, 161), np.float32)
            f[0, 43:47] = np.array([sx, sy, tx, ty], np.float32) / np.float32(size - 1)
            out = AS.legal_int_columns(spec, [gid, cat.id_research(cat.tech_types[0])], [True, True], f)
            self.assertEqual(out[0].tolist(), [spec.type_names.index("MOVE"), sx * size + sy, tx * size + ty])
            self.assertEqual(out[1, 1:].tolist(), [-1, -1])


class CompatibilityTest(unittest.TestCase):
    def meta(self, version, **kw):
        m = {"map_width": 11, "map_height": 11, "observation_dim": 22473, "action_space_n": 108821,
             "action_catalog_fingerprint": "a", "actor_mode": "legal_features",
             "legal_action_feature_version": "f", "legal_action_feature_dim": 164, "catalog_version": "c",
             "canonicalizer_version": "k", "phase1_opening_version": "o", "phase1_environment_version": version,
             "max_legal_actions": 512}
        m.update(kw)
        return m

    def test_geometry_exempt_only_when_both_any_size(self):
        from pol_env.Tribes.py import environment_contract as C
        v = "combat_v5+any_size_v1+rules_polytopia_2_15_r2"
        big = dict(map_width=16, map_height=16, observation_dim=50000, action_space_n=300000,
                   action_catalog_fingerprint="b", max_legal_actions=16384)
        C.validate_checkpoint_compatibility(self.meta(v), self.meta(v, **big))
        with self.assertRaises(C.CheckpointCompatibilityError):
            C.validate_checkpoint_compatibility(self.meta(v), self.meta(v, legal_action_feature_version="g", **big))
        with self.assertRaises(C.CheckpointCompatibilityError):
            plain = "combat_v5+rules_polytopia_2_15_r2"
            C.validate_checkpoint_compatibility(self.meta(plain), self.meta(plain, **big))
        with self.assertRaises(C.CheckpointCompatibilityError):
            C.validate_checkpoint_compatibility(self.meta("combat_v5+rules_polytopia_2_15_r2"), self.meta(v))

    def test_init_from_padded_index_map(self):
        from pol_env.Tribes.py import environment_contract as C
        from py_rl.cleanrl.cleanrl.init_from import observation_index_map
        src = C.observation_layout(11, 11, "polytopia_2_15", False, True, True)
        tgt = C.observation_layout(14, 14, "polytopia_2_15", False, True, True, tribe_inputs=True, any_size=True)
        m = observation_index_map(src, tgt)
        self.assertEqual(len(m), src.expected_obs_dim)
        # plane c, cell (x, y) -> the padded plane's (x, y)
        c, x, y = 5, 10, 3
        self.assertEqual(m[c * 121 + x * 11 + y], c * 196 + x * 14 + y)
        self.assertEqual(m[src.legacy_scalar_start], tgt.legacy_scalar_start)
        self.assertEqual(m[-1], tgt.polybots_extra_scalar_end - 1)
        self.assertIsNone(observation_index_map(tgt, src))
        same = observation_index_map(src, C.observation_layout(11, 11, "polytopia_2_15", False, True, True,
                                                                tribe_inputs=True))
        self.assertEqual(same, list(range(src.expected_obs_dim)))


class BatchedSpecTest(unittest.TestCase):
    def test_spec_factory_and_kernel_side(self):
        with _clean_env(COMBAT):
            from pol_env.Tribes.py.batched import spec
            s11 = spec.Spec(11)
            self.assertIs(s11, spec.Spec(11))
            self.assertEqual((s11.board, s11.nt, s11.obs_dim), (spec.BOARD, spec.NT, spec.OBS_DIM))
            np.testing.assert_array_equal(s11.transpose, spec.TRANSPOSE)
            self.assertEqual(s11.coord_scale, 10.0)
            s14 = spec.Spec(14)
            self.assertEqual(s14.transpose[1], 14)  # obs cell (0, 1) -> engine tile y * 14 + x = 14
            self.assertEqual(spec.obs_dim_from_env(), spec.OBS_DIM)
            with _clean_env(dict(COMBAT, POLYVISION_ANY_SIZE="1", POLYVISION_POLYBOTS_SIZES="11,14")):
                self.assertEqual(spec.obs_dim_from_env(), s14.any_obs_dim(False))
            with _clean_env(dict(COMBAT, POLYVISION_ANY_SIZE="1", POLYVISION_POLYBOTS_SIZES="11,14",
                                 POLYVISION_TRIBE_INPUTS="1")):
                self.assertEqual(spec.obs_dim_from_env(), s14.any_obs_dim(True))
            from pol_env.Tribes.py.batched.kernels import legal_features as LF
            # veckernel: the kernel takes any square board (its side's tables); a non-square one is refused
            ta = SimpleNamespace(tiles=np.zeros((1, 29, 196), np.int16), defence=None, scalars=np.zeros((1, 3)))
            feats, ok = LF.compute(ta, np.array([0]), np.array([0, 0]), np.zeros(0), np.zeros(0), None)
            self.assertEqual(feats.shape, (0, LF.N_COLS))
            self.assertTrue(ok.all())
            ta = SimpleNamespace(tiles=np.zeros((1, 29, 195), np.int16), defence=None, scalars=np.zeros((1, 3)))
            with self.assertRaisesRegex(ValueError, "not square"):
                LF.compute(ta, np.array([0]), np.array([0, 1]), np.array([0]), np.array([0]), None)
            from pol_env.Tribes.py.batched.scheduler import shard_board_sizes
            self.assertEqual(shard_board_sizes(2), [None, None])
            with _clean_env(dict(COMBAT, POLYVISION_ANY_SIZE="1", POLYVISION_POLYBOTS_SIZES="11,14")):
                self.assertEqual(shard_board_sizes(3), [11, 11, 14])


class NetworkAnySizeTest(unittest.TestCase):
    """spatial_resnet_any on the any-size observation (synthetic): P read per batch, mask plane = M, integer columns."""

    def test_pad_size_inference_and_padding_invariance(self):
        from pol_env.Tribes.py import any_size as AS
        from pol_env.Tribes.py import environment_contract as C
        from py_rl.cleanrl.cleanrl.spatial_any import SpatialAnyAgent, any_size_pad_of
        env = {"POLYVISION_RULES": "polytopia_2_15", **COMBAT, "POLYVISION_UNIT_STATUS": "1",
               "POLYVISION_POLYBOTS_EXTRA": "1", "POLYVISION_ANY_SIZE": "1"}
        with _clean_env(env):
            lay14 = C.observation_layout(14, 14, any_size=True)
            self.assertEqual(any_size_pad_of(lay14.expected_obs_dim), 14)
            envs = SimpleNamespace(single_observation_space=SimpleNamespace(shape=(lay14.expected_obs_dim,)),
                                   single_action_space=SimpleNamespace(n=1000))
            torch.manual_seed(0)
            agent = SpatialAnyAgent(envs, max_legal_actions=64, legal_action_feature_dim=164).double().eval()
            self.assertTrue(agent.any_size and agent.legal_int_columns)
            with torch.no_grad():
                for name, p in agent.named_parameters():
                    if any(t in name for t in ("gpb", "u_up", "head.0", "stem")):
                        p.copy_(torch.randn_like(p) * 0.1)
            src = C.observation_layout(11, 11)
            rng = np.random.default_rng(1)
            vec = rng.standard_normal(src.expected_obs_dim)
            K, n_types = 40, agent.action_type_embedding.num_embeddings
            feats = torch.as_tensor(rng.random((1, K, 161)))
            types = torch.as_tensor(rng.integers(0, n_types, (1, K)))
            src_t = torch.as_tensor(rng.integers(-1, 121, (1, K)))
            tgt_t = torch.as_tensor(rng.integers(-1, 121, (1, K)))
            full = torch.cat([feats, torch.stack([types, src_t, tgt_t], -1).double()], -1)
            ids = torch.zeros(1, K, dtype=torch.long)
            valid = torch.ones(1, K, dtype=torch.bool)
            outs = []
            for pad in (11, 14, 16, 30):
                dst = C.observation_layout(pad, pad, any_size=True)
                sc = AS.any_size_scalars(11, 11, 2, 1, 4)
                x = torch.as_tensor(AS.pad_observation(vec.astype(np.float32), src, dst, sc)).double()[None]
                d = agent.get_action_distribution(x, legal_global_ids=ids, legal_action_valid_mask=valid,
                                                  legal_action_features=full)
                outs.append((d.logits, agent.get_value(x)))
            for lg, v in outs[1:]:
                torch.testing.assert_close(lg, outs[0][0], rtol=0, atol=1e-9)
                torch.testing.assert_close(v, outs[0][1], rtol=0, atol=1e-9)


class ReviewRegressionTest(unittest.TestCase):
    """CHANGELOG 184 review fixes."""

    def _env(self):
        return {"POLYVISION_RULES": "polytopia_2_15", **COMBAT, "POLYVISION_UNIT_STATUS": "1",
                "POLYVISION_POLYBOTS_EXTRA": "1", "POLYVISION_ANY_SIZE": "1"}

    def test_privileged_critic_diagnostics_on_any_size(self):
        # ppo_update calls diagnostics() after every update; it used to view the padded planes as 11x11 and crash
        from pol_env.Tribes.py import environment_contract as C
        from py_rl.cleanrl.cleanrl.privileged_critic import PrivilegedCritic
        with _clean_env(self._env()):
            lay = C.observation_layout(14, 14, any_size=True)
            torch.manual_seed(0)
            critic = PrivilegedCritic(lay.expected_obs_dim, value_norm=True, trunk="any")
            x = torch.randn(5, lay.expected_obs_dim)
            x[:, lay.board_mask_start:lay.board_mask_end] = 0.0
            x[:, lay.board_mask_start:lay.board_mask_end].view(5, 14, 14)[:, :11, :11] = 1.0
            diag = critic.diagnostics(x)
            self.assertTrue(all(np.isfinite(v) for v in diag.values()))
            self.assertEqual(tuple(critic(x).shape), (5, 1))

    def test_privileged_critic_mask_read_before_the_normaliser(self):
        from pol_env.Tribes.py import environment_contract as C
        from py_rl.cleanrl.cleanrl.privileged_critic import PrivilegedCritic
        with _clean_env(self._env()):
            lay = C.observation_layout(14, 14, any_size=True)
            torch.manual_seed(0)
            critic = PrivilegedCritic(lay.expected_obs_dim, value_norm=False, trunk="any", norm_obs=True).double()
            x = torch.randn(4, lay.expected_obs_dim, dtype=torch.float64)
            m = x[:, lay.board_mask_start:lay.board_mask_end].view(4, 14, 14)
            m.zero_()
            m[:, :11, :11] = 1.0
            critic.update_normalizer(x)
            seen = {}
            orig = critic.spatial_backbone.forward
            critic.spatial_backbone.forward = lambda t, mask=None, **kw: (seen.setdefault("m", mask), orig(t, mask=mask, **kw))[1]
            critic(x)
            torch.testing.assert_close(seen["m"], m.unsqueeze(1))

    def test_batched_spec_does_not_read_tribe_inputs_from_env(self):
        with _clean_env(COMBAT):
            from pol_env.Tribes.py.batched import spec
        spec.Spec._CACHE.pop(17, None)
        with _clean_env(dict(COMBAT, POLYVISION_TRIBE_INPUTS="1")):
            s17 = spec.Spec(17)
        try:
            self.assertEqual(s17.obs_dim_tribe(True), s17.obs_dim + spec.TRIBE_DIM)
            with _clean_env(COMBAT):
                from pol_env.Tribes.py import environment_contract as C
                self.assertEqual(s17.obs_dim, C.observation_layout(17, 17, "polytopia_2_15", False, True, True,
                                                                   tribe_inputs=False).expected_obs_dim)
        finally:
            spec.Spec._CACHE.pop(17, None)

    def test_ragged_norm_obs_is_per_channel_and_ppo_refuses_any_size(self):
        # netobs: --norm-obs under any-size is no longer refused; it selects the per-channel normaliser, which never
        # rescales the mask plane or the size scalars (tools/tests/test_netobs.py)
        from py_rl.cleanrl.cleanrl import ppo_ragged
        from py_rl.cleanrl.cleanrl.obs_normalization import observation_normalization_for
        with _clean_env(self._env()):
            args = ppo_ragged.build_args(["--network-arch", "spatial_resnet_any", "--actor-mode", "legal_features",
                                          "--norm-obs"])
            self.assertEqual(observation_normalization_for(args.norm_obs), "per_channel_masked_v1")
        src = open(os.path.join(os.path.dirname(__file__), "..", "..", "py_rl", "cleanrl", "cleanrl", "ppo.py")).read()
        self.assertIn("POLYVISION_ANY_SIZE=1 is supported by ppo_batched.py --scheduler ragged only", src)


# --- real games ------------------------------------------------------------------------------------------------------

def _real_env(extra=None):
    env = dict(COMBAT, POLYVISION_COMBAT_LEAGUE="0", POLYVISION_POLYBOTS_OPPONENT="rush", POLYVISION_MAX_TURNS="20",
               POLYVISION_PRIVILEGED_OBS="1", POLYVISION_TRIBE_INPUTS="1", POLYVISION_COMPACT_LEGAL_INFO="0",
               POLYVISION_MAX_LEGAL_ACTIONS="512", POLYVISION_ANY_SIZE="1", POLYVISION_LEGAL_CEILING="16384",
               POLYVISION_POLYBOTS_LEARNER_TRIBES="10,4,3,16", POLYVISION_POLYBOTS_OPPONENT_TRIBES="7,13,17,5",
               POLYVISION_POLYBOTS_MAP="1,2,4", POLYVISION_RULES="polytopia_2_15")
    env.update(extra or {})
    return env


REAL_OK = os.path.isfile(ECON11) and os.path.isfile(ECON11 + ".action_interface.json") and _have_engine()


@unittest.skipUnless(REAL_OK, "needs the econ11 checkpoint (for its interface) and engine_fast")
class RealSizesTest(unittest.TestCase):
    """One any-size env per size on one shared JVM wrapper: legal integer columns vs the catalog decode."""

    @classmethod
    def setUpClass(cls):
        from pol_env.Tribes.py import environment_contract as C
        from pol_env.Tribes.py import polybots_env as pe

        cls._env = _clean_env(_real_env({"POLYVISION_POLYBOTS_SIZES": ",".join(map(str, SIZES))}))
        cls._env.start()
        meta = C.read_checkpoint_metadata(ECON11)
        pe.use_checkpoint_interface(meta, source="--init-from checkpoint", growable=(C.TRIBE_INPUTS_ENV_VAR,))
        cls.base = pe.WrapperEncoder(pe.start_tribes_wrapper(max_turns=20))

    @classmethod
    def tearDownClass(cls):
        cls._env.stop()

    def test_each_size(self):
        from pol_env.Tribes.py import any_size as AS
        from pol_env.Tribes.py import environment_contract as C
        from pol_env.Tribes.py import polybots_env as pe

        metas = []
        for size in SIZES:
            cfg = AS.config_for_size(pe.PolybotsConfig.from_environ(), size)
            env = pe.PolybotsCombatEnv(encoder=self.base, config=cfg)
            enc = env.encoder
            self.assertEqual(env.config.max_decisions_per_turn, AS.decisions_per_turn(size))
            self.assertEqual(env.observation_space.shape, (enc.layout.expected_obs_dim,))
            self.assertEqual(enc.layout.width, 30)
            spec = enc.spec
            self.assertEqual(spec.width, size)
            rng = np.random.default_rng(size)
            obs, info = env.reset(seed=5000 + size, options={"map_seed": 5000 + size})
            checked = pairs = extra_zero = 0
            for step in range(60):
                lay = enc.layout
                self.assertEqual(obs.shape, (lay.expected_obs_dim,))
                self.assertEqual(obs[lay.board_mask_start:lay.board_mask_end].sum(), size * size)
                sc = obs[lay.any_size_scalar_start:]
                self.assertAlmostEqual(float(sc[0]) * 30, size, places=4)
                self.assertAlmostEqual(float(sc[3]) * 4, 2, places=6)
                self.assertEqual(float(sc[4:10].sum()), 1.0)
                ids = np.asarray(info["legal_global_ids_padded"]).reshape(-1)
                valid = np.asarray(info["legal_action_valid_mask"], bool).reshape(-1)
                feats = np.asarray(info["legal_action_features_padded"], np.float32)
                self.assertEqual(feats.shape[1], 164)
                ints = feats[:, -3:].astype(np.int64)
                for k in np.flatnonzero(valid):
                    gid = int(ids[k])
                    t, a, b = spec.decode(gid)
                    self.assertEqual(spec.encode(t, a, b), gid)
                    self.assertEqual(int(ints[k, 0]), t)
                    got = (int(ints[k, 1]), int(ints[k, 2]))
                    if spec.type_names[t] in C.COMBAT_EXTRA_ACTION_FAMILIES and got == (0, 0):
                        # the wrapper writes coordinates (0, 0, 0, 0) for the extra families: econ11's scorer read
                        # tile 0 there, and the columns reproduce its input exactly (DESIGN invariant 2)
                        extra_zero += 1
                    elif spec.pair[t]:
                        self.assertEqual(got, (a, b), spec.type_names[t])
                        pairs += 1
                    elif spec.has_tile[t]:
                        self.assertIn(a, got, spec.type_names[t])
                    else:
                        self.assertEqual((int(ints[k, 1]), int(ints[k, 2])), (-1, -1))
                    checked += 1
                self.assertTrue((ints[~valid] == [0, -1, -1]).all())
                obs, _r, te, tr, info = env.step(int(ids[int(rng.choice(np.flatnonzero(valid)))]))
                if te or tr:
                    break
            self.assertGreater(checked, 100)
            self.assertGreater(pairs, 10)
            metas.append(env.encoder.metadata(actor_mode="legal_features", max_legal_actions=512))
        # every size reports the same padded geometry and an any-size version: one checkpoint interface
        for m in metas[1:]:
            self.assertEqual(m, metas[0])
        self.assertTrue(C.any_size_of_version(metas[0]["phase1_environment_version"]))
        self.assertEqual(metas[0]["legal_action_feature_dim"], 164)


@unittest.skipUnless(REAL_OK, "needs the econ11 checkpoint and engine_fast")
class Econ11AnySizeWarmStartTest(unittest.TestCase):
    """econ11 warm-started into spatial_resnet_any on the any-size interface (sizes 11 + 14, P = 14)."""

    ARCH = "spatial_resnet_any+nseat_value+tribe_guess"

    @classmethod
    def setUpClass(cls):
        from pol_env.Tribes.py import any_size as AS
        from pol_env.Tribes.py import environment_contract as C
        from pol_env.Tribes.py import polybots_env as pe

        cls._env = _clean_env(_real_env({"POLYVISION_POLYBOTS_SIZES": "11,14"}))
        cls._env.start()
        cls.meta = C.read_checkpoint_metadata(ECON11)
        pe.use_checkpoint_interface(cls.meta, source="--init-from checkpoint", growable=(C.TRIBE_INPUTS_ENV_VAR,))
        base = pe.WrapperEncoder(pe.start_tribes_wrapper(max_turns=20))
        cls.rows, cls.envs = {11: [], 14: []}, {}
        for size in (11, 14):
            env = pe.PolybotsCombatEnv(encoder=base.copy(), config=AS.config_for_size(pe.PolybotsConfig.from_environ(),
                                                                                      size))
            cls.envs[size] = env
            rng = np.random.default_rng(size)
            for seed in (5001, 5002, 5003):
                obs, info = env.reset(seed=seed, options={"map_seed": seed})
                for step in range(240):
                    if step % 4 == 0:
                        cls.rows[size].append((obs.copy(), np.asarray(info[C.PRIVILEGED_OBS_INFO_KEY]).copy(),
                                               np.asarray(info["legal_global_ids_padded"]).astype(np.int64).copy(),
                                               np.asarray(info["legal_action_valid_mask"], bool).copy(),
                                               np.asarray(info["legal_action_features_padded"], np.float32).copy()))
                    ids, valid = info["legal_global_ids_padded"], np.flatnonzero(info["legal_action_valid_mask"])
                    obs, _r, te, tr, info = env.step(int(ids[int(rng.choice(valid))]))
                    if te or tr:
                        break
        enc = cls.envs[11].encoder
        cls.env_meta = dict(enc.metadata(actor_mode="legal_features", max_legal_actions=512), network_arch=cls.ARCH)
        cls.src_layout = C.observation_layout(11, 11, enc.wrapper.RULES_VERSION, False, True, True, tribe_inputs=True)
        cls.layout = enc.layout

    @classmethod
    def tearDownClass(cls):
        cls._env.stop()

    def unpad(self, x):
        """An any-size 11x11 row -> econ11's own observation (no padding, no tribe block, no size scalars)."""
        from pol_env.Tribes.py import any_size as AS
        v = AS.unpad_observation(x, self.src_layout, self.layout)
        a, b = self.src_layout.tribe_scalar_start, self.src_layout.tribe_scalar_end
        return np.concatenate([v[:a], v[b:]])

    def models(self):
        from py_rl.cleanrl.cleanrl.agent_factory import make_agent
        from py_rl.cleanrl.cleanrl.init_from import apply_init_from

        n = int(self.meta["action_space_n"])
        with patch.dict(os.environ, {"POLYVISION_TRIBE_INPUTS": "0", "POLYVISION_ANY_SIZE": "0"}):
            src = make_agent(SimpleNamespace(single_observation_space=None, single_action_space=SimpleNamespace(n=n)),
                             network_arch="spatial_resnet_composed", actor_mode="legal_features",
                             max_legal_actions=512, legal_action_feature_dim=161)
        src.load_state_dict(torch.load(ECON11, map_location="cpu", weights_only=True))
        env = self.envs[14]
        spaces = SimpleNamespace(single_observation_space=env.observation_space, single_action_space=env.action_space)
        torch.manual_seed(7)
        tgt = make_agent(spaces, network_arch=self.ARCH, actor_mode="legal_features", max_legal_actions=16384,
                         legal_action_feature_dim=164)
        report = apply_init_from(tgt, ECON11, target_meta=self.env_meta, network_arch=self.ARCH)
        return src.eval(), tgt.eval(), report

    def legal(self, rows):
        return dict(legal_global_ids=torch.as_tensor(np.stack([r[2] for r in rows])),
                    legal_action_valid_mask=torch.as_tensor(np.stack([r[3] for r in rows])),
                    legal_action_features=torch.as_tensor(np.stack([r[4] for r in rows])))

    def test_report(self):
        _, tgt, rep = self.models()
        self.assertEqual(tgt.board_size, 14)
        self.assertTrue(tgt.any_size)
        self.assertIn("spatial_backbone.stem.0.weight", rep["remapped"])
        self.assertIn("scalar_backbone.0.weight", rep["remapped"])
        self.assertEqual(rep["reset"], [])  # the critic is kept: inputs only
        self.assertGreater(len(self.rows[11]), 30)
        self.assertGreater(len(self.rows[14]), 30)

    def test_logits_and_value_equal_econ11_on_11x11_rows_padded_to_14(self):
        src, tgt, _ = self.models()
        rows = self.rows[11]
        x_old = torch.as_tensor(np.stack([self.unpad(r[0]) for r in rows]))
        x_new = torch.as_tensor(np.stack([r[0] for r in rows]))
        legal = self.legal(rows)
        old_legal = dict(legal, legal_action_features=legal["legal_action_features"][..., :161])
        with torch.no_grad():
            a = src.get_action_distribution(x_old, **old_legal).logits
            b = tgt.get_action_distribution(x_new, **legal).logits
            v = legal["legal_action_valid_mask"]
            torch.testing.assert_close(a[v], b[v], rtol=0, atol=1e-5)
            torch.testing.assert_close(src.get_value(x_old), tgt.get_value(x_new), rtol=0, atol=1e-5)
            # in a batch mixed with 14x14 rows, the 11x11 rows are unchanged
            mixed = rows[:8] + self.rows[14][:8]
            xm = torch.as_tensor(np.stack([r[0] for r in mixed]))
            lm = self.legal(mixed)
            bm = tgt.get_action_distribution(xm, **lm).logits[:8]
            vm = lm["legal_action_valid_mask"][:8]
            torch.testing.assert_close(bm[vm], b[:8][v[:8]], rtol=0, atol=1e-5)
            out = tgt.get_action_and_value(xm, **lm)
            self.assertTrue(torch.isfinite(out[2]).all() and torch.isfinite(out[4]).all())

    def test_privileged_critic_any_size(self):
        from py_rl.cleanrl.cleanrl.privileged_critic import (PrivilegedCritic, actor_pbx_ranges,
                                                             load_privileged_critic_for_init, merge_actor_pbx)
        if not os.path.isfile(ECON11 + ".privileged_critic.pt"):
            self.skipTest("econ11 has no privileged critic file")
        src_lay = self.src_layout
        old = PrivilegedCritic(int(src_lay.expected_obs_dim), value_norm=True)
        with patch.dict(os.environ, {"POLYVISION_ANY_SIZE": "0"}):
            self.assertTrue(load_privileged_critic_for_init(old, ECON11))
        new = PrivilegedCritic(int(self.layout.expected_obs_dim), value_norm=True, trunk="any")
        self.assertTrue(new.any_size)
        self.assertTrue(load_privileged_critic_for_init(new, ECON11))
        rows = self.rows[11]
        obs = np.stack([r[0] for r in rows])
        priv = np.stack([r[1] for r in rows])
        merged_new = merge_actor_pbx(priv, obs, actor_pbx_ranges(self.layout))
        from pol_env.Tribes.py import any_size as AS
        merged_old = np.stack([AS.unpad_observation(m, src_lay, self.layout) for m in merged_new])
        with torch.no_grad():
            torch.testing.assert_close(old(torch.as_tensor(merged_old)), new(torch.as_tensor(merged_new)),
                                       rtol=0, atol=1e-4)


def _policy_for(agent):
    def policy(obs, legal, keys):
        ids, valid, feats = legal
        with torch.no_grad():
            gid, sel, logp, _ent, value = agent.get_action_and_value(
                torch.as_tensor(obs), legal_global_ids=torch.as_tensor(ids).long(),
                legal_action_valid_mask=torch.as_tensor(valid), legal_action_features=torch.as_tensor(feats))
        return sel.numpy(), gid.numpy(), logp.numpy(), value.numpy().reshape(-1)
    return policy


@unittest.skipUnless(REAL_OK, "needs the econ11 checkpoint (for its interface) and engine_fast")
class RaggedMixedSizeRolloutTest(unittest.TestCase):
    """The ragged trainer's sharded scheduler on POLYVISION_POLYBOTS_SIZES=11,14 (one shard per size) with
    spatial_resnet_any as the policy: rows of both sizes in one store, their logprobs recomputed from the store."""

    def test_rollout(self):
        from pol_env.Tribes.py import environment_contract as C
        from pol_env.Tribes.py import polybots_env as pe

        with _clean_env(_real_env({"POLYVISION_POLYBOTS_SIZES": "11,14"})):
            meta = C.read_checkpoint_metadata(ECON11)
            pe.use_checkpoint_interface(meta, source="--init-from checkpoint", growable=(C.TRIBE_INPUTS_ENV_VAR,))
            from pol_env.Tribes.py.batched.scheduler import ShardedRaggedScheduler
            from py_rl.cleanrl.cleanrl.agent_factory import make_agent

            sched = ShardedRaggedScheduler(4, 2, {"privileged": True}, legal_trim=32, max_legal=16384, priv=True)
            try:
                self.assertEqual(sched.board_sizes, [11, 14])
                sched.reset(seed=5001)
                infos = sched.settle()
                spaces = SimpleNamespace(single_observation_space=sched.observation_space,
                                         single_action_space=sched.action_space)
                torch.manual_seed(1)
                agent = make_agent(spaces, network_arch="spatial_resnet_any+nseat_value", actor_mode="legal_features",
                                   max_legal_actions=16384, legal_action_feature_dim=164).eval()
                self.assertEqual(agent.board_size, 14)
                sizes_seen = {int(i["polybots_board_size"]) for i in infos}
                self.assertEqual(sizes_seen, {11, 14})
                batch = sched.collect(_policy_for(agent), 48)
            finally:
                sched.close()
            store = batch.store
            n = len(store)
            self.assertGreaterEqual(n, 48)
            lay = C.observation_layout(14, 14, any_size=True)
            self.assertEqual(store.obs.shape[1], lay.expected_obs_dim)
            masks = store.obs[:n, lay.board_mask_start:lay.board_mask_end].sum(axis=1)
            self.assertEqual(set(np.unique(masks).tolist()), {121.0, 196.0})
            self.assertTrue(np.isfinite(store.priv_obs[:n]).all())
            mb = store.minibatch(np.arange(n), "cpu", multiple=32, cap=16384)
            with torch.no_grad():
                _g, _s, logp, _e, value = agent.get_action_and_value(
                    mb["obs"], legal_global_ids=mb["legal_ids"].long(), legal_action_valid_mask=mb["legal_valid"],
                    legal_action_features=mb["legal_features"], selected_slot=mb["selected_slot"])
            torch.testing.assert_close(logp, mb["logprob"].float(), rtol=0, atol=1e-4)
            torch.testing.assert_close(value.view(-1), mb["value"].float(), rtol=0, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
