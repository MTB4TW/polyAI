"""network_arch spatial_resnet_any (CHANGELOG 183, docs/tribes-maps/DESIGN.md sections 1 and 7).

Synthetic tests (no checkpoint, no engine): masked-pool invariance across board padding 11/14/16/30, opponent-encoder
permutation invariance with 1/2/3 opponents, chunked == unchunked scoring, 3000 legal actions, the derived legal
columns against econ11's own scorer input, the +nseat_value baseline, init_from round trips (composed -> any -> any),
the privileged critic's any trunk grown from a saved ResNet critic, the second Adam group, the legal ceiling.

Real positions (needs the econ11 checkpoint, read only, and engine_fast; skipped otherwise): econ11 warm-started into
spatial_resnet_any+nseat_value+tribe_guess with the tribe inputs on gives econ11's logits and value to 1e-5, row by
row, in padded legal batches, and with the board padded to 16x16 (mask + the env-style integer legal columns), and
the any-trunk privileged critic grown from econ11's gives its V. Dev map seeds 5001-5006 (diagnostic only).
"""

import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

ECON11 = os.environ.get(
    "ECON11_CHECKPOINT",
    "/Users/kevinlai/repos/polyAI-wt-f3/runs/play/lev_econ11_5002k/model_checkpoint_5002649.cleanrl_model")
ATOL = 1e-5
PHASE1_N = 63913  # tribes_2020 Phase 1 catalog at 11x11
BASE_ENV = {"POLYVISION_RULES": "tribes_2020"}
COMBAT_TRIBE_ENV = {"POLYVISION_RULES": "tribes_2020", "POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1",
                    "POLYVISION_TRIBE_INPUTS": "1"}


def _clean_env(extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("POLYVISION_")}
    env.update(extra)
    return patch.dict(os.environ, env, clear=True)


def _randomize_new(agent, seed=0):
    """Give every zero-initialised new parameter random values, so masking and invariances are really exercised."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in agent.named_parameters():
            if any(t in name for t in ("gpb", "u_up", "opponent_encoder.proj", "tribe_guess", "head.0")):
                p.copy_(torch.randn(p.shape, generator=g) * 0.1)


def _any_agent(board_size=11, int_cols=True, feat=47, n=PHASE1_N, **kw):
    from py_rl.cleanrl.cleanrl.spatial_any import SpatialAnyAgent
    envs = SimpleNamespace(single_observation_space=None, single_action_space=SimpleNamespace(n=n))
    return SpatialAnyAgent(envs, max_legal_actions=512, legal_action_feature_dim=feat + (3 if int_cols else 0),
                           legal_int_columns=int_cols, board_size=board_size, **kw)


def _pad_obs(x, channels, side, pad_to):
    """Flat 11x11 observation rows -> the same rows with the planes zero-padded to pad_to x pad_to."""
    B = x.shape[0]
    planes = x[:, : channels * side * side].view(B, channels, side, side)
    big = torch.zeros(B, channels, pad_to, pad_to, dtype=x.dtype)
    big[:, :, :side, :side] = planes
    return torch.cat([big.flatten(1), x[:, channels * side * side:]], dim=1)


class SyntheticAnyTest(unittest.TestCase):
    def setUp(self):
        self._env = _clean_env(BASE_ENV)
        self._env.start()
        torch.manual_seed(0)

    def tearDown(self):
        self._env.stop()

    def _legal(self, B, K, n_types, side=11, seed=1, feat=47):
        g = torch.Generator().manual_seed(seed)
        type_id = torch.randint(0, n_types, (B, K), generator=g)
        src = torch.randint(-1, side * side, (B, K), generator=g)
        tgt = torch.randint(-1, side * side, (B, K), generator=g)
        f = torch.rand(B, K, feat, generator=g)
        from py_rl.cleanrl.cleanrl.spatial_any import append_legal_int_columns
        feats = append_legal_int_columns(f, type_id, src, tgt)
        valid = torch.ones(B, K, dtype=torch.bool)
        valid[0, K // 2:] = False
        ids = torch.zeros(B, K, dtype=torch.long)
        return dict(legal_global_ids=ids, legal_action_valid_mask=valid, legal_action_features=feats)

    def test_masked_pool_invariance_across_padding(self):
        """Exact in float64 (in float32 the convolutions sum in another order at another size: ~1e-6 relative)."""
        base = _any_agent(11, nseat_value=True).double()
        _randomize_new(base)
        state = base.state_dict()
        C, B = base.spatial_channels, 3
        x = torch.rand(B, base.spatial_dim + base.scalar_dim, dtype=torch.float64)
        legal = self._legal(B, 40, base.action_type_embedding.num_embeddings)
        legal["legal_action_features"] = legal["legal_action_features"].double()
        with torch.no_grad():
            ref_logits = base.get_action_distribution(x, **legal).logits
            ref_value = base.get_value(x)
            ref_emb = base.encode_state(x)[1]
            for pad in (11, 14, 16, 30):
                ag = _any_agent(pad, nseat_value=True).double()
                ag.load_state_dict(state)
                xp = _pad_obs(x, C, 11, pad)
                hw = torch.tensor([[11, 11]] * B)
                torch.testing.assert_close(ag.encode_state(xp, board_hw=hw)[1], ref_emb, rtol=0, atol=ATOL)
                torch.testing.assert_close(ag.get_value(xp, board_hw=hw), ref_value, rtol=0, atol=ATOL)
                v = legal["legal_action_valid_mask"]
                got = ag.get_action_distribution(xp, board_hw=hw, **legal).logits
                torch.testing.assert_close(got[v], ref_logits[v], rtol=0, atol=ATOL)

    def test_padding_with_garbage_outside_the_board_changes_nothing_but_the_mask_matters(self):
        ag = _any_agent(16)
        _randomize_new(ag)
        C, B = ag.spatial_channels, 2
        x = _pad_obs(torch.rand(B, 52 * 121 + ag.scalar_dim), C, 11, 16)
        hw = torch.tensor([[11, 11]] * B)
        planes = x[:, : ag.spatial_dim].view(B, C, 16, 16).clone()
        planes[:, :, 11:, :] = torch.rand_like(planes[:, :, 11:, :])  # junk on padding: the stem's input and every
        planes[:, :, :, 11:] = torch.rand_like(planes[:, :, :, 11:])  # conv output are masked
        noisy = torch.cat([planes.flatten(1), x[:, ag.spatial_dim:]], dim=1)
        with torch.no_grad():
            a = ag.encode_state(x, board_hw=hw)[1]
            b = ag.encode_state(noisy, board_hw=hw)[1]
            full = ag.encode_state(x)[1]  # no mask: a 16x16 board, a different position
        # junk on the padding never reaches the board (review fix: the stem's input is masked too) ...
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        # ... and the mask matters: without it the 16x16 grid is a different (bigger) board
        self.assertGreater(float((a - full).abs().max()), 1e-4)

    def test_opponent_encoder_permutation_invariant_for_1_2_3_opponents(self):
        from pol_env.Tribes.py import environment_contract as EC
        from py_rl.cleanrl.cleanrl.spatial_any import OpponentSetEncoder, opponent_present
        enc = OpponentSetEncoder(EC.OPPONENT_SLOT_DIM)
        torch.nn.init.normal_(enc.proj.weight)
        B = 5
        for n_opp in (1, 2, 3):
            o = torch.rand(B, EC.OPPONENT_SLOTS, EC.OPPONENT_SLOT_DIM)
            o[..., EC.OPP_SEAT_OFFSET:EC.OPP_SEAT_OFFSET + 3] = 0
            for k in range(n_opp):
                o[:, k, EC.OPP_SEAT_OFFSET + k] = 1
            present = opponent_present(o)
            self.assertEqual(int(present.sum(1)[0]), n_opp)
            out, _ = enc(o, present)
            for perm in ([2, 0, 1], [1, 2, 0], [0, 2, 1]):
                p = torch.tensor(perm)
                out_p, _ = enc(o[:, p], present[:, p])
                torch.testing.assert_close(out_p, out, rtol=0, atol=1e-6)
            junk = o.clone()
            junk[:, n_opp:, :EC.OPP_SEAT_OFFSET] = torch.rand_like(junk[:, n_opp:, :EC.OPP_SEAT_OFFSET])
            torch.testing.assert_close(enc(junk, opponent_present(junk))[0], out, rtol=0, atol=1e-6)

    def test_agent_runs_with_1_2_3_opponents_and_guesses_per_slot(self):
        from pol_env.Tribes.py import environment_contract as EC
        from py_rl.cleanrl.cleanrl.action_types import build_global_action_catalog
        with _clean_env(COMBAT_TRIBE_ENV):
            n = int(build_global_action_catalog(11, 11, True).total_size)
            ag = _any_agent(11, int_cols=False, n=n, opponent_tribe_guess=True)
        _randomize_new(ag)
        B = 4
        x = torch.rand(B, ag.spatial_dim + ag.scalar_dim)
        planes, scalars = ag.split_obs(x)
        emb = ag.spatial_backbone(planes)
        outs = []
        for n_opp in (1, 2, 3):
            o = torch.rand(B, EC.OPPONENT_SLOTS, EC.OPPONENT_SLOT_DIM)
            o[..., EC.OPP_SEAT_OFFSET:EC.OPP_SEAT_OFFSET + 3] = 0
            for k in range(n_opp):
                o[:, k, EC.OPP_SEAT_OFFSET + k] = 1
            from py_rl.cleanrl.cleanrl.spatial_any import opponent_present
            pres = opponent_present(o)
            e = ag.scalar_embedding(emb, scalars, o, pres)
            self.assertEqual(tuple(ag.last_tribe_guess_slot_logits.shape), (B, 3, 16))
            torch.testing.assert_close(ag.last_tribe_guess_logits, ag.last_tribe_guess_slot_logits[:, 0])
            outs.append(e)
            # swapping two present opponents swaps their guesses (the pooled summary is order-free)
            if n_opp >= 2:
                before = ag.last_tribe_guess_slot_logits.clone()
                p = torch.tensor([1, 0, 2])
                ag.scalar_embedding(emb, scalars, o[:, p], pres[:, p])
                torch.testing.assert_close(ag.last_tribe_guess_slot_logits, before[:, p], rtol=0, atol=1e-5)
        self.assertFalse(torch.allclose(outs[0], outs[2]))

    def test_chunked_scoring_equals_unchunked(self):
        ag = _any_agent(11)
        _randomize_new(ag)
        B, K = 3, 1100
        x = torch.rand(B, ag.spatial_dim + ag.scalar_dim)
        legal = self._legal(B, K, ag.action_type_embedding.num_embeddings)
        with torch.no_grad():
            h, _, grid = ag.encode_state(x, return_grid=True)
            args = (legal["legal_global_ids"], legal["legal_action_valid_mask"], legal["legal_action_features"])
            whole = ag._distribution(h, grid, *args, chunk=10 ** 6).logits
            for chunk in (7, 512, 1000):
                torch.testing.assert_close(ag._distribution(h, grid, *args, chunk=chunk).logits, whole,
                                           rtol=0, atol=1e-6)
        self.assertEqual(ag.scorer_chunk, 512)

    def test_3000_legal_actions_forward_and_backward(self):
        ag = _any_agent(11)
        B, K = 2, 3000
        x = torch.rand(B, ag.spatial_dim + ag.scalar_dim)
        legal = self._legal(B, K, ag.action_type_embedding.num_embeddings)
        _, _, logp, ent, value = ag.get_action_and_value(x, **legal)
        (logp.sum() + ent.sum() + value.sum()).backward()
        self.assertTrue(torch.isfinite(logp).all())
        self.assertIsNotNone(ag.action_scorer[0].weight.grad)

    def test_unknown_type_id_is_refused(self):
        ag = _any_agent(11)
        x = torch.rand(1, ag.spatial_dim + ag.scalar_dim)
        legal = self._legal(1, 8, ag.action_type_embedding.num_embeddings)
        legal["legal_action_features"][0, 0, 47] = 10 ** 4
        with self.assertRaises(ValueError):
            ag.get_action_distribution(x, **legal)

    def test_derived_columns_match_econ11_scorer_input(self):
        from py_rl.cleanrl.cleanrl.spatial_agent import SpatialResNetAgent
        from py_rl.cleanrl.cleanrl.spatial_any import derive_legal_columns
        old = SpatialResNetAgent(None, action_space_n=PHASE1_N, actor_mode="legal_features", composed_actions=True,
                                 legal_action_feature_dim=47)
        g = torch.Generator().manual_seed(3)
        ids = torch.randint(0, PHASE1_N, (4, 64), generator=g)
        feats = torch.rand(4, 64, 47, generator=g)
        feats[..., 43:47] = torch.randint(0, 11, (4, 64, 4), generator=g).float() / 10.0
        t, s, tg = derive_legal_columns(ids, feats, old.action_type_starts, old.action_type_has_tile)
        torch.testing.assert_close(t, old.action_types(ids))
        grid = torch.rand(4, 8, 11, 11)
        local = old.gather_local_features(grid, feats) * old.action_type_has_tile[t].unsqueeze(-1).float()
        from py_rl.cleanrl.cleanrl.spatial_any import SpatialAnyAgent
        flat = grid.flatten(2).transpose(1, 2)
        mine = torch.cat([SpatialAnyAgent._gather(flat, s), SpatialAnyAgent._gather(flat, tg)], dim=-1)
        torch.testing.assert_close(mine, local)
        self.assertTrue(((s == -1) == ~old.action_type_has_tile[t]).all())

    def test_nseat_value_used_only_above_two_seats(self):
        ag = _any_agent(11, nseat_value=True)
        torch.nn.init.normal_(ag.seat_value_head[2].weight)
        B = 6
        x = torch.rand(B, ag.spatial_dim + ag.scalar_dim)
        col = ag.scalar_dim - 1
        x[:, ag.spatial_dim + col] = torch.tensor([2, 2, 3, 4, 3, 2]) / 4.0
        with torch.no_grad():
            critic = ag.get_value(x)
            ag.n_seats_index = col
            v = ag.get_value(x)
            _, combined = ag.encode_state(x)
            logits = ag.seat_win_logits(combined, torch.tensor([2, 2, 3, 4, 3, 2]))
        two = torch.tensor([True, True, False, False, False, True])
        torch.testing.assert_close(v[two], critic[two])
        p = torch.softmax(logits, -1)
        torch.testing.assert_close(v[~two].view(-1), (2 * p[~two, 0] - 1))
        self.assertTrue(torch.isinf(logits[2, 3]) and not torch.isinf(logits[3, 3]))
        self.assertTrue(((v >= -1) & (v <= 1)).all())

    def test_factory_and_arch_suffixes(self):
        from py_rl.cleanrl.cleanrl.agent_factory import make_agent, split_network_arch
        from py_rl.cleanrl.cleanrl.spatial_any import SpatialAnyAgent, parse_any_arch
        envs = SimpleNamespace(single_observation_space=None, single_action_space=SimpleNamespace(n=PHASE1_N))
        ag = make_agent(envs, network_arch="spatial_resnet_any+nseat_value", actor_mode="legal_features",
                        legal_action_feature_dim=47)
        self.assertIsInstance(ag, SpatialAnyAgent)
        self.assertTrue(ag.nseat_value and not ag.legal_int_columns)
        self.assertNotIn("legacy_type_starts", ag.state_dict())
        self.assertFalse(any("action_type_starts" in k or "action_type_has_tile" in k for k in ag.state_dict()))
        self.assertEqual(split_network_arch("spatial_resnet_any+tribe_guess+nseat_value"),
                         ("spatial_resnet_any+nseat_value", True))
        self.assertEqual(split_network_arch("spatial_resnet_composed+tribe_guess"), ("spatial_resnet_composed", True))
        self.assertEqual(parse_any_arch("spatial_resnet_any+nseat_value+tribe_guess"), (True, True, True))
        with self.assertRaises(ValueError):
            make_agent(envs, network_arch="spatial_resnet_any+bogus", actor_mode="legal_features",
                       legal_action_feature_dim=47)
        with self.assertRaises(ValueError):
            make_agent(envs, network_arch="spatial_resnet_any", actor_mode="legal_only", legal_action_feature_dim=47)


class InitFromRoundTripTest(unittest.TestCase):
    """composed -> any (function preserved, buffers not copied) -> any (everything copied)."""

    def setUp(self):
        self._env = _clean_env(BASE_ENV)
        self._env.start()
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()
        self._env.stop()

    def _save(self, agent, arch, name):
        path = os.path.join(self.tmp.name, name + ".cleanrl_model")
        torch.save(agent.state_dict(), path)
        meta = {"network_arch": arch, "actor_mode": "legal_features", "map_width": 11, "map_height": 11,
                "observation_dim": 6424, "action_space_n": PHASE1_N, "legal_action_feature_dim": 47,
                "legal_action_feature_version": "v1", "phase1_environment_version": "phase1_v1"}
        with open(path + ".action_interface.json", "w") as f:
            json.dump(meta, f)
        return path, meta

    def test_round_trip(self):
        from py_rl.cleanrl.cleanrl.agent_factory import make_agent
        from py_rl.cleanrl.cleanrl.init_from import InitFromError, apply_init_from
        envs = SimpleNamespace(single_observation_space=None, single_action_space=SimpleNamespace(n=PHASE1_N))
        kw = dict(actor_mode="legal_features", legal_action_feature_dim=47, max_legal_actions=512)
        torch.manual_seed(1)
        src = make_agent(envs, network_arch="spatial_resnet_composed", **kw).eval()
        path, meta = self._save(src, "spatial_resnet_composed", "src")
        torch.manual_seed(2)
        mid = make_agent(envs, network_arch="spatial_resnet_any+nseat_value", **kw).eval()
        rep = apply_init_from(mid, path, target_meta=dict(meta, network_arch="spatial_resnet_any+nseat_value"),
                              network_arch="spatial_resnet_any+nseat_value")
        self.assertEqual(rep["extended"], ["spatial_backbone.head.0.weight"])
        self.assertIn("action_type_starts", rep["unused_source_keys"])
        self.assertIn("action_type_has_tile", rep["unused_source_keys"])
        self.assertTrue(all(any(t in k for t in ("gpb", "u_", "opponent_encoder", "seat_value_head"))
                            for k in rep["kept_fresh"]), rep["kept_fresh"])
        head = mid.spatial_backbone.head[0].weight
        self.assertEqual(float(head.detach()[:, 64:].abs().sum()), 0.0)
        g = torch.Generator().manual_seed(5)
        x = torch.rand(3, 6424, generator=g)
        ids = torch.randint(0, PHASE1_N, (3, 50), generator=g)
        valid = torch.ones(3, 50, dtype=torch.bool)
        f = torch.rand(3, 50, 47, generator=g)
        legal = dict(legal_global_ids=ids, legal_action_valid_mask=valid, legal_action_features=f)
        with torch.no_grad():
            torch.testing.assert_close(mid.get_action_distribution(x, **legal).logits,
                                       src.get_action_distribution(x, **legal).logits, rtol=0, atol=ATOL)
            torch.testing.assert_close(mid.get_value(x), src.get_value(x), rtol=0, atol=ATOL)
        # any -> any: every tensor copied as is
        _randomize_new(mid, seed=9)
        path2, meta2 = self._save(mid, "spatial_resnet_any+nseat_value", "mid")
        torch.manual_seed(3)
        dst = make_agent(envs, network_arch="spatial_resnet_any+nseat_value", **kw).eval()
        rep2 = apply_init_from(dst, path2, target_meta=meta2, network_arch="spatial_resnet_any+nseat_value")
        self.assertEqual(rep2["kept_fresh"], [])
        self.assertEqual(rep2["unused_source_keys"], [])
        for k, v in mid.state_dict().items():
            torch.testing.assert_close(dst.state_dict()[k], v, rtol=0, atol=0)
        # the +nseat_value head may be added, never dropped
        plain = make_agent(envs, network_arch="spatial_resnet_any", **kw)
        with self.assertRaises(InitFromError):
            apply_init_from(plain, path2, target_meta=dict(meta2, network_arch="spatial_resnet_any"),
                            network_arch="spatial_resnet_any")

    def test_privileged_critic_any_trunk_grown_from_resnet_critic(self):
        from py_rl.cleanrl.cleanrl.privileged_critic import (ANY_TRUNK, PrivilegedCritic,
                                                             load_privileged_critic_for_init, reinitialize_critic)
        torch.manual_seed(4)
        old = PrivilegedCritic(6424, value_norm=True)
        old.return_mean.fill_(3.0)
        old.return_stats_initialised.fill_(1.0)
        path, _ = self._save(torch.nn.Linear(1, 1), "spatial_resnet_composed", "crit")
        torch.save(old.state_dict(), path + ".privileged_critic.pt")
        new = PrivilegedCritic(6424, value_norm=True, trunk=ANY_TRUNK)
        self.assertTrue(load_privileged_critic_for_init(new, path))
        x = torch.rand(4, 6424)
        with torch.no_grad():
            torch.testing.assert_close(new(x), old(x), rtol=0, atol=ATOL)
        self.assertEqual(new.extra_init_kwargs()["trunk"], ANY_TRUNK)
        self.assertNotIn("trunk", old.extra_init_kwargs())
        reinitialize_critic(new, seed=1)
        self.assertEqual(new.trunk, ANY_TRUNK)


class ParamGroupTest(unittest.TestCase):
    def test_second_group_rate_window(self):
        from py_rl.cleanrl.cleanrl.param_groups import build_optimizer, set_learning_rate
        from py_rl.cleanrl.cleanrl.spatial_any import new_parameter_names
        net = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.Linear(3, 1))
        critic = torch.nn.Linear(2, 1)
        names = new_parameter_names(net, {"kept_fresh": ["1.weight", "1.bias", "not_a_param_buffer"]})
        self.assertEqual(names, ["1.weight", "1.bias"])
        opt = build_optimizer(net, critic, 1e-3, names, 3.0, 2)
        self.assertEqual(len(opt.param_groups), 2)
        old_ids = {id(p) for p in opt.param_groups[0]["params"]}
        self.assertEqual(old_ids, {id(net[0].weight), id(net[0].bias), id(critic.weight), id(critic.bias)})
        self.assertAlmostEqual(opt.param_groups[1]["lr"], 3e-3)
        for it, want in ((0, 3e-3), (1, 3e-3), (2, 1e-3), (10, 1e-3)):
            set_learning_rate(opt, 1e-3, it)
            self.assertAlmostEqual(opt.param_groups[0]["lr"], 1e-3)
            self.assertAlmostEqual(opt.param_groups[1]["lr"], want)
        set_learning_rate(opt, 5e-4, 0)  # an annealed schedule scales both
        self.assertAlmostEqual(opt.param_groups[1]["lr"], 1.5e-3)
        # a resume rebuilds the same groups and loads the saved state
        sd = opt.state_dict()
        opt2 = build_optimizer(net, critic, 1e-3, names, 3.0, 2)
        opt2.load_state_dict(sd)
        # one group: exactly param_groups[0]["lr"] = lr
        single = torch.optim.Adam(net.parameters(), lr=1e-3)
        set_learning_rate(single, 7e-4, 0)
        self.assertEqual(single.param_groups[0]["lr"], 7e-4)

    def test_ppo_batched_flags_opt_in(self):
        from py_rl.cleanrl.cleanrl.ppo_batched import prepare
        with patch.dict(os.environ, {"POLYVISION_ENGINE": "polybots", "POLYVISION_COMBAT_MODE": "1"}):
            try:
                _, opts = prepare(["--scheduler", "ragged", "--num-envs", "2"])
                _, opts2 = prepare(["--scheduler", "ragged", "--num-envs", "2", "--new-param-lr-updates", "50"])
            except SystemExit as e:  # pragma: no cover - environment without the batched pipeline
                self.skipTest(str(e))
        self.assertNotIn("new_param_lr_updates", opts)
        self.assertEqual((opts2["new_param_lr_mult"], opts2["new_param_lr_updates"]), (3.0, 50))


class LegalCeilingTest(unittest.TestCase):
    def test_env_widens_up_to_the_ceiling_only_when_set(self):
        from pol_env.Tribes.py import polybots_env as pe
        id_to_raw = {i: i for i in range(3000)}
        with _clean_env({}):
            with self.assertRaises(RuntimeError):
                pe.legal_slot_tensors(id_to_raw, 10 ** 6, 512)
            os.environ[pe.LEGAL_CEILING_ENV_VAR] = "16384"
            ids, valid = pe.legal_slot_tensors(id_to_raw, 10 ** 6, 512)
            self.assertEqual((len(ids), int(valid.sum())), (3000, 3000))
            ids, valid = pe.legal_slot_tensors({1: 1, 2: 2}, 10 ** 6, 512)
            self.assertEqual(len(ids), 512)  # the usual width is unchanged
            os.environ[pe.LEGAL_CEILING_ENV_VAR] = "2000"
            with self.assertRaises(RuntimeError) as cm:
                pe.legal_slot_tensors(id_to_raw, 10 ** 6, 512)
            self.assertIn("safety ceiling", str(cm.exception))

    def test_trainer_ceiling_only_for_spatial_resnet_any(self):
        from pol_env.Tribes.py import polybots_env as pe
        from py_rl.cleanrl.cleanrl.ppo_ragged import any_legal_ceiling, csr_legal_host
        with _clean_env({}):
            a = SimpleNamespace(network_arch="spatial_resnet_composed", max_legal_actions=512, trim_legal_padding=False)
            any_legal_ceiling(a, [])
            self.assertEqual((a.max_legal_actions, a.trim_legal_padding), (512, False))
            self.assertNotIn(pe.LEGAL_CEILING_ENV_VAR, os.environ)
            b = SimpleNamespace(network_arch="spatial_resnet_any+nseat_value", max_legal_actions=512,
                                trim_legal_padding=False)
            any_legal_ceiling(b, ["--max-legal-actions", "512"])
            self.assertEqual(b.max_legal_actions, 512)
            c = SimpleNamespace(network_arch="spatial_resnet_any", max_legal_actions=256, trim_legal_padding=False)
            any_legal_ceiling(c, [])
            self.assertEqual((c.max_legal_actions, c.env_max_legal_actions, c.trim_legal_padding), (16384, 512, True))
            self.assertEqual(os.environ[pe.LEGAL_CEILING_ENV_VAR], "16384")
        store = SimpleNamespace(legal_offsets=np.array([0, 3000, 3010]), legal_gid=np.zeros(3010, np.int32),
                                legal_feats=None, r=3010)
        host = csr_legal_host(store, np.array([0, 1]), 16384, features=False)
        self.assertEqual(host["counts"].tolist(), [3000, 10])
        with self.assertRaises(ValueError) as cm:
            csr_legal_host(store, np.array([1, 0]), 512, features=False)
        self.assertIn("batch row 1, store row 0", str(cm.exception))


class ReviewRegressionTest(unittest.TestCase):
    """Adversarial review of stage 2 (CHANGELOG 183 review fixes)."""

    def test_batched_wiring_packs_a_widened_slot(self):
        # the vec pipeline packed every slot into spec.MAX_LEGAL (512) rows: a position the legacy catalog widened up
        # to the safety ceiling crashed there (numpy broadcast error) instead of reaching the policy
        from pol_env.Tribes.py.batched import spec
        from pol_env.Tribes.py.batched.wiring import padded_slot_arrays
        for n in (0, 7, spec.MAX_LEGAL, 3000):
            gid = np.arange(n, dtype=np.int32) * 3
            feats = np.random.default_rng(n).random((n, spec.LEGAL_FEAT_DIM)).astype(np.float32)
            ids, valid, f = padded_slot_arrays(gid, feats)
            width = max(spec.MAX_LEGAL, n)
            self.assertEqual((ids.shape, valid.shape, f.shape), ((width,), (width,), (width, spec.LEGAL_FEAT_DIM)))
            self.assertEqual(int(valid.sum()), n)
            np.testing.assert_array_equal(ids[:n], gid)
            np.testing.assert_array_equal(f[:n], feats)
            self.assertFalse(f[n:].any() or ids[n:].any())

    def test_policy_trim_leaves_spatial_resnet_any_alone(self):
        # POLYVISION_POLICY_TRIM=1 took any composed legal_features policy and called SpatialResNetAgent-only methods
        # (action_types, action_type_has_tile): AttributeError on spatial_resnet_any
        from pol_env.Tribes.py.polybots_trim_policy import TrimDistribution, _parts
        with _clean_env(BASE_ENV):
            ag = _any_agent(11, int_cols=False, feat=47)
            self.assertIsNone(_parts(ag))
            self.assertFalse(TrimDistribution(ag, ag.get_action_distribution).ok)

    def test_new_param_window_counts_from_the_first_update(self):
        # ppo_ragged's iteration counter is 1-based; set_learning_rate takes a 0-based update index, so N updates at
        # the boosted rate need it - 1 (it was N - 1 updates)
        import inspect
        from py_rl.cleanrl.cleanrl import ppo_ragged
        src = inspect.getsource(ppo_ragged.main)
        calls = [line.strip() for line in src.splitlines() if "set_learning_rate(optimizer" in line]
        self.assertEqual(len(calls), 3, calls)
        for line in calls:
            self.assertTrue("lr_now, it - 1)" in line or "lr_now, it_k - 1)" in line, line)


def _have_engine():
    try:
        import engine_fast  # noqa: F401
    except ImportError:
        return False
    return True


ANY_ARCH_FULL = "spatial_resnet_any+nseat_value+tribe_guess"
SEEDS = range(5001, 5007)


@unittest.skipUnless(os.path.isfile(ECON11) and os.path.isfile(ECON11 + ".action_interface.json") and _have_engine(),
                     "needs the econ11 checkpoint and engine_fast")
class Econ11AnyWarmStartTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pol_env.Tribes.py import environment_contract as C
        from pol_env.Tribes.py import polybots_env as pe

        cls._environ = dict(os.environ)
        for k in [k for k in os.environ if k.startswith("POLYVISION_")]:
            os.environ.pop(k)
        os.environ.update({
            "POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots",
            "POLYVISION_COMBAT_LEAGUE": "0", "POLYVISION_POLYBOTS_OPPONENT": "rush", "POLYVISION_MAX_TURNS": "20",
            "POLYVISION_PRIVILEGED_OBS": "1", "POLYVISION_TRIBE_INPUTS": "1",
            "POLYVISION_POLYBOTS_LEARNER_TRIBES": "10,4,3,16", "POLYVISION_POLYBOTS_OPPONENT_TRIBES": "7,13,17,5",
            "POLYVISION_POLYBOTS_SWAP_PROB": "0.5", "POLYVISION_COMPACT_LEGAL_INFO": "0",
            "POLYVISION_MAX_LEGAL_ACTIONS": "512"})
        cls.meta = C.read_checkpoint_metadata(ECON11)
        pe.use_checkpoint_interface(cls.meta, source="--init-from checkpoint", growable=(C.TRIBE_INPUTS_ENV_VAR,))
        env = pe.PolybotsCombatEnv()
        cls.env_meta = dict(env.encoder.metadata(actor_mode="legal_features", max_legal_actions=512),
                            network_arch=ANY_ARCH_FULL)
        cls.rules = env.encoder.wrapper.RULES_VERSION
        cls.layout = C.observation_layout(11, 11, cls.rules, False, True, True, tribe_inputs=True)
        rows = []
        rng = np.random.default_rng(11)
        for seed in SEEDS:
            obs, info = env.reset(seed=seed, options={"map_seed": seed})
            for step in range(300):
                if step % 4 == 0:
                    rows.append((np.asarray(obs, np.float32).copy(),
                                 np.asarray(info[C.PRIVILEGED_OBS_INFO_KEY], np.float32).copy(),
                                 np.asarray(info["legal_global_ids_padded"]).reshape(-1).copy(),
                                 np.asarray(info["legal_action_valid_mask"], bool).reshape(-1).copy(),
                                 np.asarray(info["legal_action_features_padded"], np.float32).reshape(512, -1).copy()))
                ids = np.asarray(info["legal_global_ids_padded"]).reshape(-1)
                valid = np.flatnonzero(np.asarray(info["legal_action_valid_mask"], bool).reshape(-1))
                obs, _r, term, trunc, info = env.step(int(ids[int(rng.choice(valid))]))
                if term or trunc:
                    break
        env.close()
        cls.rows = rows

    @classmethod
    def tearDownClass(cls):
        os.environ.clear()
        os.environ.update(cls._environ)

    def strip(self, x):
        a, b = self.layout.tribe_scalar_start, self.layout.tribe_scalar_end
        return np.concatenate([x[..., :a], x[..., b:]], axis=-1)

    def models(self):
        from py_rl.cleanrl.cleanrl.agent_factory import make_agent
        from py_rl.cleanrl.cleanrl.init_from import apply_init_from

        n = int(self.meta["action_space_n"])
        envs = SimpleNamespace(single_observation_space=None, single_action_space=SimpleNamespace(n=n))
        with patch.dict(os.environ, {"POLYVISION_TRIBE_INPUTS": "0"}):
            src = make_agent(envs, network_arch="spatial_resnet_composed", actor_mode="legal_features",
                             max_legal_actions=512, legal_action_feature_dim=161)
        src.load_state_dict(torch.load(ECON11, map_location="cpu", weights_only=True))
        torch.manual_seed(321)
        tgt = make_agent(envs, network_arch=ANY_ARCH_FULL, actor_mode="legal_features", max_legal_actions=512,
                         legal_action_feature_dim=161)
        report = apply_init_from(tgt, ECON11, target_meta=self.env_meta, network_arch=ANY_ARCH_FULL)
        return src.eval(), tgt.eval(), report

    def batch(self, idx, width=None):
        obs = np.stack([self.rows[i][0] for i in idx])
        ids = np.stack([self.rows[i][2] for i in idx]).astype(np.int64)
        valid = np.stack([self.rows[i][3] for i in idx])
        feats = np.stack([self.rows[i][4] for i in idx])
        if width is not None:
            ids, valid, feats = ids[:, :width], valid[:, :width], feats[:, :width]
        legal = dict(legal_global_ids=torch.as_tensor(ids), legal_action_valid_mask=torch.as_tensor(valid),
                     legal_action_features=torch.as_tensor(feats))
        return torch.as_tensor(self.strip(obs)), torch.as_tensor(obs), legal

    def assert_same(self, src, tgt, idx, width=None):
        x_old, x_new, legal = self.batch(idx, width)
        with torch.no_grad():
            a = src.get_action_distribution(x_old, **legal).logits
            b = tgt.get_action_distribution(x_new, **legal).logits
            v = legal["legal_action_valid_mask"]
            torch.testing.assert_close(a[v], b[v], rtol=0, atol=ATOL)
            torch.testing.assert_close(src.get_value(x_old), tgt.get_value(x_new), rtol=0, atol=ATOL)

    def test_warm_start_report(self):
        _, tgt, report = self.models()
        self.assertEqual(report["extended"], ["spatial_backbone.head.0.weight"])
        self.assertIn("scalar_backbone.0.weight", report["remapped"])
        self.assertIn("action_type_starts", report["unused_source_keys"])
        self.assertGreater(len(self.rows), 60)
        self.assertGreater(sum(p.numel() for p in tgt.parameters()), 1_000_000)

    def test_logits_and_value_identical_row_by_row(self):
        src, tgt, _ = self.models()
        for i in range(len(self.rows)):
            self.assert_same(src, tgt, [i], width=max(1, int(self.rows[i][3].sum())))

    def test_logits_and_value_identical_in_padded_batches(self):
        src, tgt, _ = self.models()
        order = np.random.default_rng(0).permutation(len(self.rows))
        for chunk in np.array_split(order, max(1, len(order) // 16)):
            idx = chunk.tolist()
            width = min(512, ((int(max(self.rows[i][3].sum() for i in idx)) + 31) // 32) * 32)
            self.assert_same(src, tgt, idx, width=width)
            self.assert_same(src, tgt, idx, width=None)

    def test_logits_and_value_identical_with_the_board_padded_to_16(self):
        """The any-size form: planes padded to 16x16 with the board mask, the env's integer legal columns appended."""
        from py_rl.cleanrl.cleanrl.agent_factory import make_agent
        from py_rl.cleanrl.cleanrl.spatial_any import SpatialAnyAgent, append_legal_int_columns, derive_legal_columns

        src, tgt, _ = self.models()
        n = int(self.meta["action_space_n"])
        envs = SimpleNamespace(single_observation_space=None, single_action_space=SimpleNamespace(n=n))
        big = SpatialAnyAgent(envs, max_legal_actions=512, legal_action_feature_dim=164, legal_int_columns=True,
                              board_size=16, opponent_tribe_guess=True, nseat_value=True).eval()
        big.load_state_dict(tgt.state_dict())
        del make_agent
        idx = list(range(0, len(self.rows), 3))[:48]
        x_old, x_new, legal = self.batch(idx)
        t, s, g = derive_legal_columns(legal["legal_global_ids"], legal["legal_action_features"],
                                       tgt.legacy_type_starts, tgt.legacy_type_has_tile)
        feats = append_legal_int_columns(legal["legal_action_features"], t, s, g)
        xp = _pad_obs(x_new, tgt.spatial_channels, 11, 16)
        hw = torch.tensor([[11, 11]] * len(idx))
        with torch.no_grad():
            a = src.get_action_distribution(x_old, **legal).logits
            b = big.get_action_distribution(xp, legal_global_ids=legal["legal_global_ids"],
                                            legal_action_valid_mask=legal["legal_action_valid_mask"],
                                            legal_action_features=feats, board_hw=hw).logits
            v = legal["legal_action_valid_mask"]
            torch.testing.assert_close(a[v], b[v], rtol=0, atol=ATOL)
            torch.testing.assert_close(src.get_value(x_old), big.get_value(xp, board_hw=hw), rtol=0, atol=ATOL)

    def test_new_inputs_and_slots_read_through_zero_weights(self):
        _, tgt, _ = self.models()
        _, x_new, legal = self.batch(list(range(min(32, len(self.rows)))))
        a, b = self.layout.tribe_scalar_start, self.layout.tribe_scalar_end
        x2 = x_new.clone()
        x2[:, a:b] = torch.rand(x2.shape[0], b - a)
        with torch.no_grad():
            torch.testing.assert_close(tgt.get_action_distribution(x_new, **legal).logits,
                                       tgt.get_action_distribution(x2, **legal).logits, rtol=0, atol=ATOL)
            torch.testing.assert_close(tgt.get_value(x_new), tgt.get_value(x2), rtol=0, atol=ATOL)

    def test_privileged_critic_any_trunk_from_econ11(self):
        from py_rl.cleanrl.cleanrl.privileged_critic import (PrivilegedCritic, actor_pbx_ranges,
                                                             load_privileged_critic_for_init, merge_actor_pbx)
        if not os.path.isfile(ECON11 + ".privileged_critic.pt"):
            self.skipTest("econ11 has no privileged critic file")
        new_ranges = actor_pbx_ranges(self.layout)
        old = PrivilegedCritic(int(self.layout.expected_obs_dim), value_norm=True)
        self.assertTrue(load_privileged_critic_for_init(old, ECON11))
        new = PrivilegedCritic(int(self.layout.expected_obs_dim), value_norm=True, trunk="any")
        self.assertTrue(load_privileged_critic_for_init(new, ECON11))
        obs = np.stack([r[0] for r in self.rows])
        priv = np.stack([r[1] for r in self.rows])
        merged = torch.as_tensor(merge_actor_pbx(priv, obs, new_ranges))
        with torch.no_grad():
            torch.testing.assert_close(old.normalized(merged), new.normalized(merged), rtol=0, atol=ATOL)
            torch.testing.assert_close(old.values(merged), new.values(merged), rtol=3e-6, atol=ATOL)


if __name__ == "__main__":
    unittest.main()


class TypeTableTest(unittest.TestCase):
    def test_type_table_equals_bucketize_for_every_id(self):
        """CHANGELOG 194: derive_legal_columns' gather from the id -> type table equals the bucketize it replaces, for
        every id, negative ids and ids past the catalog included."""
        from py_rl.cleanrl.cleanrl.spatial_any import derive_legal_columns

        starts = torch.tensor([0, 1, 30, 31, 200, 977])
        has = torch.tensor([False, True, True, False, True, True])
        table = torch.bucketize(torch.arange(1000), starts, right=True) - 1
        ids = torch.arange(-5, 1010).view(1, -1)
        feats = torch.rand(1, ids.shape[1], 161)
        a = derive_legal_columns(ids, feats, starts, has)
        b = derive_legal_columns(ids, feats, starts, has, type_of_id=table)
        for x, y in zip(a, b):
            self.assertTrue(torch.equal(x, y))
