"""netobs: per-channel observation normalisation under any-size, and the factorised "+factored_scorer" head.

Synthetic tests only (no engine, no JVM, no checkpoint, CPU):

- ChannelObsNormalizer: statistics are per channel over real (mask = 1) tiles only, garbage on padding is never
  counted, the mask plane and the exempt scalars pass through bit for bit, padding stays exactly 0, the statistics
  are size-free (a board padded to 14, 16 or 30 normalises to the same values), state_dict round trip, a checkpoint
  with other exemptions is refused, and spatial_resnet_any wrapped in it gives the same logits at every padding.
- ppo_ragged: --norm-obs under POLYVISION_ANY_SIZE=1 is accepted and selects per_channel_masked_v1; without any-size
  it stays the per-index running_mean_std_v1.
- "+factored_scorer": exp(logits) sums to 1 over the legal slots, log p(a) = log p(src) + log p(a | src) checked by
  brute force, the memory-saving update path gives the exact log_prob(selected) and its exact gradient, autograd's
  saved-tensor bytes per extra legal action are a small constant (versus the full scorer's), factory and init_from.
- Flags off: the default scorer path is bit-identical to the pre-netobs loop, the state_dict has no new keys, and the
  per-index normaliser and the privileged critic's default are unchanged.
"""

import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

PHASE1_N = 63913
BASE_ENV = {"POLYVISION_RULES": "tribes_2020"}
COMBAT = {"POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots"}
ANY_ENV = {"POLYVISION_RULES": "polytopia_2_15", **COMBAT, "POLYVISION_UNIT_STATUS": "1",
           "POLYVISION_POLYBOTS_EXTRA": "1", "POLYVISION_ANY_SIZE": "1"}


def _clean_env(extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("POLYVISION_")}
    env.update(extra)
    return patch.dict(os.environ, env, clear=True)


def _any_agent(board_size=11, feat=47, n=PHASE1_N, **kw):
    from py_rl.cleanrl.cleanrl.spatial_any import SpatialAnyAgent
    envs = SimpleNamespace(single_observation_space=None, single_action_space=SimpleNamespace(n=n))
    return SpatialAnyAgent(envs, max_legal_actions=512, legal_action_feature_dim=feat + 3, legal_int_columns=True,
                           board_size=board_size, **kw)


def _legal(B, K, n_types, n_src_tiles=121, n_tiles=121, seed=1, feat=47, dtype=torch.float32, invalid_tail=True):
    from py_rl.cleanrl.cleanrl.spatial_any import append_legal_int_columns
    g = torch.Generator().manual_seed(seed)
    type_id = torch.randint(0, n_types, (B, K), generator=g)
    src = torch.randint(-1, n_src_tiles, (B, K), generator=g)
    tgt = torch.randint(-1, n_tiles, (B, K), generator=g)
    f = torch.rand(B, K, feat, generator=g).to(dtype)
    feats = append_legal_int_columns(f, type_id, src, tgt)
    valid = torch.ones(B, K, dtype=torch.bool)
    if invalid_tail:
        valid[0, K // 2:] = False
    return dict(legal_global_ids=torch.zeros(B, K, dtype=torch.long), legal_action_valid_mask=valid,
                legal_action_features=feats)


def _randomize(agent, seed=0, names=("gpb", "u_up", "opponent_encoder.proj", "head.0", "source_scorer.2",
                                      "action_scorer.2")):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in agent.named_parameters():
            if any(t in name for t in names):
                p.copy_(torch.randn(p.shape, generator=g, dtype=p.dtype) * 0.3)


# --- normalisation ----------------------------------------------------------------------------------------------------

class ChannelNormalizerTest(unittest.TestCase):
    C, S = 4, 6

    def _rows(self, sides, pad, seed=0, garbage=True):
        """Rows of C planes padded to pad x pad (mask plane last) + S scalars; boards of the given sides."""
        g = torch.Generator().manual_seed(seed)
        rows = []
        for side in sides:
            planes = torch.zeros(self.C, pad, pad, dtype=torch.float64)
            planes[:-1, :side, :side] = torch.randn(self.C - 1, side, side, generator=g, dtype=torch.float64) * 3 + 2
            if garbage:  # junk on the padding of the data planes: never counted, never output
                junk = torch.rand(self.C - 1, pad, pad, generator=g, dtype=torch.float64) * 100
                m = torch.zeros(pad, pad, dtype=torch.bool)
                m[:side, :side] = True
                planes[:-1] = torch.where(m, planes[:-1], junk)
            planes[-1, :side, :side] = 1.0
            rows.append(torch.cat([planes.flatten(), torch.randn(self.S, generator=g, dtype=torch.float64) * 5 + 1]))
        return torch.stack(rows)

    def _norm(self, **kw):
        from py_rl.cleanrl.cleanrl.obs_normalization import ChannelObsNormalizer
        return ChannelObsNormalizer(self.C, self.S, mask_channel=-1, raw_scalars=(1, 4), **kw).double()

    def test_statistics_over_real_tiles_only(self):
        n = self._norm(initial_count=0.0 + 1e-12)
        x = self._rows([11, 7, 14], 16)
        n.update(x)
        planes = x[:, : self.C * 256].view(3, self.C, 16, 16)
        m = planes[:, -1] > 0.5
        for c in range(self.C - 1):
            vals = planes[:, c][m]
            self.assertAlmostEqual(float(n.channel_mean[c]), float(vals.mean()), places=4)
            self.assertAlmostEqual(float(n.channel_var[c]), float(vals.var(unbiased=False)), places=3)
        sc = x[:, self.C * 256:]
        torch.testing.assert_close(n.scalar_mean.double(), sc.mean(0), rtol=0, atol=1e-5)
        self.assertAlmostEqual(float(n.channel_count), float(m.sum()), places=3)
        # merging in two halves == merging at once (Chan's parallel update)
        n2 = self._norm(initial_count=1e-12)
        n2.update(x[:1])
        n2.update(x[1:])
        torch.testing.assert_close(n2.channel_mean, n.channel_mean, rtol=0, atol=1e-5)
        torch.testing.assert_close(n2.channel_var, n.channel_var, rtol=0, atol=1e-4)

    def test_mask_and_exempt_scalars_raw_and_padding_zero(self):
        n = self._norm()
        x = self._rows([11, 9], 16)
        n.update(x)
        y = n(x)
        C, P = self.C, 16
        xp, yp = x[:, : C * P * P].view(2, C, P, P), y[:, : C * P * P].view(2, C, P, P)
        torch.testing.assert_close(yp[:, -1], xp[:, -1], rtol=0, atol=0)          # the mask plane: bit for bit
        pad = xp[:, -1:] < 0.5
        self.assertEqual(float(yp[:, :-1].masked_select(pad.expand(-1, C - 1, -1, -1)).abs().sum()), 0.0)
        xs, ys = x[:, C * P * P:], y[:, C * P * P:]
        torch.testing.assert_close(ys[:, [1, 4]], xs[:, [1, 4]], rtol=0, atol=0)  # exempt scalars: bit for bit
        self.assertGreater(float((ys[:, 0] - xs[:, 0]).abs().max()), 1e-3)        # the others are normalised

    def test_size_free(self):
        """Statistics merged at pad 14 normalise a board identically when it is padded to 16 or 30."""
        n = self._norm()
        n.update(self._rows([11, 14], 14, seed=3))
        base = self._rows([11], 11, seed=4, garbage=False)
        C = self.C
        outs = []
        for pad in (11, 16, 30):
            planes = torch.zeros(1, C, pad, pad, dtype=torch.float64)
            planes[:, :, :11, :11] = base[:, : C * 121].view(1, C, 11, 11)
            x = torch.cat([planes.flatten(1), base[:, C * 121:]], dim=1)
            y = n(x)
            outs.append((y[:, : C * pad * pad].view(1, C, pad, pad)[:, :, :11, :11], y[:, C * pad * pad:]))
        for p, s in outs[1:]:
            torch.testing.assert_close(p, outs[0][0], rtol=0, atol=0)
            torch.testing.assert_close(s, outs[0][1], rtol=0, atol=0)

    def test_state_dict_round_trip_and_exemption_check(self):
        from py_rl.cleanrl.cleanrl.obs_normalization import ChannelObsNormalizer
        n = self._norm()
        n.update(self._rows([11, 13], 14))
        m = self._norm()
        m.load_state_dict(n.state_dict())
        for k, v in n.state_dict().items():
            torch.testing.assert_close(m.state_dict()[k], v, rtol=0, atol=0)
        other = ChannelObsNormalizer(self.C, self.S, mask_channel=-1, raw_scalars=(1,)).double()
        with self.assertRaisesRegex(RuntimeError, "exemptions differ"):
            other.load_state_dict(n.state_dict())

    def test_sidecar_values(self):
        from py_rl.cleanrl.cleanrl.obs_normalization import (CHANNEL_OBS_NORMALIZATION_VERSION,
                                                             OBS_NORMALIZATION_VERSION,
                                                             observation_normalization_for,
                                                             observation_normalization_from_metadata)
        self.assertEqual(observation_normalization_from_metadata(
            {"observation_normalization": CHANNEL_OBS_NORMALIZATION_VERSION}), CHANNEL_OBS_NORMALIZATION_VERSION)
        with self.assertRaises(ValueError):
            observation_normalization_from_metadata({"observation_normalization": "per_channel_masked_v9"})
        with _clean_env(BASE_ENV):
            self.assertIsNone(observation_normalization_for(False))
            self.assertEqual(observation_normalization_for(True), OBS_NORMALIZATION_VERSION)
        with _clean_env(ANY_ENV):
            self.assertIsNone(observation_normalization_for(False))
            self.assertEqual(observation_normalization_for(True), CHANNEL_OBS_NORMALIZATION_VERSION)


class AnySizeNormalizedAgentTest(unittest.TestCase):
    def _agent(self, pad, arch="spatial_resnet_any"):
        from pol_env.Tribes.py import environment_contract as EC
        from py_rl.cleanrl.cleanrl.agent_factory import make_agent
        from py_rl.cleanrl.cleanrl.obs_normalization import CHANNEL_OBS_NORMALIZATION_VERSION
        lay = EC.observation_layout(pad, pad, any_size=True)
        envs = SimpleNamespace(single_observation_space=SimpleNamespace(shape=(lay.expected_obs_dim,)),
                               single_action_space=SimpleNamespace(n=1000))
        return make_agent(envs, network_arch=arch, actor_mode="legal_features", max_legal_actions=64,
                          legal_action_feature_dim=164,
                          observation_normalization=CHANNEL_OBS_NORMALIZATION_VERSION).double().eval(), lay

    def test_spec_and_size_free_logits(self):
        from pol_env.Tribes.py import any_size as AS
        from pol_env.Tribes.py import environment_contract as EC
        from py_rl.cleanrl.cleanrl.obs_normalization import ChannelObsNormalizer
        with _clean_env(ANY_ENV):
            torch.manual_seed(0)
            ag14, lay14 = self._agent(14)
            self.assertIsInstance(ag14.obs_normalizer, ChannelObsNormalizer)
            spec = ag14.policy.obs_norm_spec()
            s0 = lay14.legacy_scalar_start
            self.assertEqual(spec["mask_channel"], lay14.spatial_channels - 1)
            for j in range(EC.ANY_SIZE_N_SEATS_OFFSET + 1):  # W/30, H/30, area/900, n_seats/4
                self.assertIn(lay14.any_size_scalar_start - s0 + j, spec["raw_scalars"])
            self.assertEqual(len(spec["raw_scalars"]), EC.ANY_SIZE_N_SEATS_OFFSET + 1)  # no N-player slots here
            _randomize(ag14.policy, names=("gpb", "u_up", "head.0", "stem"))
            src = EC.observation_layout(11, 11)
            rng = np.random.default_rng(1)
            rows = []
            for i in range(6):  # 11x11 and 14x14 boards for the statistics
                side = 11 if i % 2 else 14
                vec = rng.standard_normal(EC.observation_layout(side, side).expected_obs_dim).astype(np.float32) * 2 + 1
                rows.append(AS.pad_observation(vec, EC.observation_layout(side, side), lay14,
                                               AS.any_size_scalars(side, side, 2, 1, 4)))
            ag14.obs_normalizer.update(torch.as_tensor(np.stack(rows)).double())
            self.assertGreater(float((ag14.obs_normalizer.channel_var - 1).abs().max()), 1e-2)
            state = ag14.state_dict()
            vec = rng.standard_normal(src.expected_obs_dim).astype(np.float32)
            K, n_types = 30, ag14.policy.action_type_embedding.num_embeddings
            g = torch.Generator().manual_seed(2)
            feats = torch.cat([torch.rand(1, K, 161, generator=g, dtype=torch.float64),
                               torch.stack([torch.randint(0, n_types, (1, K), generator=g),
                                            torch.randint(-1, 121, (1, K), generator=g),
                                            torch.randint(-1, 121, (1, K), generator=g)], -1).double()], -1)
            legal = dict(legal_global_ids=torch.zeros(1, K, dtype=torch.long),
                         legal_action_valid_mask=torch.ones(1, K, dtype=torch.bool), legal_action_features=feats)
            outs = []
            for pad in (11, 14, 16, 30):
                ag, lay = self._agent(pad)
                ag.load_state_dict(state)  # the statistics are size-free: one state_dict for every padding
                x = torch.as_tensor(AS.pad_observation(vec, src, lay, AS.any_size_scalars(11, 11, 2, 1, 4))).double()[None]
                with torch.no_grad():
                    outs.append((ag.get_action_distribution(x, **legal).logits, ag.get_value(x)))
            for lg, v in outs[1:]:
                torch.testing.assert_close(lg, outs[0][0], rtol=0, atol=1e-9)
                torch.testing.assert_close(v, outs[0][1], rtol=0, atol=1e-9)

    def test_plain_checkpoint_refused_by_normalised_agent(self):
        from py_rl.cleanrl.cleanrl.agent_factory import make_agent
        with _clean_env(ANY_ENV):
            ag, lay = self._agent(14)
            envs = SimpleNamespace(single_observation_space=SimpleNamespace(shape=(lay.expected_obs_dim,)),
                                   single_action_space=SimpleNamespace(n=1000))
            plain = make_agent(envs, network_arch="spatial_resnet_any", actor_mode="legal_features",
                               max_legal_actions=64, legal_action_feature_dim=164)
            with self.assertRaises(RuntimeError):
                ag.load_state_dict(plain.state_dict())
            with self.assertRaises(RuntimeError):
                plain.load_state_dict(ag.state_dict())

    def test_privileged_critic_channel_normaliser(self):
        from pol_env.Tribes.py import environment_contract as EC
        from py_rl.cleanrl.cleanrl.obs_normalization import ChannelObsNormalizer, RunningObsNormalizer
        from py_rl.cleanrl.cleanrl.privileged_critic import PrivilegedCritic, reinitialize_critic
        with _clean_env(ANY_ENV):
            lay = EC.observation_layout(14, 14, any_size=True)
            plain = PrivilegedCritic(lay.expected_obs_dim, norm_obs=True, value_norm=False, trunk="any")
            self.assertIsInstance(plain.obs_normalizer, RunningObsNormalizer)  # the default is unchanged
            c = PrivilegedCritic(lay.expected_obs_dim, norm_obs=True, value_norm=False, trunk="any",
                                 obs_norm="channel")
            self.assertIsInstance(c.obs_normalizer, ChannelObsNormalizer)
            x = torch.randn(4, lay.expected_obs_dim)
            m = x[:, lay.board_mask_start:lay.board_mask_end].view(4, 14, 14)
            m.zero_()
            m[:, :11, :11] = 1.0
            c.update_normalizer(x)
            self.assertEqual(tuple(c(x).shape), (4, 1))
            reinitialize_critic(c, seed=1)  # rebuilds itself from extra_init_kwargs (keeps obs_norm)
            self.assertIsInstance(c.obs_normalizer, ChannelObsNormalizer)


class RaggedArgsTest(unittest.TestCase):
    def test_norm_obs_accepted_under_any_size(self):
        from py_rl.cleanrl.cleanrl import ppo_ragged
        with _clean_env(ANY_ENV):
            args = ppo_ragged.build_args(["--network-arch", "spatial_resnet_any", "--actor-mode", "legal_features",
                                          "--norm-obs"])
            self.assertTrue(args.norm_obs)
            meta = {}
            from py_rl.cleanrl.cleanrl.obs_normalization import observation_normalization_for
            meta["observation_normalization"] = observation_normalization_for(args.norm_obs)
            self.assertEqual(meta["observation_normalization"], "per_channel_masked_v1")


# --- factored scorer --------------------------------------------------------------------------------------------------

class FactoredScorerTest(unittest.TestCase):
    def setUp(self):
        self._env = _clean_env(BASE_ENV)
        self._env.start()
        torch.manual_seed(0)

    def tearDown(self):
        self._env.stop()

    def _setup(self, B=3, K=300, board=11, n_src=40, dtype=torch.float64, seed=1):
        ag = _any_agent(board, factored_scorer=True).to(dtype)
        _randomize(ag)
        legal = _legal(B, K, ag.action_type_embedding.num_embeddings, n_src_tiles=n_src, n_tiles=board * board,
                       seed=seed, dtype=dtype)
        x = torch.rand(B, ag.spatial_dim + ag.scalar_dim, dtype=dtype)
        return ag, x, legal

    def test_proper_distribution_over_the_legal_slots(self):
        ag, x, legal = self._setup()
        with torch.no_grad():
            d = ag.get_action_distribution(x, **legal)
        valid = legal["legal_action_valid_mask"]
        p = torch.softmax(d.logits.double(), -1)
        torch.testing.assert_close(p.sum(-1), torch.ones(3, dtype=torch.float64), rtol=0, atol=1e-6)
        self.assertLess(float(p[~valid].sum()), 1e-12)
        # the logits are already normalised: logsumexp over the legal slots is 0
        lse = torch.logsumexp(d.logits.double().masked_fill(~valid, float("-inf")), -1)
        torch.testing.assert_close(lse, torch.zeros(3, dtype=torch.float64), rtol=0, atol=1e-5)

    def test_log_p_is_log_p_source_plus_log_p_action_given_source(self):
        ag, x, legal = self._setup(B=2, K=120, n_src=12)
        valid = legal["legal_action_valid_mask"]
        with torch.no_grad():
            d = ag.get_action_distribution(x, **legal)
            h, _, grid = ag.encode_state(x, return_grid=True)
            feats, t, s, g = ag.legal_columns(legal["legal_global_ids"], legal["legal_action_features"])
            flat = grid.flatten(2).transpose(1, 2)
            scores = ag._slot_scores(h, flat, t, feats, s, g, 10 ** 6)
            lp_src, _, _ = ag._source_log_probs(h, flat, t, s, valid, 11)
        for b in range(2):
            keys = [int(k) if int(k) >= 0 else -1 for k in s[b]]
            groups = sorted({keys[k] for k in range(120) if valid[b, k]})
            # p(src) is a distribution over this row's groups
            total = sum(float(lp_src[b, [k for k in range(120) if valid[b, k] and keys[k] == grp][0]].exp())
                        for grp in groups)
            self.assertAlmostEqual(total, 1.0, places=9)
            for k in range(120):
                if not valid[b, k]:
                    continue
                members = [j for j in range(120) if valid[b, j] and keys[j] == keys[k]]
                cond = float(scores[b, k] - torch.logsumexp(scores[b, members], 0))
                self.assertAlmostEqual(float(d.logits[b, k]), float(lp_src[b, k]) + cond, places=5)

    def test_update_path_exact_log_prob_and_gradient(self):
        ag, x, legal = self._setup(B=4, K=250, n_src=30)
        with torch.no_grad():
            d = ag.get_action_distribution(x, **legal)
            sel = d.sample()
            ref = d.log_prob(sel)
        grads = {}
        for exact in (False, True):
            ag.zero_grad()
            ag.factored_exact_grad = exact
            _, _, lp, ent, _ = ag.get_action_and_value(x, selected_slot=sel, **legal)
            torch.testing.assert_close(lp.double(), ref.double(), rtol=0, atol=1e-6)
            lp.sum().backward()
            grads[exact] = {n: p.grad.clone() for n, p in ag.named_parameters() if p.grad is not None}
            torch.testing.assert_close(ent.double(), d.entropy().double(), rtol=0, atol=1e-6)
        self.assertEqual(set(grads[False]), set(grads[True]))
        for n in grads[True]:
            # float32 noise only: the Categorical runs on float32 logits (as every head here)
            torch.testing.assert_close(grads[False][n], grads[True][n], rtol=1e-5, atol=1e-5, msg=n)
        self.assertGreater(float(grads[False]["source_scorer.0.weight"].abs().sum()), 0.0)
        self.assertGreater(float(grads[False]["action_scorer.0.weight"].abs().sum()), 0.0)

    def test_whole_distribution_losses_get_exact_gradients(self):
        """The anchor KL / kickstart CE differentiate every slot's log p (return_distribution=True): their gradient
        must equal the exact path's, not the selected-group shortcut's (which drops other groups' within-group terms)."""
        ag, x, legal = self._setup(B=3, K=200, n_src=25)
        valid = legal["legal_action_valid_mask"]
        with torch.no_grad():
            d = ag.get_action_distribution(x, **legal)
            sel = d.sample()
            target = torch.softmax(torch.randn(d.logits.shape, generator=torch.Generator().manual_seed(7),
                                               dtype=torch.float64).masked_fill(~valid, float("-inf")), -1)
        grads = {}
        for exact in (False, True):
            ag.zero_grad()
            ag.factored_exact_grad = exact
            *_, dist = ag.get_action_and_value(x, selected_slot=sel, return_distribution=True, **legal)
            logp = torch.log_softmax(dist.logits.double(), -1)
            (-(target * torch.where(valid, logp, torch.zeros_like(logp))).sum()).backward()  # CE to a soft target
            grads[exact] = {n: p.grad.clone() for n, p in ag.named_parameters() if p.grad is not None}
        ag.factored_exact_grad = False
        for n in grads[True]:
            torch.testing.assert_close(grads[False][n], grads[True][n], rtol=1e-5, atol=1e-6, msg=n)

    @staticmethod
    def _saved_bytes(ag, x, legal, sel):
        seen = {}

        def pack(t):  # real memory: each storage once (an expanded view costs its base, not its numel)
            st = t.untyped_storage()
            seen[st.data_ptr()] = max(seen.get(st.data_ptr(), 0), st.nbytes())
            return t

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            _, _, lp, ent, v = ag.get_action_and_value(x, selected_slot=sel, **legal)
        (lp.sum() + ent.sum()).backward()
        return sum(seen.values())

    def test_training_memory_does_not_grow_with_k(self):
        """Autograd's saved tensors: per (row, extra legal action) the factored head keeps a few scalars, the full
        scorer every slot's input and hidden activations. Sources are fixed (240 tiles), so groups stay small."""
        B, n_src, board = 2, 240, 30
        out = {}
        for fact in (False, True):
            ag = _any_agent(board, factored_scorer=fact).float()
            per_k = {}
            for K in (512, 4096):
                legal = _legal(B, K, ag.action_type_embedding.num_embeddings, n_src_tiles=n_src,
                               n_tiles=board * board, invalid_tail=False)
                x = torch.rand(B, ag.spatial_dim + ag.scalar_dim)
                with torch.no_grad():
                    sel = ag.get_action_distribution(x, **legal).sample()
                ag.zero_grad()
                per_k[K] = self._saved_bytes(ag, x, legal, sel)
            out[fact] = per_k
        slope = {f: (out[f][4096] - out[f][512]) / (B * (4096 - 512)) for f in out}
        self.assertGreater(slope[False], 400.0, slope)  # the full scorer: hundreds of bytes per slot
        self.assertLess(slope[True], 120.0, slope)       # factored: a handful of scalars per slot
        # the K-dependent part (the trunk's activations are the same constant for both heads)
        self.assertLess(out[True][4096] - out[True][512], 0.1 * (out[False][4096] - out[False][512]), out)

    def test_3000_legal_actions_backward(self):
        ag, x, legal = self._setup(B=2, K=3000, n_src=100, dtype=torch.float32)
        with torch.no_grad():
            sel = ag.get_action_distribution(x, **legal).sample()
        _, _, lp, ent, v = ag.get_action_and_value(x, selected_slot=sel, **legal)
        (lp.sum() - 0.01 * ent.sum() + v.sum()).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in ag.parameters() if p.grad is not None))

    def test_single_group_and_no_tile_only(self):
        """All slots tile-less: p(src) = 1 and the head is the plain within-group softmax."""
        ag, x, legal = self._setup(B=2, K=20)
        f = legal["legal_action_features"].clone()
        f[..., -2:] = -1  # src = tgt = -1
        legal["legal_action_features"] = f
        with torch.no_grad():
            d = ag.get_action_distribution(x, **legal)
            h, _, grid = ag.encode_state(x, return_grid=True)
            feats, t, s, g = ag.legal_columns(legal["legal_global_ids"], f)
            scores = ag._slot_scores(h, grid.flatten(2).transpose(1, 2), t, feats, s, g, 512)
        v = legal["legal_action_valid_mask"]
        ref = torch.log_softmax(scores.masked_fill(~v, float("-inf")), -1)
        torch.testing.assert_close(d.logits.double()[v], ref[v].double(), rtol=0, atol=1e-6)

    def test_factory_suffix_and_init_from(self):
        from py_rl.cleanrl.cleanrl.agent_factory import make_agent
        from py_rl.cleanrl.cleanrl.init_from import InitFromError, apply_init_from
        envs = SimpleNamespace(single_observation_space=None, single_action_space=SimpleNamespace(n=PHASE1_N))
        kw = dict(actor_mode="legal_features", legal_action_feature_dim=47, max_legal_actions=512)
        a = make_agent(envs, network_arch="spatial_resnet_any+factored_scorer+nseat_value", **kw)
        self.assertTrue(a.factored_scorer and a.nseat_value)
        self.assertFalse(make_agent(envs, network_arch="spatial_resnet_any", **kw).factored_scorer)
        with self.assertRaises(ValueError):
            make_agent(envs, network_arch="spatial_resnet_any+factored", **kw)
        with tempfile.TemporaryDirectory() as tmp:
            torch.manual_seed(1)
            src = make_agent(envs, network_arch="spatial_resnet_any+nseat_value", **kw)
            path = os.path.join(tmp, "src.cleanrl_model")
            torch.save(src.state_dict(), path)
            meta = {"network_arch": "spatial_resnet_any+nseat_value", "actor_mode": "legal_features",
                    "map_width": 11, "map_height": 11, "observation_dim": 6424, "action_space_n": PHASE1_N,
                    "legal_action_feature_dim": 47, "legal_action_feature_version": "v1",
                    "phase1_environment_version": "phase1_v1"}
            with open(path + ".action_interface.json", "w") as fh:
                json.dump(meta, fh)
            arch = "spatial_resnet_any+factored_scorer+nseat_value"
            dst = make_agent(envs, network_arch=arch, **kw)
            rep = apply_init_from(dst, path, target_meta=dict(meta, network_arch=arch), network_arch=arch)
            self.assertTrue(rep["kept_fresh"] and all(k.startswith("source_scorer.") for k in rep["kept_fresh"]),
                            rep["kept_fresh"])
            torch.testing.assert_close(dst.action_scorer[0].weight, src.action_scorer[0].weight, rtol=0, atol=0)
            # dropping the factored head is refused
            path2 = os.path.join(tmp, "f.cleanrl_model")
            torch.save(dst.state_dict(), path2)
            with open(path2 + ".action_interface.json", "w") as fh:
                json.dump(dict(meta, network_arch=arch), fh)
            plain = make_agent(envs, network_arch="spatial_resnet_any+nseat_value", **kw)
            with self.assertRaises(InitFromError):
                apply_init_from(plain, path2, target_meta=meta, network_arch="spatial_resnet_any+nseat_value")


# --- flags off: bit-identical ----------------------------------------------------------------------------------------

class FlagsOffTest(unittest.TestCase):
    def setUp(self):
        self._env = _clean_env(BASE_ENV)
        self._env.start()

    def tearDown(self):
        self._env.stop()

    def test_default_scorer_bit_identical_to_the_pre_netobs_loop(self):
        import torch.nn.functional as F  # noqa: F401
        from torch.distributions.categorical import Categorical
        torch.manual_seed(3)
        ag = _any_agent(11)
        _randomize(ag)
        self.assertFalse(ag.factored_scorer)
        self.assertFalse(any(k.startswith("source_scorer") for k in ag.state_dict()))
        B, K = 3, 700
        legal = _legal(B, K, ag.action_type_embedding.num_embeddings)
        x = torch.rand(B, ag.spatial_dim + ag.scalar_dim)
        with torch.no_grad():
            got = ag.get_action_distribution(x, **legal).logits
            # the loop as it stood at 6272e6de (spatial_any._distribution), inlined
            h, _, grid = ag.encode_state(x, return_grid=True)
            valid = legal["legal_action_valid_mask"].bool()
            features, type_id, src, tgt = ag.legal_columns(legal["legal_global_ids"],
                                                           legal["legal_action_features"].float())
            flat = grid.flatten(2).transpose(1, 2)
            parts = []
            for k0 in range(0, K, ag.scorer_chunk):
                sl = slice(k0, min(K, k0 + ag.scorer_chunk))
                kc = sl.stop - sl.start
                xx = torch.cat([h.unsqueeze(1).expand(-1, kc, -1), ag.action_type_embedding(type_id[:, sl]),
                                ag.action_feature_encoder(features[:, sl]), ag._gather(flat, src[:, sl]),
                                ag._gather(flat, tgt[:, sl])], dim=-1)
                parts.append(ag.action_scorer(xx).squeeze(-1))
            ref = Categorical(logits=torch.cat(parts, 1).float().masked_fill(~valid, -1e8)).logits
        self.assertTrue(torch.equal(got, ref))

    def test_per_index_normaliser_and_plain_agent_unchanged(self):
        from py_rl.cleanrl.cleanrl.agent_factory import make_agent
        from py_rl.cleanrl.cleanrl.obs_normalization import OBS_NORMALIZATION_VERSION, RunningObsNormalizer
        envs = SimpleNamespace(single_observation_space=SimpleNamespace(shape=(6424,)),
                               single_action_space=SimpleNamespace(n=PHASE1_N))
        kw = dict(actor_mode="legal_features", legal_action_feature_dim=47, max_legal_actions=512)
        torch.manual_seed(0)
        a = make_agent(envs, network_arch="spatial_resnet_any", **kw)
        torch.manual_seed(0)
        b = make_agent(envs, network_arch="spatial_resnet_any", observation_normalization=None, **kw)
        self.assertEqual(list(a.state_dict()), list(b.state_dict()))
        for k, v in a.state_dict().items():
            self.assertTrue(torch.equal(v, b.state_dict()[k]), k)
        n = make_agent(envs, network_arch="spatial_resnet_composed", observation_normalization=OBS_NORMALIZATION_VERSION,
                       **kw)
        self.assertIsInstance(n.obs_normalizer, RunningObsNormalizer)
        self.assertEqual(sorted(k for k in n.state_dict() if k.startswith("obs_normalizer.")),
                         ["obs_normalizer.clip", "obs_normalizer.count", "obs_normalizer.epsilon",
                          "obs_normalizer.mean", "obs_normalizer.var"])


# --- real games (engine_fast + the JVM wrapper + the econ11 interface; skipped otherwise) ---------------------------

ECON11 = os.environ.get(
    "ECON11_CHECKPOINT",
    "/Users/kevinlai/repos/polyAI-wt-f3/runs/play/lev_econ11_5002k/model_checkpoint_5002649.cleanrl_model")


def _have_real():
    try:
        import engine_fast  # noqa: F401
    except ImportError:
        return False
    out = os.path.join(os.path.dirname(__file__), "..", "..", "pol_env", "Tribes", "out")
    return os.path.isfile(ECON11) and os.path.isfile(ECON11 + ".action_interface.json") and os.path.isdir(out)


@unittest.skipUnless(_have_real(), "needs engine_fast, the built JVM wrapper and the econ11 checkpoint's interface")
class RealMixedSizeTest(unittest.TestCase):
    """A short ragged rollout on POLYVISION_POLYBOTS_SIZES=11,14 (dev seed 5001, diagnostic) with
    spatial_resnet_any+factored_scorer+nseat_value under the per-channel normaliser: the stored logprobs are
    recomputed exactly (no-grad and memory-saving update path), the statistics merge over real tiles only, and one
    backward pass is finite."""

    def test_rollout_update(self):
        from pol_env.Tribes.py import environment_contract as C
        from pol_env.Tribes.py import polybots_env as pe
        from py_rl.cleanrl.cleanrl.obs_normalization import CHANNEL_OBS_NORMALIZATION_VERSION
        env = dict(COMBAT, POLYVISION_COMBAT_LEAGUE="0", POLYVISION_POLYBOTS_OPPONENT="rush",
                   POLYVISION_MAX_TURNS="20", POLYVISION_PRIVILEGED_OBS="1", POLYVISION_TRIBE_INPUTS="1",
                   POLYVISION_COMPACT_LEGAL_INFO="0", POLYVISION_MAX_LEGAL_ACTIONS="512", POLYVISION_ANY_SIZE="1",
                   POLYVISION_LEGAL_CEILING="16384", POLYVISION_POLYBOTS_LEARNER_TRIBES="10,4,3,16",
                   POLYVISION_POLYBOTS_OPPONENT_TRIBES="7,13,17,5", POLYVISION_POLYBOTS_MAP="1,2,4",
                   POLYVISION_RULES="polytopia_2_15", POLYVISION_POLYBOTS_SIZES="11,14")
        with _clean_env(env):
            meta = C.read_checkpoint_metadata(ECON11)
            pe.use_checkpoint_interface(meta, source="--init-from checkpoint", growable=(C.TRIBE_INPUTS_ENV_VAR,))
            from pol_env.Tribes.py.batched.scheduler import ShardedRaggedScheduler
            from py_rl.cleanrl.cleanrl.agent_factory import make_agent

            sched = ShardedRaggedScheduler(4, 2, {"privileged": True}, legal_trim=32, max_legal=16384, priv=True)
            try:
                sched.reset(seed=5001)
                sched.settle()
                spaces = SimpleNamespace(single_observation_space=sched.observation_space,
                                         single_action_space=sched.action_space)
                torch.manual_seed(1)
                agent = make_agent(spaces, network_arch="spatial_resnet_any+factored_scorer+nseat_value",
                                   actor_mode="legal_features", max_legal_actions=16384, legal_action_feature_dim=164,
                                   observation_normalization=CHANNEL_OBS_NORMALIZATION_VERSION).eval()

                def policy(obs, legal, keys):
                    ids, valid, feats = legal
                    with torch.no_grad():
                        gid, sel, logp, _e, value = agent.get_action_and_value(
                            torch.as_tensor(obs), legal_global_ids=torch.as_tensor(ids).long(),
                            legal_action_valid_mask=torch.as_tensor(valid),
                            legal_action_features=torch.as_tensor(feats))
                    return sel.numpy(), gid.numpy(), logp.numpy(), value.numpy().reshape(-1)

                batch = sched.collect(policy, 48)
            finally:
                sched.close()
            store = batch.store
            n = len(store)
            lay = C.observation_layout(14, 14, any_size=True)
            mb = store.minibatch(np.arange(n), "cpu", multiple=32, cap=16384)
            legal = dict(legal_global_ids=mb["legal_ids"].long(), legal_action_valid_mask=mb["legal_valid"],
                         legal_action_features=mb["legal_features"])
            with torch.no_grad():
                lp0 = agent.get_action_and_value(mb["obs"], selected_slot=mb["selected_slot"], **legal)[2]
            torch.testing.assert_close(lp0, mb["logprob"].float(), rtol=0, atol=1e-4)
            _, _, lp, ent, v = agent.get_action_and_value(mb["obs"], selected_slot=mb["selected_slot"], **legal)
            torch.testing.assert_close(lp.detach(), lp0, rtol=0, atol=1e-5)
            (-(lp.mean()) - 0.01 * ent.mean() + v.pow(2).mean()).backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in agent.parameters() if p.grad is not None))
            norm = agent.obs_normalizer
            norm.update(mb["obs"])
            real = float(mb["obs"][:, lay.board_mask_start:lay.board_mask_end].sum())
            self.assertAlmostEqual(float(norm.channel_count), real, delta=1.0)  # real tiles only, both sizes
            y = norm(mb["obs"])
            torch.testing.assert_close(y[:, lay.board_mask_start:lay.board_mask_end],
                                       mb["obs"][:, lay.board_mask_start:lay.board_mask_end], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
