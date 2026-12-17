"""The forwards that re-implement SpatialResNetAgent.encode_state keep the opponent-tribe guess (CHANGELOG 182 review).

`batched/opponents/snapshot_exact.ExactForward.encode` (league snapshots on the batched path) and
`tools/arena_bot.SizedPolicy.logits` (the arena bot above 11x11) used to call `scalar_backbone` directly, so a
`+tribe_guess` checkpoint whose guess input had trained off zero lost the guess there: the exact forward then failed
its self-test (a silent fall back to batch 1) and SizedPolicy played a different policy. Both now call
`SpatialResNetAgent.scalar_embedding`. Synthetic 11x11 rows, no JVM.
"""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from pol_env.Tribes.py import environment_contract as C

K, F = 24, 47
ENV = {"POLYVISION_RULES": "polytopia_2_15", "POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1",
       "POLYVISION_ENGINE": "polybots", "POLYVISION_TRIBE_INPUTS": "1"}


class TribeGuessForwardsTest(unittest.TestCase):
    def setUp(self):
        p = patch.dict(os.environ, ENV)
        p.start()
        self.addCleanup(p.stop)
        from py_rl.cleanrl.cleanrl.action_types import build_global_action_catalog
        from py_rl.cleanrl.cleanrl.agent_factory import make_agent

        self.layout = C.observation_layout(11, 11, "polytopia_2_15", False, False, tribe_inputs=True)
        self.n = int(build_global_action_catalog(11, 11, True, "polytopia_2_15").total_size)
        envs = SimpleNamespace(single_observation_space=None, single_action_space=SimpleNamespace(n=self.n))
        torch.manual_seed(3)
        self.agent = make_agent(envs, network_arch="spatial_resnet_composed+tribe_guess", actor_mode="legal_features",
                                max_legal_actions=K, legal_action_feature_dim=F).eval()
        with torch.no_grad():  # a trained head: the guess now moves the policy
            self.agent.tribe_guess_head[2].weight.normal_(0, 1.0)
            self.agent.tribe_guess_input.weight.normal_(0, 1.0)

    def rows(self, b=6, seed=0):
        rng = np.random.default_rng(seed)
        D = int(self.layout.expected_obs_dim)
        obs = (rng.random((b, D)) < 0.1).astype(np.float32) * rng.standard_normal((b, D)).astype(np.float32)
        s, e = self.layout.tribe_scalar_start, self.layout.tribe_scalar_end
        obs[:, s:e] = (rng.random((b, e - s)) < 0.3).astype(np.float32)
        ids = np.sort(rng.choice(self.n, size=(b, K)), axis=1).astype(np.int64)
        valid = np.ones((b, K), bool)
        valid[:, K - 3:] = False
        feats = rng.random((b, K, F)).astype(np.float32)
        feats[..., 43:47] = rng.integers(0, 11, (b, K, 4)) / 10.0
        return obs, ids, valid, feats

    def test_guess_changes_the_policy(self):
        """Sanity: without the guess input (the old re-implementations) the logits differ."""
        obs, ids, valid, feats = self.rows()
        x = torch.as_tensor(obs)
        legal = dict(legal_global_ids=torch.as_tensor(ids), legal_action_valid_mask=torch.as_tensor(valid),
                     legal_action_features=torch.as_tensor(feats))
        with torch.no_grad():
            a = self.agent.get_action_distribution(x, **legal).logits
            w = self.agent.tribe_guess_input.weight.clone()
            self.agent.tribe_guess_input.weight.zero_()
            b = self.agent.get_action_distribution(x, **legal).logits
            self.agent.tribe_guess_input.weight.copy_(w)
        self.assertGreater(float((a - b)[torch.as_tensor(valid)].abs().max()), 1e-4)

    def test_snapshot_exact_forward_keeps_the_guess(self):
        """ExactForward.encode gives encode_state's h bitwise, row by row, guess included. (Its whole self-test is not
        asserted here: on this backend the scorer blocks are not bitwise for every weight scale, guess or not, and
        the self-test then falls back to batch 1, which is safe.)"""
        from pol_env.Tribes.py.batched.opponents.snapshot_exact import ExactForward
        from py_rl.cleanrl.cleanrl.spatial_agent import BOARD_HEIGHT, BOARD_WIDTH
        fwd = ExactForward(self.agent)
        obs, _, _, _ = self.rows(b=8, seed=1)
        x = torch.as_tensor(obs)
        ag = self.agent
        with torch.inference_mode():
            sp = x[:, :ag.spatial_dim].contiguous().view(-1, ag.spatial_channels, BOARD_HEIGHT, BOARD_WIDTH)
            fwd.conv_modes = fwd.choose_conv_modes(sp) or ["state_module"] * len(fwd.convs())
            h, grid = fwd.encode(x)
            for r in range(len(obs)):
                href, _, gref = ag.encode_state(x[r:r + 1], return_grid=True)
                self.assertTrue(torch.equal(grid[r:r + 1], gref), r)
                self.assertTrue(torch.equal(h[r:r + 1], href), (r, float((h[r:r + 1] - href).abs().max())))

    def test_sized_policy_keeps_the_guess_on_11x11(self):
        from tools import arena_bot as ab
        sized = ab.SizedPolicy(self.agent, 11, self.n, (), torch.device("cpu"))
        obs, ids, valid, feats = self.rows(seed=2)
        x = torch.as_tensor(obs)
        with torch.no_grad():
            own = self.agent.get_action_distribution(
                x, legal_global_ids=torch.as_tensor(ids), legal_action_valid_mask=torch.as_tensor(valid),
                legal_action_features=torch.as_tensor(feats)).logits
            out = sized.logits(x, torch.as_tensor(ids), torch.as_tensor(valid), torch.as_tensor(feats))
        v = torch.as_tensor(valid)
        own_n = torch.log_softmax(own.masked_fill(~v, -1e8), -1)[v]
        out_n = torch.log_softmax(out, -1)[v]
        torch.testing.assert_close(out_n, own_n, rtol=0, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
