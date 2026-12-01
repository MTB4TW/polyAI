"""--teacher checkpoint:PATH (py_rl/cleanrl/cleanrl/anchor_kl.py): KL to a frozen anchor policy."""

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class AnchorKLTest(unittest.TestCase):
    def setUp(self):
        os.environ.setdefault("POLYVISION_RULES", "polytopia_2_15")

    def _agent(self):
        import gymnasium as gym
        from py_rl.cleanrl.cleanrl.agent_factory import make_agent
        from py_rl.cleanrl.cleanrl.spatial_agent import observation_sizes

        ch, sc = observation_sizes()
        ad = SimpleNamespace(single_observation_space=gym.spaces.Box(-1, 1, (ch * 121 + sc,)),
                             single_action_space=gym.spaces.Discrete(93454))
        return make_agent(ad, network_arch="spatial_resnet_composed", actor_mode="legal_features",
                          max_legal_actions=512, legal_action_feature_dim=47), ch * 121 + sc

    def test_path_parsing(self):
        from py_rl.cleanrl.cleanrl.anchor_kl import anchor_path

        self.assertEqual(anchor_path("checkpoint:a/b.cleanrl_model"), "a/b.cleanrl_model")
        self.assertIsNone(anchor_path("lookahead_visible"))
        self.assertIsNone(anchor_path(None))
        with self.assertRaises(RuntimeError):
            anchor_path("checkpoint:")

    def test_zero_against_itself_positive_otherwise_and_only_policy_gets_gradients(self):
        import torch
        from py_rl.cleanrl.cleanrl.anchor_kl import anchor_kl

        torch.manual_seed(0)
        policy, dim = self._agent()
        anchor, _ = self._agent()
        x = torch.rand(3, dim)
        ids = torch.tensor([[0, 5, 0], [1, 2, 3], [7, 8, 9]])
        valid = torch.tensor([[True, True, False], [True, True, True], [True, False, False]])
        feats = torch.rand(3, 3, 47)
        d = policy.get_action_distribution(x, legal_global_ids=ids, legal_action_valid_mask=valid,
                                           legal_action_features=feats)
        self.assertAlmostEqual(float(anchor_kl(policy, d, x, ids, valid, feats)), 0.0, places=6)
        for p in anchor.parameters():
            p.requires_grad_(False)
        kl = anchor_kl(anchor, d, x, ids, valid, feats)
        self.assertGreaterEqual(float(kl), 0.0)
        kl.backward()
        self.assertTrue(any(p.grad is not None for p in policy.parameters()))
        self.assertTrue(all(p.grad is None for p in anchor.parameters()))


if __name__ == "__main__":
    unittest.main()
