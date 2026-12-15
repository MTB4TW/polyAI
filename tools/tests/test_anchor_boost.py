"""anchor_kl exploration boost (CHANGELOG 171): eps of the anchor's mass onto chosen action ids where legal."""
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from py_rl.cleanrl.cleanrl import anchor_kl as ak  # noqa: E402


class FakeAnchor:
    def __init__(self, logits):
        self.logits = logits

    def get_action_distribution(self, obs, legal_global_ids, legal_action_valid_mask, legal_action_features):
        return torch.distributions.Categorical(logits=self.logits.masked_fill(~legal_action_valid_mask, -1e8))


class BoostTest(unittest.TestCase):
    def test_boosted_moves_eps_onto_legal_targets_only(self):
        a_p = torch.tensor([[0.5, 0.5, 0.0, 0.0], [0.25, 0.25, 0.25, 0.25]])
        ids = torch.tensor([[1, 2, 7, 9], [1, 2, 3, 4]])
        valid = torch.tensor([[True, True, True, False], [True, True, True, True]])
        out = ak.boosted(a_p, ids, valid, [7, 9], 0.1)
        self.assertTrue(torch.allclose(out[0], torch.tensor([0.45, 0.45, 0.1, 0.0])))  # 9 is not legal: all on 7
        self.assertTrue(torch.equal(out[1], a_p[1]))  # no target legal: unchanged
        self.assertTrue(torch.allclose(out.sum(-1), torch.ones(2)))

    def test_kl_pulls_a_never_chosen_action_up(self):
        logits = torch.tensor([[0.0, 0.0, -30.0]])
        ids = torch.tensor([[5, 6, 62939]])
        valid = torch.ones(1, 3, dtype=torch.bool)
        anchor = FakeAnchor(logits)
        pi_logits = logits.clone().requires_grad_(True)
        base = ak.anchor_kl(anchor, torch.distributions.Categorical(logits=pi_logits), None, ids, valid, None)
        self.assertLess(float(base), 1e-6)  # policy == anchor: no pull
        ak.set_boost(anchor, [62939], 0.1)
        kl = ak.anchor_kl(anchor, torch.distributions.Categorical(logits=pi_logits), None, ids, valid, None)
        self.assertGreater(float(kl), 2.0)
        kl.backward()
        self.assertLess(float(pi_logits.grad[0, 2]), 0.0)  # gradient descent raises the boosted logit

    def test_groups_apply_in_turn_each_with_its_eps(self):
        logits = torch.tensor([[0.0, -30.0, -30.0, -30.0]])
        ids = torch.tensor([[5, 62939, 900, 901]])  # END-like, a research tech, two road tiles
        valid = torch.ones(1, 4, dtype=torch.bool)
        anchor = FakeAnchor(logits)
        ak.set_boost(anchor, [62939], 0.1)
        ak.set_boost(anchor, range(900, 902), 0.1)
        a_p = torch.softmax(logits, -1)
        for g_ids, eps in anchor._boost:
            a_p = ak.boosted(a_p, ids, valid, g_ids, eps)
        self.assertAlmostEqual(float(a_p[0, 1]), 0.09, places=5)  # 0.1, then 10% taken by the road group
        self.assertAlmostEqual(float(a_p[0, 2]), 0.05, places=5)
        self.assertAlmostEqual(float(a_p[0, 3]), 0.05, places=5)
        self.assertAlmostEqual(float(a_p.sum()), 1.0, places=5)
        pi = logits.clone().requires_grad_(True)
        ak.anchor_kl(anchor, torch.distributions.Categorical(logits=pi), None, ids, valid, None).backward()
        self.assertTrue(bool((pi.grad[0, 1:] < 0).all()))  # every boosted logit is pushed up

    def test_set_boost_validates(self):
        a = FakeAnchor(torch.zeros(1, 2))
        with self.assertRaises(ValueError):
            ak.set_boost(a, [1], 0.0)
        with self.assertRaises(ValueError):
            ak.set_boost(a, [], 0.1)


if __name__ == "__main__":
    unittest.main()
