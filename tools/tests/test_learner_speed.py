"""Learner speed options of ppo.py (CHANGELOG 104): --trim-legal-padding and --update-precision.

Trimming must give the policy the same distribution as the full 512-slot tensors (log-probabilities equal up to
float noise) and change nothing in a checkpoint; reduced precision must leave the PPO gradient pointing the same way.
"""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from py_rl.cleanrl.cleanrl.action_types import build_global_action_catalog
from py_rl.cleanrl.cleanrl.agent_factory import make_agent
from py_rl.cleanrl.cleanrl.ppo import (
    _extract_vector_legal_feature_tensors,
    _extract_vector_legal_tensors,
    compact_legal_info,
    legal_width,
    legal_widths_per_row,
)

SLOTS, DIM, ACTIONS = 64, 47, 900
CPU = torch.device("cpu")
PHASE1_N = 63913


def padded_info(rng, n, slots=SLOTS):
    ids = np.zeros(slots, dtype=np.int32)
    valid = np.zeros(slots, dtype=np.bool_)
    feats = np.zeros((slots, DIM), dtype=np.float32)
    ids[:n] = rng.choice(ACTIONS, size=n, replace=False)
    valid[:n] = True
    feats[:n] = rng.standard_normal((n, DIM)).astype(np.float32)
    return {"legal_global_ids_padded": ids, "legal_action_valid_mask": valid, "legal_action_features_padded": feats}


def vector_infos(rows, compact):
    infos = [compact_legal_info(r) if compact else r for r in rows]
    if compact:
        out = {"legal_compact": np.empty(len(rows), dtype=object), "_legal_compact": np.ones(len(rows), dtype=bool)}
        for i, r in enumerate(infos):
            out["legal_compact"][i] = r["legal_compact"]
        return out
    return {k: np.stack([r[k] for r in infos]) for k in infos[0]}


class TrimmedExtractionTests(unittest.TestCase):
    def test_trimmed_tensors_are_the_full_ones_without_all_padding_columns(self):
        rng = np.random.default_rng(0)
        for compact in (True, False):
            for counts in ([3, 17, 1], [1, 1], [SLOTS, 2], [5]):
                infos = vector_infos([padded_info(rng, n) for n in counts], compact)
                n = len(counts)
                ids, valid = _extract_vector_legal_tensors(infos, n, SLOTS, ACTIONS, CPU)
                feats = _extract_vector_legal_feature_tensors(infos, n, SLOTS, DIM, CPU)
                t_ids, t_valid = _extract_vector_legal_tensors(infos, n, SLOTS, ACTIONS, CPU, trim=True)
                t_feats = _extract_vector_legal_feature_tensors(infos, n, SLOTS, DIM, CPU, width=t_ids.shape[1])
                k = max(counts)
                self.assertEqual(t_ids.shape, (n, k))
                self.assertEqual(t_feats.shape, (n, k, DIM))
                self.assertTrue(torch.equal(t_ids, ids[:, :k]))
                self.assertTrue(torch.equal(t_valid, valid[:, :k]))
                self.assertTrue(torch.equal(t_feats, feats[:, :k]))
                self.assertFalse(valid[:, k:].any())
                self.assertFalse(feats[:, k:].any())

    def test_widths(self):
        valid = np.zeros((3, 8), dtype=bool)
        valid[0, :2] = True
        valid[1, 5] = True
        self.assertEqual(legal_width(valid), 6)
        self.assertEqual(legal_width(np.zeros((2, 8), dtype=bool)), 1)
        self.assertEqual(list(legal_widths_per_row(torch.from_numpy(valid))), [2, 6, 0])


class TrimmedPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.catalog = build_global_action_catalog(11, 11, enable_combat=False)

    def batch(self, slots=32, counts=(3, 9, 1, 6), seed=1):
        g = torch.Generator().manual_seed(seed)
        b = len(counts)
        ids = torch.zeros(b, slots, dtype=torch.long)
        valid = torch.zeros(b, slots, dtype=torch.bool)
        feats = torch.zeros(b, slots, 47)
        for i, n in enumerate(counts):
            ids[i, :n] = torch.randperm(PHASE1_N, generator=g)[:n]
            valid[i, :n] = True
            feats[i, :n] = torch.rand(n, 47, generator=g)
            feats[i, :n, 43:] = torch.randint(0, 11, (n, 4), generator=g) / 10.0
        x = torch.randn(b, 6424, generator=g)
        return x, ids, valid, feats

    def test_log_probs_and_entropy_match_full_width(self):
        for arch in ("spatial_resnet_composed", "spatial_resnet", "mlp"):
            torch.manual_seed(0)
            agent = make_agent(SimpleNamespace(single_action_space=SimpleNamespace(n=PHASE1_N),
                                               single_observation_space=SimpleNamespace(shape=(6424,))),
                               network_arch=arch, max_legal_actions=32)
            x, ids, valid, feats = self.batch()
            slots = torch.tensor([2, 8, 0, 5])
            k = int(legal_widths_per_row(valid).max())
            with torch.no_grad():
                full = agent.get_action_and_value(x, legal_global_ids=ids, legal_action_valid_mask=valid,
                                                  legal_action_features=feats, selected_slot=slots)
                trim = agent.get_action_and_value(x, legal_global_ids=ids[:, :k], legal_action_valid_mask=valid[:, :k],
                                                  legal_action_features=feats[:, :k], selected_slot=slots)
            self.assertTrue(torch.equal(full[0], trim[0]), arch)
            self.assertLess(float((full[2] - trim[2]).abs().max()), 1e-5, arch)
            self.assertLess(float((full[3] - trim[3]).abs().max()), 1e-5, arch)
            self.assertTrue(torch.equal(full[4], trim[4]), arch)  # the value does not read the legal slots


class UpdatePrecisionTests(unittest.TestCase):
    def test_bf16_autocast_gradient_points_the_same_way(self):
        torch.manual_seed(0)
        torch.set_num_threads(1)
        agent = make_agent(SimpleNamespace(single_action_space=SimpleNamespace(n=PHASE1_N)),
                           network_arch="spatial_resnet_composed", max_legal_actions=32)
        x, ids, valid, feats = TrimmedPolicyTests.batch(None, counts=tuple(range(1, 33)))
        slots = torch.tensor([i // 2 for i in range(32)])
        adv = torch.randn(32, generator=torch.Generator().manual_seed(3))

        def grad(autocast):
            agent.zero_grad()
            ctx = torch.autocast("cpu", dtype=torch.bfloat16) if autocast else torch.autocast("cpu", enabled=False)
            with ctx:
                _, _, logp, ent, _ = agent.get_action_and_value(x, legal_global_ids=ids, legal_action_valid_mask=valid,
                                                                legal_action_features=feats, selected_slot=slots)
            loss = -(adv * logp.float()).mean() - 0.01 * ent.float().mean()
            loss.backward()
            return torch.cat([p.grad.reshape(-1) for p in agent.parameters() if p.grad is not None]), logp.float()

        g32, lp32 = grad(False)
        g16, lp16 = grad(True)
        cos = float(torch.nn.functional.cosine_similarity(g32, g16, dim=0))
        self.assertGreater(cos, 0.98)
        # The precision noise in the log-probabilities is well inside PPO's 0.2 clip range.
        self.assertLess(float((lp32 - lp16).abs().mean()), 0.05)


if __name__ == "__main__":
    unittest.main()


class PruneCheckpointsTests(unittest.TestCase):
    def test_keeps_newest_and_milestones(self):
        from tools.prune_checkpoints import plan

        step = lambda s: f"runs/r/model_checkpoint_{s}.cleanrl_model"
        paths = [step(s) for s in range(2_000_000, 160_000_001, 2_000_000)]  # 80 checkpoints, 2M apart
        doomed = set(plan(paths, keep_last=40, keep_every=50_000_000))
        # The newest 40 (82M..160M) stay, and so does 50M; the other 39 older ones go.
        self.assertEqual(len(doomed), 39)
        self.assertNotIn(step(50_000_000), doomed)
        self.assertIn(step(48_000_000), doomed)
        self.assertNotIn(step(82_000_000), doomed)
        self.assertIn(step(80_000_000), doomed)


class BudgetPlanTests(unittest.TestCase):
    def test_step_target_leaves_the_reserve(self):
        from tools.budget_plan import plan

        p = plan(200.0, 1.0, 1000.0, spent_usd=10.0, reserve=0.10, setup_hours=0.0, batch=1000)
        self.assertAlmostEqual(p["stop_at_usd"], 170.0)
        self.assertEqual(p["steps"], 170 * 3600 * 1000)  # 170 h of training at 1,000 SPS
        self.assertEqual(plan(10.0, 5.0, 1000.0, spent_usd=9.5)["steps"], 0)
