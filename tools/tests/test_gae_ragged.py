"""M3 (batched-pipeline plan): compute_gae_ragged.

- S equal segments of length T are bitwise equal to compute_gae on the [T, S] arrays (numpy and torch, with and
  without gamma-per-turn, with episode boundaries inside segments);
- random ragged segments (including empty ones) match a brute-force per-segment reference in float64;
- an episode boundary inside a segment cuts the bootstrap exactly like compute_gae.
"""
import os
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from py_rl.cleanrl.cleanrl.gae import compute_gae, compute_gae_ragged, per_turn_discounts  # noqa: E402


def _reference(rewards, values, dones, ended, gamma, lam, off, bv, bd):
    """Per segment, the textbook backward recursion in float64."""
    adv = np.zeros(len(rewards))
    for s in range(len(off) - 1):
        lo, hi = off[s], off[s + 1]
        last = 0.0
        for r in range(hi - 1, lo - 1, -1):
            if r == hi - 1:
                nv, nnt = bv[s], 1.0 - bd[s]
            else:
                nv, nnt = values[r + 1], 1.0 - dones[r + 1]
            g = gamma if ended is None else (gamma if ended[r] else 1.0)
            delta = rewards[r] + g * nv * nnt - values[r]
            last = delta + g * lam * nnt * last
            adv[r] = last
    return adv, adv + values


def _equal_case(rng, T, S, dtype=np.float32):
    rewards = rng.normal(size=(T, S)).astype(dtype)
    values = rng.normal(size=(T, S)).astype(dtype)
    dones = (rng.random((T, S)) < 0.1).astype(dtype)
    actions = np.where(rng.random((T, S)) < 0.3, 0, rng.integers(1, 50, size=(T, S)))
    nv = rng.normal(size=(1, S)).astype(dtype)
    nd = (rng.random(S) < 0.3).astype(dtype)
    return rewards, values, dones, actions, nv, nd


class GaeRaggedTest(unittest.TestCase):
    def test_equal_segments_bitwise_numpy(self):
        rng = np.random.default_rng(30000)
        for per_turn in (False, True):
            for T, S in ((1, 1), (7, 3), (64, 16)):
                rewards, values, dones, actions, nv, nd = _equal_case(rng, T, S)
                disc = per_turn_discounts(actions, 0.99).astype(np.float32) if per_turn else None
                a_ref, r_ref = compute_gae(rewards, values, dones, nv, nd, 0.99, 0.95, disc)
                # segment s = column s, rows in time order
                flat = lambda x: np.ascontiguousarray(x.T).reshape(-1)  # noqa: E731
                a, r = compute_gae_ragged(flat(rewards), flat(values), flat(dones),
                                          flat(actions == 0) if per_turn else None, 0.99, 0.95,
                                          np.arange(S + 1) * T, nv.reshape(-1), nd)
                self.assertTrue(np.array_equal(a.view(np.uint32), flat(a_ref).view(np.uint32)), (T, S, per_turn))
                self.assertTrue(np.array_equal(r.view(np.uint32), flat(r_ref).view(np.uint32)), (T, S, per_turn))

    def test_equal_segments_bitwise_torch(self):
        import torch
        rng = np.random.default_rng(30001)
        for per_turn in (False, True):
            rewards, values, dones, actions, nv, nd = [torch.as_tensor(x) for x in _equal_case(rng, 32, 8)]
            disc = per_turn_discounts(actions.long(), 0.99).to(rewards.dtype) if per_turn else None
            a_ref, r_ref = compute_gae(rewards, values, dones, nv, nd, 0.99, 0.95, disc)
            flat = lambda x: x.T.contiguous().reshape(-1)  # noqa: E731
            a, r = compute_gae_ragged(flat(rewards), flat(values), flat(dones),
                                      flat(actions == 0) if per_turn else None, 0.99, 0.95,
                                      np.arange(9) * 32, nv.reshape(-1), nd)
            self.assertTrue(torch.equal(a, flat(a_ref)))
            self.assertTrue(torch.equal(r, flat(r_ref)))

    def test_random_segments_match_reference(self):
        rng = np.random.default_rng(30002)
        checked = 0
        for trial in range(200):
            S = int(rng.integers(1, 12))
            lengths = rng.integers(0, 40, size=S)
            off = np.concatenate([[0], np.cumsum(lengths)])
            B = int(off[-1])
            rewards, values = rng.normal(size=B), rng.normal(size=B)
            dones = (rng.random(B) < 0.15).astype(np.float64)
            ended = rng.random(B) < 0.3 if trial % 2 else None
            bv, bd = rng.normal(size=S), (rng.random(S) < 0.3).astype(np.float64)
            a, r = compute_gae_ragged(rewards, values, dones, ended, 0.97, 0.9, off, bv, bd)
            a_ref, r_ref = _reference(rewards, values, dones, ended, 0.97, 0.9, off, bv, bd)
            np.testing.assert_allclose(a, a_ref, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(r, r_ref, rtol=1e-12, atol=1e-12)
            checked += B
        self.assertGreater(checked, 3000)

    def test_episode_boundary_inside_segment(self):
        # One segment of 4 rows; row 2 starts a new episode: rows 0-1 do not bootstrap through it.
        rewards = np.array([1.0, 2.0, 3.0, 4.0])
        values = np.array([0.5, 0.25, 10.0, 20.0])
        dones = np.array([0.0, 0.0, 1.0, 0.0])
        a, _ = compute_gae_ragged(rewards, values, dones, None, 0.5, 1.0, [0, 4], [8.0], [0.0])
        # row 1: last of its episode: delta = 2 - 0.25 (no bootstrap)
        self.assertEqual(a[1], 2.0 - 0.25)
        self.assertEqual(a[0], (1.0 + 0.5 * 0.25 - 0.5) + 0.5 * a[1])
        self.assertEqual(a[3], 4.0 + 0.5 * 8.0 - 20.0)

    def test_torch_device_and_empty_segments(self):
        import torch
        rng = np.random.default_rng(30003)
        lengths = np.array([0, 5, 0, 3, 1])
        off = np.concatenate([[0], np.cumsum(lengths)])
        B = int(off[-1])
        r = torch.as_tensor(rng.normal(size=B), dtype=torch.float32)
        v = torch.as_tensor(rng.normal(size=B), dtype=torch.float32)
        d = torch.zeros(B)
        a, ret = compute_gae_ragged(r, v, d, torch.zeros(B, dtype=torch.bool), 0.99, 0.95, off,
                                    torch.zeros(5), torch.zeros(5))
        a_np, _ = compute_gae_ragged(r.numpy(), v.numpy(), d.numpy(), np.zeros(B, bool), 0.99, 0.95, off,
                                     np.zeros(5, np.float32), np.zeros(5, np.float32))
        self.assertTrue(np.array_equal(a.numpy(), a_np))


if __name__ == "__main__":
    unittest.main()
