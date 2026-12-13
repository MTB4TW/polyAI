"""M3 (batched-pipeline plan): the CSR RolloutStore round-trips exactly into the padded update batch.

- CSR legal rows densify bit for bit to the padded tensors ppo.py stores (ids int64, valid bool, features float32,
  zero beyond each row's legal count), at full width (512) and at any width >= the rows' counts;
- `minibatch(inds)` pads to round_legal_width(max n, 32, 512) and equals ppo_update.legal_batch on the padded batch
  with --trim-legal-padding widths (ids, valid, features, same shapes);
- `as_TN` gives ppo.py's [T, N] rollout buffers for rows appended in lockstep order;
- `segment_order` groups rows per slot in time order; rewards close rows exactly once.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from py_rl.cleanrl.cleanrl.rollout_store import LearnerRows, RolloutStore  # noqa: E402

D, F, K = 37, 9, 512


def _padded(rng, L, max_n=200):
    n = rng.integers(1, max_n, size=L)
    n[rng.random(L) < 0.05] = 512  # extremes: full rows
    n[rng.random(L) < 0.05] = 1
    ids = np.zeros((L, K), dtype=np.int64)
    valid = np.zeros((L, K), dtype=bool)
    feats = np.zeros((L, K, F), dtype=np.float32)
    for i in range(L):
        ids[i, : n[i]] = np.sort(rng.choice(5000, size=n[i], replace=False))
        valid[i, : n[i]] = True
        feats[i, : n[i]] = rng.normal(size=(n[i], F)).astype(np.float32)
    return ids, valid, feats, n


def _rows(rng, ids, valid, feats, slot, t):
    L = ids.shape[0]
    off, gid, f = LearnerRows.legal_csr(ids, valid, feats)
    n = valid.sum(1)
    sel = np.array([rng.integers(0, k) for k in n])
    return LearnerRows(obs=rng.normal(size=(L, D)).astype(np.float32), legal_offsets=off, legal_gid=gid,
                       legal_feats=f, selected_slot=sel, action=ids[np.arange(L), sel],
                       logprob=rng.normal(size=L).astype(np.float32), value=rng.normal(size=L).astype(np.float32),
                       done=rng.random(L) < 0.1, turn_count=np.full(L, t), slot=slot, episode=np.zeros(L),
                       decision=np.full(L, t), forward_group_id=np.full(L, t), group_width=np.full(L, 512),
                       priv_obs=rng.normal(size=(L, D)).astype(np.float32))


class RolloutStoreTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(30010)
        self.T, self.N = 12, 7
        self.store = RolloutStore(D, F, priv=True, capacity=4)  # small capacity: exercises growth
        self.pad = []
        for t in range(self.T):
            ids, valid, feats, _ = _padded(self.rng, self.N)
            self.pad.append((ids, valid, feats))
            idx = self.store.append(_rows(self.rng, ids, valid, feats, np.arange(self.N), t))
            self.store.set_reward(idx, self.rng.normal(size=self.N), self.rng.random(self.N) < 0.1)
        self.ids = np.concatenate([p[0] for p in self.pad])
        self.valid = np.concatenate([p[1] for p in self.pad])
        self.feats = np.concatenate([p[2] for p in self.pad])

    def test_full_width_round_trip_bitwise(self):
        ids, valid, feats = self.store.legal_padded(np.arange(len(self.store)), K)
        self.assertEqual(ids.dtype, np.int64)
        self.assertTrue(np.array_equal(ids, self.ids))
        self.assertTrue(np.array_equal(valid, self.valid))
        self.assertTrue(np.array_equal(feats.view(np.uint32), self.feats.view(np.uint32)))

    def test_any_permutation_and_width(self):
        inds = self.rng.permutation(len(self.store))[:33]
        w = self.store.width(inds, 32, 512)
        ids, valid, feats = self.store.legal_padded(inds, w)
        self.assertTrue(np.array_equal(ids, self.ids[inds, :w]))
        self.assertTrue(np.array_equal(valid, self.valid[inds, :w]))
        self.assertTrue(np.array_equal(feats.view(np.uint32), self.feats[inds, :w].view(np.uint32)))
        with self.assertRaises(ValueError):
            self.store.legal_padded(inds, int(self.valid[inds].sum(1).max()) - 1)

    def test_minibatch_equals_legal_batch_rule(self):
        import torch
        from py_rl.cleanrl.cleanrl.ppo_update import LegalBatch, legal_batch, legal_widths_per_row

        tv = torch.as_tensor(self.valid)
        src = LegalBatch(torch.as_tensor(self.ids), tv, torch.as_tensor(self.feats), legal_widths_per_row(tv), K)
        checked = 0
        for _ in range(40):
            inds = np.sort(self.rng.choice(len(self.store), size=int(self.rng.integers(1, 40)), replace=False))
            ref = legal_batch(src, inds, 32)
            mb = self.store.minibatch(inds, "cpu", 32, 512)
            self.assertEqual(tuple(mb["legal_ids"].shape), tuple(ref.ids.shape))
            self.assertTrue(torch.equal(mb["legal_ids"], ref.ids))
            self.assertTrue(torch.equal(mb["legal_valid"], ref.valid))
            self.assertTrue(torch.equal(mb["legal_features"], ref.features))
            self.assertTrue(torch.equal(mb["obs"], torch.as_tensor(self.store.obs[inds])))
            checked += len(inds)
        self.assertGreater(checked, 300)

    def test_as_TN_and_segments(self):
        tn = self.store.as_TN(self.T, self.N)
        self.assertEqual(tn["legal_global_ids"].shape, (self.T, self.N, K))
        self.assertTrue(np.array_equal(tn["legal_action_features"].reshape(-1, K, F), self.feats))
        order, off, slots = self.store.segment_order()
        self.assertTrue(np.array_equal(slots, np.arange(self.N)))
        self.assertTrue(np.array_equal(np.diff(off), np.full(self.N, self.T)))
        s = self.store.col("slot")[order]
        d = self.store.col("decision")[order]
        for k in range(self.N):
            self.assertTrue((s[off[k]:off[k + 1]] == k).all())
            self.assertTrue((np.diff(d[off[k]:off[k + 1]]) > 0).all())

    def test_close_once_and_clear(self):
        with self.assertRaises(RuntimeError):
            self.store.set_reward([0], [1.0], [False])
        self.assertEqual(self.store.closed_count, self.T * self.N)
        self.store.clear()
        self.assertEqual(len(self.store), 0)
        ids, valid, feats, _ = _padded(self.rng, 3)
        self.store.append(_rows(self.rng, ids, valid, feats, np.arange(3), 0))
        self.assertEqual(self.store.closed_count, 0)
        got, v, f = self.store.legal_padded(np.arange(3), K)
        self.assertTrue(np.array_equal(got, ids))

    def test_csr_refuses_holes(self):
        ids, valid, feats, _ = _padded(self.rng, 2)
        valid[0, 0] = False
        with self.assertRaises(ValueError):
            LearnerRows.legal_csr(ids, valid, feats)

    def test_memory_is_compact(self):
        # padded features would be N*T*512*F floats
        self.assertLess(self.store.r, self.T * self.N * K)


if __name__ == "__main__":
    unittest.main()
