"""Advantage filtering (Ataraxos, CHANGELOG 151; --adv-filter-quantile q / --adv-filter-min m, opt-in).

Gates:
- q = 0, m = 0 trains bitwise like the flags absent (every row kept, the shuffle has the same length, so the global
  numpy stream is drawn the same way): parameters, critic and logged losses, on the ragged CSR update (grouped and
  legacy recompute, with and without the privileged critic).
- the kept rows match an independent reference (torch.quantile in float64, |adv| >= max(quantile, m)), padded with the
  next-largest rows to whole minibatches.
- with q = 0.75 the gradient forwards see only the selected rows, in ceil(kept / minibatch) minibatches per epoch.
- refused with fixed minibatches (UpdateBatch.minibatch_indices) and for out-of-range values.
No JVM needed (the synthetic ragged rollout of test_ragged_update.py).
"""
import copy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
TESTS = Path(__file__).resolve().parent
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

import test_ragged_update as T  # noqa: E402  (the synthetic rollout and the update harness)


def _reference(a, q, m, mb):
    import torch
    a = np.asarray(a, dtype=np.float32)
    thr = max(float(torch.quantile(torch.as_tensor(a, dtype=torch.float64), q)), m)
    kept = np.flatnonzero(a.astype(np.float64) >= thr)
    n_take = min(len(a), max(1, -(-len(kept) // mb)) * mb)
    rest = np.setdiff1d(np.arange(len(a)), kept)
    rest = rest[np.lexsort((rest, -a[rest]))]  # largest |adv| first, ties by index
    rows = np.sort(np.concatenate([kept, rest[: n_take - len(kept)]])) if n_take >= len(kept) else None
    return rows, thr, len(kept)


class AdvFilterRowsTest(unittest.TestCase):
    def test_matches_reference(self):
        from py_rl.cleanrl.cleanrl.ppo_update import adv_filter_rows
        rng = np.random.default_rng(151)
        for trial in range(300):
            n = int(rng.integers(2, 700))
            a = np.abs(rng.normal(size=n)).astype(np.float32)
            if trial % 3 == 0:  # ties and exact zeros (padding-like rows)
                a = np.round(a, 1).astype(np.float32)
                a[rng.random(n) < 0.2] = 0.0
            q = float(rng.choice([0.0, 0.5, 0.75, 0.9, rng.random() * 0.99]))
            m = float(rng.choice([0.0, 0.01, 0.5, 5.0]))
            mb = int(rng.integers(1, max(2, n // 3) + 1))
            rows, thr, k = adv_filter_rows(a, n, q, m, mb)
            r_rows, r_thr, r_k = _reference(a, q, m, mb)
            self.assertAlmostEqual(thr, r_thr, places=12)
            self.assertEqual(k, r_k)
            np.testing.assert_array_equal(rows, r_rows)
            self.assertTrue(len(rows) == n or len(rows) % mb == 0)
            self.assertTrue(np.all(np.diff(rows) > 0))
            if q == 0.0 and m == 0.0:
                np.testing.assert_array_equal(rows, np.arange(n))

    def test_real_rows_only(self):
        from py_rl.cleanrl.cleanrl.ppo_update import adv_filter_rows
        a = np.array([0.5, 0.1, 0.9, 0.3, 9.0, 9.0], np.float32)
        rows, thr, k = adv_filter_rows(a, 4, 0.5, 0.0, 1)
        self.assertEqual(thr, float(np.quantile(a[:4].astype(np.float64), 0.5)))
        np.testing.assert_array_equal(rows, [0, 2])
        self.assertEqual(k, 2)
        # m above every |adv|: one minibatch of the largest rows
        rows, thr, k = adv_filter_rows(a, 4, 0.0, 10.0, 2)
        self.assertEqual(k, 0)
        np.testing.assert_array_equal(rows, [0, 2])

    def test_config(self):
        from py_rl.cleanrl.cleanrl import ppo as P
        from py_rl.cleanrl.cleanrl.ppo_update import adv_filter_config
        a = P.Args()
        self.assertIsNone(a.adv_filter_quantile)
        self.assertIsNone(a.adv_filter_min)
        self.assertIsNone(adv_filter_config(a))
        self.assertEqual(adv_filter_config(SimpleNamespace(adv_filter_quantile=0.75, adv_filter_min=None)), (0.75, 0.0))
        self.assertEqual(adv_filter_config(SimpleNamespace(adv_filter_quantile=None, adv_filter_min=0.01)), (0.0, 0.01))
        for q, m in ((1.0, 0.0), (-0.1, 0.0), (0.5, -1.0), (0.5, float("nan"))):
            with self.assertRaises(ValueError):
                adv_filter_config(SimpleNamespace(adv_filter_quantile=q, adv_filter_min=m))


class AdvFilterUpdateTest(unittest.TestCase):
    def _inputs(self, seed, mode="grouped", priv=False):
        import torch
        from py_rl.cleanrl.cleanrl.ppo_ragged import ragged_update_inputs
        critic = None
        if priv:
            from py_rl.cleanrl.cleanrl.privileged_critic import PrivilegedCritic
            from py_rl.cleanrl.cleanrl.spatial_agent import observation_sizes
            ch, sc = observation_sizes()
            d = ch * 11 * 11 + sc
            agent, batch, _ = T._rollout(seed=seed, B_target=60, d=d, priv=True, norm_obs=True)
            torch.manual_seed(seed + 1)
            critic = PrivilegedCritic(d, norm_obs=True, hidden_channels=8)
        else:
            agent, batch, _ = T._rollout(seed=seed)
        args = T._args()
        args.old_logprob_recompute_mode = mode
        args.old_logprob_recompute_tol = 1e-4
        if priv:
            args.norm_obs, args.privileged_critic, args.update_epochs = True, True, 2
        R, boot, gae_fn, groups, B, width, csr, _n = ragged_update_inputs(batch, torch.device("cpu"), args, 32)
        return agent, args, critic, (R, boot, gae_fn, groups, B, width), csr

    def test_q0_m0_bitwise_equals_off(self):
        import torch
        for seed, mode, priv in ((30151, "grouped", False), (30152, "legacy", False), (30153, "grouped", True)):
            agent, args, critic, ins, csr = self._inputs(seed, mode, priv)
            off_agent, off_logs = T._update(agent, *ins, args, legal_csr=csr, critic=critic)
            on = copy.copy(args)
            on.adv_filter_quantile, on.adv_filter_min = 0.0, 0.0
            on_agent, on_logs = T._update(agent, *ins, on, legal_csr=csr, critic=critic)
            keys = sorted(k for k in off_logs if not k.startswith("perf/"))
            T._assert_same(self, off_agent, on_agent, off_logs, on_logs, keys=keys)
            if critic is not None:
                for (k, va), (_, vb) in zip(off_agent.privileged_critic_after.state_dict().items(),
                                            on_agent.privileged_critic_after.state_dict().items()):
                    self.assertTrue(torch.equal(va, vb), k)
            self.assertEqual(on_logs["losses/adv_filter_kept_frac"], 1.0)
            self.assertEqual(on_logs["losses/adv_filter_rows_frac"], 1.0)
            self.assertNotIn("losses/adv_filter_kept_frac", off_logs)  # the default path logs nothing new

    def test_filtered_update_trains_on_selected_rows(self):
        import torch
        from py_rl.cleanrl.cleanrl.ppo_ragged import minibatch_size_for
        from py_rl.cleanrl.cleanrl.ppo_update import adv_filter_rows

        agent, args, _critic, ins, csr = self._inputs(30154)
        R, boot, gae_fn, groups, B, width = ins
        with torch.no_grad():
            next_value = agent.get_value(boot["next_obs"]).reshape(1, -1)
            adv, _ = gae_fn(R["rewards"], R["values"], R["dones"], R["actions"], next_value, boot["next_done"])
        mb = minibatch_size_for(B, args.num_minibatches)
        q, m = 0.75, 0.01
        rows, thr, k = adv_filter_rows(adv.reshape(-1).abs().numpy(), B, q, m, mb)
        self.assertLess(len(rows), B)
        on = copy.copy(args)
        on.adv_filter_quantile, on.adv_filter_min = q, m
        cls = type(agent)
        orig = cls.get_action_and_value
        seen = []

        def spy(self_, obs, *a, **kw):
            if torch.is_grad_enabled():
                seen.append(obs.detach().clone())
            return orig(self_, obs, *a, **kw)

        with mock.patch.object(cls, "get_action_and_value", spy):
            on_agent, on_logs = T._update(agent, *ins, on, legal_csr=csr)
        self.assertEqual(len(seen), args.update_epochs * (len(rows) // mb))
        self.assertTrue(all(s.shape[0] == mb for s in seen))
        b_obs = R["obs"].reshape(B, -1)
        want = {tuple(b_obs[r].tolist()) for r in rows}
        for epoch in range(args.update_epochs):
            got = [tuple(x.tolist()) for s in seen[epoch * (len(rows) // mb):(epoch + 1) * (len(rows) // mb)]
                   for x in s]
            self.assertEqual(len(got), len(rows))
            self.assertEqual(set(got), want)  # every selected row once per epoch, nothing else
        self.assertAlmostEqual(on_logs["losses/adv_filter_kept_frac"], k / B)
        self.assertAlmostEqual(on_logs["losses/adv_filter_threshold"], thr)
        off_agent, _ = T._update(agent, *ins, args, legal_csr=csr)
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(off_agent.state_dict().values(),
                                                                   on_agent.state_dict().values())))

    def test_refuses_fixed_minibatches(self):
        from py_rl.cleanrl.cleanrl.ppo_ragged import fixed_minibatches
        agent, args, _c, ins, csr = self._inputs(30155)
        on = copy.copy(args)
        on.adv_filter_quantile = 0.75
        B = ins[4]
        with self.assertRaises(ValueError):
            T._update(agent, *ins, on, legal_csr=csr, mb_fn=fixed_minibatches(B, B // 4, 4), mb=B // 4)


if __name__ == "__main__":
    unittest.main()
