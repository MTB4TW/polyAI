"""V-trace over ragged segments (gae.compute_vtrace_ragged, ragged --vtrace) and the decoupled actor-learner schedule
(async_schedule.py, ragged --rollout-queue / --actor-param-refresh-updates). Always on (numpy / torch on the CPU).

- On-policy (log rho = 0, so rho = 1 and c = lambda) the V-trace targets are bitwise compute_gae_ragged's returns,
  i.e. the TD(lambda) targets (Espeholt et al. 2018, section 4.1: on-policy, with c = 1, v_s is the n-step Bellman
  target; with c_i = lambda min(1, pi/mu), section 4.2, it is TD(lambda)). With lambda = 1 the policy-gradient
  advantages rho_s (r_s + gamma v_{s+1} - V(x_s)) equal GAE(lambda = 1)'s.
- Off-policy, against a direct implementation of the paper's sum (eq. 1) per segment, in float64, with clipping.
- The schedule: Q = K = 1 is today's --async-update (rollout it acts with version it - 2), the lag never exceeds
  Q + K - 1, the acting version is always finished by the time it is needed, and ActingNets' reference counting.
"""
import os
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from py_rl.cleanrl.cleanrl.gae import compute_gae, compute_gae_ragged, compute_vtrace_ragged  # noqa: E402


def _case(rng, S=7, max_len=9, dtype=np.float32, empty=True):
    lengths = rng.integers(0 if empty else 1, max_len + 1, size=S)
    off = np.zeros(S + 1, dtype=np.int64)
    np.cumsum(lengths, out=off[1:])
    B = int(off[-1])
    rew = rng.normal(size=B).astype(dtype)
    val = rng.normal(size=B).astype(dtype)
    done = (rng.random(B) < 0.15).astype(dtype)
    ended = (rng.random(B) < 0.4).astype(dtype)
    bv = rng.normal(size=S).astype(dtype)
    bd = (rng.random(S) < 0.3).astype(dtype)
    return rew, val, done, ended, off, bv, bd


def _reference(rew, val, done, ended, off, bv, bd, log_rhos, gamma, lam, rho_bar, c_bar):
    """Espeholt et al. eq. 1 as a sum, per segment, in float64: v_s = V(x_s) + sum_{t>=s} (prod_{i<t} d_i c_i) delta_t
    with delta_t = rho_t (r_t + d_t V(x_{t+1}) - V(x_t)); d_t = discount x non-terminal; pg_s = rho_s (r_s + d_s v_{s+1}
    - V(x_s)). The discount of row t is gamma (ended None) or gamma when the row ended the turn, else 1."""
    B = rew.shape[0]
    vs = np.zeros(B)
    pg = np.zeros(B)
    ratio = np.exp(np.asarray(log_rhos, dtype=np.float64))
    rho, c = np.minimum(ratio, rho_bar), lam * np.minimum(ratio, c_bar)
    for s in range(len(off) - 1):
        rows = list(range(off[s], off[s + 1]))
        n = len(rows)
        nxt_v, d, nxt_done = np.zeros(n), np.zeros(n), np.zeros(n)
        for k, r in enumerate(rows):
            if k + 1 < n:
                nxt_v[k], nxt_done[k] = val[rows[k + 1]], done[rows[k + 1]]
            else:
                nxt_v[k], nxt_done[k] = bv[s], bd[s]
            g = gamma if ended is None else (gamma if ended[r] else 1.0)
            d[k] = g * (1.0 - nxt_done[k])
        delta = np.array([rho[r] * (rew[r] + d[k] * nxt_v[k] - val[r]) for k, r in enumerate(rows)])
        v_s = np.zeros(n)
        for k in range(n):
            tot, w = 0.0, 1.0
            for t in range(k, n):
                tot += w * delta[t]
                w *= d[t] * c[rows[t]]
            v_s[k] = val[rows[k]] + tot
        for k, r in enumerate(rows):
            vs[r] = v_s[k]
            v_next = v_s[k + 1] if k + 1 < n else bv[s]
            pg[r] = rho[r] * (rew[r] + d[k] * v_next - val[r])
    return pg, vs


class VtraceOnPolicyTest(unittest.TestCase):
    def test_targets_bitwise_equal_gae_returns_numpy_and_torch(self):
        import torch

        rng = np.random.default_rng(0)
        for trial in range(30):
            rew, val, done, ended, off, bv, bd = _case(rng)
            e = ended if trial % 2 else None
            lam = [0.95, 1.0, 0.0, 0.7][trial % 4]
            zero = np.zeros_like(rew)
            adv_g, ret_g = compute_gae_ragged(rew, val, done, e, 0.99, lam, off, bv, bd)
            adv_v, vs, st = compute_vtrace_ragged(rew, val, done, e, 0.99, lam, off, bv, bd, zero)
            np.testing.assert_array_equal(vs, ret_g)
            self.assertEqual((st["rho_mean"], st["rho_clipped_frac"], st["abs_log_rho_max"]),
                             (1.0 if rew.size else 0.0, 0.0, 0.0))
            T = lambda x: torch.as_tensor(x)  # noqa: E731
            adv_gt, ret_gt = compute_gae_ragged(T(rew), T(val), T(done), None if e is None else T(e), 0.99, lam, off,
                                                T(bv), T(bd))
            adv_vt, vst, _ = compute_vtrace_ragged(T(rew), T(val), T(done), None if e is None else T(e), 0.99, lam,
                                                   off, T(bv), T(bd), T(zero))
            self.assertTrue(torch.equal(vst, ret_gt))
            np.testing.assert_array_equal(vst.numpy(), vs)
            np.testing.assert_array_equal(adv_vt.numpy(), adv_v)
            if lam == 1.0:  # the paper's advantage equals GAE(1)'s (n-step returns minus V), up to rounding
                np.testing.assert_allclose(adv_v, adv_g, rtol=0, atol=1e-5)

    def test_equal_segments_match_compute_gae_grid(self):
        rng = np.random.default_rng(1)
        T, S = 6, 5
        rew = rng.normal(size=(T, S)).astype(np.float64)
        val = rng.normal(size=(T, S))
        done = (rng.random((T, S)) < 0.2).astype(np.float64)
        nv, nd = rng.normal(size=S), (rng.random(S) < 0.5).astype(np.float64)
        _, ret = compute_gae(rew, val, done, nv, nd, 0.97, 0.9)
        off = np.arange(0, T * S + 1, T)
        flat = lambda x: x.T.reshape(-1)  # noqa: E731  (segment s = column s, time ascending)
        _, vs, _ = compute_vtrace_ragged(flat(rew), flat(val), flat(done), None, 0.97, 0.9, off, nv, nd,
                                         np.zeros(T * S))
        np.testing.assert_array_equal(vs, flat(ret))


class VtraceOffPolicyTest(unittest.TestCase):
    def test_matches_paper_sum(self):
        import torch

        rng = np.random.default_rng(2)
        for trial in range(40):
            rew, val, done, ended, off, bv, bd = _case(rng, dtype=np.float64)
            e = ended if trial % 2 else None
            lam = [0.95, 1.0, 0.5][trial % 3]
            rho_bar, c_bar = [(1.0, 1.0), (2.0, 1.0), (1.0, 0.5)][trial % 3]
            log_rhos = rng.normal(scale=0.7, size=rew.shape[0])
            pg_ref, vs_ref = _reference(rew, val, done, e, off, bv, bd, log_rhos, 0.99, lam, rho_bar, c_bar)
            pg, vs, st = compute_vtrace_ragged(rew, val, done, e, 0.99, lam, off, bv, bd, log_rhos, rho_bar, c_bar)
            np.testing.assert_allclose(vs, vs_ref, rtol=0, atol=1e-10)
            np.testing.assert_allclose(pg, pg_ref, rtol=0, atol=1e-10)
            if rew.size:
                self.assertAlmostEqual(st["rho_clipped_frac"], float((log_rhos > np.log(rho_bar) + 1e-4).mean()))
                self.assertAlmostEqual(st["abs_log_rho_max"], float(np.abs(log_rhos).max()))
            T = lambda x: torch.as_tensor(x)  # noqa: E731
            pgt, vst, _ = compute_vtrace_ragged(T(rew), T(val), T(done), None if e is None else T(e), 0.99, lam, off,
                                                T(bv), T(bd), T(log_rhos), rho_bar, c_bar)
            np.testing.assert_allclose(vst.numpy(), vs_ref, rtol=0, atol=1e-10)
            np.testing.assert_allclose(pgt.numpy(), pg_ref, rtol=0, atol=1e-10)

    def test_truncation_bounds_the_correction(self):
        # a row the behaviour policy liked much less than the target (pi/mu huge) is weighted by rho_bar, not pi/mu
        rew = np.array([1.0, 0.0]); val = np.array([0.0, 0.0]); done = np.zeros(2)
        off = np.array([0, 2]); bv = np.array([0.0]); bd = np.array([0.0])
        pg, vs, st = compute_vtrace_ragged(rew, val, done, None, 1.0, 1.0, off, bv, bd, np.array([5.0, 0.0]))
        self.assertEqual((pg[0], vs[0], st["rho_clipped_frac"]), (1.0, 1.0, 0.5))
        pg, vs, _ = compute_vtrace_ragged(rew, val, done, None, 1.0, 1.0, off, bv, bd, np.array([-1.0, 0.0]))
        self.assertAlmostEqual(pg[0], np.exp(-1.0))


class ScheduleTest(unittest.TestCase):
    def test_q1_k1_is_policy_lag_one(self):
        from py_rl.cleanrl.cleanrl.async_schedule import acting_version, wait_through
        for start in (0, 7):
            got = [acting_version(start + i, start, 1, 1) for i in range(1, 9)]
            self.assertEqual(got, [start, start] + [start + i - 2 for i in range(3, 9)])
            self.assertEqual(wait_through(start + 5, 1), start + 4)

    def test_lag_bound_and_availability(self):
        from py_rl.cleanrl.cleanrl.async_schedule import acting_version, max_policy_lag, snapshot_due, wait_through
        for Q in (1, 2, 3, 5):
            for K in (1, 2, 4):
                for start in (0, 3):
                    prev, lags = start, []
                    for it in range(start + 1, start + 40):
                        v = acting_version(it, start, Q, K)
                        self.assertGreaterEqual(v, prev)  # monotone
                        self.assertTrue(v == start or snapshot_due(v, start, K))  # a kept version
                        # finished when rollout `it` starts: the main thread waited through rollout (it-1) - Q
                        self.assertLessEqual(v, max(start, wait_through(it - 1, Q)))
                        self.assertTrue(v == prev or v - prev == K, (Q, K, it, prev, v))  # never skips a kept one
                        lags.append((it - 1) - v)
                        prev = v
                    self.assertEqual(max(lags), max_policy_lag(Q, K), (Q, K))
                    self.assertEqual(lags[0], 0)  # the first rollout after a start or resume: no lag

    def test_acting_nets_refcount(self):
        import torch

        from py_rl.cleanrl.cleanrl.async_schedule import ActingNets
        agent = torch.nn.Linear(3, 2)
        nets = ActingNets(agent, prealloc=2)
        a = nets.acquire(0, agent.state_dict())
        self.assertFalse(any(p.requires_grad for p in a.parameters()))
        self.assertIs(nets.acquire(0), a)
        with torch.no_grad():
            agent.weight.add_(1.0)
        b = nets.acquire(1, agent.state_dict())
        self.assertIsNot(a, b)
        self.assertTrue(torch.equal(b.weight, agent.weight))
        self.assertFalse(torch.equal(a.weight, agent.weight))
        nets.release(0)
        nets.release(0)
        self.assertEqual(nets.held(), {1: 1})
        c = nets.acquire(2, agent.state_dict())
        self.assertIs(c, a)  # recycled
        with self.assertRaises(KeyError):
            nets.acquire(9)

    def test_acting_nets_prealloc_covers_the_schedule(self):
        """Replays ppo_ragged's acquire / release order: with prealloc = max(2, Q + 1) no copy is ever made while
        the learner may be updating the agent, and a copy made beyond prealloc comes from a frozen copy."""
        import torch

        from py_rl.cleanrl.cleanrl.async_schedule import ActingNets, acting_version, wait_through
        for Q in (1, 2, 3, 5):
            for K in (1, 2, 3):
                agent = torch.nn.Linear(3, 2)
                nets = ActingNets(agent, prealloc=max(2, Q + 1))
                acting = 0
                nets.acquire(acting, agent.state_dict())
                inflight, most = [], 0
                for it in range(1, 40):
                    while inflight and inflight[0][0] <= wait_through(it, Q):  # finish_through
                        nets.release(inflight.pop(0)[1])
                    bv = acting
                    nets.acquire(bv)
                    v = acting_version(it + 1, 0, Q, K)
                    if v != acting:
                        nets.acquire(v, agent.state_dict())
                        nets.release(acting)
                        acting = v
                    inflight.append((it, bv))
                    most = max(most, len(nets.held()))
                self.assertLessEqual(most, Q + 1, (Q, K))
                self.assertEqual(nets.made_later, 0, (Q, K))
        # beyond prealloc: deep-copied from a frozen copy, not the live agent (whose .grad would come along)
        agent = torch.nn.Linear(3, 2)
        nets = ActingNets(agent, prealloc=1)
        agent.weight.grad = torch.ones_like(agent.weight)
        nets.acquire(0, agent.state_dict())
        b = nets.acquire(1, agent.state_dict())
        self.assertEqual(nets.made_later, 1)
        self.assertIsNone(b.weight.grad)
        self.assertFalse(b.weight.requires_grad)

    def test_kept_versions_take_newest_against_a_concurrent_put(self):
        """--actor-param-refresh-seconds with --rollout-queue > 1: an update finishing (newest_only put, which drops
        the older copy) between the main thread's choice of the newest version and its removal used to raise
        KeyError. take_newest chooses and removes in one critical section."""
        import threading
        import time

        from py_rl.cleanrl.cleanrl.async_schedule import KeptVersions
        kept = KeptVersions(newest_only=True)
        stop = threading.Event()

        def learner():
            v = 0
            while not stop.is_set():
                v += 1
                kept.put(v, {"v": v})
                time.sleep(0)

        t = threading.Thread(target=learner)
        t.start()
        acting, n = 0, 0
        try:
            t_end = time.perf_counter() + 1.0
            while time.perf_counter() < t_end:
                v, sd = kept.take_newest(acting, lambda: (time.sleep(0), True)[1])
                if sd is not None:
                    self.assertEqual(sd, {"v": v})
                    self.assertGreater(v, acting)
                    acting, n = v, n + 1
        finally:
            stop.set()
            t.join()
        self.assertGreater(n, 10)
        self.assertLessEqual(len(kept.versions()), 1)
        # not ready: nothing taken; the reproducible mode pops an exact version
        k2 = KeptVersions()
        k2.put(2, "two")
        k2.put(4, "four")
        self.assertEqual(k2.take_newest(0, lambda: False), (0, None))
        self.assertEqual(k2.pop(2), "two")
        self.assertEqual(k2.versions(), [4])


class FlagsTest(unittest.TestCase):
    def _prepare(self, extra):
        from unittest import mock

        # prepare() exports the batched options to os.environ: patch.dict restores it afterwards
        with mock.patch.dict(os.environ, {"POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots"}):
            from py_rl.cleanrl.cleanrl.ppo_batched import prepare
            return prepare(["--scheduler", "ragged", "--num-envs", "8", *extra])

    def test_default_options_unchanged(self):
        base = self._prepare([])
        for k in ("rollout_queue", "refresh_updates", "refresh_seconds", "vtrace"):
            self.assertNotIn(k, base[1])
        # spelling out Q = K = 1 records nothing either (the resume bundle and hyperparameters stay identical)
        self.assertEqual(self._prepare(["--rollout-queue", "1", "--actor-param-refresh-updates", "1"]), base)

    def test_options_and_refusals(self):
        _, opts = self._prepare(["--rollout-queue", "3", "--actor-param-refresh-updates", "2", "--vtrace"])
        self.assertEqual((opts["rollout_queue"], opts["refresh_updates"], opts["vtrace"], opts["vtrace_ratio"],
                          opts["vtrace_rho_bar"], opts["vtrace_c_bar"]), (3, 2, True, "target", 1.0, 1.0))
        for bad in (["--rollout-queue", "0"], ["--vtrace-rho-bar", "2"], ["--actor-param-refresh-seconds", "0"],
                    ["--actor-param-refresh-seconds", "5", "--actor-param-refresh-updates", "2"]):
            with self.assertRaises(SystemExit, msg=str(bad)):
                self._prepare(bad)
        from unittest import mock

        with mock.patch.dict(os.environ, {"POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots"}):
            from py_rl.cleanrl.cleanrl.ppo_batched import prepare
            with self.assertRaises(SystemExit):
                prepare(["--num-envs", "8", "--rollout-queue", "2"])  # lockstep


if __name__ == "__main__":
    unittest.main()
