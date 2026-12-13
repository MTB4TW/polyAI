"""`ppo_batched.py --scheduler ragged --async-update` as a decoupled actor-learner: --rollout-queue Q (rollouts the
collector may run ahead of the learner), --actor-param-refresh-updates K (acting parameters refreshed every K
updates; policy lag up to Q + K - 1) and --vtrace (V-trace targets and advantages; async_schedule.py, gae.py).

Gates (opt-in like tools/tests/test_ragged_async.py: POLYVISION_RUN_BATCHED_EQUIV=1, JDK 11 on PATH and
runs/init/allfeat_1m; the all-on test needs KEVINZ_CHAMPION_WEIGHTS; about 2 minutes):
- Q = K = 1 spelled out is today's --async-update: the threaded run is bitwise equal to the existing serial reference
  (POLYVISION_RAGGED_ASYNC_SERIAL=1 without the flags), sidecar async_update_v1 and resume bundle included.
- Q = 2, K = 2 (8 rollouts, a checkpoint every 2): the threaded run is bitwise equal to the serial reference of the
  same schedule (compare_runs: every checkpoint, written from the learner's snapshot while later updates may already
  run, the resume bundle with Adam, RNG states and scheduler counters, the sidecar, every non-timing scalar). Each
  update's lag is the schedule's, and its old-logprob recompute with its behaviour copy is exactly 0 (each update
  is checked against the parameters that really collected its rollout).
- Q = 3 with --vtrace, all-on with 2 shards against champion:sample (under POLYVISION_RAGGED_SHARD_BARRIER=1):
  threaded equals serial bitwise; the first update (lag 0) has rho = 1 up to forward-shape noise, later ones do not;
  PPO's ratio is taken against the learner's policy at the start of the update (first-minibatch |log ratio| is
  noise only).
"""
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.tests.test_ragged_async import (ALL_ON, CHAMPION, FE, INIT, IT_LINE, RUN, _args, _cmd,  # noqa: E402
                                           _environ, _run_dir)

LAG = re.compile(r"\[RAGGED\] it=(\d+) .* lag=(\d+)")


@unittest.skipUnless(RUN and INIT.exists(), "opt-in: POLYVISION_RUN_BATCHED_EQUIV=1 and the allfeat 1M checkpoint")
class RaggedDecoupledGateTest(unittest.TestCase):
    def _train(self, cwd, name, batched=(), env=None, serial=False, args=None, extra=()):
        p = subprocess.run(_cmd(name, batched, args, extra=extra), cwd=cwd, env=_environ(env, serial),
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout[-3000:] + p.stderr[-3000:])
        self.assertNotIn("Traceback", p.stdout + p.stderr)
        run_dir = _run_dir(cwd, name)
        self.assertIsNotNone(run_dir, p.stdout[-2000:])
        return p.stdout, run_dir

    def _compare(self, dir_a, dir_b):
        from tools.batched.train_equivalence import compare_runs
        n, diffs = compare_runs(dir_a, dir_b, verbose=False)
        self.assertEqual(diffs, [], "\n".join(diffs[:20]))
        self.assertGreaterEqual(n, 100)

    def test_q1_k1_spelled_out_equals_async_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_t, dir_t = self._train(tmp, "dec_q1_thr", extra=["--rollout-queue", "1",
                                                                 "--actor-param-refresh-updates", "1"])
            out_s, dir_s = self._train(tmp, "dec_q1_ser", serial=True)  # today's serial reference, no new flags
            self.assertNotIn("decoupled", out_t)
            self.assertIsNone(LAG.search(out_t))
            self._compare(dir_t, dir_s)
            ck = sorted(glob.glob(os.path.join(dir_t, "model_checkpoint_*.cleanrl_model")))[-1]
            meta = json.load(open(ck + ".action_interface.json"))
            self.assertEqual(meta["training_async_update"], {"version": "async_update_v1", "policy_lag_updates": 1})
            self.assertNotIn("training_vtrace", meta)

    def test_queue2_refresh2_threaded_equals_serial(self):
        from py_rl.cleanrl.cleanrl.async_schedule import acting_version
        Q, K = 2, 2
        flags = ["--rollout-queue", str(Q), "--actor-param-refresh-updates", str(K)]
        args = _args(total=1024, save_frequency=256)
        with tempfile.TemporaryDirectory() as tmp:
            out_t, dir_t = self._train(tmp, "dec_q2_thr", args=args, extra=flags)
            out_s, dir_s = self._train(tmp, "dec_q2_ser", serial=True, args=args, extra=flags)
            self.assertIn("serial reference", out_s)
            its = IT_LINE.findall(out_t)
            n_it = len(its)
            self.assertEqual([int(i) for i, *_ in its], list(range(1, n_it + 1)), out_t[-3000:])
            self.assertGreaterEqual(n_it, 7)
            self.assertTrue(all(float(r) == 0.0 for _, _, _, r, _, _ in its), its)  # behaviour copies exact
            lags = {int(i): int(lg) for i, lg in LAG.findall(out_t)}
            want = {i: (i - 1) - acting_version(i, 0, Q, K) for i in range(1, n_it + 1)}
            self.assertEqual(lags, want)
            self.assertEqual(max(want.values()), Q + K - 1)
            self.assertEqual(lags, {int(i): int(lg) for i, lg in LAG.findall(out_s)})
            ov_t = [float(o) for *_, o in its]
            self.assertGreater(sum(o > 0.0 for o in ov_t), n_it // 2, its)  # the threaded updates overlapped collects
            self.assertEqual([float(o) for *_, o in IT_LINE.findall(out_s)], [0.0] * n_it)
            ckpts = glob.glob(os.path.join(dir_t, "model_checkpoint_*.cleanrl_model"))
            self.assertGreaterEqual(len(ckpts), 4, ckpts)  # periodic ones written from the learner's snapshots
            self._compare(dir_t, dir_s)
            meta = json.load(open(sorted(ckpts)[-1] + ".action_interface.json"))
            self.assertEqual(meta["training_async_update"], {"version": "async_update_v2_decoupled", "rollout_queue": Q,
                                                             "refresh_updates": K, "policy_lag_updates": Q + K - 1})

    @unittest.skipUnless(CHAMPION, "needs KEVINZ_CHAMPION_WEIGHTS")
    def test_queue3_vtrace_all_on_two_shards(self):
        from tools.batched.train_equivalence import _scalars
        flags = ["--rollout-queue", "3", "--vtrace"]
        env = dict(FE, POLYVISION_POLYBOTS_OPPONENT="champion_polybots:sample")
        batched = ["--shards", "2", *ALL_ON]
        args = _args(total=1024)
        with tempfile.TemporaryDirectory() as tmp:
            out_t, dir_t = self._train(tmp, "dec_vt_thr", batched, env, args=args, extra=flags)
            _out_s, dir_s = self._train(tmp, "dec_vt_ser", batched, env, serial=True, args=args, extra=flags)
            self.assertIn("--vtrace", out_t)
            self._compare(dir_t, dir_s)
            sc = _scalars(dir_t)
            lr = [v for _, v in sc["vtrace/abs_log_rho_max"]]
            self.assertLess(lr[0], 1e-4, lr)  # update 1: collected by the parameters being updated
            self.assertTrue(all(v > 1e-3 for v in lr[2:]), lr)  # lag >= 2 from update 3 on (Q = 3)
            self.assertTrue(all(0.0 < v <= 1.0 for _, v in sc["vtrace/rho_mean"]))
            # the ratio's denominator is the learner's policy at the update's start, not the lagged behaviour policy
            self.assertTrue(all(v < 1e-4 for _, v in sc["losses/first_minibatch_abs_logratio"]),
                            sc["losses/first_minibatch_abs_logratio"])
            self.assertTrue(all(int(lg) <= 3 for _, lg in LAG.findall(out_t)))
            ck = sorted(glob.glob(os.path.join(dir_t, "model_checkpoint_*.cleanrl_model")))[-1]
            meta = json.load(open(ck + ".action_interface.json"))
            self.assertEqual(meta["training_vtrace"], {"version": "vtrace_v1", "rho_bar": 1.0, "c_bar": 1.0,
                                                       "ppo_ratio": "target"})


if __name__ == "__main__":
    unittest.main()
