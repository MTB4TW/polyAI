"""`ppo_batched.py --scheduler ragged --async-update` as a decoupled actor-learner: --rollout-queue Q (rollouts the
collector may run ahead of the learner), --actor-param-refresh-updates K (acting parameters refreshed every K
updates; policy lag up to Q + K - 1) and --vtrace (V-trace targets and advantages; async_schedule.py, gae.py).

Gates (opt-in like tools/tests/test_ragged_async.py: POLYVISION_RUN_BATCHED_EQUIV=1, JDK 11 on PATH and
runs/init/allfeat_1m; the all-on test needs KEVINZ_CHAMPION_WEIGHTS; about 3 minutes):
- Q = K = 1 spelled out is today's --async-update: the threaded run is bitwise equal to the existing serial reference
  (POLYVISION_RAGGED_ASYNC_SERIAL=1 without the flags), sidecar async_update_v1 and resume bundle included.
- Q = 2, K = 2 (8 rollouts, a checkpoint every 2): the threaded run is bitwise equal to the serial reference of the
  same schedule (compare_runs: every checkpoint, written from the learner's snapshot while later updates may already
  run, the resume bundle with Adam, RNG states and scheduler counters, the sidecar, every non-timing scalar). Each
  update's lag is the schedule's, and its old-logprob recompute with its behaviour copy is exactly 0 (each update
  is checked against the parameters that really collected its rollout).
- Both also check the versions on the networks, not only through the bookkeeping that threaded and serial share
  (POLYVISION_RAGGED_PARAM_DIGEST=1 appends acting= and learner_start= digests to the [RAGGED] line): rollout it
  acted with the learner's live parameters at the start of update v + 1 for v = it - 2 (Q = K = 1, threaded and
  serial) or v = acting_version(it) (Q = 2, K = 2), and every checkpoint written after rollout k (from a learner
  snapshot) holds version k.
- Q = 2 with --actor-param-refresh-seconds (timing-dependent, threaded only): completes (no KeyError race between a
  finishing update and the refresh), behaviour copies exact, each rollout acted with the version its lag names.
- Q = 3, SIGTERM with a checkpoint due after every rollout: no checkpoint of a finished update is dropped, and each
  equals the serial reference's.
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

from tools.tests.test_ragged_async import (ALL_ON, CHAMPION, FE, INIT, IT_LINE, RUN, _args, _ckpt,  # noqa: E402
                                           _cmd, _compare_ckpt, _environ, _run_dir)

LAG = re.compile(r"\[RAGGED\] it=(\d+) .* lag=(\d+)")
# POLYVISION_RAGGED_PARAM_DIGEST=1 (async_schedule.PARAM_DIGEST_ENV): digests of the parameters that collected rollout
# it and of the learner's live parameters when update it started (version it - 1), computed from the networks
# themselves, not from the bookkeeping that chose the acting version
DIGEST = re.compile(r"\[RAGGED\] it=(\d+) global_step=(\d+) .* acting=(\w+) learner_start=(\w+)")
DIGEST_ENV = {"POLYVISION_RAGGED_PARAM_DIGEST": "1"}


def _digests(out):
    """{it: (global_step, acting digest, learner-start digest)} from the [RAGGED] lines."""
    return {int(i): (int(st), a, ls) for i, st, a, ls in DIGEST.findall(out)}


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

    def _assert_acting_versions(self, out, version_of, run_dir=None):
        """Rollout it really acted with version version_of(it): its acting digest is the learner's live parameters
        at the start of update version_of(it) + 1 (version v is the agent right after update v). With run_dir, also
        every checkpoint written after rollout k holds version k (the learner's parameters at the start of update
        k + 1), whether written from a learner snapshot or from the live agent."""
        import torch

        from py_rl.cleanrl.cleanrl.async_schedule import params_digest
        dg = _digests(out)
        self.assertGreaterEqual(len(dg), 4, out[-3000:])
        self.assertEqual(sorted(dg), list(range(1, len(dg) + 1)))
        start = {i: ls for i, (_, _, ls) in dg.items()}
        for i, (_, acting, _) in dg.items():
            v = version_of(i)
            self.assertEqual(acting, start[v + 1], f"rollout {i}: acted with {acting}, version {v} is {start[v + 1]}")
        self.assertGreater(len(set(start.values())), len(dg) // 2)  # the updates really changed the parameters
        if run_dir is not None:
            it_of_step = {st: i for i, (st, _, _) in dg.items()}
            checked = 0
            for ck in glob.glob(os.path.join(run_dir, "model_checkpoint_*.cleanrl_model")):
                k = it_of_step[int(re.search(r"_(\d+)\.cleanrl_model$", ck).group(1))]
                if k + 1 in start:
                    sd = torch.load(ck, map_location="cpu", weights_only=False)
                    self.assertEqual(params_digest(sd), start[k + 1], f"checkpoint after rollout {k}")
                    checked += 1
            self.assertGreaterEqual(checked, 2)

    def _compare(self, dir_a, dir_b):
        from tools.batched.train_equivalence import compare_runs
        n, diffs = compare_runs(dir_a, dir_b, verbose=False)
        self.assertEqual(diffs, [], "\n".join(diffs[:20]))
        self.assertGreaterEqual(n, 100)

    def test_q1_k1_spelled_out_equals_async_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_t, dir_t = self._train(tmp, "dec_q1_thr", env=DIGEST_ENV,
                                       extra=["--rollout-queue", "1", "--actor-param-refresh-updates", "1"])
            out_s, dir_s = self._train(tmp, "dec_q1_ser", env=DIGEST_ENV, serial=True)  # today's reference, no flags
            self.assertNotIn("decoupled", out_t)
            self.assertIsNone(LAG.search(out_t))
            self._compare(dir_t, dir_s)
            # threaded and serial share the new bookkeeping, so also check --async-update's definition against the
            # networks themselves: rollout it acts with the parameters from before update it - 1 (version it - 2)
            for out in (out_t, out_s):
                self._assert_acting_versions(out, lambda i: max(0, i - 2))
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
            out_t, dir_t = self._train(tmp, "dec_q2_thr", env=DIGEST_ENV, args=args, extra=flags)
            out_s, dir_s = self._train(tmp, "dec_q2_ser", env=DIGEST_ENV, serial=True, args=args, extra=flags)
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
            # the gates above compare two runs of the same bookkeeping: check the versions on the networks too (the
            # acting copy held version acting_version(it), and the snapshot checkpoints hold their rollout's version)
            self._assert_acting_versions(out_t, lambda i: acting_version(i, 0, Q, K), run_dir=dir_t)
            meta = json.load(open(sorted(ckpts)[-1] + ".action_interface.json"))
            self.assertEqual(meta["training_async_update"], {"version": "async_update_v2_decoupled", "rollout_queue": Q,
                                                             "refresh_updates": K, "policy_lag_updates": Q + K - 1})

    def test_queue2_refresh_seconds(self):
        """--actor-param-refresh-seconds with --rollout-queue 2 (timing-dependent, no serial reference): the run
        completes, every update's behaviour copy is exact, and each rollout acted with the version its lag names
        (a refresh at nearly every boundary, so the lag stays <= Q)."""
        Q = 2
        flags = ["--rollout-queue", str(Q), "--actor-param-refresh-seconds", "0.001"]
        with tempfile.TemporaryDirectory() as tmp:
            out, run_dir = self._train(tmp, "dec_q2_t", env=DIGEST_ENV, args=_args(total=1024), extra=flags)
            self.assertIn("refreshed every 0.001 s", out)
            its = IT_LINE.findall(out)
            self.assertGreaterEqual(len(its), 7, out[-3000:])
            self.assertTrue(all(float(r) == 0.0 for _, _, _, r, _, _ in its), its)
            lags = {int(i): int(lg) for i, lg in LAG.findall(out)}
            self.assertEqual(sorted(lags), list(range(1, len(its) + 1)))
            self.assertTrue(all(lg <= Q for lg in lags.values()), lags)
            self._assert_acting_versions(out, lambda i: (i - 1) - lags[i])
            meta = json.load(open(sorted(glob.glob(os.path.join(run_dir, "model_checkpoint_*.cleanrl_model")))[-1]
                                  + ".action_interface.json"))
            self.assertEqual(meta["training_async_update"], {"version": "async_update_v2_decoupled", "rollout_queue": Q,
                                                             "refresh_seconds": 0.001, "policy_lag_updates": None})

    def test_queue3_sigterm_writes_owed_checkpoints(self):
        """SIGTERM with --rollout-queue 3 and a checkpoint due after every rollout: the handler waits for the updates
        in flight, writes the checkpoints that finished updates still owed (from their snapshots), then its own save.
        Every rollout up to the SIGTERM save's iteration has its checkpoint, each equal to the serial reference's.
        512-row rollouts and a 1-epoch update; the signal lands about 4 s into training, after update 1 finished and
        while update 2 runs (diagnostic Mac timing: windows 3-5 s all hit an owed checkpoint), and the test asserts
        that the handler really wrote one."""
        import signal
        import time

        import torch

        flags = ["--rollout-queue", "3", "--update-epochs", "1", "--num-minibatches", "1", "--rows-per-rollout", "512"]
        total = 4096
        with tempfile.TemporaryDirectory() as tmp:
            _o, ref = self._train(tmp, "dec_term_ref", serial=True, args=_args(total, save_frequency=1), extra=flags)
            p = subprocess.Popen(_cmd("dec_term", (), _args(total, save_frequency=1), extra=flags), cwd=tmp,
                                 env=_environ(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            lines = []
            try:
                for line in p.stdout:
                    lines.append(line)
                    if "decoupled" in line:  # printed just before training starts
                        break
                time.sleep(4.0)
                p.send_signal(signal.SIGTERM)
                rest, _ = p.communicate(timeout=300)
            finally:
                if p.poll() is None:
                    p.kill()
            out = "".join(lines) + rest
            self.assertEqual(p.returncode, 143, out[-3000:])
            self.assertNotIn("Traceback", out, out[-3000:])
            saved = re.findall(r"checkpoint_saved=\S+model_checkpoint_(\d+)\.cleanrl_model", out)
            run_dir = _run_dir(tmp, "dec_term")
            b = torch.load(_ckpt(run_dir, saved[-1]) + ".resume.pt", map_location="cpu", weights_only=False)
            self.assertEqual(b["reason"], "SIGTERM")
            n_done = int(b["iteration"])
            self.assertGreaterEqual(n_done, 2)
            steps = sorted(int(re.search(r"_(\d+)\.cleanrl_model$", c).group(1))
                           for c in glob.glob(os.path.join(run_dir, "model_checkpoint_*.cleanrl_model")))
            self.assertEqual(len(steps), n_done, (steps, out[-3000:]))  # none dropped
            for st in steps:
                _compare_ckpt(self, _ckpt(run_dir, st), _ckpt(ref, st), f"checkpoint at step {st} vs serial")
            owed = re.findall(r"\[RESUME\] SIGTERM: writing the checkpoint owed by update (\d+)", out)
            self.assertTrue(owed, "the SIGTERM landed where no finished update owed a checkpoint (timing): "
                            + out[-2000:])
            self.assertTrue(all(int(u) < n_done for u in owed), owed)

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
