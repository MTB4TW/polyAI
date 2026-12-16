"""`ppo_batched.py --scheduler ragged --async-update --learner-uploads` (CHANGELOG 152): the main thread only gathers
the update inputs on the host (ppo_ragged.ragged_update_host); the learner job uploads them and builds the CSR legal
rows, the bootstraps and the GAE / V-trace closures (DeferredUpdateBatch.build -> ragged_update_device) on the learner
thread. Plumbing only: the same tensors in the same order, so everything is bitwise equal to the run without the flag.

Small tests (always run, no JVM):
- DeferredUpdateBatch.build() equals the UpdateBatch the main thread builds from ragged_update_inputs, tensor by
  tensor (R, boot, CSR legal rows densified at every width, forward groups, real_rows) and closure by closure
  (gae_fn and vtrace_fn on the same inputs), with and without the privileged observations, padding rows and V-trace;
  on the CPU and, when there is one, on MPS.
- One run_ppo_update from each is bitwise equal (parameters and every non-timing logged scalar).
- The host half survives the next collect: clearing and refilling the RolloutStore and overwriting the batch's
  bootstrap arrays after ragged_update_host leaves build()'s tensors unchanged.
- Flag parsing: recorded only when given, refused without the ragged scheduler.

Trainer gates (opt-in, about 4-6 minutes: POLYVISION_RUN_BATCHED_EQUIV=1 and an init checkpoint, runs/init/allfeat_1m
or POLYVISION_TEST_INIT=<.cleanrl_model>), on the CPU with POLYVISION_RAGGED_PARAM_DIGEST=1:
- threaded --learner-uploads, and the serial reference (POLYVISION_RAGGED_ASYNC_SERIAL=1) with the flag, both equal
  the serial reference without it: every checkpoint (weights, critic, Adam, RNG states, scheduler counters), every
  non-timing TensorBoard scalar and every update's acting / learner-start parameter digests; only the informational
  sidecar key training_batched_scheduler.learner_uploads differs. The threaded run must overlap (overlap_s > 0 for
  every update but the last) and print learner_inputs_s (the uploads really ran in the learner job).
- the same with --vtrace and --ragged-update-rows -1 (padding rows, fixed minibatches, the V-trace closure built on
  the learner thread).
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
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.tests.test_ragged_trainer import ARGS as BASE_ARGS  # noqa: E402
from tools.tests.test_ragged_trainer import _env as base_env  # noqa: E402

RUN = os.environ.get("POLYVISION_RUN_BATCHED_EQUIV") == "1"
INIT = Path(os.environ.get("POLYVISION_TEST_INIT")
            or REPO / "runs" / "init" / "allfeat_1m" / "model_checkpoint_1000000.cleanrl_model")
PPO_BATCHED = str(REPO / "py_rl/cleanrl/cleanrl/ppo_batched.py")
SERIAL = "POLYVISION_RAGGED_ASYNC_SERIAL"
DIGEST = "POLYVISION_RAGGED_PARAM_DIGEST"
SEED = 30660
IT_LINE = re.compile(r"\[RAGGED\] it=(\d+) global_step=(\d+) rows=(\d+) .* overlap_s=([0-9.]+)")
DIGESTS = re.compile(r"\[RAGGED\] it=(\d+) .* acting=(\w+) learner_start=(\w+)")
LEARNER_IN = re.compile(r" learner_inputs_s=([0-9.]+)")
ALLOWED = re.compile(r"action_interface\.training_batched_scheduler\.learner_uploads: present in only one run$")


def _have_mps():
    try:
        import torch
        return bool(torch.backends.mps.is_available())
    except Exception:
        return False


def _devices():
    import torch
    return [torch.device("cpu")] + ([torch.device("mps")] if _have_mps() else [])


def _eq(test, a, b, where):
    import torch
    if a is None or b is None:
        test.assertIs(a, b, where)
        return
    test.assertEqual(a.dtype, b.dtype, where)
    test.assertEqual(a.device, b.device, where)
    test.assertEqual(tuple(a.shape), tuple(b.shape), where)
    test.assertTrue(torch.equal(a.cpu(), b.cpu()), where)


def _built_pair(batch, device, args, pad_rows=0, vtrace_cfg=None, own=True):
    """(UpdateBatch as the main thread builds it, UpdateBatch from DeferredUpdateBatch.build) for one rollout."""
    from py_rl.cleanrl.cleanrl.ppo_ragged import (DeferredUpdateBatch, ragged_update_host, ragged_update_inputs,
                                                  ragged_vtrace_fn, ragged_vtrace_host)
    from py_rl.cleanrl.cleanrl.ppo_update import UpdateBatch

    R, boot, gae_fn, groups, B_buf, width, legal_csr, B = ragged_update_inputs(batch, device, args, 32,
                                                                               pad_rows=pad_rows, own=own)
    ref = UpdateBatch(R=R, boot=boot, it=3, rollout_step=B, teacher_coef_now=0.0, behaviour_net="agent",
                      gae_fn=gae_fn, forward_groups=groups, legal_csr=legal_csr, minibatch_indices="mb",
                      real_rows=B if B_buf != B else None)
    if vtrace_cfg is not None:
        ref.vtrace_fn = ragged_vtrace_fn(batch, device, args, vtrace_cfg, B, B_buf)
        ref.vtrace_ratio_target = vtrace_cfg["ratio"] == "target"
    h = ragged_update_host(batch, args, 32, pad_rows=pad_rows, own=True, own_boot=True)
    vh = ragged_vtrace_host(batch, h["n"]) if vtrace_cfg is not None else None
    d = DeferredUpdateBatch(h, args, 3, B, "agent", minibatch_indices="mb", vtrace_host=vh, vtrace_cfg=vtrace_cfg)
    return ref, d, (B_buf, width, B)


class DeferredBuildTest(unittest.TestCase):
    def _check(self, ref, got, args, device, seed=0):
        import torch
        for k in sorted(set(ref.R) | set(got.R)):
            if k == "legal_width":
                self.assertEqual(ref.R[k], got.R[k])
            else:
                _eq(self, ref.R[k], got.R[k], f"R[{k}]")
        for k in sorted(set(ref.boot) | set(got.boot)):
            _eq(self, ref.boot[k], got.boot[k], f"boot[{k}]")
        for x, y in zip(ref.forward_groups, got.forward_groups):
            np.testing.assert_array_equal(x, y)
        self.assertEqual((ref.it, ref.rollout_step, ref.teacher_coef_now, ref.behaviour_net, ref.minibatch_indices,
                          ref.real_rows, ref.vtrace_ratio_target),
                         (got.it, got.rollout_step, got.teacher_coef_now, got.behaviour_net, got.minibatch_indices,
                          got.real_rows, got.vtrace_ratio_target))
        a, b = ref.legal_csr, got.legal_csr
        np.testing.assert_array_equal(a.counts, b.counts)
        self.assertEqual((a.cap, a.nbytes()), (b.cap, b.nbytes()))
        B = int(ref.R["obs"].shape[0])
        rows = np.random.default_rng(seed).permutation(B)[: max(1, B // 2)]
        for k in (32, 64, 512):
            for x, y in zip(a.padded(rows, k), b.padded(rows, k)):
                _eq(self, x, y, f"legal_csr.padded(k={k})")
        np.testing.assert_array_equal(a.slot_gid(np.zeros(B, np.int64)), b.slot_gid(np.zeros(B, np.int64)))
        g = torch.Generator().manual_seed(seed)
        G = int(ref.boot["next_obs"].shape[0])
        rw, vl = torch.randn(B, 1, generator=g), torch.randn(B, 1, generator=g)
        dn = (torch.rand(B, 1, generator=g) < 0.1).float()
        nv, nd = torch.randn(G, generator=g), (torch.rand(G, generator=g) < 0.3).float()
        lr = torch.randn(B, 1, generator=g) * 0.1
        ins = [x.to(device) for x in (rw, vl, dn, ref.R["actions"].cpu(), nv, nd, lr)]
        for x, y in zip(ref.gae_fn(*ins[:6]), got.gae_fn(*ins[:6])):
            _eq(self, x, y, "gae_fn")
        if ref.vtrace_fn is not None:
            (a1, v1, l1), (a2, v2, l2) = ref.vtrace_fn(*ins), got.vtrace_fn(*ins)
            _eq(self, a1, a2, "vtrace adv")
            _eq(self, v1, v2, "vtrace vs")
            self.assertEqual(l1, l2)
        else:
            self.assertIsNone(got.vtrace_fn)

    def test_build_equals_main_thread_inputs(self):
        from tools.tests.test_ragged_update import _args, _rollout
        args = _args()
        args.gamma_per_turn = True
        for priv in (False, True):
            _agent, batch, _ = _rollout(seed=30660 + priv, priv=priv)
            n = len(batch.store.segment_order()[0])
            for device in _devices():
                for pad_rows, vt in ((0, None), (n + 7, None), (0, {"rho_bar": 1.0, "c_bar": 1.0, "ratio": "target"}),
                                     (n + 3, {"rho_bar": 0.9, "c_bar": 0.8, "ratio": "behaviour"})):
                    with self.subTest(priv=priv, device=str(device), pad=pad_rows, vtrace=vt is not None):
                        ref, d, (B_buf, width, B) = _built_pair(batch, device, args, pad_rows=pad_rows, vtrace_cfg=vt)
                        self.assertEqual((d.host["B"], d.host["width"], d.host["n"]), (B_buf, width, B))
                        from py_rl.cleanrl.cleanrl.ppo_ragged import csr_legal_host_nbytes
                        self.assertEqual(csr_legal_host_nbytes(d.host["legal_csr"]), ref.legal_csr.nbytes())
                        got = d.build(device)
                        self.assertIsNone(d.host)  # the host arrays are dropped once uploaded
                        with self.assertRaises(RuntimeError):
                            d.build(device)
                        self._check(ref, got, args, device)

    def test_update_bitwise(self):
        """One run_ppo_update from each (CPU, with and without the privileged critic): bitwise equal parameters and
        every non-timing logged scalar."""
        import torch

        from tools.batched.train_equivalence import TIMING_TAG
        from tools.tests.test_ragged_update import _args, _rollout, _update
        args = _args()
        for priv in (False, True):
            critic = None
            if priv:  # the trainer's configuration (as test_ragged_update's padded privileged-critic test)
                from py_rl.cleanrl.cleanrl.privileged_critic import PrivilegedCritic
                from py_rl.cleanrl.cleanrl.spatial_agent import observation_sizes
                ch, sc = observation_sizes()
                d = ch * 11 * 11 + sc
                agent, batch, _ = _rollout(seed=30666, B_target=60, d=d, priv=True)
                torch.manual_seed(30667)
                critic = PrivilegedCritic(d, norm_obs=False, hidden_channels=8)
                args = _args()
                args.privileged_critic, args.update_epochs = True, 2
            else:
                agent, batch, _ = _rollout(seed=30665)
            ref, d, (B_buf, width, B) = _built_pair(batch, torch.device("cpu"), args)
            got = d.build(torch.device("cpu"))
            out = []
            for ub in (ref, got):
                ag, logs = _update(agent, ub.R, ub.boot, ub.gae_fn, ub.forward_groups, B_buf, 512, args,
                                   legal_csr=ub.legal_csr, real_rows=ub.real_rows, critic=critic)
                out.append((ag, {k: v for k, v in logs.items() if not TIMING_TAG.search(k)}))
            (pa, la), (pb, lb) = out
            for (k, va), (_, vb) in zip(pa.state_dict().items(), pb.state_dict().items()):
                self.assertTrue(torch.equal(va, vb), k)
            if priv:
                for (k, va), (_, vb) in zip(pa.privileged_critic_after.state_dict().items(),
                                            pb.privileged_critic_after.state_dict().items()):
                    self.assertTrue(torch.equal(va, vb), k)
            self.assertEqual(la, lb)
            self.assertGreater(len(la), 10)

    def test_host_half_survives_store_reuse(self):
        import torch

        from py_rl.cleanrl.cleanrl.ppo_ragged import DeferredUpdateBatch, ragged_update_host
        from tools.tests.test_ragged_async import StoreDetachTest, _rows_from
        args = SimpleNamespace(max_legal_actions=32, actor_mode="legal_features", gamma_per_turn=False, gamma=0.99,
                               gae_lambda=0.95)
        mk = StoreDetachTest._store
        st = mk(None, np.random.default_rng(1))
        batch = SimpleNamespace(store=st, boot_obs=np.random.default_rng(3).random((5, 4), dtype=np.float32),
                                boot_done=np.zeros(5, bool), boot_priv=None)
        want = DeferredUpdateBatch(ragged_update_host(batch, args, 32, own=True, own_boot=True), args, 1, 5,
                                   None).build(torch.device("cpu"))
        d = DeferredUpdateBatch(ragged_update_host(batch, args, 32, own=True, own_boot=True), args, 1, 5, None)
        # the next collect runs before the learner job builds: the store is cleared and refilled, and the next
        # batch's arrays are written (here: the old batch's bootstrap arrays overwritten in place)
        other = mk(None, np.random.default_rng(2))
        st.clear()
        st.append(_rows_from(other))
        batch.boot_obs[:] = 7.0
        batch.boot_done[:] = True
        got = d.build(torch.device("cpu"))
        for k in want.R:
            if k != "legal_width":
                _eq(self, want.R[k], got.R[k], k)
        for k in want.boot:
            _eq(self, want.boot[k], got.boot[k], k)
        rows = np.arange(5)
        for x, y in zip(want.legal_csr.padded(rows, 32), got.legal_csr.padded(rows, 32)):
            _eq(self, x, y, "legal")


class LearnerUploadsFlagTest(unittest.TestCase):
    def _prepare(self, extra, scheduler="ragged"):
        from py_rl.cleanrl.cleanrl.ppo_batched import prepare
        saved = dict(os.environ)
        try:  # prepare() sets the options' environment variables; the batched package is combat-on-polybots only
            os.environ.update({"POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots"})
            return prepare(["--scheduler", scheduler, "--num-envs", "4", *extra])
        finally:
            os.environ.clear()
            os.environ.update(saved)

    def test_recorded_only_when_given(self):
        argv0, base = self._prepare([])
        argv1, on = self._prepare(["--learner-uploads"])
        self.assertNotIn("learner_uploads", base)
        self.assertEqual(on, dict(base, learner_uploads=True))
        self.assertEqual(argv0, argv1)
        with self.assertRaises(SystemExit):
            self._prepare(["--learner-uploads"], scheduler="lockstep")

    def test_not_a_resume_option(self):
        from py_rl.cleanrl.cleanrl import resume as R
        base = {"scheduler": "ragged", "slots": 8, "rows_per_rollout": 128, "rng": "counter"}
        self.assertEqual(R.batched_resume_opts(base), R.batched_resume_opts(dict(base, learner_uploads=True)))


@unittest.skipUnless(RUN and INIT.exists(), "opt-in: POLYVISION_RUN_BATCHED_EQUIV=1 and an init checkpoint")
class LearnerUploadsGateTest(unittest.TestCase):
    def _train(self, cwd, name, flag, serial, batched=()):
        a = list(BASE_ARGS)
        a[a.index("--init-from") + 1] = str(INIT)
        cmd = [sys.executable, "-W", "ignore", "-u", PPO_BATCHED, "--scheduler", "ragged", "--slots", "8",
               "--rows-per-rollout", "128", *batched, *(["--learner-uploads"] if flag else []), *a, "--async-update",
               "--seed", str(SEED), "--exp-name", name]
        env = base_env()
        env[DIGEST] = "1"
        env.pop(SERIAL, None)
        if serial:
            env[SERIAL] = "1"
        p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout[-3000:] + p.stderr[-3000:])
        self.assertNotIn("Traceback", p.stdout + p.stderr)
        dirs = glob.glob(os.path.join(cwd, "runs", f"*__{name}__*"))
        self.assertEqual(len(dirs), 1, p.stdout[-2000:])
        self.assertEqual("--learner-uploads: the update inputs" in p.stdout, flag)
        self.assertEqual("serial reference" in p.stdout, serial)
        return p.stdout, dirs[0]

    def _same(self, out_ref, dir_ref, out, d, flag):
        from tools.batched.train_equivalence import compare_runs
        dg_ref, dg = DIGESTS.findall(out_ref), DIGESTS.findall(out)
        self.assertGreaterEqual(len(dg_ref), 4, out_ref[-2000:])
        self.assertEqual(dg_ref, dg)
        n, diffs = compare_runs(dir_ref, d, verbose=False)
        self.assertGreaterEqual(n, 100)
        bad = [x for x in diffs if not ALLOWED.search(x)]
        self.assertEqual(bad, [], "\n".join(bad[:20]))
        ck = sorted(glob.glob(os.path.join(d, "model_checkpoint_*.cleanrl_model")))
        self.assertGreaterEqual(len(ck), 2, ck)
        meta = json.load(open(ck[-1] + ".action_interface.json"))
        self.assertEqual(meta["training_batched_scheduler"].get("learner_uploads"), True if flag else None)
        li = [float(x) for x in LEARNER_IN.findall(out)]
        self.assertEqual(len(li), len(dg) if flag else 0, out[-1500:])

    def _gate(self, batched=()):
        with tempfile.TemporaryDirectory() as tmp:
            out_r, dir_r = self._train(tmp, "lu_ser_off", False, True, batched)
            out_s, dir_s = self._train(tmp, "lu_ser_on", True, True, batched)
            self._same(out_r, dir_r, out_s, dir_s, True)
            out_t, dir_t = self._train(tmp, "lu_thr_on", True, False, batched)
            self._same(out_r, dir_r, out_t, dir_t, True)
            ov = [float(o) for *_, o in IT_LINE.findall(out_t)]
            self.assertGreaterEqual(len(ov), 4, out_t[-2000:])
            self.assertTrue(all(o > 0.0 for o in ov[:-1]), f"threaded updates did not overlap the next collect: {ov}")

    def test_threaded_and_serial_equal_reference(self):
        self._gate()

    def test_vtrace_padded_rows(self):
        self._gate(["--vtrace", "--ragged-update-rows", "-1"])


if __name__ == "__main__":
    unittest.main()
