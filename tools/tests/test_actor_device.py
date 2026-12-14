"""`ppo_batched.py --scheduler ragged --actor-device cpu` (CHANGELOG 150): the rollout's policy forwards run on a CPU
copy of the policy beside the simulator, the learner keeps its device to itself.

Gates (opt-in, about 6-8 minutes: POLYVISION_RUN_BATCHED_EQUIV=1 and an init checkpoint, runs/init/allfeat_1m or
POLYVISION_TEST_INIT=<.cleanrl_model>):
- (a) flag absent: the sidecar and resume bundle carry no actor_device key (prepare() records it only when given).
- (b) CPU learner: --actor-device cpu equals the run without the flag bitwise: every rollout's rows (digest from
  POLYVISION_RAGGED_ROLLOUT_DIGEST=1), every checkpoint (weights, critic, Adam, RNG states, scheduler counters) and
  every TensorBoard scalar but timings, with only the informational actor_device keys added to the sidecar and the
  bundle. Sync, --async-update under the serial reference (POLYVISION_RAGGED_ASYNC_SERIAL=1), and threaded
  --async-update (which must also overlap, and must refresh the actor from the learner thread's published copies:
  0 acting copies made on the main thread); the threaded run is compared with the serial one without the flag.
- (c) MPS learner (skipped without MPS): the first rollout's rows equal the all-CPU run's first rollout bitwise (the
  same initial parameters, the CPU actor's kernels); the learner's fp32 old-logprob recompute reports the CPU-vs-MPS
  difference (recompute_max) and it stays far below the tolerance.

The small tests (flag parsing, ActorCopies, cpu_state_dict, resume notes) always run.
"""
import glob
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

from tools.tests.test_ragged_trainer import ARGS as BASE_ARGS  # noqa: E402
from tools.tests.test_ragged_trainer import _env as base_env  # noqa: E402

RUN = os.environ.get("POLYVISION_RUN_BATCHED_EQUIV") == "1"
INIT = Path(os.environ.get("POLYVISION_TEST_INIT")
            or REPO / "runs" / "init" / "allfeat_1m" / "model_checkpoint_1000000.cleanrl_model")
PPO_BATCHED = str(REPO / "py_rl/cleanrl/cleanrl/ppo_batched.py")
SERIAL = "POLYVISION_RAGGED_ASYNC_SERIAL"
SEED = 30650
DIGEST_LINE = re.compile(r"\[RAGGED\] rollout_digest it=(\d+) rows=(\d+) digest=(\w+)")
IT_LINE = re.compile(r"\[RAGGED\] it=(\d+) .*recompute_max=(\S+)")
OVERLAP = re.compile(r" overlap_s=([0-9.]+)")
FALLBACKS = re.compile(r"actor-device cpu: (\d+) acting copies made on the main thread")
# the only differences --actor-device cpu may add: the informational option in the sidecar and the resume bundle
ALLOWED = re.compile(r"(action_interface\.training_batched_scheduler\.actor_device|"
                     r"resume\.extras\.batched\.actor_device): present in only one run$")


def _args(mps=False):
    a = list(BASE_ARGS)
    a[a.index("--init-from") + 1] = str(INIT)
    if mps:
        a.remove("--no-cuda")
        a.append("--mps")
    return a


def _have_mps():
    try:
        import torch
        return bool(torch.backends.mps.is_available())
    except Exception:
        return False


@unittest.skipUnless(RUN and INIT.exists(), "opt-in: POLYVISION_RUN_BATCHED_EQUIV=1 and an init checkpoint")
class ActorDeviceGateTest(unittest.TestCase):
    def _train(self, cwd, name, cpu_actor, async_mode=None, mps=False):
        cmd = [sys.executable, "-W", "ignore", "-u", PPO_BATCHED, "--scheduler", "ragged", "--slots", "8",
               "--rows-per-rollout", "128", *(["--actor-device", "cpu"] if cpu_actor else []), *_args(mps),
               *(["--async-update"] if async_mode else []), "--seed", str(SEED), "--exp-name", name]
        env = base_env()
        env["POLYVISION_RAGGED_ROLLOUT_DIGEST"] = "1"
        env.pop(SERIAL, None)
        if async_mode == "serial":
            env[SERIAL] = "1"
        p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout[-3000:] + p.stderr[-3000:])
        self.assertNotIn("Traceback", p.stdout + p.stderr)
        dirs = glob.glob(os.path.join(cwd, "runs", f"*__{name}__*"))
        self.assertEqual(len(dirs), 1, p.stdout[-2000:])
        if cpu_actor:
            self.assertIn("--actor-device cpu: rollout forwards on a CPU copy", p.stdout)
        return p.stdout, dirs[0]

    def _digests(self, out):
        d = DIGEST_LINE.findall(out)
        self.assertGreaterEqual(len(d), 4, out[-2000:])
        return d

    def _equal_runs(self, out_a, dir_a, out_b, dir_b):
        """b (--actor-device cpu) against a (no flag): rollouts, checkpoints, scalars bitwise; only the allowed keys
        may differ, and they must (the option is recorded)."""
        import json

        from tools.batched.train_equivalence import compare_runs
        self.assertEqual(self._digests(out_a), self._digests(out_b))
        n, diffs = compare_runs(dir_a, dir_b, verbose=False)
        self.assertGreaterEqual(n, 50)
        bad = [d for d in diffs if not ALLOWED.search(d)]
        self.assertEqual(bad, [], "\n".join(bad[:20]))
        self.assertTrue(any("training_batched_scheduler.actor_device" in d for d in diffs), diffs)
        # (a) the run without the flag records nothing about it
        ck = sorted(glob.glob(os.path.join(dir_a, "model_checkpoint_*.cleanrl_model")))
        self.assertTrue(ck)
        meta = json.load(open(ck[-1] + ".action_interface.json"))
        self.assertNotIn("actor_device", meta["training_batched_scheduler"])
        import torch
        bundle = torch.load(ck[-1] + ".resume.pt", map_location="cpu", weights_only=False)
        self.assertNotIn("actor_device", bundle["extras"]["batched"])
        meta_b = json.load(open(sorted(glob.glob(os.path.join(dir_b, "model_checkpoint_*.cleanrl_model")))[-1]
                                + ".action_interface.json"))
        self.assertEqual(meta_b["training_batched_scheduler"]["actor_device"], "cpu")

    def test_cpu_learner_sync_bitwise(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_a, dir_a = self._train(tmp, "ad_sync_off", False)
            out_b, dir_b = self._train(tmp, "ad_sync_cpu", True)
            self._equal_runs(out_a, dir_a, out_b, dir_b)
            self.assertNotIn("acting copies made on the main thread", out_b)  # sync: no async copies

    def test_cpu_learner_async_serial_and_threaded_bitwise(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_a, dir_a = self._train(tmp, "ad_ser_off", False, "serial")
            out_b, dir_b = self._train(tmp, "ad_ser_cpu", True, "serial")
            self.assertIn("serial reference", out_b)
            self._equal_runs(out_a, dir_a, out_b, dir_b)
            out_t, dir_t = self._train(tmp, "ad_thr_cpu", True, "threaded")
            self.assertNotIn("serial reference", out_t)
            self._equal_runs(out_a, dir_a, out_t, dir_t)
            ov = [float(x) for x in OVERLAP.findall(out_t)]
            self.assertGreaterEqual(len(ov), 4, out_t[-2000:])
            self.assertTrue(all(o > 0.0 for o in ov[:-1]), f"threaded updates did not overlap the next collect: {ov}")
            for out in (out_b, out_t):  # every refresh came from the learner thread's published CPU copy
                self.assertEqual(FALLBACKS.findall(out), ["0"], out[-1500:])

    @unittest.skipUnless(_have_mps(), "needs an MPS device")
    def test_mps_learner_first_rollout_matches_cpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_c, _ = self._train(tmp, "ad_cpu_ref", False)
            out_m, _ = self._train(tmp, "ad_mps_cpu", True, mps=True)
            self.assertIn("learner on mps", out_m)
            dc, dm = self._digests(out_c), self._digests(out_m)
            self.assertEqual(dc[0], dm[0])  # same initial parameters, same CPU kernels: the first rollout is bitwise
            rec = [float(r) for _, r in IT_LINE.findall(out_m)]
            self.assertTrue(rec, out_m[-2000:])
            print(f"[actor-device] MPS learner: recompute_max per update {rec}; later rollouts equal to the all-CPU "
                  f"run: {sum(a == b for a, b in zip(dc, dm))}/{len(dc)}", flush=True)
            tol = float(_args()[_args().index("--old-logprob-recompute-tol") + 1])
            self.assertTrue(all(r < tol for r in rec), rec)


class ActorDeviceFlagTest(unittest.TestCase):
    def _prepare(self, extra, scheduler="ragged"):
        from py_rl.cleanrl.cleanrl.ppo_batched import prepare
        saved = dict(os.environ)
        try:  # prepare() sets the options' environment variables; the batched package is combat-on-polybots only
            os.environ.update({"POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots"})
            return prepare(["--scheduler", scheduler, "--num-envs", "4", *extra])
        finally:
            os.environ.clear()
            os.environ.update(saved)

    def test_recorded_only_when_cpu(self):
        _, base = self._prepare([])
        _, learner = self._prepare(["--actor-device", "learner"])
        _, cpu = self._prepare(["--actor-device", "cpu"])
        self.assertNotIn("actor_device", base)
        self.assertEqual(base, learner)  # spelling out the default writes what no flag writes
        self.assertEqual(cpu, dict(base, actor_device="cpu"))
        with self.assertRaises(SystemExit):
            self._prepare(["--actor-device", "cpu"], scheduler="lockstep")
        with self.assertRaises(SystemExit):
            self._prepare(["--actor-device", "gpu"])

    def test_resume_records_and_reports(self):
        from py_rl.cleanrl.cleanrl import resume as R
        base = {"scheduler": "ragged", "slots": 8, "rows_per_rollout": 128, "rng": "counter"}
        self.assertNotIn("actor_device", R.batched_resume_opts(base))
        self.assertEqual(R.batched_resume_opts(dict(base, actor_device="cpu"))["actor_device"], "cpu")
        saved = R.batched_resume_opts(base)
        self.assertEqual(R.check_batched_resume_args(saved, base), [])
        notes = R.check_batched_resume_args(saved, dict(base, actor_device="cpu"))
        self.assertTrue(any(n.startswith("actor_device: 'learner' -> 'cpu'") for n in notes), notes)


class ActorCopiesTest(unittest.TestCase):
    def test_take_and_newest_only(self):
        from py_rl.cleanrl.cleanrl.ppo_ragged import ActorCopies
        c = ActorCopies()
        c.put(1, "a")
        c.put(2, "b")
        c.put(3, "c")
        self.assertEqual(c.take(2), "b")
        self.assertIsNone(c.take(1))  # older copies are dropped by a take
        self.assertEqual(c.take(3), "c")
        n = ActorCopies(newest_only=True)
        n.put(1, "a")
        n.put(2, "b")
        self.assertIsNone(n.take(1))
        self.assertEqual(n.take(2), "b")

    def test_cpu_state_dict_is_a_copy(self):
        import torch

        from py_rl.cleanrl.cleanrl.ppo_ragged import cpu_state_dict
        m = torch.nn.Linear(3, 2)
        sd = cpu_state_dict(m)
        self.assertTrue(all(torch.equal(sd[k], v) for k, v in m.state_dict().items()))
        with torch.no_grad():
            m.weight.add_(1.0)
        self.assertFalse(torch.equal(sd["weight"], m.weight))


if __name__ == "__main__":
    unittest.main()
