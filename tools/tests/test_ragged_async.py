"""`ppo_batched.py --scheduler ragged --async-update`: the update of rollout k overlaps the collection of rollout k+1
(policy lag 1, ppo.py's semantics), in a learner thread.

Gate: the threaded run is bitwise equal to the serial reference (POLYVISION_RAGGED_ASYNC_SERIAL=1: the same lag-1
schedule with the update inline in the main thread, which also checks that no collect draws from the python, numpy
or torch global RNG streams). Compared: every checkpoint (weights, privileged critic and PopArt, resume bundle with
Adam, RNG states and scheduler counters, sidecar) and every TensorBoard scalar except wall-clock timings
(tools/batched/train_equivalence.compare_runs). On the CPU with 1 shard, with 2 shards (fixed minibatches, padded
update rows; under POLYVISION_RAGGED_SHARD_BARRIER=1, without which no two sharded runs are reproducible), and all-on (--kernels all=vec --champion-batch pairsafe --snapshot-batch stacked --snapshot-pool,
POLYVISION_FAST_ENCODER_EXTRA=1) against the champion:sample opponent and against the snapshot-only league, 1 and 2
shards each. The 1-shard test also checks the lag-1 semantics themselves: the old-logprob recompute with
behaviour_net is exactly 0 (the stored logprobs come from the parameters behaviour_net holds), the first minibatch's
|log ratio| is noise for update 1 and large from update 2 on (the rollout was collected one update behind), and each
update's learning rate is the one the serial loop would set (by the step before its rollout).

Stop / SIGTERM: a threaded run stopped by the STOP file, and a 2-shard threaded run killed by SIGTERM mid-run, write a
checkpoint equal to the serial reference's checkpoint at the same step (weights, critic, Adam, RNG states; the
scheduler counters are left out: they are cached at the end of whichever collect last finished, and only have to move
forward). The SIGTERM test checks the handler really waited for an update in flight. The stopped run then resumes
under --async-update. Every gate also checks that each threaded update but the last ran while the next rollout was
being collected (overlap_s > 0; always 0 in the serial reference), so a change that serialised the threaded path
would fail instead of passing the comparison trivially.

Opt-in like the other trainer gates (about 2-3 minutes): POLYVISION_RUN_BATCHED_EQUIV=1, JDK 11 on PATH and
runs/init/allfeat_1m present; the champion tests need KEVINZ_CHAMPION_WEIGHTS. The small tests at the end (store
detachment, RNG check, torch RNG lock, old-logprob check on MPS, flag acceptance) always run.
"""
import glob
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.tests.test_ragged_trainer import ARGS as BASE_ARGS  # noqa: E402  (names only: nothing re-collected)
from tools.tests.test_ragged_trainer import _env as base_env  # noqa: E402

RUN = os.environ.get("POLYVISION_RUN_BATCHED_EQUIV") == "1"
CHAMPION = bool(os.environ.get("KEVINZ_CHAMPION_WEIGHTS"))
INIT = REPO / "runs" / "init" / "allfeat_1m" / "model_checkpoint_1000000.cleanrl_model"
PPO_BATCHED = str(REPO / "py_rl/cleanrl/cleanrl/ppo_batched.py")
SERIAL = "POLYVISION_RAGGED_ASYNC_SERIAL"
ALL_ON = ["--kernels", "all=vec", "--champion-batch", "pairsafe", "--snapshot-batch", "stacked", "--snapshot-pool"]
FE = {"POLYVISION_FAST_ENCODER_EXTRA": "1"}
SEED = 30630
# (it, global_step, rows, recompute_max, wait_s, overlap_s): the async fields end the line
IT_LINE = re.compile(r"\[RAGGED\] it=(\d+) global_step=(\d+) rows=(\d+) .*recompute_max=(\S+) wait_s=([0-9.]+) "
                     r"overlap_s=([0-9.]+)")
PATHS_LINE = re.compile(r"\[RAGGED\] batched paths: shard=(\d+) champion_states=(\d+) stacked_snapshot_decisions=(\d+) "
                        r"kernel_slots=(\d+) kernel_fallbacks=(\d+)")


def _args(total=None, save_frequency=None, drop_init=False):
    a = list(BASE_ARGS)
    if total is not None:
        a[a.index("--total-timesteps") + 1] = str(total)
    if save_frequency is not None:
        a[a.index("--save-frequency") + 1] = str(save_frequency)
    if drop_init:
        i = a.index("--init-from")
        del a[i:i + 2]
    return a


def _cmd(name, batched=(), args=None, extra=()):
    return [sys.executable, "-W", "ignore", "-u", PPO_BATCHED, "--scheduler", "ragged", "--slots", "8",
            "--rows-per-rollout", "128", *batched, *(args if args is not None else _args()), "--async-update",
            *extra, "--seed", str(SEED), "--exp-name", name]


def _environ(env=None, serial=False):
    e = base_env()
    e.update(env or {})
    # A sharded collect serves shards in reply-arrival order, so a 2-shard run is not reproducible run to run (sync
    # ragged included); the barrier makes it reproducible, so the threaded run can be compared with the serial one.
    # No effect with 1 shard.
    e["POLYVISION_RAGGED_SHARD_BARRIER"] = "1"
    e.pop(SERIAL, None)
    if serial:
        e[SERIAL] = "1"
    return e


def _run_dir(cwd, name):
    dirs = glob.glob(os.path.join(cwd, "runs", f"*__{name}__*"))
    return dirs[0] if len(dirs) == 1 else None


def _ckpt(run_dir, step):
    return os.path.join(run_dir, f"model_checkpoint_{int(step)}.cleanrl_model")


def _compare_ckpt(test, pa, pb, where):
    """Weights, critic and resume bundle of two checkpoints, bitwise, except the bundle's bookkeeping and the
    scheduler counters (see the module docstring)."""
    import torch

    from tools.batched.train_equivalence import RESUME_SKIP, _equal
    diffs = []
    _equal(torch.load(pa, map_location="cpu", weights_only=True), torch.load(pb, map_location="cpu", weights_only=True),
           "state_dict", diffs)
    _equal(torch.load(pa + ".privileged_critic.pt", map_location="cpu", weights_only=True),
           torch.load(pb + ".privileged_critic.pt", map_location="cpu", weights_only=True), "critic", diffs)
    ra = torch.load(pa + ".resume.pt", map_location="cpu", weights_only=False)
    rb = torch.load(pb + ".resume.pt", map_location="cpu", weights_only=False)
    for r in (ra, rb):
        r.get("extras", {}).pop("scheduler", None)
    _equal({k: v for k, v in ra.items() if k not in RESUME_SKIP}, {k: v for k, v in rb.items() if k not in RESUME_SKIP},
           "resume", diffs)
    test.assertEqual(diffs, [], where)


@unittest.skipUnless(RUN and INIT.exists(), "opt-in: POLYVISION_RUN_BATCHED_EQUIV=1 and the allfeat 1M checkpoint")
class RaggedAsyncGateTest(unittest.TestCase):
    def _train(self, cwd, name, batched=(), env=None, serial=False, args=None):
        p = subprocess.run(_cmd(name, batched, args), cwd=cwd, env=_environ(env, serial), capture_output=True,
                           text=True)
        self.assertEqual(p.returncode, 0, p.stdout[-3000:] + p.stderr[-3000:])
        self.assertNotIn("Traceback", p.stdout + p.stderr)
        run_dir = _run_dir(cwd, name)
        self.assertIsNotNone(run_dir, p.stdout[-2000:])
        return p.stdout, run_dir

    def _gate(self, batched=(), env=None, shards=1, paths=()):
        """Threaded vs serial reference, bitwise; returns (threaded stdout, threaded run dir)."""
        from tools.batched.train_equivalence import compare_runs

        with tempfile.TemporaryDirectory() as tmp:
            out_t, dir_t = self._train(tmp, "async_thr", batched, env)
            out_s, dir_s = self._train(tmp, "async_ser", batched, env, serial=True)
            self.assertIn("serial reference", out_s)
            self.assertNotIn("serial reference", out_t)
            its = IT_LINE.findall(out_t)
            self.assertEqual([int(i) for i, *_ in its], [1, 2, 3, 4], out_t[-3000:])
            self.assertTrue(all(float(r) == 0.0 for _, _, _, r, _, _ in its), its)  # behaviour_net: the acting weights
            its_s = IT_LINE.findall(out_s)
            self.assertEqual(len(its_s), 4, out_s[-3000:])
            # the comparison is only meaningful if the threaded updates really ran during the next collect: every
            # update but the last overlapped it (the serial reference never does)
            ov_t, ov_s = [float(o) for *_, o in its], [float(o) for *_, o in its_s]
            self.assertTrue(all(o > 0.0 for o in ov_t[:-1]), f"threaded updates did not overlap the next collect: {its}")
            self.assertEqual(ov_s, [0.0] * 4, its_s)
            n, diffs = compare_runs(dir_t, dir_s, verbose=False)
            self.assertEqual(diffs, [], "\n".join(diffs[:20]))
            self.assertGreaterEqual(n, 100)
            ckpts = sorted(glob.glob(os.path.join(dir_t, "model_checkpoint_*.cleanrl_model")))
            self.assertGreaterEqual(len(ckpts), 2, ckpts)  # a deferred periodic checkpoint and the final one
            meta = json.load(open(ckpts[-1] + ".action_interface.json"))
            self.assertEqual(meta["training_async_update"], {"version": "async_update_v1", "policy_lag_updates": 1})
            rep = PATHS_LINE.findall(out_t)
            self.assertEqual(len(rep), shards, out_t[-2000:])
            if "vec" in paths:
                self.assertTrue(all(int(k) > 0 and int(f) == 0 for *_, k, f in rep), rep)
            if "pairsafe" in paths:
                self.assertTrue(all(int(c) > 0 for _, c, *_ in rep), f"pairsafe did not run in every shard: {rep}")
            if "stacked" in paths:
                self.assertTrue(all(int(d) > 0 for _, _, d, *_ in rep), f"stacked snapshots did not run: {rep}")
            return out_t, dir_t, self._scalars(dir_t)

    @staticmethod
    def _scalars(run_dir):
        from tools.batched.train_equivalence import _scalars
        return _scalars(run_dir)

    def test_one_shard_and_lag_semantics(self):
        _out, _dir, sc = self._gate()
        lr = sc["losses/first_minibatch_abs_logratio"]
        self.assertLess(lr[0][1], 1e-4, lr)  # update 1: rollout 1 was collected with the weights being updated
        self.assertTrue(all(v > 1e-3 for _, v in lr[1:]), lr)  # updates 2+: one update behind
        steps = [s for s, _ in sc["charts/learning_rate"]]
        total, lr0 = float(_args()[_args().index("--total-timesteps") + 1]), 2.5e-4
        want = [np.float32((1.0 - prev / total) * lr0) for prev in [0] + steps[:-1]]
        self.assertEqual([np.float32(v) for _, v in sc["charts/learning_rate"]], want)

    def test_two_shards_fixed_minibatches_padded(self):
        self._gate(["--shards", "2", "--ragged-minibatch", "fixed", "--ragged-update-rows", "-1"], shards=2)

    @unittest.skipUnless(CHAMPION, "needs KEVINZ_CHAMPION_WEIGHTS")
    def test_all_on_champion_one_shard(self):
        self._gate(ALL_ON, dict(FE, POLYVISION_POLYBOTS_OPPONENT="champion_polybots:sample"), 1, ("vec", "pairsafe"))

    @unittest.skipUnless(CHAMPION, "needs KEVINZ_CHAMPION_WEIGHTS")
    def test_all_on_champion_two_shards(self):
        self._gate(["--shards", "2", *ALL_ON], dict(FE, POLYVISION_POLYBOTS_OPPONENT="champion_polybots:sample"), 2,
                   ("vec", "pairsafe"))

    def _league(self):
        # 20-turn games: the league snapshot (allfeat 1M) was trained at horizon 20 and is rejected otherwise
        from tools.tests.test_train_equivalence_m5h import league_env
        return dict(league_env(), POLYVISION_MAX_TURNS="20", **FE)

    @unittest.skipUnless(CHAMPION, "needs KEVINZ_CHAMPION_WEIGHTS (the pairsafe flag)")
    def test_all_on_league_one_shard(self):
        self._gate(ALL_ON, self._league(), 1, ("vec", "stacked"))

    @unittest.skipUnless(CHAMPION, "needs KEVINZ_CHAMPION_WEIGHTS (the pairsafe flag)")
    def test_all_on_league_two_shards(self):
        self._gate(["--shards", "2", *ALL_ON], self._league(), 2, ("vec", "stacked"))

    def _reference(self, tmp, batched, total):
        """The serial reference with a checkpoint after every update (save frequency 1)."""
        _out, run_dir = self._train(tmp, "async_ref", batched, serial=True, args=_args(total, save_frequency=1))
        return run_dir

    def _popen_until(self, cwd, name, batched, total, line_prefix):
        p = subprocess.Popen(_cmd(name, batched, _args(total, save_frequency=10**6)), cwd=cwd, env=_environ(),
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        lines = []
        for line in p.stdout:
            lines.append(line)
            if line.startswith(line_prefix):
                break
        return p, lines

    def test_stop_file_then_resume(self):
        import torch

        total = 1536
        with tempfile.TemporaryDirectory() as tmp:
            ref = self._reference(tmp, [], total)
            p, lines = self._popen_until(tmp, "async_stop", [], total, "[RAGGED] it=2 ")
            try:
                run_dir = _run_dir(tmp, "async_stop")
                Path(run_dir, "STOP").touch()
                rest, _ = p.communicate(timeout=300)
            finally:
                if p.poll() is None:
                    p.kill()
            out = "".join(lines) + rest
            self.assertEqual(p.returncode, 3, out[-3000:])  # resume.EXIT_STOPPED_EARLY
            m = re.search(r"\[RESUME\] stopped after iteration (\d+) at step (\d+) \(STOP file\)", out)
            self.assertIsNotNone(m, out[-3000:])
            it, step = int(m.group(1)), int(m.group(2))
            # the update of the stopping rollout finished first, and its line was printed
            self.assertIn(f"[RAGGED] it={it} global_step={step} ", out)
            ck = _ckpt(run_dir, step)
            b = torch.load(ck + ".resume.pt", map_location="cpu", weights_only=False)
            self.assertEqual((b["reason"], int(b["iteration"]), int(b["global_step"])), ("STOP file", it, step))
            _compare_ckpt(self, ck, _ckpt(ref, step), f"STOP checkpoint at step {step} vs the serial reference")
            ep = np.asarray(b["extras"]["scheduler"]["episode"])
            # resume, still under --async-update
            q = subprocess.run(_cmd("async_stop", [], _args(total, save_frequency=10**6, drop_init=True),
                                    extra=["--resume", run_dir]),
                               cwd=tmp, env=_environ(), capture_output=True, text=True)
            self.assertEqual(q.returncode, 0, q.stdout[-3000:] + q.stderr[-3000:])
            its = IT_LINE.findall(q.stdout)
            self.assertEqual(int(its[0][0]), it + 1, its)
            self.assertGreaterEqual(int(its[-1][1]), total)
            last = sorted(glob.glob(os.path.join(run_dir, "model_checkpoint_*.cleanrl_model")),
                          key=lambda s: int(re.search(r"_(\d+)\.cleanrl_model$", s).group(1)))[-1]
            meta = json.load(open(last + ".action_interface.json"))
            self.assertIn("training_async_update", meta)
            self.assertEqual(meta["resumed_from"]["global_step"], step)
            b2 = torch.load(last + ".resume.pt", map_location="cpu", weights_only=False)
            self.assertTrue((np.asarray(b2["extras"]["scheduler"]["episode"]) > ep).all())

    def test_sigterm_two_shards(self):
        import torch

        total, batched = 1536, ["--shards", "2"]
        with tempfile.TemporaryDirectory() as tmp:
            ref = self._reference(tmp, batched, total)
            p, lines = self._popen_until(tmp, "async_term", batched, total, "[RAGGED] it=3 ")
            try:
                # it=3's line is printed just before update 4 is submitted (it then runs for about 0.6-0.9 s):
                # land inside it, and check below that the handler really waited for an update in flight
                time.sleep(0.15)
                p.send_signal(signal.SIGTERM)
                rest, _ = p.communicate(timeout=300)
            finally:
                if p.poll() is None:
                    p.kill()
            out = "".join(lines) + rest
            self.assertEqual(p.returncode, 143, out[-3000:])
            self.assertIn("SIGTERM received", out)
            self.assertIn("[RESUME] SIGTERM: waiting for the update in flight", out, out[-3000:])
            self.assertNotIn("Traceback", out, out[-3000:])
            saved = re.findall(r"checkpoint_saved=\S+model_checkpoint_(\d+)\.cleanrl_model", out)
            self.assertTrue(saved, out[-3000:])
            step = int(saved[-1])
            run_dir = _run_dir(tmp, "async_term")
            b = torch.load(_ckpt(run_dir, step) + ".resume.pt", map_location="cpu", weights_only=False)
            self.assertEqual((b["reason"], int(b["global_step"])), ("SIGTERM", step))
            self.assertGreaterEqual(int(b["iteration"]), 3)
            _compare_ckpt(self, _ckpt(run_dir, step), _ckpt(ref, step),
                          f"SIGTERM checkpoint at step {step} vs the serial reference")


class StoreDetachTest(unittest.TestCase):
    """Always on: with own=True the update inputs survive the next collect reusing the RolloutStore."""

    def _store(self, rng, n=5, F=3):
        from py_rl.cleanrl.cleanrl.rollout_store import LearnerRows, RolloutStore

        st = RolloutStore(4, F, capacity=16)
        cnt = rng.integers(1, 4, size=n)
        off = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(cnt, out=off[1:])
        R = int(off[-1])
        gid = rng.integers(1, 50, size=R).astype(np.int32)
        z = np.zeros(n, dtype=np.int64)
        rows = LearnerRows(obs=rng.random((n, 4), dtype=np.float32), legal_offsets=off, legal_gid=gid,
                           legal_feats=rng.random((R, F), dtype=np.float32), selected_slot=z,
                           action=gid[off[:-1]].astype(np.int64), logprob=np.zeros(n, np.float32),
                           value=np.zeros(n, np.float32), done=np.zeros(n, bool), turn_count=z,
                           slot=np.arange(n), episode=z, decision=z, forward_group_id=np.zeros(n, np.int32),
                           group_width=np.full(n, 32, np.int16))
        idx = st.append(rows)
        st.set_reward(idx, np.ones(n), np.zeros(n, bool))
        return st

    def test_own_inputs_survive_store_reuse(self):
        import torch

        from py_rl.cleanrl.cleanrl.ppo_ragged import ragged_update_inputs
        args = SimpleNamespace(max_legal_actions=32, actor_mode="legal_features", gamma_per_turn=False, gamma=0.99,
                               gae_lambda=0.95)
        st = self._store(np.random.default_rng(1))
        batch = SimpleNamespace(store=st, boot_obs=np.zeros((5, 4), np.float32), boot_done=np.zeros(5, bool),
                                boot_priv=None)
        own = ragged_update_inputs(batch, torch.device("cpu"), args, 32, own=True)[6]
        shared = ragged_update_inputs(batch, torch.device("cpu"), args, 32)[6]
        rows = np.arange(5)
        want = [x.clone() for x in own.padded(rows, 32)]
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(want, shared.padded(rows, 32))))
        want_gid = own.slot_gid(np.zeros(5, dtype=np.int64)).copy()
        # the next collect: clear() and new rows written into the same arrays
        other = self._store(np.random.default_rng(2))
        st.clear()
        st.append(_rows_from(other))
        got = own.padded(rows, 32)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(want, got)), "own=True must not see the new rows")
        np.testing.assert_array_equal(own.slot_gid(np.zeros(5, dtype=np.int64)), want_gid)
        # the hazard own=True avoids: the shared (CPU) tensors now read the next rollout's legal rows
        self.assertFalse(all(torch.equal(a, b) for a, b in zip(want, shared.padded(rows, 32))))


def _rows_from(st):
    from py_rl.cleanrl.cleanrl.rollout_store import LearnerRows

    n = len(st)
    return LearnerRows(obs=st.obs[:n].copy(), legal_offsets=st.legal_offsets[:n + 1].copy(),
                       legal_gid=st.legal_gid[:st.r].copy(), legal_feats=st.legal_feats[:st.r].copy(),
                       selected_slot=st.col("selected_slot").copy(), action=st.col("action").copy(),
                       logprob=st.col("logprob").copy(), value=st.col("value").copy(), done=st.col("done").copy(),
                       turn_count=st.col("turn_count").copy(), slot=st.col("slot").copy(),
                       episode=st.col("episode").copy(), decision=st.col("decision").copy(),
                       forward_group_id=st.col("forward_group_id").copy(), group_width=st.col("group_width").copy())


class TorchRngLockTest(unittest.TestCase):
    """Always on: an in-process snapshot load (torch_rng_isolated) holds TORCH_RNG_LOCK for its whole save / restore,
    so the learner's critic re-init (which takes the same lock) can never be rewound by the restore."""

    def test_isolated_block_holds_the_lock(self):
        import threading

        import torch

        from unittest import mock

        with mock.patch.dict(os.environ, {"POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots"}):
            from pol_env.Tribes.py.batched.slot_machine import TORCH_RNG_LOCK, torch_rng_isolated
        got = []
        before = torch.get_rng_state()
        with torch_rng_isolated():
            torch.rand(3)
            t = threading.Thread(target=lambda: got.append(TORCH_RNG_LOCK.acquire(timeout=0.05)))
            t.start()
            t.join()
        self.assertEqual(got, [False])  # another thread could not take it inside the block
        self.assertTrue(torch.equal(torch.get_rng_state(), before))
        self.assertTrue(TORCH_RNG_LOCK.acquire(blocking=False))  # released on exit
        TORCH_RNG_LOCK.release()


class OldLogprobCheckDeviceTest(unittest.TestCase):
    """Always on (the MPS case where available): check_old_logprobs works on devices without float64."""

    def test_check_old_logprobs_cpu_and_mps(self):
        import torch

        from py_rl.cleanrl.cleanrl.ppo_update import check_old_logprobs
        a = torch.tensor([0.5, -1.25, 2.0], dtype=torch.float32)
        b = a + torch.tensor([0.0, 1e-3, -2e-3])
        want = check_old_logprobs(a, b, 1e-2)
        self.assertTrue(want.ok)
        self.assertAlmostEqual(want.max_abs_diff, 2e-3, places=6)
        if torch.backends.mps.is_available():
            got = check_old_logprobs(a.to("mps"), b.to("mps"), 1e-2)
            self.assertEqual((got.max_abs_diff, got.p999_abs_diff, got.ok), (want.max_abs_diff, want.p999_abs_diff,
                                                                             want.ok))


class GlobalRngCheckTest(unittest.TestCase):
    """Always on: the serial reference's check that a collect leaves the global RNG streams alone."""

    def test_detects_each_stream(self):
        import random

        import torch

        from py_rl.cleanrl.cleanrl.ppo_ragged import check_global_rngs_untouched, global_rng_states
        saved = global_rng_states()
        try:
            before = global_rng_states()
            check_global_rngs_untouched(before, "nothing")
            for name, draw in (("python random", random.random), ("numpy", np.random.rand),
                               ("torch", lambda: torch.rand(1))):
                before = global_rng_states()
                draw()
                with self.assertRaisesRegex(RuntimeError, name):
                    check_global_rngs_untouched(before, "a draw")
        finally:
            random.setstate(saved[0])
            np.random.set_state(saved[1])
            torch.set_rng_state(saved[2])


class AsyncFlagTest(unittest.TestCase):
    """Always on: --scheduler ragged no longer refuses --async-update."""

    def test_build_args_accepts_async_update(self):
        saved = dict(os.environ)
        os.environ.update({"POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots"})
        try:
            from py_rl.cleanrl.cleanrl.ppo_ragged import build_args
            args = build_args(["--num-envs", "8", "--async-update"])
            self.assertTrue(args.async_update)
            with self.assertRaises(SystemExit):
                build_args(["--num-envs", "8", "--teacher", "x"])
        finally:
            os.environ.clear()
            os.environ.update(saved)


if __name__ == "__main__":
    unittest.main()
