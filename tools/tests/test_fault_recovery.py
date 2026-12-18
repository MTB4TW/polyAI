"""--fault-recovery (CHANGELOG 195, py_rl/cleanrl/cleanrl/fault_recovery.py), on the CPU with injected faults:
- off (the default): the same update as before, and the old hard errors;
- on, clean data: bitwise the same update as off;
- a glitched recompute that the CPU confirms is retried and the update goes ahead; one that fails again, or stored
  logprobs the CPU disagrees with, drop the batch and leave the weights untouched;
- non-finite parameters after the optimizer step are rolled back to the last-good copy (weights, Adam state, the
  current learning rate kept); K consecutive drops stop the run;
- rollout forwards with non-finite outputs or an exception are redone;
- tools/batched/resume_loop.py picks the newest finite checkpoint and rewrites the command.
No JVM, no GPU.
"""
import copy
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
TESTS = Path(__file__).resolve().parent
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

import test_ragged_update as TRU  # noqa: E402  (the synthetic ragged rollout and update harness)


def _inputs(seed=30031, mode="legacy"):
    import torch

    from py_rl.cleanrl.cleanrl.ppo_ragged import ragged_update_inputs

    agent, batch, _padded = TRU._rollout(seed=seed)
    args = TRU._args()
    args.old_logprob_recompute_mode = mode
    args.old_logprob_recompute_tol = 1e-4
    R, boot, gae_fn, groups, B, width, csr, _n = ragged_update_inputs(batch, torch.device("cpu"), args, 32)
    return agent, args, dict(R=R, boot=boot, gae_fn=gae_fn, groups=groups, B=B, width=width, csr=csr)


class _Glitchy:
    """A behaviour net whose get_action_and_value calls listed in `bad` (call order, shared by its copies) return
    shifted log-probabilities, or raise when `raise_on` holds the call index."""

    def __init__(self, net, bad=(), raise_on=(), calls=None):
        self.net, self.bad, self.raise_on = net, set(bad), set(raise_on)
        self.calls = calls if calls is not None else [0]

    # cpu_clone(module) needs parameters/buffers/deepcopy/to/train/training
    def parameters(self):
        return self.net.parameters()

    def buffers(self):
        return self.net.buffers()

    @property
    def training(self):
        return self.net.training

    def to(self, *a, **k):
        self.net.to(*a, **k)
        return self

    def train(self, mode=True):
        self.net.train(mode)
        return self

    def __deepcopy__(self, memo):
        return _Glitchy(copy.deepcopy(self.net, memo), self.bad, self.raise_on, self.calls)

    def get_action_and_value(self, *a, **k):
        i = self.calls[0]
        self.calls[0] += 1
        if i in self.raise_on:
            raise ValueError("legal action type id outside the network's 101 types (injected)")
        out = list(self.net.get_action_and_value(*a, **k))
        if i in self.bad:
            out[2] = out[2] + 5.0
        return tuple(out)


def _run(agent, args, inp, *, fault=None, behaviour=None, logprobs=None, opt_cls=None, seed=7, lr=1e-3):
    """One run_ppo_update like TRU._update, with an optional FaultRecovery, behaviour net, stored logprobs and
    optimizer class. Returns (agent after, logs, state)."""
    import torch

    from py_rl.cleanrl.cleanrl.ppo_ragged import minibatch_size_for
    from py_rl.cleanrl.cleanrl.ppo_update import UpdateBatch, UpdateState, run_ppo_update

    agent = copy.deepcopy(agent)
    opt = (opt_cls or torch.optim.Adam)(list(agent.parameters()), lr=lr, eps=1e-5)

    class _S:
        def scale(self, l):
            return l

        def unscale_(self, o):
            pass

        def step(self, o):
            o.step()

        def update(self):
            pass

    class _P:
        def add(self, *a):
            pass

    R = dict(inp["R"])
    if logprobs is not None:
        R["logprobs"] = logprobs
    obs_dim = int(R["obs"].shape[-1])
    non_critic = [p for n, p in agent.named_parameters() if ".critic." not in "." + n]
    st = UpdateState(agent=agent, optimizer=opt, device=torch.device("cpu"), obs_shape=(obs_dim,), action_shape=(),
                     action_n=TRU.N_ACT, legal_trim=32, grad_scaler=_S(), update_autocast_dtype=None,
                     non_critic_params=non_critic, profiler=_P(), fault=fault)
    a = copy.copy(args)
    B = inp["B"]
    a.num_steps, a.num_envs, a.batch_size, a.max_legal_actions = B, 1, B, inp["width"]
    a.minibatch_size = minibatch_size_for(B, 4)
    np.random.seed(seed)
    torch.manual_seed(seed)
    beh = behaviour(agent) if behaviour is not None else agent
    stats = run_ppo_update(st, UpdateBatch(R=R, boot=inp["boot"], it=1, rollout_step=B, teacher_coef_now=0.0,
                                           behaviour_net=beh, gae_fn=inp["gae_fn"], forward_groups=inp["groups"],
                                           legal_csr=inp["csr"]), a)
    return agent, dict(stats.logs), st


def _same_params(tc, a, b):
    import torch
    for (k, va), (_, vb) in zip(a.state_dict().items(), b.state_dict().items()):
        tc.assertTrue(torch.equal(va, vb), k)


class UpdateRecoveryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent, cls.args, cls.inp = _inputs()
        cls.ref_agent, cls.ref_logs, _ = _run(cls.agent, cls.args, cls.inp)

    def _fr(self, k=5):
        from py_rl.cleanrl.cleanrl.fault_recovery import FaultRecovery
        return FaultRecovery(k)

    def test_default_off_unchanged(self):
        self.assertFalse(self.args.fault_recovery)
        self.assertEqual(self.args.fault_max_dropped_batches, 5)
        bad = self.inp["R"]["logprobs"] + 1.0
        with self.assertRaises(RuntimeError) as cm:
            _run(self.agent, self.args, self.inp, logprobs=bad)
        self.assertNotIn("BatchDropped", type(cm.exception).__name__)
        self.assertNotIn("fault/update_skipped", self.ref_logs)

    def test_on_clean_is_bitwise_same(self):
        fr = self._fr()
        ag, logs, _ = _run(self.agent, self.args, self.inp, fault=fr)
        _same_params(self, self.ref_agent, ag)
        for k in ("losses/policy_loss", "losses/value_loss", "losses/approx_kl"):
            self.assertEqual(self.ref_logs[k], logs[k], k)
        self.assertEqual(logs["fault/update_skipped"], 0.0)
        self.assertEqual(sum(fr.counts.values()), 0)

    def test_corrupt_rollout_dropped(self):
        fr = self._fr()
        bad = self.inp["R"]["logprobs"].clone()
        bad[3] += 2.0
        ag, logs, _ = _run(self.agent, self.args, self.inp, fault=fr, logprobs=bad)
        _same_params(self, self.agent, ag)
        self.assertEqual(fr.counts["batch_dropped"], 1)
        self.assertEqual(fr.counts["recompute_retry"], 0)
        self.assertEqual(logs["fault/update_skipped"], 1.0)
        self.assertEqual(logs["losses/epochs_completed"], 0.0)

    def test_gpu_glitch_retried(self):
        for kw in ({"bad": {0}}, {"raise_on": {0}}):
            fr = self._fr()
            ag, logs, _ = _run(self.agent, self.args, self.inp, fault=fr,
                               behaviour=lambda net, kw=kw: _Glitchy(net, **kw))
            self.assertEqual(fr.counts["recompute_retry"], 1, kw)
            self.assertEqual(fr.counts["batch_dropped"], 0, kw)
            _same_params(self, self.ref_agent, ag)
            self.assertEqual(logs["fault/update_skipped"], 0.0)

    def test_gpu_glitch_twice_dropped(self):
        fr = self._fr()
        calls = [0]
        n_chunks = len(range(0, self.inp["B"], max(1, int(_mb(self.inp["B"])))))
        # first pass: chunk 0 bad; call n_chunks = the CPU check (clean); call n_chunks + 1 = the retry (bad again)
        ag, logs, _ = _run(self.agent, self.args, self.inp, fault=fr,
                           behaviour=lambda net: _Glitchy(net, bad={0, n_chunks + 1}, calls=calls))
        self.assertEqual(calls[0], n_chunks + 2)
        self.assertEqual(fr.counts["batch_dropped"], 1)
        self.assertEqual(fr.counts["recompute_retry"], 0)
        _same_params(self, self.agent, ag)

    def test_nan_params_restored(self):
        import torch

        n_steps = int(self.args.update_epochs) * int(self.args.num_minibatches)
        for when in ("first", "last"):  # first: later forwards raise; last: caught by the finite check
            class NaNAdam(torch.optim.Adam):
                k = 0

                def step(self, *a, **kw):
                    r = super().step(*a, **kw)
                    NaNAdam.k += 1
                    if when == "first" or NaNAdam.k == n_steps:
                        with torch.no_grad():
                            self.param_groups[0]["params"][0].view(-1)[0] = float("nan")
                    return r

            fr = self._fr()
            ag, logs, st = _run(self.agent, self.args, self.inp, fault=fr, opt_cls=NaNAdam, lr=3e-4)
            if when == "last":
                self.assertEqual(NaNAdam.k, n_steps)
            else:  # the run raised part-way through the epochs
                self.assertLess(NaNAdam.k, n_steps)
            _same_params(self, self.agent, ag)
            self.assertEqual(fr.counts["param_restore"], 1)
            self.assertEqual(fr.counts["batch_dropped"], 1)
            self.assertEqual(len(st.optimizer.state), 0)  # Adam state back to the (empty) last-good one
            # the rate the update set (--anneal-lr, it=1: the full rate), not the last-good copy's 3e-4
            self.assertEqual(st.optimizer.param_groups[0]["lr"], self.args.learning_rate)
            self.assertTrue(fr.state_finite(st))

    def test_consecutive_drops_abort(self):
        from py_rl.cleanrl.cleanrl.fault_recovery import FaultAbort

        fr = self._fr(k=2)
        bad = self.inp["R"]["logprobs"] + 1.0
        _run(self.agent, self.args, self.inp, fault=fr, logprobs=bad)
        with self.assertRaises(FaultAbort):
            _run(self.agent, self.args, self.inp, fault=fr, logprobs=bad)
        fr2 = self._fr(k=2)  # a good update in between resets the count
        _run(self.agent, self.args, self.inp, fault=fr2, logprobs=bad)
        _run(self.agent, self.args, self.inp, fault=fr2)
        self.assertEqual(fr2.consecutive_dropped, 0)
        _run(self.agent, self.args, self.inp, fault=fr2, logprobs=bad)
        self.assertEqual(fr2.consecutive_dropped, 1)

    def test_index_error_in_update_restored(self):
        """An IndexError (garbage ids indexing out of range on the CPU) inside the epochs is a fault too."""
        import torch

        class IdxAdam(torch.optim.Adam):
            k = 0

            def step(self, *a, **kw):
                r = super().step(*a, **kw)
                IdxAdam.k += 1
                if IdxAdam.k == 2:
                    raise IndexError("index 1099511627776 is out of bounds (injected)")
                return r

        fr = self._fr()
        ag, logs, st = _run(self.agent, self.args, self.inp, fault=fr, opt_cls=IdxAdam)
        _same_params(self, self.agent, ag)
        self.assertEqual(fr.counts["param_restore"], 1)
        self.assertEqual(logs["fault/update_skipped"], 1.0)

    def test_restore_brings_back_side_state(self):
        """The grad scaler, the flat-critic guard counter and the critic re-init count are part of the last-good copy."""
        import types

        import torch

        from py_rl.cleanrl.cleanrl.fault_recovery import FaultRecovery

        class Scaler:
            def __init__(self):
                self.s = {"scale": 1024.0}

            def state_dict(self):
                return dict(self.s)

            def load_state_dict(self, d):
                self.s = dict(d)

        net = torch.nn.Linear(3, 2)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        guard = types.SimpleNamespace(flat_updates=2)
        st = types.SimpleNamespace(agent=net, optimizer=opt, privileged_critic=None, grad_scaler=Scaler(),
                                   privileged_critic_guard=guard, privileged_critic_reinits=1)
        fr = FaultRecovery()
        fr.remember(st)
        net(torch.ones(1, 3)).sum().backward()
        opt.step()
        st.grad_scaler.s["scale"] = 0.5
        guard.flat_updates, st.privileged_critic_reinits = 7, 3
        opt.param_groups[0]["lr"] = 5e-4
        fr.restore(st)
        self.assertEqual(st.grad_scaler.s["scale"], 1024.0)
        self.assertEqual(guard.flat_updates, 2)
        self.assertEqual(st.privileged_critic_reinits, 1)
        self.assertEqual(len(opt.state), 0)
        self.assertEqual(opt.param_groups[0]["lr"], 5e-4)

    def test_restore_that_does_not_land_aborts(self):
        """A restore whose device copy is dropped (read back differs) must not be taken as done."""
        import types

        import torch

        from py_rl.cleanrl.cleanrl.fault_recovery import FaultAbort, FaultRecovery

        net = torch.nn.Linear(3, 2)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        st = types.SimpleNamespace(agent=net, optimizer=opt, privileged_critic=None, grad_scaler=None)
        fr = FaultRecovery()
        fr.remember(st)
        with torch.no_grad():
            net.weight.add_(1.0)
        net.load_state_dict = lambda sd, *a, **k: None  # the copy to the device "dropped"
        with self.assertRaises(FaultAbort):
            fr.restore(st)

    def test_inconsistent_snapshot_keeps_previous(self):
        import types

        import torch

        from py_rl.cleanrl.cleanrl.fault_recovery import FaultAbort, FaultRecovery

        net = torch.nn.Linear(3, 2)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        st = types.SimpleNamespace(agent=net, optimizer=opt, privileged_critic=None, grad_scaler=None)
        fr = FaultRecovery()
        fr._matches = lambda state, good: False
        with self.assertRaises(FaultAbort):  # no consistent first copy: nothing to fall back to
            fr.remember(st)
        fr2 = FaultRecovery()
        fr2.remember(st)
        w0 = net.weight.detach().clone()
        with torch.no_grad():
            net.weight.add_(1.0)
        fr2._matches = lambda state, good: False
        fr2.remember(st)  # read back differently twice: the previous copy stays
        self.assertEqual(fr2.counts["snapshot_mismatch"], 1)
        self.assertTrue(torch.equal(fr2._good["agent"]["weight"], w0))

    def test_grouped_mode_drops(self):
        agent, args, inp = _inputs(mode="grouped")
        from py_rl.cleanrl.cleanrl.fault_recovery import FaultRecovery
        fr = FaultRecovery(5)
        bad = inp["R"]["logprobs"] + 1.0
        ag, logs, _ = _run(agent, args, inp, fault=fr, logprobs=bad)
        _same_params(self, agent, ag)
        self.assertEqual(fr.counts["batch_dropped"], 1)


def _mb(B):
    from py_rl.cleanrl.cleanrl.ppo_ragged import minibatch_size_for
    return minibatch_size_for(B, 4)


class HelpersTest(unittest.TestCase):
    def test_cpu_clone_and_finite(self):
        import torch

        from py_rl.cleanrl.cleanrl.fault_recovery import cpu_clone, tensors_finite
        net = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.BatchNorm1d(4))
        net.eval()
        c = cpu_clone(net)
        self.assertFalse(c.training)
        for (k, a), (_, b) in zip(net.state_dict().items(), c.state_dict().items()):
            self.assertTrue(torch.equal(a, b), k)
            self.assertNotEqual(a.data_ptr(), b.data_ptr(), k)
        self.assertTrue(tensors_finite(net.parameters()))
        with torch.no_grad():
            net[0].weight[0, 0] = float("inf")
        self.assertFalse(tensors_finite(net.parameters()))
        self.assertTrue(tensors_finite(c.parameters()))
        self.assertTrue(tensors_finite([]))

    def test_finite_mixed_devices(self):
        """CHANGELOG 196: parameters on the device with Adam's 0-dim CPU `step` counters (a torch.stack of that mix
        segfaulted the MPS driver). On a CPU-only machine both halves are CPU tensors; on a Mac with MPS the device
        half is real."""
        import torch

        from py_rl.cleanrl.cleanrl.fault_recovery import tensors_finite
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        ts = [torch.randn(8, 8, device=dev) for _ in range(50)] + [torch.tensor(3.0) for _ in range(50)]
        self.assertTrue(tensors_finite(ts))
        ts[3][0, 0] = float("nan")
        self.assertFalse(tensors_finite(ts))
        ts[3][0, 0] = 1.0
        self.assertTrue(tensors_finite(ts))
        ts[-1] = torch.tensor(float("inf"))
        self.assertFalse(tensors_finite(ts))


class RolloutRetryTest(unittest.TestCase):
    def _policy(self, agent, fault):
        import torch

        from py_rl.cleanrl.cleanrl.batched_sampler import TorchRowPolicy

        def sampler(logits, valid, slot, episode, decision):
            return torch.where(valid, logits, torch.full_like(logits, -1e9)).argmax(1).numpy()

        p = TorchRowPolicy(agent, "cpu", sampler, features=True)
        p.fault = fault
        return p

    def _rows(self, L=5, K=32, seed=3):
        rng = np.random.default_rng(seed)
        obs = rng.normal(size=(L, TRU.D)).astype(np.float32)
        ids = np.sort(rng.choice(TRU.N_ACT, size=(L, K)), axis=1).astype(np.int64)
        valid = np.ones((L, K), bool)
        valid[:, 20:] = False
        feats = rng.normal(size=(L, K, TRU.F)).astype(np.float32)
        keys = (np.arange(L), np.zeros(L), np.zeros(L))
        return obs, (ids, valid, feats), keys

    def test_nan_then_ok(self):
        import torch

        from py_rl.cleanrl.cleanrl.fault_recovery import FaultRecovery
        agent, _b, _p = TRU._rollout(seed=30032, B_target=8)
        obs, legal, keys = self._rows()
        ref = self._policy(agent, None)(obs, legal, keys)

        class Flaky(torch.nn.Module):
            def __init__(self, net, mode):
                super().__init__()
                self.net, self.mode, self.n = net, mode, [0]

            def get_action_and_value(self, *a, **k):
                self.n[0] += 1
                if self.n[0] == 1:
                    if self.mode == "raise":
                        raise ValueError("legal action type id outside the network's 101 types (injected)")
                    out = list(self.net.get_action_and_value(*a, **k))
                    out[4] = out[4] * float("nan")
                    return tuple(out)
                return self.net.get_action_and_value(*a, **k)

        for mode in ("nan", "raise"):
            fr = FaultRecovery()
            got = self._policy(Flaky(agent, mode), fr)(obs, legal, keys)
            for r, g in zip(ref, got):
                np.testing.assert_array_equal(r, g)
            self.assertEqual(fr.counts["inference_retry"], 1, mode)

    def test_outputs_check_legal_slots(self):
        from py_rl.cleanrl.cleanrl.batched_sampler import _act_outputs_bad
        ids = np.array([[5, 9, 0], [7, 8, 0]])
        valid = np.array([[True, True, False], [True, False, False]])
        lp, v = np.array([-0.1, -0.2], np.float32), np.zeros(2, np.float32)
        self.assertIsNone(_act_outputs_bad((np.array([1, 0]), np.array([9, 7]), lp, v), ids, valid))
        self.assertIn("invalid", _act_outputs_bad((np.array([1, 1]), np.array([9, 8]), lp, v), ids, valid))
        self.assertIn("global id", _act_outputs_bad((np.array([1, 0]), np.array([9, 8]), lp, v), ids, valid))
        self.assertIn("width", _act_outputs_bad((np.array([3, 0]), np.array([9, 7]), lp, v), ids, valid))
        self.assertIsNone(_act_outputs_bad((np.array([3, 0]), np.array([9, 7]), lp, v)))  # no rows: not checked

    def test_off_unchanged(self):
        agent, _b, _p = TRU._rollout(seed=30032, B_target=8)
        obs, legal, keys = self._rows()
        a = self._policy(agent, None)(obs, legal, keys)
        from py_rl.cleanrl.cleanrl.fault_recovery import FaultRecovery
        b = self._policy(agent, FaultRecovery())(obs, legal, keys)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)


class ResumeLoopTest(unittest.TestCase):
    def test_newest_valid_checkpoint_and_argv(self):
        import torch

        from tools.batched import resume_loop as RL
        with tempfile.TemporaryDirectory() as d:
            for step, val in ((100, 1.0), (200, 2.0), (300, float("nan"))):
                p = Path(d) / f"model_checkpoint_{step}.cleanrl_model"
                torch.save({"w": torch.full((3,), val)}, p)
                torch.save({}, str(p) + ".resume.pt")
            torch.save({"w": torch.ones(2)}, Path(d) / "model_checkpoint_400.cleanrl_model")  # no resume bundle
            path, step = RL.newest_valid_checkpoint(d)
            self.assertEqual(step, 200)
            torch.save({"v": torch.tensor([float("inf")])}, path + ".privileged_critic.pt")
            self.assertEqual(RL.newest_valid_checkpoint(d)[1], 100)
        argv = ["x.py", "--init-from", "a.cleanrl_model", "--seed", "1000001", "--total-timesteps", "9"]
        self.assertEqual(RL.resume_argv(argv, "c.cleanrl_model"),
                         ["x.py", "--seed", "1000001", "--total-timesteps", "9", "--resume", "c.cleanrl_model"])
        self.assertEqual(RL.insert_trainer_flags(argv, ["--fault-recovery"])[-3:],
                         ["--fault-recovery", "--total-timesteps", "9"])
        self.assertEqual(RL.split_argv(["--run", "r", "--", "--name", "n", "--", "--x"]),
                         (["--run", "r"], ["--name", "n", "--", "--x"]))

    def test_bundle_with_nonfinite_adam_skipped(self):
        import torch

        from tools.batched import resume_loop as RL
        with tempfile.TemporaryDirectory() as d:
            for step, val in ((100, 1.0), (200, float("nan"))):
                p = Path(d) / f"model_checkpoint_{step}.cleanrl_model"
                torch.save({"w": torch.ones(3)}, p)
                torch.save({"optimizer": {"state": {0: {"exp_avg": torch.full((3,), val)}}}}, str(p) + ".resume.pt")
            self.assertEqual(RL.newest_valid_checkpoint(d)[1], 100)
            (Path(d) / "model_checkpoint_100.cleanrl_model.resume.pt").write_bytes(b"cut short")
            self.assertEqual(RL.newest_valid_checkpoint(d), (None, None))

    def test_loop_gives_up_without_progress(self):
        """A trainer that keeps crashing before its next checkpoint: the loop stops after --max-no-progress."""
        import torch

        from tools.batched import resume_loop as RL
        with tempfile.TemporaryDirectory() as d:
            run = (Path(d) / "run").resolve()
            run.mkdir()
            p = run / "model_checkpoint_50.cleanrl_model"
            torch.save({"w": torch.ones(2)}, p)
            torch.save({}, str(p) + ".resume.pt")
            fake = Path(d) / "crash.py"
            fake.write_text("import sys\nsys.exit(1)\n")
            log = Path(d) / "loop.log"
            rc = RL.main(["--trainer", "--delay", "0", "--max-restarts", "20", "--max-no-progress", "2",
                          "--log", str(log), "--", str(fake), "--resume", str(run), "--total-timesteps", "100"])
            self.assertEqual(rc, 1)
            text = log.read_text()
            self.assertIn("without a newer checkpoint", text)
            self.assertIn("restart 2/20", text)
            self.assertNotIn("restart 3/20", text)

    def test_loop_restarts_from_checkpoint(self):
        """--trainer mode with a fake trainer: it saves a checkpoint and crashes, then is resumed and finishes."""
        import torch

        from tools.batched import resume_loop as RL
        with tempfile.TemporaryDirectory() as d:
            run = (Path(d) / "run").resolve()
            run.mkdir()
            fake = Path(d) / "fake_trainer.py"
            fake.write_text(
                "import sys, torch\n"
                "from pathlib import Path\n"
                f"run = Path({str(run)!r})\n"
                "log = run / 'argv.txt'\n"
                "log.write_text(log.read_text() + ' '.join(sys.argv[1:]) + '\\n' if log.exists() else "
                "' '.join(sys.argv[1:]) + '\\n')\n"
                "if '--resume' in sys.argv:\n"
                "    sys.exit(0)\n"
                "p = run / 'model_checkpoint_50.cleanrl_model'\n"
                "torch.save({'w': torch.ones(2)}, p)\n"
                "torch.save({}, str(p) + '.resume.pt')\n"
                "print('checkpoint_saved=' + str(p), flush=True)\n"
                "sys.exit(1)\n")
            log = Path(d) / "loop.log"
            rc = RL.main(["--trainer", "--delay", "0", "--max-restarts", "2", "--fault-recovery", "--log", str(log),
                          "--", str(fake), "--init-from", "x.cleanrl_model", "--total-timesteps", "100"])
            self.assertEqual(rc, 0)
            calls = (run / "argv.txt").read_text().splitlines()
            self.assertEqual(len(calls), 2)
            self.assertIn("--init-from x.cleanrl_model", calls[0])
            self.assertIn("--fault-recovery", calls[0])
            self.assertNotIn("--init-from", calls[1])
            self.assertTrue(calls[1].endswith("--resume " + str(run / "model_checkpoint_50.cleanrl_model")))
            text = log.read_text()
            self.assertIn("restart 1/2", text)
            self.assertIn("trainer finished", text)


class TrainerEndToEndTest(unittest.TestCase):
    """Opt-in like the other trainer gates (POLYVISION_RUN_BATCHED_EQUIV=1, a JDK, runs/init/allfeat_1m): the real
    ragged trainer (--async-update, CPU) with --fault-recovery on a clean run is bitwise the run without it (weights,
    critic, resume bundles, scalars), and prints its fault counters."""

    def test_flag_on_clean_run_is_bitwise_same(self):
        import os
        import subprocess

        import test_ragged_async as TRA
        if not (TRA.RUN and TRA.INIT.exists()):
            self.skipTest("opt-in: POLYVISION_RUN_BATCHED_EQUIV=1 and the allfeat 1M checkpoint")
        from tools.batched.train_equivalence import compare_runs

        with tempfile.TemporaryDirectory() as tmp:
            outs = {}
            for name, extra in (("fr_off", ()), ("fr_on", ("--fault-recovery",))):
                p = subprocess.run(TRA._cmd(name, extra=extra), cwd=tmp, env=TRA._environ(), capture_output=True,
                                   text=True)
                self.assertEqual(p.returncode, 0, p.stdout[-3000:] + p.stderr[-3000:])
                self.assertNotIn("Traceback", p.stdout + p.stderr)
                outs[name] = (p.stdout, TRA._run_dir(tmp, name))
            out_on = outs["fr_on"][0]
            self.assertIn("[FAULT] --fault-recovery on", out_on)
            self.assertIn("faults=retry:0,drop:0,restore:0,infer:0", out_on)
            self.assertNotIn("faults=", outs["fr_off"][0])
            n, diffs = compare_runs(outs["fr_on"][1], outs["fr_off"][1], verbose=False, ignore_tags=r"^fault/")
            diffs = [d for d in diffs if "fault" not in d]  # the flag itself (bundle args) and its counters
            self.assertEqual(diffs, [], "\n".join(diffs[:20]))
            self.assertGreaterEqual(n, 100)
            ckpts = sorted(os.listdir(outs["fr_on"][1]))
            self.assertTrue(any(c.endswith(".resume.pt") for c in ckpts), ckpts)


if __name__ == "__main__":
    unittest.main()
