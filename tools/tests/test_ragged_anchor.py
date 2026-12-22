"""--teacher checkpoint:PATH under --scheduler ragged (CHANGELOG 160; anchor_kl.py, ppo_ragged.py).

Gates (no JVM: the synthetic ragged rollout of test_ragged_update.py):
- the coefficient follows teacher_kickstart.teacher_coef_at by step (equal to it when every rollout has B rows) and
  continues from a restored step;
- build_args accepts --teacher checkpoint:PATH and still refuses the env-side kickstart teacher;
- on the ragged CSR update the anchor term with coefficient 0 (or no anchor) trains bitwise like no anchor, an anchor
  equal to the policy gives KL 0 before the first step, and under --adv-filter-quantile the anchor sees exactly the
  rows the policy loss sees (the filtered minibatches, nothing else).
"""
import copy
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
TESTS = Path(__file__).resolve().parent
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

import test_ragged_update as T  # noqa: E402  (the synthetic rollout and the update harness)


class CoefScheduleTest(unittest.TestCase):
    def test_matches_per_iteration_schedule_and_resume(self):
        from py_rl.cleanrl.cleanrl.ppo_ragged import teacher_coef_at_step
        from py_rl.cleanrl.cleanrl.teacher_kickstart import teacher_coef_at

        B, total = 4096, 4096 * 50
        for coef, frac in ((0.5, 0.5), (1.0, 0.25), (0.3, 0.0), (0.0, 0.5), (0.7, 1.0)):
            for it in range(1, 51):
                self.assertAlmostEqual(teacher_coef_at_step((it - 1) * B, total, coef, frac),
                                       teacher_coef_at(it, 50, coef, frac), places=12)
        self.assertEqual(teacher_coef_at_step(0, total, 0.5, 0.5), 0.5)
        self.assertEqual(teacher_coef_at_step(total // 2, total, 0.5, 0.5), 0.0)
        self.assertAlmostEqual(teacher_coef_at_step(total // 4, total, 0.5, 0.5), 0.25)
        self.assertEqual(teacher_coef_at_step(total, total, 0.5, 0.5), 0.0)

    def test_teacher_floor(self):
        # --teacher-floor (CHANGELOG 227): 0 is the old schedule bit for bit; F > 0 holds the coef at min(F, coef)
        from py_rl.cleanrl.cleanrl.ppo_ragged import teacher_coef_at_step

        total = 4096 * 50
        for step in range(0, total + 1, 4096):
            self.assertEqual(teacher_coef_at_step(step, total, 0.5, 0.5, 0.0), teacher_coef_at_step(step, total, 0.5, 0.5))
            want = max(teacher_coef_at_step(step, total, 0.5, 0.5), 0.1)
            self.assertAlmostEqual(teacher_coef_at_step(step, total, 0.5, 0.5, 0.1), want, places=12)
        self.assertEqual(teacher_coef_at_step(0, total, 0.5, 0.5, 0.1), 0.5)
        self.assertEqual(teacher_coef_at_step(total, total, 0.5, 0.5, 0.1), 0.1)
        self.assertEqual(teacher_coef_at_step(total, total, 0.5, 0.5, 2.0), 0.5)  # never above the start coef
        self.assertEqual(teacher_coef_at_step(total, total, 0.0, 0.5, 0.1), 0.0)  # no teacher: still off

    def test_teacher_floor_flag(self):
        with mock.patch.dict(os.environ, {"POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots"}):
            self._teacher_floor_flag()

    def _teacher_floor_flag(self):
        from py_rl.cleanrl.cleanrl.ppo_batched import prepare

        base = ["--scheduler", "ragged", "--num-envs", "8"]
        _, opts = prepare(base)
        self.assertNotIn("teacher_floor", opts)
        _, opts = prepare(base + ["--teacher-floor", "0"])
        self.assertNotIn("teacher_floor", opts)
        _, opts = prepare(base + ["--teacher-floor", "0.1"])
        self.assertEqual(opts["teacher_floor"], 0.1)
        with self.assertRaises(SystemExit):
            prepare(base + ["--teacher-floor", "-0.1"])
        with self.assertRaises(SystemExit):
            prepare(["--num-envs", "8", "--teacher-floor", "0.1"])  # lockstep
        # the trainer's own --teacher must pass through, not be read as an abbreviation of --teacher-floor
        teacher = ["--teacher", "checkpoint:/x.cleanrl_model", "--teacher-coef", "1.0"]
        rest, opts = prepare(base + teacher + ["--teacher-floor", "0.1"])
        self.assertEqual(opts["teacher_floor"], 0.1)
        self.assertEqual(rest[rest.index("--teacher") + 1], "checkpoint:/x.cleanrl_model")
        rest, opts = prepare(base + teacher)
        self.assertNotIn("teacher_floor", opts)
        self.assertIn("--teacher", rest)


class BuildArgsTest(unittest.TestCase):
    def test_accepts_checkpoint_anchor_refuses_kickstart(self):
        saved = dict(os.environ)
        os.environ.update({"POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots"})
        try:
            from py_rl.cleanrl.cleanrl.ppo_ragged import build_args
            a = build_args(["--num-envs", "8", "--teacher", "checkpoint:/x/y.cleanrl_model", "--teacher-coef", "0.5"])
            self.assertEqual(a.teacher, "checkpoint:/x/y.cleanrl_model")
            for bad in ("x", "lookahead_visible", "combat_tactical"):
                with self.assertRaises(SystemExit):
                    build_args(["--num-envs", "8", "--teacher", bad])
        finally:
            os.environ.clear()
            os.environ.update(saved)


def _update(agent, R, boot, gae_fn, groups, B, width, args, anchor=None, coef=0.0, legal_csr=None, seed=7):
    """test_ragged_update._update with an anchor agent and a teacher coefficient."""
    import torch

    from py_rl.cleanrl.cleanrl.ppo_ragged import minibatch_size_for
    from py_rl.cleanrl.cleanrl.ppo_update import UpdateBatch, UpdateState, run_ppo_update

    agent = copy.deepcopy(agent)
    opt = torch.optim.Adam(list(agent.parameters()), lr=1e-3, eps=1e-5)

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

    obs_dim = int(R["obs"].shape[-1])
    st = UpdateState(agent=agent, optimizer=opt, device=torch.device("cpu"), obs_shape=(obs_dim,), action_shape=(),
                     action_n=T.N_ACT, legal_trim=32, grad_scaler=_S(), update_autocast_dtype=None,
                     non_critic_params=[p for n, p in agent.named_parameters() if ".critic." not in "." + n],
                     profiler=_P())
    st.anchor_agent = anchor
    a = copy.copy(args)
    a.num_steps, a.num_envs, a.batch_size, a.max_legal_actions = B, 1, B, width
    a.minibatch_size = minibatch_size_for(B, 4)
    np.random.seed(seed)
    torch.manual_seed(seed)
    stats = run_ppo_update(st, UpdateBatch(R=R, boot=boot, it=1, rollout_step=B, teacher_coef_now=coef,
                                           behaviour_net=agent, gae_fn=gae_fn, forward_groups=groups,
                                           legal_csr=legal_csr), a)
    return agent, dict(stats.logs)


class RaggedAnchorUpdateTest(unittest.TestCase):
    def _inputs(self, seed):
        import torch
        from py_rl.cleanrl.cleanrl.ppo_ragged import ragged_update_inputs
        agent, batch, _ = T._rollout(seed=seed)
        args = T._args()
        args.old_logprob_recompute_tol = 1e-4
        R, boot, gae_fn, groups, B, width, csr, _n = ragged_update_inputs(batch, torch.device("cpu"), args, 32)
        return agent, args, (R, boot, gae_fn, groups, B, width), csr

    def _frozen(self, agent):
        anchor = copy.deepcopy(agent).eval()
        for p in anchor.parameters():
            p.requires_grad_(False)
        return anchor

    def test_coef_zero_bitwise_equals_no_anchor(self):
        agent, args, ins, csr = self._inputs(30160)
        off_agent, off_logs = _update(agent, *ins, args, legal_csr=csr)
        z_agent, z_logs = _update(agent, *ins, args, anchor=self._frozen(agent), coef=0.0, legal_csr=csr)
        keys = sorted(k for k in off_logs if not k.startswith("perf/"))
        T._assert_same(self, off_agent, z_agent, off_logs, z_logs, keys=keys)
        self.assertNotIn("losses/anchor_kl", z_logs)

    def test_anchor_equal_to_policy_and_filtered_rows(self):
        import torch
        from py_rl.cleanrl.cleanrl.ppo_ragged import minibatch_size_for
        from py_rl.cleanrl.cleanrl.ppo_update import adv_filter_rows

        agent, args, ins, csr = self._inputs(30161)
        R, boot, gae_fn, groups, B, width = ins
        anchor = self._frozen(agent)
        # one epoch, one minibatch of every row, before any step: KL(anchor || pi) = 0 with anchor == pi
        one = copy.copy(args)
        one.update_epochs, one.num_minibatches = 1, 1
        seen_kl = []
        import py_rl.cleanrl.cleanrl.ppo_update as U
        orig_kl = U.anchor_kl

        def spy_kl(*a, **kw):
            v = orig_kl(*a, **kw)
            seen_kl.append(float(v.detach()))
            return v

        with mock.patch.object(U, "anchor_kl", spy_kl):
            _update(agent, *ins, one, anchor=anchor, coef=0.5, legal_csr=csr)
        self.assertTrue(seen_kl)
        self.assertLess(abs(seen_kl[0]), 1e-6)

        # adv filter: the anchor runs on exactly the selected rows, every epoch
        with torch.no_grad():
            next_value = agent.get_value(boot["next_obs"]).reshape(1, -1)
            adv, _ = gae_fn(R["rewards"], R["values"], R["dones"], R["actions"], next_value, boot["next_done"])
        mb = minibatch_size_for(B, args.num_minibatches)
        q, m = 0.75, 0.01
        rows, _thr, _k = adv_filter_rows(adv.reshape(-1).abs().numpy(), B, q, m, mb)
        self.assertLess(len(rows), B)
        on = copy.copy(args)
        on.adv_filter_quantile, on.adv_filter_min = q, m
        cls = type(anchor)
        orig = cls.get_action_distribution
        seen = []

        def spy(self_, obs, *a, **kw):
            if self_ is anchor:
                seen.append(obs.detach().clone())
            return orig(self_, obs, *a, **kw)

        with mock.patch.object(cls, "get_action_distribution", spy):
            on_agent, on_logs = _update(agent, *ins, on, anchor=anchor, coef=0.5, legal_csr=csr)
        n_mb = len(rows) // mb
        self.assertEqual(len(seen), args.update_epochs * n_mb)
        b_obs = R["obs"].reshape(B, -1)
        want = {tuple(b_obs[r].tolist()) for r in rows}
        got = {tuple(x.tolist()) for s in seen for x in s}
        self.assertEqual(got, want)
        self.assertIn("losses/anchor_kl", on_logs)
        self.assertGreaterEqual(on_logs["losses/anchor_kl"], 0.0)
        # the anchor term changes the update (coef > 0)
        noa_agent, _ = _update(agent, *ins, on, legal_csr=csr)
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(noa_agent.state_dict().values(),
                                                                   on_agent.state_dict().values())))


if __name__ == "__main__":
    unittest.main()
