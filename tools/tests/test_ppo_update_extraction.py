"""M0a of the batched pipeline: the PPO update lifted into ppo_update.py, the grouped old-logprob recompute, and the
vector-env factory hook.

Fast tests (always run, CPU, no env workers):
  - legal_batch matches a frozen copy of ppo.py's old `_legal_batch` closure,
  - forward groups / group rows / check_old_logprobs semantics,
  - test_recompute_shapes: a simulated rollout (one forward per step at its trimmed width) recomputed group by
    group gives exactly the stored logprobs on the CPU,
  - legacy and grouped recompute modes give bitwise identical updates (the check does not touch the update),
  - the factory's async backend is ppo.py's make_training_vector_env.

Opt-in (POLYVISION_RUN_BATCHED_EQUIV=1; starts real env workers, about a minute): T0-extract, the full trainer at
the pre-extraction commit vs the working tree (tools/batched/train_equivalence.py), every saved tensor and logged
scalar bitwise equal. Needs the polybots coach environment variables (see docs/batched-pipeline/m0a.md).
"""

import os
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

from py_rl.cleanrl.cleanrl.ppo_update import (  # noqa: E402
    LegalBatch, UpdateBatch, UpdateState, check_old_logprobs, group_rows, legal_batch, recompute_old_logprobs,
    recomputed_rows, round_legal_width, rollout_forward_groups, run_ppo_update, sampled_group_ids,
)


def _frozen_old_legal_batch(inds, *, b_widths, legal_trim, max_legal, ids, valid, feats):
    """Verbatim copy of ppo.py's `_legal_batch` closure before the extraction (commit c200dd6c)."""
    k = int(max_legal)
    if b_widths is not None:
        k = round_legal_width(b_widths.max() if inds is None else b_widths[inds].max(), legal_trim, k)
    sel = slice(None) if inds is None else inds
    f = None
    if feats is not None:
        f = feats[sel, :k] if k < int(max_legal) else feats[sel]
    if k < int(max_legal):
        return ids[sel, :k], valid[sel, :k], f
    return ids[sel], valid[sel], f


class _TinyLegalAgent(torch.nn.Module):
    """A small legal-features policy with the trainer's get_action_and_value interface. Its scores depend on the
    padded width only through masking, like the real heads."""

    def __init__(self, obs_dim=12, feat_dim=5):
        super().__init__()
        self.trunk = torch.nn.Sequential(torch.nn.Linear(obs_dim, 16), torch.nn.Tanh())
        self.critic = torch.nn.Linear(16, 1)
        self.q = torch.nn.Linear(16, feat_dim)
        self.f = torch.nn.Linear(feat_dim, feat_dim)

    def get_value(self, x):
        return self.critic(self.trunk(x))

    def get_action_and_value(self, x, action=None, action_mask=None, legal_global_ids=None,
                             legal_action_valid_mask=None, legal_action_features=None, selected_slot=None,
                             return_distribution=False):
        h = self.trunk(x)
        logits = torch.einsum("bf,bkf->bk", self.q(h), self.f(legal_action_features))
        logits = logits.masked_fill(~legal_action_valid_mask.bool(), -1e9)
        probs = torch.distributions.Categorical(logits=logits)
        slot = probs.sample() if selected_slot is None else selected_slot.long().view(-1)
        gid = legal_global_ids.long().gather(1, slot.unsqueeze(1)).squeeze(1)
        out = (gid, slot, probs.log_prob(slot), probs.entropy(), self.critic(h))
        return out + (probs,) if return_distribution else out


def _simulated_rollout(agent, T, N, K, F, obs_dim, trim, seed=0):
    """Rollout buffers as ppo.py fills them: one forward per step over all envs at that step's trimmed width."""
    g = torch.Generator().manual_seed(seed)
    R = {
        "obs": torch.zeros(T, N, obs_dim), "actions": torch.zeros(T, N), "logprobs": torch.zeros(T, N),
        "rewards": torch.randn(T, N, generator=g), "dones": torch.zeros(T, N), "values": torch.zeros(T, N),
        "priv_obs": None, "selected_slots": torch.zeros(T, N, dtype=torch.long), "teacher_slots": None,
        "legal_global_ids": torch.zeros(T, N, K, dtype=torch.long),
        "legal_action_valid_mask": torch.zeros(T, N, K, dtype=torch.bool),
        "legal_action_features": torch.zeros(T, N, K, F), "action_masks": None, "legal_width": [0] * T,
    }
    with torch.no_grad():
        for t in range(T):
            counts = torch.randint(1, K + 1, (N,), generator=g)
            w = round_legal_width(int(counts.max()), trim, K) if trim else K
            ids = torch.zeros(N, w, dtype=torch.long)
            valid = torch.zeros(N, w, dtype=torch.bool)
            for n in range(N):
                c = int(counts[n])
                ids[n, :c] = torch.randperm(1000, generator=g)[:c] + 1
                valid[n, :c] = True
            feats = torch.randn(N, w, F, generator=g) * valid.unsqueeze(-1)
            obs = torch.randn(N, obs_dim, generator=g)
            action, slot, logp, _, value = agent.get_action_and_value(
                obs, legal_global_ids=ids, legal_action_valid_mask=valid, legal_action_features=feats)
            R["obs"][t], R["actions"][t], R["logprobs"][t], R["values"][t] = obs, action.float(), logp, value.view(-1)
            R["selected_slots"][t] = slot
            R["legal_global_ids"][t, :, :w], R["legal_action_valid_mask"][t, :, :w] = ids, valid
            R["legal_action_features"][t, :, :w] = feats
            R["legal_width"][t] = w
            R["dones"][t] = (torch.rand(N, generator=g) < 0.05).float()
    boot = {"next_obs": torch.randn(N, obs_dim, generator=g), "next_done": torch.zeros(N), "next_priv_obs": None}
    return R, boot


def _args(T, N, K, F, **kw):
    a = dict(anneal_lr=True, num_iterations=10, learning_rate=2.5e-4, gamma=0.99, gae_lambda=0.95,
             gamma_per_turn=False, num_steps=T, num_envs=N, critic_warmup_steps=0, max_legal_actions=K,
             actor_mode="legal_features", legal_action_feature_dim=F, trim_legal_padding=True,
             old_logprob_recompute_tol=1e-5, old_logprob_recompute_mode="legacy", recompute_sample_every=1,
             batch_size=T * N, minibatch_size=T * N // 2, update_epochs=3, norm_adv=True, clip_coef=0.2,
             clip_vloss=False, ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5, target_kl=None, norm_obs=False)
    a.update(kw)
    return SimpleNamespace(**a)


class _NoProfiler:
    def add(self, *_a):
        pass


class _NoGradScaler:
    def scale(self, loss):
        return loss

    def unscale_(self, _o):
        pass

    def step(self, o):
        o.step()

    def update(self):
        pass


class LegalBatchTest(unittest.TestCase):
    def test_matches_frozen_closure(self):
        rng = np.random.default_rng(3)
        B, K, F = 40, 64, 3
        valid = torch.zeros(B, K, dtype=torch.bool)
        for b in range(B):
            valid[b, : int(rng.integers(0, K + 1))] = True
        ids = torch.arange(B * K).view(B, K) * valid
        feats = torch.randn(B, K, F)
        from py_rl.cleanrl.cleanrl.ppo_update import legal_widths_per_row
        for widths in (None, legal_widths_per_row(valid)):
            for trim in (1, 8, 32):
                src = LegalBatch(ids, valid, feats, widths, K)
                for inds in (None, rng.permutation(B)[:7], rng.permutation(B)[:20]):
                    got = legal_batch(src, inds, trim)
                    want = _frozen_old_legal_batch(inds, b_widths=widths, legal_trim=trim, max_legal=K,
                                                   ids=ids, valid=valid, feats=feats)
                    for x, y in zip(got, want):
                        self.assertTrue(torch.equal(x, y))
                        self.assertEqual(x.shape, y.shape)


class RecomputeHelpersTest(unittest.TestCase):
    def test_forward_groups(self):
        g, w = rollout_forward_groups(3, 4, [32, 64, 96])
        self.assertEqual(g.tolist(), [0] * 4 + [1] * 4 + [2] * 4)
        self.assertEqual(w.tolist(), [32] * 4 + [64] * 4 + [96] * 4)
        g, w = rollout_forward_groups(2, 5, [512, 512], env_slices=(slice(0, 3), slice(3, 5)))
        self.assertEqual(g.tolist(), [0, 0, 0, 1, 1, 2, 2, 2, 3, 3])
        rows = dict(group_rows(g))
        self.assertEqual(rows[1].tolist(), [3, 4])
        self.assertEqual([gid for gid, _ in group_rows(g, [3, 0])], [0, 3])
        self.assertEqual(sampled_group_ids(10, 4, offset=1), [1, 5, 9])
        self.assertEqual(sampled_group_ids(3, 1), [0, 1, 2])

    def test_check_thresholds(self):
        stored = torch.zeros(10000)
        rec = stored.clone()
        self.assertTrue(check_old_logprobs(stored, rec, 1e-5).ok)
        rec[:5] = 5e-5  # 0.05% of samples above tol, below 10 x tol: p99.9 is still 0
        r = check_old_logprobs(stored, rec, 1e-5)
        self.assertTrue(r.ok, r.message())
        rec[0] = 2e-4  # one sample above 10 x tol
        self.assertFalse(check_old_logprobs(stored, rec, 1e-5).ok)
        rec = stored.clone()
        rec[:20] = 5e-5  # 0.2% above tol: p99.9 > tol
        self.assertFalse(check_old_logprobs(stored, rec, 1e-5).ok)
        rec = stored.clone()
        rec[3] = float("nan")
        self.assertFalse(check_old_logprobs(stored, rec, 1e-5).ok)


class RecomputeShapesTest(unittest.TestCase):
    def test_recompute_shapes_cpu_exact(self):
        torch.manual_seed(0)
        T, N, K, F, D = 12, 6, 128, 5, 12
        agent = _TinyLegalAgent(D, F)
        R, _ = _simulated_rollout(agent, T, N, K, F, D, trim=32)
        groups, widths = rollout_forward_groups(T, N, R["legal_width"])
        batch = {"obs": R["obs"].reshape(T * N, D), "legal_ids": R["legal_global_ids"].reshape(T * N, K),
                 "legal_valid": R["legal_action_valid_mask"].reshape(T * N, K),
                 "legal_features": R["legal_action_features"].reshape(T * N, K, F),
                 "selected_slots": R["selected_slots"].reshape(-1)}
        rec = recompute_old_logprobs(agent, batch, groups, widths)
        self.assertEqual(rec.shape, (T * N,))
        self.assertTrue(torch.equal(rec, R["logprobs"].reshape(-1)))
        rep = check_old_logprobs(R["logprobs"].reshape(-1), rec, 1e-5)
        self.assertEqual((rep.max_abs_diff, rep.p999_abs_diff), (0.0, 0.0))
        # Sampled groups: only those rows are filled (the rest are NaN), still exact.
        sampled = sampled_group_ids(T, 4, 1)
        rows = recomputed_rows(groups, sampled)
        self.assertEqual(sorted(set((rows // N).tolist())), [1, 5, 9])
        rec = recompute_old_logprobs(agent, batch, groups, widths, group_ids=sampled)
        rows_t = torch.as_tensor(rows)
        self.assertTrue(torch.equal(rec[rows_t], R["logprobs"].reshape(-1)[rows_t]))
        other = torch.ones(T * N, dtype=torch.bool)
        other[rows_t] = False
        self.assertTrue(torch.isnan(rec[other]).all())


def _real_composed_rollout(agent, T, N, K, trim, env_slices=None, seed=0):
    """A rollout through the real spatial_resnet_composed network, shaped as ppo.py runs it: one forward per step
    (or per --overlap-rollout slice) over those envs at the step's trimmed width. Returns flattened batch tensors."""
    from py_rl.cleanrl.cleanrl.spatial_agent import observation_sizes
    C, S = observation_sizes()
    D = C * 11 * 11 + S
    F = 47
    g = torch.Generator().manual_seed(seed)
    n_ids = int(agent.action_type_starts[-1].item()) + 50
    obs = torch.zeros(T, N, D)
    ids = torch.zeros(T, N, K, dtype=torch.long)
    valid = torch.zeros(T, N, K, dtype=torch.bool)
    feats = torch.zeros(T, N, K, F)
    slots = torch.zeros(T, N, dtype=torch.long)
    logps = torch.zeros(T, N)
    widths = []
    slices = list(env_slices) if env_slices else [slice(0, N)]
    with torch.no_grad():
        for t in range(T):
            counts = torch.randint(1, K + 1, (N,), generator=g)
            w = round_legal_width(int(counts.max()), trim, K)
            widths.append(w)
            obs[t] = (torch.rand(N, D, generator=g) < 0.1).float() * torch.rand(N, D, generator=g)
            for n in range(N):
                c = int(counts[n])
                ids[t, n, :c] = torch.randint(0, n_ids, (c,), generator=g)
                valid[t, n, :c] = True
            feats[t] = torch.rand(N, K, F, generator=g) * valid[t].unsqueeze(-1)
            for sl in slices:
                _, slot, logp, _, _ = agent.get_action_and_value(
                    obs[t, sl], legal_global_ids=ids[t, sl, :w], legal_action_valid_mask=valid[t, sl, :w],
                    legal_action_features=feats[t, sl, :w])
                slots[t, sl], logps[t, sl] = slot, logp
    batch = {"obs": obs.reshape(T * N, D), "legal_ids": ids.reshape(T * N, K),
             "legal_valid": valid.reshape(T * N, K), "legal_features": feats.reshape(T * N, K, F),
             "selected_slots": slots.reshape(-1)}
    return batch, logps.reshape(-1), widths


class RecomputeRealNetworkTest(unittest.TestCase):
    """Grouped recompute through the real spatial_resnet_composed trunk (convolutions, fusion MLP, scorer), whose
    numbers do depend on the batch size and padded width. The grouped recompute must be bitwise exact; a recompute
    in other shapes (the legacy one big forward at full width) is shown not to be, so this test can fail."""

    def _agent(self, K):
        from py_rl.cleanrl.cleanrl.spatial_agent import SpatialResNetAgent
        torch.manual_seed(0)
        return SpatialResNetAgent(composed_actions=True, max_legal_actions=K).eval()

    def setUp(self):
        # Other test modules leave POLYVISION_* variables set (they change the observation and action catalog
        # sizes); this test uses the default Phase 1 contract.
        from unittest import mock
        clean = {k: v for k, v in os.environ.items() if not k.startswith("POLYVISION_")}
        patcher = mock.patch.dict(os.environ, clean, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _check(self, env_slices):
        T, N, K = 6, 6, 128
        agent = self._agent(K)
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            batch, stored, step_w = _real_composed_rollout(agent, T, N, K, trim=32, env_slices=env_slices)
            groups, widths = rollout_forward_groups(T, N, step_w, env_slices)
            rec = recompute_old_logprobs(agent, batch, groups, widths)
            rep = check_old_logprobs(stored, rec, 1e-5)
            self.assertEqual((rep.max_abs_diff, rep.p999_abs_diff), (0.0, 0.0), rep.message())
            self.assertTrue(torch.equal(rec, stored))
            # Wrong shapes: every row in one group at the full width (what the legacy check does).
            one = np.zeros(T * N, dtype=np.int64)
            legacy = recompute_old_logprobs(agent, batch, one, np.full(T * N, K))
            return float((legacy - stored).abs().max())
        finally:
            torch.set_num_threads(threads)

    def test_grouped_exact_per_step(self):
        legacy_diff = self._check(None)
        if legacy_diff == 0.0:
            self.skipTest("grouped recompute exact; legacy shapes also exact on this BLAS, so not discriminating")

    def test_grouped_exact_overlap_slices(self):
        self._check((slice(0, 3), slice(3, 6)))


class UpdateModesTest(unittest.TestCase):
    def _update(self, mode, R, boot, T, N, K, F, D):
        torch.manual_seed(1)
        agent = _TinyLegalAgent(D, F)
        torch.manual_seed(2)
        np.random.seed(5)
        opt = torch.optim.Adam(agent.parameters(), lr=2.5e-4, eps=1e-5)
        state = UpdateState(agent=agent, optimizer=opt, device=torch.device("cpu"), obs_shape=(D,), action_shape=(),
                            action_n=2000, legal_trim=32, grad_scaler=_NoGradScaler(), update_autocast_dtype=None,
                            non_critic_params=[], profiler=_NoProfiler())
        Rc = {k: (v.clone() if isinstance(v, torch.Tensor) else (list(v) if isinstance(v, list) else v))
              for k, v in R.items()}
        stats = run_ppo_update(state, UpdateBatch(R=Rc, boot=boot, it=1, rollout_step=T * N, teacher_coef_now=0.0,
                                                  behaviour_net=agent),
                               _args(T, N, K, F, old_logprob_recompute_mode=mode))
        return agent, opt, dict(stats.logs)

    def test_legacy_and_grouped_give_identical_updates(self):
        T, N, K, F, D = 8, 4, 64, 5, 12
        torch.manual_seed(1)
        R, boot = _simulated_rollout(_TinyLegalAgent(D, F), T, N, K, F, D, trim=32, seed=7)
        a1, o1, l1 = self._update("legacy", R, boot, T, N, K, F, D)
        a2, o2, l2 = self._update("grouped", R, boot, T, N, K, F, D)
        for (n, p), (_, q) in zip(a1.state_dict().items(), a2.state_dict().items()):
            self.assertTrue(torch.equal(p, q), n)
        for s1, s2 in zip(o1.state_dict()["state"].values(), o2.state_dict()["state"].values()):
            for k in s1:
                self.assertTrue(torch.equal(s1[k], s2[k]))
        self.assertEqual(l2["losses/old_logprob_recompute_max"], 0.0)
        self.assertEqual(l2["losses/old_logprob_recompute_p999"], 0.0)
        self.assertNotIn("losses/old_logprob_recompute_p999", l1)
        for k in ("losses/policy_loss", "losses/value_loss", "losses/entropy", "losses/approx_kl"):
            self.assertEqual(l1[k], l2[k], k)

    def test_unknown_mode_rejected(self):
        T, N, K, F, D = 2, 2, 32, 5, 12
        R, boot = _simulated_rollout(_TinyLegalAgent(D, F), T, N, K, F, D, trim=32)
        with self.assertRaises(ValueError):
            self._update("fast", R, boot, T, N, K, F, D)


class NoTF32ThreadSafetyTest(unittest.TestCase):
    def test_overlapping_blocks_from_two_threads(self):
        import threading
        from py_rl.cleanrl.cleanrl.precision import no_tf32, tf32_off_depth
        mm, cd = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            a_in, b_in, a_out = threading.Event(), threading.Event(), threading.Event()
            seen = []

            def learner():  # enters first, leaves while the main thread is still inside
                with no_tf32():
                    a_in.set()
                    b_in.wait(5)
                a_out.set()

            th = threading.Thread(target=learner)
            th.start()
            a_in.wait(5)
            with no_tf32():
                b_in.set()
                a_out.wait(5)
                # The learner's block closed; the main thread's block must still see TF32 off.
                seen.append((torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32))
                self.assertEqual(tf32_off_depth(), 1)
            th.join(5)
            self.assertEqual(seen, [(False, False)])
            # Last block out restores the original settings (not "off" forever).
            self.assertEqual((torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32), (True, True))
            self.assertEqual(tf32_off_depth(), 0)
            with no_tf32(False):
                self.assertTrue(torch.backends.cudnn.allow_tf32)
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = mm, cd

    def test_many_threads_hammering(self):
        import threading
        from py_rl.cleanrl.cleanrl.precision import no_tf32, tf32_off_depth
        cd = torch.backends.cudnn.allow_tf32
        torch.backends.cudnn.allow_tf32 = True
        bad = []

        def worker():
            for _ in range(2000):
                with no_tf32():
                    if torch.backends.cudnn.allow_tf32:
                        bad.append(1)
        try:
            ts = [threading.Thread(target=worker) for _ in range(4)]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            self.assertEqual(bad, [])
            self.assertTrue(torch.backends.cudnn.allow_tf32)
            self.assertEqual(tf32_off_depth(), 0)
        finally:
            torch.backends.cudnn.allow_tf32 = cd


class VectorEnvFactoryTest(unittest.TestCase):
    def test_async_backend_is_the_old_builder(self):
        from py_rl.cleanrl.cleanrl import vector_env_factory as vf
        self.assertEqual(vf.DEFAULT_BACKEND, "async")
        calls = []
        orig = vf.make_async_vector_env
        vf.make_async_vector_env = lambda fns, overlap_rollout=False: calls.append((fns, overlap_rollout)) or "env"
        try:
            self.assertEqual(vf.make("async", SimpleNamespace(overlap_rollout=True), ["f"]), "env")
            self.assertEqual(calls, [(["f"], True)])
        finally:
            vf.make_async_vector_env = orig
        with self.assertRaises(SystemExit):
            vf.make("nope", SimpleNamespace(), [])
        vf.register_backend("unit_test_backend", lambda args, fns: ("built", len(fns)))
        try:
            self.assertEqual(vf.make("unit_test_backend", SimpleNamespace(), [1, 2]), ("built", 2))
            with self.assertRaises(ValueError):
                vf.register_backend("unit_test_backend", lambda a, f: None)
        finally:
            vf._BACKENDS.pop("unit_test_backend", None)


@unittest.skipUnless(os.environ.get("POLYVISION_RUN_BATCHED_EQUIV") == "1",
                     "T0-extract starts env workers; set POLYVISION_RUN_BATCHED_EQUIV=1 (and the coach env)")
class TrainerEquivalenceT0(unittest.TestCase):
    PPO_ARGS = ["--total-timesteps", "384", "--num-envs", "4", "--num-steps", "32", "--num-minibatches", "2",
                "--seed", "1", "--gamma", "0.99", "--gamma-per-turn", "--no-clip-vloss", "--update-epochs", "8",
                "--save-model", "--save-frequency", "128", "--network-arch", "spatial_resnet_composed",
                "--actor-mode", "legal_features", "--max-legal-actions", "512", "--privileged-critic",
                "--old-logprob-recompute-tol", "1e-3", "--no-cuda", "--torch-threads", "1",
                "--learning-rate", "2.5e-4", "--target-kl", "0.02", "--ent-coef", "0.01",
                "--critic-warmup-steps", "0", "--trim-legal-padding"]

    def _run(self, harness_args=(), extra_ppo_args=()):
        init = REPO_ROOT / "runs/init/allfeat_1m/model_checkpoint_1000000.cleanrl_model"
        if not init.exists():
            self.skipTest(f"{init} missing")
        cmd = [sys.executable, str(REPO_ROOT / "tools/batched/train_equivalence.py"), *harness_args, "--",
               *self.PPO_ARGS, *extra_ppo_args, "--init-from", str(init)]
        res = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=1800)
        self.assertEqual(res.returncode, 0, res.stdout[-4000:] + res.stderr[-4000:])
        self.assertIn("[EQUIV] PASS", res.stdout)
        return res.stdout

    def test_t0_extract_bitwise(self):
        self._run()

    def test_t0_grouped_async_bitwise_except_recompute_tags(self):
        """--old-logprob-recompute-mode grouped with --async-update through the real network and env: weights,
        Adam state and every other scalar identical to the reference's legacy-mode run; only the recompute
        diagnostics differ (they are excluded), and the grouped recompute diff is 0.0."""
        out = self._run(["--candidate-args=--old-logprob-recompute-mode grouped",
                         "--ignore-tags", "^losses/old_logprob_recompute_"], ["--async-update"])
        self.assertIn("losses/old_logprob_recompute_p999", out)
        sys.path.insert(0, str(REPO_ROOT / "tools" / "batched"))
        from train_equivalence import _scalars
        line = [ln for ln in out.splitlines() if ln.startswith("[EQUIV] candidate HEAD: ")][-1]
        run_dir = line.split(": ", 1)[1].strip()
        scal = _scalars(run_dir)
        for tag in ("losses/old_logprob_recompute_max", "losses/old_logprob_recompute_p999"):
            self.assertTrue(scal.get(tag), tag)
            self.assertEqual([v for _, v in scal[tag]], [0.0] * len(scal[tag]), tag)


if __name__ == "__main__":
    unittest.main()
