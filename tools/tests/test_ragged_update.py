"""M3 gate P8 (batched-pipeline plan): one ragged rollout updated from the CSR store equals the same rollout updated
from padded buffers: identical parameters (bitwise), losses, KL and recompute diagnostics in fp32 on the CPU.

A synthetic ragged rollout (random slots acting in random forward groups, legal counts 1..512, episode ends inside
segments) is "collected" with batched_sampler.policy_act exactly as RaggedScheduler does (one forward per group at
round_legal_width(max n, 32, 512)). Path A feeds run_ppo_update through ppo_ragged.ragged_update_inputs as the
trainer does: R holds no legal tensors, UpdateBatch.legal_csr (CSRLegalOnDevice) densifies each minibatch / forward
group from the CSR rows on its own. Path B builds the padded [B, 1, 512] buffers directly from the padded rows (what
ppo.py stores), with --trim-legal-padding trimming every minibatch. Both use compute_gae_ragged and the grouped
old-logprob recompute (forward groups from the rollout), so the recompute difference is exactly 0. Further checks:
without --trim-legal-padding (every forward at 512), the legacy recompute (chunked under CSR), and fixed minibatches.
No JVM needed.
"""
import copy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

D, F, N_ACT, G = 64, 12, 600, 6


def _rollout(seed=30020, B_target=90, d=D, priv=False, norm_obs=False):
    import gymnasium as gym
    import torch

    from py_rl.cleanrl.cleanrl.agent_factory import make_agent
    from py_rl.cleanrl.cleanrl.batched_sampler import GumbelSampler, policy_act
    from py_rl.cleanrl.cleanrl.rollout_store import LearnerRows, RolloutStore, pad_csr, round_legal_width

    class _Rng:  # CounterRng's interface without the combat-only package import
        def __init__(self, s):
            self.g = np.random.default_rng(s)

        def gumbel_argmax(self, logits, keys, valid=None, purpose=None):
            lg = logits.detach().double().numpy()
            score = np.where(valid.numpy(), lg - np.log(-np.log(self.g.random(lg.shape))), -np.inf)
            return score.argmax(1)

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    spaces = SimpleNamespace(single_observation_space=gym.spaces.Box(-1, 1, (d,), np.float32),
                             single_action_space=gym.spaces.Discrete(N_ACT))
    norm = None
    if norm_obs:
        from py_rl.cleanrl.cleanrl.obs_normalization import OBS_NORMALIZATION_VERSION
        norm = OBS_NORMALIZATION_VERSION
    agent = make_agent(spaces, network_arch="mlp", actor_mode="legal_features", max_legal_actions=512,
                       legal_action_feature_dim=F, observation_normalization=norm)
    sampler = GumbelSampler(_Rng(seed + 1))
    store = RolloutStore(d, F, priv=priv)
    padded = {}  # row -> (ids512, valid512, feats512)
    open_row = {}
    done_flag = np.zeros(G, bool)
    group = 0
    while store.closed_count < B_target or open_row:
        ready = [s for s in range(G) if s not in open_row and rng.random() < 0.6] if store.closed_count < B_target else []
        if ready:
            cnt = rng.integers(1, 120, size=len(ready))
            cnt[rng.random(len(ready)) < 0.05] = 512
            ids = np.zeros((len(ready), 512), np.int64)
            valid = np.zeros((len(ready), 512), bool)
            feats = np.zeros((len(ready), 512, F), np.float32)
            for k, c in enumerate(cnt):
                ids[k, :c] = np.sort(rng.choice(N_ACT, size=c, replace=False))
                valid[k, :c] = True
                feats[k, :c] = rng.normal(size=(c, F))
            w = round_legal_width(int(cnt.max()), 32, 512)
            obs = rng.normal(size=(len(ready), d)).astype(np.float32)
            pobs = (obs + rng.normal(size=obs.shape).astype(np.float32)) if priv else None
            out = policy_act(agent, torch.as_tensor(obs), torch.as_tensor(ids[:, :w]), torch.as_tensor(valid[:, :w]),
                             torch.as_tensor(feats[:, :w]), sampler, np.array(ready), np.zeros(len(ready)),
                             np.zeros(len(ready)))
            off, gid, f = LearnerRows.legal_csr(ids, valid, feats)
            L = len(ready)
            idx = store.append(LearnerRows(obs=obs, priv_obs=pobs, legal_offsets=off, legal_gid=gid, legal_feats=f,
                                           selected_slot=out.slot.numpy(), action=out.gid.numpy(),
                                           logprob=out.logprob.numpy(), value=out.value.numpy(),
                                           done=done_flag[ready].copy(), turn_count=np.zeros(L), slot=np.array(ready),
                                           episode=np.zeros(L), decision=np.zeros(L),
                                           forward_group_id=np.full(L, group), group_width=np.full(L, w)))
            group += 1
            for k, (s, r) in enumerate(zip(ready, idx)):
                open_row[s] = int(r)
                padded[int(r)] = (ids[k], valid[k], feats[k])
        # close some open rows (the step finished)
        for s in list(open_row):
            if rng.random() < 0.5:
                end = bool(rng.random() < 0.1)
                store.set_reward([open_row.pop(s)], [rng.normal()], [end])
                done_flag[s] = end
    boot_obs = rng.normal(size=(G, d)).astype(np.float32)
    boot_priv = (boot_obs + rng.normal(size=boot_obs.shape).astype(np.float32)) if priv else None
    batch = SimpleNamespace(store=store, boot_obs=boot_obs, boot_priv=boot_priv, boot_done=done_flag.copy())
    return agent, batch, padded


def _args():
    from py_rl.cleanrl.cleanrl import ppo as P
    a = P.Args()
    a.actor_mode, a.max_legal_actions, a.legal_action_feature_dim = "legal_features", 512, F
    a.gamma_per_turn, a.trim_legal_padding, a.old_logprob_recompute_mode = True, True, "grouped"
    a.old_logprob_recompute_tol, a.update_epochs, a.num_minibatches, a.num_iterations = 1e-6, 3, 4, 10
    a.target_kl, a.clip_vloss, a.norm_obs = None, False, False
    return a


def _update(agent, R, boot, gae_fn, groups, B, width, args, seed=7, legal_csr=None, mb_fn=None, mb=None,
            real_rows=None, critic=None):
    import torch

    from py_rl.cleanrl.cleanrl.ppo_update import UpdateBatch, UpdateState, run_ppo_update

    agent = copy.deepcopy(agent)
    critic = copy.deepcopy(critic)
    params = list(agent.parameters()) + (list(critic.parameters()) if critic is not None else [])
    opt = torch.optim.Adam(params, lr=1e-3, eps=1e-5)
    guard = None
    if critic is not None:
        from py_rl.cleanrl.cleanrl.privileged_critic import FlatCriticGuard
        guard = FlatCriticGuard(1000)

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
    non_critic = ([p for n, p in agent.named_parameters() if ".critic." not in "." + n] if critic is None
                  else list(agent.parameters()))
    st = UpdateState(agent=agent, optimizer=opt, device=torch.device("cpu"), obs_shape=(obs_dim,), action_shape=(),
                     action_n=N_ACT, legal_trim=32, grad_scaler=_S(), update_autocast_dtype=None,
                     non_critic_params=non_critic, profiler=_P(), privileged_critic=critic,
                     privileged_critic_guard=guard)
    a = copy.copy(args)
    from py_rl.cleanrl.cleanrl.ppo_ragged import minibatch_size_for
    a.num_steps, a.num_envs, a.batch_size, a.max_legal_actions = B, 1, B, width
    a.minibatch_size = mb or minibatch_size_for(B, 4)
    np.random.seed(seed)
    torch.manual_seed(seed)
    stats = run_ppo_update(st, UpdateBatch(R=R, boot=boot, it=1, rollout_step=B, teacher_coef_now=0.0,
                                           behaviour_net=agent, gae_fn=gae_fn, forward_groups=groups,
                                           legal_csr=legal_csr, minibatch_indices=mb_fn, real_rows=real_rows), a)
    if critic is not None:
        agent.privileged_critic_after = critic  # for the comparison
    return agent, dict(stats.logs)


def _padded_R(R, batch, padded, B):
    import torch
    order, _, _ = batch.store.segment_order()
    RB = dict(R)
    RB["legal_global_ids"] = torch.as_tensor(np.stack([padded[int(r)][0] for r in order])).view(B, 1, 512)
    RB["legal_action_valid_mask"] = torch.as_tensor(np.stack([padded[int(r)][1] for r in order])).view(B, 1, 512)
    RB["legal_action_features"] = torch.as_tensor(np.stack([padded[int(r)][2] for r in order])).view(B, 1, 512, F)
    return RB


def _assert_same(tc, a_agent, b_agent, a_logs, b_logs, keys=("losses/policy_loss", "losses/value_loss",
                                                              "losses/approx_kl", "losses/entropy",
                                                              "losses/old_logprob_recompute_max", "losses/clipfrac")):
    import torch
    for (k, va), (_, vb) in zip(a_agent.state_dict().items(), b_agent.state_dict().items()):
        tc.assertTrue(torch.equal(va, vb), k)
    for k in keys:
        tc.assertEqual(a_logs[k], b_logs[k], k)


class RaggedUpdateP8Test(unittest.TestCase):
    def test_csr_equals_padded_update(self):
        import torch

        from py_rl.cleanrl.cleanrl.ppo_ragged import ragged_update_inputs

        agent, batch, padded = _rollout()
        args = _args()
        R, boot, gae_fn, groups, B, width, csr, _n = ragged_update_inputs(batch, torch.device("cpu"), args, 32)
        self.assertGreaterEqual(B, 90)
        self.assertLess(width, 512 + 1)
        self.assertIsNotNone(csr)
        self.assertIsNone(R["legal_global_ids"])  # the trainer never builds a [B, width] legal tensor
        RB = _padded_R(R, batch, padded, B)
        # the device-side densification equals the padded rows cut at any width >= the rows' counts
        rng = np.random.default_rng(1)
        for _ in range(20):
            rows = rng.choice(B, size=int(rng.integers(1, B)), replace=False)
            k = int(max(csr.counts[rows].max(), 1)) + int(rng.integers(0, 40))
            k = min(k, 512)
            ids, valid, feats = csr.padded(rows, k)
            self.assertTrue(torch.equal(ids, RB["legal_global_ids"].view(B, 512)[rows, :k]))
            self.assertTrue(torch.equal(valid, RB["legal_action_valid_mask"].view(B, 512)[rows, :k]))
            self.assertTrue(torch.equal(feats, RB["legal_action_features"].view(B, 512, F)[rows, :k]))
        a_agent, a_logs = _update(agent, R, boot, gae_fn, groups, B, width, args, legal_csr=csr)
        b_agent, b_logs = _update(agent, RB, boot, gae_fn, groups, B, 512, args)
        _assert_same(self, a_agent, b_agent, a_logs, b_logs)
        self.assertEqual(a_logs["losses/old_logprob_recompute_max"], 0.0)
        # the pre-fix path (whole rollout densified at the rollout width) gives the same update too
        RD, _, _, _, _, _, none, _ = ragged_update_inputs(batch, torch.device("cpu"), args, 32, dense_legal=True)
        self.assertIsNone(none)
        d_agent, d_logs = _update(agent, RD, boot, gae_fn, groups, B, width, args)
        _assert_same(self, a_agent, d_agent, a_logs, d_logs)
        # deterministic: the same path twice
        c_agent, c_logs = _update(agent, R, boot, gae_fn, groups, B, width, args, legal_csr=csr)
        _assert_same(self, a_agent, c_agent, a_logs, c_logs)
        # the update moved the parameters
        moved = any(not torch.equal(v, w) for v, w in zip(agent.state_dict().values(), a_agent.state_dict().values()))
        self.assertTrue(moved)

    def test_csr_untrimmed_and_fixed_minibatches(self):
        import torch

        from py_rl.cleanrl.cleanrl.ppo_ragged import fixed_minibatches, ragged_update_inputs

        agent, batch, padded = _rollout(seed=30021)
        args = _args()
        args.trim_legal_padding = False
        R, boot, gae_fn, groups, B, width, csr, _n = ragged_update_inputs(batch, torch.device("cpu"), args, 0)
        self.assertEqual(width, 512)
        RB = _padded_R(R, batch, padded, B)
        mb = 90 // 4
        for fn_seed in (None, 3):
            mb_fn = None if fn_seed is None else fixed_minibatches(B, mb, 4)
            a_agent, a_logs = _update(agent, R, boot, gae_fn, groups, B, 512, args, legal_csr=csr, mb_fn=mb_fn,
                                      mb=mb if mb_fn else None)
            b_agent, b_logs = _update(agent, RB, boot, gae_fn, groups, B, 512, args, mb_fn=mb_fn,
                                      mb=mb if mb_fn else None)
            _assert_same(self, a_agent, b_agent, a_logs, b_logs)
        # fixed minibatches: constant size, disjoint, num_minibatches of them
        fn = fixed_minibatches(B, mb, 4)
        mbs = fn(0)
        self.assertEqual([len(m) for m in mbs], [mb] * 4)
        self.assertEqual(len(np.unique(np.concatenate(mbs))), 4 * mb)

    def test_padded_rows_equal_unpadded(self):
        # --ragged-update-rows: the same rollout padded to a constant row count with masked rows (UpdateBatch.
        # real_rows) gives the same update as unpadded, bitwise, with fixed minibatches drawn from the real rows;
        # in both recompute modes (grouped: padding rows skipped; legacy: chunks over the padded rows, diff over the
        # real ones), with and without the privileged critic's full-batch value forward
        import torch

        from py_rl.cleanrl.cleanrl.ppo_ragged import fixed_minibatches, ragged_update_inputs

        agent, batch, padded = _rollout(seed=30023)
        for mode in ("grouped", "legacy"):
            args = _args()
            args.old_logprob_recompute_mode = mode
            args.old_logprob_recompute_tol = 1e-4
            R, boot, gae_fn, groups, B, width, csr, n = ragged_update_inputs(batch, torch.device("cpu"), args, 32)
            self.assertEqual(B, n)
            P = n + 13
            RP, bootp, gae_p, groups_p, BP, width_p, csr_p, n_p = ragged_update_inputs(
                batch, torch.device("cpu"), args, 32, pad_rows=P)
            self.assertEqual((BP, n_p, width_p), (P, n, width))
            self.assertEqual(tuple(RP["obs"].shape[:2]), (P, 1))
            self.assertTrue((groups_p[0][n:] == -1).all())
            mb = n // 4
            a_agent, a_logs = _update(agent, R, boot, gae_fn, groups, B, width, args, legal_csr=csr,
                                      mb_fn=fixed_minibatches(n, mb, 4), mb=mb)
            b_agent, b_logs = _update(agent, RP, bootp, gae_p, groups_p, BP, width, args, legal_csr=csr_p,
                                      mb_fn=fixed_minibatches(n, mb, 4), mb=mb, real_rows=n)
            keys = ("losses/policy_loss", "losses/value_loss", "losses/approx_kl", "losses/entropy",
                    "losses/clipfrac", "losses/explained_variance", "losses/value_mean", "losses/value_std",
                    "losses/return_std")
            _assert_same(self, a_agent, b_agent, a_logs, b_logs, keys=keys)
            if mode == "grouped":
                self.assertEqual(b_logs["losses/old_logprob_recompute_max"], 0.0)
            self.assertLess(b_logs["losses/old_logprob_recompute_max_abs_diff"], 1e-4)
            # GAE of the padding rows is zero and the real rows' equals the unpadded
            adv, ret = gae_p(RP["rewards"], RP["values"], RP["dones"], RP["actions"], torch.zeros(1, G),
                             bootp["next_done"].view(1, -1))
            adv0, _ = gae_fn(R["rewards"], R["values"], R["dones"], R["actions"], torch.zeros(1, G),
                             boot["next_done"].view(1, -1))
            self.assertTrue(torch.equal(adv[:n], adv0))
            self.assertTrue(bool((adv[n:] == 0).all()) and bool((ret[n:] == 0).all()))
        self._padded_privileged_critic_norm_obs()
        # real_rows without minibatch_indices is refused (padding rows would enter minibatches)
        with self.assertRaises(ValueError):
            _update(agent, RP, bootp, gae_p, groups_p, BP, width, args, legal_csr=csr_p, real_rows=n)

    def _padded_privileged_critic_norm_obs(self):
        # the trainer's configuration: privileged critic (full-batch value forward over the padded rows, return
        # statistics, normalizer update and diagnostics on the real rows only) and --norm-obs (the agent's and the
        # critic's observation normalizers updated from the real rows only): padded == unpadded, bitwise
        import torch

        from py_rl.cleanrl.cleanrl.ppo_ragged import fixed_minibatches, ragged_update_inputs
        from py_rl.cleanrl.cleanrl.privileged_critic import PrivilegedCritic
        from py_rl.cleanrl.cleanrl.spatial_agent import observation_sizes

        ch, sc = observation_sizes()
        d = ch * 11 * 11 + sc
        agent, batch, _padded = _rollout(seed=30024, B_target=60, d=d, priv=True, norm_obs=True)
        torch.manual_seed(30025)
        critic = PrivilegedCritic(d, norm_obs=True, hidden_channels=8)
        args = _args()
        args.norm_obs, args.privileged_critic = True, True
        args.update_epochs = 2
        R, boot, gae_fn, groups, B, width, csr, n = ragged_update_inputs(batch, torch.device("cpu"), args, 32)
        self.assertIsNotNone(R["priv_obs"])
        RP, bootp, gae_p, groups_p, BP, _w, csr_p, _n = ragged_update_inputs(batch, torch.device("cpu"), args, 32,
                                                                            pad_rows=n + 11)
        mb = n // 4
        a_agent, a_logs = _update(agent, R, boot, gae_fn, groups, B, width, args, legal_csr=csr,
                                  mb_fn=fixed_minibatches(n, mb, 4), mb=mb, critic=critic)
        b_agent, b_logs = _update(agent, RP, bootp, gae_p, groups_p, BP, width, args, legal_csr=csr_p,
                                  mb_fn=fixed_minibatches(n, mb, 4), mb=mb, real_rows=n, critic=critic)
        keys = sorted(k for k in a_logs if k.startswith("privileged_critic/") or k in (
            "losses/policy_loss", "losses/value_loss", "losses/approx_kl", "losses/entropy", "losses/clipfrac",
            "losses/explained_variance"))
        self.assertTrue(any(k.startswith("privileged_critic/") for k in keys), sorted(a_logs))
        _assert_same(self, a_agent, b_agent, a_logs, b_logs, keys=keys)
        ca, cb = a_agent.privileged_critic_after, b_agent.privileged_critic_after
        for (k, va), (_, vb) in zip(ca.state_dict().items(), cb.state_dict().items()):
            self.assertTrue(torch.equal(va, vb), k)  # weights, PopArt return stats and the obs normalizer
        self.assertIsNotNone(a_agent.obs_normalizer)
        self.assertAlmostEqual(float(ca.obs_normalizer.count), 1e-4 + n, places=2)  # updated from the n real rows

    def test_csr_legacy_recompute(self):
        import torch

        from py_rl.cleanrl.cleanrl.ppo_ragged import ragged_update_inputs

        agent, batch, padded = _rollout(seed=30022)
        args = _args()
        args.old_logprob_recompute_mode = "legacy"
        args.old_logprob_recompute_tol = 1e-4
        R, boot, gae_fn, groups, B, width, csr, _n = ragged_update_inputs(batch, torch.device("cpu"), args, 32)
        _, logs = _update(agent, R, boot, gae_fn, groups, B, width, args, legal_csr=csr)
        self.assertLess(logs["losses/old_logprob_recompute_max_abs_diff"], 1e-4)


class OldLogprobFromRecomputeTest(unittest.TestCase):
    """--rollout-autocast bf16 (args.old_logprob_from_recompute): the PPO ratio uses the fp32 recompute as the old
    logprobs, so a rollout whose stored logprobs carry rounding noise trains exactly like one without it; a difference
    over tol warns, one over 10 x tol (or not finite) stops the run, and without the flag nothing changes."""

    def _noisy(self, R, scale, seed=5):
        import torch
        g = torch.Generator().manual_seed(seed)
        noisy = dict(R)
        noisy["logprobs"] = R["logprobs"] + scale * (2 * torch.rand(R["logprobs"].shape, generator=g) - 1)
        return noisy

    def _check(self, mode):
        import contextlib
        import io

        import torch

        from py_rl.cleanrl.cleanrl.ppo_ragged import ragged_update_inputs

        agent, batch, _padded = _rollout(seed=30023)
        args = _args()
        args.old_logprob_recompute_mode = mode
        args.old_logprob_recompute_tol = 0.01
        R, boot, gae_fn, groups, B, width, csr, _n = ragged_update_inputs(batch, torch.device("cpu"), args, 32)
        before = R["logprobs"].clone()
        ref_agent, ref_logs = _update(agent, R, boot, gae_fn, groups, B, width, args, legal_csr=csr)
        noisy = self._noisy(R, 0.05)  # bf16-sized noise, over tol, under 10 x tol
        with self.assertRaises(RuntimeError):  # the default path: unchanged hard error
            _update(agent, noisy, boot, gae_fn, groups, B, width, args, legal_csr=csr)
        args_fr = copy.copy(args)
        args_fr.old_logprob_from_recompute = True
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            fr_agent, fr_logs = _update(agent, noisy, boot, gae_fn, groups, B, width, args_fr, legal_csr=csr)
        self.assertIn("[RECOMPUTE] warning", buf.getvalue())
        _assert_same(self, ref_agent, fr_agent, ref_logs, fr_logs,
                     keys=("losses/policy_loss", "losses/value_loss", "losses/approx_kl", "losses/entropy",
                           "losses/clipfrac"))
        self.assertGreater(fr_logs["losses/old_logprob_recompute_max_abs_diff"], 0.01)
        self.assertLess(fr_logs["losses/old_logprob_recompute_margin"], 0.0)
        self.assertNotIn("losses/old_logprob_recompute_margin", ref_logs)
        self.assertTrue(torch.equal(noisy["logprobs"], self._noisy(R, 0.05)["logprobs"]))  # the buffer is untouched
        self.assertTrue(torch.equal(R["logprobs"], before))
        with self.assertRaises(RuntimeError):  # over 10 x tol: still a hard error
            _update(agent, self._noisy(R, 0.5), boot, gae_fn, groups, B, width, args_fr, legal_csr=csr)
        # within tol: no warning, and the same update again
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            q_agent, q_logs = _update(agent, self._noisy(R, 0.005), boot, gae_fn, groups, B, width, args_fr,
                                      legal_csr=csr)
        self.assertNotIn("[RECOMPUTE] warning", buf.getvalue())
        _assert_same(self, ref_agent, q_agent, ref_logs, q_logs,
                     keys=("losses/policy_loss", "losses/value_loss", "losses/approx_kl"))

    def test_grouped(self):
        self._check("grouped")

    def test_legacy(self):
        self._check("legacy")

    def test_grouped_needs_every_group(self):
        import torch

        from py_rl.cleanrl.cleanrl.ppo_ragged import ragged_update_inputs

        agent, batch, _padded = _rollout(seed=30024)
        args = _args()
        args.old_logprob_recompute_tol = 0.01
        args.recompute_sample_every = 2
        args.old_logprob_from_recompute = True
        R, boot, gae_fn, groups, B, width, csr, _n = ragged_update_inputs(batch, torch.device("cpu"), args, 32)
        with self.assertRaises(RuntimeError):
            _update(agent, R, boot, gae_fn, groups, B, width, args, legal_csr=csr)


if __name__ == "__main__":
    unittest.main()
