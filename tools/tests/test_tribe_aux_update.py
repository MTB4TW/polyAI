"""--opponent-tribe-aux-coef in the shared PPO update (ppo_update.run_ppo_update; CHANGELOG 182).

On the econ line the PPO update body lives in ppo_update.py (both ppo.py and the ragged trainer call it), so the
tribe-guess auxiliary loss ported from origin/main (CHANGELOG 123 there, inline in ppo.py) is added there:
- coefficient 0 (the default): no tribe_guess scalars, and the guess head's zero output layer stays exactly zero
  (the PPO loss never reaches the head: its softmax is detached);
- coefficient > 0: tribe_guess/cross_entropy and the accuracies are logged and the head learns (its output layer
  moves off zero);
- the ragged trainer's argument preamble adds "+tribe_guess" and checks the flags (ppo_ragged.build_args).
No JVM needed (synthetic 11x11 rows with the tribe block).
"""
import copy
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from pol_env.Tribes.py import environment_contract as C


class _S:
    def scale(self, loss):
        return loss

    def unscale_(self, o):
        pass

    def step(self, o):
        o.step()

    def update(self):
        pass


class _P:
    def add(self, *a):
        pass


B, K, F = 24, 32, 47


class TribeAuxUpdateTest(unittest.TestCase):
    def setUp(self):
        p = patch.dict(os.environ, {"POLYVISION_RULES": "polytopia_2_15", "POLYVISION_PHASE": "2",
                                    "POLYVISION_COMBAT_MODE": "1", "POLYVISION_TRIBE_INPUTS": "1",
                                    "POLYVISION_MAX_TURNS": "20"})
        p.start()
        self.addCleanup(p.stop)
        from py_rl.cleanrl.cleanrl.action_types import build_global_action_catalog
        from py_rl.cleanrl.cleanrl.agent_factory import make_agent

        self.layout = C.observation_layout(11, 11, "polytopia_2_15", False, False, tribe_inputs=True)
        self.n = int(build_global_action_catalog(11, 11, True, "polytopia_2_15").total_size)
        envs = SimpleNamespace(single_observation_space=None, single_action_space=SimpleNamespace(n=self.n))
        torch.manual_seed(0)
        self.agent = make_agent(envs, network_arch="spatial_resnet_composed+tribe_guess", actor_mode="legal_features",
                                max_legal_actions=K, legal_action_feature_dim=F)

    def rollout(self):
        rng = np.random.default_rng(1)
        D = int(self.layout.expected_obs_dim)
        s = self.layout.tribe_scalar_start
        obs = torch.as_tensor(rng.normal(size=(B, D)) * 0.1, dtype=torch.float32)
        obs[:, s:self.layout.tribe_scalar_end] = 0.0
        priv = obs.clone()
        for i in range(B):
            own, opp = int(rng.integers(0, 16)), int(rng.integers(0, 16))
            obs[i, s + own] = priv[i, s + own] = 1.0
            priv[i, s + 16 + opp] = 1.0
            if i % 2:  # after contact: the policy sees it too
                obs[i, s + 16 + opp] = 1.0
                obs[i, s + C.TRIBE_MET_OFFSET] = priv[i, s + C.TRIBE_MET_OFFSET] = 1.0
        ids = torch.as_tensor(rng.integers(0, self.n, size=(B, K)), dtype=torch.long)
        valid = torch.as_tensor(rng.random((B, K)) < 0.7)
        valid[:, 0] = True
        feats = torch.as_tensor(rng.normal(size=(B, K, F)), dtype=torch.float32)
        slots = torch.zeros(B, dtype=torch.long)
        with torch.no_grad():
            _, _, logp, _, v = self.agent.get_action_and_value(obs, legal_global_ids=ids, legal_action_valid_mask=valid,
                                                               legal_action_features=feats, selected_slot=slots)
        R = {"obs": obs.view(B, 1, -1), "actions": ids[:, 0].view(B, 1), "logprobs": logp.view(B, 1),
             "rewards": torch.as_tensor(rng.normal(size=(B, 1)), dtype=torch.float32),
             "dones": torch.zeros(B, 1), "values": v.view(B, 1), "priv_obs": priv.view(B, 1, -1),
             "selected_slots": slots.view(B, 1), "teacher_slots": None,
             "legal_global_ids": ids.view(B, 1, K), "legal_action_valid_mask": valid.view(B, 1, K),
             "legal_action_features": feats.view(B, 1, K, F)}
        boot = {"next_obs": obs[-1:].clone(), "next_done": torch.zeros(1), "next_priv_obs": priv[-1:].clone()}
        return R, boot

    def update(self, coef):
        from py_rl.cleanrl.cleanrl.ppo import Args
        from py_rl.cleanrl.cleanrl.ppo_update import UpdateBatch, UpdateState, run_ppo_update

        agent = copy.deepcopy(self.agent)
        opt = torch.optim.Adam(agent.parameters(), lr=1e-3, eps=1e-5)
        st = UpdateState(agent=agent, optimizer=opt, device=torch.device("cpu"),
                         obs_shape=(int(self.layout.expected_obs_dim),), action_shape=(), action_n=self.n, legal_trim=0,
                         grad_scaler=_S(), update_autocast_dtype=None, non_critic_params=[], profiler=_P())
        a = Args()
        a.num_steps, a.num_envs, a.batch_size, a.minibatch_size, a.update_epochs = B, 1, B, B // 2, 2
        a.max_legal_actions, a.legal_action_feature_dim, a.actor_mode = K, F, "legal_features"
        a.anneal_lr, a.trim_legal_padding, a.target_kl = False, False, None
        a.opponent_tribe_aux_coef = coef
        R, boot = self.rollout()
        np.random.seed(3)
        stats = run_ppo_update(st, UpdateBatch(R=R, boot=boot, it=1, rollout_step=B, teacher_coef_now=0.0,
                                               behaviour_net=agent), a)
        return agent, dict(stats.logs)

    def test_off_logs_nothing_and_the_head_output_stays_zero(self):
        agent, logs = self.update(0.0)
        self.assertFalse(any(k.startswith("tribe_guess/") for k in logs))
        self.assertEqual(float(agent.tribe_guess_head[2].weight.detach().abs().sum()), 0.0)

    def test_on_logs_the_loss_and_trains_the_head(self):
        agent, logs = self.update(0.5)
        self.assertIn("tribe_guess/cross_entropy", logs)
        self.assertTrue(np.isfinite(logs["tribe_guess/cross_entropy"]))
        self.assertIn("tribe_guess/acc_precontact", logs)
        self.assertIn("tribe_guess/acc_postcontact", logs)
        self.assertGreater(float(agent.tribe_guess_head[2].weight.detach().abs().sum()), 0.0)

    def test_ragged_preamble_adds_the_arch_suffix_and_checks_flags(self):
        from py_rl.cleanrl.cleanrl import ppo as P
        args = SimpleNamespace(opponent_tribe_aux_coef=0.5, privileged_critic=True, actor_mode="legal_features",
                               network_arch="spatial_resnet_composed")
        P._configure_privileged_obs_and_tribe_guess(args, True)
        self.assertEqual(args.network_arch, "spatial_resnet_composed+tribe_guess")
        args = SimpleNamespace(opponent_tribe_aux_coef=0.5, privileged_critic=False, actor_mode="legal_features",
                               network_arch="spatial_resnet_composed")
        with self.assertRaises(SystemExit):
            P._configure_privileged_obs_and_tribe_guess(args, True)


if __name__ == "__main__":
    unittest.main()
