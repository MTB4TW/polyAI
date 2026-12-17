"""econ11 warm-started with the combat tribe inputs (+ the opponent-tribe guess head) plays exactly like econ11.

DESIGN invariant 2 (docs/tribes-maps/DESIGN.md section 0) for the tribe port (CHANGELOG 182): on real 11x11 polybots
positions (learner and opponent tribes varied, special tribes included, both seats, before and after first contact),
`--init-from econ11` into `spatial_resnet_composed+tribe_guess` with POLYVISION_TRIBE_INPUTS=1 gives the same logits
over the legal slots and the same value as econ11 on the same position without the 50 tribe scalars (atol 1e-5), for
single rows and for padded batches (rows of different legal widths together, and the full 512 padding). The
privileged critic (econ11's `privileged_critic_v2+actor_pbx_v1`), grown by `load_privileged_critic_for_init`, gives
the same V on the merged views (actor pbx columns merged in, as the ragged trainer does).

Needs the econ11 checkpoint (read only; ECON11_CHECKPOINT overrides the path) and engine_fast; skipped otherwise.
Dev map seeds 5001-5012 (a diagnostic, never a training or evaluation seed).
"""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

ECON11 = os.environ.get(
    "ECON11_CHECKPOINT",
    "/Users/kevinlai/repos/polyAI-wt-f3/runs/play/lev_econ11_5002k/model_checkpoint_5002649.cleanrl_model")
ARCH = "spatial_resnet_composed+tribe_guess"
SEEDS = range(5001, 5013)
ATOL = 1e-5


def _have_engine():
    try:
        import engine_fast  # noqa: F401
    except ImportError:
        return False
    return True


@unittest.skipUnless(os.path.isfile(ECON11) and os.path.isfile(ECON11 + ".action_interface.json") and _have_engine(),
                     "needs the econ11 checkpoint and engine_fast")
class Econ11TribeWarmStartTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pol_env.Tribes.py import environment_contract as C
        from pol_env.Tribes.py import polybots_env as pe

        cls._environ = dict(os.environ)
        for k in [k for k in os.environ if k.startswith("POLYVISION_")]:
            os.environ.pop(k)
        os.environ.update({
            "POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots",
            "POLYVISION_COMBAT_LEAGUE": "0", "POLYVISION_POLYBOTS_OPPONENT": "rush", "POLYVISION_MAX_TURNS": "20",
            "POLYVISION_PRIVILEGED_OBS": "1", "POLYVISION_TRIBE_INPUTS": "1",
            "POLYVISION_POLYBOTS_LEARNER_TRIBES": "10,4,3,16", "POLYVISION_POLYBOTS_OPPONENT_TRIBES": "7,13,17,5,10",
            "POLYVISION_POLYBOTS_SWAP_PROB": "0.5", "POLYVISION_COMPACT_LEGAL_INFO": "0",
            "POLYVISION_MAX_LEGAL_ACTIONS": "512"})
        cls.meta = C.read_checkpoint_metadata(ECON11)
        pe.use_checkpoint_interface(cls.meta, source="--init-from checkpoint", growable=(C.TRIBE_INPUTS_ENV_VAR,))
        env = pe.PolybotsCombatEnv()
        cls.env_meta = dict(env.encoder.metadata(actor_mode="legal_features", max_legal_actions=512),
                            network_arch=ARCH)
        cls.rules = env.encoder.wrapper.RULES_VERSION
        cls.layout = C.observation_layout(11, 11, cls.rules, False, True, True, tribe_inputs=True)
        rows = []
        rng = np.random.default_rng(7)
        for seed in SEEDS:
            obs, info = env.reset(seed=seed, options={"map_seed": seed})
            for step in range(400):
                if step % 3 == 0:
                    rows.append((np.asarray(obs, np.float32).copy(),
                                 np.asarray(info[C.PRIVILEGED_OBS_INFO_KEY], np.float32).copy(),
                                 np.asarray(info["legal_global_ids_padded"]).reshape(-1).copy(),
                                 np.asarray(info["legal_action_valid_mask"], bool).reshape(-1).copy(),
                                 np.asarray(info["legal_action_features_padded"], np.float32).reshape(512, -1).copy(),
                                 int(env.learner_seat)))
                ids = np.asarray(info["legal_global_ids_padded"]).reshape(-1)
                valid = np.flatnonzero(np.asarray(info["legal_action_valid_mask"], bool).reshape(-1))
                obs, _r, term, trunc, info = env.step(int(ids[int(rng.choice(valid))]))
                if term or trunc:
                    break
        env.close()
        cls.rows = rows

    @classmethod
    def tearDownClass(cls):
        os.environ.clear()
        os.environ.update(cls._environ)

    # --- helpers ------------------------------------------------------------------------------------------------
    def strip(self, x):
        a, b = self.layout.tribe_scalar_start, self.layout.tribe_scalar_end
        return np.concatenate([x[..., :a], x[..., b:]], axis=-1)

    def models(self):
        from py_rl.cleanrl.cleanrl.agent_factory import make_agent
        from py_rl.cleanrl.cleanrl.init_from import apply_init_from

        n = int(self.meta["action_space_n"])
        envs = SimpleNamespace(single_observation_space=None, single_action_space=SimpleNamespace(n=n))
        with patch.dict(os.environ, {"POLYVISION_TRIBE_INPUTS": "0"}):
            src = make_agent(envs, network_arch="spatial_resnet_composed", actor_mode="legal_features",
                             max_legal_actions=512, legal_action_feature_dim=161)
        src.load_state_dict(torch.load(ECON11, map_location="cpu", weights_only=True))
        torch.manual_seed(123)
        tgt = make_agent(envs, network_arch=ARCH, actor_mode="legal_features", max_legal_actions=512,
                         legal_action_feature_dim=161)
        report = apply_init_from(tgt, ECON11, target_meta=self.env_meta, network_arch=ARCH)
        return src.eval(), tgt.eval(), report

    def batch(self, idx, width=None):
        obs = np.stack([self.rows[i][0] for i in idx])
        ids = np.stack([self.rows[i][2] for i in idx]).astype(np.int64)
        valid = np.stack([self.rows[i][3] for i in idx])
        feats = np.stack([self.rows[i][4] for i in idx])
        if width is not None:
            ids, valid, feats = ids[:, :width], valid[:, :width], feats[:, :width]
        legal = dict(legal_global_ids=torch.as_tensor(ids), legal_action_valid_mask=torch.as_tensor(valid),
                     legal_action_features=torch.as_tensor(feats))
        return torch.as_tensor(self.strip(obs)), torch.as_tensor(obs), legal

    def assert_same(self, src, tgt, idx, width=None):
        x_old, x_new, legal = self.batch(idx, width)
        with torch.no_grad():
            a = src.get_action_distribution(x_old, **legal).logits
            b = tgt.get_action_distribution(x_new, **legal).logits
            v = legal["legal_action_valid_mask"]
            torch.testing.assert_close(a[v], b[v], rtol=0, atol=ATOL)
            torch.testing.assert_close(a.argmax(-1), b.argmax(-1))
            torch.testing.assert_close(src.get_value(x_old), tgt.get_value(x_new), rtol=0, atol=ATOL)

    # --- tests ----------------------------------------------------------------------------------------------------
    def test_positions_cover_seats_contact_and_tribes(self):
        from pol_env.Tribes.py import environment_contract as C
        s = self.layout.tribe_scalar_start
        met = {bool(r[0][s + C.TRIBE_MET_OFFSET] > 0.5) for r in self.rows}
        seats = {r[5] for r in self.rows}
        own = {int(np.argmax(r[0][s:s + 16])) for r in self.rows}
        self.assertEqual(met, {False, True})
        self.assertEqual(seats, {1, 2})
        self.assertGreaterEqual(len(own), 3)
        self.assertGreater(len(self.rows), 100)

    def test_logits_and_value_identical_row_by_row(self):
        src, tgt, report = self.models()
        self.assertTrue(any("tribe_guess" in k for k in report["kept_fresh"]), report["kept_fresh"])
        for i in range(len(self.rows)):
            k = int(self.rows[i][3].sum())
            self.assert_same(src, tgt, [i], width=max(1, k))

    def test_logits_and_value_identical_in_padded_batches(self):
        src, tgt, _ = self.models()
        order = np.random.default_rng(0).permutation(len(self.rows))
        for chunk in np.array_split(order, max(1, len(order) // 16)):
            idx = chunk.tolist()
            width = int(max(self.rows[i][3].sum() for i in idx))
            width = min(512, ((width + 31) // 32) * 32)  # --trim-legal-padding's rounding to 32
            self.assert_same(src, tgt, idx, width=width)
            self.assert_same(src, tgt, idx, width=None)   # the full 512 padding

    def test_new_inputs_are_read_through_zero_weights(self):
        """The tribe block can be anything at the start: zeroing or scrambling it changes nothing."""
        _, tgt, _ = self.models()
        x_old, x_new, legal = self.batch(list(range(min(32, len(self.rows)))))
        a, b = self.layout.tribe_scalar_start, self.layout.tribe_scalar_end
        x2 = x_new.clone()
        x2[:, a:b] = torch.rand(x2.shape[0], b - a)
        with torch.no_grad():
            torch.testing.assert_close(tgt.get_action_distribution(x_new, **legal).logits,
                                       tgt.get_action_distribution(x2, **legal).logits, rtol=0, atol=ATOL)

    def test_privileged_critic_grows_with_actor_pbx(self):
        from pol_env.Tribes.py import environment_contract as C
        from py_rl.cleanrl.cleanrl.privileged_critic import (
            PrivilegedCritic, actor_pbx_ranges, load_privileged_critic_for_init, merge_actor_pbx,
        )
        if not os.path.isfile(ECON11 + ".privileged_critic.pt"):
            self.skipTest("econ11 has no privileged critic file")
        old_layout = C.observation_layout(11, 11, self.rules, False, True, True, tribe_inputs=False)
        new_ranges = actor_pbx_ranges(self.layout)
        self.assertEqual(new_ranges, actor_pbx_ranges(old_layout))  # the tribe block is after both pbx ranges
        with patch.dict(os.environ, {"POLYVISION_TRIBE_INPUTS": "0"}):
            old = PrivilegedCritic(int(old_layout.expected_obs_dim), value_norm=True)
            self.assertTrue(load_privileged_critic_for_init(old, ECON11))
        new = PrivilegedCritic(int(self.layout.expected_obs_dim), value_norm=True)
        self.assertTrue(load_privileged_critic_for_init(new, ECON11))
        obs = np.stack([r[0] for r in self.rows])
        priv = np.stack([r[1] for r in self.rows])
        merged = merge_actor_pbx(priv, obs, new_ranges)
        s = self.layout.tribe_scalar_start
        self.assertTrue((priv[:, s + C.TRIBE_OPPONENT_OFFSET:s + C.TRIBE_OPPONENT_OFFSET + 16].sum(1) == 1).all(),
                        "the privileged view reveals the opponent's tribe")
        with torch.no_grad():
            x_old, x_new = torch.as_tensor(self.strip(merged)), torch.as_tensor(merged)
            # the network's own output (standardised units, O(1)) to 1e-5; V in return units (|V| ~ 10) to float32
            # rounding (the grown first layer sums over 50 more, zero-weight, columns)
            torch.testing.assert_close(old.normalized(x_old), new.normalized(x_new), rtol=0, atol=ATOL)
            torch.testing.assert_close(old.values(x_old), new.values(x_new), rtol=3e-6, atol=ATOL)

    def test_anchor_adapter_strips_the_tribe_block_for_an_econ11_teacher(self):
        """--teacher checkpoint:econ11 in a tribe-input run (CHANGELOG 182): the interface check passes (version and
        observation size compared without the tribe block), the anchor runs at econ11's size on the run's rows with
        the 50 columns dropped, and its KL to econ11 itself (the warm start) is 0."""
        import gymnasium as gym
        from py_rl.cleanrl.cleanrl.anchor_kl import TribeStrippedAnchor, anchor_kl, check_interface, load_anchor

        n = int(self.meta["action_space_n"])
        D = int(self.layout.expected_obs_dim)
        spaces = SimpleNamespace(single_observation_space=gym.spaces.Box(-np.inf, np.inf, (D,), np.float32),
                                 single_action_space=SimpleNamespace(n=n))
        check_interface(self.meta, self.env_meta, ECON11)
        anchor = load_anchor(ECON11, spaces, torch.device("cpu"), expected_meta=self.env_meta)
        self.assertIsInstance(anchor, TribeStrippedAnchor)
        self.assertEqual(os.environ.get("POLYVISION_TRIBE_INPUTS"), "1")  # restored after building the anchor
        src, tgt, _ = self.models()
        idx = list(range(min(48, len(self.rows))))
        x_old, x_new, legal = self.batch(idx)
        with torch.no_grad():
            a = anchor.get_action_distribution(x_new, **legal).logits
            b = src.get_action_distribution(x_old, **legal).logits
            v = legal["legal_action_valid_mask"]
            torch.testing.assert_close(a[v], b[v], rtol=0, atol=ATOL)
            dist = tgt.get_action_distribution(x_new, **legal)
            kl = anchor_kl(anchor, dist, x_new, legal["legal_global_ids"], legal["legal_action_valid_mask"],
                           legal["legal_action_features"])
        self.assertLess(abs(float(kl)), 1e-5)
        # an anchor with a different interface is still refused
        bad = dict(self.meta, legal_action_feature_dim=47)
        with self.assertRaises(RuntimeError):
            check_interface(bad, self.env_meta, ECON11)


if __name__ == "__main__":
    unittest.main()
