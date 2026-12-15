"""CHANGELOG 173: the privileged critic's input takes the extra polybots block from the actor's observation."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from py_rl.cleanrl.cleanrl import privileged_critic as pc


def layout(n_tiles=4, base_planes=2, pbx_planes=3, base_scalars=5, pbx_scalars=2):
    """A toy layout: base planes, pbx planes, base scalars, pbx scalars (the real order)."""
    pbx0 = base_planes * n_tiles
    pbx1 = pbx0 + pbx_planes * n_tiles
    s0 = pbx1 + base_scalars
    return SimpleNamespace(n_tiles=n_tiles, polybots_extra_start=pbx0, polybots_extra_end=pbx1,
                           legacy_scalar_start=pbx1, polybots_extra_scalar_start=s0,
                           polybots_extra_scalar_end=s0 + pbx_scalars, expected_obs_dim=s0 + pbx_scalars)


class FakeCritic(nn.Module):
    def __init__(self, lay, base_planes=2, pbx_planes=3):
        super().__init__()
        c = base_planes + pbx_planes
        self.spatial_backbone = SimpleNamespace(stem=nn.Sequential(nn.Conv2d(c, 4, 3, padding=1)))
        self.scalar_backbone = nn.Sequential(nn.Linear(lay.expected_obs_dim - lay.legacy_scalar_start, 6))


class ActorPbxTest(unittest.TestCase):
    def test_ranges(self):
        lay = layout()
        self.assertEqual(pc.actor_pbx_ranges(lay), [(8, 20), (25, 27)])
        off = layout(pbx_planes=0, pbx_scalars=0)
        self.assertEqual(pc.actor_pbx_ranges(off), [])

    def test_merge_copies_only_the_block_and_never_writes_its_inputs(self):
        lay = layout()
        rng = np.random.default_rng(0)
        priv = rng.normal(size=(3, lay.expected_obs_dim)).astype(np.float32)
        obs = rng.normal(size=(3, lay.expected_obs_dim)).astype(np.float32)
        priv[:, 8:20] = 0.0
        priv[:, 25:27] = 0.0
        p0, o0 = priv.copy(), obs.copy()
        out = pc.merge_actor_pbx(priv, obs, pc.actor_pbx_ranges(lay))
        np.testing.assert_array_equal(priv, p0)
        np.testing.assert_array_equal(obs, o0)
        np.testing.assert_array_equal(out[:, 8:20], obs[:, 8:20])
        np.testing.assert_array_equal(out[:, 25:27], obs[:, 25:27])
        keep = np.r_[0:8, 20:25]
        np.testing.assert_array_equal(out[:, keep], priv[:, keep])

    def test_merge_passthrough_and_shape_check(self):
        self.assertIsNone(pc.merge_actor_pbx(None, np.zeros((1, 3)), [(0, 1)]))
        a = np.ones((2, 3), np.float32)
        self.assertIs(pc.merge_actor_pbx(a, None, []), a)
        with self.assertRaises(ValueError):
            pc.merge_actor_pbx(a, np.zeros((2, 4), np.float32), [(0, 1)])

    def test_zeroing_keeps_outputs_when_the_block_was_zero(self):
        lay = layout()
        critic = FakeCritic(lay)
        removed = pc.zero_actor_pbx_weights(critic, lay)
        self.assertGreater(removed, 0.0)
        w = critic.spatial_backbone.stem[0].weight
        self.assertEqual(float(w[:, 2:5].abs().sum()), 0.0)
        self.assertGreater(float(w[:, :2].abs().sum()), 0.0)
        lin = critic.scalar_backbone[0].weight
        self.assertEqual(float(lin[:, 5:7].abs().sum()), 0.0)
        self.assertGreater(float(lin[:, :5].abs().sum()), 0.0)
        self.assertEqual(pc.zero_actor_pbx_weights(critic, lay), 0.0)  # idempotent
        # with zero weights, filling the block changes nothing
        x0 = torch.randn(2, 5, 2, 2)
        x1 = x0.clone()
        x0[:, 2:] = 0.0
        stem = critic.spatial_backbone.stem
        torch.testing.assert_close(stem(x0), stem(x1))
        s0 = torch.randn(2, 7)
        s1 = s0.clone()
        s0[:, 5:] = 0.0
        torch.testing.assert_close(critic.scalar_backbone(s0), critic.scalar_backbone(s1))

    def test_zeroing_resets_the_block_normaliser_stats(self):
        lay = layout()
        critic = FakeCritic(lay)
        critic.obs_normalizer = SimpleNamespace(mean=torch.full((lay.expected_obs_dim,), 0.5),
                                                var=torch.full((lay.expected_obs_dim,), 1e-9))
        pc.zero_actor_pbx_weights(critic, lay)
        m, v = critic.obs_normalizer.mean, critic.obs_normalizer.var
        for lo, hi in pc.actor_pbx_ranges(lay):
            self.assertTrue(bool((m[lo:hi] == 0).all()) and bool((v[lo:hi] == 1).all()))
        self.assertTrue(bool((m[:8] == 0.5).all()) and bool((v[20:25] == 1e-9).all()))

    def test_source_with_the_block_needs_the_merge(self):
        import json
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            ck = os.path.join(d, "m.cleanrl_model")
            with open(ck + ".action_interface.json", "w") as fh:
                json.dump({"privileged_critic": pc.PRIVILEGED_CRITIC_VERSION + pc.ACTOR_PBX_SUFFIX}, fh)
            with self.assertRaises(SystemExit):
                pc.check_actor_pbx_source(ck, merging=False)
            pc.check_actor_pbx_source(ck, merging=True)
            with open(ck + ".action_interface.json", "w") as fh:
                json.dump({"privileged_critic": pc.PRIVILEGED_CRITIC_VERSION}, fh)
            pc.check_actor_pbx_source(ck, merging=False)
            pc.check_actor_pbx_source(os.path.join(d, "none.cleanrl_model"), merging=False)  # no sidecar


if __name__ == "__main__":
    unittest.main()
