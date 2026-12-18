"""spatial_resnet_any "+coord_planes_v1" (opt-in coordinate planes; docs/tribes-maps/changelog/sizecurr.md).

Synthetic (no checkpoint, no engine): the planes' values (x / (W - 1), y / (H - 1), edge distance / 15, zero on
padding); flag off = the network of the base revision bit for bit (same parameters from the same seed, same outputs;
checked against the base revision's spatial_any.py from git, skipped without git); flag on = function-preserving at
the start (zero conv), padding-invariant (11x11 padded to 14/16 gives the unpadded result) and position-aware once
trained (a non-zero conv changes the output); the factory and init_from rules (may be added, never dropped).
"""

import importlib.util
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from py_rl.cleanrl.cleanrl import spatial_any as SA

REPO = Path(__file__).resolve().parents[2]
BASE_REV = "6272e6de"  # the branch point (exp/kevin-econ-12tribes) before this change
PHASE1_N = 63913
ATOL = 1e-5


def _clean_env(extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("POLYVISION_")}
    env.update(extra)
    return patch.dict(os.environ, env, clear=True)


def _agent(module=SA, board_size=11, **kw):
    envs = SimpleNamespace(single_observation_space=None, single_action_space=SimpleNamespace(n=PHASE1_N))
    return module.SpatialAnyAgent(envs, max_legal_actions=512, legal_action_feature_dim=50, legal_int_columns=True,
                                  board_size=board_size, **kw)


def _legal(B, K, n_types, side=11, seed=1):
    g = torch.Generator().manual_seed(seed)
    feats = SA.append_legal_int_columns(torch.rand(B, K, 47, generator=g), torch.randint(0, n_types, (B, K), generator=g),
                                        torch.randint(-1, side * side, (B, K), generator=g),
                                        torch.randint(-1, side * side, (B, K), generator=g))
    return dict(legal_global_ids=torch.zeros(B, K, dtype=torch.long),
                legal_action_valid_mask=torch.ones(B, K, dtype=torch.bool), legal_action_features=feats)


def _pad_obs(x, channels, side, pad_to):
    B = x.shape[0]
    planes = x[:, : channels * side * side].view(B, channels, side, side)
    big = torch.zeros(B, channels, pad_to, pad_to, dtype=x.dtype)
    big[:, :, :side, :side] = planes
    return torch.cat([big.flatten(1), x[:, channels * side * side:]], dim=1)


def _base_module():
    """The base revision's spatial_any.py as a module (None without git)."""
    try:
        src = subprocess.run(["git", "show", f"{BASE_REV}:py_rl/cleanrl/cleanrl/spatial_any.py"], cwd=REPO,
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    tmp = tempfile.NamedTemporaryFile("w", suffix="_spatial_any_base.py", delete=False)
    tmp.write(src)
    tmp.close()
    spec = importlib.util.spec_from_file_location("spatial_any_base", tmp.name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    os.unlink(tmp.name)
    return mod


class PlanesTest(unittest.TestCase):
    def test_values(self):
        mask = SA.board_mask(1, 6, 6, torch.tensor([[3, 5]]))  # W = 3 along x, H = 5 along y, padded to 6
        c = SA.coord_planes(mask)[0]
        self.assertEqual(tuple(c.shape), (3, 6, 6))
        self.assertEqual(float(c[:, 3:, :].abs().sum() + c[:, :, 5:].abs().sum()), 0.0)  # zero on padding
        self.assertAlmostEqual(float(c[0, 2, 0]), 1.0)
        self.assertAlmostEqual(float(c[0, 1, 4]), 0.5)
        self.assertAlmostEqual(float(c[1, 0, 4]), 1.0)
        self.assertAlmostEqual(float(c[1, 2, 2]), 0.5)
        self.assertAlmostEqual(float(c[2, 1, 2]), 1.0 / SA.COORD_EDGE_SCALE)  # centre: one tile from the x edges
        self.assertEqual(float(c[2, 0, 2]), 0.0)
        # per row: two boards of different sizes in one batch
        m2 = SA.board_mask(2, 14, 14, torch.tensor([[11, 11], [14, 14]]))
        c2 = SA.coord_planes(m2)
        self.assertAlmostEqual(float(c2[0, 0, 10, 0]), 1.0)
        self.assertAlmostEqual(float(c2[1, 0, 13, 0]), 1.0)
        self.assertAlmostEqual(float(c2[1, 2, 6, 6]), 6.0 / SA.COORD_EDGE_SCALE)

    def test_suffix_parsing(self):
        self.assertTrue(SA.has_coord_planes("spatial_resnet_any+coord_planes_v1"))
        self.assertTrue(SA.has_coord_planes("spatial_resnet_any+coord_planes_v1+nseat_value"))
        self.assertFalse(SA.has_coord_planes("spatial_resnet_any+nseat_value"))
        self.assertFalse(SA.has_coord_planes("spatial_resnet_any+coord_planes"))


class FlagOffTest(unittest.TestCase):
    def setUp(self):
        self._env = _clean_env({"POLYVISION_RULES": "tribes_2020"})
        self._env.start()

    def tearDown(self):
        self._env.stop()

    def test_flag_off_is_the_base_network_bit_for_bit(self):
        base = _base_module()
        if base is None:
            self.skipTest("git (for the base revision) not available")
        torch.manual_seed(7)
        new = _agent(SA, nseat_value=True)
        torch.manual_seed(7)
        old = _agent(base, nseat_value=True)
        self.assertIsNone(new.spatial_backbone.coord_stem)
        sn, so = new.state_dict(), old.state_dict()
        self.assertEqual(list(sn), list(so))
        for k in sn:
            torch.testing.assert_close(sn[k], so[k], rtol=0, atol=0)
        g = torch.Generator().manual_seed(3)
        x = torch.rand(3, new.spatial_dim + new.scalar_dim, generator=g)
        legal = _legal(3, 30, new.action_type_embedding.num_embeddings)
        with torch.no_grad():
            torch.testing.assert_close(new.get_action_distribution(x, **legal).logits,
                                       old.get_action_distribution(x, **legal).logits, rtol=0, atol=0)
            torch.testing.assert_close(new.get_value(x), old.get_value(x), rtol=0, atol=0)


class FlagOnTest(unittest.TestCase):
    def setUp(self):
        self._env = _clean_env({"POLYVISION_RULES": "tribes_2020"})
        self._env.start()

    def tearDown(self):
        self._env.stop()

    def test_zero_start_padding_invariance_and_effect(self):
        torch.manual_seed(7)
        off = _agent(SA).double()
        on = _agent(SA, coord_planes=True).double()
        missing, unexpected = on.load_state_dict(off.state_dict(), strict=False)
        self.assertEqual(sorted(missing), ["spatial_backbone.coord_stem.bias", "spatial_backbone.coord_stem.weight"])
        self.assertEqual(unexpected, [])
        g = torch.Generator().manual_seed(3)
        B = 3
        x = torch.rand(B, on.spatial_dim + on.scalar_dim, generator=g, dtype=torch.float64)
        legal = _legal(B, 30, on.action_type_embedding.num_embeddings)
        legal["legal_action_features"] = legal["legal_action_features"].double()
        with torch.no_grad():
            torch.testing.assert_close(on.get_action_distribution(x, **legal).logits,
                                       off.get_action_distribution(x, **legal).logits, rtol=0, atol=0)
            on.spatial_backbone.coord_stem.weight.normal_(0.0, 0.3, generator=torch.Generator().manual_seed(4))
            on.spatial_backbone.coord_stem.bias.normal_(0.0, 0.3, generator=torch.Generator().manual_seed(5))
            ref_v = on.get_value(x)
            ref_l = on.get_action_distribution(x, **legal).logits
            self.assertGreater(float((ref_v - off.get_value(x)).abs().max()), 1e-6)  # the planes now matter
            state = on.state_dict()
            for pad in (14, 16):
                ag = _agent(SA, board_size=pad, coord_planes=True).double()
                ag.load_state_dict(state)
                xp = _pad_obs(x, on.spatial_channels, 11, pad)
                hw = torch.tensor([[11, 11]] * B)
                torch.testing.assert_close(ag.get_value(xp, board_hw=hw), ref_v, rtol=0, atol=ATOL)
                torch.testing.assert_close(ag.get_action_distribution(xp, board_hw=hw, **legal).logits, ref_l,
                                           rtol=0, atol=ATOL)

    def test_factory(self):
        from py_rl.cleanrl.cleanrl.agent_factory import make_agent
        envs = SimpleNamespace(single_observation_space=None, single_action_space=SimpleNamespace(n=PHASE1_N))
        kw = dict(actor_mode="legal_features", legal_action_feature_dim=47, max_legal_actions=512)
        a = make_agent(envs, network_arch="spatial_resnet_any+coord_planes_v1+nseat_value", **kw)
        self.assertTrue(a.coord_planes and a.nseat_value)
        self.assertIsNotNone(a.spatial_backbone.coord_stem)
        self.assertIsNone(make_agent(envs, network_arch="spatial_resnet_any", **kw).spatial_backbone.coord_stem)
        with self.assertRaises(ValueError):
            make_agent(envs, network_arch="spatial_resnet_any+coord_planes_v2", **kw)

    def test_init_from_may_add_never_drop(self):
        from py_rl.cleanrl.cleanrl.agent_factory import make_agent
        from py_rl.cleanrl.cleanrl.init_from import InitFromError, apply_init_from
        envs = SimpleNamespace(single_observation_space=None, single_action_space=SimpleNamespace(n=PHASE1_N))
        kw = dict(actor_mode="legal_features", legal_action_feature_dim=47, max_legal_actions=512)
        meta = {"actor_mode": "legal_features", "map_width": 11, "map_height": 11, "observation_dim": 6424,
                "action_space_n": PHASE1_N, "legal_action_feature_dim": 47, "legal_action_feature_version": "v1",
                "phase1_environment_version": "phase1_v1"}
        with tempfile.TemporaryDirectory() as tmp:
            def save(agent, arch, name):
                path = os.path.join(tmp, name + ".cleanrl_model")
                torch.save(agent.state_dict(), path)
                with open(path + ".action_interface.json", "w") as f:
                    json.dump(dict(meta, network_arch=arch), f)
                return path

            torch.manual_seed(1)
            src = make_agent(envs, network_arch="spatial_resnet_any+nseat_value", **kw).eval()
            p = save(src, "spatial_resnet_any+nseat_value", "plain")
            arch = "spatial_resnet_any+nseat_value+coord_planes_v1"
            torch.manual_seed(2)
            dst = make_agent(envs, network_arch=arch, **kw).eval()
            rep = apply_init_from(dst, p, target_meta=dict(meta, network_arch=arch), network_arch=arch)
            self.assertEqual(sorted(rep["kept_fresh"]),
                             ["spatial_backbone.coord_stem.bias", "spatial_backbone.coord_stem.weight"])
            g = torch.Generator().manual_seed(5)
            x = torch.rand(2, 6424, generator=g)
            legal = dict(legal_global_ids=torch.randint(0, PHASE1_N, (2, 20), generator=g),
                         legal_action_valid_mask=torch.ones(2, 20, dtype=torch.bool),
                         legal_action_features=torch.rand(2, 20, 47, generator=g))
            with torch.no_grad():
                torch.testing.assert_close(dst.get_action_distribution(x, **legal).logits,
                                           src.get_action_distribution(x, **legal).logits, rtol=0, atol=0)
            p2 = save(dst, arch, "coord")
            back = make_agent(envs, network_arch="spatial_resnet_any+nseat_value", **kw)
            with self.assertRaises(InitFromError):
                apply_init_from(back, p2, target_meta=dict(meta, network_arch="spatial_resnet_any+nseat_value"),
                                network_arch="spatial_resnet_any+nseat_value")
            # and a strict load of a coord checkpoint into a plain network fails (the evaluators build from the
            # sidecar's network_arch, so they get the coord network)
            with self.assertRaises(RuntimeError):
                back.load_state_dict(torch.load(p2, weights_only=True))


if __name__ == "__main__":
    unittest.main()
