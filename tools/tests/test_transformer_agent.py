"""network_arch spatial_transformer_kq (CHANGELOG 150): interface, masking, invariances, isolation from the
ResNet-only tools, checkpoint round trip, init_from guard, and the golden file that locks every existing arch.

CPU only, no JVM. Every test class runs under the coach-v1 interface environment and under the default one.
"""
import copy
import math
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.arch_golden import CHECKPOINTS, COACH_INTERFACE_ENV, INTERFACE_VARS  # noqa: E402

ARCH = "spatial_transformer_kq"


def _clean_env(coach):
    env = {k: v for k, v in os.environ.items() if k not in INTERFACE_VARS}
    if coach:
        env.update(COACH_INTERFACE_ENV)
    return env


class _Base:
    COACH = True

    def setUp(self):
        self._env = mock.patch.dict(os.environ, _clean_env(self.COACH), clear=True)
        self._env.start()
        torch.set_num_threads(1)
        from pol_env.Tribes.py.environment_contract import observation_layout
        self.obs_dim = observation_layout(11, 11).expected_obs_dim
        self.n, self.fdim, self.kmax = (108821, 161, 512) if self.COACH else (63913, 47, 256)

    def tearDown(self):
        self._env.stop()

    def spaces(self):
        import gymnasium as gym
        return SimpleNamespace(single_observation_space=gym.spaces.Box(-1e9, 1e9, (self.obs_dim,)),
                               single_action_space=gym.spaces.Discrete(self.n))

    def make(self, arch=ARCH, seed=0, **kw):
        from py_rl.cleanrl.cleanrl.agent_factory import make_agent
        torch.manual_seed(seed)
        return make_agent(self.spaces(), network_arch=arch, actor_mode="legal_features",
                          max_legal_actions=self.kmax, legal_action_feature_dim=self.fdim, **kw)

    def inputs(self, b=3, k=37, seed=1):
        g = torch.Generator().manual_seed(seed)
        x = torch.rand(b, self.obs_dim, generator=g)
        ids = torch.randint(0, self.n, (b, k), generator=g)
        valid = torch.rand(b, k, generator=g) < 0.7
        valid[:, 0] = True
        feats = torch.rand(b, k, self.fdim, generator=g)
        ids[~valid] = 0
        feats[~valid] = 0
        return x, ids, valid, feats

    def fwd(self, agent, x, ids, valid, feats, slot=None):
        return agent.get_action_and_value(x, legal_global_ids=ids, legal_action_valid_mask=valid,
                                          legal_action_features=feats, selected_slot=slot, return_distribution=True)

    # 1
    def test_shapes_sampling_and_masking(self):
        a = self.make()
        x, ids, valid, feats = self.inputs()
        gid, slot, lp, ent, v, dist = self.fwd(a, x, ids, valid, feats)
        for t in (gid, slot, lp, ent):
            self.assertEqual(tuple(t.shape), (3,))
        self.assertEqual(tuple(v.shape), (3, 1))
        self.assertEqual(dist.logits.dtype, torch.float32)
        self.assertEqual(tuple(dist.logits.shape), (3, 37))
        raw = a.scores(*a.encode(x), ids, valid, feats)
        self.assertTrue(bool((raw[~valid] == -1e8).all()))
        s = dist.sample((1000,))
        self.assertTrue(bool(valid.gather(1, s.T).all()))
        self.assertTrue(torch.equal(gid, ids.gather(1, slot[:, None]).squeeze(1)))
        out = self.fwd(a, x, ids, valid, feats, slot=slot.view(3, 1))
        self.assertTrue(torch.equal(out[1], slot))
        bad = valid.clone()
        bad[1] = False
        with self.assertRaises(ValueError):
            self.fwd(a, x, ids, bad, feats)
        d2 = a.get_action_distribution(x, legal_global_ids=ids, legal_action_valid_mask=valid,
                                       legal_action_features=feats)
        self.assertTrue(torch.equal(d2.logits, dist.logits))
        self.assertTrue(torch.equal(a.get_value(x), v))

    # 2
    def test_bf16_autocast_keeps_float32_masked_logits(self):
        a = self.make()
        x, ids, valid, feats = self.inputs()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            raw = a.scores(*a.encode(x), ids, valid, feats)
            dist = self.fwd(a, x, ids, valid, feats)[5]
        self.assertEqual(raw.dtype, torch.float32)
        self.assertEqual(dist.logits.dtype, torch.float32)
        self.assertTrue(bool((raw[~valid] == -1e8).all()))

    # 3
    def test_slot_permutation_equivariance(self):
        a = self.make()
        x, ids, valid, feats = self.inputs()
        perm = torch.randperm(ids.shape[1], generator=torch.Generator().manual_seed(3))
        slot = torch.tensor([0, 0, 0])
        _, _, lp, _, _, d = self.fwd(a, x, ids, valid, feats, slot)
        inv = torch.argsort(perm)
        _, _, lp2, _, _, d2 = self.fwd(a, x, ids[:, perm], valid[:, perm], feats[:, perm], inv[slot])
        torch.testing.assert_close(d2.logits, d.logits[:, perm], atol=1e-6, rtol=0)
        torch.testing.assert_close(lp2, lp, atol=1e-6, rtol=0)

    # 4
    def test_padding_invariance(self):
        a = self.make()
        x, ids, valid, feats = self.inputs()
        _, _, _, _, v, d = self.fwd(a, x, ids, valid, feats, torch.zeros(3, dtype=torch.long))
        pad = 64
        ids2 = torch.cat([ids, torch.zeros(3, pad, dtype=ids.dtype)], 1)
        valid2 = torch.cat([valid, torch.zeros(3, pad, dtype=torch.bool)], 1)
        feats2 = torch.cat([feats, torch.zeros(3, pad, self.fdim)], 1)
        _, _, _, _, v2, d2 = self.fwd(a, x, ids2, valid2, feats2, torch.zeros(3, dtype=torch.long))
        torch.testing.assert_close(d2.logits[:, :37][valid], d.logits[valid], atol=1e-6, rtol=0)
        torch.testing.assert_close(d2.probs[:, :37], d.probs, atol=1e-6, rtol=0)
        self.assertTrue(torch.equal(v2, v))

    # 5
    def test_batch_independence(self):
        a = self.make()
        x, ids, valid, feats = self.inputs(b=8)
        _, _, _, _, v, d = self.fwd(a, x, ids, valid, feats, torch.zeros(8, dtype=torch.long))
        for i in range(8):
            s = slice(i, i + 1)
            _, _, _, _, vi, di = self.fwd(a, x[s], ids[s], valid[s], feats[s], torch.zeros(1, dtype=torch.long))
            torch.testing.assert_close(di.logits[valid[s]], d.logits[s][valid[s]], atol=1e-5, rtol=0)
            torch.testing.assert_close(vi, v[s], atol=1e-5, rtol=0)

    def _typed_ids(self, a, names):
        idx = [a.action_type_names.index(n) for n in names]
        return torch.tensor([[int(a.action_type_starts[i]) for i in idx]])

    # 6
    def test_tile_less_actions_do_not_read_tiles(self):
        a = self.make()
        with torch.no_grad():  # nonzero type_query and head so every term is live
            a.type_query.weight.normal_()
            a.head_out.weight.normal_()
        names = [n for n in a.action_type_names if not bool(a.action_type_has_tile[a.action_type_names.index(n)])]
        tile_name = next(n for i, n in enumerate(a.action_type_names) if bool(a.action_type_has_tile[i]))
        self.assertIn("END_TURN", names)
        ids = self._typed_ids(a, names[:3] + [tile_name])
        k = ids.shape[1]
        feats = torch.zeros(1, k, self.fdim)  # all coordinates (0, 0): the tile action sits on tile 0
        valid = torch.ones(1, k, dtype=torch.bool)
        x = torch.rand(1, self.obs_dim, generator=torch.Generator().manual_seed(5))
        cls, tiles = a.encode(x)
        base = a.scores(cls, tiles, ids, valid, feats)
        tiles2 = tiles.clone()
        tiles2[:, 0] += torch.randn_like(tiles2[:, 0])
        moved = a.scores(cls, tiles2, ids, valid, feats)
        self.assertTrue(torch.equal(moved[:, :3], base[:, :3]))
        self.assertFalse(torch.equal(moved[:, 3], base[:, 3]))

    # 6b (review finding 1): types whose legal features carry no coordinates take their tiles from the global id
    def test_id_tiled_actions_read_their_own_tiles(self):
        from pol_env.Tribes.py.environment_contract import COMBAT_EXTRA_ACTION_FAMILIES
        a = self.make()
        with torch.no_grad():
            a.type_query.weight.normal_()
            a.head_out.weight.normal_()
        fam = {n: n.split("/", 1)[0] for n in a.action_type_names}
        kinds = {n: ("pair" if f == "INFILTRATE" else COMBAT_EXTRA_ACTION_FAMILIES.get(f)) for n, f in fam.items()}
        names = [n for n, k in kinds.items() if k in ("tile", "pair")]
        if self.COACH:
            self.assertEqual(sorted(fam[n] for n in names),
                             sorted(["BUILD_ROAD", "DISBAND", "BURN_FOREST", "DESTROY", "MAKE_VETERAN",
                                     "HEAL_OTHERS", "CONVERT", "INFILTRATE"]))
        if not names:
            self.skipTest("this catalog has no id-tiled action types")
        x = torch.rand(1, self.obs_dim, generator=torch.Generator().manual_seed(7))
        cls, tiles = a.encode(x)
        for n in names:
            start = int(a.action_type_starts[a.action_type_names.index(n)])
            if kinds[n] == "tile":
                cases = [(start + 40, 40, 40), (start + 94, 94, 94)]  # tile 40 = (3, 7)
            else:
                cases = [(start + 40 * 121 + 94, 40, 94), (start + 94 * 121 + 41, 94, 41)]
            ids = torch.tensor([[c[0] for c in cases]])
            feats = torch.zeros(1, 2, self.fdim)  # coordinates (0, 0), as both feature paths emit for these types
            valid = torch.ones(1, 2, dtype=torch.bool)
            src, tgt = a.action_tiles(ids, feats)
            self.assertEqual(src[0].tolist(), [c[1] for c in cases], n)
            self.assertEqual(tgt[0].tolist(), [c[2] for c in cases], n)
            base = a.scores(cls, tiles, ids, valid, feats)
            self.assertNotEqual(float(base[0, 0]), float(base[0, 1]), n)
            t0 = tiles.clone()
            t0[:, 0] += torch.randn_like(t0[:, 0])
            self.assertTrue(torch.equal(a.scores(cls, t0, ids, valid, feats), base), n)
            for t in {cases[0][1], cases[0][2]}:
                t2 = tiles.clone()
                t2[:, t] += torch.randn_like(t2[:, t])
                self.assertFalse(torch.equal(a.scores(cls, t2, ids, valid, feats)[0, 0], base[0, 0]), (n, t))

    def test_feature_tiled_actions_unchanged_by_id(self):
        # MOVE keeps reading features[43:47], even when the id would decode to other tiles
        a = self.make()
        i = a.action_type_names.index("MOVE")
        f = torch.zeros(1, 1, self.fdim)
        f[0, 0, 43:47] = torch.tensor([0.3, 0.7, 0.4, 0.7])
        ids = torch.tensor([[int(a.action_type_starts[i]) + 5]])  # deliberately inconsistent id
        src, tgt = a.action_tiles(ids, f)
        self.assertEqual((int(src), int(tgt)), (40, 51))

    # 7
    def test_coordinate_convention_x_major(self):
        a = self.make()
        f = torch.zeros(1, 1, self.fdim)
        f[0, 0, 43:47] = torch.tensor([0.3, 0.7, 0.3, 0.7])  # (x=3, y=7) -> tile 3*11+7 = 40
        src, tgt = a.tile_indices(f)
        self.assertEqual((int(src), int(tgt)), (40, 40))
        # probe through scores(): only tile 40 perturbed changes the logit of a tile action at (3, 7)
        with torch.no_grad():
            a.head_out.weight.normal_()
        tile_name = next(n for i, n in enumerate(a.action_type_names) if bool(a.action_type_has_tile[i]))
        ids = self._typed_ids(a, [tile_name])
        valid = torch.ones(1, 1, dtype=torch.bool)
        cls, tiles = a.encode(torch.rand(1, self.obs_dim))
        base = a.scores(cls, tiles, ids, valid, f)
        for t in (39, 40, 7 * 11 + 3):
            t2 = tiles.clone()
            t2[:, t] += torch.randn_like(t2[:, t])
            changed = not torch.equal(a.scores(cls, t2, ids, valid, f), base)
            self.assertEqual(changed, t == 40, t)

    # 8
    def test_size_and_isolation_from_resnet_tools(self):
        from pol_env.Tribes.py import polybots_trim_policy
        from pol_env.Tribes.py.batched.opponents import snapshot_exact
        from py_rl.cleanrl.cleanrl.spatial_agent import SpatialResNetAgent
        counts = {}
        for arch, lo, hi in ((ARCH, 0.95e6, 1.15e6), (ARCH + "_wide", 2.8e6, 3.4e6)):
            a = self.make(arch)
            n = sum(p.numel() for p in a.parameters())
            counts[arch] = n
            if self.COACH:
                self.assertTrue(lo <= n <= hi, (arch, n))
            for m in a.modules():
                if isinstance(m, torch.nn.Linear):
                    self.assertNotEqual(m.in_features, self.obs_dim)
            for name in ("action_scorer", "spatial_backbone", "encode_state", "composed_actions"):
                self.assertFalse(hasattr(a, name), name)
            self.assertIsNone(polybots_trim_policy._parts(a))
            self.assertFalse(snapshot_exact.eligible(a))
            self.assertNotIsInstance(a, SpatialResNetAgent)
            self.assertFalse(any(k.startswith("scalar_backbone.0") for k in a.state_dict()))
        print(f"\n[transformer params coach={self.COACH}] {counts}")

    # 9
    def test_checkpoint_round_trip_and_incompatibility(self):
        a = self.make(seed=11)
        x, ids, valid, feats = self.inputs()
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "m.cleanrl_model")
            torch.save(a.state_dict(), p)
            sd = torch.load(p, map_location="cpu", weights_only=True)
        b = self.make(seed=99)
        b.load_state_dict(sd)
        self.assertTrue(torch.equal(self.fwd(a, x, ids, valid, feats, torch.zeros(3, dtype=torch.long))[5].logits,
                                    self.fwd(b, x, ids, valid, feats, torch.zeros(3, dtype=torch.long))[5].logits))
        with self.assertRaises(RuntimeError):
            self.make("spatial_resnet_composed").load_state_dict(sd)
        with self.assertRaises(RuntimeError):
            self.make().load_state_dict(self.make("spatial_resnet_composed").state_dict())
        with self.assertRaises(RuntimeError):
            self.make(ARCH + "_wide").load_state_dict(sd)

    # 10
    def test_train_eval_and_deepcopy_identical(self):
        a = self.make()
        x, ids, valid, feats = self.inputs()
        z = torch.zeros(3, dtype=torch.long)
        a.train()
        o1 = self.fwd(a, x, ids, valid, feats, z)
        a.eval()
        o2 = self.fwd(a, x, ids, valid, feats, z)
        c = copy.deepcopy(a)
        o3 = self.fwd(c, x, ids, valid, feats, z)
        for o in (o2, o3):
            self.assertTrue(torch.equal(o1[5].logits, o[5].logits))
            self.assertTrue(torch.equal(o1[4], o[4]))

    # 11
    def test_observation_normalisation_wrapper(self):
        from py_rl.cleanrl.cleanrl.obs_normalization import OBS_NORMALIZATION_VERSION
        a = self.make(observation_normalization=OBS_NORMALIZATION_VERSION)
        x, ids, valid, feats = self.inputs()
        out = self.fwd(a, x, ids, valid, feats)
        self.assertEqual(tuple(out[4].shape), (3, 1))
        self.assertTrue(a.kq_action_head)

    # 12
    def test_unknown_arch_still_refused(self):
        with self.assertRaises(ValueError):
            self.make("nonsense")
        with self.assertRaises(ValueError):
            from py_rl.cleanrl.cleanrl.transformer_agent import SpatialTransformerKQAgent
            SpatialTransformerKQAgent(self.spaces(), actor_mode="legal_only")

    def test_scalar_groups_cover_layout(self):
        from pol_env.Tribes.py.environment_contract import observation_layout
        from py_rl.cleanrl.cleanrl.transformer_agent import scalar_token_groups
        L = observation_layout(11, 11)
        g = scalar_token_groups(L)
        self.assertEqual(sum(e - s for _, s, e in g), L.scalar_dim)
        self.assertEqual(g[0][1], L.legacy_scalar_start)
        self.assertEqual(g[-1][2], L.expected_obs_dim)
        for (_, _, e), (_, s, _) in zip(g, g[1:]):
            self.assertEqual(e, s)  # contiguous, in order
        self.assertEqual(len(g), 20 if self.COACH else 11)


class CoachEnvTest(_Base, unittest.TestCase):
    COACH = True

    # 13
    def test_init_from_transformer_copies_and_resnet_refused(self):
        from py_rl.cleanrl.cleanrl.init_from import InitFromError, apply_init_from
        src = next((p for p in CHECKPOINTS["allfeat_1m"] if p.is_file()), None)
        if src is None:
            self.skipTest("allfeat 1M checkpoint absent")
        meta = json.load(open(str(src) + ".action_interface.json"))
        tgt_meta = dict(meta, network_arch=ARCH)
        with self.assertRaises(InitFromError):
            apply_init_from(self.make(), str(src), target_meta=tgt_meta, network_arch=ARCH)
        a = self.make(seed=3)
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "t.cleanrl_model")
            torch.save(a.state_dict(), p)
            json.dump(tgt_meta, open(p + ".action_interface.json", "w"))
            b = self.make(seed=4)
            rep = apply_init_from(b, p, target_meta=tgt_meta, network_arch=ARCH)
        self.assertEqual(rep["copied"], len(a.state_dict()))
        self.assertEqual(rep["kept_fresh"], [])
        for k, v in a.state_dict().items():
            self.assertTrue(torch.equal(v, b.state_dict()[k]), k)

    # review finding 5: --rollout-autocast bf16 / --update-precision bf16 on MPS, on fresh weights and on weights
    # scaled up to logit std about 1.2 and 4.8 (no trained transformer exists yet). Up to std 1.2 the drift is under
    # ROLLOUT_AUTOCAST_MIN_TOL; at std 4.8 it was 0.28, above it. A drift above --old-logprob-recompute-tol stops the
    # run at the recompute check rather than training silently on wrong old log-probs.
    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS unavailable")
    def test_mps_bf16_autocast_logits_and_drift(self):
        from py_rl.cleanrl.cleanrl.ppo_ragged import ROLLOUT_AUTOCAST_MIN_TOL
        x, ids, valid, feats = self.inputs(b=64, k=96, seed=30001)
        for scale in (1.0, 8.0, 32.0):
            a = self.make(seed=30002)
            with torch.no_grad():
                a.type_query.weight.normal_()
                a.head_out.weight.mul_(scale * 100)  # head_out starts at std 0.01
            a = a.to("mps")
            args = [t.to("mps") for t in (x, ids, valid, feats)]
            z = torch.zeros(64, dtype=torch.long, device="mps")
            ref = self.fwd(a, *args, z)
            with torch.autocast("mps", dtype=torch.bfloat16):
                out = self.fwd(a, *args, z)
                raw = a.scores(*a.encode(args[0]), *args[1:])
            self.assertEqual(out[5].logits.dtype, torch.float32)
            self.assertEqual(raw.dtype, torch.float32)
            self.assertTrue(bool((raw[~args[2]] == -1e8).all()))
            lp_ref = torch.log_softmax(ref[5].logits, -1)[args[2]]
            lp = torch.log_softmax(out[5].logits, -1)[args[2]]
            drift = float((lp - lp_ref).abs().max())
            spread = float(ref[5].logits[args[2]].std())
            print(f"\n[mps bf16] scale={scale} logit std={spread:.2f} max |dlogp|={drift:.4f}")
            if scale <= 8.0:
                self.assertLess(drift, ROLLOUT_AUTOCAST_MIN_TOL, (scale, spread))
            else:  # measured 0.28 at logit std 4.8: a sharp policy can exceed the tolerance (documented, not fixed)
                self.assertTrue(math.isfinite(drift))
            # bf16 update: a backward pass under autocast gives finite float32 gradients
            a.zero_grad()
            with torch.autocast("mps", dtype=torch.bfloat16):
                o = self.fwd(a, *args, z)
                loss = -o[2].mean() + o[4].float().pow(2).mean()
            loss.backward()
            for n, p in a.named_parameters():
                if p.grad is not None:
                    self.assertEqual(p.grad.dtype, torch.float32, n)
                    self.assertTrue(bool(torch.isfinite(p.grad).all()), n)

    def test_golden_existing_archs_and_checkpoints_unchanged(self):
        # every checkpoint present on this machine must be checked, never silently skipped (review finding 6)
        present = all(any(p.is_file() for p in paths) for paths in CHECKPOINTS.values())
        cmd = [sys.executable, str(REPO / "tools/arch_golden.py"), "--check",
               str(REPO / "tools/tests/data/arch_golden.json")] + (["--require-checkpoints"] if present else [])
        p = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO))
        self.assertEqual(p.returncode, 0, p.stdout[-3000:] + p.stderr[-3000:])
        self.assertIn("golden OK", p.stdout)
        if present:
            self.assertNotIn("SKIPPED", p.stdout)
        print(f"\n[golden] {p.stdout.strip().splitlines()[-1]}")

    def test_golden_compare_reports_skipped_checkpoints(self):
        from tools.arch_golden import compare
        golden = {"e": {"archs": {"mlp": "a"}, "checkpoints": {"ck": "x", "ck2": "y"}}}
        cur = {"e": {"archs": {"mlp": "a"}, "checkpoints": {"ck2": "y"}}}
        self.assertEqual(compare(golden, cur), ([], ["e/ck: checkpoint absent here"]))
        self.assertEqual(compare(golden, cur, require_checkpoints=True), (["e/ck: checkpoint absent here"], []))
        cur["e"]["checkpoints"]["ck2"] = "z"
        self.assertEqual(compare(golden, cur)[0], ["e/ck2: checkpoint outputs differ"])


class DefaultEnvTest(_Base, unittest.TestCase):
    COACH = False


if __name__ == "__main__":
    unittest.main()
