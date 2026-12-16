"""Unit status added to a checkpoint without it (CHANGELOG 115): the growable --init-from interface, the widened
copy (tools/widen_checkpoint.py) and what refuses it. Offline (no JVM, no engine) except the last class."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from pol_env.Tribes.py import polybots_env as pe
from tools import widen_checkpoint as wc

B0_VERSION = "combat_v5_scaled_scalars_horizon_20+polybots_r124_v1+rules_polytopia_2_15_r2"
US_VERSION = "combat_v5_scaled_scalars_horizon_20+unit_status_v1+polybots_r124_v1+rules_polytopia_2_15_r2"
FINGERPRINT = "8dda48f09b15c629270b07a2f921c85d017772db454ef1ebc46f101ce02163a0"


def b0_like_meta():
    """B0's sidecar fields (Devin's Oumaji polybots policy), numbers as strings as it stores them."""
    return {"action_catalog_fingerprint": FINGERPRINT, "action_offset_table_hash": FINGERPRINT,
            "action_space_n": "93454", "global_action_space_n": "93454", "actor_mode": "legal_features",
            "canonicalizer_version": "flat-v1-structured", "catalog_version": "flat-v1",
            "legal_action_feature_dim": 47, "legal_action_feature_version": "v1_4_parity_spatial_and_cost",
            "map_height": "11", "map_width": "11", "max_legal_actions": "512", "network_arch": "spatial_resnet_composed",
            "observation_dim": "6695", "phase1_environment_version": B0_VERSION,
            "phase1_opening_version": "combat_no_scripted_opening_v1", "privileged_critic": "privileged_critic_v2"}


def save_source(tmp):
    """A random B0-shaped checkpoint (policy, sidecar, privileged critic with value-norm statistics)."""
    meta = b0_like_meta()
    torch.manual_seed(0)
    agent = wc.make_policy(meta)
    path = os.path.join(tmp, "src.cleanrl_model")
    torch.save(agent.state_dict(), path)
    Path(path + ".action_interface.json").write_text(json.dumps(meta))
    critic = wc.make_privileged_critic(meta, {"return_mean": 0})
    with torch.no_grad():
        critic.return_mean.fill_(3.0)
        critic.return_sq_mean.fill_(25.0)
        critic.return_stats_initialised.fill_(1.0)
    torch.save(critic.state_dict(), path + ".privileged_critic.pt")
    return path, meta, agent, critic


class GrowableInterfaceTest(unittest.TestCase):
    def test_unit_status_may_be_added_only_where_asked(self):
        meta = {"phase1_environment_version": B0_VERSION}
        with self.assertRaises(SystemExit):  # evaluators, league snapshots: the checkpoint's own interface only
            pe.use_checkpoint_interface(meta, {"POLYVISION_UNIT_STATUS": "1"})
        env = {"POLYVISION_UNIT_STATUS": "1"}
        got = pe.use_checkpoint_interface(meta, env, growable=("POLYVISION_UNIT_STATUS",))
        self.assertEqual((got["POLYVISION_UNIT_STATUS"], env["POLYVISION_UNIT_STATUS"]), ("1", "1"))
        env = {}
        pe.use_checkpoint_interface(meta, env, growable=("POLYVISION_UNIT_STATUS",))  # not asked: stays off
        self.assertEqual(env["POLYVISION_UNIT_STATUS"], "0")
        with self.assertRaises(SystemExit):  # never removed
            pe.use_checkpoint_interface({"phase1_environment_version": US_VERSION}, {"POLYVISION_UNIT_STATUS": "0"},
                                        growable=("POLYVISION_UNIT_STATUS",))
        with self.assertRaises(SystemExit):  # only that key grows
            pe.use_checkpoint_interface(meta, {"POLYVISION_COMBAT_EXTRA_ACTIONS": "DISBAND"},
                                        growable=("POLYVISION_UNIT_STATUS",))

    def test_ppo_init_from_passes_unit_status_as_growable(self):
        from py_rl.cleanrl.cleanrl import ppo

        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.cleanrl_model")
            Path(path + ".action_interface.json").write_text(json.dumps({"phase1_environment_version": B0_VERSION}))
            with patch.dict(os.environ, {"POLYVISION_ENGINE": "polybots", "POLYVISION_UNIT_STATUS": "1"}):
                got = ppo._polybots_interface_from_init(SimpleNamespace(init_from=path))
                self.assertEqual((got["POLYVISION_UNIT_STATUS"], os.environ["POLYVISION_UNIT_STATUS"]), ("1", "1"))
            with patch.dict(os.environ, {"POLYVISION_ENGINE": "polybots", "POLYVISION_COMBAT_EXTRA_ACTIONS": "DISBAND"}):
                with self.assertRaises(SystemExit):
                    ppo._polybots_interface_from_init(SimpleNamespace(init_from=path))

    def test_resume_takes_the_resumed_checkpoints_interface_from_a_clean_environment(self):
        from py_rl.cleanrl.cleanrl import ppo

        with tempfile.TemporaryDirectory() as d:  # a run started with --init-from B0 and POLYVISION_UNIT_STATUS=1
            path = os.path.join(d, "model_checkpoint_256.cleanrl_model")
            for f in (path, path + ".resume.pt"):
                Path(f).write_bytes(b"")
            Path(path + ".action_interface.json").write_text(json.dumps({"phase1_environment_version": US_VERSION}))
            args = SimpleNamespace(init_from=None, resume=d)
            with patch.dict(os.environ, {"POLYVISION_ENGINE": "polybots"}):
                os.environ.pop("POLYVISION_UNIT_STATUS", None)  # launch.sh resume after a Spot eviction
                got = ppo._polybots_interface_from_init(args)
                self.assertEqual((got["POLYVISION_UNIT_STATUS"], os.environ["POLYVISION_UNIT_STATUS"]), ("1", "1"))
            with patch.dict(os.environ, {"POLYVISION_ENGINE": "polybots", "POLYVISION_UNIT_STATUS": "0"}):
                with self.assertRaises(SystemExit):  # the run's interface, never another one
                    ppo._polybots_interface_from_init(args)
            with patch.dict(os.environ, {"POLYVISION_ENGINE": "tribes"}):
                os.environ.pop("POLYVISION_UNIT_STATUS", None)
                self.assertIsNone(ppo._polybots_interface_from_init(args))  # Tribes: unchanged
                self.assertNotIn("POLYVISION_UNIT_STATUS", os.environ)

    def test_launch_sh_keeps_unit_status_for_a_resume(self):
        text = (Path(__file__).resolve().parents[2] / "cluster" / "cloud" / "launch.sh").read_text()
        saved = text.split("for v in ", 1)[1].split("; do", 1)[0].split()
        self.assertIn("POLYVISION_UNIT_STATUS", saved)

    def test_auto_reset_keeps_the_critic_when_only_unit_status_is_added(self):
        from py_rl.cleanrl.cleanrl.init_from import _resolve_reset

        self.assertEqual(_resolve_reset("auto", B0_VERSION, US_VERSION), [])
        self.assertEqual(_resolve_reset("auto", "v5_human_information_parity", US_VERSION), ["critic."])


class VersionTest(unittest.TestCase):
    def test_unit_status_goes_where_register_env_puts_it(self):
        self.assertEqual(wc.unit_status_version(B0_VERSION), US_VERSION)
        self.assertEqual(wc.unit_status_version(US_VERSION), US_VERSION)
        self.assertEqual(wc.unit_status_version("combat_v5_scaled_scalars_horizon_20+rules_polytopia_2_15_r2"),
                         "combat_v5_scaled_scalars_horizon_20+unit_status_v1+rules_polytopia_2_15_r2")
        self.assertEqual(wc.unit_status_version("combat_v5_scaled_scalars_horizon_20+fog_memory_v1+extra_actions_disband"
                                                "+polybots_r124_v1+wrapper_rules_off_x+rules_polytopia_2_15_r2"),
                         "combat_v5_scaled_scalars_horizon_20+fog_memory_v1+unit_status_v1+extra_actions_disband"
                         "+polybots_r124_v1+wrapper_rules_off_x+rules_polytopia_2_15_r2")
        self.assertEqual(wc.unit_status_version("combat_v5_scaled_scalars_horizon_20"),
                         "combat_v5_scaled_scalars_horizon_20+unit_status_v1")

    def test_refusals(self):
        for bad in ({"phase1_environment_version": "v5_human_information_parity"},
                    dict(b0_like_meta(), phase1_environment_version=US_VERSION),
                    dict(b0_like_meta(), actor_mode="legal_only")):
            with self.assertRaises(SystemExit):
                wc.widened_meta(dict(b0_like_meta(), **bad))


class WidenRoundTripTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, self.tmp, True)
        self.src, self.meta, self.agent, self.critic = save_source(self.tmp)
        self.out = os.path.join(self.tmp, "wide", "w.cleanrl_model")
        self.wide = wc.widen(self.src, self.out)

    def test_sidecar_is_a_unit_status_checkpoints(self):
        w = json.loads(Path(self.out + ".action_interface.json").read_text())
        self.assertEqual(w, self.wide)
        self.assertEqual((w["observation_dim"], w["legal_action_feature_dim"], w["legal_action_feature_version"],
                          w["phase1_environment_version"]),
                         ("7300", 51, "v1_4_parity_spatial_and_cost+attack_outcome_v1", US_VERSION))
        prov = w["widened_from"]
        self.assertEqual(prov["sha256"], wc.sha256_of(self.src))
        self.assertEqual(prov["privileged_critic_sha256"], wc.sha256_of(self.src + ".privileged_critic.pt"))
        self.assertEqual((prov["source_observation_dim"], prov["source_phase1_environment_version"]), ("6695", B0_VERSION))
        self.assertEqual(sorted(prov["grown"]), ["action_feature_encoder.0.weight", "spatial_backbone.stem.0.weight"])
        for k, v in self.meta.items():  # everything else is the source's
            if k not in ("observation_dim", "legal_action_feature_dim", "legal_action_feature_version",
                         "phase1_environment_version"):
                self.assertEqual(w[k], v, k)
        with self.assertRaises(SystemExit):  # never over an existing copy by accident
            wc.widen(self.src, self.out)

    def test_zero_weights_on_the_new_inputs_and_the_rest_copied(self):
        src = torch.load(self.src, weights_only=True)
        out = torch.load(self.out, weights_only=True)
        self.assertEqual(tuple(out["spatial_backbone.stem.0.weight"].shape), (64, 59, 3, 3))
        self.assertEqual(tuple(out["action_feature_encoder.0.weight"].shape), (32, 51))
        self.assertTrue(torch.equal(out["spatial_backbone.stem.0.weight"][:, 54:], torch.zeros(64, 5, 3, 3)))
        self.assertTrue(torch.equal(out["action_feature_encoder.0.weight"][:, 47:], torch.zeros(32, 4)))
        self.assertEqual(wc.check_zero_growth(src, out, self.meta, self.wide), {"same": len(src) - 2, "grown": 2})
        csrc = torch.load(self.src + ".privileged_critic.pt")
        cout = torch.load(self.out + ".privileged_critic.pt")
        self.assertEqual(tuple(cout["spatial_backbone.stem.0.weight"].shape), (64, 59, 3, 3))
        self.assertEqual(float(cout["return_mean"]), 3.0)
        wc.check_zero_growth(csrc, cout, self.meta, self.wide)
        bad = dict(out)
        bad["action_feature_encoder.0.weight"] = out["action_feature_encoder.0.weight"].clone()
        bad["action_feature_encoder.0.weight"][0, 50] = 0.1
        with self.assertRaises(AssertionError):
            wc.check_zero_growth(src, bad, self.meta, self.wide)

    def test_same_logits_value_and_critic_on_any_unit_status_input(self):
        from py_rl.cleanrl.cleanrl.init_from import observation_layout_for

        wide = wc.make_policy(self.wide, torch.load(self.out, weights_only=True))
        layout = observation_layout_for(self.wide)
        g = torch.Generator().manual_seed(5)
        x_off = torch.rand(3, 6695, generator=g)
        x_on = torch.cat([x_off[:, :layout.unit_status_start], torch.rand(3, 605, generator=g) * 2,
                          x_off[:, layout.unit_status_start:]], dim=1)
        ids = torch.randint(0, 93454, (3, 40), generator=g)
        valid = torch.ones(3, 40, dtype=torch.bool)
        f_off = torch.rand(3, 40, 47, generator=g)
        f_on = torch.cat([f_off, torch.rand(3, 40, 4, generator=g) * 3], dim=-1)
        with torch.no_grad():
            a = self.agent.eval().get_action_distribution(x_off, legal_global_ids=ids, legal_action_valid_mask=valid,
                                                          legal_action_features=f_off).logits
            b = wide.get_action_distribution(x_on, legal_global_ids=ids, legal_action_valid_mask=valid,
                                             legal_action_features=f_on).logits
            torch.testing.assert_close(a, b, rtol=0, atol=1e-5)
            torch.testing.assert_close(self.agent.get_value(x_off), wide.get_value(x_on), rtol=0, atol=1e-5)
            saved = torch.load(self.out + ".privileged_critic.pt")
            critic = wc.make_privileged_critic(self.wide, saved)
            critic.load_state_dict(saved)
            torch.testing.assert_close(self.critic.eval()(x_off), critic(x_on), rtol=0, atol=1e-4)

    def test_load_snapshot_plays_the_source_without_its_unit_status_inputs(self):
        class Wrapper:  # what load_snapshot reads from a POLYVISION_UNIT_STATUS=1 run's wrapper
            LEGAL_ACTION_FEATURE_NAMES = tuple(f"f{i}" for i in range(47))
            UNIT_STATUS, RULES_VERSION, FOG_MEMORY = True, "polytopia_2_15", False
            PHASE1_ENVIRONMENT_VERSION = US_VERSION

        run = dict(b0_like_meta(), observation_dim=7300, legal_action_feature_dim=51,
                   legal_action_feature_version="v1_4_parity_spatial_and_cost+attack_outcome_v1",
                   phase1_environment_version=US_VERSION)
        encoder = SimpleNamespace(wrapper=Wrapper(), metadata=lambda **_kw: dict(run))
        seen = []
        with patch("pol_env.Tribes.py.combat_selfplay.SnapshotOpponent", lambda p, view: seen.append((p, view)) or p):
            # memo=False: the stub snapshot (a path) has no network for polybots_fast_policy to wrap
            self.assertEqual(pe.load_snapshot(self.src, encoder, memo=False), self.src)  # B0 itself (LEAGUE_GLOB=INIT_FROM)
            self.assertEqual(pe.load_snapshot(self.out, encoder, memo=False), self.out)  # and the widened copy
        self.assertEqual([v.PHASE1_ENVIRONMENT_VERSION for _p, v in seen], [B0_VERSION, US_VERSION])
        bad = os.path.join(self.tmp, "bad.cleanrl_model")  # anything else still refused
        Path(bad + ".action_interface.json").write_text(json.dumps(dict(self.meta, action_space_n="1")))
        from pol_env.Tribes.py.environment_contract import CheckpointCompatibilityError
        with self.assertRaises(CheckpointCompatibilityError):
            pe.load_snapshot(bad, encoder)

    def test_loads_as_a_unit_status_anchor_and_snapshot_but_the_source_does_not(self):
        from pol_env.Tribes.py.environment_contract import CheckpointCompatibilityError
        from py_rl.cleanrl.cleanrl.anchor_kl import check_interface

        run = dict(b0_like_meta(), observation_dim=7300, legal_action_feature_dim=51,
                   legal_action_feature_version="v1_4_parity_spatial_and_cost+attack_outcome_v1",
                   phase1_environment_version=US_VERSION)  # what a POLYVISION_UNIT_STATUS=1 run reports
        check_interface(self.wide, run, self.out)
        with self.assertRaises(RuntimeError):
            check_interface(self.meta, run, self.src)
        self.assertEqual(pe.checkpoint_origin(self.wide, run), "polybots")  # load_snapshot's check
        with self.assertRaises(CheckpointCompatibilityError):  # the source only after without_unit_status (above)
            pe.checkpoint_origin(self.meta, run)
        env = {}
        pe.use_checkpoint_interface(self.wide, env)  # an evaluator takes unit status from the widened sidecar
        self.assertEqual(env["POLYVISION_UNIT_STATUS"], "1")

    def test_init_from_the_widened_copy_copies_everything(self):
        _agent, report = wc.grow_policy(self.out, self.wide)
        self.assertEqual((report["remapped"], report["extended"], report["kept_fresh"]), ([], [], []))


def _live():
    if os.environ.get("POLYVISION_RUN_JAVA_TESTS") != "1":
        return False
    try:
        import engine_fast  # noqa: F401
        return True
    except ImportError:
        return False


@unittest.skipUnless(_live(), "set POLYVISION_RUN_JAVA_TESTS=1 and install engine_fast (starts the JVM)")
class LiveSnapshotTest(unittest.TestCase):
    def test_widened_copy_and_source_play_as_league_snapshots_in_a_unit_status_env(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, tmp, True)
        src, meta, _agent, _critic = save_source(tmp)
        out = os.path.join(tmp, "w.cleanrl_model")
        wide = wc.widen(src, out)
        keys = ("POLYVISION_UNIT_STATUS", "POLYVISION_PHASE", "POLYVISION_COMBAT_MODE", "POLYVISION_COMBAT_RULES_OFF",
                "POLYVISION_COMBAT_EXTRA_ACTIONS", "POLYVISION_RULES", "POLYVISION_MAX_TURNS", "POLYVISION_MAX_LEGAL_ACTIONS")
        with patch.dict(os.environ, {k: os.environ.get(k, "") for k in keys}):
            for k in keys:
                os.environ.pop(k, None)
            os.environ.update({"POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1"})
            encoder = pe.WrapperEncoder(pe.start_tribes_wrapper(rules="polytopia_2_15", max_turns=20, max_legal_actions=512,
                                                                meta=wide))
            try:
                snap = pe.load_snapshot(out, encoder)
                source = pe.load_snapshot(src, encoder)  # the source plays too, its unit-status inputs dropped
                self.assertIsNone(snap.strip)
                self.assertIsNotNone(source.strip)
                ef = pe.import_engine()
                for player in (snap, source):
                    game = pe.EngineGame(pe.make_batch(ef, 11), ef)
                    game.reset(5001, [pe.TRIBE_OUMAJI, pe.TRIBE_BARDUR], 1, pe.MODE_MIGHT, 3000)
                    seat = pe.PolicySeat(encoder.copy(), player.act)
                    index = seat.move(game.turn(), 0)
                    self.assertGreaterEqual(int(index), 0)
            finally:
                encoder.wrapper.close()


if __name__ == "__main__":
    unittest.main()
