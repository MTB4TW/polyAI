"""Flags-off safety and contracts of the tribes12 merge (review of 6272e6de..17cfe99d).

- Default networks draw exactly the initial weights they drew at 6272e6de, the commit before the merge (digests
  recorded from that commit's code; the merged code was checked to give the same digests, and the same sampled
  actions, log-probabilities, values and weights after a two-epoch PPO update, diagnostic of the code only).
  Skipped on another torch version (the CPU initialisers' streams are only promised per version).
- use_checkpoint_interface refuses the map-scaled settings (episode caps, uncapped cities, relative features, game
  turns) over a checkpoint without their suffix, as it already did for the full game and N players, unless a warm
  start lists them as growable; a +game_turns_v1 checkpoint needs POLYVISION_GAME_TURNS given (its value is not in
  the sidecar). With every flag off nothing changes.
- A privileged critic trained on every opponent's view (+all_opp_views_v1) is refused by a run without the flag,
  and the ragged trainer applies that check on --resume as well as on --init-from.
Pure (no engine, no JVM).
"""

import hashlib
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

BASE_TORCH = "2.11.0"
# sha256 over (key, float32 bytes) of the state dict after torch.manual_seed(0), computed from 6272e6de's code
BASE_DIGESTS = {
    ("mlp", False): "61f612ecfbd4f77cbe792f69dec7915c71875710dc671e3a01f04401cec2678f",
    ("spatial_resnet", False): "e8baa2e1554f579dcce5482a2a606adf9a8dc6d89a231ce288bf06ee1f8ef039",
    ("spatial_resnet_any", True): "ba9141bc55e072b39148724489719530dd584680d3ab63724c6874ebc0b79094",
    ("spatial_resnet_any+nseat_value", True): "cb68d4fcd8cdbaebdf2d7080ddac043269acc82fc9b726aec4edce47c431ffc8",
}


def _clean_env(extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("POLYVISION_")}
    env.update(extra)
    return patch.dict(os.environ, env, clear=True)


def _digest(arch, int_cols):
    from py_rl.cleanrl.cleanrl.agent_factory import make_agent

    torch.manual_seed(0)
    envs = SimpleNamespace(single_observation_space=SimpleNamespace(shape=(52 * 121 + 132,)),
                           single_action_space=SimpleNamespace(n=63913))
    kw = dict(max_legal_actions=512, legal_action_feature_dim=47 + (3 if int_cols else 0))
    if arch.startswith("spatial_resnet_any"):
        kw.update(legal_int_columns=int_cols, board_size=11)
    agent = make_agent(envs, network_arch=arch, actor_mode="legal_features", **kw)
    h = hashlib.sha256()
    for k, v in agent.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


@unittest.skipUnless(torch.__version__.split("+")[0] == BASE_TORCH, f"digests recorded with torch {BASE_TORCH}")
class DefaultNetworksUnchangedTest(unittest.TestCase):
    def test_initial_weights_as_before_the_merge(self):
        # In a fresh interpreter: modules read POLYVISION_* at import time, so a module an earlier test imported
        # under other flags would change the networks in-process (seen only in the combined suite).
        import subprocess
        import sys

        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        env = {k: v for k, v in os.environ.items() if not k.startswith("POLYVISION_")}
        env.update(POLYVISION_RULES="tribes_2020", PYTHONPATH=root)
        code = ("import json; from tools.tests.test_tribes12_flags_off_contracts import BASE_DIGESTS, _digest; "
                "print(json.dumps([[a, c, _digest(a, c)] for (a, c) in BASE_DIGESTS]))")
        out = subprocess.run([sys.executable, "-c", code], cwd=root, env=env, capture_output=True, text=True,
                             timeout=600)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        for arch, cols, got in json.loads(out.stdout.strip().splitlines()[-1]):
            self.assertEqual(got, BASE_DIGESTS[(arch, cols)], arch)


ANY = {"POLYVISION_ENGINE": "polybots", "POLYVISION_COMBAT_MODE": "1", "POLYVISION_PHASE": "2",
       "POLYVISION_ANY_SIZE": "1"}
V_ANY = "phase1_x+any_size_v1+rules_polytopia_2_15"


class MapScaledInterfaceTest(unittest.TestCase):
    def _use(self, version, environ, growable=()):
        from pol_env.Tribes.py import polybots_env as pe

        env = dict(environ)
        with patch("builtins.print"):
            pe.use_checkpoint_interface({"phase1_environment_version": version}, environ=env, growable=growable)
        return env

    def test_flags_off_unchanged(self):
        env = self._use(V_ANY, dict(ANY))
        for flag in ("POLYVISION_SCALE_EPISODE_CAPS", "POLYVISION_UNCAPPED_CITIES", "POLYVISION_RELATIVE_FEATURES",
                     "POLYVISION_GAME_TURNS"):
            self.assertNotIn(flag, env)
        self._use(V_ANY, dict(ANY, POLYVISION_UNCAPPED_CITIES="0", POLYVISION_GAME_TURNS="off"))

    def test_flag_over_checkpoint_without_it_refused(self):
        for flag, value in (("POLYVISION_SCALE_EPISODE_CAPS", "1"), ("POLYVISION_UNCAPPED_CITIES", "1"),
                            ("POLYVISION_RELATIVE_FEATURES", "1"), ("POLYVISION_GAME_TURNS", "side")):
            with self.assertRaises(SystemExit, msg=flag):
                self._use(V_ANY, dict(ANY, **{flag: value}))
            self._use(V_ANY, dict(ANY, **{flag: value}), growable=(flag,))  # a warm start may add it

    def test_checkpoint_with_flags_restores_or_needs_them(self):
        from pol_env.Tribes.py import environment_contract as EC

        v = V_ANY.replace("+rules_", EC.UNCAPPED_CITIES_VERSION_SUFFIX + EC.RELATIVE_FEATURES_VERSION_SUFFIX + "+rules_")
        env = self._use(v, dict(ANY))
        self.assertEqual((env["POLYVISION_UNCAPPED_CITIES"], env["POLYVISION_RELATIVE_FEATURES"]), ("1", "1"))
        vg = V_ANY.replace("+rules_", EC.GAME_TURNS_VERSION_SUFFIX + "+rules_")
        with self.assertRaises(SystemExit):  # a resume / evaluation without the game length it trained on
            self._use(vg, dict(ANY))
        self._use(vg, dict(ANY, POLYVISION_GAME_TURNS="30"))
        self._use(vg, dict(ANY), growable=("POLYVISION_GAME_TURNS",))  # a warm start may drop it

    def test_ppo_init_from_lists_them_as_growable(self):
        src = open(os.path.join(os.path.dirname(__file__), "..", "..", "py_rl", "cleanrl", "cleanrl", "ppo.py")).read()
        for flag in ("POLYVISION_SCALE_EPISODE_CAPS", "POLYVISION_UNCAPPED_CITIES", "POLYVISION_RELATIVE_FEATURES",
                     "POLYVISION_GAME_TURNS"):
            self.assertIn(f'"{flag}"', src)


class AllOpponentViewsCriticTest(unittest.TestCase):
    def test_refused_without_the_flag(self):
        from pol_env.Tribes.py.environment_contract import ALL_OPPONENT_VIEWS_CRITIC_SUFFIX
        from py_rl.cleanrl.cleanrl.privileged_critic import check_all_opponent_views_source

        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.cleanrl_model")
            with open(path + ".action_interface.json", "w") as f:
                json.dump({"privileged_critic": "critic_v1" + ALL_OPPONENT_VIEWS_CRITIC_SUFFIX}, f)
            with self.assertRaises(SystemExit):
                check_all_opponent_views_source(path, on=False)
            check_all_opponent_views_source(path, on=True)
            with open(path + ".action_interface.json", "w") as f:
                json.dump({"privileged_critic": "critic_v1"}, f)
            check_all_opponent_views_source(path, on=False)

    def test_ragged_resume_checks_it(self):
        src = open(os.path.join(os.path.dirname(__file__), "..", "..", "py_rl", "cleanrl", "cleanrl",
                                "ppo_ragged.py")).read()
        i = src.index("pc_path = privileged_critic_path(resume_checkpoint)")
        j = src.index("privileged_critic.load_state_dict(torch.load(pc_path", i)
        self.assertIn("check_all_opponent_views_source(resume_checkpoint", src[i:j])


if __name__ == "__main__":
    unittest.main()
