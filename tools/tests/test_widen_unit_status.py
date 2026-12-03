"""tools/mission_rl/widen_unit_status.py: B0 -> B0-US keeps the network's function and names the wrapper's version."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools.mission_rl import widen_unit_status as wu

B0_VERSION = "combat_v5_scaled_scalars_horizon_20+polybots_r124_v1+rules_polytopia_2_15_r2"


class WidenUnitStatusTest(unittest.TestCase):
    def test_version_is_what_the_wrapper_reports(self):
        from pol_env.Tribes.py import polybots_env as pe
        from pol_env.Tribes.py.environment_contract import versioned_for_rules, versioned_for_unit_status

        # register_env: unit status, then (extra actions, rules off,) rules; polybots_env adds its marker.
        wrapper = pe.polybots_environment_version(
            versioned_for_rules(versioned_for_unit_status("combat_v5_scaled_scalars_horizon_20", True), "polytopia_2_15"))
        self.assertEqual(wu.unit_status_version(B0_VERSION), wrapper)
        from py_rl.cleanrl.cleanrl.init_from import rules_of_version

        self.assertEqual(rules_of_version(wrapper), "polytopia_2_15")

    def test_widened_network_computes_the_source_logits(self):
        import torch

        env = {"POLYVISION_COMBAT_MODE": "1", "POLYVISION_PHASE": "2", "POLYVISION_FOG_MEMORY": "0"}
        with mock.patch.dict(os.environ, env), tempfile.TemporaryDirectory() as tmp:
            src_meta = {"phase1_environment_version": B0_VERSION, "observation_dim": "6695", "action_space_n": "93454",
                        "actor_mode": "legal_features", "max_legal_actions": "512", "legal_action_feature_dim": 47,
                        "legal_action_feature_version": "v1_4_parity_spatial_and_cost", "map_width": "11",
                        "map_height": "11", "network_arch": "spatial_resnet_composed"}
            agent = wu.build(src_meta, False)
            src = Path(tmp) / "src.cleanrl_model"
            torch.save(agent.state_dict(), src)
            Path(str(src) + ".action_interface.json").write_text(json.dumps(src_meta))
            out = Path(tmp) / "out.cleanrl_model"
            wu.main(["--src", str(src), "--out", str(out)])
            meta = json.loads(Path(str(out) + ".action_interface.json").read_text())
            self.assertEqual(meta["observation_dim"], "7300")
            self.assertEqual(meta["legal_action_feature_dim"], 51)
            self.assertEqual(meta["widened_from"]["self_check_max_logit_diff"], 0.0)


if __name__ == "__main__":
    unittest.main()
