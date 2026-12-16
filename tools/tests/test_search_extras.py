"""tools/search_extras.py helpers and polybots_extra.copy_memory (no engine, no JVM)."""

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from pol_env.Tribes.py import polybots_extra  # noqa: E402
from pol_env.Tribes.py.environment_contract import observation_layout  # noqa: E402

COMBAT = {"POLYVISION_COMBAT_MODE": "1", "POLYVISION_PHASE": "2"}


class CopyMemoryTest(unittest.TestCase):
    def test_copy_is_independent_and_forgets_the_last_turn(self):
        turn = SimpleNamespace(tiles=np.zeros((3, 4)))
        memory = {"memory": {"turn_obj": turn, "decisions": 3, "seen_turn": np.zeros((2, 2), np.int64),
                             "ghosts": [(1, 2)]},
                  "terrain": {"last_turn": 4}}
        copy = polybots_extra.copy_memory(memory)
        self.assertIsNone(copy["memory"]["turn_obj"])  # the next decision always counts in the copy
        self.assertIs(memory["memory"]["turn_obj"], turn)  # the original keeps it
        copy["memory"]["seen_turn"][0, 0] = 7
        copy["memory"]["ghosts"].append((3, 4))
        copy["memory"]["decisions"] += 1
        copy["terrain"]["last_turn"] = 9
        self.assertEqual(int(memory["memory"]["seen_turn"][0, 0]), 0)
        self.assertEqual(memory["memory"]["ghosts"], [(1, 2)])
        self.assertEqual(memory["memory"]["decisions"], 3)
        self.assertEqual(memory["terrain"]["last_turn"], 4)

    def test_empty_and_none(self):
        self.assertEqual(polybots_extra.copy_memory({}), {})
        self.assertIsNone(polybots_extra.copy_memory(None))


class B0ViewTest(unittest.TestCase):
    def test_dropping_the_ranges_leaves_b0s_observation(self):
        from tools import search_extras as se

        with patch.dict(os.environ, {"POLYVISION_UNIT_STATUS": "1", "POLYVISION_POLYBOTS_EXTRA": "1",
                                     "POLYVISION_FOG_MEMORY": "0", **COMBAT}):
            full, ranges = se.b0_observation_ranges(11, 11, "polytopia_2_15")
        b0 = observation_layout(11, 11, "polytopia_2_15", False, False, False).expected_obs_dim
        self.assertEqual(len(se.keep_index(full, ranges)), b0)
        self.assertEqual(len(ranges), 3)  # unit status planes, extra planes, extra scalars
        self.assertEqual(ranges, sorted(ranges))
        with patch.dict(os.environ, {"POLYVISION_UNIT_STATUS": "0", "POLYVISION_POLYBOTS_EXTRA": "0",
                                     "POLYVISION_FOG_MEMORY": "0", **COMBAT}):
            full0, ranges0 = se.b0_observation_ranges(11, 11, "polytopia_2_15")
        self.assertEqual((full0, ranges0), (b0, []))  # B0 itself: nothing dropped

    def test_keep_index(self):
        from tools import search_extras as se

        self.assertEqual(se.keep_index(8, [(1, 3), (5, 6)]).tolist(), [0, 3, 4, 6, 7])

    def test_unit_status_only_drops_the_unit_status_planes(self):
        from tools import search_extras as se

        with patch.dict(os.environ, {"POLYVISION_UNIT_STATUS": "1", "POLYVISION_POLYBOTS_EXTRA": "0",
                                     "POLYVISION_FOG_MEMORY": "0", **COMBAT}):
            full, ranges = se.b0_observation_ranges(11, 11, "polytopia_2_15")
        b0 = observation_layout(11, 11, "polytopia_2_15", False, False, False).expected_obs_dim
        self.assertEqual(len(ranges), 1)
        self.assertEqual(len(se.keep_index(full, ranges)), b0)


class B0ViewInstallTest(unittest.TestCase):
    def test_missing_privileged_critic_is_optional_only_with_a_fog_critic(self):
        import tempfile

        from tools import search_extras as se
        from tools import search_polybots as sp

        saved = (sp.load_fog_critic, sp.load_critic, sp.search_label)
        calls = []
        try:
            sp.load_critic = lambda path, dim: calls.append(path) or "loaded"
            with tempfile.TemporaryDirectory() as d:
                model = Path(d) / "m.cleanrl_model"
                se.install_b0_view(fog_critic_given=True)
                self.assertIs(sp.load_fog_critic, se.load_fog_critic_b0_view)
                stub = sp.load_critic(model, 10)
                self.assertIsInstance(stub, se._NoPrivilegedCritic)
                with self.assertRaises(RuntimeError):
                    stub(None)
                self.assertEqual(calls, [])
                Path(f"{model}.privileged_critic.pt").write_bytes(b"")
                self.assertEqual(sp.load_critic(model, 10), "loaded")  # present: the original loader
        finally:
            sp.load_fog_critic, sp.load_critic, sp.search_label = saved
        try:
            sp.load_critic = lambda path, dim: "original"
            se.install_b0_view(fog_critic_given=False)
            self.assertEqual(sp.load_critic(Path("/nonexistent/m.cleanrl_model"), 10), "original")
        finally:
            sp.load_fog_critic, sp.load_critic, sp.search_label = saved


if __name__ == "__main__":
    unittest.main()
