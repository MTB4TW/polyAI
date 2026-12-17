"""Econ preset 5 (Run R, CHANGELOG 175) is preset 4 with only the four road keys changed."""
import unittest

from tools.batched.launch_lever_run import ECON


class EconPresetTest(unittest.TestCase):
    def test_preset5_differs_from_preset4_only_in_road_keys(self):
        p4, p5 = ECON[4], ECON[5]
        changed = {k for k in set(p4) | set(p5) if p4.get(k) != p5.get(k)}
        self.assertEqual(changed, {"ECON_CONNECT", "ECON_CONNECT_PROGRESS", "ECON_TECH_MISSED", "ECON_WINDOW_END"})
        self.assertEqual((p5["ECON_CONNECT"], p5["ECON_CONNECT_PROGRESS"], p5["ECON_TECH_MISSED"],
                          p5["ECON_WINDOW_END"]), ("15.0", "2.5", "3.0", "10"))
        self.assertNotIn("ECON_WINDOW_END", p4)  # preset 4 used the default window end, 14

    def test_preset4_is_v7(self):
        self.assertEqual(ECON[4]["ECON_CONNECT"], "6.0")
        self.assertEqual(ECON[4]["ECON_CONNECT_PROGRESS"], "0.8")
        self.assertEqual(ECON[4]["ECON_TECH_MISSED"], "2.0")


if __name__ == "__main__":
    unittest.main()
