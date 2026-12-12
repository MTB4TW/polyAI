"""M5e gates of the `pbx.territory` vec kernel (batched-pipeline plan, section 4 M5; docs/batched-pipeline/m5e-f6.md).

np.array_equal against the legacy polybots_extra/territory.py on every attach point of the committed golden traces
(and the memory digest after each), a live fuzz (random / rush / champion seats, both seats, data seeds >= 30000),
batch hygiene (1 slot of G=1024 == G=1, permutation, subset, 0 / 1 / 512 legal rows), finite outputs, a fallback
rate <= 0.1%, and the legacy fallback path. Skipped without engine_fast (rules 124).

    POLYVISION_COMBAT_MODE=1 POLYVISION_ENGINE=polybots .venv/bin/python -m pytest \\
        pol_env/Tribes/py/tests/test_batched_pbx_territory.py
"""

import importlib
import os
import unittest
from unittest import mock

BATCHED_ENV = {"POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots"}


def _harness():
    try:
        import engine_fast
        engine_fast.Batch(games=1, size=11)
        if int(getattr(engine_fast, "RULES", 0)) != 124:
            return None
    except (ImportError, ValueError, OSError):
        return None
    with mock.patch.dict(os.environ, BATCHED_ENV):
        importlib.import_module("pol_env.Tribes.py.batched.kernels")
        return importlib.import_module("tools.batched.pbx_m5e")


H = _harness()


@unittest.skipIf(H is None, "engine_fast (rules 124) is not installed")
class PbxTerritoryKernelTest(*((H.PbxKernelTestMixin,) if H else ()), unittest.TestCase):
    GROUP = "territory"


if __name__ == "__main__":
    unittest.main()
