"""Speed work on polybots-engine training (docs/polybots-engine.md, "Speed"): same outputs, less time.

- Always: the shortcuts agree with the code they replace (legal slots from the legal ids, the observation vector
  built from numpy chunks).
- engine_fast 0.2.0 installed and POLYVISION_RUN_JAVA_TESTS=1: golden traces. Fixed-seed games on the real engine
  with both interfaces (default and Kevin's riders 8M) must reproduce, step for step, the digests committed in
  tools/tests/data/polybots_golden_*.json: observation, reward, flags, every info entry (legal ids, mask, features,
  privileged observation) and the translated observation dict, legal actions and combat state. The traces were
  recorded before the speed-ups (2026-11-30), so they prove the trainer sees exactly what it saw before.
- POLYVISION_RUN_SPEED_TESTS=1 as well: a speed benchmark of one env (random legal actions) that fails above
  POLYVISION_POLYBOTS_MAX_MS_PER_STEP (default 1.3 ms per learner step; the MacBook Air measures about 0.9 ms,
  1.6 ms before the speed-ups). Set the bound for slower machines.

    POLYVISION_RUN_JAVA_TESTS=1 POLYVISION_RUN_SPEED_TESTS=1 .venv/bin/python -m unittest -v tools.tests.test_polybots_speed
"""

import os
import subprocess
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pol_env.Tribes.py import polybots_env as pe

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_JAVA = os.environ.get("POLYVISION_RUN_JAVA_TESTS") == "1"
RUN_SPEED = os.environ.get("POLYVISION_RUN_SPEED_TESTS") == "1"


def _real_engine():
    try:
        import engine_fast
        engine_fast.Batch(games=1, size=11, rules=os.environ.get(pe.RULES_ENV_VAR) or None)
    except (ImportError, ValueError, OSError):
        return None
    return engine_fast if int(getattr(engine_fast, "RULES", 0)) == pe.ENGINE_RULES_VERSION else None


class ShortcutTest(unittest.TestCase):
    def test_legal_slots_match_the_wrapper_from_the_mask(self):
        from pol_env.Tribes.py.register_env import TribesGymWrapper

        n, max_legal = 93454, 512
        host = SimpleNamespace(_max_legal_actions=max_legal)
        rng = np.random.default_rng(0)
        for k in (0, 1, 7, 33, 300, 512):
            ids = rng.choice(n, size=k, replace=False)
            id_to_raw = {int(g): i for i, g in enumerate(ids)}
            mask = np.zeros(n, dtype=np.int8)
            mask[ids] = 1
            want_ids, want_valid, want_n = TribesGymWrapper._build_legal_slot_tensors(host, mask)
            got_ids, got_valid = pe.legal_slot_tensors(id_to_raw, n, max_legal)
            self.assertEqual(got_ids.dtype, want_ids.dtype)
            self.assertTrue(np.array_equal(got_ids, want_ids))
            self.assertTrue(np.array_equal(got_valid, want_valid))
            self.assertEqual(int(got_valid.sum()), want_n)
        with self.assertRaises(RuntimeError):
            pe.legal_slot_tensors({g: g for g in range(513)}, n, max_legal)

    def test_observation_chunks_equal_the_list_conversion(self):
        from pol_env.Tribes.py.register_env import _ObservationChunks

        rng = np.random.default_rng(1)
        parts = [rng.integers(-1, 9, size=(11, 11)).astype(np.int16), rng.random((12, 11, 11), dtype=np.float32),
                 [0.1, 1 / 3, 2.0 ** -30, 1e-45, float(np.float32(0.7))], (np.float32(0.25), 1.0, 0.0)]
        chunks, flat = _ObservationChunks(), []
        for p in parts:
            chunks.extend(p)
            flat.extend(np.asarray(p).flatten().tolist() if isinstance(p, np.ndarray) else list(p))
            chunks.append(1.0 / 7.0)
            flat.append(1.0 / 7.0)
        want = np.array(flat, dtype=np.float32)
        got = chunks.array()
        self.assertEqual(len(chunks), len(flat))
        self.assertTrue(np.array_equal(got.view(np.uint32), want.view(np.uint32)))


@unittest.skipUnless(_real_engine() is not None and RUN_JAVA,
                     "needs engine_fast 0.2.0 (rules 124) and POLYVISION_RUN_JAVA_TESTS=1")
class GoldenTraceTest(unittest.TestCase):
    def _check(self, interface):
        golden = REPO_ROOT / f"tools/tests/data/polybots_golden_{interface}.json"
        out = subprocess.run([sys.executable, "tools/polybots_golden.py", "--interface", interface, "--check",
                              str(golden)], cwd=REPO_ROOT, capture_output=True, text=True)
        tail = (out.stdout + out.stderr).strip().splitlines()[-1:]
        self.assertEqual(out.returncode, 0, f"{interface}: {tail}")
        self.assertTrue(tail and tail[0].startswith("OK"), tail)

    def test_default_interface_is_unchanged(self):
        self._check("default")

    def test_riders_interface_is_unchanged(self):
        self._check("riders")


@unittest.skipUnless(_real_engine() is not None and RUN_JAVA and RUN_SPEED,
                     "needs engine_fast 0.2.0, POLYVISION_RUN_JAVA_TESTS=1 and POLYVISION_RUN_SPEED_TESTS=1")
class SpeedBenchmarkTest(unittest.TestCase):
    STEPS = 1500

    def test_env_step_time(self):
        from tools import polybots_golden as golden

        saved = dict(os.environ)
        try:
            os.environ.update(golden.GAME_ENV)
            os.environ["POLYVISION_MAX_TURNS"] = "20"
            pe.use_checkpoint_interface(None)
            env = pe.PolybotsCombatEnv()
            rng = np.random.default_rng(0)
            obs, info = env.reset(seed=5)
            for _ in range(50):  # warm-up
                obs, _r, term, trunc, info = env.step(golden.choose(env, info, rng))
                if term or trunc:
                    obs, info = env.reset()
            choose = 0.0
            t0 = time.perf_counter()
            for _ in range(self.STEPS):
                c0 = time.perf_counter()
                action = golden.choose(env, info, rng)
                choose += time.perf_counter() - c0
                obs, _r, term, trunc, info = env.step(action)
                if term or trunc:
                    obs, info = env.reset()
            ms = 1000 * (time.perf_counter() - t0 - choose) / self.STEPS
            env.close()
        finally:
            os.environ.clear()
            os.environ.update(saved)
        bound = float(os.environ.get("POLYVISION_POLYBOTS_MAX_MS_PER_STEP", "1.3"))
        print(f"\n[speed] polybots env: {ms:.3f} ms per learner step ({1000 / ms:.0f} steps/s per env), bound {bound}")
        self.assertLess(ms, bound)


if __name__ == "__main__":
    unittest.main()
