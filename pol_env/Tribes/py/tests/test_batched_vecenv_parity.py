"""L3 (batched-pipeline plan, M2): BatchedPolybotsVecEnv (lockstep, N=8) equals AsyncVectorEnv over legacy envs.

Same seeds, same actions every step; obs, reward, terminated, truncated and the whole batched info dict (compact or
padded legal rows, final_obs / final_info with end-of-game infos, privileged obs or its shared-memory rows) must be
equal, except the wall-clock episode.t. Three configurations (tools/batched/vecenv_parity.py): the coach league
mix (rush, champion, allfeat 1M snapshot, both seats), champion:sample with privileged obs through shared memory,
and rush with padded legal tensors. Also checks the `batched` backend is registered with the vector-env factory.

Needs engine_fast, JDK 11 on PATH, POLYVISION_RUN_JAVA_TESTS=1 and KEVINZ_CHAMPION_WEIGHTS (champion configs).
Starts 8 legacy env workers (one JVM each) per configuration.
"""

import os
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

RUN_JAVA = os.environ.get("POLYVISION_RUN_JAVA_TESTS") == "1"
STEPS = int(os.environ.get("POLYVISION_BATCHED_L3_STEPS", "150"))


def _engine_ok():
    try:
        import engine_fast
        return int(getattr(engine_fast, "RULES", 0)) == 124
    except ImportError:
        return False


class BackendRegistrationTest(unittest.TestCase):
    def test_batched_backend_is_registered(self):
        from py_rl.cleanrl.cleanrl import vector_env_factory as vf
        self.assertIn("batched", vf.available_backends())
        self.assertEqual(vf.DEFAULT_BACKEND, "async")

    def test_direct_backend_use_refuses_what_the_slots_cannot_honour(self):
        """`ppo.py --env-backend batched` without ppo_batched.py: the env fns are not called, so a Phase 1 env
        id, video, overlapped rollout or a non-combat process must be refused, not silently ignored."""
        from types import SimpleNamespace
        saved = dict(os.environ)
        try:
            os.environ.update(POLYVISION_COMBAT_MODE="1", POLYVISION_ENGINE="polybots")
            from pol_env.Tribes.py.batched.vector_env import check_args
            ok = dict(env_id="PolybotsCombat-v0", capture_video=False, overlap_rollout=False)
            check_args(SimpleNamespace(**ok))
            for bad in ({"env_id": "Polytopia-v0"}, {"capture_video": True}, {"overlap_rollout": True}):
                with self.assertRaises(SystemExit, msg=bad):
                    check_args(SimpleNamespace(**{**ok, **bad}))
            os.environ["POLYVISION_COMBAT_MODE"] = "0"
            os.environ.pop("POLYVISION_PHASE", None)
            with self.assertRaises(SystemExit):
                check_args(SimpleNamespace(**ok))
        finally:
            os.environ.clear()
            os.environ.update(saved)


@unittest.skipUnless(RUN_JAVA and _engine_ok(), "needs engine_fast, the JVM and POLYVISION_RUN_JAVA_TESTS=1")
class VecEnvParityL3Test(unittest.TestCase):
    def setUp(self):
        self._environ = dict(os.environ)
        self._cwd = os.getcwd()
        os.environ.update(POLYVISION_COMBAT_MODE="1", POLYVISION_ENGINE="polybots")

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._environ)
        os.chdir(self._cwd)

    def _run(self, config, min_episodes=10):
        from tools.batched import vecenv_parity as V
        r = V.run(config, n=8, steps=STEPS, verbose=False)
        self.assertIsNone(r["mismatch"], r)
        # In-process slots must leave the trainer's global streams alone (python, numpy, torch), as worker
        # processes do: e.g. league snapshot loads run nn.Module init under slot_machine.torch_rng_isolated.
        self.assertIsNone(r.get("rng_leak"), r)
        self.assertEqual(r["steps"], STEPS)
        self.assertGreaterEqual(r["episodes"], min_episodes, r)
        return r

    @unittest.skipUnless(os.environ.get("KEVINZ_CHAMPION_WEIGHTS"), "champion weights not set")
    def test_league_mix(self):
        r = self._run("league", min_episodes=5)
        self.assertGreater(len(r["kinds"]), 1, r)

    @unittest.skipUnless(os.environ.get("KEVINZ_CHAMPION_WEIGHTS"), "champion weights not set")
    def test_champion_sample_shared_memory_rows(self):
        r = self._run("champion_shm")
        self.assertEqual(set(r["seats"]), {1, 2}, r)

    def test_policy_logits_l6(self):
        """L6: allfeat 1M and s11 logits and values, computed the way ppo.py's rollout computes them (trimmed
        legal width, one forward over the slots in column order), are bitwise equal on legacy and batched inputs.
        Coach league mix when the champion weights are set (compact legal rows), else rush with padded rows."""
        from tools.batched.record_traces import ALLFEAT_1M, S11_DEFAULT
        from tools.batched import vecenv_parity as V
        policies = [p for p in (ALLFEAT_1M, S11_DEFAULT) if Path(p).exists()]
        if not policies:
            self.skipTest("no allfeat 1M / s11 checkpoint present")
        config = "league" if os.environ.get("KEVINZ_CHAMPION_WEIGHTS") else "rush_padded"
        steps = int(os.environ.get("POLYVISION_BATCHED_L6_STEPS", "60"))
        r = V.run(config, n=8, steps=steps, verbose=False, policies=policies)
        self.assertIsNone(r["mismatch"], r)
        self.assertEqual(r["steps"], steps)
        self.assertEqual(r["policy_states"], len(policies) * 8 * (steps + 1), r)

    def test_rush_padded_legal(self):
        r = self._run("rush_padded")
        self.assertEqual(set(r["seats"]), {1, 2}, r)


if __name__ == "__main__":
    unittest.main()
