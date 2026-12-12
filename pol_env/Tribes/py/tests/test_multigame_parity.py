"""Batched pipeline M1: MultiGameVectorEnv (`--env-backend multigame`) is scheduling only.

Fast tests (always run; a toy env, a few spawned processes, a few seconds):
- P1 on the toy env: MultiGameVectorEnv(W x M) returns, column by column, byte-identical observations, rewards,
  flags and infos to AsyncVectorEnv(N) for the same seeds and forced actions, for M = 1, M = N and in between,
  plus the whole batched info structure (key order, masks, dtypes) and the derived episode metrics. A different
  seed must be caught (the check can fail).
- call/get_attr/set_attr keep column order; a worker exception reaches the trainer; layout and Phase 1 refusals;
  resume treats env_backend / games_per_worker as informational.

Opt-in (POLYVISION_RUN_MULTIGAME_PARITY=1, with the coach polybots env exported, see docs/batched-pipeline/m1.md):
gate P1 on the real polybots env, MultiGameVectorEnv(W=4, M=16) vs AsyncVectorEnv(64) over 3 episodes per column,
M=1, and (when KEVINZ_BOT_SRC and KEVINZ_CHAMPION_WEIGHTS are set) the mixed league (snapshot, champion and
SimpleAgent opponents in one worker).
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.batched import multigame_parity as mp  # noqa: E402


class BoomEnvThunk:
    """A toy env that raises on its 3rd step (to check error propagation)."""

    def __call__(self):
        env = mp.ToyEnv()
        orig = env.step

        def step(action, _n=[0]):
            _n[0] += 1
            if _n[0] >= 3:
                raise ValueError("boom from the env")
            return orig(action)

        env.step = step
        return env


class ToyParityTest(unittest.TestCase):
    N = 6

    @classmethod
    def setUpClass(cls):
        cls.ref = mp.run("async", "toy", cls.N, 1, episodes=3, seed=30000, max_steps=400)

    def _check(self, M):
        res = mp.run("multigame", "toy", self.N, M, episodes=3, seed=30000, max_steps=400)
        rep = mp.compare(self.ref, res)
        self.assertTrue(rep["pass"], rep)
        self.assertGreaterEqual(rep["episodes_finished_min"], 3)
        self.assertEqual(rep["columns"], self.N)
        return rep

    def test_p1_toy_m3(self):
        self._check(3)

    def test_p1_toy_m1(self):
        self._check(1)

    def test_p1_toy_one_worker(self):
        self._check(self.N)

    def test_negative_control_other_seed_diverges(self):
        res = mp.run("multigame", "toy", self.N, 3, episodes=3, seed=30001, max_steps=400)
        rep = mp.compare(self.ref, res)
        self.assertFalse(rep["pass"])
        self.assertEqual(rep["first_divergence"]["step"], 0)

    def test_negative_control_one_column_changed(self):
        res = mp.run("multigame", "toy", self.N, 3, episodes=3, seed=30000, max_steps=400)
        res["col_digests"] = res["col_digests"].copy()
        res["col_digests"][5, 4, 0] ^= 1
        rep = mp.compare(self.ref, res)
        self.assertFalse(rep["pass"])
        self.assertEqual(rep["first_divergence"], {"step": 5, "column": 4, "diverging_columns": 1})


class VectorApiTest(unittest.TestCase):
    def test_call_set_attr_column_order_and_spaces(self):
        from py_rl.cleanrl.cleanrl.multigame_vector_env import MultiGameVectorEnv

        envs = MultiGameVectorEnv([mp.ToyThunk(i) for i in range(6)], 2)
        try:
            self.assertEqual((envs.num_envs, envs.num_workers, envs.games_per_worker), (6, 3, 2))
            self.assertEqual(envs.observation_space.shape, (6, 12))
            envs.reset(seed=[30000 + 7 * i for i in range(6)])
            envs.set_attr("marker", [f"m{i}" for i in range(6)])
            self.assertEqual(envs.get_attr("marker"), tuple(f"m{i}" for i in range(6)))
            envs.set_attr("marker", "same")
            self.assertEqual(envs.call("marker"), ("same",) * 6)
            self.assertEqual(envs.call("tag"), (("toy", 1),) * 6)
            self.assertEqual(envs.metadata["autoreset_mode"].name, "SAME_STEP")
        finally:
            envs.close()

    def test_worker_error_reaches_trainer(self):
        from py_rl.cleanrl.cleanrl.multigame_vector_env import MultiGameVectorEnv

        envs = MultiGameVectorEnv([mp.ToyThunk(0), BoomEnvThunk(), mp.ToyThunk(2), mp.ToyThunk(3)], 2)
        try:
            envs.reset(seed=30000)
            with self.assertRaises(ValueError):
                for _ in range(5):
                    envs.step(np.zeros(4, dtype=np.int64))
        finally:
            envs.close(terminate=True)

    def test_overlap_rollout_halves_match_async(self):
        """--overlap-rollout with multigame: two MultiGameVectorEnv halves give what two AsyncVectorEnv halves give."""
        from py_rl.cleanrl.cleanrl.vector_env_factory import make_async_vector_env

        n = 8
        with mock.patch.dict(os.environ, {"POLYVISION_COMBAT_MODE": "1"}):
            a = make_async_vector_env([mp.ToyThunk(i) for i in range(n)], overlap_rollout=True)
            from py_rl.cleanrl.cleanrl.multigame_vector_env import build_multigame

            b = build_multigame(SimpleNamespace(overlap_rollout=True, games_per_worker=2),
                                [mp.ToyThunk(i) for i in range(n)])
        try:
            outs = []
            for envs in (a, b):
                obs, infos = envs.reset(seed=30000)
                trace = [[mp.digest(obs[i], mp.column_info(infos, i)) for i in range(n)]]
                for t in range(40):
                    acts = np.asarray([mp.forced_action(i, t, mp.legal_ids(infos, i, 7), 30000) for i in range(n)])
                    obs, r, te, tr, infos = envs.step(acts)
                    trace.append([mp.digest(obs[i], r[i], te[i], tr[i], mp.column_info(infos, i)) for i in range(n)])
                outs.append(trace)
            self.assertEqual(outs[0], outs[1])
        finally:
            a.close()
            b.close()

    def test_layout(self):
        from py_rl.cleanrl.cleanrl.multigame_vector_env import worker_layout

        self.assertEqual(worker_layout(64, 16), (4, 16))
        self.assertEqual(worker_layout(32, 1), (32, 1))
        with self.assertRaises(ValueError):
            worker_layout(30, 4)
        with self.assertRaises(ValueError):
            worker_layout(8, 0)

    def test_backend_registered_and_phase1_refused(self):
        from py_rl.cleanrl.cleanrl import vector_env_factory as vf

        self.assertIn("multigame", vf.available_backends())
        clean = {k: v for k, v in os.environ.items() if not k.startswith("POLYVISION_")}
        with mock.patch.dict(os.environ, clean, clear=True):
            with self.assertRaises(SystemExit):
                vf.make("multigame", SimpleNamespace(games_per_worker=2), [mp.ToyThunk(i) for i in range(4)])
        with mock.patch.dict(os.environ, {**clean, "POLYVISION_COMBAT_MODE": "1"}, clear=True):
            with self.assertRaises(SystemExit):  # 6 envs are not a multiple of 4 games per worker
                vf.make("multigame", SimpleNamespace(games_per_worker=4), [mp.ToyThunk(i) for i in range(6)])

    def test_resume_informational(self):
        from py_rl.cleanrl.cleanrl import resume

        saved = {"num_envs": 32, "env_id": "x"}  # a bundle from before the flags existed
        now = SimpleNamespace(num_envs=32, env_id="x", env_backend="multigame", games_per_worker=4)
        notes = resume.check_resume_args(saved, now)
        self.assertTrue(any("env_backend" in n and "informational" in n for n in notes), notes)
        self.assertTrue(any("games_per_worker" in n for n in notes), notes)
        self.assertEqual(resume.check_resume_args(saved, SimpleNamespace(num_envs=32, env_id="x",
                                                                         env_backend="async", games_per_worker=0)), [])
        with self.assertRaises(SystemExit):  # num_envs stays structural
            resume.check_resume_args(saved, SimpleNamespace(num_envs=64, env_id="x", env_backend="multigame",
                                                            games_per_worker=16))


LEAGUE_ENV = {
    "POLYVISION_COMBAT_LEAGUE": "1", "POLYVISION_COMBAT_LEAGUE_SELF": "1",
    "POLYVISION_COMBAT_LEAGUE_GLOB": str(REPO_ROOT / "runs/init/allfeat_1m/model_checkpoint_1000000.cleanrl_model"),
    "POLYVISION_COMBAT_LEAGUE_MAX_SELF": "16", "POLYVISION_COMBAT_LEAGUE_MAX_SNAPSHOTS": "8",
    "POLYVISION_COMBAT_LEAGUE_SCRIPTED": "champion_polybots", "POLYVISION_COMBAT_LEAGUE_SCRIPTED_PROB": "0.5",
    "POLYVISION_COMBAT_LEAGUE_SIMPLE_PROB": "0.35", "POLYVISION_COMBAT_LEAGUE_SWAP_PROB": "0.5",
}


@unittest.skipUnless(os.environ.get("POLYVISION_RUN_MULTIGAME_PARITY") == "1",
                     "gate P1 on polybots starts up to 64 env workers; set POLYVISION_RUN_MULTIGAME_PARITY=1 "
                     "and the coach polybots env")
class PolybotsP1Test(unittest.TestCase):
    N = int(os.environ.get("POLYVISION_MULTIGAME_P1_N", "64"))
    M = int(os.environ.get("POLYVISION_MULTIGAME_P1_M", "16"))

    def _pair(self, n, m, environ=None):
        with mock.patch.dict(os.environ, environ or {}):
            init = str(REPO_ROOT / "runs/init/allfeat_1m/model_checkpoint_1000000.cleanrl_model")
            a = mp.run("async", "polybots", n, 1, 3, 30000, 20000, init)
            b = mp.run("multigame", "polybots", n, m, 3, 30000, 20000, init)
        rep = mp.compare(a, b)
        print(f"[P1] N={n} M={m}: {rep}")
        self.assertTrue(rep["pass"], rep)
        self.assertGreaterEqual(rep["episodes_finished_min"], 3)

    def test_p1_w4_m16(self):
        self._pair(self.N, self.M)

    def test_p1_m1(self):
        self._pair(8, 1)

    def test_p1_mixed_league(self):
        if not (os.environ.get("KEVINZ_BOT_SRC") and os.environ.get("KEVINZ_CHAMPION_WEIGHTS")):
            self.skipTest("KEVINZ_BOT_SRC / KEVINZ_CHAMPION_WEIGHTS unset (champion opponent)")
        with tempfile.TemporaryDirectory() as empty:
            self._pair(16, 8, {**LEAGUE_ENV, "POLYVISION_COMBAT_LEAGUE_SELF_DIR": empty})


@unittest.skipUnless(os.environ.get("POLYVISION_RUN_BATCHED_EQUIV") == "1",
                     "T0 starts env workers and trains; set POLYVISION_RUN_BATCHED_EQUIV=1 (and the coach env)")
class TrainerEquivalenceMultigameT0(unittest.TestCase):
    """T0: ppo.py with --env-backend multigame trains bitwise identically to the async reference (every
    checkpoint, Adam state, RNG state and logged scalar), for W=2 x M=2, W=1 x M=4, with --async-update and with
    --overlap-rollout (two halves of one worker x 2 games)."""

    PPO_ARGS = ["--total-timesteps", "384", "--num-envs", "4", "--num-steps", "32", "--num-minibatches", "2",
                "--seed", "1", "--gamma", "0.99", "--gamma-per-turn", "--no-clip-vloss", "--update-epochs", "8",
                "--save-model", "--save-frequency", "128", "--network-arch", "spatial_resnet_composed",
                "--actor-mode", "legal_features", "--max-legal-actions", "512", "--privileged-critic",
                "--old-logprob-recompute-tol", "1e-3", "--no-cuda", "--torch-threads", "1",
                "--learning-rate", "2.5e-4", "--target-kl", "0.02", "--ent-coef", "0.01",
                "--critic-warmup-steps", "0", "--trim-legal-padding"]

    def _run(self, candidate, extra=(), drop=()):
        import subprocess

        init = REPO_ROOT / "runs/init/allfeat_1m/model_checkpoint_1000000.cleanrl_model"
        if not init.exists():
            self.skipTest(f"{init} missing")
        cmd = [sys.executable, str(REPO_ROOT / "tools/batched/train_equivalence.py"), f"--candidate-args={candidate}",
               "--", *[a for a in self.PPO_ARGS if a not in drop], *extra, "--init-from", str(init)]
        res = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=3600)
        self.assertEqual(res.returncode, 0, res.stdout[-4000:] + res.stderr[-4000:])
        self.assertIn("[EQUIV] PASS", res.stdout)
        print("\n".join(ln for ln in res.stdout.splitlines() if ln.startswith("[EQUIV]")))

    def test_t0_multigame_w2_m2(self):
        self._run("--env-backend multigame --games-per-worker 2")

    def test_t0_multigame_w1_m4(self):
        self._run("--env-backend multigame --games-per-worker 4")

    def test_t0_multigame_async_update(self):
        self._run("--env-backend multigame --games-per-worker 2", ["--async-update"])

    def test_t0_multigame_overlap_rollout(self):
        # --trim-legal-padding is refused with --overlap-rollout, so this one runs at full legal width.
        self._run("--env-backend multigame --games-per-worker 2", ["--overlap-rollout"], drop=("--trim-legal-padding",))


if __name__ == "__main__":
    unittest.main()
