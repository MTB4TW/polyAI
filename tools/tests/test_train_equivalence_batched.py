"""T0 / T1 (batched-pipeline plan, M2): ppo_batched.py (lockstep slot machine, N=4) is bitwise equal to ppo.py
(AsyncVectorEnv over legacy envs): every checkpoint tensor, resume bundle (Adam, PopArt, RNG states), sidecar and
TensorBoard scalar (tools/batched/train_equivalence_batched.py). T1 adds --async-update; the shard and pairsafe
variants check `--shards 2` and `--champion-batch pairsafe` the same way.

Opt-in (two short training runs each, ~30 s): POLYVISION_RUN_BATCHED_EQUIV=1, with the coach environment
sourced (league off), JDK 11 on PATH and runs/init/allfeat_1m present. Champion variants need
KEVINZ_CHAMPION_WEIGHTS.
"""
import os
import subprocess
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RUN = os.environ.get("POLYVISION_RUN_BATCHED_EQUIV") == "1"
INIT = REPO / "runs" / "init" / "allfeat_1m" / "model_checkpoint_1000000.cleanrl_model"

ARGS = ["--total-timesteps", "384", "--num-envs", "4", "--num-steps", "32", "--num-minibatches", "2", "--seed", "1",
        "--gamma", "0.99", "--gamma-per-turn", "--no-clip-vloss", "--update-epochs", "8", "--save-model",
        "--save-frequency", "128", "--network-arch", "spatial_resnet_composed", "--actor-mode", "legal_features",
        "--max-legal-actions", "512", "--privileged-critic", "--old-logprob-recompute-tol", "1e-3", "--no-cuda",
        "--torch-threads", "1", "--learning-rate", "2.5e-4", "--target-kl", "0.02", "--ent-coef", "0.01",
        "--critic-warmup-steps", "0", "--trim-legal-padding", "--init-from", str(INIT)]


@unittest.skipUnless(RUN and INIT.exists(), "opt-in: POLYVISION_RUN_BATCHED_EQUIV=1 and the allfeat 1M checkpoint")
class BatchedTrainEquivalenceTest(unittest.TestCase):
    def _equiv(self, extra=(), batched_args="", env=None):
        e = dict(os.environ)
        for k in list(e):
            if k.startswith("POLYVISION_COMBAT_LEAGUE"):
                e.pop(k)
        e.update(env or {})
        cmd = [sys.executable, str(REPO / "tools" / "batched" / "train_equivalence_batched.py")]
        if batched_args:
            cmd.append(f"--batched-args={batched_args}")
        cmd += ["--", *ARGS, *extra]
        p = subprocess.run(cmd, cwd=REPO, env=e, capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout[-4000:] + p.stderr[-2000:])
        self.assertIn("[EQUIV] PASS", p.stdout)

    def test_t0_sync_update(self):
        self._equiv()

    def test_t1_async_update(self):
        self._equiv(["--async-update"])

    def test_t1_two_shards(self):
        self._equiv(["--async-update"], batched_args="--shards=2")

    @unittest.skipUnless(os.environ.get("KEVINZ_CHAMPION_WEIGHTS"), "champion weights not set")
    def test_t1_champion_pairsafe(self):
        self._equiv(["--async-update"], batched_args="--champion-batch=pairsafe",
                    env={"POLYVISION_POLYBOTS_OPPONENT": "champion_polybots:sample"})


if __name__ == "__main__":
    unittest.main()
