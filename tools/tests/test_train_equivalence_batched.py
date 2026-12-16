"""T0 / T1 (batched-pipeline plan, M2): ppo_batched.py (lockstep slot machine, N=4) is bitwise equal to ppo.py
(AsyncVectorEnv over legacy envs): every checkpoint tensor, resume bundle (Adam, PopArt, RNG states), sidecar and
TensorBoard scalar (tools/batched/train_equivalence_batched.py). T1 adds --async-update; the shard and pairsafe
variants check `--shards 2` and `--champion-batch pairsafe` the same way.

Opt-in (two short training runs each, ~30 s): POLYVISION_RUN_BATCHED_EQUIV=1, JDK 11 on PATH and
runs/init/allfeat_1m present. The test sets the coach environment itself (record_traces.COACH_ENV, league off)
with POLYVISION_MAX_TURNS=4 so each run finishes many games. Champion variants need
KEVINZ_CHAMPION_WEIGHTS.
"""
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
RUN = os.environ.get("POLYVISION_RUN_BATCHED_EQUIV") == "1"
MIN_GAMES = 8  # with 4-turn games; one 20-turn game at most would barely test autoreset
INIT = REPO / "runs" / "init" / "allfeat_1m" / "model_checkpoint_1000000.cleanrl_model"

ARGS = ["--total-timesteps", "384", "--num-envs", "4", "--num-steps", "32", "--num-minibatches", "2", "--seed", "1",
        "--gamma", "0.99", "--gamma-per-turn", "--no-clip-vloss", "--update-epochs", "8", "--save-model",
        "--save-frequency", "128", "--network-arch", "spatial_resnet_composed", "--actor-mode", "legal_features",
        "--max-legal-actions", "512", "--privileged-critic", "--old-logprob-recompute-tol", "1e-3", "--no-cuda",
        "--torch-threads", "1", "--learning-rate", "2.5e-4", "--target-kl", "0.02", "--ent-coef", "0.01",
        "--critic-warmup-steps", "0", "--trim-legal-padding", "--init-from", str(INIT)]


@unittest.skipUnless(RUN and INIT.exists(), "opt-in: POLYVISION_RUN_BATCHED_EQUIV=1 and the allfeat 1M checkpoint")
class BatchedTrainEquivalenceTest(unittest.TestCase):
    def _equiv(self, extra=(), batched_args="", env=None, kernels=None, ignore_tags=None):
        from tools.batched.record_traces import COACH_ENV
        e = dict(os.environ)
        # The coach polybots environment without the league (docs/batched-pipeline/m0a.md), with 4-turn games so
        # every run crosses many episode ends (trainer-side autoreset, final_obs / final_info under the backend).
        e.update({k: v for k, v in COACH_ENV.items() if k != "POLYVISION_PRIVILEGED_OBS"})
        for k in list(e):
            if k.startswith("POLYVISION_COMBAT_LEAGUE") or k == "KEVINZ_BOT_SRC":
                e.pop(k)
        e["POLYVISION_MAX_TURNS"] = os.environ.get("POLYVISION_BATCHED_EQUIV_MAX_TURNS", "4")
        e.update(env or {})
        cmd = [sys.executable, str(REPO / "tools" / "batched" / "train_equivalence_batched.py")]
        if batched_args:
            cmd.append(f"--batched-args={batched_args}")
        if kernels:
            cmd.append(f"--kernels={kernels}")
        if ignore_tags:
            cmd.append(f"--ignore-tags={ignore_tags}")
        cmd += ["--", *ARGS, *extra]
        p = subprocess.run(cmd, cwd=REPO, env=e, capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout[-4000:] + p.stderr[-2000:])
        self.assertIn("[EQUIV] PASS", p.stdout)
        m = re.search(r"\[EQUIV\] episodes: games_completed=(\d+)", p.stdout)
        self.assertIsNotNone(m, p.stdout[-2000:])
        self.assertGreaterEqual(int(m.group(1)), MIN_GAMES, p.stdout[-2000:])
        if kernels:
            self._check_kernels_ran(p.stdout, batched_args)

    def _check_kernels_ran(self, stdout, batched_args):
        """A vec run must really use the pipeline: otherwise PASS would compare legacy with legacy."""
        m = re.search(r"\[EQUIV\] candidate log: (.+)", stdout)
        self.assertIsNotNone(m, stdout[-2000:])
        log = Path(m.group(1).strip()).read_text()
        shards = int((re.search(r"--shards=(\d+)", batched_args or "") or [None, 1])[1])
        on = re.findall(r"\[BATCHED\] kernel pipeline: flag=\S+ observer_on=(\d+)/(\d+) vec=(\S+)", log)
        self.assertEqual(len(on), shards, log[-3000:])
        for k, g, vec in on:
            self.assertEqual(k, g, "every slot must be on the pipeline")
            self.assertIn("catalog", vec.split(","))
            self.assertIn("pbx.memory", vec.split(","))
        rep = re.findall(r"\[BATCHED\] kernel report: component_slots=(\d+) fallbacks=(\d+) observes=(\d+)", log)
        self.assertEqual(len(rep), shards, log[-3000:])
        for slots, falls, obs in rep:
            self.assertGreater(int(obs), 0)
            self.assertGreater(int(slots), 0)
            self.assertEqual(int(falls), 0, f"fallbacks in a coach-v1 rush run: {rep}")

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

    # kernel wiring (docs/batched-pipeline/wiring.md): every available vec kernel on, still bitwise equal
    def test_t0_vec_kernels(self):
        self._equiv(kernels="all=vec")

    def test_t1_vec_kernels(self):
        self._equiv(["--async-update"], kernels="all=vec")

    def test_t1_vec_kernels_two_shards(self):
        self._equiv(["--async-update"], batched_args="--shards=2", kernels="all=vec")

    @unittest.skipUnless(os.environ.get("KEVINZ_CHAMPION_WEIGHTS"), "champion weights not set")
    def test_t1_vec_kernels_champion_pairsafe(self):
        self._equiv(["--async-update"], batched_args="--champion-batch=pairsafe", kernels="all=vec",
                    env={"POLYVISION_POLYBOTS_OPPONENT": "champion_polybots:sample"})


if __name__ == "__main__":
    unittest.main()
