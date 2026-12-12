"""L5 (batched-pipeline plan, M2; design_parity.md L5): fine-tuning under ppo_batched.py starts from a checkpoint
exactly as ppo.py does.

For the allfeat 1M checkpoint and the coach-v1 s11 1.5M checkpoint, a short ppo.py (async) run and a short
ppo_batched.py run, both `--init-from` that checkpoint, must give:
- the same `.action_interface.json` as the old trainer, except informational `training_*` fields (in practice the
  whole sidecar is equal; the full T0-style comparison below checks it bitwise as well);
- the init checkpoint's interface strings adopted (environment version, catalog fingerprint, observation dim, legal
  feature version);
- `init_from` reporting zero remapped tensors (no "input layers remapped" line) and the saved privileged critic
  loaded (`load_privileged_critic_for_init`).

Opt-in (two ~15 s training runs per checkpoint): POLYVISION_RUN_BATCHED_EQUIV=1, JDK 11 on PATH. The coach
environment is set by the test (record_traces.COACH_ENV, league off, 20-turn horizon so the checkpoints'
environment version matches). s11 is read from POLYVISION_BATCHED_S11 or the polyAI-coach checkout next to this
repository and skipped when absent. Nothing is written outside runs/.
"""
import json
import os
import re
import sys
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
RUN = os.environ.get("POLYVISION_RUN_BATCHED_EQUIV") == "1"

ARGS = ["--total-timesteps", "128", "--num-envs", "4", "--num-steps", "32", "--num-minibatches", "2", "--seed", "1",
        "--gamma", "0.99", "--gamma-per-turn", "--no-clip-vloss", "--update-epochs", "2", "--save-model",
        "--save-frequency", "128", "--network-arch", "spatial_resnet_composed", "--actor-mode", "legal_features",
        "--max-legal-actions", "512", "--privileged-critic", "--old-logprob-recompute-tol", "1e-3", "--no-cuda",
        "--torch-threads", "1", "--learning-rate", "2.5e-4", "--ent-coef", "0.01", "--critic-warmup-steps", "0",
        "--trim-legal-padding"]
ADOPTED = ("phase1_environment_version", "action_catalog_fingerprint", "observation_dim",
           "legal_action_feature_version", "network_arch", "actor_mode", "privileged_critic")


def _checkpoints():
    from tools.batched.record_traces import ALLFEAT_1M, S11_DEFAULT
    return {"allfeat_1m": Path(ALLFEAT_1M), "s11": Path(S11_DEFAULT)}


@unittest.skipUnless(RUN, "opt-in: POLYVISION_RUN_BATCHED_EQUIV=1")
class BatchedSidecarL5Test(unittest.TestCase):
    def _env(self):
        from tools.batched.record_traces import COACH_ENV
        return {k: v for k, v in COACH_ENV.items() if k != "POLYVISION_PRIVILEGED_OBS"}

    def _l5(self, name):
        init = _checkpoints()[name]
        if not init.exists():
            self.skipTest(f"{name} checkpoint not present: {init}")
        from tools.batched.train_equivalence import PPO_REL, _run, compare_runs
        from tools.batched.train_equivalence_batched import BATCHED_REL

        saved = dict(os.environ)
        try:
            os.environ.update(self._env())
            for k in list(os.environ):
                if k.startswith("POLYVISION_COMBAT_LEAGUE") or k == "KEVINZ_BOT_SRC":
                    os.environ.pop(k)
            logs = REPO / "runs" / "equivalence_logs"
            logs.mkdir(parents=True, exist_ok=True)
            tag = f"l5_{name}_{int(time.time())}_{os.getpid()}"
            args = ARGS + ["--init-from", str(init)]
            dir_a = _run(PPO_REL, f"equiv_async_{tag}", args, str(logs / f"async_{tag}.log"))
            dir_b = _run(BATCHED_REL, f"equiv_batched_{tag}", args, str(logs / f"batched_{tag}.log"))
        finally:
            os.environ.clear()
            os.environ.update(saved)

        sidecar = lambda d: json.loads(next(Path(d).glob("*.cleanrl_model.action_interface.json")).read_text())  # noqa
        sa, sb = sidecar(dir_a), sidecar(dir_b)
        strip = lambda s: {k: v for k, v in s.items() if not k.startswith("training_")}  # noqa: E731
        self.assertEqual(strip(sa), strip(sb))
        src = json.loads(Path(str(init) + ".action_interface.json").read_text())
        for key in ADOPTED:
            if key in src:
                self.assertEqual(sb.get(key), src[key], key)

        log_b = (REPO / "runs" / "equivalence_logs" / f"batched_{tag}.log").read_text()
        self.assertIn("[INIT_FROM]", log_b)
        self.assertNotIn("input layers remapped", log_b)
        m = re.search(r"\[INIT_FROM\] copied=(\d+) extended=(\d+)", log_b)
        self.assertIsNotNone(m)
        self.assertEqual(int(m.group(2)), 0, "no tensor may be extended either")
        self.assertIn("[PRIVILEGED_CRITIC] init: loaded saved critic", log_b)
        self.assertIn("[BATCHED] lockstep slot machine", log_b)  # the candidate really ran the batched backend
        n, diffs = compare_runs(dir_a, dir_b, verbose=False)
        self.assertEqual(diffs, [], diffs[:10])
        self.assertGreater(n, 0)

    def test_allfeat_1m(self):
        self._l5("allfeat_1m")

    def test_s11(self):
        self._l5("s11")


if __name__ == "__main__":
    unittest.main()
