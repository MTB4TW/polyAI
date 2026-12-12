"""M3 (batched-pipeline plan): `ppo_batched.py --scheduler ragged` trains end to end.

A short ragged run (8 slots, 128 closed rows per rollout, 4 iterations, coach env without the league, 4-turn
games, allfeat 1M init, privileged critic, gamma per turn, grouped recompute) must finish, write the two-file
checkpoint, report a zero old-logprob recompute difference on the CPU, finish games, and write the same sidecar
as the lockstep trainer (ppo.py through ppo_batched.py) for the same flags, except the informational training_*
keys. The checkpoint must load into a fresh agent built from its sidecar.

Opt-in like T0/T1: POLYVISION_RUN_BATCHED_EQUIV=1, JDK 11 on PATH, runs/init/allfeat_1m present.
"""
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
RUN = os.environ.get("POLYVISION_RUN_BATCHED_EQUIV") == "1"
INIT = REPO / "runs" / "init" / "allfeat_1m" / "model_checkpoint_1000000.cleanrl_model"

ARGS = ["--total-timesteps", "512", "--num-envs", "8", "--num-steps", "16", "--num-minibatches", "2",
        "--gamma", "0.99", "--gamma-per-turn", "--no-clip-vloss", "--update-epochs", "2", "--save-model",
        "--save-frequency", "256", "--network-arch", "spatial_resnet_composed", "--actor-mode", "legal_features",
        "--max-legal-actions", "512", "--privileged-critic", "--old-logprob-recompute-tol", "1e-3",
        "--old-logprob-recompute-mode", "grouped", "--no-cuda", "--torch-threads", "2", "--trim-legal-padding",
        "--init-from", str(INIT), "--critic-warmup-steps", "0"]


def _env():
    from tools.batched.record_traces import COACH_ENV
    e = dict(os.environ)
    e.update({k: v for k, v in COACH_ENV.items() if k != "POLYVISION_PRIVILEGED_OBS"})
    for k in list(e):
        if k.startswith("POLYVISION_COMBAT_LEAGUE") or k == "KEVINZ_BOT_SRC":
            e.pop(k)
    e["POLYVISION_MAX_TURNS"] = "4"
    return e


@unittest.skipUnless(RUN and INIT.exists(), "opt-in: POLYVISION_RUN_BATCHED_EQUIV=1 and the allfeat 1M checkpoint")
class RaggedTrainerTest(unittest.TestCase):
    def _train(self, batched, seed, name, cwd):
        cmd = [sys.executable, "-W", "ignore", str(REPO / "py_rl/cleanrl/cleanrl/ppo_batched.py"), *batched,
               *ARGS, "--seed", str(seed), "--exp-name", name]
        p = subprocess.run(cmd, cwd=cwd, env=_env(), capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout[-3000:] + p.stderr[-3000:])
        ckpts = sorted(glob.glob(os.path.join(cwd, "runs", f"*__{name}__*", "model_checkpoint_*.cleanrl_model")),
                       key=lambda s: int(re.search(r"_(\d+)\.cleanrl_model$", s).group(1)))
        self.assertTrue(ckpts, p.stdout[-2000:])
        return p.stdout, ckpts[-1]

    def test_ragged_end_to_end_and_sidecar(self):
        with tempfile.TemporaryDirectory() as tmp:
            # the runs/ directory goes to the temp dir; the init checkpoint is an absolute path
            out, ck = self._train(["--scheduler", "ragged", "--slots", "8", "--rows-per-rollout", "128"], 30610,
                                  "m3_ragged", tmp)
            its = re.findall(r"\[RAGGED\] it=(\d+) .*games=(\d+) .*recompute_max=([0-9.e+-]+)", out)
            self.assertEqual(len(its), 4, out[-2000:])
            self.assertGreater(int(its[-1][1]), 0)
            self.assertTrue(all(float(r) == 0.0 for _, _, r in its), its)
            self.assertTrue(os.path.isfile(ck + ".action_interface.json"))
            self.assertTrue(os.path.isfile(ck + ".privileged_critic.pt"))
            _, ck_l = self._train([], 30610, "m3_lockstep", tmp)
            a = json.load(open(ck + ".action_interface.json"))
            b = json.load(open(ck_l + ".action_interface.json"))
            strip = lambda d: {k: v for k, v in d.items() if not k.startswith("training_")}  # noqa: E731
            self.assertEqual(strip(a), strip(b))
            self.assertEqual(a["training_batched_scheduler"]["version"], "ragged_v1")
            # the checkpoint loads into an agent built from its own sidecar
            saved = dict(os.environ)
            os.environ.update(_env())
            try:
                import torch
                from types import SimpleNamespace

                import gymnasium as gym

                from py_rl.cleanrl.cleanrl.agent_factory import make_agent
                spaces = SimpleNamespace(
                    single_observation_space=gym.spaces.Box(-1e9, 1e9, (int(a["observation_dim"]),)),
                    single_action_space=gym.spaces.Discrete(int(a["action_space_n"])))
                agent = make_agent(spaces, network_arch=a["network_arch"], actor_mode=a["actor_mode"],
                                   max_legal_actions=int(a["max_legal_actions"]),
                                   legal_action_feature_dim=int(a["legal_action_feature_dim"]))
                agent.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
            finally:
                os.environ.clear()
                os.environ.update(saved)

    def test_ragged_fixed_minibatches_legacy_recompute(self):
        # --ragged-minibatch fixed (constant minibatch shapes) and the legacy recompute, chunked over the CSR rows
        with tempfile.TemporaryDirectory() as tmp:
            argv = ["--scheduler", "ragged", "--slots", "8", "--rows-per-rollout", "128", "--ragged-minibatch",
                    "fixed"]
            saved = list(ARGS)
            try:
                i = ARGS.index("grouped")
                ARGS[i] = "legacy"
                out, ck = self._train(argv, 30611, "m3_ragged_fixed", tmp)
            finally:
                ARGS[:] = saved
            its = re.findall(r"\[RAGGED\] it=(\d+) global_step=(\d+) .*recompute_max=([0-9.e+-]+)", out)
            self.assertEqual(len(its), 4, out[-2000:])
            self.assertGreaterEqual(int(its[-1][1]), 512)
            self.assertTrue(all(float(r) < 1e-3 for _, _, r in its), its)
            a = json.load(open(ck + ".action_interface.json"))
            self.assertEqual(a["training_batched_scheduler"]["minibatch"], "fixed")


class RaggedFlagTest(unittest.TestCase):
    """Fast, always on: the ragged scheduler does not serve the ObservePipeline's observe requests, so
    ppo_batched.prepare must refuse ragged + any vec encode kernel (it used to crash in RaggedScheduler.settle)."""

    def _prepare(self, kernels):
        saved = dict(os.environ)
        os.environ.update({"POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots"})
        try:
            from py_rl.cleanrl.cleanrl import ppo_batched
            return ppo_batched.prepare(["--scheduler", "ragged", "--slots", "8", "--kernels", kernels,
                                        "--num-envs", "8"])
        finally:
            os.environ.clear()
            os.environ.update(saved)

    def test_ragged_refuses_vec_encode_kernels(self):
        for flag in ("all=vec", "pbx.threat=vec", "all=legacy,catalog=vec"):
            with self.assertRaises(SystemExit) as cm:
                self._prepare(flag)
            self.assertIn("ragged", str(cm.exception), flag)

    def test_ragged_accepts_legacy_kernels(self):
        _, opts = self._prepare("all=legacy")
        self.assertEqual(opts["scheduler"], "ragged")


if __name__ == "__main__":
    unittest.main()
