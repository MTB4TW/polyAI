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

import numpy as np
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

    def test_ragged_two_shards_vec_kernels_padded_update(self):
        # --shards 2 (ShardedRaggedScheduler), --kernels all=vec (observations through each shard's vec pipeline),
        # --ragged-update-rows -1 (every update padded to rows_per_rollout + slots masked rows)
        with tempfile.TemporaryDirectory() as tmp:
            argv = ["--scheduler", "ragged", "--slots", "8", "--rows-per-rollout", "128", "--shards", "2",
                    "--kernels", "all=vec", "--ragged-update-rows", "-1"]
            out, ck = self._train(argv, 30612, "m3_ragged_shards", tmp)
            its = re.findall(r"\[RAGGED\] it=(\d+) global_step=(\d+) rows=(\d+) .*games=(\d+) "
                             r".*recompute_max=([0-9.e+-]+)", out)
            self.assertEqual(len(its), 4, out[-2000:])
            self.assertTrue(all(128 <= int(r) <= 136 for _, _, r, _, _ in its), its)
            self.assertGreater(int(its[-1][3]), 0)
            self.assertTrue(all(float(r) == 0.0 for *_, r in its), its)
            self.assertIn("2 shard(s)", out)
            a = json.load(open(ck + ".action_interface.json"))
            self.assertEqual(a["training_batched_scheduler"]["shards"], 2)
            self.assertEqual(a["training_batched_scheduler"]["update_rows"], 136)

    def test_ragged_resume(self):
        # a run stopped after 2 iterations resumes to 4: step and iteration continue, every slot's episode counter
        # moves past the saved one (no sampler key reused), and a different structural setting is refused
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            argv = ["--scheduler", "ragged", "--slots", "8", "--rows-per-rollout", "128"]
            saved = list(ARGS)
            try:
                ARGS[ARGS.index("--total-timesteps") + 1] = "256"
                out1, ck1 = self._train(argv, 30613, "m3_ragged_resume", tmp)
            finally:
                ARGS[:] = saved
            run_dir = os.path.dirname(ck1)
            b1 = torch.load(ck1 + ".resume.pt", map_location="cpu", weights_only=False)
            self.assertEqual(b1["extras"]["batched"]["scheduler"], "ragged")
            ep1 = np.asarray(b1["extras"]["scheduler"]["episode"])
            step1 = int(b1["global_step"])
            self.assertEqual(int(b1["iteration"]), 2)
            # resume: init-from must go (the bundle restores the weights)
            res = [x for x in ARGS]
            i = res.index("--init-from")
            del res[i:i + 2]
            cmd = [sys.executable, "-W", "ignore", str(REPO / "py_rl/cleanrl/cleanrl/ppo_batched.py"), *argv, *res,
                   "--seed", "30613", "--exp-name", "m3_ragged_resume", "--resume", run_dir]
            p = subprocess.run(cmd, cwd=tmp, env=_env(), capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stdout[-3000:] + p.stderr[-3000:])
            self.assertIn("[RESUME]", p.stdout)
            its = re.findall(r"\[RAGGED\] it=(\d+) global_step=(\d+)", p.stdout)
            self.assertEqual(int(its[0][0]), 3, its)
            self.assertGreater(int(its[0][1]), step1)
            self.assertGreaterEqual(int(its[-1][1]), 512)
            ck2 = sorted(glob.glob(os.path.join(run_dir, "model_checkpoint_*.cleanrl_model")),
                         key=lambda s: int(re.search(r"_(\d+)\.cleanrl_model$", s).group(1)))[-1]
            b2 = torch.load(ck2 + ".resume.pt", map_location="cpu", weights_only=False)
            # load_state was applied (this holds by construction: it is not a proof that no key is reused)
            self.assertTrue((np.asarray(b2["extras"]["scheduler"]["episode"]) > ep1).all())
            # a structural difference (rows per rollout keys the rollout) is refused
            bad = [("256" if x == "128" else x) for x in cmd]
            p = subprocess.run(bad, cwd=tmp, env=_env(), capture_output=True, text=True)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("rows_per_rollout", p.stdout + p.stderr)

    def test_ragged_sigterm_save_with_shards_and_resume(self):
        # SIGTERM while two shards are mid-collect (tick replies in flight): the save must use the scheduler
        # counters cached at the end of the last collect (never ask the shards), write weights + bundle with the
        # same step, exit 143 without orphan shards; the bundle then resumes under --shards 2
        # (ShardedRaggedScheduler.load_state, per-shard episode bases)
        import signal
        import time

        import torch

        with tempfile.TemporaryDirectory() as tmp:
            argv = ["--scheduler", "ragged", "--slots", "8", "--rows-per-rollout", "128", "--shards", "2"]
            args = list(ARGS)
            args[args.index("--total-timesteps") + 1] = "100000"
            cmd = [sys.executable, "-W", "ignore", "-u", str(REPO / "py_rl/cleanrl/cleanrl/ppo_batched.py"), *argv,
                   *args, "--seed", "30614", "--exp-name", "m3_ragged_sigterm"]
            p = subprocess.Popen(cmd, cwd=tmp, env=_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True)
            lines = []
            try:
                for line in p.stdout:
                    lines.append(line)
                    if line.startswith("[RAGGED] it=3 "):
                        break
                time.sleep(1.0)  # past the save bookkeeping, into the next collect
                p.send_signal(signal.SIGTERM)
                rest, _ = p.communicate(timeout=300)
            finally:
                if p.poll() is None:
                    p.kill()
            out = "".join(lines) + rest
            self.assertEqual(p.returncode, 143, out[-3000:])
            self.assertIn("SIGTERM received", out)
            self.assertNotIn("Traceback", out, out[-3000:])
            ckpts = sorted(glob.glob(os.path.join(tmp, "runs", "*__m3_ragged_sigterm__*",
                                                  "model_checkpoint_*.cleanrl_model")),
                           key=lambda s: int(re.search(r"_(\d+)\.cleanrl_model$", s).group(1)))
            ck = ckpts[-1]
            step = int(re.search(r"_(\d+)\.cleanrl_model$", ck).group(1))
            self.assertIn(f"checkpoint_saved={os.path.relpath(ck, tmp)}", out)
            b = torch.load(ck + ".resume.pt", map_location="cpu", weights_only=False)
            self.assertEqual(b.get("reason"), "SIGTERM", {k: b[k] for k in b if k != "optimizer"}.keys())
            self.assertEqual(int(b["global_step"]), step)
            self.assertGreaterEqual(int(b["iteration"]), 3)
            ep = np.asarray(b["extras"]["scheduler"]["episode"])
            self.assertEqual(ep.shape, (8,))
            self.assertEqual(b["extras"]["batched"]["rows_per_rollout"], 128)
            # resume under two shards for two more iterations
            res = list(args)
            res[res.index("--total-timesteps") + 1] = str(step + 256)
            i = res.index("--init-from")
            del res[i:i + 2]
            run_dir = os.path.dirname(ck)
            cmd = [sys.executable, "-W", "ignore", str(REPO / "py_rl/cleanrl/cleanrl/ppo_batched.py"), *argv, *res,
                   "--seed", "30614", "--exp-name", "m3_ragged_sigterm", "--resume", run_dir]
            q = subprocess.run(cmd, cwd=tmp, env=_env(), capture_output=True, text=True)
            self.assertEqual(q.returncode, 0, q.stdout[-3000:] + q.stderr[-3000:])
            its = re.findall(r"\[RAGGED\] it=(\d+) global_step=(\d+)", q.stdout)
            self.assertEqual(int(its[0][0]), int(b["iteration"]) + 1, its)
            self.assertIn("2 shard(s)", q.stdout)
            ck2 = sorted(glob.glob(os.path.join(run_dir, "model_checkpoint_*.cleanrl_model")),
                         key=lambda s: int(re.search(r"_(\d+)\.cleanrl_model$", s).group(1)))[-1]
            b2 = torch.load(ck2 + ".resume.pt", map_location="cpu", weights_only=False)
            # load_state was applied per shard: every slot's counter is past the saved one
            self.assertTrue((np.asarray(b2["extras"]["scheduler"]["episode"]) > ep).all())


class RaggedFlagTest(unittest.TestCase):
    """Fast, always on: the ragged scheduler serves the ObservePipeline's observe requests (H3), so
    ppo_batched.prepare accepts ragged with vec encode kernels as well as legacy."""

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

    def test_ragged_accepts_vec_encode_kernels(self):
        for flag in ("all=vec", "pbx.threat=vec", "all=legacy,catalog=vec"):
            _, opts = self._prepare(flag)
            self.assertEqual(opts["scheduler"], "ragged", flag)

    def test_ragged_accepts_legacy_kernels(self):
        _, opts = self._prepare("all=legacy")
        self.assertEqual(opts["scheduler"], "ragged")


if __name__ == "__main__":
    unittest.main()
