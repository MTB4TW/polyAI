"""Env-only throughput of the polybots-engine training env through the trainer's vector env (docs/polybots-engine.md,
"Speed"): N spawned workers (gymnasium AsyncVectorEnv, as ppo.py makes them), random legal actions, no policy and
no PPO update. Measures what the env side can deliver, including the inter-process cost.

  .venv/bin/python tools/bench_polybots_vector.py --model-path X.cleanrl_model --envs 1,2,4,8 --steps 300

`--steps` is vector steps per setting (each is N learner steps). Diagnostic only.

`--trainer-wrappers` wraps each env as ppo.py does (compact legal rows; with --shm also the privileged observation
through shared memory) and reads the legal tensors and privileged observation as the trainer does. "main cpu" is
the main process's own CPU time per learner step: what one trainer process can serve at most is 1 / that.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.profile_polybots import TRAINING_ENV  # noqa: E402


def make_env():
    import gymnasium as gym

    from pol_env.Tribes.py import polybots_env as pe

    return gym.make(pe.GYM_MAKE_ID, disable_env_checker=True).unwrapped


def make_trainer_env():
    import gymnasium as gym

    from pol_env.Tribes.py import polybots_env as pe
    from pol_env.Tribes.py.environment_contract import PRIVILEGED_OBS_INFO_KEY
    from py_rl.cleanrl.cleanrl.ppo import CompactLegalInfoWrapper
    from py_rl.cleanrl.cleanrl.shared_rows import SharedInfoRowWrapper, shared_privileged_obs_enabled

    env = gym.wrappers.RecordEpisodeStatistics(gym.make(pe.GYM_MAKE_ID, disable_env_checker=True))
    env = CompactLegalInfoWrapper(env)
    if shared_privileged_obs_enabled():
        env = SharedInfoRowWrapper(env, PRIVILEGED_OBS_INFO_KEY)
    return env


def run(n: int, steps: int, seed: int, trainer_wrappers: bool = False) -> dict:
    import gymnasium as gym
    import numpy as np

    envs = gym.vector.AsyncVectorEnv([make_trainer_env if trainer_wrappers else make_env] * n, context="spawn",
                                     autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    rng = np.random.default_rng(seed)
    try:
        obs, infos = envs.reset(seed=seed)
        if trainer_wrappers:
            import torch

            from py_rl.cleanrl.cleanrl.ppo import (
                _extract_vector_legal_feature_tensors, _extract_vector_legal_tensors, _normalize_final_infos,
            )
            from py_rl.cleanrl.cleanrl.privileged_critic import extract_privileged_obs

            cpu = torch.device("cpu")
            dim = int(np.prod(envs.single_observation_space.shape))

            def actions(infos):
                # What the trainer reads every step (trimmed legal tensors, features, privileged observation).
                infos = _normalize_final_infos(infos, n)
                ids, valid = _extract_vector_legal_tensors(infos, n, 512, envs.single_action_space.n, cpu, trim=32)
                _extract_vector_legal_feature_tensors(infos, n, 512, 47, cpu, width=ids.shape[1])
                extract_privileged_obs(infos, n, dim, cpu)
                ids, valid = ids.numpy(), valid.numpy()
                return np.array([int(rng.choice(ids[i][valid[i]])) for i in range(n)])
        else:
            def actions(infos):
                ids, valid = infos["legal_global_ids_padded"], infos["legal_action_valid_mask"]
                return np.array([int(rng.choice(ids[i][valid[i]])) for i in range(n)])

        for _ in range(10):
            obs, _r, _t, _u, infos = envs.step(actions(infos))
        t0, c0 = time.perf_counter(), time.process_time()
        for _ in range(steps):
            obs, _r, _t, _u, infos = envs.step(actions(infos))
        wall, cpu_s = time.perf_counter() - t0, time.process_time() - c0
    finally:
        envs.close()
    return {"envs": n, "steps_per_s": n * steps / wall, "ms_per_vector_step": 1000 * wall / steps,
            "main_cpu_ms_per_step": 1000 * cpu_s / (n * steps)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-path", required=True, help="checkpoint whose interface the env takes")
    ap.add_argument("--envs", default="1,2,4,8")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--trainer-wrappers", action="store_true", help="wrap and read the envs as ppo.py does")
    ap.add_argument("--shm", action="store_true", help="with --trainer-wrappers: privileged obs via shared memory")
    args = ap.parse_args(argv)
    if args.shm:
        os.environ["POLYVISION_SHM_PRIVILEGED_OBS"] = "1"
    for k, v in TRAINING_ENV.items():
        os.environ.setdefault(k, v)
    os.chdir(REPO_ROOT)
    from pol_env.Tribes.py import polybots_env as pe
    from pol_env.Tribes.py.environment_contract import read_checkpoint_metadata

    pe.use_checkpoint_interface(read_checkpoint_metadata(args.model_path))  # inherited by the spawned workers
    for n in [int(x) for x in args.envs.split(",")]:
        r = run(n, args.steps, args.seed, args.trainer_wrappers)
        print(f"envs={r['envs']:3d}  {r['steps_per_s']:8.1f} steps/s  {r['ms_per_vector_step']:7.2f} ms per vector step  "
              f"{r['steps_per_s'] / r['envs']:7.1f} steps/s per env  main cpu {r['main_cpu_ms_per_step']:.3f} ms/step",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
