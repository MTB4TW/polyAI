"""Batched-pipeline trainer, lockstep (batched-pipeline plan, milestone M2). Opt-in; ppo.py stays the default.

    python py_rl/cleanrl/cleanrl/ppo_batched.py [batched flags] [every ppo.py flag]

In lockstep the slot machine's vector env (`--env-backend batched`, pol_env/Tribes/py/batched/vector_env.py)
returns exactly what AsyncVectorEnv over legacy envs returns (gate L3), so the lockstep trainer IS ppo.py's
training loop over that vector env: rollout storage, legal trimming, GAE with gamma per turn, the PPO update
(`ppo_update.run_ppo_update`, extracted in M0a), PopArt, the privileged critic, --async-update, checkpoints and the
`.action_interface.json` sidecar (ppo.py's own writer, so the sidecar keys and strings are unchanged). This file
parses the batched flags, checks them, and runs ppo.py as __main__ with `--env-backend batched`; nothing in
ppo.py is duplicated or patched. Gate T0/T1: tools/tests/test_train_equivalence.py (bitwise equal to ppo.py with
N=4 legacy envs, sync and --async-update).

The ragged scheduler (M3) needs its own rollout loop (rows arrive per slot, not per [T, N] step) and will live
here; until then `--scheduler ragged` is refused.

Batched flags (all optional):
  --slots G                 slots of the lockstep vector env; must equal --num-envs (default: --num-envs)
  --shards S                1 (default): one in-process shard. S > 1: S shard processes (pol_env/Tribes/py/batched/
                            shards.py), G must divide by S
  --scheduler lockstep      (ragged: M3)
  --rng legacy              (counter: M3) legacy = each slot reproduces the legacy env's random streams (rng.py)
  --kernels all=legacy      kernels/__init__.py flag syntax; M2 runs the oracle's per-slot code, so only all=legacy
  --champion-batch exact    exact | batched | pairsafe (opponents/champion_slots.py; exact for evaluation and parity)
  --snapshot-batch batch1   batch1 | grouped (opponents/snapshot_pool.py)
  --snapshot-pool           one model per league snapshot shared by every slot (a Generator per slot)
  --engine-workers W        engine_fast Batch worker threads per shard (default 1)
"""

from __future__ import annotations

import argparse
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PPO_PATH = os.path.join(HERE, "ppo.py")

# Read by pol_env/Tribes/py/batched/vector_env.build_from_args (the backend builder only gets ppo.py's args).
OPTION_ENV = {
    "champion_batch": "POLYVISION_BATCHED_CHAMPION_BATCH",
    "snapshot_batch": "POLYVISION_BATCHED_SNAPSHOT_BATCH",
    "snapshot_pool": "POLYVISION_BATCHED_SNAPSHOT_POOL",
    "engine_workers": "POLYVISION_BATCHED_ENGINE_WORKERS",
    "shards": "POLYVISION_BATCHED_SHARDS",
    "kernels": "POLYVISION_BATCHED_KERNELS",
    "rng": "POLYVISION_BATCHED_RNG",
}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--slots", type=int, default=None)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--scheduler", default="lockstep")
    p.add_argument("--rng", default="legacy")
    p.add_argument("--kernels", default="all=legacy")
    p.add_argument("--champion-batch", default="exact", choices=("exact", "batched", "pairsafe"))
    p.add_argument("--snapshot-batch", default="batch1", choices=("batch1", "grouped"))
    p.add_argument("--snapshot-pool", action="store_true")
    p.add_argument("--engine-workers", type=int, default=1)
    p.add_argument("--batched-help", action="store_true")
    return p


def _num_envs(rest) -> int:
    for i, a in enumerate(rest):
        if a == "--num-envs" and i + 1 < len(rest):
            return int(rest[i + 1])
        if a.startswith("--num-envs="):
            return int(a.split("=", 1)[1])
    return 4  # ppo.py's default


def prepare(argv):
    """(ppo.py argv, options) after checking the batched flags; sets the options' environment variables."""
    ns, rest = parser().parse_known_args(list(argv))
    if ns.batched_help:
        print(__doc__)
        raise SystemExit(0)
    if any(a == "--env-backend" or a.startswith("--env-backend=") for a in rest):
        raise SystemExit("ppo_batched.py sets --env-backend batched itself")
    if ns.scheduler != "lockstep":
        raise SystemExit(f"--scheduler {ns.scheduler}: only lockstep exists in M2 (ragged is M3)")
    if ns.rng != "legacy":
        raise SystemExit(f"--rng {ns.rng}: only legacy exists in M2 (counter is M3)")
    from pol_env.Tribes.py.batched.kernels import parse_flag  # noqa: E402  (also checks combat on polybots)

    choice = parse_flag(ns.kernels)
    if any(v != "legacy" for v in choice.values()):
        raise SystemExit(f"--kernels {ns.kernels}: M2 runs the legacy per-slot code; vec kernels plug in with M5")
    n = _num_envs(rest)
    slots = n if ns.slots is None else int(ns.slots)
    if slots != n:
        raise SystemExit(f"--slots {slots} must equal --num-envs {n} under the lockstep scheduler")
    if ns.shards < 1 or slots % ns.shards:
        raise SystemExit(f"--shards {ns.shards} must divide --slots {slots}")
    opts = {"champion_batch": ns.champion_batch, "snapshot_batch": ns.snapshot_batch,
            "snapshot_pool": "1" if ns.snapshot_pool else "0", "engine_workers": str(int(ns.engine_workers)),
            "shards": str(int(ns.shards)), "kernels": ns.kernels, "rng": ns.rng}
    for k, v in opts.items():
        os.environ[OPTION_ENV[k]] = str(v)
    return list(rest) + ["--env-backend", "batched"], opts


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    ppo_argv, opts = prepare(argv)
    print(f"[BATCHED] lockstep slot machine: {opts}", flush=True)
    sys.argv = [PPO_PATH] + ppo_argv
    runpy.run_path(PPO_PATH, run_name="__main__")


if __name__ == "__main__":
    repo = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
    if repo not in sys.path:
        sys.path.insert(0, repo)
    main()
