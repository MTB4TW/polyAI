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

`--scheduler ragged` (M3) needs its own rollout loop (rows arrive per slot, not per [T, N] step): it runs
ppo_ragged.py (RaggedScheduler + CSR RolloutStore + compute_gae_ragged + the same run_ppo_update) instead of ppo.py.
Lockstep stays the default.

Batched flags (all optional):
  --slots G                 slots of the lockstep vector env; must equal --num-envs (default: --num-envs)
  --shards S                1 (default): one in-process shard. S > 1: S shard processes (pol_env/Tribes/py/batched/
                            shards.py), G must divide by S
  --scheduler lockstep      lockstep (default; ppo.py's loop) | ragged (ppo_ragged.py; --shards S > 1 runs
                            ShardedRaggedScheduler over S shard processes)
  --rng legacy              lockstep: legacy = each slot reproduces the legacy env's random streams (rng.py).
                            ragged: counter (the default there) = learner actions by Gumbel-max keyed by
                            (slot, episode, decision) from CounterRng(--seed)
  --rows-per-rollout B      ragged: closed learner rows per rollout before the drain (default num_envs x num_steps)
  --per-row-forward         ragged: one policy forward per row (batch-invariant logits; for parity runs, slow)
  --ragged-minibatch ceil   ragged: ceil (every row once per epoch, minibatch ceil(rows / num_minibatches)) |
                            fixed (num_minibatches x B // num_minibatches rows per epoch; constant shapes for MPS)
  --ragged-update-rows N    ragged: pad every update to a constant N rows (masked rows; constant shapes for MPS).
                            0 = off (default); -1 = rows_per_rollout + slots (the largest rollout the drain can give)
  --ragged-observe-min F    ragged: answer observation requests once a fraction F of a shard's slots wait for one
                            (wider vec-kernel batches; default 0 = every tick)
  --ragged-pipeline K       ragged: each shard process runs its slots as K lanes, so it keeps stepping some games
                            while the trainer runs the policy forward for others (pipelined inference; per-slot
                            rows unchanged). 1 = off (default); K > 1 also runs --shards 1 in a shard process
  --ragged-pipeline-min-lanes M  with --ragged-pipeline: a forward waits until M lanes have reported (or no other
                            lane is stepping); fewer, larger forwards. Default 1
  --rollout-pin-memory      ragged, CUDA: rollout forward inputs go through pinned host buffers with non_blocking
                            copies (exact; ignored on CPU / MPS)
  --learner-uploads         ragged --async-update: the main thread only gathers the update inputs on the host; the
                            learner job uploads them (and builds the CSR legal rows, bootstraps and GAE / V-trace
                            closures) on the learner thread. Exact (plumbing only; CHANGELOG 152)
  --rollout-autocast bf16   ragged: the rollout forward runs under bf16 autocast (NOT exact: the stored logprobs
                            differ from the learner's fp32 recompute; see --old-logprob-recompute-tol). off (default)
  --rollout-queue Q         ragged --async-update: rollouts the collector may run ahead of the learner (default 1 =
                            today's --async-update). Rollout k is collected while updates k-Q .. k-1 may still be
                            queued or running; the collector waits only when the learner falls more than Q behind
  --actor-param-refresh-updates K
                            ragged --async-update: refresh the acting parameters every K updates (default 1). Rollout
                            k acts with the parameters after update k-1-Q rounded down to a multiple of K, so the
                            policy lag is at most Q + K - 1; reproducible (serial reference
                            POLYVISION_RAGGED_ASYNC_SERIAL=1)
  --actor-param-refresh-seconds T
                            ragged --async-update: instead, at each rollout boundary refresh to the newest finished
                            update once T seconds passed since the last refresh (timing-dependent: not reproducible,
                            refused by the serial reference)
  --vtrace                  ragged: V-trace targets and advantages (clipped importance weights) instead of GAE, for
                            policy lag > 1 (--vtrace-rho-bar 1, --vtrace-c-bar 1, --vtrace-ratio target | behaviour:
                            PPO's ratio against the learner's policy at the start of the update, or against the
                            stored behaviour logprobs; behaviour is experimental: the advantages already carry
                            min(rho_bar, pi/mu), so pi/mu weighs each row twice)
  --shaping-scale-schedule "F0:S0,F1:S1,..."
                            ragged, combat on polybots: piecewise-linear shaping scale in the fraction of
                            --total-timesteps (e.g. "0:1.0,0.6:1.0,1.0:0.0"), recomputed from the global step at
                            every rollout boundary and sent to every slot of every shard; the reward's shaping part
                            (all but win / loss / timeout, early_win, turn_penalty) is multiplied by it, on top of
                            any POLYVISION_COMBAT_REWARD_SHAPING_SCALE. Logged as charts/shaping_scale, written to the
                            sidecar (training_shaping_scale_schedule); --resume continues it from the restored step.
                            Off (default) = unchanged (CHANGELOG 159)
  --teacher-floor F         ragged, with --teacher checkpoint:PATH: the anchor-KL coefficient decays linearly as
                            before (--teacher-coef / --teacher-decay-frac) but never below min(F, --teacher-coef).
                            Default: off (0, unchanged; CHANGELOG 227)
  --league-latest-every N   ragged, POLYVISION_COMBAT_LEAGUE_MIX (AlphaStar main-agent league, CHANGELOG 161): write the
                            weights the next rollout acts with as <run dir>/latest.cleanrl_model (+ sidecar) before
                            the first rollout and every N rollouts; the shards' leagues play it in the mix's self-play
                            branch (reloaded when the file changes). Default: off
  --new-param-lr-mult M (default 3) / --new-param-lr-updates N
                            ragged, with --init-from: parameters the warm start left fresh (absent from the checkpoint,
                            e.g. spatial_resnet_any's new blocks and heads) go in a second Adam group at M x the
                            learning rate for the first N updates, then at the same rate. Default: off (CHANGELOG 183)
  --lr-warmup-updates N     ragged: linear learning-rate warmup over the first N updates (exploiters: of each cycle)
  --lr-floor F              ragged: with --anneal-lr (or an exploiter cycle) the rate never drops below F x lr
  --lr-scale S              ragged: multiply the whole schedule by S (e.g. 0.5 on a --resume to halve by hand)
  --lr-cycle-decay D        ragged, exploiter roles: cycle k peaks at lr x D^k (default 1)
                            All four default to off: the schedule is exactly as before (CHANGELOG 190). Use
                            --no-anneal-lr for a constant rate after the warmup (the main agent of a league).
  --kernels all=legacy      kernels/__init__.py flag syntax (batched/wiring.py): all=legacy runs the oracle's per-slot
                            code; all=vec runs every available vec kernel through the shard's observation pipeline
  --champion-batch exact    exact | batched | pairsafe (opponents/champion_slots.py; exact for evaluation and parity)
  --snapshot-batch batch1   batch1 | stacked (exact, M5h) | grouped (opponents/snapshot_pool.py)
  --snapshot-pool           one model per league snapshot shared by every slot (a Generator per slot)
  --engine-workers W        engine_fast Batch worker threads per shard (default 1)

ppo.py flags pass through unchanged, among them --adv-filter-quantile q / --adv-filter-min m (advantage filtering,
CHANGELOG 151; ragged: needs --ragged-minibatch ceil, so not with --ragged-update-rows).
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
    # allow_abbrev=False: unknown flags pass through to the trainer, so a prefix must never match one of ours
    # (--teacher checkpoint:X was read as --teacher-floor once that flag existed; CHANGELOG 230)
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--slots", type=int, default=None)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--scheduler", default="lockstep")
    p.add_argument("--rng", default=None)
    p.add_argument("--rows-per-rollout", type=int, default=None)
    p.add_argument("--per-row-forward", action="store_true")
    p.add_argument("--ragged-minibatch", default=None, choices=("ceil", "fixed"))
    p.add_argument("--ragged-update-rows", type=int, default=None)
    p.add_argument("--ragged-observe-min", type=float, default=None)
    p.add_argument("--ragged-pipeline", type=int, default=None)
    p.add_argument("--ragged-pipeline-min-lanes", type=int, default=None)
    p.add_argument("--rollout-pin-memory", action="store_true")
    p.add_argument("--learner-uploads", action="store_true")
    p.add_argument("--rollout-autocast", default=None, choices=("off", "bf16"))
    p.add_argument("--rollout-queue", type=int, default=None)
    p.add_argument("--actor-param-refresh-updates", type=int, default=None)
    p.add_argument("--actor-param-refresh-seconds", type=float, default=None)
    p.add_argument("--league-latest-every", type=int, default=None)
    p.add_argument("--new-param-lr-mult", type=float, default=None)
    p.add_argument("--new-param-lr-updates", type=int, default=None)
    p.add_argument("--lr-warmup-updates", type=int, default=None)
    p.add_argument("--lr-floor", type=float, default=None)
    p.add_argument("--lr-scale", type=float, default=None)
    p.add_argument("--lr-cycle-decay", type=float, default=None)
    p.add_argument("--vtrace", action="store_true")
    p.add_argument("--vtrace-rho-bar", type=float, default=None)
    p.add_argument("--vtrace-c-bar", type=float, default=None)
    p.add_argument("--vtrace-ratio", default=None, choices=("target", "behaviour"))
    p.add_argument("--shaping-scale-schedule", default=None)
    p.add_argument("--teacher-floor", type=float, default=None)
    p.add_argument("--kernels", default="all=legacy")
    p.add_argument("--champion-batch", default="exact", choices=("exact", "batched", "pairsafe"))
    p.add_argument("--snapshot-batch", default="batch1", choices=("batch1", "stacked", "grouped"))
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
    if ns.scheduler not in ("lockstep", "ragged"):
        raise SystemExit(f"--scheduler {ns.scheduler}: lockstep or ragged")
    ragged = ns.scheduler == "ragged"
    ns.rng = ns.rng or ("counter" if ragged else "legacy")
    if not ragged and ns.rng != "legacy":
        raise SystemExit(f"--rng {ns.rng}: the lockstep scheduler runs ppo.py's own sampler (legacy only)")
    if ragged and ns.rng != "counter":
        raise SystemExit(f"--rng {ns.rng}: the ragged scheduler samples with the counter rng")
    if not ragged and (ns.rows_per_rollout is not None or ns.per_row_forward or ns.ragged_minibatch
                       or ns.ragged_update_rows is not None or ns.ragged_observe_min is not None):
        raise SystemExit("--rows-per-rollout / --per-row-forward / --ragged-minibatch / --ragged-update-rows / "
                         "--ragged-observe-min need --scheduler ragged")
    if not ragged and (ns.ragged_pipeline is not None or ns.rollout_pin_memory or ns.rollout_autocast is not None):
        raise SystemExit("--ragged-pipeline / --rollout-pin-memory / --rollout-autocast need --scheduler ragged")
    if not ragged and ns.learner_uploads:
        raise SystemExit("--learner-uploads needs --scheduler ragged (and --async-update)")
    if ns.shaping_scale_schedule is not None:
        if not ragged:
            raise SystemExit("--shaping-scale-schedule needs --scheduler ragged")
        from py_rl.cleanrl.cleanrl.shaping_schedule import parse_schedule  # noqa: E402
        try:
            parse_schedule(ns.shaping_scale_schedule)
        except ValueError as e:
            raise SystemExit(str(e))
    pipeline = 1 if ns.ragged_pipeline is None else int(ns.ragged_pipeline)
    if pipeline < 1:
        raise SystemExit(f"--ragged-pipeline {pipeline}: 1 (off) or more lanes per shard")
    min_lanes = 1 if ns.ragged_pipeline_min_lanes is None else int(ns.ragged_pipeline_min_lanes)
    if min_lanes != 1 and (pipeline < 2 or min_lanes < 1):
        raise SystemExit("--ragged-pipeline-min-lanes M >= 1 needs --ragged-pipeline K > 1")
    decoupled_flags = (ns.rollout_queue is not None or ns.actor_param_refresh_updates is not None
                       or ns.actor_param_refresh_seconds is not None or ns.vtrace or ns.vtrace_rho_bar is not None
                       or ns.vtrace_c_bar is not None or ns.vtrace_ratio is not None)
    lr_flags = (ns.lr_warmup_updates, ns.lr_floor, ns.lr_scale, ns.lr_cycle_decay)
    if not ragged and any(v is not None for v in lr_flags):
        raise SystemExit("--lr-warmup-updates / --lr-floor / --lr-scale / --lr-cycle-decay need --scheduler ragged")
    if not ragged and ns.teacher_floor is not None:
        raise SystemExit("--teacher-floor needs --scheduler ragged")
    if not ragged and ns.league_latest_every is not None:
        raise SystemExit("--league-latest-every needs --scheduler ragged (ppo.py's league mix is not ported here)")
    if not ragged and (ns.new_param_lr_mult is not None or ns.new_param_lr_updates is not None):
        raise SystemExit("--new-param-lr-mult / --new-param-lr-updates need --scheduler ragged")
    if not ragged and decoupled_flags:
        raise SystemExit("--rollout-queue / --actor-param-refresh-* / --vtrace* need --scheduler ragged")
    if not ns.vtrace and (ns.vtrace_rho_bar is not None or ns.vtrace_c_bar is not None or ns.vtrace_ratio is not None):
        raise SystemExit("--vtrace-rho-bar / --vtrace-c-bar / --vtrace-ratio need --vtrace")
    if ns.rollout_queue is not None and int(ns.rollout_queue) < 1:
        raise SystemExit("--rollout-queue must be >= 1")
    if ns.actor_param_refresh_updates is not None and int(ns.actor_param_refresh_updates) < 1:
        raise SystemExit("--actor-param-refresh-updates must be >= 1")
    if ns.actor_param_refresh_seconds is not None:
        if float(ns.actor_param_refresh_seconds) <= 0:
            raise SystemExit("--actor-param-refresh-seconds must be > 0")
        if ns.actor_param_refresh_updates is not None:
            raise SystemExit("--actor-param-refresh-seconds and --actor-param-refresh-updates are exclusive")
    for name, val in (("--vtrace-rho-bar", ns.vtrace_rho_bar), ("--vtrace-c-bar", ns.vtrace_c_bar)):
        if val is not None and not float(val) > 0:
            raise SystemExit(f"{name} must be > 0")
    from pol_env.Tribes.py.batched.kernels import parse_flag  # noqa: E402  (also checks combat on polybots)

    parse_flag(ns.kernels)
    from pol_env.Tribes.py.batched.wiring import resolve as _resolve_kernels  # noqa: E402

    _resolve_kernels(ns.kernels)  # validates the flag; vec components without a vec kernel run legacy
    n = _num_envs(rest)
    slots = n if ns.slots is None else int(ns.slots)
    if slots != n and not ragged:
        raise SystemExit(f"--slots {slots} must equal --num-envs {n} under the lockstep scheduler")
    if ns.shards < 1 or slots % ns.shards:
        raise SystemExit(f"--shards {ns.shards} must divide --slots {slots}")
    if pipeline > 1 and (slots // ns.shards) % pipeline:
        raise SystemExit(f"--ragged-pipeline {pipeline} must divide the {slots // ns.shards} slots of each shard")
    if min_lanes > ns.shards * pipeline:
        raise SystemExit(f"--ragged-pipeline-min-lanes {min_lanes} > the {ns.shards * pipeline} lanes "
                         f"(--shards x --ragged-pipeline)")
    opts = {"champion_batch": ns.champion_batch, "snapshot_batch": ns.snapshot_batch,
            "snapshot_pool": "1" if ns.snapshot_pool else "0", "engine_workers": str(int(ns.engine_workers)),
            "shards": str(int(ns.shards)), "kernels": ns.kernels, "rng": ns.rng}
    for k, v in opts.items():
        os.environ[OPTION_ENV[k]] = str(v)
    if ragged:
        ropts = {"slots": slots, "champion_batch": ns.champion_batch, "snapshot_batch": ns.snapshot_batch,
                 "snapshot_pool": bool(ns.snapshot_pool), "engine_workers": int(ns.engine_workers),
                 "rows_per_rollout": ns.rows_per_rollout, "per_row": bool(ns.per_row_forward),
                 "minibatch": ns.ragged_minibatch or "ceil", "shards": int(ns.shards), "kernels": ns.kernels,
                 "update_rows": int(ns.ragged_update_rows or 0),
                 "observe_min": float(ns.ragged_observe_min or 0.0),
                 "scheduler": "ragged", "rng": ns.rng}
        # opt-in only: the keys exist only when the flags are given, so the default options (and the resume bundle
        # and sidecar written from them) stay exactly as before
        if pipeline > 1:
            ropts["pipeline"] = pipeline
        if min_lanes > 1:
            ropts["pipeline_min_lanes"] = min_lanes
        if ns.rollout_pin_memory:
            ropts["rollout_pin_memory"] = True
        if ns.learner_uploads:  # plumbing only (CHANGELOG 152): bitwise equal to the run without it
            ropts["learner_uploads"] = True
        if ns.rollout_autocast not in (None, "off"):
            ropts["rollout_autocast"] = ns.rollout_autocast
        if ns.shaping_scale_schedule is not None:  # CHANGELOG 159 (opt-in: the key exists only when given)
            ropts["shaping_scale_schedule"] = str(ns.shaping_scale_schedule).strip()
        # the decoupled actor-learner options are recorded only when they differ from --async-update's (Q = K = 1),
        # so a run that spells out the defaults writes exactly what a run without them writes
        if ns.rollout_queue is not None and int(ns.rollout_queue) != 1:
            ropts["rollout_queue"] = int(ns.rollout_queue)
        if ns.actor_param_refresh_updates is not None and int(ns.actor_param_refresh_updates) != 1:
            ropts["refresh_updates"] = int(ns.actor_param_refresh_updates)
        if ns.actor_param_refresh_seconds is not None:
            ropts["refresh_seconds"] = float(ns.actor_param_refresh_seconds)
        if ns.league_latest_every is not None:
            # POLYVISION_COMBAT_LEAGUE_MIX self-play (CHANGELOG 161): write the acting weights as <run dir>/
            # latest.cleanrl_model every N updates for the shards' leagues. Opt-in: only recorded when given.
            if int(ns.league_latest_every) < 0:
                raise SystemExit("--league-latest-every must be >= 0")
            if int(ns.league_latest_every) > 0:
                ropts["league_latest_every"] = int(ns.league_latest_every)
        if ns.new_param_lr_updates is not None or ns.new_param_lr_mult is not None:
            # CHANGELOG 183 (opt-in: the keys exist only when given): parameters new to --init-from in a second Adam
            # group at mult x the learning rate for the first N updates
            updates = int(ns.new_param_lr_updates or 0)
            mult = 3.0 if ns.new_param_lr_mult is None else float(ns.new_param_lr_mult)
            if updates < 0 or not mult > 0:
                raise SystemExit("--new-param-lr-updates must be >= 0 and --new-param-lr-mult > 0")
            if updates > 0:
                ropts["new_param_lr_mult"] = mult
                ropts["new_param_lr_updates"] = updates
        # learning-rate schedule (CHANGELOG 190): recorded only when it differs from the default (unchanged runs)
        if ns.lr_warmup_updates is not None:
            if int(ns.lr_warmup_updates) < 0:
                raise SystemExit("--lr-warmup-updates must be >= 0")
            if int(ns.lr_warmup_updates) > 0:
                ropts["lr_warmup_updates"] = int(ns.lr_warmup_updates)
        if ns.lr_floor is not None:
            if not 0.0 <= float(ns.lr_floor) <= 1.0:
                raise SystemExit("--lr-floor must be between 0 and 1 (a fraction of --learning-rate)")
            if float(ns.lr_floor) > 0.0:
                ropts["lr_floor"] = float(ns.lr_floor)
        if ns.lr_scale is not None:
            if not float(ns.lr_scale) > 0.0:
                raise SystemExit("--lr-scale must be > 0")
            if float(ns.lr_scale) != 1.0:
                ropts["lr_scale"] = float(ns.lr_scale)
        if ns.lr_cycle_decay is not None:
            if not float(ns.lr_cycle_decay) > 0.0:
                raise SystemExit("--lr-cycle-decay must be > 0")
            if float(ns.lr_cycle_decay) != 1.0:
                ropts["lr_cycle_decay"] = float(ns.lr_cycle_decay)
        if ns.teacher_floor is not None:  # CHANGELOG 227: recorded only when > 0 (unchanged runs)
            if not (float(ns.teacher_floor) >= 0.0 and float(ns.teacher_floor) < float("inf")):
                raise SystemExit("--teacher-floor must be >= 0")
            if float(ns.teacher_floor) > 0.0:
                ropts["teacher_floor"] = float(ns.teacher_floor)
        if ns.vtrace:
            ropts["vtrace"] = True
            ropts["vtrace_rho_bar"] = float(1.0 if ns.vtrace_rho_bar is None else ns.vtrace_rho_bar)
            ropts["vtrace_c_bar"] = float(1.0 if ns.vtrace_c_bar is None else ns.vtrace_c_bar)
            ropts["vtrace_ratio"] = ns.vtrace_ratio or "target"
        return list(rest), ropts
    return list(rest) + ["--env-backend", "batched"], opts


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    ppo_argv, opts = prepare(argv)
    if opts.get("scheduler") == "ragged":
        print(f"[BATCHED] ragged scheduler: {opts}", flush=True)
        from py_rl.cleanrl.cleanrl import ppo_ragged
        try:
            return ppo_ragged.main(ppo_argv, opts)
        except BaseException as exc:  # --track (CHANGELOG 166): finish the W&B run with the exit code, then re-raise
            wandb_track = sys.modules.get("py_rl.cleanrl.cleanrl.wandb_track")  # imported only with --track
            if wandb_track is not None:
                wandb_track.abort_active(exc)
            raise
    print(f"[BATCHED] lockstep slot machine: {opts}", flush=True)
    sys.argv = [PPO_PATH] + ppo_argv
    runpy.run_path(PPO_PATH, run_name="__main__")


if __name__ == "__main__":
    repo = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
    if repo not in sys.path:
        sys.path.insert(0, repo)
    main()
