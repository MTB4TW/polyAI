"""Ragged-scheduler trainer (batched-pipeline plan, M3). Opt-in: `ppo_batched.py --scheduler ragged`.

ppo.py's rollout loop is built on a [num_steps, num_envs] grid: every env acts once per step. Under the ragged
scheduler (pol_env/Tribes/py/batched/scheduler.py: RaggedScheduler) each slot plays one engine decision per tick
whoever is to move, learner rows arrive per slot when that slot's learner is to move, and a rollout is "at least B
closed rows, then a drain". That needs its own loop, which is this module. Everything else is ppo.py's:

- ppo.py's `Args` (tyro), its interface set-up (`_polybots_interface_from_init`, `_configure_polybots_engine`,
  the legal feature width rules), `agent_factory.make_agent`, `--init-from` (`apply_init_from`), the privileged
  critic and its init, Adam, and the update itself: `ppo_update.run_ppo_update`, unchanged, fed through two
  optional UpdateBatch fields (`gae_fn`: compute_gae_ragged with gamma per turn over per-slot segments and
  per-slot bootstraps; `forward_groups`: each row's rollout forward group and legal width for the grouped
  old-logprob recompute; `legal_csr`: the rollout's CSR legal rows, uploaded once in their compact form and
  densified on the device per minibatch / recompute chunk / forward group at the width the padded path would
  trim that forward to; `minibatch_indices` under --ragged-minibatch fixed). Rows are passed in segment order as
  [B, 1] buffers with args.num_steps = B and args.num_envs = 1; no [B, width] legal tensor is ever built.
- The checkpoint is the same two files with the same sidecar keys and strings as ppo.py writes for this
  configuration (plus the informational `training_batched_scheduler`), and the privileged critic's weights.

Learner actions are sampled by Gumbel-max keyed by (slot, episode, decision) from a CounterRng seeded with --seed
(batched_sampler.py), with one forward per tick over the slots whose learner is to move.

--async-update (opt-in) overlaps the update with collection, with ppo.py's semantics (policy lag 1): while the
learner thread updates on rollout k, rollout k+1 is collected by a copy of the policy (policy_net) holding the
parameters from before that update; the update of rollout k recomputes its old logprobs with behaviour_net (the
parameters that collected rollout k), uses the --anneal-lr rate the serial loop would set for it, and its scalars are
logged at rollout k's step (its [RAGGED] line is printed when it finishes, during the next rollout, and ends with
wait_s and overlap_s: how long it ran while the next rollout was collected). Checkpoints that fall due while an update
is in flight are written once it finishes; a stop (STOP file / SIGUSR1) finishes it first; a SIGTERM save waits for it
without logging it (the bundle always holds the weights after update k with the step and iteration of rollout k).
Learner actions come from the CounterRng (not np.random), so the rollout is a function of the acting parameters alone
and the learner's np.random minibatch draws cannot interleave with it; the learner's one torch draw (a privileged-critic
re-init) takes slot_machine.TORCH_RNG_LOCK, which in-process snapshot loads hold while they save / restore torch's
generator. POLYVISION_RAGGED_ASYNC_SERIAL=1 runs the same lag-1 schedule with the update inline in the main thread (the
reference the threaded run must equal bitwise, tools/tests/test_ragged_async.py); it also checks that the main thread
leaves the python, numpy and torch global RNG streams untouched outside the update (every collect, and everything
else it runs). That bitwise guarantee is tested on the CPU only: on CUDA with --old-logprob-recompute-mode grouped the
rollout's no_tf32 blocks switch process-wide flags, so whether the update's kernels use TF32 depends on timing (as in
ppo.py); 2-shard runs are reproducible only under POLYVISION_RAGGED_SHARD_BARRIER=1 (sync too). After --resume the
acting copy is a fresh copy of the restored weights, so the first rollout after a resume is collected with no lag
(as ppo.py; the bundle does not store the acting copy). Sidecar: training_async_update (informational, as ppo.py).

Decoupled actor-learner (opt-in, with --async-update; async_schedule.py): --rollout-queue Q lets the collector run up to
Q rollouts ahead of the learner (after collecting rollout k it waits only for update k-Q; updates k-Q+1 .. k queue on
the learner thread), and --actor-param-refresh-updates K refreshes the acting parameters every K updates: rollout k acts
with the parameters after update k-1-Q rounded down to a multiple of K, so the policy lag is at most Q + K - 1 and is
fixed by the schedule, not by timing. Each queued update holds the copy that collected its rollout (ActingNets; its
old-logprob check stays exact). With Q > 1 the learner keeps a copy of each version that will act and, for a checkpoint
due at rollout k, a snapshot of its state right after update k (weights, critic, Adam, RNG states); the main thread
writes it when it reaches update k (after collecting rollout k+Q), with the scheduler counters of that moment, so the
threaded run equals POLYVISION_RAGGED_ASYNC_SERIAL=1 bitwise. Q = K = 1 is the schedule above, bitwise (and records no
new option). --actor-param-refresh-seconds T instead refreshes to the newest finished update at a rollout boundary
once T seconds have passed (timing-dependent; the serial reference refuses it). Behaviour versions are recorded per
rollout (the acting parameters change only at rollout boundaries, so every row of a rollout shares one), logged as
async/policy_lag and async/behaviour_version and as lag= at the end of the [RAGGED] line.

--vtrace (opt-in, any ragged run): V-trace (gae.compute_vtrace_ragged, rho_bar = c_bar = 1 by default) replaces GAE for
the advantages and value targets, from the stored behaviour logprobs and the learner's logprobs and values at the start
of the update (UpdateBatch.vtrace_fn); --vtrace-ratio target (default) takes PPO's clipped ratio against that policy
instead of the behaviour policy. Scalars vtrace/rho_mean, rho_clipped_frac, abs_log_rho_mean, abs_log_rho_max.

--teacher checkpoint:PATH (opt-in, CHANGELOG 160; anchor_kl.py, as ppo.py): the PPO loss gains coef * KL(anchor || pi)
over each minibatch's legal slots, the anchor a frozen copy of the checkpoint (same action interface as the run), run
in the learner on the minibatch the update already holds (run_ppo_update's anchor term, unchanged), so rows the
advantage filter drops are dropped from the anchor term too, and under --async-update it runs in the learner thread
inside its device turn. coef follows --teacher-coef / --teacher-decay-frac (linear to 0) by step, like --anneal-lr:
coef * max(0, 1 - (step before the rollout / total) / decay_frac), which is ppo.py's per-iteration schedule when every
rollout has B rows and continues from the restored step after --resume. --teacher-floor F (ppo_batched, CHANGELOG 227;
default 0 = unchanged): the coefficient never decays below min(F, coef) (recorded as training_teacher.floor). Logged as losses/anchor_kl and
charts/teacher_coef (and anchor_kl= teacher_coef= at the end of the [RAGGED] line). Off: nothing changes.

--track (opt-in, CHANGELOG 166; wandb_track.py): every TensorBoard scalar also goes to one W&B run per run folder
(x-axis global_step; the id is kept in <run dir>/wandb_run_id.txt so --resume continues the same run). Project
--wandb-project-name (ppo.py's default "cleanRL" becomes $WANDB_PROJECT or "polyAI"), entity --wandb-entity. Off:
nothing changes.

Not supported here (refused): --overlap-rollout, --teacher other than checkpoint:PATH (the env-side kickstart
teacher), --norm-returns, actor mode dense_debug.
--resume works as in ppo.py (resume.py): weights, critic, optimizer, step and iteration, RNG states and the critic
guard are restored, games in progress are not continued (each slot starts a new game, with the episode counter after
the saved one, so no sampler key is reused); the batched structural settings (resume.py BATCHED_STRUCTURAL_ARGS)
must match. --shards S > 1 runs the slots in S shard processes (ShardedRaggedScheduler);
--kernels ...=vec computes the observations with the vec kernels (one pipeline call per tick per shard). A rollout holds B to B + G rows (the drain closes the
open ones), so the update's batch size varies by up to G rows. Minibatches (--ragged-minibatch):
- ceil (default): size ceil(rows / num_minibatches) (minibatch_size_for), every row once per epoch; the last
  minibatch may be smaller (never a single row), and the shapes change with every rollout's row count.
- fixed: num_minibatches minibatches of exactly B_target // num_minibatches rows per epoch, drawn from a fresh
  permutation of all rows; the surplus (at most G + num_minibatches - 1 rows) sits out that epoch (other rows
  each epoch). Constant minibatch shapes, so MPS does not recompile in steady state.
- --ragged-update-rows N (N > 0, or -1 for B_target + slots): every update sees exactly N rows; the rollout's rows are
  followed by masked padding rows (UpdateBatch.real_rows), so the full-batch forwards (privileged-critic values,
  legacy recompute chunks) have one shape on every iteration. Implies fixed minibatches.
Training stops once global_step reaches --total-timesteps; with --anneal-lr the rate is annealed by step
(1 - rows so far / total), which is ppo.py's per-iteration schedule when every rollout has B rows.
"""
from __future__ import annotations

import contextlib
import copy
import json
import os
import random
import threading
import time
from collections import deque
from types import SimpleNamespace

import numpy as np
import torch

from py_rl.cleanrl.cleanrl.param_groups import set_learning_rate


def build_args(ppo_argv):
    """ppo.py's Args from the remaining argv, with ppo.py's own preamble (interface from --init-from, polybots
    engine, legal feature widths)."""
    import tyro

    from py_rl.cleanrl.cleanrl import ppo as P

    args = tyro.cli(P.Args, args=list(ppo_argv))
    args.actor_mode = str(args.actor_mode).strip().lower()
    if args.actor_mode not in ("legal_only", "legal_features"):
        raise SystemExit("--scheduler ragged supports --actor-mode legal_only and legal_features")
    P._polybots_interface_from_init(args)
    from pol_env.Tribes.py.environment_contract import (UNIT_STATUS_ACTION_FEATURES, resolve_polybots_extra,
                                                        resolve_unit_status)
    W = P.TribesGymWrapper
    if resolve_unit_status() and int(args.legal_action_feature_dim) == int(W.ACTION_FEATURE_DIM):
        args.legal_action_feature_dim = int(W.ACTION_FEATURE_DIM) + len(UNIT_STATUS_ACTION_FEATURES)
    if resolve_polybots_extra() and int(args.legal_action_feature_dim) <= int(W.ACTION_FEATURE_DIM) + 4:
        from pol_env.Tribes.py import polybots_extra
        args.legal_action_feature_dim = int(args.legal_action_feature_dim) + len(polybots_extra.legal_names())
    from pol_env.Tribes.py.environment_contract import ANY_SIZE_LEGAL_INT_COLUMNS, resolve_any_size
    if resolve_any_size():
        # POLYVISION_ANY_SIZE=1 (CHANGELOG 184): the env appends the three integer legal columns; spatial_resnet_any only
        from py_rl.cleanrl.cleanrl.spatial_any import parse_any_arch
        if not parse_any_arch(args.network_arch)[0]:
            raise SystemExit("POLYVISION_ANY_SIZE=1 needs --network-arch spatial_resnet_any (the any-size observation "
                             "and integer legal columns)")
        if bool(getattr(args, "norm_obs", False)):
            # the network reads the board mask plane and the true (W, H) from the raw observation, so a per-index
            # normaliser is out (CHANGELOG 184 review); --norm-obs selects the per-channel one over real tiles, which
            # passes those through raw (obs_normalization.ChannelObsNormalizer, netobs)
            print("[ANY] --norm-obs: per-channel statistics over real board tiles (per_channel_masked_v1); the mask "
                  "plane, board-size and seat scalars stay raw", flush=True)
        if not any(a == "--legal-action-feature-dim" or a.startswith("--legal-action-feature-dim=") for a in ppo_argv):
            args.legal_action_feature_dim = int(args.legal_action_feature_dim) + len(ANY_SIZE_LEGAL_INT_COLUMNS)
            from pol_env.Tribes.py.environment_contract import RELATIVE_FEATURE_DIM, resolve_relative_features
            if resolve_relative_features():  # POLYVISION_RELATIVE_FEATURES (map_scaling): before the int columns
                args.legal_action_feature_dim = int(args.legal_action_feature_dim) + RELATIVE_FEATURE_DIM
        from pol_env.Tribes.py.environment_contract import resolve_n_players
        if resolve_n_players():
            # POLYVISION_N_PLAYERS=1 (CHANGELOG 186): games of more than two seats want the per-seat value head
            from pol_env.Tribes.py import n_players as NP
            from py_rl.cleanrl.cleanrl.init_from import NSEAT_VALUE_ARCH_SUFFIX
            if max(n for n, _ in NP.seat_mix()) > 2 and NSEAT_VALUE_ARCH_SUFFIX not in str(args.network_arch):
                print(f"[N_PLAYERS] WARNING: games of more than two seats without {NSEAT_VALUE_ARCH_SUFFIX}: the "
                      "2-seat critic estimates their value")
    from py_rl.cleanrl.cleanrl.strategy_z import check_trainer_args as _stratz_check
    _stratz_check(args.network_arch, bool(getattr(args, "norm_obs", False)))  # strategy z: off unless POLYVISION_STRATZ=1
    any_legal_ceiling(args, ppo_argv)  # spatial_resnet_any only (CHANGELOG 183); nothing changes otherwise
    os.environ["POLYVISION_MAX_LEGAL_ACTIONS"] = str(int(getattr(args, "env_max_legal_actions", None)
                                                         or args.max_legal_actions))
    P._configure_polybots_engine(args)
    from py_rl.cleanrl.cleanrl.anchor_kl import anchor_path
    for flag, what in (("overlap_rollout", "--overlap-rollout"), ("teacher", "--teacher"),
                       ("norm_returns", "--norm-returns"), ("capture_video", "--capture-video")):
        if flag == "teacher" and anchor_path(getattr(args, flag, None)) is not None:
            continue  # --teacher checkpoint:PATH: the learner-side KL anchor is supported (CHANGELOG 160)
        if getattr(args, flag, None):
            raise SystemExit(f"{what} is not supported with --scheduler ragged (M3)")
    args.update_precision = str(args.update_precision).strip().lower()
    args.old_logprob_recompute_mode = str(args.old_logprob_recompute_mode).strip().lower()
    if float(args.opponent_tribe_aux_coef) > 0.0 or "tribe_guess" in str(args.network_arch).split("+")[1:]:
        # --opponent-tribe-aux-coef (CHANGELOG 182): ppo.py's checks and "+tribe_guess" arch suffix; the loss itself
        # is run_ppo_update's. Off (0, the default): nothing here runs.
        P._configure_privileged_obs_and_tribe_guess(args, True)
    if bool(getattr(args, "opponent_tribe_aux_all_slots", False)) and not float(args.opponent_tribe_aux_coef) > 0.0:
        raise SystemExit("--opponent-tribe-aux-all-slots needs --opponent-tribe-aux-coef > 0")
    if float(getattr(args, "seat_placement_coef", 0.0) or 0.0) > 0.0:  # nplayers: the seat heads' placement loss
        from py_rl.cleanrl.cleanrl.seat_placement import check_args as _seat_check
        _seat_check(args, args.network_arch)
    return args


def _ancestor_playable(path: str, env) -> bool:
    """Whether --init-from can be a league opponent (CHANGELOG 191): always without POLYVISION_ANY_SIZE; under it only
    an any-size checkpoint (an 11x11 warm start such as econ11 would be rejected by every slot)."""
    from pol_env.Tribes.py.environment_contract import any_size_of_version, read_checkpoint_metadata, resolve_any_size

    if not resolve_any_size(env):
        return True
    try:
        return bool(any_size_of_version(read_checkpoint_metadata(path).get("phase1_environment_version")))
    except Exception:  # unreadable sidecar: leave it to the league (it rejects what it cannot load)
        return True


def any_legal_ceiling(args, ppo_argv=()) -> None:
    """--network-arch spatial_resnet_any (CHANGELOG 183, DESIGN "no 512 cap"): --max-legal-actions becomes a safety
    ceiling (default ANY_LEGAL_CEILING_DEFAULT = 16384 when not given) for the learner's ragged store, scheduler and
    update densification, which trims every width to the batch's own maximum (--trim-legal-padding forced on). The env
    keeps building each position's arrays at min(ceiling, 512), the vec kernels' width
    (args.env_max_legal_actions -> POLYVISION_MAX_LEGAL_ACTIONS), and widens a position above it up to the ceiling
    (polybots_env.LEGAL_CEILING_ENV_VAR); one above the ceiling raises. Other architectures: untouched."""
    from py_rl.cleanrl.cleanrl.spatial_any import (ANY_LEGAL_CEILING_DEFAULT, ENV_LEGAL_BASE_WIDTH, parse_any_arch)

    if not parse_any_arch(args.network_arch)[0]:
        return
    from pol_env.Tribes.py.polybots_env import LEGAL_CEILING_ENV_VAR

    given = any(a == "--max-legal-actions" or a.startswith("--max-legal-actions=") for a in ppo_argv)
    ceiling = int(args.max_legal_actions) if given else ANY_LEGAL_CEILING_DEFAULT
    args.max_legal_actions = ceiling
    args.env_max_legal_actions = min(ceiling, ENV_LEGAL_BASE_WIDTH)
    args.trim_legal_padding = True
    os.environ[LEGAL_CEILING_ENV_VAR] = str(ceiling)
    print(f"[ANY] {args.network_arch}: legal-action safety ceiling {ceiling} (env arrays {args.env_max_legal_actions} "
          f"wide, wider positions widened; batches trimmed to their own maximum)", flush=True)


LEAGUE_LATEST_NAME = "latest.cleanrl_model"  # combat_selfplay.LATEST_NAME; never matches model_checkpoint_*


def league_mix_setup(args, opts, run_dir, environ=None):
    """POLYVISION_COMBAT_LEAGUE_MIX (AlphaStar main-agent league, CHANGELOG 161; winter CHANGELOG 130). Before the
    shards are built (spawned shard processes inherit the environment): the mix's own history and its 'latest'
    weights live in the run folder, so POLYVISION_COMBAT_LEAGUE_SELF_DIR defaults to it, and
    POLYVISION_COMBAT_LEAGUE_ANCESTOR to --init-from. Returns (mix shares or None, the folder latest.cleanrl_model
    is written to every --league-latest-every rollouts, or None). Without a mix nothing is changed (and
    --league-latest-every is refused)."""
    from pol_env.Tribes.py.combat_selfplay import LEAGUE_ANCESTOR_ENV_VAR, LEAGUE_MIX_ENV_VAR, parse_league_mix

    env = os.environ if environ is None else environ
    every = int(opts.get("league_latest_every", 0) or 0)
    try:
        mix = parse_league_mix(env.get(LEAGUE_MIX_ENV_VAR))
    except ValueError as e:
        raise SystemExit(str(e))
    if mix is None:
        if every > 0:
            raise SystemExit(f"--league-latest-every needs the league mix ({LEAGUE_MIX_ENV_VAR}=SELF,PFSP,VERIFY)")
        return None, None
    if str(env.get("POLYVISION_COMBAT_LEAGUE", "0")).strip() not in ("1", "true"):
        raise SystemExit(f"{LEAGUE_MIX_ENV_VAR} needs the combat league (POLYVISION_COMBAT_LEAGUE=1)")
    if not str(env.get("POLYVISION_COMBAT_LEAGUE_SELF_DIR", "") or "").strip():
        env["POLYVISION_COMBAT_LEAGUE_SELF_DIR"] = os.path.abspath(run_dir)
    self_dir = os.path.abspath(env["POLYVISION_COMBAT_LEAGUE_SELF_DIR"])
    if not str(env.get(LEAGUE_ANCESTOR_ENV_VAR, "") or "").strip():
        if args.init_from and _ancestor_playable(args.init_from, env):
            env[LEAGUE_ANCESTOR_ENV_VAR] = os.path.abspath(args.init_from)
        elif args.init_from:
            print(f"[LEAGUE] --init-from {args.init_from} is not an any-size checkpoint: not the league's ancestor "
                  "under POLYVISION_ANY_SIZE=1 (an any-size league holds any-size checkpoints only)", flush=True)
        else:
            print(f"[LEAGUE] warning: {LEAGUE_ANCESTOR_ENV_VAR} is not set (and no --init-from, e.g. on --resume): "
                  "the verification branch has only this run's own checkpoints", flush=True)
    s, p, v = mix
    print(f"[LEAGUE] {LEAGUE_MIX_ENV_VAR}={s:g},{p:g},{v:g}: own history in {self_dir} (+ ancestor "
          f"{env.get(LEAGUE_ANCESTOR_ENV_VAR) or 'none'}); "
          + (f"latest weights written every {every} rollout(s)" if every > 0 else
             "no --league-latest-every: the self-play branch falls back to the newest own checkpoint"), flush=True)
    return mix, (self_dir if every > 0 else None)


def write_latest_weights(run_dir, state_dict, meta, name=LEAGUE_LATEST_NAME):
    """--league-latest-every: the weights as <run_dir>/latest.cleanrl_model plus its sidecar, for the league's
    self-play branch. The sidecar goes first and each file is written to a temporary name and moved into place with
    os.replace, so a shard never reads a half-written file. Returns the weights' path."""
    path = os.path.join(run_dir, name)
    sidecar = path + ".action_interface.json"
    tmp = f"{sidecar}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, sort_keys=True, default=str)
    os.replace(tmp, sidecar)
    tmp = f"{path}.tmp{os.getpid()}"
    torch.save({k: v.detach().to("cpu") for k, v in state_dict.items()}, tmp)
    os.replace(tmp, path)
    return path


def remove_latest_weights(run_dir, name=LEAGUE_LATEST_NAME):
    """End of training: delete what write_latest_weights wrote (weights first, then the sidecar), so tools that pick
    the newest runs/**/*.cleanrl_model find the final checkpoint. Never raises."""
    path = os.path.join(run_dir, name)
    for p in (path, path + ".action_interface.json"):
        try:
            os.remove(p)
        except OSError:
            pass


def league_role_setup(args, opts, league_mix, environ=None):
    """POLYVISION_LEAGUE_ROLE (DESIGN 5, CHANGELOG 190): the learner's role, or None (nothing changes). Checks the
    role's requirements before any shard is built: main needs the league mix and --league-latest-every (its
    main/latest is the main exploiter's target); exploiters need outcome-only rewards (league_roles.
    OUTCOME_ONLY_REWARD_ENV, unless POLYVISION_LEAGUE_ALLOW_SHAPING=1), no --teacher and no decoupled acting
    (--rollout-queue / --actor-param-refresh-*: a reset must reach the acting copy at once)."""
    from py_rl.cleanrl.cleanrl import league_roles as LR
    from py_rl.cleanrl.cleanrl.anchor_kl import anchor_path

    env = os.environ if environ is None else environ
    try:
        cfg = LR.RoleConfig.from_env(env)
    except ValueError as e:
        raise SystemExit(str(e))
    if cfg is None:
        if any(k in opts for k in ("lr_cycle_decay",)):
            raise SystemExit("--lr-cycle-decay needs an exploiter role (POLYVISION_LEAGUE_ROLE)")
        return None
    if str(env.get("POLYVISION_COMBAT_LEAGUE", "0")).strip() not in ("1", "true"):
        raise SystemExit(f"{LR.ROLE_ENV_VAR}={cfg.role} needs the combat league (POLYVISION_COMBAT_LEAGUE=1)")
    if cfg.role == "main":
        if league_mix is None or not int(opts.get("league_latest_every", 0) or 0):
            raise SystemExit(f"{LR.ROLE_ENV_VAR}=main needs POLYVISION_COMBAT_LEAGUE_MIX and --league-latest-every")
    else:
        if anchor_path(getattr(args, "teacher", None)) is not None:
            raise SystemExit(f"{LR.ROLE_ENV_VAR}={cfg.role}: exploiters train without a teacher (drop --teacher)")
        if int(opts.get("rollout_queue", 1) or 1) > 1 or int(opts.get("refresh_updates", 1) or 1) > 1 \
                or float(opts.get("refresh_seconds", 0.0) or 0.0) > 0:
            raise SystemExit(f"{LR.ROLE_ENV_VAR}={cfg.role}: decoupled acting is not supported (a reset must reach "
                             "the acting copy at once)")
        if str(env.get("POLYVISION_LEAGUE_ALLOW_SHAPING", "0")).strip() in ("", "0"):
            bad = [f"{k}={env.get(k)!r}" for k, v in LR.OUTCOME_ONLY_REWARD_ENV.items()
                   if str(env.get(k, "")).strip() not in ("0", "0.0")]
            if bad:
                raise SystemExit(f"{LR.ROLE_ENV_VAR}={cfg.role}: exploiters train on win / loss only; set "
                                 + ", ".join(f"{k}=0" for k in LR.OUTCOME_ONLY_REWARD_ENV)
                                 + f" (now {', '.join(bad)}) or POLYVISION_LEAGUE_ALLOW_SHAPING=1")
    if cfg.new_param_lr_per_cycle and not int(opts.get("new_param_lr_updates", 0) or 0):
        raise SystemExit("POLYVISION_LEAGUE_NEW_PARAM_LR_PER_CYCLE needs --new-param-lr-updates (and --init-from)")
    cfg.ensure_dirs()
    print(f"[LEAGUE] role {cfg.role} in {cfg.root}: " + (
        f"publishes a frozen copy every {cfg.publish_every:,} steps and main/latest with the run's latest weights"
        if cfg.role == "main" else
        f"cycle {cfg.cycle_steps:,} steps, publish at >= {cfg.win_threshold:g} after {cfg.min_games} games, reset "
        f"probability {cfg.reset_prob:g}, novelty beta {cfg.novelty_beta:g} (cap {cfg.novelty_cap:g}, k "
        f"{cfg.novelty_k}, gate score >= {cfg.novelty_gate:g})"), flush=True)
    return cfg


class LeagueMixLog:
    """POLYVISION_COMBAT_LEAGUE_MIX: per-rollout and cumulative counts of the finished league games by the branch
    that picked the opponent and by the opponent (combat_league_branch / combat_league_opponent infos), printed as
    one [LEAGUE] line per rollout and logged as league/* scalars (combat_selfplay.LeagueStatsTracker)."""

    def __init__(self):
        from collections import Counter

        from pol_env.Tribes.py.combat_selfplay import LeagueStatsTracker

        self.tracker = LeagueStatsTracker(power=float(os.environ.get("POLYVISION_COMBAT_LEAGUE_PFSP_POWER", "2")))
        self.branches, self.opponents = Counter(), Counter()

    def add(self, final_infos):
        from collections import Counter

        nb, no = Counter(), Counter()
        for _slot, info in final_infos:
            if not isinstance(info, dict) or "combat_league_opponent" not in info:
                continue
            self.tracker.add(info)
            nb[str(info.get("combat_league_branch"))] += 1
            no[str(info["combat_league_opponent"])] += 1
        self.branches.update(nb)
        self.opponents.update(no)
        return nb, no

    @staticmethod
    def fmt(c) -> str:
        return ",".join(f"{k}:{v}" for k, v in sorted(c.items())) or "-"


def interface_meta(args, infos, obs_space, act_space) -> dict:
    """ppo.py's action_interface_meta (same keys, same values) from the slots' reset infos."""
    import gymnasium as gym

    from py_rl.cleanrl.cleanrl.obs_normalization import observation_normalization_for

    meta = {
        "actor_mode": args.actor_mode, "network_arch": args.network_arch, "vector_autoreset_mode": "SameStep",
        "gymnasium_version": gym.__version__, "catalog_version": None, "phase1_opening_version": None,
        "phase1_environment_version": None, "canonicalizer_version": None, "map_width": None, "map_height": None,
        "observation_dim": int(np.prod(obs_space.shape)), "action_space_n": int(act_space.n),
        "action_catalog_fingerprint": None, "global_action_space_n": int(act_space.n),
        "action_offset_table_hash": None, "max_legal_actions": int(args.max_legal_actions),
        "legal_action_feature_dim": int(args.legal_action_feature_dim), "legal_action_feature_version": None,
    }
    if args.norm_obs:
        meta["observation_normalization"] = observation_normalization_for(True)
    # The values exactly as ppo.py reads them: per-env infos batched by gymnasium's VectorEnv._add_info (numbers
    # become numpy scalars, which the sidecar writer stores with default=str), then ppo._extract_vector_field.
    from py_rl.cleanrl.cleanrl.ppo import _extract_vector_field

    venv = gym.vector.VectorEnv.__new__(gym.vector.VectorEnv)
    venv.num_envs = len(infos)
    vinfos: dict = {}
    for i, inf in enumerate(infos):
        vinfos = venv._add_info(vinfos, inf, i)
    for k in ("catalog_version", "phase1_opening_version", "phase1_environment_version", "canonicalizer_version",
              "map_width", "map_height", "observation_dim", "action_space_n", "action_catalog_fingerprint",
              "global_action_space_n", "action_offset_table_hash", "max_legal_actions",
              "legal_action_feature_version"):
        vals = _extract_vector_field(vinfos, k, len(infos), default_value=None)
        meta[k] = next((v for v in vals if v is not None), None)
    if meta.get("global_action_space_n") is not None and int(meta["global_action_space_n"]) != int(act_space.n):
        raise RuntimeError("reported global_action_space_n does not match the action space")
    return meta


# --async-update reference mode: the same lag-1 schedule, the update run inline in the main thread (no learner thread).
ASYNC_SERIAL_ENV = "POLYVISION_RAGGED_ASYNC_SERIAL"
ASYNC_UPDATE_META = {"version": "async_update_v1", "policy_lag_updates": 1}


def global_rng_states():
    """The python, numpy and torch (CPU) global generator states (async_serial checks a collect leaves them alone)."""
    return random.getstate(), np.random.get_state(), torch.get_rng_state()


def check_global_rngs_untouched(before, where: str) -> None:
    """Raise if any global generator moved since `before` (global_rng_states()). Under --async-update the learner
    thread draws its minibatch permutations from np.random while the main thread collects, so the rollout must not
    draw from any global stream (it would interleave nondeterministically with the learner's draws)."""
    py, npst, th = global_rng_states()
    moved = []
    if py != before[0]:
        moved.append("python random")
    b = before[1]
    if not (npst[0] == b[0] and np.array_equal(npst[1], b[1]) and tuple(npst[2:]) == tuple(b[2:])):
        moved.append("numpy")
    if not torch.equal(th, before[2]):
        moved.append("torch")
    if moved:
        raise RuntimeError(f"{where} drew from the global RNG stream(s): {', '.join(moved)}")


def batched_path_report(sched) -> list:
    """Per shard: (batched opponent counters, kernel report or None), read once at the end of a run (no tick in
    flight). Informational: lets a test check that the batched opponent paths and the vec kernels really ran."""
    from pol_env.Tribes.py.batched.shards import _opponent_path_stats

    if hasattr(sched, "shard_stats"):
        return [(x.get("opponent_paths") or {}, x.get("kernels")) for x in sched.shard_stats()]
    return [(_opponent_path_stats(), sched.stats.get("kernels"))]


ROLLOUT_AUTOCAST_MIN_TOL = 0.15


def rollout_forward_options(opts, device) -> dict:
    """TorchRowPolicy keyword options from the opt-in rollout-forward flags (empty by default, so the default policy
    is constructed exactly as before). --rollout-pin-memory only acts on CUDA (pinned host memory needs it)."""
    out = {}
    if opts.get("rollout_pin_memory") and torch.device(device).type == "cuda":
        out["pin_memory"] = True
    if opts.get("rollout_autocast"):
        out["autocast"] = str(opts["rollout_autocast"])
    return out


def update_rows_for(B_target: int, slots: int) -> int:
    """The largest rollout the drain can give (B_target - 1 closed rows, then at most one more row per slot), so
    --ragged-update-rows -1 pads every update to this constant."""
    return int(B_target) + int(slots)


def teacher_coef_at_step(step: int, total_timesteps: int, coef: float, decay_frac: float,
                         floor: float = 0.0) -> float:
    """--teacher checkpoint:PATH coefficient for the update of the rollout collected after `step` rows: linear from
    `coef` to 0 at `decay_frac` of --total-timesteps (teacher_kickstart.teacher_coef_at by step, as --anneal-lr is).
    `floor` (--teacher-floor, CHANGELOG 227; 0 = unchanged): the coefficient never decays below min(floor, coef)."""
    if coef <= 0:
        return 0.0
    if decay_frac <= 0:
        return float(coef)
    progress = float(step) / max(1, int(total_timesteps))
    value = float(coef) * max(0.0, 1.0 - progress / float(decay_frac))
    if floor > 0.0:
        value = max(value, min(float(floor), float(coef)))
    return value


def minibatch_size_for(B: int, num_minibatches: int) -> int:
    """Minibatch size for a ragged rollout of B rows: ceil(B / num_minibatches), raised until the last (partial)
    minibatch is not a single row (advantage normalisation over one row is NaN)."""
    mb = max(2, -(-int(B) // max(1, int(num_minibatches))))
    while int(B) % mb == 1 and mb < int(B):
        mb += 1
    return min(mb, int(B))


def csr_legal_host(store, order, cap: int, features: bool, pad_rows: int = 0, own: bool = False) -> dict:
    """The host half of CSRLegalOnDevice: each batch row's start / count into the store's CSR legal arrays, the gid
    array and the features (None without them), padded as CSRLegalOnDevice documents. own=True copies the store's
    arrays (start and counts are fresh arrays either way). Raises if a row has more legal actions than cap."""
    order = np.asarray(order, dtype=np.int64)
    start = store.legal_offsets[order]
    counts = (store.legal_offsets[order + 1] - start).astype(np.int64)
    gid_np = store.legal_gid[: store.r]
    feats_np = store.legal_feats[: store.r] if (features and store.legal_feats is not None) else None
    if own:  # a host copy on every device: the upload is not relied on to finish reading before the next collect
        gid_np = gid_np.copy()
        feats_np = feats_np.copy() if feats_np is not None else None
    if pad_rows:
        # padding rows: one legal entry (gid END_TURN = 0, zero features) after the rollout's entries, selected
        # slot 0, so every invariant holds for them; their outputs are never used (UpdateBatch.real_rows)
        start = np.concatenate([start, np.full(int(pad_rows), store.r, dtype=start.dtype)])
        counts = np.concatenate([counts, np.ones(int(pad_rows), dtype=np.int64)])
        gid_np = np.concatenate([gid_np, np.zeros(1, dtype=gid_np.dtype)])
        if feats_np is not None:
            feats_np = np.concatenate([feats_np, np.zeros((1, feats_np.shape[1]), dtype=feats_np.dtype)])
    if counts.size and int(counts.max()) > int(cap):
        row = int(np.argmax(counts))
        raise ValueError(f"a row has {int(counts.max())} legal actions > cap {int(cap)} (batch row {row}, store row "
                         f"{int(order[row]) if row < order.shape[0] else 'padding'})")
    return {"start": start, "counts": counts, "gid": gid_np, "feats": feats_np, "cap": int(cap)}


def csr_legal_host_nbytes(host: dict) -> int:
    """CSRLegalOnDevice.nbytes() of the object from_host(host) builds, without building it."""
    return int(np.asarray(host["gid"]).size * 8 + (np.asarray(host["feats"]).size * 4 if host["feats"] is not None
                                                     else 0))


class CSRLegalOnDevice:
    """UpdateBatch.legal_csr for a RolloutStore: the rollout's CSR legal rows (gid, features) uploaded once in
    compact form; `padded(rows, k)` densifies batch rows `rows` (positions in `order`) on the device to exactly
    what RolloutStore.legal_padded / pad_csr give (ids int64, valid bool, features float32, zero past each row's
    count).

    own=True detaches it from the store: the store's legal arrays are reused by the next collect (RolloutStore.clear),
    and without a copy the numpy gid view (slot_gid) and, on the CPU, the tensors themselves share their memory. The
    serial loop finishes the update before the next collect; --async-update does not, so it passes own=True."""

    def __init__(self, store, order, device, cap: int, features: bool, pad_rows: int = 0, own: bool = False,
                 host: dict = None):
        if host is None:
            host = csr_legal_host(store, order, cap, features, pad_rows=pad_rows, own=own)
        self.counts = host["counts"]
        self.cap = int(host["cap"])
        self._gid_np = host["gid"]
        self._start_np = host["start"]
        self.device = device
        self._start = torch.as_tensor(host["start"], device=device)
        self._cnt = torch.as_tensor(self.counts, device=device)
        self._gid = torch.as_tensor(np.ascontiguousarray(self._gid_np), device=device).long()
        self._feats = None
        if host["feats"] is not None:
            self._feats = torch.as_tensor(np.ascontiguousarray(host["feats"]), device=device)

    @classmethod
    def from_host(cls, host: dict, device):
        """The device half of the constructor, from csr_legal_host()'s arrays (--learner-uploads: the learner thread
        uploads them; nothing here reads the store)."""
        return cls(None, None, device, int(host["cap"]), False, host=host)

    def nbytes(self) -> int:
        return int(self._gid.numel() * 8 + (self._feats.numel() * 4 if self._feats is not None else 0))

    def slot_gid(self, slots):
        """The gid at each row's `slots[i]` (caller checks slot < count)."""
        return self._gid_np[self._start_np + np.asarray(slots, dtype=np.int64)]

    def padded(self, rows, k: int):
        r = torch.as_tensor(np.asarray(rows, dtype=np.int64), device=self.device)
        start, cnt = self._start[r], self._cnt[r]
        col = torch.arange(int(k), device=self.device)
        valid = col.unsqueeze(0) < cnt.unsqueeze(1)
        src = torch.where(valid, start.unsqueeze(1) + col.unsqueeze(0), torch.zeros_like(start).unsqueeze(1))
        if self._gid.numel() == 0:
            return torch.zeros_like(src), valid, None
        ids = torch.where(valid, self._gid[src], torch.zeros((), dtype=torch.long, device=self.device))
        feats = None
        if self._feats is not None:
            feats = torch.where(valid.unsqueeze(-1), self._feats[src],
                                torch.zeros((), dtype=self._feats.dtype, device=self.device))
        return ids, valid, feats


def fixed_minibatches(B: int, mb: int, num_minibatches: int):
    """minibatch_indices for --ragged-minibatch fixed: each epoch, num_minibatches disjoint minibatches of mb rows
    from np.random.permutation(B) (the global numpy stream, as ppo.py's shuffle)."""
    mb = int(mb)
    n = int(num_minibatches)
    if mb * n > int(B):
        raise ValueError(f"fixed minibatches: {n} x {mb} > {B} rows")

    def fn(_epoch):
        perm = np.random.permutation(int(B))
        return [perm[i * mb:(i + 1) * mb] for i in range(n)]
    return fn


def shard_spec(args, opts) -> dict:
    """The shard settings (scheduler.build_ragged_machine) from the trainer's options."""
    return {"champion_batch": opts.get("champion_batch", "exact"), "snapshot_batch": opts.get("snapshot_batch", "batch1"),
            "snapshot_pool": bool(opts.get("snapshot_pool")), "engine_workers": int(opts.get("engine_workers", 1)),
            "kernels": opts.get("kernels"), "observe_min": float(opts.get("observe_min", 0.0) or 0.0),
            "privileged": bool(args.privileged_critic)}


def build_shard(args, opts):
    from pol_env.Tribes.py.batched.scheduler import build_ragged_machine, shard_board_sizes

    spec = shard_spec(args, opts)
    n_sizes = _any_size_mix_size_count()
    if n_sizes > 1:  # one in-process shard holds one engine Batch, so one board size
        raise SystemExit(f"POLYVISION_POLYBOTS_SIZES has {n_sizes} board sizes: use --shards >= that many (each shard "
                         "owns one size)")
    size = shard_board_sizes(1)[0]
    if size is not None:
        spec["board_size"] = int(size)
    return build_ragged_machine(int(opts["slots"]), 0, spec)


def _any_size_mix_size_count() -> int:
    """Board sizes in the POLYVISION_POLYBOTS_SIZES mix under POLYVISION_ANY_SIZE=1 (CHANGELOG 184); 0 when off."""
    from pol_env.Tribes.py.environment_contract import resolve_any_size

    if not resolve_any_size():
        return 0
    from pol_env.Tribes.py import any_size as AS
    return len(AS.size_mix())


def build_scheduler(args, opts, legal_trim: int, curriculum_restore_dir=None):
    """(scheduler, encoder or None): RaggedScheduler over one in-process shard, or ShardedRaggedScheduler over
    --shards processes. curriculum_restore_dir (the run folder on --resume): the size curriculum's saved state."""
    from pol_env.Tribes.py.batched.scheduler import RaggedScheduler, ShardedRaggedScheduler
    from pol_env.Tribes.py.size_curriculum import build_scheduler_with_curriculum

    sched = build_scheduler_with_curriculum(args, opts, legal_trim, shard_spec(args, opts),  # sizecurr; None: off
                                            restore_dir=curriculum_restore_dir)
    if sched is not None:
        return sched, None
    S = int(opts.get("shards", 1) or 1)
    K = int(opts.get("pipeline", 1) or 1)
    if K > 1:  # --ragged-pipeline K: K lanes per shard process (also with --shards 1)
        from pol_env.Tribes.py.batched.scheduler import PipelinedShardedRaggedScheduler
        sched = PipelinedShardedRaggedScheduler(int(opts["slots"]), S, K, shard_spec(args, opts),
                                                legal_trim=legal_trim, max_legal=int(args.max_legal_actions),
                                                priv=bool(args.privileged_critic),
                                                min_lanes=int(opts.get("pipeline_min_lanes", 1) or 1))
        return sched, None
    if S > 1:
        sched = ShardedRaggedScheduler(int(opts["slots"]), S, shard_spec(args, opts), legal_trim=legal_trim,
                                       max_legal=int(args.max_legal_actions), priv=bool(args.privileged_critic))
        return sched, None
    machine, encoder = build_shard(args, opts)
    sched = RaggedScheduler(machine, legal_trim=legal_trim, max_legal=int(args.max_legal_actions),
                            priv=bool(args.privileged_critic), observe_min=float(opts.get("observe_min", 0.0) or 0.0))
    return sched, encoder


def ragged_update_inputs(batch, device, args, legal_trim: int, dense_legal: bool = False, pad_rows: int = 0,
                         own: bool = False):
    """(R, boot, gae_fn, forward_groups, B, width, legal_csr, real_rows) for run_ppo_update from a RaggedBatch: rows
    in segment order (one time-ordered segment per slot) as [B, 1] buffers. Legal rows stay CSR (legal_csr, R holds
    no legal tensors); `width` is the rollout's widest trimmed width (logged only). dense_legal=True (tests and
    diagnostics) also puts the rows densified at `width` into R and returns legal_csr=None (the pre-fix path).

    pad_rows=P > rows: the buffers hold P rows, the rollout's `real_rows` first, then padding rows (zero
    observations, one legal entry, slot 0, reward 0, value 0, their own forward group -1 so the grouped recompute
    skips them); gae_fn gives them zero advantages and returns. B is then P (pass real_rows to UpdateBatch).

    own=True: nothing returned shares memory with the batch's RolloutStore (--async-update: the next collect reuses
    the store while the learner still reads these inputs). Every other input is a fresh array already.

    It is ragged_update_host (numpy, reads the store) followed by ragged_update_device (uploads, reads only the host
    step's arrays); --learner-uploads runs the second half on the learner thread."""
    h = ragged_update_host(batch, args, legal_trim, dense_legal=dense_legal, pad_rows=pad_rows, own=own)
    R, boot, gae_fn, legal_csr = ragged_update_device(h, device, args)
    return R, boot, gae_fn, (h["groups"], h["widths"]), h["B"], h["width"], legal_csr, h["n"]


def ragged_update_host(batch, args, legal_trim: int, dense_legal: bool = False, pad_rows: int = 0,
                       own: bool = False, own_boot: bool = False) -> dict:
    """The host half of ragged_update_inputs: every array it uploads, gathered in segment order and padded, as a dict
    (no torch, no device). own=True as there (the CSR legal arrays are copied). own_boot=True also copies the
    batch's bootstrap arrays (--learner-uploads: they are uploaded on the learner thread, after this returns)."""
    st = batch.store
    pbx = getattr(args, "critic_actor_pbx_ranges", None) or []  # CHANGELOG 173: critic input gets the actor's pbx block
    if pbx:
        from py_rl.cleanrl.cleanrl.privileged_critic import merge_actor_pbx
    else:
        merge_actor_pbx = lambda priv, _obs, _r: priv  # noqa: E731
    order, seg_off, seg_slots = st.segment_order()
    n = int(order.shape[0])
    P = int(pad_rows) if pad_rows and int(pad_rows) > n else n
    if pad_rows and int(pad_rows) < n:
        raise RuntimeError(f"ragged rollout of {n} rows > --ragged-update-rows {int(pad_rows)}")
    if dense_legal and P != n:
        raise ValueError("dense_legal does not pad")
    pad = P - n
    B = P
    cap = int(args.max_legal_actions)
    width = st.width(order, legal_trim, cap) if legal_trim else cap

    def col(a, fill=0):
        a = np.ascontiguousarray(a)
        if not pad:
            return a
        return np.concatenate([a, np.full((pad,) + a.shape[1:], fill, dtype=a.dtype)])

    h = {
        "n": n, "B": B, "pad": pad, "width": width, "dense_legal": bool(dense_legal),
        "obs": col(st.obs[order]),
        "actions": col(st.col("action")[order].astype(np.float32)),
        "logprobs": col(st.col("logprob")[order]),
        "rewards": col(st.col("reward")[order]),
        "dones": col(st.col("done")[order].astype(np.float32)),
        "values": col(st.col("value")[order]),
        "priv_obs": col(merge_actor_pbx(st.priv_obs[order], st.obs[order], pbx)) if st.priv else None,
        "selected_slots": col(st.col("selected_slot")[order].astype(np.int64)),
        "legal": None, "legal_csr": None,
    }
    if dense_legal:
        h["legal"] = st.legal_padded(order, width)
    else:
        h["legal_csr"] = csr_legal_host(st, order, cap, features=args.actor_mode == "legal_features", pad_rows=pad,
                                        own=own)
    cp = (lambda x: None if x is None else np.array(x, copy=True)) if own_boot else (lambda x: x)  # noqa: E731
    h["boot_obs"], h["boot_done"], h["boot_priv"] = cp(batch.boot_obs), cp(batch.boot_done), cp(batch.boot_priv)
    if pbx and h["boot_priv"] is not None:  # a new array: never writes into the batch's own bootstrap arrays
        h["boot_priv"] = merge_actor_pbx(h["boot_priv"], h["boot_obs"], pbx)
    h["ended"] = st.col("ended_turn")[order].copy()  # action == END_TURN_GLOBAL_ID, set by RolloutStore.append
    h["seg_off"], h["seg_slots"] = seg_off, seg_slots
    sz = getattr(args, "stratz_runtime", None)
    if sz is not None:  # strategy z (stratz_v1): each row's game target after its observation, and the bootstrap's
        h["obs"] = sz.augment_update(h["obs"], st.col("slot")[order], st.col("episode")[order], n)
        h["boot_obs"] = sz.augment_boot(h["boot_obs"], h["boot_done"])
    h["seat_place"] = None
    if float(getattr(args, "seat_placement_coef", 0.0) or 0.0) > 0.0:
        # nplayers (seat_placement.py): each row's game places from the final infos; padding rows unlabelled (NaN)
        from py_rl.cleanrl.cleanrl.seat_placement import row_place_targets
        places, _ = row_place_targets(st.col("slot")[order], st.col("done_next")[order], seg_off, seg_slots,
                                      getattr(batch, "final_infos", None) or [])
        h["seat_place"] = col(places, np.nan)
    h["groups"] = col(st.col("forward_group_id")[order].astype(np.int64), -1)
    h["widths"] = col(np.minimum(st.col("group_width")[order].astype(np.int64), width), legal_trim or cap)
    return h


def ragged_update_device(h: dict, device, args):
    """The device half of ragged_update_inputs: (R, boot, gae_fn, legal_csr) from ragged_update_host's dict, with
    the same tensors uploaded in the same order as before the split."""
    from py_rl.cleanrl.cleanrl.gae import compute_gae_ragged

    n, B, pad, width = h["n"], h["B"], h["pad"], h["width"]
    t = lambda a, dt=None: torch.as_tensor(np.ascontiguousarray(a), dtype=dt).to(device)  # noqa: E731
    R = {
        "obs": t(h["obs"]).view(B, 1, -1),
        "actions": t(h["actions"]).view(B, 1),
        "logprobs": t(h["logprobs"]).view(B, 1),
        "rewards": t(h["rewards"]).view(B, 1),
        "dones": t(h["dones"]).view(B, 1),
        "values": t(h["values"]).view(B, 1),
        "priv_obs": t(h["priv_obs"]).view(B, 1, -1) if h["priv_obs"] is not None else None,
        "selected_slots": t(h["selected_slots"]).view(B, 1),
        "seat_place": t(h["seat_place"]) if h.get("seat_place") is not None else None,
        "teacher_slots": None,
        "legal_global_ids": None, "legal_action_valid_mask": None, "legal_action_features": None,
        "action_masks": None,
        "legal_width": [width],
    }
    legal_csr = None
    if h["dense_legal"]:
        ids, valid, feats = h["legal"]
        R["legal_global_ids"] = t(ids).view(B, 1, width)
        R["legal_action_valid_mask"] = t(valid).view(B, 1, width)
        if args.actor_mode == "legal_features":
            R["legal_action_features"] = t(feats).view(B, 1, width, -1)
    else:
        legal_csr = CSRLegalOnDevice.from_host(h["legal_csr"], device)
    boot = {"next_obs": t(h["boot_obs"]), "next_done": t(h["boot_done"].astype(np.float32)),
            "next_priv_obs": t(h["boot_priv"]) if h["boot_priv"] is not None else None}
    ended, seg_off = h["ended"], h["seg_off"]
    seg_slots_t = torch.as_tensor(h["seg_slots"], dtype=torch.long, device=device)

    def gae_fn(rewards, values, dones, actions, next_value, next_done):
        bv = next_value.reshape(-1)[seg_slots_t]
        bd = next_done.reshape(-1)[seg_slots_t]
        e = torch.as_tensor(ended, device=rewards.device) if args.gamma_per_turn else None
        r, v, d = rewards.reshape(-1), values.reshape(-1), dones.reshape(-1)
        if pad:
            r, v, d = r[:n], v[:n], d[:n]
        adv, ret = compute_gae_ragged(r, v, d, e, args.gamma, args.gae_lambda, seg_off, bv, bd)
        if pad:
            z = torch.zeros(pad, dtype=adv.dtype, device=adv.device)
            adv, ret = torch.cat([adv, z]), torch.cat([ret, z])
        return adv.view(B, 1), ret.view(B, 1)

    return R, boot, gae_fn, legal_csr


def ragged_vtrace_fn(batch, device, args, cfg: dict, n: int, B: int):
    """UpdateBatch.vtrace_fn for a RaggedBatch laid out as ragged_update_inputs lays it out (n real rows in segment
    order, then B - n padding rows): gae.compute_vtrace_ragged over the same per-slot segments, bootstraps and
    gamma-per-turn discounts as gae_fn, with cfg's rho_bar / c_bar. Padding rows get zero advantages and returns.
    Everything it keeps is a copy, so it survives the next collect reusing the store (as gae_fn)."""
    return ragged_vtrace_device(ragged_vtrace_host(batch, n), device, args, cfg, n, B)


def ragged_vtrace_host(batch, n: int) -> dict:
    """The host half of ragged_vtrace_fn (copies of the segment layout and the end-of-turn column)."""
    st = batch.store
    order, seg_off, seg_slots = st.segment_order()
    if int(order.shape[0]) != int(n):
        raise RuntimeError(f"vtrace: {int(order.shape[0])} rows, expected {n}")
    return {"ended": st.col("ended_turn")[order].copy(), "seg_off": np.asarray(seg_off).copy(),
            "seg_slots": np.asarray(seg_slots).copy()}


def ragged_vtrace_device(vh: dict, device, args, cfg: dict, n: int, B: int):
    """The device half of ragged_vtrace_fn (uploads the segment slots; the closure)."""
    from py_rl.cleanrl.cleanrl.gae import compute_vtrace_ragged

    ended, seg_off = vh["ended"], vh["seg_off"]
    seg_slots_t = torch.as_tensor(vh["seg_slots"], dtype=torch.long, device=device)
    pad = int(B) - int(n)
    rho_bar, c_bar = float(cfg.get("rho_bar", 1.0)), float(cfg.get("c_bar", 1.0))

    def vtrace_fn(rewards, values, dones, actions, next_value, next_done, log_rhos):
        bv = next_value.reshape(-1)[seg_slots_t]
        bd = next_done.reshape(-1)[seg_slots_t]
        e = torch.as_tensor(ended, device=rewards.device) if args.gamma_per_turn else None
        r, v, d, lr = (x.reshape(-1)[:n] for x in (rewards, values, dones, log_rhos))
        adv, vs, stats = compute_vtrace_ragged(r, v, d, e, args.gamma, args.gae_lambda, seg_off, bv, bd, lr,
                                               rho_bar=rho_bar, c_bar=c_bar)
        if pad:
            z = torch.zeros(pad, dtype=adv.dtype, device=adv.device)
            adv, vs = torch.cat([adv, z]), torch.cat([vs, z])
        return adv.view(B, 1), vs.view(B, 1), [(f"vtrace/{k}", float(val)) for k, val in stats.items()]
    return vtrace_fn


class DeferredUpdateBatch:
    """--learner-uploads: an UpdateBatch whose device inputs are not built yet. The main thread fills it from
    ragged_update_host (and ragged_vtrace_host) and sets behaviour_net as on an UpdateBatch; the learner job calls
    build() at its start, which uploads everything (ragged_update_device / ragged_vtrace_device) and returns the
    UpdateBatch the main thread would have built. build() drops the host arrays, so they are freed once uploaded."""

    def __init__(self, host: dict, args, it: int, rollout_step: int, behaviour_net, minibatch_indices=None,
                 vtrace_host: dict = None, vtrace_cfg: dict = None, teacher_coef_now: float = 0.0):
        self.host, self.args, self.it, self.rollout_step = host, args, it, rollout_step
        self.teacher_coef_now = float(teacher_coef_now)
        self.behaviour_net = behaviour_net
        self.minibatch_indices = minibatch_indices
        self.vtrace_host, self.vtrace_cfg = vtrace_host, vtrace_cfg

    def build(self, device):
        from py_rl.cleanrl.cleanrl.ppo_update import UpdateBatch

        h, args = self.host, self.args
        if h is None:
            raise RuntimeError("DeferredUpdateBatch.build() called twice")
        R, boot, gae_fn, legal_csr = ragged_update_device(h, device, args)
        B, n = h["B"], h["n"]
        ub = UpdateBatch(R=R, boot=boot, it=self.it, rollout_step=self.rollout_step,
                         teacher_coef_now=self.teacher_coef_now,
                         behaviour_net=self.behaviour_net, gae_fn=gae_fn, forward_groups=(h["groups"], h["widths"]),
                         legal_csr=legal_csr, minibatch_indices=self.minibatch_indices,
                         real_rows=n if B != n else None)
        if self.vtrace_cfg is not None:
            ub.vtrace_fn = ragged_vtrace_device(self.vtrace_host, device, args, self.vtrace_cfg, n, B)
            ub.vtrace_ratio_target = self.vtrace_cfg["ratio"] == "target"
        self.host = self.vtrace_host = None
        return ub


def main(ppo_argv, opts):
    from torch.utils.tensorboard import SummaryWriter

    from pol_env.Tribes.py.batched.rng import CounterRng
    from py_rl.cleanrl.cleanrl import resume as resume_lib
    from py_rl.cleanrl.cleanrl.agent_factory import make_agent
    from py_rl.cleanrl.cleanrl.async_schedule import (PARAM_DIGEST_ENV, ActingNets, KeptVersions, acting_version,
                                                      decoupled_meta, params_digest, snapshot_due, wait_through)
    from py_rl.cleanrl.cleanrl.batched_sampler import GumbelSampler, TorchRowPolicy
    from py_rl.cleanrl.cleanrl.init_from import apply_init_from, format_report, load_checkpoint
    from py_rl.cleanrl.cleanrl.obs_normalization import CHANNEL_OBS_NORMALIZATION_VERSION, observation_normalization_for
    from py_rl.cleanrl.cleanrl.privileged_critic import privileged_critic_path
    from py_rl.cleanrl.cleanrl.ppo_update import RECOMPUTE_MODES, UpdateBatch, UpdateState, run_ppo_update
    from py_rl.cleanrl.cleanrl import training_records

    args = build_args(ppo_argv)
    from pol_env.Tribes.py.batched.vector_env import check_args
    check_args(args)
    G = int(opts["slots"])
    B_target = int(opts.get("rows_per_rollout") or (args.num_envs * args.num_steps))
    opts = dict(opts, rows_per_rollout=B_target)  # the bundle records the derived size, not None for the default
    args.num_iterations = max(1, int(args.total_timesteps) // B_target)  # an estimate; the loop runs by step
    mb_mode = str(opts.get("minibatch", "ceil"))
    if mb_mode not in ("ceil", "fixed"):
        raise SystemExit("--ragged-minibatch must be ceil or fixed")
    mb_fixed = max(2, B_target // max(1, int(args.num_minibatches)))
    update_rows = int(opts.get("update_rows", 0) or 0)
    if update_rows < 0:
        update_rows = update_rows_for(B_target, G)
    if update_rows:
        if update_rows < B_target:
            raise SystemExit(f"--ragged-update-rows {update_rows} < --rows-per-rollout {B_target}")
        mb_mode = "fixed"  # padding rows must never enter a minibatch
    from py_rl.cleanrl.cleanrl.ppo_update import ADV_FILTER_VERSION, adv_filter_config
    try:
        adv_filter = adv_filter_config(args)
    except ValueError as e:
        raise SystemExit(str(e))
    if adv_filter is not None and mb_mode == "fixed":
        raise SystemExit("--adv-filter-quantile / --adv-filter-min need --ragged-minibatch ceil (not fixed, not "
                         "--ragged-update-rows)")
    if args.old_logprob_recompute_mode not in RECOMPUTE_MODES:
        raise SystemExit(f"--old-logprob-recompute-mode must be one of {RECOMPUTE_MODES}")
    if args.update_precision not in ("fp32", "bf16", "fp16"):
        raise SystemExit("--update-precision must be fp32, bf16 or fp16")
    if opts.get("rollout_autocast") and float(args.old_logprob_recompute_tol) < ROLLOUT_AUTOCAST_MIN_TOL:
        # measured (CHANGELOG 144): bf16 rollout logprobs differ from the fp32 recompute by up to 0.05-0.08 per
        # 4.5k-row rollout, so the default tolerance would stop the run at its first update
        raise SystemExit(f"--rollout-autocast {opts['rollout_autocast']} needs --old-logprob-recompute-tol >= "
                         f"{ROLLOUT_AUTOCAST_MIN_TOL} (now {args.old_logprob_recompute_tol})")
    if opts.get("rollout_autocast"):
        # the PPO ratio uses the fp32 recompute as the old logprobs (not the bf16 rollout's), and a recompute
        # difference over tol only warns unless it exceeds 10 x tol (ppo_update.py; CHANGELOG 144). Needs every row.
        if args.old_logprob_recompute_mode == "grouped" and int(getattr(args, "recompute_sample_every", 1)) != 1:
            raise SystemExit("--rollout-autocast needs --recompute-sample-every 1 (the fp32 recompute of every row "
                             "becomes the old logprobs)")
        args.old_logprob_from_recompute = True
    legal_trim = int(args.trim_legal_padding_multiple) if args.trim_legal_padding else 0
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    # POLYVISION_RUNS_DIR (CHANGELOG 191, opt-in): the parent of the run folder (default runs/, as before)
    run_dir = os.path.join(os.environ.get("POLYVISION_RUNS_DIR", "").strip() or "runs", run_name)
    resume_checkpoint, resume_state = None, None
    if args.resume:
        if args.init_from:
            raise SystemExit("--resume and --init-from are exclusive (a resume restores everything --init-from would)")
        resume_checkpoint = resume_lib.find_resume_checkpoint(args.resume)
        resume_state = resume_lib.load_resume_bundle(resume_checkpoint)
        for w in resume_lib.check_resume_args(resume_state["args"], args):
            print(f"[RESUME] warning: schedule setting changed: {w}")
        saved_batched = (resume_state.get("extras") or {}).get("batched")
        if saved_batched is not None and saved_batched.get("rows_per_rollout") is None:
            sa = resume_state.get("args") or {}  # an older bundle recorded None for the derived default
            if sa.get("num_envs") is not None and sa.get("num_steps") is not None:
                saved_batched = dict(saved_batched, rows_per_rollout=int(sa["num_envs"]) * int(sa["num_steps"]))
        for w in resume_lib.check_batched_resume_args(saved_batched, opts):
            print(f"[RESUME] note: {w}")
        if int(resume_state["global_step"]) >= int(args.total_timesteps):
            raise SystemExit(f"--resume: the run already reached step {resume_state['global_step']} of "
                             f"{args.total_timesteps}; raise --total-timesteps to train further")
        run_dir = os.path.dirname(os.path.abspath(resume_checkpoint))
        run_name = os.path.basename(run_dir)
        print(f"[RESUME] {resume_checkpoint}: iteration {resume_state['iteration']}, global step "
              f"{resume_state['global_step']:,} ({resume_state['reason']}, saved {resume_state['saved_utc']})")
    wallclock = training_records.WallClock(resume_state)  # sidecar training_wallclock_seconds (CHANGELOG 163)
    os.makedirs(run_dir, exist_ok=True)
    writer = SummaryWriter(run_dir)
    writer.add_text("hyperparameters", "|param|value|\n|-|-|\n%s" % "\n".join(
        f"|{k}|{v}|" for k, v in {**vars(args), **{f"batched_{k}": v for k, v in opts.items()}}.items()))
    if args.init_from:
        load_checkpoint(args.init_from)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic
    if args.torch_threads > 0:
        torch.set_num_threads(int(args.torch_threads))
    if torch.cuda.is_available() and args.cuda:
        device = torch.device("cuda")
    elif args.mps and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    if device.type != "cpu":
        torch.distributions.Distribution.set_default_validate_args(False)
    from pol_env.Tribes.py.environment_contract import PRIVILEGED_OBS_ENV_VAR
    if args.privileged_critic:
        os.environ[PRIVILEGED_OBS_ENV_VAR] = "1"
    else:
        os.environ.pop(PRIVILEGED_OBS_ENV_VAR, None)
    print(f"[RAGGED] device={device} slots={G} rows_per_rollout={B_target} iterations={args.num_iterations} "
          f"opts={opts}", flush=True)
    from pol_env.Tribes.py.combat_selfplay import resolve_pfsp_state_dir
    pfsp_state_dir = resolve_pfsp_state_dir(run_dir)  # CHANGELOG 225 (opt-in): relative -> inside the run folder
    if pfsp_state_dir:
        print(f"[LEAGUE] PFSP win-rate table kept in {pfsp_state_dir}", flush=True)
    # POLYVISION_COMBAT_LEAGUE_MIX (CHANGELOG 161): before the shards are built; (None, None) without a mix
    league_mix, league_latest_dir = league_mix_setup(args, opts, run_dir)
    # league/* scalars whenever the league runs (as ppo.py), not only under a league mix (CHANGELOG 168)
    league_on = league_mix is not None or os.environ.get("POLYVISION_COMBAT_LEAGUE", "").strip().lower() in ("1", "true")
    league_log = LeagueMixLog() if league_on else None
    league_latest_every = int(opts.get("league_latest_every", 0) or 0)
    # POLYVISION_LEAGUE_ROLE (CHANGELOG 190): None without a role (everything below unchanged)
    role_cfg = league_role_setup(args, opts, league_mix)
    lr_warmup = int(opts.get("lr_warmup_updates", 0) or 0)
    lr_floor = float(opts.get("lr_floor", 0.0) or 0.0)
    lr_scale = float(opts.get("lr_scale", 1.0) or 1.0)
    lr_decay = float(opts.get("lr_cycle_decay", 1.0) or 1.0)
    lr_custom = lr_warmup > 0 or lr_floor > 0.0 or lr_scale != 1.0

    t0 = time.perf_counter()
    # CHANGELOG 226: on --resume the size curriculum continues from <run dir>/size_curriculum.json (if it fits)
    sched, encoder = build_scheduler(args, opts, legal_trim, run_dir if resume_state is not None else None)
    start_it, start_step = 0, 0
    reset_seed = args.seed
    if resume_state is not None:
        extras = resume_state.get("extras") or {}
        if extras.get("scheduler") is not None:
            sched.load_state(extras["scheduler"])  # new games take fresh episode counters (sampler keys)
        start_it, start_step = int(resume_state["iteration"]), int(resume_state["global_step"])
        reset_seed = args.seed + start_it * 7919  # as ppo.py: a resumed run does not replay its first games
    sched.reset(seed=reset_seed)
    reset_infos = sched.settle()
    size_cur = None  # POLYVISION_SIZE_CURRICULUM (size_curriculum.py); None: nothing changes
    if getattr(sched, "size_curriculum", None) is not None:
        from pol_env.Tribes.py.size_curriculum import CurriculumDriver
        size_cur = CurriculumDriver(sched.size_curriculum, sched, args.seed, run_dir)
    obs_space, act_space = sched.observation_space, sched.action_space
    print(f"[RAGGED] {int(opts.get('shards', 1) or 1)} shard(s) built and reset in {time.perf_counter() - t0:.1f}s",
          flush=True)

    spaces = SimpleNamespace(single_observation_space=obs_space, single_action_space=act_space)
    agent = make_agent(spaces, network_arch=args.network_arch, actor_mode=args.actor_mode,
                       max_legal_actions=args.max_legal_actions, legal_action_feature_dim=args.legal_action_feature_dim,
                       observation_normalization=observation_normalization_for(args.norm_obs)).to(device)
    privileged_critic, guard, pc_loaded = None, None, False
    if args.privileged_critic:
        from py_rl.cleanrl.cleanrl.privileged_critic import (ACTOR_PBX_ENV_VAR, ACTOR_PBX_SUFFIX,
                                                             PRIVILEGED_CRITIC_VERSION, FlatCriticGuard,
                                                             PrivilegedCritic, actor_pbx_ranges,
                                                             check_actor_pbx_source,
                                                             load_privileged_critic_for_init,
                                                             privileged_critic_source_meta, zero_actor_pbx_weights)
        from py_rl.cleanrl.cleanrl.spatial_agent import BOARD_HEIGHT, BOARD_WIDTH
        from py_rl.cleanrl.cleanrl.spatial_any import parse_any_arch
        any_trunk = parse_any_arch(args.network_arch)[0]  # CHANGELOG 183: the critic gets the policy's any-size trunk
        channel_norm = observation_normalization_for(args.norm_obs) == CHANNEL_OBS_NORMALIZATION_VERSION
        privileged_critic = PrivilegedCritic(int(np.prod(obs_space.shape)), norm_obs=bool(args.norm_obs),
                                             value_norm=bool(args.privileged_critic_value_norm),
                                             **({"trunk": "any"} if any_trunk else {}),
                                             **({"obs_norm": "channel"} if channel_norm else {})).to(device)
        guard = FlatCriticGuard(int(args.privileged_critic_flat_patience))
        actor_pbx_on = os.environ.get(ACTOR_PBX_ENV_VAR, "").strip() not in ("", "0")
        if args.init_from:
            pc_loaded = load_privileged_critic_for_init(privileged_critic, args.init_from, map_location=device)
            if pc_loaded:
                check_actor_pbx_source(args.init_from, merging=actor_pbx_on)
                from py_rl.cleanrl.cleanrl.privileged_critic import (all_opponent_views_suffix,
                                                                     check_all_opponent_views_source)
                check_all_opponent_views_source(args.init_from, on=bool(all_opponent_views_suffix()))  # nplayers
        if actor_pbx_on:  # CHANGELOG 173
            from pol_env.Tribes.py.environment_contract import observation_layout
            lay = observation_layout(BOARD_WIDTH, BOARD_HEIGHT)
            if getattr(privileged_critic, "any_size", False):  # CHANGELOG 184: the padded any-size layout
                lay = privileged_critic.layout
            if int(lay.expected_obs_dim) != int(np.prod(obs_space.shape)):
                raise SystemExit(f"{ACTOR_PBX_ENV_VAR}: layout {lay.expected_obs_dim} != observation "
                                 f"{int(np.prod(obs_space.shape))}")
            args.critic_actor_pbx_ranges = actor_pbx_ranges(lay)
            if not args.critic_actor_pbx_ranges:
                raise SystemExit(f"{ACTOR_PBX_ENV_VAR}=1 needs POLYVISION_POLYBOTS_EXTRA=1 (no extra block to copy)")
            src_version = str(privileged_critic_source_meta(args.init_from).get("privileged_critic", "")) \
                if pc_loaded else ""
            if pc_loaded and ACTOR_PBX_SUFFIX not in src_version:
                removed = zero_actor_pbx_weights(privileged_critic, lay)
                print(f"[PRIVILEGED_CRITIC] actor pbx: zeroed the loaded critic's weights on the extra block "
                      f"(|w| removed {removed:.4g}); V(s) unchanged at start", flush=True)
            n_cols = sum(hi - lo for lo, hi in args.critic_actor_pbx_ranges)
            print(f"[PRIVILEGED_CRITIC] actor pbx: critic input takes {n_cols} columns from the actor's observation "
                  f"{args.critic_actor_pbx_ranges}", flush=True)
    params = list(agent.parameters()) + (list(privileged_critic.parameters()) if privileged_critic is not None else [])
    optimizer = torch.optim.Adam(params, lr=args.learning_rate, eps=1e-5)
    non_critic = [p for n, p in agent.named_parameters() if not ("." + n).count(".critic.")]
    if privileged_critic is not None:
        non_critic = list(agent.parameters())

    meta = interface_meta(args, reset_infos, obs_space, act_space)
    if args.init_from:
        rep = apply_init_from(agent, args.init_from, target_meta=meta, network_arch=args.network_arch,
                              reset=args.init_from_reset, fold_scalars=bool(args.init_from_fold_scalars))
        for line in format_report(rep):
            print(line)
        meta["init_from"] = {k: v for k, v in rep.items() if k != "kept_fresh"}
        meta["init_from"]["kept_fresh_count"] = len(rep["kept_fresh"])
    # --new-param-lr-mult / --new-param-lr-updates (CHANGELOG 183): a second Adam group for the parameters --init-from
    # left fresh; the names are kept in the resume bundle so a resumed run rebuilds the same groups
    new_param_names = list(((resume_state or {}).get("extras") or {}).get("new_param_names") or [])
    lr_mult, lr_updates = float(opts.get("new_param_lr_mult", 1.0) or 1.0), int(opts.get("new_param_lr_updates", 0) or 0)
    if lr_updates > 0 and args.init_from:
        from py_rl.cleanrl.cleanrl.spatial_any import new_parameter_names
        new_param_names = new_parameter_names(agent, rep)
    if new_param_names:
        from py_rl.cleanrl.cleanrl.param_groups import build_optimizer
        optimizer = build_optimizer(agent, privileged_critic, args.learning_rate, new_param_names, lr_mult, lr_updates)
        meta["training_new_param_lr"] = {"mult": lr_mult, "updates": lr_updates, "params": len(new_param_names)}
        print(f"[NEW_PARAM_LR] {len(new_param_names)} parameter tensors new to --init-from at x{lr_mult:g} the "
              f"learning rate for {lr_updates} update(s)", flush=True)
    from py_rl.cleanrl.cleanrl.spatial_any import ANY_ARCH_VERSION, parse_any_arch as _parse_any
    if _parse_any(args.network_arch)[0]:
        meta["network_arch_version"] = ANY_ARCH_VERSION
        meta["legal_ceiling"] = int(args.max_legal_actions)
    from py_rl.cleanrl.cleanrl import strategy_z as SZ
    stratz = None
    if SZ.stratz_enabled():  # strategy z (stratz_v1, strategy_z.py): one z per game, appended to the network's rows
        stratz = SZ.StratZRuntime(SZ.StratZConfig.from_environ(
            league_fingerprints_dir=role_cfg.fingerprints_dir if role_cfg is not None else None), seed=args.seed,
            own_games_path=os.path.join(run_dir, "stratz", "games.jsonl"))
        meta["strategy_z"] = stratz.cfg.describe()
        args.stratz_runtime = stratz
        print(f"[STRATZ] strategy z {SZ.STRATZ_VERSION}: {SZ.STRATZ_DIM} inputs, bank {stratz.reload()} games from "
              f"{stratz.source_paths() or 'this run only'}, free z share {stratz.cfg.free_prob:g}, pseudo-reward coef "
              f"{stratz.cfg.coef:g} (games scored >= {stratz.cfg.gate:g})", flush=True)
    if _any_size_mix_size_count():  # CHANGELOG 184: the board sizes this run trained on (geometry-exempt sidecar)
        from pol_env.Tribes.py import any_size as AS
        meta["supported_sizes"] = AS.supported_sizes(AS.size_mix())
        meta["any_size_padded_size"] = AS.pad_size(AS.size_mix())
    if size_cur is not None:  # informational: the curriculum changes which sizes are played, not the interface
        meta["training_size_curriculum"] = {"mode": size_cur.cur.mode, "bounds": [size_cur.cur.lo, size_cur.cur.hi]}
    if privileged_critic is not None:
        from py_rl.cleanrl.cleanrl.privileged_critic import ANY_TRUNK, ANY_TRUNK_SUFFIX
        meta["privileged_critic"] = PRIVILEGED_CRITIC_VERSION + (ACTOR_PBX_SUFFIX if getattr(
            args, "critic_actor_pbx_ranges", None) else "") + (
            ANY_TRUNK_SUFFIX if getattr(privileged_critic, "trunk", "") == ANY_TRUNK else "")
        from py_rl.cleanrl.cleanrl.privileged_critic import all_opponent_views_suffix
        meta["privileged_critic"] += all_opponent_views_suffix()  # nplayers: "" with POLYVISION_ALL_OPPONENT_VIEWS off
        if args.init_from:
            meta["privileged_critic_init"] = "loaded" if pc_loaded else "fresh"
    if args.trim_legal_padding:
        meta["training_legal_padding"] = "trimmed_to_batch_max_v1"
    if args.update_precision != "fp32":
        meta["training_update_precision"] = args.update_precision
    meta["training_batched_scheduler"] = {"version": "ragged_v1", "sampler": "gumbel_counter_philox4x32_v1",
                                          "slots": G, "rows_per_rollout": B_target, "minibatch": mb_mode}
    if int(opts.get("shards", 1) or 1) > 1:
        meta["training_batched_scheduler"]["shards"] = int(opts["shards"])
    if int(opts.get("pipeline", 1) or 1) > 1:
        meta["training_batched_scheduler"]["pipeline"] = int(opts["pipeline"])
    if opts.get("rollout_autocast"):
        meta["training_batched_scheduler"]["rollout_autocast"] = str(opts["rollout_autocast"])
    if update_rows:
        meta["training_batched_scheduler"]["update_rows"] = update_rows
    if adv_filter is not None:  # opt-in (CHANGELOG 151): informational, it changes which rows train
        meta["training_adv_filter"] = {"version": ADV_FILTER_VERSION, "quantile": adv_filter[0], "min": adv_filter[1]}
    from py_rl.cleanrl.cleanrl.anchor_kl import anchor_path, load_anchor
    anchor_teacher = anchor_path(args.teacher)
    anchor_agent = None
    teacher_floor = float(opts.get("teacher_floor", 0.0) or 0.0)  # --teacher-floor (CHANGELOG 227); 0: off
    if teacher_floor > 0.0 and not anchor_teacher:
        raise SystemExit("--teacher-floor needs --teacher checkpoint:PATH")
    if anchor_teacher:
        # --teacher checkpoint:PATH (CHANGELOG 160): ppo.py's sidecar record, then the frozen anchor (interface checked
        # against this run's). Its construction draws from torch's CPU generator: restored, so the run's RNG streams
        # are those of a run without the anchor (and a --resume restores them below anyway).
        meta["training_teacher"] = {"mode": "checkpoint", "path": anchor_teacher, "coef": float(args.teacher_coef),
                                    "decay_frac": float(args.teacher_decay_frac), "loss": "anchor_kl_v1"}
        if teacher_floor > 0.0:  # CHANGELOG 227 (opt-in: the key exists only when given)
            meta["training_teacher"]["floor"] = teacher_floor
        rng_cpu = torch.get_rng_state()
        anchor_agent = load_anchor(anchor_teacher, spaces, device, expected_meta=meta)
        torch.set_rng_state(rng_cpu)
        boost_techs = [t.strip().upper() for t in os.environ.get("POLYVISION_ANCHOR_BOOST_TECHS", "").split(",")
                       if t.strip()]
        boost_families = [t.strip().upper() for t in os.environ.get("POLYVISION_ANCHOR_BOOST_FAMILIES", "").split(",")
                          if t.strip()]
        if boost_techs or boost_families:  # exploration boost on the anchor (CHANGELOG 171/172, anchor_kl.set_boost)
            from pol_env.Tribes.py import environment_contract as ec
            from py_rl.cleanrl.cleanrl.action_types import build_global_action_catalog
            from py_rl.cleanrl.cleanrl.anchor_kl import set_boost
            size = int(meta.get("map_width") or 11)  # the run's catalog, as the batched kernels build it
            cat = build_global_action_catalog(size, size, True, ec.resolve_rules_version(),
                                              ec.resolve_combat_extra_actions())
            if int(cat.total_size) != int(act_space.n):
                raise SystemExit(f"POLYVISION_ANCHOR_BOOST_TECHS: catalog size {cat.total_size} != action space {act_space.n}")
            groups = []
            if boost_techs:
                ids = [cat.id_research(t) for t in boost_techs]
                if any(i is None for i in ids):
                    raise SystemExit(f"POLYVISION_ANCHOR_BOOST_TECHS: unknown tech in {boost_techs}")
                eps = float(os.environ.get("POLYVISION_ANCHOR_BOOST_EPS", "0.1"))
                set_boost(anchor_agent, ids, eps)
                groups.append({"techs": boost_techs, "ids": ids, "eps": eps})
                print(f"[RAGGED] anchor exploration boost: eps={eps:g} on RESEARCH {','.join(boost_techs)} (ids {ids})",
                      flush=True)
            if boost_families:
                starts = sorted(int(v) for v in cat.offsets.values())
                ids = []
                for fam in boost_families:
                    if fam not in cat.offsets:
                        raise SystemExit(f"POLYVISION_ANCHOR_BOOST_FAMILIES: {fam} is not in this run's catalog")
                    lo = int(cat.offsets[fam])
                    hi = next((v for v in starts if v > lo), int(cat.total_size))  # the family's block ends at the next
                    ids += list(range(lo, hi))
                eps = float(os.environ.get("POLYVISION_ANCHOR_BOOST_FAMILY_EPS", "0.1"))
                set_boost(anchor_agent, ids, eps)
                groups.append({"families": boost_families, "id_range": [min(ids), max(ids)], "n_ids": len(ids),
                               "eps": eps})
                print(f"[RAGGED] anchor exploration boost: eps={eps:g} on families {','.join(boost_families)} "
                      f"({len(ids)} ids {min(ids)}..{max(ids)})", flush=True)
            meta["training_teacher"]["boost"] = groups[0] if len(groups) == 1 and boost_techs else {"groups": groups}
        print(f"[RAGGED] --teacher checkpoint:{anchor_teacher}: KL anchor coef={float(args.teacher_coef):g} "
              f"decay_frac={float(args.teacher_decay_frac):g} (by step)"
              + (f" floor={teacher_floor:g}" if teacher_floor > 0.0 else ""), flush=True)
    # --human-bc-data (CHANGELOG 162): human positions loaded once, refused unless they match this run's interface
    # (None: off, nothing below changes). The update adds the BC term on a separate batch of human positions.
    from py_rl.cleanrl.cleanrl import human_bc_aux
    human_bc = human_bc_aux.from_args(args, device, expected_meta=meta)
    if human_bc is not None:
        if args.actor_mode != "legal_features":
            raise SystemExit("--human-bc-data needs --actor-mode legal_features (the shards hold legal-slot features)")
        meta["training_human_bc"] = human_bc.metadata()  # informational: a training loss, not what a checkpoint sees
        print(human_bc.describe(), flush=True)
    async_update = bool(args.async_update)
    async_serial = async_update and os.environ.get(ASYNC_SERIAL_ENV) == "1"
    # Decoupled actor-learner (async_schedule.py): up to Q rollouts queued ahead of the learner, acting parameters
    # refreshed every K updates (or every T seconds, not reproducible). Q = K = 1 is --async-update as before.
    queue_q = int(opts.get("rollout_queue", 1) or 1)
    refresh_k = int(opts.get("refresh_updates", 1) or 1)
    refresh_t = float(opts.get("refresh_seconds", 0.0) or 0.0)
    decoupled = queue_q > 1 or refresh_k > 1 or refresh_t > 0
    if decoupled and not async_update:
        raise SystemExit("--rollout-queue / --actor-param-refresh-updates / --actor-param-refresh-seconds need "
                         "--async-update")
    if refresh_t > 0 and async_serial:
        raise SystemExit("--actor-param-refresh-seconds depends on timing: the serial reference cannot reproduce it")
    # --learner-uploads (CHANGELOG 152): the update inputs' uploads run on the learner thread (DeferredUpdateBatch)
    learner_uploads = bool(opts.get("learner_uploads"))
    if learner_uploads and not async_update:
        raise SystemExit("--learner-uploads needs --async-update (without it the update runs on the main thread)")
    if learner_uploads:
        meta["training_batched_scheduler"]["learner_uploads"] = True  # informational: plumbing only, bitwise equal
    # the learner thread keeps copies of the versions that will act (updates may run ahead of the main thread), and
    # the state of the checkpoints due after an update (saved by the main thread once that update is "finished")
    keep_versions = queue_q > 1 or refresh_t > 0
    vtrace_cfg = None
    if opts.get("vtrace"):
        vtrace_cfg = {"rho_bar": float(opts.get("vtrace_rho_bar", 1.0)), "c_bar": float(opts.get("vtrace_c_bar", 1.0)),
                      "ratio": str(opts.get("vtrace_ratio", "target"))}
        if vtrace_cfg["ratio"] not in ("target", "behaviour"):
            raise SystemExit("--vtrace-ratio must be target or behaviour")
    if async_update:
        # informational (training only): rollout k+1 is collected with the parameters from before update k
        meta["training_async_update"] = (decoupled_meta(queue_q, refresh_k, refresh_t) if decoupled
                                         else dict(ASYNC_UPDATE_META))
    if vtrace_cfg is not None:
        meta["training_vtrace"] = {"version": "vtrace_v1", "rho_bar": vtrace_cfg["rho_bar"],
                                   "c_bar": vtrace_cfg["c_bar"], "ppo_ratio": vtrace_cfg["ratio"]}
    shaping_points = None
    if opts.get("shaping_scale_schedule"):  # opt-in (CHANGELOG 159): informational, it changes training targets
        from py_rl.cleanrl.cleanrl.shaping_schedule import parse_schedule, scale_at, schedule_meta
        shaping_points = parse_schedule(opts["shaping_scale_schedule"])
        meta["training_shaping_scale_schedule"] = schedule_meta(shaping_points, int(args.total_timesteps),
                                                                opts["shaping_scale_schedule"])
        static = os.environ.get("POLYVISION_COMBAT_REWARD_SHAPING_SCALE")
        print(f"[SHAPING] --shaping-scale-schedule {opts['shaping_scale_schedule']} over {int(args.total_timesteps):,} "
              f"steps: scale {scale_at(shaping_points, start_step, int(args.total_timesteps)):g} at step "
              f"{start_step:,}" + (f" (multiplies the static POLYVISION_COMBAT_REWARD_SHAPING_SCALE={static})"
                                   if static not in (None, "", "1", "1.0") else ""), flush=True)
    role_cycle = None
    if role_cfg is not None:
        from py_rl.cleanrl.cleanrl import league_roles as LR
        # informational (CHANGELOG 190): roles change rewards and info, not what a checkpoint sees
        meta["training_league_role"] = dict(role_cfg.meta(), suffix=LR.LEAGUE_ROLES_VERSION_SUFFIX)
        if role_cfg.extensions():  # CHANGELOG 200-204 (informational; only when one of its options is on)
            meta["training_league_role"]["extensions"] = role_cfg.extensions()
        if role_cfg.exploiter:
            role_cycle = LR.ExploiterCycle(role_cfg, start_step=start_step, rng=np.random.default_rng(args.seed + 17))
            if resume_state is not None and (resume_state.get("extras") or {}).get("league_role"):
                role_cycle.load_state(resume_state["extras"]["league_role"])
            meta["training_league_role"].update({"cycle_steps": role_cfg.cycle_steps, "reward": "outcome_only"})
    if lr_custom or role_cycle is not None:
        meta["training_lr_schedule"] = {"warmup_updates": lr_warmup, "floor": lr_floor, "scale": lr_scale,
                                        "anneal": bool(args.anneal_lr), "cycle_decay": lr_decay,
                                        "per_cycle": role_cycle is not None}
    if resume_state is not None:
        meta["resumed_from"] = {"checkpoint": os.path.basename(resume_checkpoint), "global_step": start_step}
    # metadata records (CHANGELOG 163): reward weights + hash, run config + hash; loaders ignore them
    meta.update(training_records.static_sidecar_fields(args, extra=opts))
    print(training_records.describe(meta), flush=True)
    writer.add_text("meta/action_interface", json.dumps(meta, sort_keys=True, default=str))

    class _NoGradScaler:
        def scale(self, loss):
            return loss

        def unscale_(self, _o):
            pass

        def step(self, o):
            o.step()

        def update(self):
            pass

    autocast = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[args.update_precision]
    scaler = torch.amp.GradScaler(device.type) if autocast is torch.float16 else _NoGradScaler()

    class _Prof:
        def add(self, *_a, **_k):
            pass

    learner_stream = None
    if async_update and not async_serial and device.type == "cuda":
        learner_stream = torch.cuda.Stream()  # the learner's kernels on their own stream (as ppo.py)
    # --async-update on MPS (CHANGELOG 156): MPS is not safe for two threads queueing work at once (ppo.py, CHANGELOG
    # 154), so the main thread and the learner take turns on the device (ppo_update.DeviceTurn). The main thread
    # takes it only around its device sections (each rollout forward, the update-input uploads, the acting-copy
    # refresh, checkpoint writes), never across scheduler waits, env stepping or the wait for the learner; the
    # learner holds it for its update (offering it back between minibatches) and for its own uploads and copies.
    # CPU and CUDA: None, unchanged.
    device_turn = None
    if async_update and not async_serial and device.type == "mps":
        from py_rl.cleanrl.cleanrl.ppo_update import DeviceTurn

        device_turn = DeviceTurn(device)
        print("[RAGGED] --async-update on MPS: the rollout and the learner take turns on the device (DeviceTurn)",
              flush=True)

    @contextlib.contextmanager
    def on_device():
        """Hold device_turn for one device section of the calling thread (no-op without it, or if already held)."""
        if device_turn is None or device_turn.held():
            yield
            return
        device_turn.acquire()
        try:
            yield
        finally:
            device_turn.release()
    state = UpdateState(agent=agent, optimizer=optimizer, device=device,
                        obs_shape=(int(np.prod(obs_space.shape)) + SZ.STRATZ_DIM,) if stratz else obs_space.shape,
                        action_shape=act_space.shape, action_n=act_space.n, legal_trim=legal_trim,
                        grad_scaler=scaler, update_autocast_dtype=autocast, non_critic_params=non_critic,
                        profiler=_Prof(), privileged_critic=privileged_critic, privileged_critic_guard=guard,
                        learner_stream=learner_stream, human_bc=human_bc, device_turn=device_turn)
    state.anchor_agent = anchor_agent  # --teacher checkpoint:PATH (None without it: run_ppo_update unchanged)
    fault = None  # --fault-recovery (CHANGELOG 195, fault_recovery.py); None: nothing changes
    if bool(getattr(args, "fault_recovery", False)):
        from py_rl.cleanrl.cleanrl.fault_recovery import FaultRecovery

        fault = FaultRecovery(int(args.fault_max_dropped_batches))
        state.fault = fault
        print(f"[FAULT] --fault-recovery on: CPU-verified recompute, last-good rollback, rollout retries, finite-only "
              f"checkpoints; stop after {fault.max_dropped} consecutive dropped batches", flush=True)
    if stratz is not None and anchor_agent is not None:  # the anchor never saw z: its rows without the z columns
        state.anchor_agent = SZ.stripped_anchor(anchor_agent)

    if resume_state is not None:
        agent.load_state_dict(torch.load(resume_checkpoint, map_location=device, weights_only=True))
        if privileged_critic is not None:
            pc_path = privileged_critic_path(resume_checkpoint)
            if not os.path.isfile(pc_path):
                raise SystemExit(f"--resume: {pc_path} is missing")
            check_actor_pbx_source(resume_checkpoint, merging=bool(getattr(args, "critic_actor_pbx_ranges", None)))
            from py_rl.cleanrl.cleanrl.privileged_critic import (all_opponent_views_suffix,
                                                                 check_all_opponent_views_source)
            # nplayers: a critic trained on every opponent's view is not resumed on one (a clean-env restart)
            check_all_opponent_views_source(resume_checkpoint, on=bool(all_opponent_views_suffix()))
            privileged_critic.load_state_dict(torch.load(pc_path, map_location=device, weights_only=True))
        optimizer.load_state_dict(resume_state["optimizer"])
        extras = resume_state.get("extras") or {}
        if privileged_critic is not None:
            guard.flat_updates = int(extras.get("privileged_critic_flat_updates", 0))
            state.privileged_critic_reinits = int(extras.get("privileged_critic_reinits", 0))
        resume_lib.restore_rng(resume_state["rng"])

    # league roles (CHANGELOG 190): the exploiter's reset weights (its start: --init-from's result, kept in the run
    # folder so a --resume resets to the same weights) and the novelty archive
    role_reset_path = role_archive = role_fp_main = role_critic_reset_path = None
    role_novelty = {"paid": 0, "total": 0.0}
    if role_cfg is not None:
        from py_rl.cleanrl.cleanrl import league_roles as LR
        if role_cycle is not None:
            role_reset_path = os.path.join(run_dir, LR.RESET_STATE_NAME)
            if not os.path.isfile(role_reset_path):
                torch.save({k: v.detach().to("cpu") for k, v in agent.state_dict().items()}, role_reset_path)
            role_archive = LR.NoveltyArchive(role_cfg.novelty_k, role_cfg.archive_max)
            if role_cfg.reset_critic and privileged_critic is not None:  # CHANGELOG 200-204: the critic's start
                role_critic_reset_path = os.path.join(run_dir, LR.CRITIC_RESET_STATE_NAME)
                if not os.path.isfile(role_critic_reset_path):
                    torch.save({k: v.detach().to("cpu") for k, v in privileged_critic.state_dict().items()},
                               role_critic_reset_path)
        else:
            role_fp_main = os.path.join(role_cfg.fingerprints_dir, "main.jsonl")
    # pairing table persistence (CHANGELOG 200-204; opt-in POLYVISION_LEAGUE_PAIRING_SHARED): the trainer's table (every
    # shard's games) is loaded from the resumed checkpoint or the shared file, written there after every rollout (the
    # shards rebase on it) and beside every checkpoint; an exploiter also keeps its games against main of the cycle
    pairing_persist = role_handback = None
    if league_log is not None:
        from pol_env.Tribes.py.combat_selfplay import PairingPersistence, PairingTable
        pairing_persist = PairingPersistence.from_env()
        if pairing_persist is not None:
            src_ = pairing_persist.load_into(league_log.tracker.pairs,
                                             resume_checkpoint if resume_state is not None else None)
            pairing_persist.write(league_log.tracker.pairs)
            print(f"[LEAGUE] pairing table kept in {pairing_persist.path} (" + (
                f"{league_log.tracker.pairs.total_games:g} games from {src_}" if src_ else "new") + ")", flush=True)
            if role_cycle is not None:
                role_handback = PairingTable()
                hb = ((resume_state or {}).get("extras") or {}).get("league_pairing_handback")
                if hb:
                    role_handback.merge(PairingTable.from_dict(hb))

    def role_fp_path():
        return os.path.join(role_cfg.fingerprints_dir, f"{role_cfg.prefix}_c{role_cycle.cycle}.jsonl")

    def role_reset_weights():
        """An exploiter's reset: the main agent's latest weights (main exploiter, when present) or the start."""
        src = role_reset_path
        if role_cfg.role == "main_exploiter" and os.path.isfile(role_cfg.main_latest + ".action_interface.json") \
                and os.path.isfile(role_cfg.main_latest):
            src = role_cfg.main_latest
        try:
            sd = torch.load(src, map_location="cpu", weights_only=True)
        except Exception as exc:  # a race with main's writer: fall back to the start
            print(f"[LEAGUE] reset source {src} unreadable ({exc!r}); resetting to the start", flush=True)
            src, sd = role_reset_path, torch.load(role_reset_path, map_location="cpu", weights_only=True)
        return src, sd

    # --async-update (as ppo.py): the rollout acts with policy_net, a copy refreshed from the learner's agent after
    # each update; behaviour_net holds the parameters that collected the rollout being updated (old-logprob check).
    # The main thread never touches agent, the optimizer or the critic while an update is in flight.
    # Decoupled: one copy per parameter version still referenced (ActingNets), the rollout's acting copy and each
    # queued update's behaviour copy; with Q = K = 1 these are the same two copies as before.
    policy_net = agent
    nets = None
    acting_v = start_it  # the version policy_net holds
    learner_pool = None
    if async_update:
        from concurrent.futures import ThreadPoolExecutor

        # Q + 1 = the most versions ever held (the acting copy and up to Q queued updates' behaviour copies), so no
        # copy is made while the learner thread is updating the agent; Q = 1 makes the same 2 copies as before
        nets = ActingNets(agent, prealloc=max(2, queue_q + 1))
        policy_net = nets.acquire(acting_v, agent.state_dict())
        if not async_serial:
            learner_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ragged-learner")
            from pol_env.Tribes.py.batched.slot_machine import TORCH_RNG_LOCK

            # in-process snapshot loads save / restore torch's generator during a collect: the learner's critic
            # re-init (its only torch draw) must not interleave with them
            state.torch_rng_lock = TORCH_RNG_LOCK
        if decoupled:
            how = (f"refreshed every {refresh_t:g} s (newest finished update)" if refresh_t > 0
                   else f"refreshed every {refresh_k} update(s), policy lag <= {queue_q + refresh_k - 1}")
            print(f"[RAGGED] --async-update decoupled: up to {queue_q} rollout(s) queued ahead of the learner, acting "
                  f"parameters {how}{' (serial reference: the update runs inline)' if async_serial else ''}",
                  flush=True)
        else:
            print(f"[RAGGED] --async-update: rollouts act with the parameters one update behind the learner"
                  f"{' (serial reference: the update runs inline)' if async_serial else ''}", flush=True)
        if learner_uploads:
            print("[RAGGED] --learner-uploads: the update inputs are gathered on the main thread and uploaded by the "
                  "learner job", flush=True)
    if vtrace_cfg is not None:
        print(f"[RAGGED] --vtrace: V-trace advantages and targets (rho_bar={vtrace_cfg['rho_bar']:g} "
              f"c_bar={vtrace_cfg['c_bar']:g}), PPO ratio against the {vtrace_cfg['ratio']} policy", flush=True)
        if vtrace_cfg["ratio"] == "behaviour":
            print("[RAGGED] warning: --vtrace-ratio behaviour is experimental: the V-trace advantages already carry "
                  "min(rho_bar, pi/mu), so the ratio against the behaviour logprobs weighs each row by pi/mu twice",
                  flush=True)
    policy = TorchRowPolicy(policy_net, device, GumbelSampler(CounterRng(args.seed)),
                            features=args.actor_mode == "legal_features", per_row=bool(opts.get("per_row")),
                            no_tf32=args.old_logprob_recompute_mode == "grouped",
                            bucket_rows=device.type != "cpu" and args.old_logprob_recompute_mode != "grouped",
                            **rollout_forward_options(opts, device))
    policy.device_turn = device_turn  # each rollout forward takes the device (MPS --async-update only)
    policy.fault = fault  # --fault-recovery: rollout forwards retried (None: unchanged)

    def checkpoint_finite(agent_sd, critic_sd=None, optimizer_sd=None) -> bool:
        """--fault-recovery: False (and counted) when a checkpoint would hold non-finite weights or Adam state; True
        without it."""
        if fault is None:
            return True
        from py_rl.cleanrl.cleanrl.fault_recovery import tensors_finite

        ts = list(agent_sd.values()) + (list(critic_sd.values()) if critic_sd is not None else [])
        if optimizer_sd is not None:
            ts += [v for st in optimizer_sd.get("state", {}).values() for v in st.values()]
        if tensors_finite(ts):
            return True
        fault.bump("checkpoint_refused")
        print("[FAULT] checkpoint refused: non-finite weights (the previous checkpoint stays LATEST_RESUME)",
              flush=True)
        return False

    def resume_extras(snap=None) -> dict:
        sst = sched.state()
        out = {"batched": resume_lib.batched_resume_opts(opts),
               "scheduler": {"episode": [int(x) for x in sst["episode"]],
                             "decision": [int(x) for x in sst["decision"]]}}
        if new_param_names:
            out["new_param_names"] = list(new_param_names)
        if role_cycle is not None:
            out["league_role"] = role_cycle.state()
        if role_handback is not None:  # CHANGELOG 200-204: this cycle's games against main so far
            out["league_pairing_handback"] = role_handback.to_dict()
        if privileged_critic is not None:
            out["privileged_critic_flat_updates"] = int(guard.flat_updates if snap is None else snap["flat_updates"])
            out["privileged_critic_reinits"] = int(state.privileged_critic_reinits if snap is None
                                                   else snap["reinits"])
        return out

    class _FrozenOptimizer:  # save_resume_bundle reads optimizer.state_dict()
        def __init__(self, sd):
            self._sd = sd

        def state_dict(self):
            return self._sd

    def take_snapshot(it_k, step_k) -> dict:
        """The learner's state right after update it_k (learner thread, under learner_lock): what save() would write,
        for a checkpoint the main thread writes later while the next updates may already be running."""
        snap = {"it": int(it_k), "step": int(step_k),
                "agent": {k: v.detach().clone() for k, v in agent.state_dict().items()},
                "optimizer": copy.deepcopy(optimizer.state_dict())}
        # under the torch RNG lock: an in-process snapshot load on the main thread (torch_rng_isolated) advances
        # torch's generator and restores it while holding that lock, and must not be caught half-way
        with (state.torch_rng_lock or contextlib.nullcontext()):
            snap["rng"] = resume_lib.capture_rng()
        if privileged_critic is not None:
            snap["critic"] = {k: v.detach().clone() for k, v in privileged_critic.state_dict().items()}
            snap["flat_updates"] = int(guard.flat_updates)
            snap["reinits"] = int(state.privileged_critic_reinits)
        return snap

    def save_snapshot(path, snap, reason="periodic"):
        """save() from a take_snapshot() state (the scheduler counters are the main thread's, as in save())."""
        if not checkpoint_finite(snap["agent"], snap.get("critic"), snap.get("optimizer")):
            return
        extras = resume_extras(snap)
        torch.save(snap["agent"], path)
        if privileged_critic is not None:
            torch.save(snap["critic"], privileged_critic_path(path))
        if pairing_persist is not None:  # CHANGELOG 200-204: the table as the main thread holds it now
            pairing_persist.save_beside(path, league_log.tracker.pairs)
        with open(path + ".action_interface.json", "w", encoding="utf-8") as f:
            json.dump(dict(meta, **wallclock.sidecar_fields()), f, indent=2, sort_keys=True, default=str)
        resume_lib.save_resume_bundle(path, global_step=snap["step"], iteration=snap["it"],
                                      optimizer=_FrozenOptimizer(snap["optimizer"]), args=args, extras=extras,
                                      reason=reason, rng=snap["rng"], records=wallclock.bundle_fields())
        if args.track:
            writer.checkpoint(snap["step"])  # W&B rows up to here may be sent (no W&B call: signal-handler safe)
        print(f"checkpoint_saved={path}", flush=True)

    def save(path, completed_it, step, reason="periodic"):
        if not checkpoint_finite(agent.state_dict(),
                                 privileged_critic.state_dict() if privileged_critic is not None else None,
                                 optimizer.state_dict() if fault is not None else None):
            return
        extras = resume_extras()  # first: a failure here must not leave new weights beside an older bundle
        torch.save(agent.state_dict(), path)
        if privileged_critic is not None:
            torch.save(privileged_critic.state_dict(), privileged_critic_path(path))
        if pairing_persist is not None:  # CHANGELOG 200-204
            pairing_persist.save_beside(path, league_log.tracker.pairs)
        with open(path + ".action_interface.json", "w", encoding="utf-8") as f:
            json.dump(dict(meta, **wallclock.sidecar_fields()), f, indent=2, sort_keys=True, default=str)
        resume_lib.save_resume_bundle(path, global_step=step, iteration=completed_it, optimizer=optimizer, args=args,
                                      extras=extras, reason=reason, records=wallclock.bundle_fields())
        if args.track:
            writer.checkpoint(step)  # W&B rows up to here may be sent (no W&B call: signal-handler safe)
        print(f"checkpoint_saved={path}", flush=True)

    resume_point = {"completed": start_it, "global_step": start_step}
    # --async-update: the update in flight (its future and what its [RAGGED] line prints), the checkpoints that fell
    # due while it ran (written once it finishes, when its weights are stable), and a lock the learner job holds for
    # the whole update. The job advances resume_point inside the lock, so a save that takes the lock (SIGTERM) always
    # writes weights and a step that belong together, even if the signal lands between a submit and its bookkeeping.
    # Decoupled (--rollout-queue Q > 1): up to Q updates are in flight, oldest first; each entry carries its own
    # deferred checkpoints. With Q = 1 there is at most one, as before.
    inflight = deque()  # {"future", "info", "it", "bv" (version that collected it), "ckpts", "t_submit"}
    learner_lock = threading.RLock()
    terminating = threading.Event()
    collect_spans = deque(maxlen=queue_q + 2)  # (start, end) perf_counter of the last collects (the overlap)
    # version -> parameters the learner kept for a later acting copy (keep_versions); under T only the newest
    kept = KeptVersions(newest_only=refresh_t > 0)
    param_digest = async_update and os.environ.get(PARAM_DIGEST_ENV) == "1"  # test diagnostic (async_schedule.py)
    last_refresh = [time.perf_counter()]

    def _save_on_terminate():
        # Runs in the signal handler, i.e. on the main thread between any two bytecodes, possibly inside a
        # writer.add_scalar (TensorBoard's _AsyncWriter holds a non-reentrant lock) or inside learner_pool.submit
        # (the executor's non-reentrant shutdown lock). So it never logs to the writer and never calls into the
        # executor: it waits for the update in flight, then saves under the job's lock.
        terminating.set()  # a job still queued (submitted, not started) returns without updating
        # MPS --async-update: the signal may land inside a rollout forward that holds the device; hand it to the
        # learner, which needs it to finish (as ppo.py), and take it back afterwards for the interrupted forward
        handover = device_turn is not None and device_turn.held()
        if handover:
            device_turn.release()
        try:
            _save_on_terminate_body()
        finally:
            if handover:
                device_turn.acquire()

    def _wait_learner(fut):
        """fut.exception(), waiting. MPS --async-update: the signal may also have landed while the main thread was
        queued for the device (DeviceTurn.acquire), where a learner offering the device back between minibatches
        waits for that queued acquire to go through, which cannot happen while this handler runs. So take and hand
        back the device in a loop while waiting: each turn lets the learner's offer complete."""
        if device_turn is None:
            return fut.exception()
        from concurrent.futures import wait as _wait

        while not fut.done():
            device_turn.acquire()
            device_turn.release()
            _wait([fut], timeout=0.05)
        return fut.exception()

    def _save_on_terminate_body():
        if args.save_model:
            ok = True
            futs = [e["future"] for e in list(inflight)] if async_update else []
            if any(not f.done() for f in futs):
                print("[RESUME] SIGTERM: waiting for the update in flight", flush=True)
            for fut in futs:
                try:
                    exc = _wait_learner(fut)  # waits; never saves weights the learner thread is still changing
                except BaseException as e:  # noqa: BLE001  (cancelled: cannot happen, nothing cancels it)
                    exc = e
                if exc is not None:
                    ok = False
                    print(f"warning: the in-flight update failed while stopping ({exc!r}); no SIGTERM checkpoint "
                          f"(its weights may be part-way through that update)", flush=True)
            if ok:
                # resume_point is (it, step) of the last finished update. With Q = 1 a checkpoint the pending update
                # deferred is due at that same step, so this one save also covers it. With Q > 1 the older finished
                # updates may owe checkpoints too (finish_through writes them only once it reaches them): write
                # those from their snapshots first, so the SIGTERM save stays the newest (LATEST_RESUME). An entry
                # finish_through already took off the queue but had not written yet is not seen here.
                if keep_versions:
                    for e in list(inflight):
                        res = e["future"].result()  # done (waited above)
                        if res is None or res[3] is None:
                            continue
                        for step in e["ckpts"]:
                            if step != resume_point["global_step"]:
                                print(f"[RESUME] SIGTERM: writing the checkpoint owed by update {e['it']}", flush=True)
                                with on_device():
                                    save_snapshot(os.path.join(run_dir, f"model_checkpoint_{step}.cleanrl_model"),
                                                  res[3])
                with learner_lock:
                    p = os.path.join(run_dir, f"model_checkpoint_{resume_point['global_step']}.cleanrl_model")
                    with on_device():
                        save(p, resume_point["completed"], resume_point["global_step"], "SIGTERM")
        try:  # shard processes ignore SIGTERM and may owe a tick reply: stop them without talking to them
            if hasattr(sched, "_procs"):
                sched.close(terminate=True)
        except Exception:
            pass

    def learner_job(ub, a, lr_now, it_k, step_k, ready=None, keep_version=False, checkpoint=False):
        """--async-update: the update of rollout it_k, in the learner thread (or inline under the serial reference).
        lr_now is the --anneal-lr rate the serial loop sets for this update (computed by the main thread from the
        step before rollout it_k); only this job touches the optimizer while it is in flight. Decoupled
        (keep_versions): keep_version stores a copy of the resulting parameters for a later acting copy, checkpoint
        returns take_snapshot() for a checkpoint due at this rollout (later updates may run before it is written)."""
        with learner_lock:
            if terminating.is_set():  # SIGTERM already saved the state before this update: leave it as it is
                return None
            t0 = time.perf_counter()
            if lr_now is not None:
                set_learning_rate(optimizer, lr_now, it_k - 1)  # it_k is 1-based
            start_digest = None

            def run():
                nonlocal start_digest
                ub_ = ub
                t_build = None
                with on_device():  # MPS: the uploads and the digest inside the learner's turn
                    if isinstance(ub_, DeferredUpdateBatch):  # --learner-uploads: this thread uploads the inputs
                        t_build = time.perf_counter()
                        ub_ = ub_.build(device)
                        t_build = time.perf_counter() - t_build
                    if param_digest:  # the live parameters this update starts from (version it_k - 1)
                        start_digest = params_digest(agent.state_dict())
                st_ = run_ppo_update(state, ub_, a)  # takes the device itself (state.device_turn)
                if anchor_agent is not None:
                    st_.logs.append(("charts/teacher_coef", float(ub_.teacher_coef_now)))
                if t_build is not None:
                    st_.logs.append(("perf/learner_inputs_s", t_build))
                sn = None
                with on_device():  # MPS: the parameter copies inside the learner's turn
                    if keep_version:
                        kept.put(it_k, {k: v.detach().clone() for k, v in agent.state_dict().items()})
                    if checkpoint:
                        sn = take_snapshot(it_k, step_k)
                if learner_stream is not None and (keep_version or checkpoint):
                    learner_stream.synchronize()  # the copies are complete before the main thread reads them
                return st_, sn

            if learner_stream is not None:
                with torch.cuda.stream(learner_stream):
                    learner_stream.wait_event(ready)  # after the main thread's uploads and parameter copies
                    stats, snap = run()
            else:
                stats, snap = run()
            resume_point["completed"], resume_point["global_step"] = it_k, step_k
        return stats, t0, time.perf_counter(), snap, start_digest

    def print_line(info, logs, update_s, extra=""):
        g = lambda k: info.get(k, 0)  # noqa: E731  (defaults for an info without every field)
        print(f"[RAGGED] it={g('it')} global_step={g('global_step')} rows={g('B')} width={g('width')} sps={g('sps')} "
              f"sps_now={g('sps_now')} rollout_s={g('t_roll'):.2f} update_s={update_s:.2f} inputs_s={g('t_in'):.2f} "
              f"epochs={int(logs.get('losses/epochs_completed', 0))} policy_s={g('policy_s'):.1f} "
              f"ticks={g('ticks')} games={g('games')} "
              f"approx_kl={logs.get('losses/approx_kl', float('nan')):.4f} "
              f"recompute_max={logs.get('losses/old_logprob_recompute_max_abs_diff', float('nan')):.2e}"
              f"{anchor_extra(logs)}"
              + (f" human_bc={logs.get('losses/human_bc', float('nan')):.4f} "
                 f"human_bc_coef={logs['charts/human_bc_coef']:.5f}" if "charts/human_bc_coef" in logs else "")
              + extra
              + ('' if fault is None else fault.summary())
              + ('' if info.get('cpu_limit') is None else ' cpu_limit=%d' % info['cpu_limit']), flush=True)

    def anchor_extra(logs) -> str:
        """--teacher checkpoint:PATH: the anchor KL and coefficient for the [RAGGED] line ('' without the anchor)."""
        if anchor_agent is None:
            return ""
        return (f" anchor_kl={logs.get('losses/anchor_kl', float('nan')):.5f} "
                f"teacher_coef={logs.get('charts/teacher_coef', float('nan')):.4f}")

    def finish_through(limit_it):
        """--async-update: in rollout order, wait for each update in flight up to rollout limit_it, log its scalars
        at its rollout's step and print its line, then write the checkpoints it deferred (resume_point is already
        advanced by the job; decoupled, from the job's snapshot, since later updates may be running). The line ends
        with wait_s (how long the main thread waited for it here) and overlap_s (how long it ran while the main
        thread was collecting: 0 under the serial reference, and for the last update of a run); decoupled, also lag
        (learner version at the update's start minus the version that collected the rollout)."""
        nonlocal last_saved
        while inflight and inflight[0]["it"] <= limit_it:
            e = inflight[0]
            t_w = time.perf_counter()
            try:
                res = e["future"].result()
            except BaseException:
                terminating.set()  # the updates still queued behind it return at once instead of running at exit
                raise
            t_w = time.perf_counter() - t_w
            inflight.popleft()
            nets.release(e["bv"])  # the behaviour copy of this update
            snap = None
            if res is not None:
                stats, j0, j1, snap, start_digest = res
                overlap = 0.0
                for c0, c1 in collect_spans:
                    overlap += max(0.0, min(j1, c1) - max(j0, c0))
                info = e["info"] or {}
                step = info.get("global_step", 0)
                logs = dict(stats.logs)
                for name, value in stats.logs:
                    writer.add_scalar(name, value, step)
                writer.add_scalar("perf/learner_wait_s", t_w, step)
                writer.add_scalar("perf/learner_overlap_s", overlap, step)
                extra = f" wait_s={t_w:.3f} overlap_s={overlap:.3f}"
                if decoupled:
                    lag = (int(e["it"]) - 1) - int(e["bv"])
                    writer.add_scalar("async/policy_lag", lag, step)
                    writer.add_scalar("async/behaviour_version", int(e["bv"]), step)
                    extra += f" lag={lag}"
                if param_digest:
                    extra += f" acting={info.get('acting_digest')} learner_start={start_digest}"
                if learner_uploads:
                    extra += f" learner_inputs_s={float(logs.get('perf/learner_inputs_s', 0.0)):.2f}"
                print_line(info, logs, float(logs.get("perf/update_s", 0.0)), extra=extra)
            for step in e["ckpts"]:
                path = os.path.join(run_dir, f"model_checkpoint_{step}.cleanrl_model")
                with on_device():  # decoupled: later updates may be running
                    if keep_versions:
                        if snap is None:  # skipped by a SIGTERM (which saved the state itself)
                            continue
                        save_snapshot(path, snap)
                    else:
                        save(path, resume_point["completed"], resume_point["global_step"])
                last_saved = step

    def next_acting_version(it_next):
        """The version rollout it_next acts with, and its parameters if they are new (None otherwise)."""
        if refresh_t > 0:  # newest finished update, once refresh_t seconds have passed (not reproducible)
            # one critical section: with Q > 1 an update may finish (and replace the kept copy) at any moment
            v, sd = kept.take_newest(acting_v, lambda: time.perf_counter() - last_refresh[0] >= refresh_t)
            if sd is not None:
                last_refresh[0] = time.perf_counter()
            return v, sd
        v = acting_version(it_next, start_it, queue_q, refresh_k)
        if v == acting_v:
            return v, None
        if keep_versions:
            return v, kept.pop(v)
        # Q = 1: nothing is in flight here, and the new version is the one the learner just finished
        if v != resume_point["completed"]:
            raise RuntimeError(f"acting version {v} != the learner's version {resume_point['completed']}")
        return v, agent.state_dict()

    if args.track:  # CHANGELOG 166: after the argument checks, before the first scalar
        from py_rl.cleanrl.cleanrl import wandb_track
        writer = wandb_track.start(writer, args, opts, run_dir, run_name, start_step=start_step)
        # the run's records (reward weights, run config with the POLYVISION_* vars) in the W&B config
        writer.update_config({k: v for k, v in meta.items() if k.startswith("training_")})
        if wandb_track.live_enabled():  # CHANGELOG 223: live wall-clock Elo run
            writer.live = wandb_track.start_live(args, run_dir, run_name)
    stop_requests = resume_lib.StopRequests(run_dir, on_terminate=_save_on_terminate)
    stopped_early = None
    global_step = start_step
    next_save = int(args.save_frequency)
    ep_ret = np.zeros(G, dtype=np.float64)
    ep_len = np.zeros(G, dtype=np.int64)
    from py_rl.cleanrl.cleanrl import combat_metrics
    metrics = combat_metrics.CombatMetrics()  # ppo.py's per-game charts (CHANGELOG 168)
    # POLYVISION_ELO_ANCHORS: running Elo (CHANGELOG 179); CHANGELOG 228 (opt-in): a league role's pool folder for
    # POLYVISION_ELO_SNAPSHOT_ANCHORS, POLYVISION_ELO_WINDOW_STEPS, POLYVISION_ELO_DETAIL
    elo_log = combat_metrics.EloTracker.from_env(
        pool_dir=role_cfg.pool_dir if role_cfg is not None else None,
        self_alias="main" if role_cfg is not None and role_cfg.role == "main" else None)  # self/ ckpt = pool main_N
    elo_path = os.path.join(run_dir, combat_metrics.ELO_WINDOW_FILE)
    if elo_log is not None and (elo_log.snapshot_dir or elo_log.window_steps or elo_log.detail):
        print(f"[ELO] snapshot anchors {elo_log.snapshot_dir or 'off'}, window steps {elo_log.window_steps or 'off'}, "
              f"detail {'on' if elo_log.detail else 'off'} (CHANGELOG 228)", flush=True)
    if elo_log is not None and args.resume:  # continue the windows across a resume (CHANGELOG 180)
        print(f"[ELO] resumed {elo_log.load(elo_path, step=start_step)} games from {elo_path}", flush=True)
    elo_rate = combat_metrics.EloRate.from_env() if elo_log is not None else None  # CHANGELOG 229
    elo_rate_path = os.path.join(run_dir, combat_metrics.ELO_RATE_FILE)
    if elo_rate is not None:
        n_rate = elo_rate.load(elo_rate_path) if args.resume else 0
        print(f"[ELO] elo/per_hour over the last {elo_rate.hours:g} wall hours (CHANGELOG 229); resumed {n_rate} "
              f"samples", flush=True)
    wall_clock = combat_metrics.WallClock(os.path.join(run_dir, combat_metrics.WALL_CLOCK_FILE))  # CHANGELOG 223
    if args.resume:
        print(f"[TIME] resumed at {wall_clock.resume():.2f} wall hours", flush=True)
    static_shaping = float(os.environ.get("POLYVISION_COMBAT_REWARD_SHAPING_SCALE") or 1.0)
    t_start = time.perf_counter()
    cpu_monitor = training_records.CpuSpeedLimitMonitor().start()  # macOS only; cpu_limit= (CHANGELOG 164)
    last_saved = -1
    prev_ticks = 0
    it = start_it
    lr0 = float(args.learning_rate)
    rng_mark = None  # async_serial: the global RNG states right after the inline update
    shaping_sent = None  # --shaping-scale-schedule: the scale the slots hold (every slot starts at 1.0, unsent)
    while next_save <= global_step:
        next_save += int(args.save_frequency)
    role_next_publish = [((start_step // role_cfg.publish_every) + 1) * role_cfg.publish_every
                         if role_cfg is not None else None]

    def role_step(it_k, step_k):
        """League roles after a rollout (CHANGELOG 190). Main: a frozen copy in the pool every publish_every steps
        (the acting weights). Exploiters: the cycle's rolling score; at >= win_threshold or after cycle_steps, every
        update in flight is finished, the weights are published as <prefix>_c<cycle>, and (always for the main
        exploiter, with reset_prob for the league exploiter) the weights reset, Adam's state is cleared and the acting
        copy takes the reset weights at once."""
        if role_cfg.diversity_every > 0 and (it_k - start_it - 1) % role_cfg.diversity_every == 0:
            for k_, v_ in LR.league_diversity(role_cfg).items():  # CHANGELOG 200-204: league/diversity/*
                writer.add_scalar(k_, v_, step_k)
        if role_cycle is None:
            if step_k >= role_next_publish[0]:
                with on_device():
                    p_ = LR.publish(policy_net.state_dict(), dict(meta, league_published={"step": int(step_k)}),
                                    role_cfg.pool_dir, role_cfg.name_for(step_k, 0))
                if pairing_persist is not None:  # CHANGELOG 200-204: main's table at this snapshot (a record)
                    pairing_persist.save_beside(p_, league_log.tracker.pairs, {"kind": "main", "step": int(step_k)})
                print(f"[LEAGUE] main published {p_}", flush=True)
                if elo_log is not None and elo_log.snapshot_dir:  # CHANGELOG 228: the snapshot's frozen rating
                    print(f"[ELO] rating of {os.path.basename(p_)}: {elo_log.publish_rating(p_, step_k, 'main')}",
                          flush=True)
                while role_next_publish[0] <= step_k:
                    role_next_publish[0] += role_cfg.publish_every
            return
        role_cycle.observe(batch.final_infos)
        writer.add_scalar("league_role/cycle", role_cycle.cycle, step_k)
        writer.add_scalar("league_role/cycle_win_rate", role_cycle.win_rate(), step_k)
        writer.add_scalar("league_role/cycle_games", len(role_cycle.scores), step_k)
        writer.add_scalar("league_role/novelty_games_paid", role_novelty["paid"], step_k)
        writer.add_scalar("league_role/novelty_bonus_sum", role_novelty["total"], step_k)
        writer.add_scalar("league_role/archive_size", len(role_archive), step_k)
        reason = role_cycle.should_publish(step_k)
        if reason is None:
            return
        if async_update:
            finish_through(it_k)  # the agent is stable and nothing is in flight
        name = role_cycle.name()
        rate, games = role_cycle.win_rate(), len(role_cycle.scores)
        with on_device():
            p_ = LR.publish(agent.state_dict(), dict(meta, league_published={"step": int(step_k), "cycle": name,
                                                                             "reason": reason, "win_rate": rate}),
                            role_cfg.pool_dir, name)
        if role_handback is not None:  # CHANGELOG 200-204: this cycle's games against main, for main to read back
            pairing_persist.save_beside(p_, role_handback, {"kind": "vs_main", "role": role_cfg.role, "cycle": name})
            role_handback.rebase(PairingTable())
            role_handback.delta = None
        if elo_log is not None and elo_log.snapshot_dir:  # CHANGELOG 228: the snapshot's frozen rating
            print(f"[ELO] rating of {os.path.basename(p_)}: {elo_log.publish_rating(p_, step_k, role_cfg.role)}",
                  flush=True)
        reset = role_cycle.after_publish(step_k, it_k, p_)
        msg = f"[LEAGUE] {role_cfg.role} published {p_} ({reason}: score {rate:.3f} over {games} games)"
        if reset:
            src, sd = role_reset_weights()
            n_vh = 0
            if role_cfg.reset_critic:  # CHANGELOG 200-204: the value heads come from the exploiter's start
                sd, n_vh = LR.with_start_value_heads(sd, torch.load(role_reset_path, map_location="cpu",
                                                                    weights_only=True))
            with on_device():
                agent.load_state_dict(sd)
                if role_critic_reset_path is not None:
                    privileged_critic.load_state_dict(torch.load(role_critic_reset_path, map_location=device,
                                                                 weights_only=True))
                    guard.flat_updates = 0
                LR.reset_optimizer_state(optimizer)
                if policy_net is not agent:
                    policy_net.load_state_dict(agent.state_dict())  # the acting copy (and this version's behaviour)
            if fault is not None:  # --fault-recovery: the last-good copy predates the reset; the next update retakes it
                fault.forget()
            msg += f"; reset to {src}, Adam state cleared"
            if elo_log is not None and elo_log.snapshot_dir:  # CHANGELOG 228: rate only the new agent
                elo_log.reset_windows()
                elo_log.save(elo_path)
                if elo_rate is not None:  # CHANGELOG 229: the rate of the new agent only
                    elo_rate.samples.clear()
                    elo_rate.first = None
                    elo_rate.save(elo_rate_path)
                msg += "; Elo windows emptied"
            if role_cfg.reset_critic:
                msg += f"; critic reset to the start ({n_vh} value-head tensors" + (
                    ", privileged critic" if role_critic_reset_path is not None else "") + ")"
        if role_cfg.new_param_lr_per_cycle == "cycle" or (role_cfg.new_param_lr_per_cycle == "reset" and reset):
            from py_rl.cleanrl.cleanrl.param_groups import restart_window
            if restart_window(optimizer, it_k):  # the next update (0-based it_k) starts the window again
                msg += "; new-parameter LR window restarted"
        print(msg + f"; cycle {role_cycle.cycle} starts", flush=True)
        writer.add_scalar("league_role/published", 1.0, step_k)
        writer.add_scalar("league_role/reset", float(reset), step_k)

    while global_step < int(args.total_timesteps):
        it += 1
        if rng_mark is not None:
            check_global_rngs_untouched(rng_mark, f"the main thread after the update of iteration {it - 1}")
        if league_latest_dir and (it - start_it - 1) % league_latest_every == 0:
            # --league-latest-every (CHANGELOG 161): the weights this rollout acts with, for the league mix's
            # self-play branch in the shards (the first write is before the first rollout, after --init-from /
            # --resume were applied). Never stops training: the leagues keep the previous file.
            try:
                with on_device():
                    lp = write_latest_weights(league_latest_dir, policy_net.state_dict(), meta)
                    if role_cfg is not None:  # main: the main exploiter's target (CHANGELOG 190)
                        write_latest_weights(role_cfg.main_dir, policy_net.state_dict(), meta)
                print(f"[LEAGUE] latest weights written before rollout {it} (version {acting_v}): {lp}", flush=True)
            except Exception as e:
                print(f"[LEAGUE] warning: could not write the league's latest weights: {e}", flush=True)
        t_it = time.perf_counter()
        rng0 = global_rng_states() if async_serial else None
        acting_digest = None
        if param_digest:
            with on_device():
                acting_digest = params_digest(policy_net.state_dict())
        shaping_now = None
        if shaping_points is not None:
            # CHANGELOG 159: from the global step at this rollout boundary (a resumed run continues the schedule);
            # every slot is at a learner decision with no open row here, so its next reward uses the new scale
            shaping_now = scale_at(shaping_points, global_step, int(args.total_timesteps))
            if shaping_now != shaping_sent:
                n_set = sched.set_shaping_scale(shaping_now)
                print(f"[SHAPING] it={it} step={global_step} scale={shaping_now:.6g} slots={n_set}", flush=True)
                shaping_sent = shaping_now
        if size_cur is not None:  # rollout boundary: every slot at a learner decision, no row open
            cut = size_cur.before_rollout(it)
            ep_ret[cut], ep_len[cut] = 0.0, 0  # their games ended without a result
        cpu0 = time.thread_time()
        batch = sched.collect(policy if stratz is None else stratz.wrap(policy), B_target)
        if stratz is not None:  # strategy z: the pseudo-reward (before GAE), this run's games, the bank reload
            for k, v in stratz.after_collect(batch.store, batch.final_infos).items():
                writer.add_scalar(f"stratz/{k}", v, global_step)
        if role_cfg is not None and batch.final_infos:
            if role_cycle is None:  # main: its games' fingerprints, the exploiters' novelty archive
                LR.append_fingerprints(role_fp_main, batch.final_infos)
            else:
                if (it - start_it - 1) % max(1, role_cfg.archive_reload) == 0 or not len(role_archive):
                    role_archive.clear()
                    role_archive.extend(LR.load_fingerprints(LR.archive_paths(role_cfg, role_fp_path()),
                                                             role_cfg.archive_max))
                # the novelty bonus on each finished game's last row, before GAE (gated by the game's score)
                paid, total = LR.apply_novelty_bonus(
                    batch.store, batch.final_infos,
                    lambda info: LR.novelty_bonus(info, role_archive, role_cfg.novelty_beta, role_cfg.novelty_cap,
                                                  role_cfg.novelty_gate))
                role_novelty["paid"], role_novelty["total"] = paid, total
                LR.append_fingerprints(role_fp_path(), batch.final_infos)
        t_roll = time.perf_counter() - t_it
        cpu_roll = time.thread_time() - cpu0  # the main thread's own CPU (the games run in the shard processes)
        n_legal = batch.store.legal_counts()
        max_legal = int(n_legal.max()) if n_legal.size else 0
        collect_spans.append((t_it, t_it + t_roll))
        if rng0 is not None:
            check_global_rngs_untouched(rng0, f"collect of iteration {it}")
        t_in = time.perf_counter()
        if learner_uploads:  # the host half here (it reads the store the next collect reuses), the uploads later
            host_in = ragged_update_host(batch, args, legal_trim, pad_rows=update_rows, own=True, own_boot=True)
            B_buf, width, B = host_in["B"], host_in["width"], host_in["n"]
            legal_mb = csr_legal_host_nbytes(host_in["legal_csr"]) / 2**20
            vtrace_host = ragged_vtrace_host(batch, B) if vtrace_cfg is not None else None
        else:
            with on_device():  # MPS --async-update: the uploads must not run beside the previous update
                R, boot, gae_fn, groups, B_buf, width, legal_csr, B = ragged_update_inputs(batch, device, args,
                                                                                           legal_trim,
                                                                                           pad_rows=update_rows,
                                                                                           own=async_update)
            legal_mb = legal_csr.nbytes() / 2**20
        if stratz is not None:  # the finished games' z are in the update inputs now
            stratz.prune()
        t_in = time.perf_counter() - t_in
        rollout_step = global_step + B
        a = copy.copy(args)
        a.num_steps, a.num_envs, a.batch_size = B_buf, 1, B_buf
        mb_fn = None
        if mb_mode == "fixed":
            a.minibatch_size = mb_fixed
            mb_fn = fixed_minibatches(B, mb_fixed, args.num_minibatches)
        else:
            a.minibatch_size = minibatch_size_for(B, args.num_minibatches)
        coef_now = 0.0
        if anchor_agent is not None:  # by step, from the step before this rollout (continues after --resume)
            coef_now = teacher_coef_at_step(global_step, int(args.total_timesteps), float(args.teacher_coef),
                                            float(args.teacher_decay_frac), teacher_floor)
        lr_now = None
        if role_cycle is not None:  # exploiter: warmup + decay to the floor inside each cycle (CHANGELOG 190)
            a.anneal_lr = False
            lr_now = role_cycle.lr(lr0, global_step, it, lr_warmup, lr_floor, lr_decay, lr_scale)
        elif args.anneal_lr or lr_custom:  # by step (ppo.py's schedule when every rollout has B_target rows)
            a.anneal_lr = False
            from py_rl.cleanrl.cleanrl.league_roles import lr_at
            # warmup 0, floor 0, scale 1: exactly (1 - step / total) * lr0 as before
            lr_now = lr_at(lr0, it, global_step, int(args.total_timesteps), bool(args.anneal_lr), lr_warmup,
                           lr_floor, lr_scale)
        if lr_now is not None:
            if not async_update:
                set_learning_rate(optimizer, lr_now, it - 1)  # it is 1-based
        elif len(optimizer.param_groups) > 1:  # --new-param-lr-updates: the second group's window, at a constant lr
            lr_now = lr0
            if not async_update:
                set_learning_rate(optimizer, lr_now, it - 1)  # it is 1-based
        if learner_uploads:
            ub = DeferredUpdateBatch(host_in, args, it, rollout_step, agent, minibatch_indices=mb_fn,
                                     vtrace_host=vtrace_host, vtrace_cfg=vtrace_cfg, teacher_coef_now=coef_now)
            host_in = vtrace_host = None  # only the deferred batch holds them (build() frees them once uploaded)
        else:
            ub = UpdateBatch(R=R, boot=boot, it=it, rollout_step=rollout_step, teacher_coef_now=coef_now,
                             behaviour_net=agent, gae_fn=gae_fn, forward_groups=groups, legal_csr=legal_csr,
                             minibatch_indices=mb_fn, real_rows=B if B_buf != B else None)
            if vtrace_cfg is not None:
                with on_device():
                    ub.vtrace_fn = ragged_vtrace_fn(batch, device, args, vtrace_cfg, B, B_buf)
                ub.vtrace_ratio_target = vtrace_cfg["ratio"] == "target"
        ckpt_due = bool(args.save_model and rollout_step >= next_save)
        stats = None
        t_up = time.perf_counter()
        if async_update:
            # the updates up to rollout it - Q (Q = 1: the previous rollout's; logs, line, deferred checkpoints)
            finish_through(wait_through(it, queue_q))
            bv = acting_v  # the parameters that collected this rollout
            with on_device():  # MPS: decoupled, an update may be running while the acting copy is refreshed
                ub.behaviour_net = nets.acquire(bv)  # held until this update is finished
                new_v, new_sd = next_acting_version(it + 1)
                if new_sd is not None:  # the next rollout acts with them (Q = K = 1: one update behind)
                    policy_net = nets.acquire(new_v, new_sd)
                    nets.release(acting_v)
                    acting_v = new_v
                    policy.agent = policy_net
            entry = {"it": it, "bv": bv, "info": {"it": it, "global_step": rollout_step}, "ckpts": []}
            job_kw = {}
            if keep_versions:
                job_kw = {"keep_version": refresh_t > 0 or snapshot_due(it, start_it, refresh_k),
                          "checkpoint": ckpt_due}
            if async_serial:
                from concurrent.futures import Future

                # everything the main thread ran since the collect (update inputs, the previous update's logging and
                # checkpoints, the parameter copies) left the global streams alone too: in threaded mode it overlaps
                # the learner's np.random draws
                check_global_rngs_untouched(rng0, f"the main thread before the update of iteration {it}")
                fut = Future()
                fut.set_result(learner_job(ub, a, lr_now, it, rollout_step, **job_kw))
                rng_mark = global_rng_states()  # checked before the next collect
            elif learner_stream is not None:
                ready = torch.cuda.Event()
                ready.record()
                fut = learner_pool.submit(learner_job, ub, a, lr_now, it, rollout_step, ready, **job_kw)
            else:
                fut = learner_pool.submit(learner_job, ub, a, lr_now, it, rollout_step, **job_kw)
            entry["future"] = fut
            inflight.append(entry)
        else:
            stats = run_ppo_update(state, ub, a)
            if anchor_agent is not None:
                stats.logs.append(("charts/teacher_coef", float(coef_now)))
        t_up = time.perf_counter() - t_up  # async: the wait for the previous update plus the hand-off
        global_step = rollout_step
        if stats is not None:
            for name, value in stats.logs:
                writer.add_scalar(name, value, global_step)
        # episode bookkeeping from the closed rows (raw rewards), per slot in time order
        st = batch.store
        order, off, seg_slots = st.segment_order()
        rew, dn = st.col("reward")[order], st.col("done_next")[order]
        for k, s in enumerate(seg_slots):
            for r, d in zip(rew[off[k]:off[k + 1]], dn[off[k]:off[k + 1]]):
                ep_ret[s] += float(r)
                ep_len[s] += 1
                if d:
                    metrics.add_episode(ep_ret[s], ep_len[s])
                    ep_ret[s], ep_len[s] = 0.0, 0
        metrics.add_games(batch.final_infos)
        games = metrics.games
        if league_log is not None:  # POLYVISION_COMBAT_LEAGUE_MIX: which branch and opponent each game had
            nb, no = league_log.add(batch.final_infos)
            print(f"[LEAGUE] it={it} games={sum(nb.values())} branch={league_log.fmt(nb)} "
                  f"opponent={league_log.fmt(no)} | total branch={league_log.fmt(league_log.branches)} "
                  f"opponent={league_log.fmt(league_log.opponents)}", flush=True)
            for name, value in league_log.tracker.scalars().items():
                writer.add_scalar(name, value, rollout_step)
            if pairing_persist is not None:  # CHANGELOG 200-204: the merged table for the shards and a restart
                if role_handback is not None:
                    LR.observe_handback(role_handback, batch.final_infos, role_cfg.role)
                try:
                    pairing_persist.write(league_log.tracker.pairs)
                except OSError as e:
                    print(f"[LEAGUE] warning: could not write the pairing table: {e}", flush=True)
        wall_hours = wall_clock.hours()
        writer.add_scalar("time/wall_hours", wall_hours, rollout_step)  # CHANGELOG 223
        wall_clock.save()
        if elo_log is not None and elo_log.add(batch.final_infos, step=rollout_step):
            elo_scalars = elo_log.scalars()
            if elo_rate is not None and "elo/estimate" in elo_scalars:  # CHANGELOG 229
                elo_rate.add(wall_hours, elo_scalars["elo/estimate"])
                elo_scalars.update(elo_rate.scalars())
                elo_rate.save(elo_rate_path)
            for name, value in elo_scalars.items():
                writer.add_scalar(name, value, rollout_step)
            elo_log.save(elo_path)
            live = getattr(writer, "live", None)
            if live is not None:
                live.log(elo_scalars, wall_hours, rollout_step)
        if size_cur is not None:
            size_cur.after_rollout(batch.final_infos, writer, rollout_step)
        elapsed = time.perf_counter() - t_start
        sps = int(global_step / max(elapsed, 1e-9))
        sps_now = int(B / max(time.perf_counter() - t_it, 1e-9))
        writer.add_scalar("charts/SPS", sps, global_step)
        cpu_limit = cpu_monitor.latest
        if cpu_limit is not None:
            writer.add_scalar("charts/cpu_speed_limit", cpu_limit, global_step)
        writer.add_scalar("perf/rollout_s", t_roll, global_step)
        writer.add_scalar("perf/update_s" if stats is not None else "perf/main_update_s", t_up, global_step)
        writer.add_scalar("perf/update_inputs_s", t_in, global_step)
        writer.add_scalar("charts/rollout_rows", B, global_step)
        # the effective shaping multiplier this rollout used: the schedule's value times the static scale (folded
        # into the reward weights at env start), or the static scale alone
        writer.add_scalar("charts/shaping_scale", (1.0 if shaping_now is None else shaping_now) * static_shaping,
                          global_step)
        writer.add_scalar("charts/rollout_legal_width", width, global_step)
        writer.add_scalar("charts/max_legal_action_count", max_legal, global_step)
        writer.add_scalar("charts/max_legal_action_fraction", max_legal / float(args.max_legal_actions), global_step)
        writer.add_scalar("perf/rollout_main_cpu_s", cpu_roll, global_step)
        writer.add_scalar("perf/legal_csr_device_mb", legal_mb, global_step)
        for name, value in metrics.scalars().items():
            writer.add_scalar(name, value, global_step)
        if fault is not None:  # cumulative fault counters (CHANGELOG 195)
            for name, value in fault.logs():
                writer.add_scalar(name, value, global_step)
        info = {"it": it, "global_step": global_step, "B": B, "width": width, "sps": sps, "sps_now": sps_now,
                "t_roll": t_roll, "t_in": t_in, "policy_s": batch.stats["seconds_policy"],
                "ticks": batch.stats.get("ticks", 0) - prev_ticks, "games": games, "cpu_limit": cpu_limit}
        if acting_digest is not None:
            info["acting_digest"] = acting_digest
        if stats is not None:
            print_line(info, dict(stats.logs), t_up)
        else:
            inflight[-1]["info"] = info  # printed with the update's scalars when it finishes
        prev_ticks = batch.stats.get("ticks", 0)
        if not async_update:
            resume_point["completed"], resume_point["global_step"] = it, global_step
        if ckpt_due:
            if async_update:
                inflight[-1]["ckpts"].append(global_step)  # written once this rollout's update has finished
            else:
                save(os.path.join(run_dir, f"model_checkpoint_{global_step}.cleanrl_model"), it, global_step)
                last_saved = global_step
            while next_save <= global_step:
                next_save += int(args.save_frequency)
        if role_cfg is not None:  # last: a publish may finish the updates in flight (CHANGELOG 190)
            role_step(it, global_step)
        stop_reason = stop_requests.requested()
        if stop_reason is not None and global_step < int(args.total_timesteps):
            if async_update:
                finish_through(it)  # every update in flight: the resume point is then (it, global_step)
            if args.save_model and last_saved != global_step:
                with on_device():
                    save(os.path.join(run_dir, f"model_checkpoint_{global_step}.cleanrl_model"), it, global_step,
                         stop_reason)
                last_saved = global_step
            print(f"[RESUME] stopped after iteration {it} at step {global_step} ({stop_reason}); continue with "
                  f"--resume {run_dir}", flush=True)
            if stop_reason == "STOP file":
                try:
                    os.remove(stop_requests.stop_file())
                except OSError:
                    pass
            stopped_early = stop_reason
            break
    if async_update:
        finish_through(it)  # the last rollouts' updates (and their deferred checkpoints)
        if rng_mark is not None:
            check_global_rngs_untouched(rng_mark, f"the main thread after the update of iteration {it}")
        if learner_pool is not None:
            learner_pool.shutdown()
    stop_requests.restore()
    if args.save_model and last_saved != global_step:
        save(os.path.join(run_dir, f"model_checkpoint_{global_step}.cleanrl_model"), it, global_step, "final")
    if args.track:
        writer.update_config({"final_global_step": int(global_step), "stopped_early": stopped_early is not None})
    writer.close()
    try:
        for s_i, (paths, kern) in enumerate(batched_path_report(sched)):
            fb = (kern or {}).get("fallback") if isinstance(kern, dict) else None
            fb = fb if isinstance(fb, dict) else {}
            print(f"[RAGGED] batched paths: shard={s_i} "
                  f"champion_states={int(paths.get('champion_slots', {}).get('states', 0))} "
                  f"stacked_snapshot_decisions={int(paths.get('snapshot_pool', {}).get('decisions', 0))} "
                  f"kernel_slots={sum(int(v.get('slots', 0)) for v in fb.values())} "
                  f"kernel_fallbacks={sum(int(v.get('fallback', 0)) for v in fb.values())} "
                  f"champion_gemm_states={int(paths.get('champion_fast', {}).get('gemm_states', 0))} "
                  f"champion_gemm_selftest={paths.get('champion_fast', {}).get('gemm_selftest')} "
                  f"snapshot_selftest_fail={int(paths.get('snapshot_exact', {}).get('selftest_fail', 0))}", flush=True)
    except Exception as exc:  # informational only: never let the report break the shutdown
        print(f"[RAGGED] batched paths unavailable: {exc!r}", flush=True)
    cpu_monitor.stop()
    try:
        sched.close()
    except Exception:
        pass
    if league_latest_dir:  # the shards are gone (CHANGELOG 161); a resume writes it again
        remove_latest_weights(league_latest_dir)
    try:
        if encoder is not None and hasattr(encoder, "wrapper") and hasattr(encoder.wrapper, "close"):
            encoder.wrapper.close()
    except Exception:
        pass
    print(f"[RAGGED] done: global_step={global_step} games={games} run_dir={run_dir}", flush=True)
    if stopped_early is not None:
        import sys
        sys.exit(resume_lib.EXIT_STOPPED_EARLY)
    return run_dir
