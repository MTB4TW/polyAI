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

Not supported here (refused): --async-update, --overlap-rollout, --teacher, --norm-returns, --track, actor mode
dense_debug. --resume works as in ppo.py (resume.py): weights, critic, optimizer, step and iteration, RNG states and
the critic guard are restored, games in progress are not continued (each slot starts a new game, with the episode
counter after the saved one, so no sampler key is reused); the batched structural settings (resume.py
BATCHED_STRUCTURAL_ARGS) must match. --shards S > 1 runs the slots in S shard processes (ShardedRaggedScheduler);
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

import copy
import json
import os
import random
import time
from collections import deque
from types import SimpleNamespace

import numpy as np
import torch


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
    os.environ["POLYVISION_MAX_LEGAL_ACTIONS"] = str(int(args.max_legal_actions))
    P._configure_polybots_engine(args)
    for flag, what in (("async_update", "--async-update"),
                       ("overlap_rollout", "--overlap-rollout"), ("teacher", "--teacher"),
                       ("norm_returns", "--norm-returns"), ("track", "--track"), ("capture_video", "--capture-video")):
        if getattr(args, flag, None):
            raise SystemExit(f"{what} is not supported with --scheduler ragged (M3)")
    args.update_precision = str(args.update_precision).strip().lower()
    args.old_logprob_recompute_mode = str(args.old_logprob_recompute_mode).strip().lower()
    return args


def interface_meta(args, infos, obs_space, act_space) -> dict:
    """ppo.py's action_interface_meta (same keys, same values) from the slots' reset infos."""
    import gymnasium as gym

    from py_rl.cleanrl.cleanrl.obs_normalization import OBS_NORMALIZATION_VERSION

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
        meta["observation_normalization"] = OBS_NORMALIZATION_VERSION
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


def update_rows_for(B_target: int, slots: int) -> int:
    """The largest rollout the drain can give (B_target - 1 closed rows, then at most one more row per slot), so
    --ragged-update-rows -1 pads every update to this constant."""
    return int(B_target) + int(slots)


def minibatch_size_for(B: int, num_minibatches: int) -> int:
    """Minibatch size for a ragged rollout of B rows: ceil(B / num_minibatches), raised until the last (partial)
    minibatch is not a single row (advantage normalisation over one row is NaN)."""
    mb = max(2, -(-int(B) // max(1, int(num_minibatches))))
    while int(B) % mb == 1 and mb < int(B):
        mb += 1
    return min(mb, int(B))


class CSRLegalOnDevice:
    """UpdateBatch.legal_csr for a RolloutStore: the rollout's CSR legal rows (gid, features) uploaded once in
    compact form; `padded(rows, k)` densifies batch rows `rows` (positions in `order`) on the device to exactly
    what RolloutStore.legal_padded / pad_csr give (ids int64, valid bool, features float32, zero past each row's
    count)."""

    def __init__(self, store, order, device, cap: int, features: bool, pad_rows: int = 0):
        order = np.asarray(order, dtype=np.int64)
        start = store.legal_offsets[order]
        self.counts = (store.legal_offsets[order + 1] - start).astype(np.int64)
        gid_np = store.legal_gid[: store.r]
        feats_np = store.legal_feats[: store.r] if (features and store.legal_feats is not None) else None
        if pad_rows:
            # padding rows: one legal entry (gid END_TURN = 0, zero features) after the rollout's entries, selected
            # slot 0, so every invariant holds for them; their outputs are never used (UpdateBatch.real_rows)
            start = np.concatenate([start, np.full(int(pad_rows), store.r, dtype=start.dtype)])
            self.counts = np.concatenate([self.counts, np.ones(int(pad_rows), dtype=np.int64)])
            gid_np = np.concatenate([gid_np, np.zeros(1, dtype=gid_np.dtype)])
            if feats_np is not None:
                feats_np = np.concatenate([feats_np, np.zeros((1, feats_np.shape[1]), dtype=feats_np.dtype)])
        self.cap = int(cap)
        if self.counts.size and int(self.counts.max()) > self.cap:
            raise ValueError(f"a row has {int(self.counts.max())} legal actions > cap {self.cap}")
        self._gid_np = gid_np
        self._start_np = start
        self.device = device
        self._start = torch.as_tensor(start, device=device)
        self._cnt = torch.as_tensor(self.counts, device=device)
        self._gid = torch.as_tensor(np.ascontiguousarray(self._gid_np), device=device).long()
        self._feats = None
        if feats_np is not None:
            self._feats = torch.as_tensor(np.ascontiguousarray(feats_np), device=device)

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
    from pol_env.Tribes.py.batched.scheduler import build_ragged_machine

    return build_ragged_machine(int(opts["slots"]), 0, shard_spec(args, opts))


def build_scheduler(args, opts, legal_trim: int):
    """(scheduler, encoder or None): RaggedScheduler over one in-process shard, or ShardedRaggedScheduler over
    --shards processes."""
    from pol_env.Tribes.py.batched.scheduler import RaggedScheduler, ShardedRaggedScheduler

    S = int(opts.get("shards", 1) or 1)
    if S > 1:
        sched = ShardedRaggedScheduler(int(opts["slots"]), S, shard_spec(args, opts), legal_trim=legal_trim,
                                       max_legal=int(args.max_legal_actions), priv=bool(args.privileged_critic))
        return sched, None
    machine, encoder = build_shard(args, opts)
    sched = RaggedScheduler(machine, legal_trim=legal_trim, max_legal=int(args.max_legal_actions),
                            priv=bool(args.privileged_critic), observe_min=float(opts.get("observe_min", 0.0) or 0.0))
    return sched, encoder


def ragged_update_inputs(batch, device, args, legal_trim: int, dense_legal: bool = False, pad_rows: int = 0):
    """(R, boot, gae_fn, forward_groups, B, width, legal_csr, real_rows) for run_ppo_update from a RaggedBatch: rows
    in segment order (one time-ordered segment per slot) as [B, 1] buffers. Legal rows stay CSR (legal_csr, R holds
    no legal tensors); `width` is the rollout's widest trimmed width (logged only). dense_legal=True (tests and
    diagnostics) also puts the rows densified at `width` into R and returns legal_csr=None (the pre-fix path).

    pad_rows=P > rows: the buffers hold P rows, the rollout's `real_rows` first, then padding rows (zero
    observations, one legal entry, slot 0, reward 0, value 0, their own forward group -1 so the grouped recompute
    skips them); gae_fn gives them zero advantages and returns. B is then P (pass real_rows to UpdateBatch)."""
    from py_rl.cleanrl.cleanrl.gae import compute_gae_ragged

    st = batch.store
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

    t = lambda a, dt=None: torch.as_tensor(np.ascontiguousarray(a), dtype=dt).to(device)  # noqa: E731
    R = {
        "obs": t(col(st.obs[order])).view(B, 1, -1),
        "actions": t(col(st.col("action")[order].astype(np.float32))).view(B, 1),
        "logprobs": t(col(st.col("logprob")[order])).view(B, 1),
        "rewards": t(col(st.col("reward")[order])).view(B, 1),
        "dones": t(col(st.col("done")[order].astype(np.float32))).view(B, 1),
        "values": t(col(st.col("value")[order])).view(B, 1),
        "priv_obs": t(col(st.priv_obs[order])).view(B, 1, -1) if st.priv else None,
        "selected_slots": t(col(st.col("selected_slot")[order].astype(np.int64))).view(B, 1),
        "teacher_slots": None,
        "legal_global_ids": None, "legal_action_valid_mask": None, "legal_action_features": None,
        "action_masks": None,
        "legal_width": [width],
    }
    legal_csr = None
    if dense_legal:
        ids, valid, feats = st.legal_padded(order, width)
        R["legal_global_ids"] = t(ids).view(B, 1, width)
        R["legal_action_valid_mask"] = t(valid).view(B, 1, width)
        if args.actor_mode == "legal_features":
            R["legal_action_features"] = t(feats).view(B, 1, width, -1)
    else:
        legal_csr = CSRLegalOnDevice(st, order, device, cap, features=args.actor_mode == "legal_features",
                                     pad_rows=pad)
    boot = {"next_obs": t(batch.boot_obs), "next_done": t(batch.boot_done.astype(np.float32)),
            "next_priv_obs": t(batch.boot_priv) if batch.boot_priv is not None else None}
    ended = st.col("ended_turn")[order].copy()  # action == END_TURN_GLOBAL_ID, set by RolloutStore.append
    seg_slots_t = torch.as_tensor(seg_slots, dtype=torch.long, device=device)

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

    groups = col(st.col("forward_group_id")[order].astype(np.int64), -1)
    widths = col(np.minimum(st.col("group_width")[order].astype(np.int64), width), legal_trim or cap)
    return R, boot, gae_fn, (groups, widths), B, width, legal_csr, n


def main(ppo_argv, opts):
    from torch.utils.tensorboard import SummaryWriter

    from pol_env.Tribes.py.batched.rng import CounterRng
    from py_rl.cleanrl.cleanrl import resume as resume_lib
    from py_rl.cleanrl.cleanrl.agent_factory import make_agent
    from py_rl.cleanrl.cleanrl.batched_sampler import GumbelSampler, TorchRowPolicy
    from py_rl.cleanrl.cleanrl.init_from import apply_init_from, format_report, load_checkpoint
    from py_rl.cleanrl.cleanrl.obs_normalization import OBS_NORMALIZATION_VERSION
    from py_rl.cleanrl.cleanrl.privileged_critic import privileged_critic_path
    from py_rl.cleanrl.cleanrl.ppo_update import RECOMPUTE_MODES, UpdateBatch, UpdateState, run_ppo_update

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
    if args.old_logprob_recompute_mode not in RECOMPUTE_MODES:
        raise SystemExit(f"--old-logprob-recompute-mode must be one of {RECOMPUTE_MODES}")
    if args.update_precision not in ("fp32", "bf16", "fp16"):
        raise SystemExit("--update-precision must be fp32, bf16 or fp16")
    legal_trim = int(args.trim_legal_padding_multiple) if args.trim_legal_padding else 0
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    run_dir = os.path.join("runs", run_name)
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

    t0 = time.perf_counter()
    sched, encoder = build_scheduler(args, opts, legal_trim)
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
    obs_space, act_space = sched.observation_space, sched.action_space
    print(f"[RAGGED] {int(opts.get('shards', 1) or 1)} shard(s) built and reset in {time.perf_counter() - t0:.1f}s",
          flush=True)

    spaces = SimpleNamespace(single_observation_space=obs_space, single_action_space=act_space)
    agent = make_agent(spaces, network_arch=args.network_arch, actor_mode=args.actor_mode,
                       max_legal_actions=args.max_legal_actions, legal_action_feature_dim=args.legal_action_feature_dim,
                       observation_normalization=OBS_NORMALIZATION_VERSION if args.norm_obs else None).to(device)
    privileged_critic, guard, pc_loaded = None, None, False
    if args.privileged_critic:
        from py_rl.cleanrl.cleanrl.privileged_critic import (PRIVILEGED_CRITIC_VERSION, FlatCriticGuard,
                                                             PrivilegedCritic, load_privileged_critic_for_init)
        privileged_critic = PrivilegedCritic(int(np.prod(obs_space.shape)), norm_obs=bool(args.norm_obs),
                                             value_norm=bool(args.privileged_critic_value_norm)).to(device)
        guard = FlatCriticGuard(int(args.privileged_critic_flat_patience))
        if args.init_from:
            pc_loaded = load_privileged_critic_for_init(privileged_critic, args.init_from, map_location=device)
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
    if privileged_critic is not None:
        meta["privileged_critic"] = PRIVILEGED_CRITIC_VERSION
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
    if update_rows:
        meta["training_batched_scheduler"]["update_rows"] = update_rows
    if resume_state is not None:
        meta["resumed_from"] = {"checkpoint": os.path.basename(resume_checkpoint), "global_step": start_step}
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

    state = UpdateState(agent=agent, optimizer=optimizer, device=device, obs_shape=obs_space.shape,
                        action_shape=act_space.shape, action_n=act_space.n, legal_trim=legal_trim,
                        grad_scaler=scaler, update_autocast_dtype=autocast, non_critic_params=non_critic,
                        profiler=_Prof(), privileged_critic=privileged_critic, privileged_critic_guard=guard)
    policy = TorchRowPolicy(agent, device, GumbelSampler(CounterRng(args.seed)),
                            features=args.actor_mode == "legal_features", per_row=bool(opts.get("per_row")),
                            no_tf32=args.old_logprob_recompute_mode == "grouped",
                            bucket_rows=device.type != "cpu" and args.old_logprob_recompute_mode != "grouped")

    if resume_state is not None:
        agent.load_state_dict(torch.load(resume_checkpoint, map_location=device, weights_only=True))
        if privileged_critic is not None:
            pc_path = privileged_critic_path(resume_checkpoint)
            if not os.path.isfile(pc_path):
                raise SystemExit(f"--resume: {pc_path} is missing")
            privileged_critic.load_state_dict(torch.load(pc_path, map_location=device, weights_only=True))
        optimizer.load_state_dict(resume_state["optimizer"])
        extras = resume_state.get("extras") or {}
        if privileged_critic is not None:
            guard.flat_updates = int(extras.get("privileged_critic_flat_updates", 0))
            state.privileged_critic_reinits = int(extras.get("privileged_critic_reinits", 0))
        resume_lib.restore_rng(resume_state["rng"])

    def resume_extras() -> dict:
        sst = sched.state()
        out = {"batched": resume_lib.batched_resume_opts(opts),
               "scheduler": {"episode": [int(x) for x in sst["episode"]],
                             "decision": [int(x) for x in sst["decision"]]}}
        if privileged_critic is not None:
            out["privileged_critic_flat_updates"] = int(guard.flat_updates)
            out["privileged_critic_reinits"] = int(state.privileged_critic_reinits)
        return out

    def save(path, completed_it, step, reason="periodic"):
        extras = resume_extras()  # first: a failure here must not leave new weights beside an older bundle
        torch.save(agent.state_dict(), path)
        if privileged_critic is not None:
            torch.save(privileged_critic.state_dict(), privileged_critic_path(path))
        with open(path + ".action_interface.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, sort_keys=True, default=str)
        resume_lib.save_resume_bundle(path, global_step=step, iteration=completed_it, optimizer=optimizer, args=args,
                                      extras=extras, reason=reason)
        print(f"checkpoint_saved={path}", flush=True)

    resume_point = {"completed": start_it, "global_step": start_step}

    def _save_on_terminate():
        if args.save_model:
            p = os.path.join(run_dir, f"model_checkpoint_{resume_point['global_step']}.cleanrl_model")
            save(p, resume_point["completed"], resume_point["global_step"], "SIGTERM")
        try:  # shard processes ignore SIGTERM and may owe a tick reply: stop them without talking to them
            if hasattr(sched, "_procs"):
                sched.close(terminate=True)
        except Exception:
            pass

    stop_requests = resume_lib.StopRequests(run_dir, on_terminate=_save_on_terminate)
    stopped_early = None
    global_step = start_step
    next_save = int(args.save_frequency)
    ep_ret = np.zeros(G, dtype=np.float64)
    outcomes = deque(maxlen=100)
    returns = deque(maxlen=100)
    games = 0
    t_start = time.perf_counter()
    last_saved = -1
    prev_ticks = 0
    it = start_it
    lr0 = float(args.learning_rate)
    while next_save <= global_step:
        next_save += int(args.save_frequency)
    while global_step < int(args.total_timesteps):
        it += 1
        t_it = time.perf_counter()
        batch = sched.collect(policy, B_target)
        t_roll = time.perf_counter() - t_it
        t_in = time.perf_counter()
        R, boot, gae_fn, groups, B_buf, width, legal_csr, B = ragged_update_inputs(batch, device, args, legal_trim,
                                                                                   pad_rows=update_rows)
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
        if args.anneal_lr:  # by step (ppo.py's schedule when every rollout has B_target rows)
            a.anneal_lr = False
            optimizer.param_groups[0]["lr"] = (1.0 - global_step / float(args.total_timesteps)) * lr0
        t_up = time.perf_counter()
        stats = run_ppo_update(state, UpdateBatch(R=R, boot=boot, it=it, rollout_step=rollout_step,
                                                  teacher_coef_now=0.0, behaviour_net=agent, gae_fn=gae_fn,
                                                  forward_groups=groups, legal_csr=legal_csr,
                                                  minibatch_indices=mb_fn,
                                                  real_rows=B if B_buf != B else None), a)
        t_up = time.perf_counter() - t_up
        global_step = rollout_step
        for name, value in stats.logs:
            writer.add_scalar(name, value, global_step)
        # episode bookkeeping from the closed rows (raw rewards), per slot in time order
        st = batch.store
        order, off, seg_slots = st.segment_order()
        rew, dn = st.col("reward")[order], st.col("done_next")[order]
        for k, s in enumerate(seg_slots):
            for r, d in zip(rew[off[k]:off[k + 1]], dn[off[k]:off[k + 1]]):
                ep_ret[s] += float(r)
                if d:
                    returns.append(ep_ret[s])
                    ep_ret[s] = 0.0
        for _slot, info in batch.final_infos:
            o = info.get("combat_outcome")
            if o in ("win", "loss", "timeout"):
                outcomes.append(o)
                games += 1
        elapsed = time.perf_counter() - t_start
        sps = int(global_step / max(elapsed, 1e-9))
        sps_now = int(B / max(time.perf_counter() - t_it, 1e-9))
        writer.add_scalar("charts/SPS", sps, global_step)
        writer.add_scalar("perf/rollout_s", t_roll, global_step)
        writer.add_scalar("perf/update_s", t_up, global_step)
        writer.add_scalar("perf/update_inputs_s", t_in, global_step)
        writer.add_scalar("charts/rollout_rows", B, global_step)
        writer.add_scalar("charts/rollout_legal_width", width, global_step)
        writer.add_scalar("perf/legal_csr_device_mb", legal_csr.nbytes() / 2**20, global_step)
        if returns:
            writer.add_scalar("charts/episodic_return_last100", float(np.mean(returns)), global_step)
        if outcomes:
            for o in ("win", "loss", "timeout"):
                writer.add_scalar(f"combat/{o}_rate_last100", outcomes.count(o) / len(outcomes), global_step)
            writer.add_scalar("combat/games_completed", games, global_step)
        logs = dict(stats.logs)
        print(f"[RAGGED] it={it} global_step={global_step} rows={B} width={width} sps={sps} sps_now={sps_now} "
              f"rollout_s={t_roll:.2f} update_s={t_up:.2f} inputs_s={t_in:.2f} "
              f"epochs={int(logs.get('losses/epochs_completed', 0))} policy_s={batch.stats['seconds_policy']:.1f} "
              f"ticks={batch.stats.get('ticks', 0) - prev_ticks} games={games} "
              f"approx_kl={logs.get('losses/approx_kl', float('nan')):.4f} "
              f"recompute_max={logs.get('losses/old_logprob_recompute_max_abs_diff', float('nan')):.2e}",
              flush=True)
        prev_ticks = batch.stats.get("ticks", 0)
        resume_point["completed"], resume_point["global_step"] = it, global_step
        if args.save_model and global_step >= next_save:
            save(os.path.join(run_dir, f"model_checkpoint_{global_step}.cleanrl_model"), it, global_step)
            last_saved = global_step
            while next_save <= global_step:
                next_save += int(args.save_frequency)
        stop_reason = stop_requests.requested()
        if stop_reason is not None and global_step < int(args.total_timesteps):
            if args.save_model and last_saved != global_step:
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
    stop_requests.restore()
    if args.save_model and last_saved != global_step:
        save(os.path.join(run_dir, f"model_checkpoint_{global_step}.cleanrl_model"), it, global_step, "final")
    writer.close()
    try:
        sched.close()
    except Exception:
        pass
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
