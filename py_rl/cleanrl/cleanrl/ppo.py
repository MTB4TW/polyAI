# docs and experiment results can be found at https://docs.cleanrl.dev/rl-algorithms/ppo/#ppopy
import os
import json
import contextlib
import hashlib
import random
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tyro
from torch.distributions.categorical import Categorical
from torch.utils.tensorboard import SummaryWriter

import importlib.util
import sys
from collections import deque

# add repo root (two levels up) so `pol_env` can be imported by name
_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

# try normal import first; fall back to loading by file path if needed
try:
    import pol_env.Tribes.py.register_env as register_env  # adjust if folder name differs
except Exception:
    _fpath = os.path.join(_repo_root, "pol_env", "Tribes", "py", "register_env.py")
    spec = importlib.util.spec_from_file_location("register_env", _fpath)
    register_env = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(register_env)

from pol_env.Tribes.py.register_env import TribesGymWrapper  # adjust if folder name differs
from py_rl.cleanrl.cleanrl.gae import compute_gae, per_turn_discounts
from py_rl.cleanrl.cleanrl.agent_factory import unwrap_policy
from py_rl.cleanrl.cleanrl.init_from import apply_init_from, format_report, load_checkpoint
from py_rl.cleanrl.cleanrl.obs_normalization import OBS_NORMALIZATION_VERSION, ObsNormalizedAgent
from py_rl.cleanrl.cleanrl.privileged_critic import privileged_critic_path
from py_rl.cleanrl.cleanrl import resume as resume_lib
from py_rl.cleanrl.cleanrl.return_normalization import ReturnNormalizer
from py_rl.cleanrl.cleanrl.anchor_kl import anchor_kl, anchor_path, load_anchor
from py_rl.cleanrl.cleanrl.teacher_kickstart import (
    TEACHER_ENV_VAR, TEACHER_SLOT_INFO_KEY, extract_teacher_slots, kickstart_cross_entropy, teacher_coef_at,
    validate_teacher_args,
)
from pol_env.Tribes.py.environment_contract import (
    compute_level_pool_identity,
    environment_compatibility_metadata,
)


def _format_duration(seconds: float) -> str:
    total_seconds = max(0, int(round(seconds)))
    days, remainder = divmod(total_seconds, 86400)
    hours, remainder = divmod(remainder, 3600)
    minutes, secs = divmod(remainder, 60)
    if days > 0:
        return f"{days}d {hours:02d}h {minutes:02d}m"
    if hours > 0:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    return f"{minutes}m {secs:02d}s"

@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    torch_threads: int = 0
    """CPU threads for the learner's PyTorch ops (0 = PyTorch default). Env workers stay single-threaded via OMP_NUM_THREADS."""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    mps: bool = False
    """if toggled and CUDA is not in use, run the learner on the Apple-silicon GPU (MPS backend)"""
    init_from: Optional[str] = None
    """warm start: copy compatible weights from this .cleanrl_model (needs its sidecar); optimizer and schedule start fresh"""
    resume: Optional[str] = None
    """continue a stopped run exactly (resume.py): a checkpoint with its .resume.pt bundle, or the run directory
    (its newest bundle). Weights, optimizer, schedule position, step count, return scale and random state are
    restored and the run keeps writing into the same directory. Stop a run with runs/<run>/STOP or SIGUSR1."""
    init_from_reset: str = "auto"
    """with --init-from: key prefixes to keep freshly initialised ("auto" = critic when the environment version differs, "none", or e.g. "critic.,actor.")"""
    init_from_fold_scalars: bool = True
    """with --init-from: fold the combat legacy-scalar scaling into the copied weights when it differs between checkpoint and run"""
    privileged_critic: bool = False
    """combat only: compute advantages with a separate critic that sees the true, unfogged state
    (env info["privileged_obs"]); the policy and its checkpoint are unchanged. Critic weights go to
    X.cleanrl_model.privileged_critic.pt (training-only)"""
    privileged_critic_value_norm: bool = True
    """with --privileged-critic: the critic predicts standardised returns (PopArt value normalisation); without it
    the critic can saturate and go flat on the raw combat returns"""
    privileged_critic_flat_patience: int = 5
    """with --privileged-critic: act when the critic's predictions have had (almost) no spread (std < 1e-3 while the
    returns' std > 1e-2) for this many updates in a row; 0 disables the check"""
    privileged_critic_flat_action: str = "reinit"
    """with --privileged-critic: what to do about a flat critic: "reinit" (fresh critic weights and optimiser state,
    at most --privileged-critic-max-reinits times, then stop) or "stop" (end the run with an error)"""
    privileged_critic_max_reinits: int = 3
    """with --privileged-critic-flat-action reinit: stop the run instead once the critic has been reset this often"""
    opponent_tribe_aux_coef: float = 0.0
    """combat with POLYVISION_TRIBE_INPUTS=1 and --privileged-critic: > 0 adds the opponent-tribe guess head
    (network_arch gains "+tribe_guess") and trains it with this weight on the cross-entropy to the true tribe, read
    from the privileged observation (a training-only label). Its detached softmax feeds the policy, which can then
    act on a guess before first contact. 0 (default): no head, nothing changes"""
    critic_warmup_steps: int = 0
    """train only the critic head for the first N environment steps (policy, shared trunk and teacher loss frozen);
    for warm starts with a fresh critic, so the policy is not pushed around by an untrained value estimate"""
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "cleanRL"
    """the wandb's project name"""
    wandb_entity: Optional[str] = None
    """the entity (team) of wandb's project"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""
    save_model: bool = False
    """whether to save the trained model to disk at the end of training"""
    model_path: Optional[str] = None
    """optional output path for saved model; defaults to runs/{run_name}/{exp_name}.cleanrl_model"""
    save_frequency: int = 500000
    """checkpoint frequency in environment steps when --save-model is enabled"""

    # Algorithm specific arguments
    # env_id: str = "CartPole-v1"
    env_id: str = "Tribes-v0"
    """the id of the environment"""
    network_arch: str = "mlp"
    """neural network architecture ('mlp', 'spatial_resnet', or experimental 'spatial_resnet_local' / 'spatial_resnet_composed')"""
    total_timesteps: int = 500000
    """total timesteps of the experiments"""
    learning_rate: float = 2.5e-4
    """the learning rate of the optimizer"""
    num_envs: int = 12
    """the number of parallel game environments"""
    num_steps: int = 128
    """the number of steps to run in each environment per policy rollout"""
    async_update: bool = False
    """overlap rollout and update: while the learner updates on rollout k (in a background thread, on its own CUDA
    stream), the envs already collect rollout k+1 with the parameters from before that update. Rollout k+1 is thus
    one update behind the learner (a policy lag of 1); PPO's ratio uses the stored behaviour log-probabilities, so
    the update stays valid. Recorded in the checkpoint metadata (training_async_update)"""
    trim_legal_padding: bool = False
    """feed the network only up to the largest legal-action count of each step (rollout) and minibatch (update),
    rounded up to --trim-legal-padding-multiple, instead of all --max-legal-actions slots. Same distribution,
    log-probabilities equal up to float noise; the checkpoint format is unchanged. Sampling draws from fewer slots,
    so runs differ from untrimmed ones"""
    trim_legal_padding_multiple: int = 32
    """with --trim-legal-padding: round the width up to this multiple (few distinct shapes; MPS recompiles per shape)"""
    shm_privileged_obs: bool = False
    """with --privileged-critic: env workers pass the privileged observation (27 KB per step) through shared memory
    instead of pickling it through their pipe (shared_rows.py); the values are the same"""
    update_precision: str = "fp32"
    """PPO update forward pass: fp32 (default), bf16 or fp16 (autocast; fp16 uses a gradient scaler). Rollout
    inference and the old-logprob check stay fp32. losses/first_minibatch_abs_logratio shows the precision noise"""
    overlap_rollout: bool = False
    """split the envs into two halves and run one half's policy forward while the other half steps
    (double buffering; same buffers, but actions are sampled in two batches, so runs differ from the default)"""
    anneal_lr: bool = True
    """Toggle learning rate annealing for policy and value networks"""
    gamma: float = 0.99
    """the discount factor gamma"""
    gae_lambda: float = 0.95
    """the lambda for the general advantage estimation"""
    gamma_per_turn: bool = False
    """discount only on END_TURN actions, so gamma is a per-turn discount (a game has many actions per turn)"""
    norm_returns: bool = False
    """scale rewards by a running std of discounted returns (VecNormalize-style reward scaling; training only)"""
    norm_obs: bool = False
    """normalise observations by a running mean/std saved with the checkpoint (changes what the network sees)"""
    teacher: Optional[str] = None
    """Phase 1 kickstarting teacher (training only): 'lookahead_visible' = fog-respecting one-step lookahead"""
    teacher_coef: float = 1.0
    """initial weight of the teacher cross-entropy term (used only with --teacher)"""
    teacher_decay_frac: float = 0.5
    """linearly decay --teacher-coef to 0 over this fraction of training (0 = constant)"""
    teacher_disable_after_decay: bool = True
    """once the coefficient reaches 0, stop running the teacher search in the env workers (saves env time)"""
    num_minibatches: int = 4
    """the number of mini-batches"""
    update_epochs: int = 4
    """the K epochs to update the policy"""
    norm_adv: bool = True
    """Toggles advantages normalization"""
    clip_coef: float = 0.2
    """the surrogate clipping coefficient"""
    clip_vloss: bool = True
    """Toggles whether or not to use a clipped loss for the value function, as per the paper."""
    ent_coef: float = 0.01
    """coefficient of the entropy"""
    vf_coef: float = 0.5
    """coefficient of the value function"""
    max_grad_norm: float = 0.5
    """the maximum norm for the gradient clipping"""
    target_kl: Optional[float] = None
    """the target KL divergence threshold"""
    startup_jitter_min_s: float = 0.1
    """minimum randomized startup delay (seconds) before each env launches its JVM"""
    startup_jitter_max_s: float = 2.0
    """maximum randomized startup delay (seconds) before each env launches its JVM"""
    enable_step_diagnostics: bool = False
    """if toggled, compute and log extra per-step wrapper diagnostics (slower)"""
    step_diagnostics_log_every: int = 3
    """log high-frequency step diagnostics every N environment steps (1 = every step)"""
    validate_action_interface: bool = True
    """if toggled, run strict pre-training action-interface validation and fail on any issue"""
    validation_states: int = 10000
    """number of decision states to validate before training starts"""
    validation_seed: int = 12345
    """seed for pre-training action-interface validation"""
    validation_cache_enabled: bool = True
    """reuse a cached successful action-interface validation when interface code/config is unchanged"""
    force_revalidate_action_interface: bool = False
    """force running action-interface validation even if a matching cached result exists"""
    max_illegal_sample_rate: float = 0.0001
    """abort training if illegal_sample_rate exceeds this threshold (0.0001 = 0.01%)"""
    max_fallback_end_turn_rate: float = 0.0001
    """abort training if fallback_end_turn_rate exceeds this threshold (0.0001 = 0.01%)"""
    actor_mode: str = "legal_features"
    """policy actor mode: legal_features (default), legal_only, or dense_debug"""
    max_legal_actions: int = 256
    """fixed legal-action slot tensor length for legal-action actor modes"""
    legal_action_feature_dim: int = int(getattr(TribesGymWrapper, "ACTION_FEATURE_DIM", 42))
    """per-legal-slot feature width for legal_features actor mode"""
    old_logprob_recompute_tol: float = 1e-5
    """absolute tolerance for pre-update old_logprob recomputation invariant"""

    # Saved-game engine (game_store/, docs/game-store.md). Off by default: nothing is recorded.
    game_store: bool = False
    """record finished games and add replay updates on the kept ones after each PPO update"""
    game_store_selector: str = "all"
    """which games to keep, e.g. 'win', 'surprise|win', 'top_return:fraction=0.2' (game_store/registry.py)"""
    game_store_learner: str = "sil"
    """what to learn from them: sil | awr | bc | value | replay_ppo | vtrace, with options as name:key=value"""
    game_store_payload: str = "full"
    """'full' stores training tensors; 'actions' stores only replayable action lists (no replay updates)"""
    game_store_budget_mb: float = 1024.0
    """memory for stored training tensors; past it the lowest-priority games keep only their action list"""
    game_store_max_games: int = 100000
    """most games kept, including action-only ones"""
    game_store_alpha: float = 1.0
    """sampling priority exponent (0 = uniform over stored games)"""
    game_store_half_life: Optional[float] = None
    """priority half-life in games added (None = priorities do not decay with age)"""
    game_store_coef: float = 0.1
    """weight of the replay loss"""
    game_store_updates: int = 4
    """replay gradient steps per iteration"""
    game_store_batch_size: int = 512
    """steps per replay minibatch"""
    game_store_games_per_batch: int = 16
    """games each replay minibatch is drawn from"""
    game_store_min_games: int = 20
    """no replay updates until this many games with tensors are stored"""
    game_store_start_step: int = 0
    """no replay updates before this global step"""
    game_store_obs_dtype: str = "float16"
    """storage precision of observations and legal-action features (float16 or float32)"""
    game_store_dir: Optional[str] = None
    """save the store here at the end of training (default: <run dir>/game_store when --save-model)"""
    game_store_save_every: int = 0
    """also save every N iterations (0 = only at the end)"""
    game_store_load_dir: Optional[str] = None
    """start from games saved by an earlier run"""

    # to be filled in runtime
    batch_size: int = 0
    """the batch size (computed in runtime)"""
    minibatch_size: int = 0
    """the mini-batch size (computed in runtime)"""
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""

def _env_flag_bool(key: str, default: bool = False) -> bool:
    raw = os.environ.get(key, None)
    if raw is None:
        return bool(default)
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def _env_flag_int(key: str, default: int) -> int:
    raw = os.environ.get(key, None)
    if raw is None:
        return int(default)
    try:
        return int(str(raw).strip())
    except Exception:
        return int(default)


class _TimerStats:
    def __init__(self):
        self.total_s = 0.0
        self.count = 0
        self.samples_s = []

    def add(self, duration_s: float):
        if duration_s is None:
            return
        d = float(duration_s)
        if d < 0:
            return
        self.total_s += d
        self.count += 1
        self.samples_s.append(d)

    def summary_ms(self):
        if self.count <= 0:
            return {
                "count": 0,
                "total_ms": 0.0,
                "mean_ms": 0.0,
                "median_ms": 0.0,
                "p95_ms": 0.0,
                "max_ms": 0.0,
            }
        arr = np.asarray(self.samples_s, dtype=np.float64) * 1000.0
        return {
            "count": int(self.count),
            "total_ms": float(self.total_s * 1000.0),
            "mean_ms": float(np.mean(arr)),
            "median_ms": float(np.median(arr)),
            "p95_ms": float(np.percentile(arr, 95)),
            "max_ms": float(np.max(arr)),
        }


class _ScalarStats:
    def __init__(self):
        self.total = 0.0
        self.count = 0
        self.min_v = None
        self.max_v = None
        self.samples = []

    def add(self, value):
        if value is None:
            return
        try:
            v = float(value)
        except Exception:
            return
        self.total += v
        self.count += 1
        self.samples.append(v)
        if self.min_v is None or v < self.min_v:
            self.min_v = v
        if self.max_v is None or v > self.max_v:
            self.max_v = v

    def summary(self):
        if self.count <= 0:
            return {
                "count": 0,
                "mean": 0.0,
                "median": 0.0,
                "p95": 0.0,
                "min": 0.0,
                "max": 0.0,
            }
        arr = np.asarray(self.samples, dtype=np.float64)
        return {
            "count": int(self.count),
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "p95": float(np.percentile(arr, 95)),
            "min": float(self.min_v),
            "max": float(self.max_v),
        }


class SPSProfiler:
    def __init__(self, enabled: bool, every_n_env_steps: int, write_json: bool, output_dir: str):
        self.enabled = bool(enabled)
        self.every_n_env_steps = max(1, int(every_n_env_steps))
        self.write_json = bool(write_json)
        self.output_dir = str(output_dir)
        self.start_perf = time.perf_counter()
        self.last_report_env_step = 0
        self.timers = {}
        self.scalars = {}
        self.env_timer_key_map = {
            "profile_env_step_total_s": "env/step_total",
            "profile_env_step_pre_fast_forward_s": "env/pre_step_fast_forward",
            "profile_env_step_pre_legal_generation_s": "env/pre_legal_action_generation",
            "profile_env_step_action_decode_s": "env/action_decode_canonicalization",
            "profile_env_step_java_apply_s": "env/java_action_apply",
            "profile_env_step_post_fast_forward_s": "env/post_action_fast_forward",
            "profile_env_step_reward_calc_s": "env/reward_calculation",
            "profile_env_step_post_legal_generation_s": "env/post_legal_action_generation",
            "profile_env_step_slot_mask_build_s": "env/legal_action_padding_mask_build",
            "profile_env_step_feature_build_s": "env/legal_action_feature_build",
            "profile_env_step_info_build_s": "env/info_dict_build",
            "profile_env_step_diag_build_s": "env/step_diagnostics_build",
            "profile_env_step_obs_flatten_s": "env/observation_flatten",
            "profile_env_step_sanitize_info_s": "env/info_sanitize",
            "profile_env_step_info_build_scalar_s": "env/info_build_scalar_telemetry",
            "profile_env_step_info_build_diag_counter_s": "env/info_build_diag_counters",
            "profile_env_step_info_build_legal_summary_s": "env/info_build_legal_summary",
            "profile_env_step_info_build_large_payload_s": "env/info_build_large_payload",
            "profile_env_step_info_build_action_repr_s": "env/info_build_action_repr",
            "profile_env_step_info_build_terminal_episode_s": "env/info_build_terminal_episode",
            "profile_env_step_info_build_metric_packaging_s": "env/info_build_metric_packaging",
            "profile_env_step_feature_alloc_zero_fill_s": "env/feature_build_alloc_zero_fill",
            "profile_env_step_feature_mask_construct_s": "env/feature_build_mask_construct",
            "profile_env_step_feature_precompute_s": "env/feature_build_step_precompute",
            "profile_env_step_feature_loop_iteration_s": "env/feature_build_loop_iteration",
            "profile_env_step_feature_gid_decode_s": "env/feature_build_gid_decode",
            "profile_env_step_feature_canonical_lookup_s": "env/feature_build_canonical_lookup",
            "profile_env_step_feature_static_metadata_s": "env/feature_build_static_metadata",
            "profile_env_step_feature_dynamic_state_s": "env/feature_build_dynamic_state",
            "profile_env_step_feature_padding_write_s": "env/feature_build_padding_write",
            "profile_env_step_feature_action_repr_s": "env/feature_build_action_repr",
            "profile_env_step_feature_java_calls_s": "env/feature_build_java_calls",
            "profile_env_step_reward_spt_delta_s": "env/reward_spt_delta",
            "profile_env_step_reward_city_capture_delta_s": "env/reward_city_capture_delta",
            "profile_env_step_reward_fog_calc_s": "env/reward_fog_calculation",
            "profile_env_step_reward_village_reveal_s": "env/reward_village_reveal",
            "profile_env_step_reward_move_village_shaping_s": "env/reward_move_village_shaping",
            "profile_env_step_reward_tactical_diag_s": "env/reward_tactical_diagnostics",
            "profile_env_step_reward_resource_upgrade_checks_s": "env/reward_resource_upgrade_checks",
            "profile_env_step_reward_legal_action_scans_s": "env/reward_legal_action_scans",
            "profile_env_step_reward_board_scans_s": "env/reward_board_scans",
            "profile_env_step_reward_java_calls_s": "env/reward_java_calls",
            "profile_env_step_post_legal_java_fetch_s": "env/post_legal_java_fetch",
            "profile_env_step_post_legal_java_compute_bridge_s": "env/post_legal_java_compute_bridge",
            "profile_env_step_post_legal_java_list_materialize_s": "env/post_legal_java_list_materialize",
            "profile_env_step_post_legal_java_json_parse_s": "env/post_legal_java_json_parse",
            "profile_env_step_post_legal_action_filter_s": "env/post_legal_action_filter",
            "profile_env_step_post_legal_filter_allowed_type_s": "env/post_legal_filter_allowed_type",
            "profile_env_step_post_legal_filter_oob_move_s": "env/post_legal_filter_oob_move",
            "profile_env_step_post_legal_filter_resource_upgrade_s": "env/post_legal_filter_resource_upgrade",
            "profile_env_step_post_legal_filter_city_count_tactical_s": "env/post_legal_filter_city_count_tactical",
            "profile_env_step_post_legal_filter_capture_priority_s": "env/post_legal_filter_capture_priority",
            "profile_env_step_post_legal_filter_move_visible_village_s": "env/post_legal_filter_move_visible_village",
            "profile_env_step_post_legal_filter_closest_reduce_distance_s": "env/post_legal_filter_closest_reduce_distance",
            "profile_env_step_post_legal_filter_early_backtrack_s": "env/post_legal_filter_early_backtrack",
            "profile_env_step_post_legal_filter_board_city_village_scans_s": "env/post_legal_filter_board_city_village_scans",
            "profile_env_step_post_legal_canonicalize_s": "env/post_legal_canonicalize",
            "profile_env_step_post_legal_collision_checks_s": "env/post_legal_collision_checks",
            "profile_env_step_post_legal_id_list_build_s": "env/post_legal_id_list_build",
            "profile_env_step_post_legal_mask_build_s": "env/post_legal_mask_build",
            "profile_env_step_post_legal_diag_build_s": "env/post_legal_diag_build",
            "profile_env_step_post_legal_padding_mask_s": "env/post_legal_padding_mask",
            "profile_env_step_post_legal_feature_build_s": "env/post_legal_feature_build",
            "profile_env_step_post_legal_info_attach_s": "env/post_legal_info_attach",
            "profile_env_step_post_legal_terminal_path_s": "env/post_legal_terminal_path",
            "profile_env_step_java_apply_action_serialize_s": "env/java_apply_action_serialize",
            "profile_env_step_java_apply_call_s": "env/java_apply_call",
            "profile_env_step_java_apply_response_parse_s": "env/java_apply_response_parse",
            "profile_env_step_java_apply_obs_fetch_s": "env/java_apply_obs_fetch",
            "profile_env_step_java_apply_done_fetch_s": "env/java_apply_done_fetch",
            "profile_env_step_java_apply_scores_fetch_s": "env/java_apply_scores_fetch",
            "profile_env_step_java_apply_tick_fetch_s": "env/java_apply_tick_fetch",
            "profile_env_step_java_apply_active_fetch_s": "env/java_apply_active_fetch",
            "profile_env_step_java_apply_spt_compute_s": "env/java_apply_spt_compute",
            "profile_env_step_java_apply_active_check_pre_s": "env/java_apply_active_check_pre",
            "profile_env_step_java_apply_active_check_post_s": "env/java_apply_active_check_post",
            "profile_env_step_java_apply_solo_fast_forward_pre_s": "env/java_apply_solo_fast_forward_pre",
            "profile_env_step_java_apply_solo_fast_forward_post_s": "env/java_apply_solo_fast_forward_post",
            "profile_env_reset_total_s": "env/reset_total",
            "profile_env_reset_java_reset_s": "env/reset_java_reset",
            "profile_env_reset_opening_script_s": "env/reset_opening_script",
            "profile_env_reset_legal_generation_s": "env/reset_legal_action_generation",
            "profile_env_reset_slot_mask_build_s": "env/reset_legal_action_padding_mask_build",
            "profile_env_reset_feature_build_s": "env/reset_legal_action_feature_build",
            "profile_env_reset_info_build_s": "env/reset_info_dict_build",
            "profile_env_reset_obs_flatten_s": "env/reset_observation_flatten",
            "profile_env_reset_sanitize_info_s": "env/reset_info_sanitize",
        }
        self.env_scalar_key_map = {
            "profile_env_step_post_legal_raw_actions_count": "env/post_legal_raw_actions_count",
            "profile_env_step_post_legal_canonical_actions_count": "env/post_legal_canonical_actions_count",
            "profile_env_step_post_legal_allowed_after_base_count": "env/post_legal_allowed_after_base_count",
            "profile_env_step_post_legal_allowed_after_tactical_count": "env/post_legal_allowed_after_tactical_count",
            "profile_env_step_post_legal_allowed_final_count": "env/post_legal_allowed_final_count",
            "profile_env_step_post_legal_raw_action_total_chars": "env/post_legal_raw_action_total_chars",
            "raw_valid_actions": "env/raw_valid_actions",
            "valid_actions": "env/valid_actions",
        }

    def add(self, key: str, duration_s: float):
        if not self.enabled:
            return
        if key not in self.timers:
            self.timers[key] = _TimerStats()
        self.timers[key].add(duration_s)

    def add_scalar(self, key: str, value):
        if not self.enabled:
            return
        if key not in self.scalars:
            self.scalars[key] = _ScalarStats()
        self.scalars[key].add(value)

    def ingest_env_profile_infos(self, infos, num_envs: int):
        if not self.enabled or infos is None:
            return
        for info_key, timer_key in self.env_timer_key_map.items():
            vals = _extract_vector_field(infos, info_key, num_envs, default_value=None)
            for v in vals:
                if v is None:
                    continue
                try:
                    self.add(timer_key, float(v))
                except Exception:
                    continue
        for info_key, scalar_key in self.env_scalar_key_map.items():
            vals = _extract_vector_field(infos, info_key, num_envs, default_value=None)
            for v in vals:
                if v is None:
                    continue
                self.add_scalar(scalar_key, v)

    def maybe_report(self, global_step: int, num_envs: int):
        if not self.enabled:
            return
        env_step = int(global_step // max(1, int(num_envs)))
        if (env_step - self.last_report_env_step) < self.every_n_env_steps:
            return
        self.last_report_env_step = env_step
        elapsed = max(1e-9, time.perf_counter() - self.start_perf)
        sps = float(global_step) / elapsed
        env_total = self.timers.get("env/step_total")
        env_total_ms = env_total.summary_ms()["mean_ms"] if env_total is not None else 0.0
        env_step_wall = self.timers.get("trainer/envs_step_wall")
        env_step_wall_ms = env_step_wall.summary_ms()["mean_ms"] if env_step_wall is not None else 0.0
        print(
            "[SPS_PROFILE] "
            f"global_step={global_step} env_steps={env_step} sps={sps:.2f} "
            f"mean_env_step_wall_ms={env_step_wall_ms:.3f} "
            f"mean_env_internal_step_ms_per_env={env_total_ms:.3f}"
        )

    def build_summary(self, global_step: int):
        elapsed = max(1e-9, time.perf_counter() - self.start_perf)
        out = {
            "global_step": int(global_step),
            "total_wall_s": float(elapsed),
            "sps": float(global_step / elapsed),
            "timers": {},
            "scalars": {},
        }
        for k, v in sorted(self.timers.items()):
            out["timers"][k] = v.summary_ms()
        for k, v in sorted(self.scalars.items()):
            out["scalars"][k] = v.summary()
        wall_total = float(elapsed)
        for k, stats in out["timers"].items():
            stats["pct_of_wall"] = float((stats["total_ms"] / 1000.0) / wall_total * 100.0) if wall_total > 0 else 0.0
        env_total_ms = out["timers"].get("env/step_total", {}).get("total_ms", 0.0)
        if env_total_ms > 0:
            for k, stats in out["timers"].items():
                if k.startswith("env/"):
                    stats["pct_of_env_step_total"] = float(stats["total_ms"] / env_total_ms * 100.0)
        return out


# Combat on polybots-engine (POLYVISION_ENGINE=polybots): gym.make loads the env's module itself in each worker.
POLYBOTS_ENV_ID = "PolybotsCombat-v0"


def _gym_make_id(env_id):
    return f"pol_env.Tribes.py.polybots_env:{POLYBOTS_ENV_ID}" if env_id == POLYBOTS_ENV_ID else env_id


def _polybots_interface_from_init(args):
    """POLYVISION_ENGINE=polybots with --init-from: the env takes the init checkpoint's interface (unit status, the
    wrapper rules it trained without, its extra actions), set before any worker starts its wrapper. With --resume:
    the resumed checkpoint's own interface, so a restart with a clean environment (launch.sh resume after a Spot
    eviction) encodes what the run trained on, unit status it added included (CHANGELOG 115). On Tribes these stay
    whatever the environment says, as before."""
    if str(os.environ.get("POLYVISION_ENGINE", "") or "").strip().lower() != "polybots":
        return None
    from pol_env.Tribes.py.environment_contract import (
        COMBAT_EXTRA_ACTIONS_ENV_VAR, COMBAT_RULES_OFF_ENV_VAR, MONUMENTS_ENV_VAR, POLYBOTS_EXTRA_ENV_VAR,
        TRIBE_INPUTS_ENV_VAR, UNIT_STATUS_ENV_VAR, read_checkpoint_metadata,
    )
    from pol_env.Tribes.py.polybots_env import use_checkpoint_interface

    if getattr(args, "resume", None) and not args.init_from:  # both: refused below (exclusive)
        checkpoint = resume_lib.find_resume_checkpoint(args.resume)
        return use_checkpoint_interface(read_checkpoint_metadata(checkpoint), source="resumed checkpoint")
    if not args.init_from:
        return None
    # POLYVISION_UNIT_STATUS=1 (CHANGELOG 115) and POLYVISION_TRIBE_INPUTS=1 (CHANGELOG 123) may be added to a
    # checkpoint without them: zero-weight inputs.
    return use_checkpoint_interface(read_checkpoint_metadata(args.init_from), source="--init-from checkpoint",
                                    growable=(UNIT_STATUS_ENV_VAR, POLYBOTS_EXTRA_ENV_VAR, COMBAT_RULES_OFF_ENV_VAR,
                                              COMBAT_EXTRA_ACTIONS_ENV_VAR, MONUMENTS_ENV_VAR,  # CHANGELOG 121
                                              TRIBE_INPUTS_ENV_VAR))


def _configure_polybots_engine(args):
    """POLYVISION_ENGINE=polybots: train combat on polybots-engine (pol_env/Tribes/py/polybots_env.py) instead of
    the Tribes engine. Tribes stays the default; nothing changes unless the variable is set."""
    if str(os.environ.get("POLYVISION_ENGINE", "") or "").strip().lower() in ("", "tribes"):
        return False
    from pol_env.Tribes.py.polybots_env import combat_mode_enabled, polybots_enabled

    if not polybots_enabled():
        return False
    if not combat_mode_enabled():
        raise SystemExit("POLYVISION_ENGINE=polybots is combat-only: set POLYVISION_COMBAT_MODE=1 / POLYVISION_PHASE=2")
    if args.actor_mode == "dense_debug":
        raise SystemExit("POLYVISION_ENGINE=polybots supports --actor-mode legal_only and legal_features")
    if args.teacher and anchor_path(args.teacher) is None:
        raise SystemExit("--teacher searches the Tribes engine's game; it is not available with POLYVISION_ENGINE=polybots "
                         "(--teacher checkpoint:PATH, a frozen anchor policy, is)")
    if args.capture_video:
        raise SystemExit("--capture-video is not available with POLYVISION_ENGINE=polybots")
    args.env_id = POLYBOTS_ENV_ID
    if args.validate_action_interface:
        # The validator samples the Tribes engine's own states; the polybots env encodes with the same wrapper code.
        print("[POLYBOTS] skipping --validate-action-interface (it validates the Tribes engine)")
        args.validate_action_interface = False
    if os.environ.get("POLYVISION_POLYBOTS_ENGINE_MODULE", "").strip() == "tools.kevinz_bot.engine":
        print(f"[POLYBOTS] combat on kevinz917's engine-rs (rules version 123, Bardur only): env {POLYBOTS_ENV_ID}")
    else:
        print(f"[POLYBOTS] combat on polybots-engine (rules version 124): env {POLYBOTS_ENV_ID}")
    return True


def make_env(env_id, idx, capture_video, run_name, startup_jitter_min_s=0.1, startup_jitter_max_s=2.0):
    env_id = _gym_make_id(env_id)

    def thunk():
        # Spread out JVM launches to avoid a process-creation boot storm.
        startup_delay = random.uniform(startup_jitter_min_s, startup_jitter_max_s)
        time.sleep(startup_delay)
        if capture_video and idx == 0:
            env = gym.make(env_id, render_mode="rgb_array")
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        else:
            env = gym.make(env_id)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        if _compact_legal_info_enabled():
            env = CompactLegalInfoWrapper(env)
        from py_rl.cleanrl.cleanrl.shared_rows import SharedInfoRowWrapper, shared_privileged_obs_enabled
        if shared_privileged_obs_enabled():
            from pol_env.Tribes.py.environment_contract import PRIVILEGED_OBS_INFO_KEY
            env = SharedInfoRowWrapper(env, PRIVILEGED_OBS_INFO_KEY)
        return env

    return thunk


# Info key carrying (legal_global_ids[:n], legal_action_features[:n]) for the n valid legal slots.
COMPACT_LEGAL_INFO_KEY = "legal_compact"
_PADDED_LEGAL_INFO_KEYS = ("legal_global_ids_padded", "legal_action_valid_mask", "legal_action_features_padded")


def _compact_legal_info_enabled():
    """POLYVISION_COMPACT_LEGAL_INFO (default 1): send only valid legal rows through the vector-env pipe."""
    raw = str(os.environ.get("POLYVISION_COMPACT_LEGAL_INFO", "1")).strip().lower()
    return raw not in ("0", "false", "no", "off")


def compact_legal_info(info):
    """Replace the padded legal tensors in one env's info with only their valid rows.

    The environment writes the n valid legal slots first and leaves every padding slot zero, so the padded
    tensors are fully determined by (ids[:n], features[:n], slot count). Any info that does not have exactly
    that layout (including a padding row holding -0.0) is returned unchanged and travels padded as before.
    `expand_compact_legal_rows` rebuilds the padded arrays bit for bit.
    """
    if not isinstance(info, dict) or any(k not in info for k in _PADDED_LEGAL_INFO_KEYS):
        return info
    ids = info["legal_global_ids_padded"]
    valid = info["legal_action_valid_mask"]
    feats = info["legal_action_features_padded"]
    if not all(isinstance(a, np.ndarray) for a in (ids, valid, feats)):
        return info
    if (
        ids.ndim != 1 or valid.shape != ids.shape or valid.dtype != np.bool_
        or feats.ndim != 2 or feats.shape[0] != ids.shape[0] or feats.dtype != np.float32
    ):
        return info
    n = int(np.count_nonzero(valid))
    if not valid[:n].all() or ids[n:].any():
        return info
    pad = feats[n:]
    if pad.any() or np.signbit(pad).any():
        return info
    out = {k: v for k, v in info.items() if k not in _PADDED_LEGAL_INFO_KEYS}
    # A tuple (not an ndarray) so Gymnasium stores it in an object array despite the per-env row count.
    out[COMPACT_LEGAL_INFO_KEY] = (ids[:n].copy(), feats[:n].copy(), int(ids.shape[0]))
    return out


def expand_compact_legal_rows(compact):
    """Inverse of compact_legal_info for one env: returns (ids_padded, valid_mask, features_padded)."""
    ids_n, feats_n, slots = compact
    ids_n = np.asarray(ids_n)
    feats_n = np.asarray(feats_n)
    n = int(ids_n.shape[0])
    ids = np.zeros((int(slots),), dtype=ids_n.dtype)
    ids[:n] = ids_n
    valid = np.zeros((int(slots),), dtype=np.bool_)
    valid[:n] = True
    feats = np.zeros((int(slots), int(feats_n.shape[1])), dtype=feats_n.dtype)
    feats[:n] = feats_n
    return ids, valid, feats


def _all_compact_legal_rows(infos, num_envs):
    """The per-env compact legal rows when every env sent them, else None (mixed or padded infos)."""
    if not isinstance(infos, dict) or COMPACT_LEGAL_INFO_KEY not in infos:
        return None
    rows = infos[COMPACT_LEGAL_INFO_KEY]
    present = infos.get("_" + COMPACT_LEGAL_INFO_KEY, None)
    if len(rows) != num_envs or (present is not None and not np.asarray(present, dtype=bool).all()):
        return None
    return rows


def _restore_padded_legal_infos(infos, num_envs):
    """Return infos with the padded legal keys rebuilt from compact rows, exactly as Gymnasium would have
    batched them had every env sent padded tensors. Infos without compact rows are returned unchanged.
    An env whose info fell back to padded tensors (see compact_legal_info) keeps its padded row."""
    if not isinstance(infos, dict) or COMPACT_LEGAL_INFO_KEY not in infos:
        return infos
    rows = infos[COMPACT_LEGAL_INFO_KEY]
    present = infos.get("_" + COMPACT_LEGAL_INFO_KEY, None)
    present = np.ones(num_envs, dtype=bool) if present is None else np.asarray(present, dtype=bool).reshape(-1)
    template = next(expand_compact_legal_rows(rows[i]) for i in range(num_envs) if i < len(present) and present[i])
    per_env = []
    masks = {k: np.zeros(num_envs, dtype=np.bool_) for k in _PADDED_LEGAL_INFO_KEYS}
    for i in range(num_envs):
        if i < len(present) and present[i]:
            per_env.append(expand_compact_legal_rows(rows[i]))
            for k in _PADDED_LEGAL_INFO_KEYS:
                masks[k][i] = True
            continue
        row = []
        for j, k in enumerate(_PADDED_LEGAL_INFO_KEYS):
            if k in infos:
                # This env sent padded tensors (its compaction fell back) or none: keep Gymnasium's row and mask.
                row.append(np.asarray(infos[k][i]))
                masks[k][i] = bool(np.asarray(infos.get("_" + k, np.ones(num_envs, dtype=bool)))[i])
            else:
                row.append(np.zeros_like(template[j]))
        per_env.append(tuple(row))
    out = dict(infos)
    for j, key in enumerate(_PADDED_LEGAL_INFO_KEYS):
        out[key] = np.stack([row[j] for row in per_env])
        out["_" + key] = masks[key]
    return out


class CompactLegalInfoWrapper(gym.Wrapper):
    """Applies compact_legal_info to every reset/step info inside the vector-env worker process."""

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return obs, compact_legal_info(info)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, reward, terminated, truncated, compact_legal_info(info)


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class Agent(nn.Module):
    def __init__(
        self,
        envs,
        actor_mode: str = "legal_features",
        max_legal_actions: int = 256,
        legal_action_feature_dim: int = int(getattr(TribesGymWrapper, "ACTION_FEATURE_DIM", 42)),
    ):
        super().__init__()
        self.actor_mode = str(actor_mode).strip().lower()
        if self.actor_mode not in ("legal_only", "legal_features", "dense_debug"):
            raise ValueError(f"Unsupported actor_mode={actor_mode}. Expected legal_only, legal_features, or dense_debug.")
        self.max_legal_actions = int(max_legal_actions)
        self.legal_action_feature_dim = int(legal_action_feature_dim)
        self.critic = nn.Sequential(
            layer_init(nn.Linear(np.array(envs.single_observation_space.shape).prod(), 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0),
        )
        if self.actor_mode == "dense_debug":
            self.actor = nn.Sequential(
                layer_init(nn.Linear(np.array(envs.single_observation_space.shape).prod(), 64)),
                nn.Tanh(),
                layer_init(nn.Linear(64, 64)),
                nn.Tanh(),
                layer_init(nn.Linear(64, envs.single_action_space.n), std=0.01),
            )
            self.state_encoder = None
            self.action_embedding = None
        else:
            self.state_encoder = nn.Sequential(
                layer_init(nn.Linear(np.array(envs.single_observation_space.shape).prod(), 64)),
                nn.Tanh(),
                layer_init(nn.Linear(64, 64)),
                nn.Tanh(),
            )
            self.action_embedding = nn.Embedding(envs.single_action_space.n, 64)
            nn.init.normal_(self.action_embedding.weight, mean=0.0, std=0.02)
            self.actor = None
            if self.actor_mode == "legal_features":
                self.action_feature_encoder = nn.Sequential(
                    layer_init(nn.Linear(self.legal_action_feature_dim, 32)),
                    nn.Tanh(),
                    layer_init(nn.Linear(32, 32)),
                    nn.Tanh(),
                )
                self.action_scorer = nn.Sequential(
                    layer_init(nn.Linear(64 + 64 + 32, 64)),
                    nn.Tanh(),
                    layer_init(nn.Linear(64, 1), std=0.01),
                )
            else:
                self.action_feature_encoder = None
                self.action_scorer = None

    def get_value(self, x):
        return self.critic(x)

    def get_action_distribution(
        self,
        x,
        action_mask=None,
        legal_global_ids=None,
        legal_action_valid_mask=None,
        legal_action_features=None,
    ):
        """Return the authoritative policy distribution used by training and evaluation."""
        if self.actor_mode == "dense_debug":
            logits = self.actor(x)
            if action_mask is not None:
                logits = logits.masked_fill(action_mask <= 0, -1e8)
            return Categorical(logits=logits)

        if legal_global_ids is None or legal_action_valid_mask is None:
            raise RuntimeError("legal_only actor_mode requires legal_global_ids and legal_action_valid_mask.")
        if legal_global_ids.ndim != 2 or legal_action_valid_mask.ndim != 2:
            raise RuntimeError("legal tensors must be rank-2: [batch, max_legal_actions].")
        if legal_global_ids.shape != legal_action_valid_mask.shape:
            raise RuntimeError(
                f"legal tensor shape mismatch: ids={tuple(legal_global_ids.shape)} "
                f"mask={tuple(legal_action_valid_mask.shape)}"
            )

        h = self.state_encoder(x)
        legal_ids = legal_global_ids.long()
        valid = legal_action_valid_mask.bool()
        legal_emb = self.action_embedding(legal_ids)
        if self.actor_mode == "legal_only":
            logits = torch.einsum("bd,bkd->bk", h, legal_emb)
        else:
            if legal_action_features is None:
                raise RuntimeError("legal_features actor_mode requires legal_action_features.")
            if legal_action_features.ndim != 3:
                raise RuntimeError("legal_action_features must be rank-3: [batch, max_legal_actions, feature_dim].")
            if legal_action_features.shape[:2] != legal_ids.shape:
                raise RuntimeError(
                    f"legal_action_features shape mismatch: got={tuple(legal_action_features.shape)} "
                    f"expected_prefix=({legal_ids.shape[0]}, {legal_ids.shape[1]})"
                )
            if int(legal_action_features.shape[2]) != int(self.legal_action_feature_dim):
                raise RuntimeError(
                    f"legal_action_features last dim mismatch: got={legal_action_features.shape[2]} "
                    f"expected={self.legal_action_feature_dim}"
                )
            feat_emb = self.action_feature_encoder(legal_action_features.float())
            repeated_state = h.unsqueeze(1).expand(-1, legal_ids.shape[1], -1)
            logits = self.action_scorer(torch.cat([repeated_state, legal_emb, feat_emb], dim=-1)).squeeze(-1)
        return Categorical(logits=logits.masked_fill(~valid, -1e8))

    def get_action_and_value(
        self,
        x,
        action=None,
        action_mask=None,
        legal_global_ids=None,
        legal_action_valid_mask=None,
        legal_action_features=None,
        selected_slot=None,
        return_distribution=False,
    ):
        """return_distribution=True appends the policy distribution (over legal slots) as a sixth value."""
        if self.actor_mode == "dense_debug":
            probs = self.get_action_distribution(x, action_mask=action_mask)
            if action is None:
                action = probs.sample()
            out = (action, None, probs.log_prob(action), probs.entropy(), self.critic(x))
            return out + (probs,) if return_distribution else out

        if legal_global_ids is None or legal_action_valid_mask is None:
            raise RuntimeError("legal_only actor_mode requires legal_global_ids and legal_action_valid_mask.")
        if legal_global_ids.ndim != 2 or legal_action_valid_mask.ndim != 2:
            raise RuntimeError("legal tensors must be rank-2: [batch, max_legal_actions].")
        if legal_global_ids.shape != legal_action_valid_mask.shape:
            raise RuntimeError(
                f"legal tensor shape mismatch: ids={tuple(legal_global_ids.shape)} "
                f"mask={tuple(legal_action_valid_mask.shape)}"
            )

        legal_ids = legal_global_ids.long()
        valid = legal_action_valid_mask.bool()
        probs = self.get_action_distribution(
            x,
            legal_global_ids=legal_global_ids,
            legal_action_valid_mask=legal_action_valid_mask,
            legal_action_features=legal_action_features,
        )

        if selected_slot is None:
            selected_slot = probs.sample()
        else:
            selected_slot = selected_slot.long()
        if selected_slot.ndim != 1:
            selected_slot = selected_slot.view(-1)
        batch_n = legal_ids.shape[0]
        if selected_slot.shape[0] != batch_n:
            raise RuntimeError(
                f"selected_slot batch mismatch: got {selected_slot.shape[0]}, expected {batch_n}"
            )
        if torch.any(selected_slot < 0) or torch.any(selected_slot >= legal_ids.shape[1]):
            raise RuntimeError("selected_slot out of range for legal slot tensor.")
        slot_valid = valid.gather(1, selected_slot.unsqueeze(1)).squeeze(1)
        if not torch.all(slot_valid):
            raise RuntimeError("selected_slot points to invalid/padded legal slot.")

        selected_global_id = legal_ids.gather(1, selected_slot.unsqueeze(1)).squeeze(1)
        out = (selected_global_id, selected_slot, probs.log_prob(selected_slot), probs.entropy(), self.critic(x))
        return out + (probs,) if return_distribution else out


def _extract_vector_action_mask(infos, num_envs, action_dim, device):
    """Extracts action masks from vectorized infos dict.

    Returns a tensor of shape [num_envs, action_dim] with 1.0 for valid actions and 0.0 for invalid.
    Falls back to all-ones if mask is unavailable.
    """
    mask = np.ones((num_envs, action_dim), dtype=np.float32)
    infos = _restore_padded_legal_infos(infos, num_envs)
    if infos is not None and "action_mask" in infos:
        raw_mask = infos["action_mask"]
        valid_mask = infos.get("_action_mask", None)
        if valid_mask is None:
            arr = np.asarray(raw_mask, dtype=np.float32)
            if arr.ndim == 1:
                arr = np.tile(arr, (num_envs, 1))
            if arr.shape[0] == num_envs and arr.shape[1] == action_dim:
                mask = arr
        else:
            arr = np.asarray(raw_mask, dtype=np.float32)
            vmask = np.asarray(valid_mask, dtype=bool)
            if arr.ndim == 2 and vmask.ndim == 1 and len(vmask) == num_envs:
                for i in range(num_envs):
                    if vmask[i]:
                        mask[i] = arr[i]
    elif infos is not None and "legal_global_ids_padded" in infos and "legal_action_valid_mask" in infos:
        mask = np.zeros((num_envs, action_dim), dtype=np.float32)
        raw_ids = infos["legal_global_ids_padded"]
        raw_valid = infos["legal_action_valid_mask"]
        ids_present = infos.get("_legal_global_ids_padded", None)
        valid_present = infos.get("_legal_action_valid_mask", None)

        def _fill_from_padded(row, ids_like, valid_like):
            ids_arr = np.asarray(ids_like, dtype=np.int64).reshape(-1)
            valid_arr = np.asarray(valid_like, dtype=bool).reshape(-1)
            if ids_arr.shape[0] != valid_arr.shape[0]:
                return
            ids_arr = ids_arr[valid_arr]
            for gid in ids_arr:
                g = int(gid)
                if 0 <= g < action_dim:
                    row[g] = 1.0

        try:
            if ids_present is None or valid_present is None:
                for i in range(num_envs):
                    _fill_from_padded(mask[i], raw_ids[i], raw_valid[i])
            else:
                ip = np.asarray(ids_present, dtype=bool).reshape(-1)
                vp = np.asarray(valid_present, dtype=bool).reshape(-1)
                for i in range(num_envs):
                    if i < len(ip) and i < len(vp) and ip[i] and vp[i]:
                        _fill_from_padded(mask[i], raw_ids[i], raw_valid[i])
                    else:
                        mask[i] = 1.0
        except Exception:
            mask = np.ones((num_envs, action_dim), dtype=np.float32)
    elif infos is not None and "legal_global_ids" in infos:
        # Fast path: each env returns sparse legal global IDs; rebuild dense mask locally.
        mask = np.zeros((num_envs, action_dim), dtype=np.float32)
        raw_ids = infos["legal_global_ids"]
        valid_mask = infos.get("_legal_global_ids", None)

        def _fill_from_ids(row, ids_like):
            try:
                ids_arr = np.asarray(ids_like).reshape(-1)
            except Exception:
                ids_arr = np.asarray([], dtype=np.int64)
            for gid in ids_arr:
                try:
                    g = int(gid)
                except Exception:
                    continue
                if 0 <= g < action_dim:
                    row[g] = 1.0

        try:
            if valid_mask is None:
                if len(raw_ids) == num_envs:
                    for i in range(num_envs):
                        _fill_from_ids(mask[i], raw_ids[i])
                else:
                    # Broadcast singleton payload if needed.
                    for i in range(num_envs):
                        _fill_from_ids(mask[i], raw_ids)
            else:
                vmask = np.asarray(valid_mask, dtype=bool)
                if len(vmask) == num_envs and len(raw_ids) == num_envs:
                    for i in range(num_envs):
                        if vmask[i]:
                            _fill_from_ids(mask[i], raw_ids[i])
                        else:
                            mask[i] = 1.0
        except Exception:
            # Keep robust fallback behavior.
            mask = np.ones((num_envs, action_dim), dtype=np.float32)
    return torch.tensor(mask, dtype=torch.float32, device=device)


def _extract_action_mask_from_info_dict(info, action_dim):
    """Single-env mask extraction for validator; supports dense and sparse formats."""
    if not isinstance(info, dict):
        return None
    if "action_mask" in info:
        arr = np.asarray(info.get("action_mask", None), dtype=np.float32)
        if arr.ndim == 1 and arr.shape[0] == action_dim:
            return arr
    if "legal_global_ids_padded" in info and "legal_action_valid_mask" in info:
        mask = np.zeros((action_dim,), dtype=np.float32)
        try:
            ids_arr = np.asarray(info.get("legal_global_ids_padded", []), dtype=np.int64).reshape(-1)
            valid_arr = np.asarray(info.get("legal_action_valid_mask", []), dtype=bool).reshape(-1)
            if ids_arr.shape[0] != valid_arr.shape[0]:
                return None
            valid_ids = ids_arr[valid_arr]
        except Exception:
            return None
        if valid_ids.size > 0 and np.unique(valid_ids).size != valid_ids.size:
            raise RuntimeError("Validator failed: duplicate IDs in valid legal_global_ids_padded.")
        for gid in valid_ids:
            g = int(gid)
            if 0 <= g < action_dim:
                mask[g] = 1.0
        return mask
    if "legal_global_ids" in info:
        mask = np.zeros((action_dim,), dtype=np.float32)
        try:
            ids_arr = np.asarray(info.get("legal_global_ids", [])).reshape(-1)
        except Exception:
            ids_arr = np.asarray([], dtype=np.int64)
        for gid in ids_arr:
            try:
                g = int(gid)
            except Exception:
                continue
            if 0 <= g < action_dim:
                mask[g] = 1.0
        return mask
    return None


def legal_width(valid_mask) -> int:
    """Slots up to and including the last valid one in any row (at least 1): the columns a trimmed batch keeps."""
    valid = np.asarray(valid_mask, dtype=bool)
    if valid.ndim != 2 or valid.shape[1] == 0 or not valid.any():
        return 1
    return int(valid.shape[1] - np.argmax(valid[:, ::-1].any(axis=0)))


def legal_widths_per_row(valid_mask: torch.Tensor) -> np.ndarray:
    """Per row: index of the last valid slot + 1 (0 for a row without one), as a numpy array on the CPU."""
    k = valid_mask.shape[1]
    pos = torch.arange(1, k + 1, device=valid_mask.device).expand_as(valid_mask)
    return (pos * valid_mask.bool()).max(dim=1).values.cpu().numpy()


def round_legal_width(width, multiple, cap) -> int:
    """width rounded up to a multiple of `multiple`, at most `cap`: a few distinct shapes instead of one per count
    (the MPS backend compiles kernels per shape; CUDA and the CPU do not care)."""
    m = max(1, int(multiple))
    return min(int(cap), ((max(1, int(width)) + m - 1) // m) * m)


def _extract_vector_legal_tensors(infos, num_envs, max_legal_actions, action_dim, device, trim=0, _width=None):
    """[num_envs, max_legal_actions] legal ids and valid mask. trim=m > 0 (--trim-legal-padding): only the first
    columns, up to the last valid slot of any row rounded up to a multiple of m (the rest is padding everywhere)."""
    if infos is None:
        raise RuntimeError("Missing infos payload; cannot extract legal tensors for legal_only actor.")
    if trim:
        compact_rows = _all_compact_legal_rows(infos, num_envs)
        if compact_rows is not None:
            longest = max([1] + [int(np.asarray(r[0]).reshape(-1).shape[0]) for r in compact_rows])
            width = round_legal_width(longest, trim, max_legal_actions)
            ids_t, valid_t = _extract_vector_legal_tensors(
                infos, num_envs, max_legal_actions, action_dim, "cpu", _width=width)
        else:
            ids_t, valid_t = _extract_vector_legal_tensors(infos, num_envs, max_legal_actions, action_dim, "cpu")
            width = round_legal_width(legal_width(valid_t.numpy()), trim, max_legal_actions)
            ids_t, valid_t = ids_t[:, :width].contiguous(), valid_t[:, :width].contiguous()
        return ids_t.to(device), valid_t.to(device)
    compact_rows = _all_compact_legal_rows(infos, num_envs)
    if compact_rows is not None:
        # Same checks and result as the padded branch below, reading only the valid rows.
        width = max_legal_actions if _width is None else int(_width)
        ids_out = np.zeros((num_envs, width), dtype=np.int64)
        valid_out = np.zeros((num_envs, width), dtype=np.bool_)
        for i, (ids_n, _feats_n, slots) in enumerate(compact_rows):
            valid_ids = np.asarray(ids_n, dtype=np.int64).reshape(-1)
            if int(slots) != max_legal_actions:
                raise RuntimeError(
                    f"legal tensor shape mismatch at env={i}: ids=({int(slots)},), valid=({int(slots)},), "
                    f"expected=({max_legal_actions},)"
                )
            n = int(valid_ids.shape[0])
            if n:
                if np.unique(valid_ids).size != valid_ids.size:
                    raise RuntimeError(f"Duplicate valid legal_global_ids_padded detected at env={i}.")
                if np.any(valid_ids < 0) or np.any(valid_ids >= action_dim):
                    raise RuntimeError(f"Out-of-range legal global ID detected at env={i}.")
                ids_out[i, :n] = valid_ids
                valid_out[i, :n] = True
        return (
            torch.tensor(ids_out, dtype=torch.long, device=device),
            torch.tensor(valid_out, dtype=torch.bool, device=device),
        )
    infos = _restore_padded_legal_infos(infos, num_envs)

    if "legal_global_ids_padded" in infos and "legal_action_valid_mask" in infos:
        raw_ids = np.asarray(infos["legal_global_ids_padded"])
        raw_valid = np.asarray(infos["legal_action_valid_mask"])
        ids_mask = infos.get("_legal_global_ids_padded", None)
        valid_mask = infos.get("_legal_action_valid_mask", None)

        ids_out = np.zeros((num_envs, max_legal_actions), dtype=np.int64)
        valid_out = np.zeros((num_envs, max_legal_actions), dtype=np.bool_)

        def _copy_row(i, src_ids, src_valid):
            ids_row = np.asarray(src_ids, dtype=np.int64).reshape(-1)
            valid_row = np.asarray(src_valid, dtype=bool).reshape(-1)
            if ids_row.shape[0] != max_legal_actions or valid_row.shape[0] != max_legal_actions:
                raise RuntimeError(
                    f"legal tensor shape mismatch at env={i}: ids={ids_row.shape}, valid={valid_row.shape}, "
                    f"expected=({max_legal_actions},)"
                )
            if valid_row.any():
                valid_ids = ids_row[valid_row]
                if np.unique(valid_ids).size != valid_ids.size:
                    raise RuntimeError(f"Duplicate valid legal_global_ids_padded detected at env={i}.")
                if np.any(valid_ids < 0) or np.any(valid_ids >= action_dim):
                    raise RuntimeError(f"Out-of-range legal global ID detected at env={i}.")
            ids_out[i] = ids_row
            valid_out[i] = valid_row

        if raw_ids.ndim == 2 and raw_valid.ndim == 2 and raw_ids.shape[0] == num_envs and raw_valid.shape[0] == num_envs:
            for i in range(num_envs):
                _copy_row(i, raw_ids[i], raw_valid[i])
        else:
            if ids_mask is None or valid_mask is None:
                raise RuntimeError(
                    f"Cannot align legal tensors in vector infos: ids_shape={raw_ids.shape}, valid_shape={raw_valid.shape}"
                )
            ids_mask_arr = np.asarray(ids_mask, dtype=bool).reshape(-1)
            valid_mask_arr = np.asarray(valid_mask, dtype=bool).reshape(-1)
            if ids_mask_arr.shape[0] != num_envs or valid_mask_arr.shape[0] != num_envs:
                raise RuntimeError("Invalid _legal_* validity masks in vector infos.")
            for i in range(num_envs):
                if ids_mask_arr[i] and valid_mask_arr[i]:
                    _copy_row(i, raw_ids[i], raw_valid[i])
                else:
                    raise RuntimeError(f"Missing legal tensor row for env={i} in legal_only actor mode.")

        return (
            torch.tensor(ids_out, dtype=torch.long, device=device),
            torch.tensor(valid_out, dtype=torch.bool, device=device),
        )

    if "legal_global_ids" not in infos:
        raise RuntimeError("Infos missing legal_global_ids_padded/legal_action_valid_mask and legal_global_ids.")

    raw_ids = infos["legal_global_ids"]
    ids_mask = infos.get("_legal_global_ids", None)
    ids_out = np.zeros((num_envs, max_legal_actions), dtype=np.int64)
    valid_out = np.zeros((num_envs, max_legal_actions), dtype=np.bool_)

    def _copy_sparse_row(i, ids_like):
        ids_arr = np.asarray(ids_like, dtype=np.int64).reshape(-1)
        if ids_arr.shape[0] > max_legal_actions:
            raise RuntimeError(
                f"legal_action_count={ids_arr.shape[0]} exceeded max_legal_actions={max_legal_actions} at env={i}"
            )
        if ids_arr.size > 0:
            if np.unique(ids_arr).size != ids_arr.size:
                raise RuntimeError(f"Duplicate legal_global_ids detected at env={i}.")
            if np.any(ids_arr < 0) or np.any(ids_arr >= action_dim):
                raise RuntimeError(f"Out-of-range legal global ID detected at env={i}.")
            ids_out[i, : ids_arr.shape[0]] = ids_arr
            valid_out[i, : ids_arr.shape[0]] = True

    try:
        if ids_mask is None:
            if len(raw_ids) == num_envs:
                for i in range(num_envs):
                    _copy_sparse_row(i, raw_ids[i])
            else:
                for i in range(num_envs):
                    _copy_sparse_row(i, raw_ids)
        else:
            mask_arr = np.asarray(ids_mask, dtype=bool).reshape(-1)
            if len(mask_arr) != num_envs or len(raw_ids) != num_envs:
                raise RuntimeError("Invalid _legal_global_ids validity mask in vector infos.")
            for i in range(num_envs):
                if mask_arr[i]:
                    _copy_sparse_row(i, raw_ids[i])
    except TypeError:
        for i in range(num_envs):
            _copy_sparse_row(i, raw_ids)

    return (
        torch.tensor(ids_out, dtype=torch.long, device=device),
        torch.tensor(valid_out, dtype=torch.bool, device=device),
    )


def _extract_vector_legal_feature_tensors(infos, num_envs, max_legal_actions, feature_dim, device, width=None):
    """[num_envs, max_legal_actions, feature_dim] legal-action features; with width, only the first width slots
    (the width of the matching trimmed legal tensors)."""
    if infos is None:
        raise RuntimeError("Missing infos payload; cannot extract legal action feature tensors.")
    if width is not None and int(width) != int(max_legal_actions):
        width = int(width)
        compact_rows = _all_compact_legal_rows(infos, num_envs)
        if compact_rows is None:
            full = _extract_vector_legal_feature_tensors(infos, num_envs, max_legal_actions, feature_dim, "cpu")
            return full[:, :width].contiguous().to(device)
        feat_out = np.zeros((num_envs, width, feature_dim), dtype=np.float32)
        for i, (_ids_n, feats_n, slots) in enumerate(compact_rows):
            feat_rows = np.asarray(feats_n, dtype=np.float32)
            if feat_rows.ndim != 2:
                raise RuntimeError(f"legal feature tensor must be rank-2 at env={i}; got shape={feat_rows.shape}")
            if int(slots) != max_legal_actions or feat_rows.shape[1] != feature_dim:
                raise RuntimeError(
                    f"legal feature shape mismatch at env={i}: got=({int(slots)}, {feat_rows.shape[1]}), "
                    f"expected=({max_legal_actions}, {feature_dim})"
                )
            if feat_rows.shape[0] > width:
                raise RuntimeError(f"legal feature rows ({feat_rows.shape[0]}) exceed the trimmed width {width} at env={i}")
            if not np.all(np.isfinite(feat_rows)):
                raise RuntimeError(f"Non-finite values in legal_action_features_padded at env={i}.")
            feat_out[i, : feat_rows.shape[0]] = feat_rows
        return torch.from_numpy(feat_out).to(device)
    feat_out = np.zeros((num_envs, max_legal_actions, feature_dim), dtype=np.float32)
    compact_rows = _all_compact_legal_rows(infos, num_envs)
    if compact_rows is not None:
        # Same checks and result as the padded branch below (padding rows are zero), valid rows only.
        for i, (_ids_n, feats_n, slots) in enumerate(compact_rows):
            feat_rows = np.asarray(feats_n, dtype=np.float32)
            if feat_rows.ndim != 2:
                raise RuntimeError(f"legal feature tensor must be rank-2 at env={i}; got shape={feat_rows.shape}")
            if int(slots) != max_legal_actions or feat_rows.shape[1] != feature_dim:
                raise RuntimeError(
                    f"legal feature shape mismatch at env={i}: got=({int(slots)}, {feat_rows.shape[1]}), "
                    f"expected=({max_legal_actions}, {feature_dim})"
                )
            if not np.all(np.isfinite(feat_rows)):
                raise RuntimeError(f"Non-finite values in legal_action_features_padded at env={i}.")
            feat_out[i, : feat_rows.shape[0]] = feat_rows
        return torch.tensor(feat_out, dtype=torch.float32, device=device)
    infos = _restore_padded_legal_infos(infos, num_envs)

    if "legal_action_features_padded" in infos:
        raw_features = np.asarray(infos["legal_action_features_padded"])
        features_mask = infos.get("_legal_action_features_padded", None)

        def _copy_dense_row(i, src_feat):
            feat_row = np.asarray(src_feat, dtype=np.float32)
            if feat_row.ndim != 2:
                raise RuntimeError(f"legal feature tensor must be rank-2 at env={i}; got shape={feat_row.shape}")
            if feat_row.shape[0] != max_legal_actions or feat_row.shape[1] != feature_dim:
                raise RuntimeError(
                    f"legal feature shape mismatch at env={i}: got={feat_row.shape}, expected=({max_legal_actions}, {feature_dim})"
                )
            if not np.all(np.isfinite(feat_row)):
                raise RuntimeError(f"Non-finite values in legal_action_features_padded at env={i}.")
            feat_out[i] = feat_row

        if raw_features.ndim == 3 and raw_features.shape[0] == num_envs:
            for i in range(num_envs):
                _copy_dense_row(i, raw_features[i])
        else:
            if features_mask is None:
                raise RuntimeError(f"Cannot align legal feature tensors: features_shape={raw_features.shape}")
            mask_arr = np.asarray(features_mask, dtype=bool).reshape(-1)
            if mask_arr.shape[0] != num_envs:
                raise RuntimeError("Invalid _legal_action_features_padded validity mask in vector infos.")
            for i in range(num_envs):
                if mask_arr[i]:
                    _copy_dense_row(i, raw_features[i])
                else:
                    raise RuntimeError(f"Missing legal feature tensor row for env={i} in legal_features actor mode.")
        return torch.tensor(feat_out, dtype=torch.float32, device=device)

    if "legal_action_features" not in infos:
        raise RuntimeError("Infos missing legal_action_features_padded and legal_action_features for legal_features actor.")

    raw_features = infos["legal_action_features"]
    features_mask = infos.get("_legal_action_features", None)

    def _copy_sparse_row(i, src_feat):
        feat_row = np.asarray(src_feat, dtype=np.float32)
        if feat_row.ndim == 1 and feat_row.size == 0:
            return
        if feat_row.ndim != 2:
            raise RuntimeError(f"legal_action_features must be rank-2 at env={i}; got shape={feat_row.shape}")
        if feat_row.shape[1] != feature_dim:
            raise RuntimeError(
                f"legal_action_features width mismatch at env={i}: got={feat_row.shape[1]}, expected={feature_dim}"
            )
        if feat_row.shape[0] > max_legal_actions:
            raise RuntimeError(
                f"legal_action_features rows exceeded max_legal_actions at env={i}: "
                f"{feat_row.shape[0]} > {max_legal_actions}"
            )
        if not np.all(np.isfinite(feat_row)):
            raise RuntimeError(f"Non-finite values in legal_action_features at env={i}.")
        feat_out[i, : feat_row.shape[0], :] = feat_row

    try:
        if features_mask is None:
            if len(raw_features) == num_envs:
                for i in range(num_envs):
                    _copy_sparse_row(i, raw_features[i])
            else:
                for i in range(num_envs):
                    _copy_sparse_row(i, raw_features)
        else:
            mask_arr = np.asarray(features_mask, dtype=bool).reshape(-1)
            if len(mask_arr) != num_envs or len(raw_features) != num_envs:
                raise RuntimeError("Invalid _legal_action_features validity mask in vector infos.")
            for i in range(num_envs):
                if mask_arr[i]:
                    _copy_sparse_row(i, raw_features[i])
    except TypeError:
        for i in range(num_envs):
            _copy_sparse_row(i, raw_features)
    return torch.tensor(feat_out, dtype=torch.float32, device=device)


def _extract_current_vector_field(infos, key, num_envs, default_value=None):
    """Extract a per-env field from Gymnasium vector infos with optional validity mask.

    Returns a Python list of length num_envs with values or default_value.
    """
    out = [default_value for _ in range(num_envs)]
    if infos is None or key not in infos:
        return out

    raw = infos[key]
    mask_key = f"_{key}"
    valid_mask = infos.get(mask_key, None)

    try:
        if valid_mask is None:
            if len(raw) == num_envs:
                for i in range(num_envs):
                    out[i] = raw[i]
            else:
                # Broadcast scalar/singleton-like values.
                for i in range(num_envs):
                    out[i] = raw
        else:
            if len(raw) == num_envs and len(valid_mask) == num_envs:
                for i in range(num_envs):
                    if valid_mask[i]:
                        out[i] = raw[i]
    except Exception:
        pass
    return out


def _unbatch_info(info, index):
    """Decode Gymnasium's nested dict-of-arrays, respecting presence masks."""
    row = {}
    for key, value in info.items():
        if key.startswith("_"):
            continue
        present = info.get("_" + key)
        if present is not None and not bool(present[index]):
            continue
        row[key] = _unbatch_info(value, index) if isinstance(value, dict) else value[index]
    return row


def _normalize_final_infos(infos, num_envs):
    """Keep reset observations/legal masks; expose terminal telemetry as rows."""
    if not isinstance(infos.get("final_info"), dict):
        return infos
    normalized = dict(infos)
    present = infos.get("_final_info", np.ones(num_envs, dtype=bool))
    normalized["final_info"] = [
        _unbatch_info(infos["final_info"], i) if present[i] else None
        for i in range(num_envs)
    ]
    return normalized


def _extract_vector_field(infos, key, num_envs, default_value=None):
    values = _extract_current_vector_field(infos, key, num_envs, default_value)
    if infos is not None:
        final = _normalize_final_infos(infos, num_envs).get("final_info", [])
        for i, row in enumerate(final):
            if i < num_envs and isinstance(row, dict) and key in row:
                values[i] = row[key]
    return values


def make_training_vector_env(env_fns, overlap_rollout=False):
    if overlap_rollout:
        from py_rl.cleanrl.cleanrl.overlapped_vector_env import OverlappedVectorEnv
        return OverlappedVectorEnv(env_fns, make_training_vector_env)
    # PPO expects each returned observation to be ready for a policy action.
    # NEXT_STEP returns a terminal observation first and ignores the next action.
    return gym.vector.AsyncVectorEnv(
        env_fns, context="spawn", autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )


def _overlap_policy_inputs(obs, legal_global_ids, legal_action_valid_mask, legal_action_features, action_mask):
    inputs = {"obs": obs, "legal_global_ids": legal_global_ids, "legal_action_valid_mask": legal_action_valid_mask,
              "legal_action_features": legal_action_features, "action_mask": action_mask}
    return {k: v for k, v in inputs.items() if v is not None}


def _make_overlap_stepper(args, envs, agent, device, profiler, values, actions, selected_slots, logprobs):
    """--overlap-rollout: the per-half policy step (same sampling and checks as the default rollout step,
    restricted to one half's env columns) and the input builder for a half's step result."""
    from py_rl.cleanrl.cleanrl.overlapped_vector_env import OverlappedRolloutStepper

    action_n = envs.single_action_space.n

    def prepare_inputs(obs_np, infos, n):
        infos = _normalize_final_infos(infos, n)
        obs_t = torch.Tensor(obs_np).to(device)
        if args.actor_mode == "dense_debug":
            return _overlap_policy_inputs(obs_t, None, None, None,
                                          _extract_vector_action_mask(infos, n, action_n, device))
        ids, valid = _extract_vector_legal_tensors(infos, n, int(args.max_legal_actions), action_n, device)
        feats = None
        if args.actor_mode == "legal_features":
            feats = _extract_vector_legal_feature_tensors(
                infos, n, int(args.max_legal_actions), int(args.legal_action_feature_dim), device)
        return _overlap_policy_inputs(obs_t, ids, valid, feats, None)

    def act(step, sl, inp):
        with torch.no_grad():
            if args.actor_mode == "dense_debug":
                action, action_slot, logprob, _, value = agent.get_action_and_value(
                    inp["obs"], action_mask=inp["action_mask"])
            else:
                ids, valid = inp["legal_global_ids"], inp["legal_action_valid_mask"]
                action, action_slot, logprob, _, value = agent.get_action_and_value(
                    inp["obs"], legal_global_ids=ids, legal_action_valid_mask=valid,
                    legal_action_features=inp.get("legal_action_features"),
                )
                if not bool(torch.all(valid.gather(1, action_slot.unsqueeze(1)).squeeze(1))):
                    raise RuntimeError("Illegal selected_slot sampled in rollout (invalid/padded slot).")
                if not bool(torch.equal(ids.gather(1, action_slot.unsqueeze(1)).squeeze(1).long(), action.long())):
                    raise RuntimeError("selected_global_id mismatch with selected_slot mapping during rollout.")
            values[step, sl] = value.flatten()
        actions[step, sl] = action
        if action_slot is not None:
            selected_slots[step, sl] = action_slot.long()
        logprobs[step, sl] = logprob
        return action

    return OverlappedRolloutStepper(envs, prepare_inputs, act, profiler=profiler)


def _hash_file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _build_action_validator_fingerprint(
    env_id: str,
    states: int,
    seed: int,
    actor_mode: str,
    max_legal_actions: int,
    legal_action_feature_dim: int,
    environment_metadata: dict,
    pool_identity: str,
    pool_files: list | None = None,
):
    tracked_files = []
    tracked_files.append(os.path.abspath(__file__))
    tracked_files.append(os.path.join(_repo_root, "pol_env", "Tribes", "py", "register_env.py"))
    tracked_files.append(os.path.join(_repo_root, "pol_env", "Tribes", "src", "core", "game", "PythonEnv.java"))

    java_actions_root = os.path.join(_repo_root, "pol_env", "Tribes", "src", "core", "actions")
    if os.path.isdir(java_actions_root):
        for root, _dirs, files in os.walk(java_actions_root):
            for fn in files:
                if fn.lower().endswith(".java"):
                    tracked_files.append(os.path.join(root, fn))
    tracked_files = sorted(os.path.abspath(p) for p in tracked_files if os.path.isfile(p))

    file_hashes = {}
    for p in tracked_files:
        rel = os.path.relpath(p, _repo_root)
        try:
            file_hashes[rel] = _hash_file_sha256(p)
        except Exception as e:
            file_hashes[rel] = f"ERROR:{e}"

    payload = {
        "validator_version": "action_validator_cache_v2",
        "env_id": str(env_id),
        "states": int(states),
        "seed": int(seed),
        "actor_mode": str(actor_mode),
        "max_legal_actions": int(max_legal_actions),
        "legal_action_feature_dim": int(legal_action_feature_dim),
        "map_width": int(environment_metadata["map_width"]),
        "map_height": int(environment_metadata["map_height"]),
        "observation_dim": int(environment_metadata["observation_dim"]),
        "action_space_n": int(environment_metadata["action_space_n"]),
        "action_catalog_fingerprint": str(environment_metadata["action_catalog_fingerprint"]),
        "legal_action_feature_version": str(environment_metadata["legal_action_feature_version"]),
        "environment_legal_action_feature_dim": int(environment_metadata["legal_action_feature_dim"]),
        "pool_identity": str(pool_identity),
        "pool_files": list(pool_files or []),
        "file_hashes": file_hashes,
    }
    payload_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    fingerprint = hashlib.sha256(payload_json.encode("utf-8")).hexdigest()
    return fingerprint, payload


def _snapshot_global_rngs():
    """Capture Python, NumPy and torch (CPU and CUDA) global RNG states."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_global_rngs(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def _validate_action_interface(
    env_id: str,
    states: int,
    seed: int,
    actor_mode: str,
    max_legal_actions: int,
    legal_action_feature_dim: int,
    cache_enabled: bool = True,
    force_revalidate: bool = False,
):
    env = gym.make(env_id)
    try:
        obs, info = env.reset(seed=seed)
        wrapper = env.unwrapped
        contract_meta = environment_compatibility_metadata(
            wrapper,
            actor_mode=actor_mode,
            max_legal_actions=max_legal_actions,
        )
        level_paths = list(getattr(wrapper, "_level_pool", []))
        pool_identity, pool_files = compute_level_pool_identity(
            level_paths,
            relative_to=_repo_root,
        )
        fingerprint, fingerprint_payload = _build_action_validator_fingerprint(
            env_id=env_id,
            states=states,
            seed=seed,
            actor_mode=actor_mode,
            max_legal_actions=max_legal_actions,
            legal_action_feature_dim=legal_action_feature_dim,
            environment_metadata=contract_meta,
            pool_identity=pool_identity,
            pool_files=pool_files,
        )
        cache_dir = os.path.join(_repo_root, ".cache", "action_validator")
        cache_path = os.path.join(cache_dir, f"{fingerprint}.json")
        if bool(cache_enabled) and not bool(force_revalidate) and os.path.isfile(cache_path):
            try:
                with open(cache_path, "r", encoding="utf-8") as f:
                    cached = json.load(f)
                if bool(cached.get("passed", False)):
                    print(
                        f"[ACTION_VALIDATOR] Cache hit: reusing successful strict validation "
                        f"over {int(cached.get('checked_states', 0))} decision states."
                    )
                    print(
                        "[ACTION_VALIDATOR] Cached situation coverage seen:"
                        f" spawn_warrior={bool(cached.get('saw_spawn_warrior', False))},"
                        f" resource_animal={bool(cached.get('saw_resource_animal', False))},"
                        f" capture_village={bool(cached.get('saw_capture_village', False))},"
                        f" research_forestry={bool(cached.get('saw_research_forestry', False))},"
                        f" clear_forest={bool(cached.get('saw_clear_forest', False))}"
                    )
                    return
            except Exception:
                pass
        checked = 0
        saw_spawn_warrior = False
        saw_resource_animal = False
        saw_capture_village = False
        saw_research_forestry = False
        saw_clear_forest = False

        # Gate: no modulo mapping remnants in wrapper selection path.
        try:
            wrapper_path = os.path.join(_repo_root, "pol_env", "Tribes", "py", "register_env.py")
            src = open(wrapper_path, "r", encoding="utf-8").read()
            if "selected_allowed_pos" in src or "% len(allowed_indices)" in src:
                raise RuntimeError("Modulo-based allowed-index mapping remnants detected in register_env.py")
        except Exception as e:
            raise RuntimeError(f"Failed modulo-mapping gate check: {e}")

        while checked < int(states):
            if not isinstance(info, dict):
                raise RuntimeError("Validator expected dict info payload from env reset/step.")

            legal_total = int(info.get("legal_actions_total", 0))
            canonicalized = int(info.get("canonicalized_legal_actions", 0))
            uncanonicalized = int(info.get("uncanonicalized_legal_actions", 0))
            collisions = int(info.get("duplicate_global_id_collisions", 0))
            mask_ones = int(info.get("mask_ones", -1))
            unique_ids = int(info.get("unique_legal_global_ids", -1))

            if collisions != 0:
                raise RuntimeError(f"Validator failed: collisions={collisions} at checked_state={checked}")
            if uncanonicalized != 0:
                raise RuntimeError(
                    f"Validator failed: uncanonicalized={uncanonicalized} at checked_state={checked}; "
                    f"examples={info.get('uncanonicalized_repr_examples', [])}"
                )
            if mask_ones != unique_ids:
                raise RuntimeError(
                    f"Validator failed: mask_ones ({mask_ones}) != unique_legal_global_ids ({unique_ids}) "
                    f"at checked_state={checked}"
                )
            if canonicalized != unique_ids:
                raise RuntimeError(
                    f"Validator failed: canonicalized ({canonicalized}) != unique_ids ({unique_ids}) "
                    f"at checked_state={checked}"
                )
            if legal_total < canonicalized:
                raise RuntimeError(
                    f"Validator failed: legal_total ({legal_total}) < canonicalized ({canonicalized}) "
                    f"at checked_state={checked}"
                )

            action_mask = _extract_action_mask_from_info_dict(info, env.action_space.n)
            if action_mask is None or action_mask.ndim != 1:
                raise RuntimeError("Validator failed: action_mask missing or not 1D.")
            if int(np.sum(action_mask)) != mask_ones:
                raise RuntimeError("Validator failed: action_mask sum mismatch with mask_ones.")
            if "legal_global_ids_padded" in info and "legal_action_valid_mask" in info:
                ids_arr = np.asarray(info.get("legal_global_ids_padded", []), dtype=np.int64).reshape(-1)
                valid_arr = np.asarray(info.get("legal_action_valid_mask", []), dtype=bool).reshape(-1)
                if ids_arr.shape[0] != valid_arr.shape[0]:
                    raise RuntimeError("Validator failed: legal ids/mask length mismatch.")
                valid_ids = ids_arr[valid_arr]
                if valid_ids.size > 0 and np.unique(valid_ids).size != valid_ids.size:
                    raise RuntimeError("Validator failed: duplicate IDs in valid legal_global_ids_padded.")
                legal_count = int(info.get("legal_action_count", -1))
                if legal_count >= 0 and legal_count != int(valid_arr.sum()):
                    raise RuntimeError(
                        f"Validator failed: legal_action_count ({legal_count}) != valid_mask.sum ({int(valid_arr.sum())})."
                    )

            valid_ids = np.where(action_mask > 0)[0]
            if len(valid_ids) == 0:
                raise RuntimeError("Validator failed: no valid masked IDs.")

            # Situation-specific coverage checks against current legal actions.
            try:
                uw = env.unwrapped
                legal_actions = uw.tribes_env.list_actions()
                for a in legal_actions:
                    a_type = str(a.get("type", "")).upper()
                    gid, _reason = uw._canonicalize_action_to_global_id(a, uw.tribes_env._last_obs)
                    if gid is None:
                        continue
                    if action_mask[int(gid)] <= 0:
                        continue
                    repr_s = str(a.get("repr", "")).upper()
                    if a_type in ("SPAWN", "TRAIN") and "WARRIOR" in repr_s:
                        saw_spawn_warrior = True
                    if a_type == "RESOURCE_GATHERING" and "ANIMAL" in repr_s:
                        saw_resource_animal = True
                    if a_type == "CAPTURE" and "VILLAGE" in repr_s:
                        saw_capture_village = True
                    if a_type == "RESEARCH_TECH" and "FORESTRY" in repr_s:
                        saw_research_forestry = True
                    if a_type == "CLEAR_FOREST":
                        saw_clear_forest = True
            except Exception as e:
                raise RuntimeError(f"Validator failed in situation-specific coverage checks: {e}")

            sampled = int(np.random.choice(valid_ids))
            obs, reward, terminated, truncated, info = env.step(sampled)

            if bool(info.get("illegal_sampled_global_id", False)):
                raise RuntimeError(f"Validator failed: sampled legal id {sampled} marked illegal at checked_state={checked}")
            if bool(info.get("fallback_to_end_turn", False)):
                raise RuntimeError(f"Validator failed: fallback_to_end_turn triggered for sampled legal id {sampled}")
            if int(info.get("selected_global_id", -1)) != sampled:
                raise RuntimeError(
                    f"Validator failed: selected_global_id {info.get('selected_global_id')} "
                    f"!= sampled {sampled}"
                )

            # Situational coverage checks from exposed type counts and selected legal actions.
            by_type = info.get("legal_action_count_by_type", {}) if isinstance(info.get("legal_action_count_by_type", {}), dict) else {}
            if by_type.get("SPAWN", 0) > 0 and by_type.get("SPAWN", 0) != 0 and int(info.get("mask_ones", 0)) <= 0:
                raise RuntimeError("Validator failed: SPAWN opportunities present but no masked legal IDs.")
            if by_type.get("CAPTURE", 0) > 0 and int(info.get("mask_ones", 0)) <= 0:
                raise RuntimeError("Validator failed: CAPTURE opportunities present but no masked legal IDs.")
            if by_type.get("RESOURCE_GATHERING", 0) > 0 and int(info.get("mask_ones", 0)) <= 0:
                raise RuntimeError("Validator failed: RESOURCE_GATHERING opportunities present but no masked legal IDs.")
            if by_type.get("RESEARCH_TECH", 0) > 0 and int(info.get("mask_ones", 0)) <= 0:
                raise RuntimeError("Validator failed: RESEARCH_TECH opportunities present but no masked legal IDs.")
            if by_type.get("CLEAR_FOREST", 0) > 0 and int(info.get("mask_ones", 0)) <= 0:
                raise RuntimeError("Validator failed: CLEAR_FOREST opportunities present but no masked legal IDs.")

            checked += 1
            if terminated or truncated:
                obs, info = env.reset()

        print(f"[ACTION_VALIDATOR] Passed strict validation over {checked} decision states.")
        print(
            "[ACTION_VALIDATOR] Situation coverage seen:"
            f" spawn_warrior={saw_spawn_warrior},"
            f" resource_animal={saw_resource_animal},"
            f" capture_village={saw_capture_village},"
            f" research_forestry={saw_research_forestry},"
            f" clear_forest={saw_clear_forest}"
        )
        if bool(cache_enabled):
            try:
                os.makedirs(cache_dir, exist_ok=True)
                cache_record = {
                    "passed": True,
                    "checked_states": int(checked),
                    "saw_spawn_warrior": bool(saw_spawn_warrior),
                    "saw_resource_animal": bool(saw_resource_animal),
                    "saw_capture_village": bool(saw_capture_village),
                    "saw_research_forestry": bool(saw_research_forestry),
                    "saw_clear_forest": bool(saw_clear_forest),
                    "created_at_unix": float(time.time()),
                    "fingerprint": fingerprint,
                    "fingerprint_payload": fingerprint_payload,
                }
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump(cache_record, f, indent=2, sort_keys=True)
            except Exception as e:
                print(f"[ACTION_VALIDATOR] WARNING: failed to write cache file {cache_path}: {e}")
    finally:
        env.close()


def _configure_privileged_obs_and_tribe_guess(args, _combat_run):
    """Set or clear POLYVISION_PRIVILEGED_OBS from --privileged-critic, and check the opponent-tribe guess flags
    (which need the privileged observation for their label). Kept separate so a test can pin the pairing."""
    from pol_env.Tribes.py.environment_contract import PRIVILEGED_OBS_ENV_VAR
    if args.privileged_critic:
        if not _combat_run:
            raise SystemExit("--privileged-critic is combat-only (set POLYVISION_COMBAT_MODE=1 / POLYVISION_PHASE=2)")
        if args.actor_mode == "dense_debug":
            raise SystemExit("--privileged-critic does not support --actor-mode dense_debug")
        os.environ[PRIVILEGED_OBS_ENV_VAR] = "1"
        print("[PRIVILEGED_CRITIC] advantages from a full-information critic (training only)")
    elif os.environ.pop(PRIVILEGED_OBS_ENV_VAR, None) not in (None, "", "0"):
        print(f"[PRIVILEGED_CRITIC] ignoring {PRIVILEGED_OBS_ENV_VAR} from the environment; use --privileged-critic")
    if float(args.opponent_tribe_aux_coef) > 0.0:
        from pol_env.Tribes.py.environment_contract import TRIBE_GUESS_ARCH_SUFFIX, resolve_tribe_inputs
        if not (_combat_run and resolve_tribe_inputs() and args.privileged_critic):
            raise SystemExit("--opponent-tribe-aux-coef needs combat, POLYVISION_TRIBE_INPUTS=1 and --privileged-critic "
                             "(the label is the opponent's tribe in the privileged observation)")
        if not args.network_arch.endswith(TRIBE_GUESS_ARCH_SUFFIX):
            args.network_arch = args.network_arch + TRIBE_GUESS_ARCH_SUFFIX
        print(f"[TRIBE_GUESS] opponent-tribe guess head, aux coef {args.opponent_tribe_aux_coef}; arch {args.network_arch}")
    elif str(args.network_arch).endswith("+tribe_guess"):
        raise SystemExit("network_arch ...+tribe_guess needs --opponent-tribe-aux-coef > 0")


if __name__ == "__main__":
    args = tyro.cli(Args)
    if args.game_store:
        # Env workers inherit this: finished games report their map and seed so stored games can be replayed.
        os.environ["POLYVISION_EPISODE_IDENTITY_INFO"] = "1"
    args.actor_mode = str(args.actor_mode).strip().lower()
    if args.actor_mode not in ("legal_only", "legal_features", "dense_debug"):
        raise RuntimeError(f"Unsupported --actor-mode {args.actor_mode}. Expected legal_only, legal_features, or dense_debug.")
    if int(args.max_legal_actions) <= 0:
        raise RuntimeError("--max-legal-actions must be > 0.")
    if int(args.legal_action_feature_dim) <= 0:
        raise RuntimeError("--legal-action-feature-dim must be > 0.")
    _polybots_interface_from_init(args)
    from pol_env.Tribes.py.environment_contract import UNIT_STATUS_ACTION_FEATURES, resolve_unit_status
    if resolve_unit_status() and int(args.legal_action_feature_dim) == int(TribesGymWrapper.ACTION_FEATURE_DIM):
        # POLYVISION_UNIT_STATUS=1 appends the attack-outcome features (environment_contract.UNIT_STATUS_ACTION_FEATURES).
        args.legal_action_feature_dim = int(TribesGymWrapper.ACTION_FEATURE_DIM) + len(UNIT_STATUS_ACTION_FEATURES)
        print(f"[UNIT_STATUS] legal-action features: {args.legal_action_feature_dim}")
    from pol_env.Tribes.py.environment_contract import resolve_polybots_extra
    if resolve_polybots_extra() and int(args.legal_action_feature_dim) <= int(TribesGymWrapper.ACTION_FEATURE_DIM) + 4:
        # POLYVISION_POLYBOTS_EXTRA=1 appends its legal-action features after those (CHANGELOG 117).
        from pol_env.Tribes.py import polybots_extra
        args.legal_action_feature_dim = int(args.legal_action_feature_dim) + len(polybots_extra.legal_names())
        print(f"[POLYBOTS_EXTRA] legal-action features: {args.legal_action_feature_dim}")
    if int(args.step_diagnostics_log_every) <= 0:
        raise RuntimeError("--step-diagnostics-log-every must be > 0.")
    os.environ.setdefault("POLYVISION_SOLO_NO_OPPONENT_MODE", "1")
    os.environ["POLYVISION_MAX_LEGAL_ACTIONS"] = str(int(args.max_legal_actions))
    _configure_polybots_engine(args)
    args.batch_size = int(args.num_envs * args.num_steps)
    args.minibatch_size = int(args.batch_size // args.num_minibatches)
    args.num_iterations = args.total_timesteps // args.batch_size
    resume_checkpoint, resume_state = None, None
    if args.resume:
        if args.init_from:
            raise SystemExit("--resume and --init-from are exclusive (a resume restores everything --init-from would)")
        resume_checkpoint = resume_lib.find_resume_checkpoint(args.resume)
        resume_state = resume_lib.load_resume_bundle(resume_checkpoint)
        for w in resume_lib.check_resume_args(resume_state["args"], args):
            print(f"[RESUME] warning: schedule setting changed: {w}")
        if resume_state["iteration"] >= args.num_iterations:
            raise SystemExit(f"--resume: the run already completed {resume_state['iteration']} of {args.num_iterations} "
                             "iterations; raise --total-timesteps to train further")
        # Keep writing into the same run directory: checkpoints, TensorBoard and the league's own snapshots.
        run_dir = os.path.dirname(os.path.abspath(resume_checkpoint))
        run_name = os.path.basename(run_dir)
        print(f"[RESUME] {resume_checkpoint}: iteration {resume_state['iteration']}, global step "
              f"{resume_state['global_step']:,} ({resume_state['reason']}, saved {resume_state['saved_utc']})")
    else:
        run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
        run_dir = os.path.join("runs", run_name)
    os.makedirs(run_dir, exist_ok=True)
    if _env_flag_bool("POLYVISION_COMBAT_LEAGUE_SELF", default=False):
        # Self-play league: env workers (started below, inheriting the environment) draw opponents from this run's
        # periodic checkpoints (pol_env/Tribes/py/combat_selfplay.py).
        os.environ["POLYVISION_COMBAT_LEAGUE_SELF_DIR"] = os.path.abspath(run_dir)
    profile_enabled = _env_flag_bool("POLYVISION_PROFILE_SPS", default=False)
    profile_every_n_steps = max(1, _env_flag_int("POLYVISION_PROFILE_EVERY_N_STEPS", default=1000))
    profile_write_json = _env_flag_bool("POLYVISION_PROFILE_WRITE_JSON", default=True)
    profile_output_dir = os.environ.get("POLYVISION_PROFILE_OUTPUT_DIR", os.path.join("outputs", "sps_profiles"))
    os.environ["POLYVISION_PROFILE_SPS"] = "1" if profile_enabled else "0"
    os.environ["POLYVISION_PROFILE_EVERY_N_STEPS"] = str(profile_every_n_steps)
    profiler = SPSProfiler(
        enabled=profile_enabled,
        every_n_env_steps=profile_every_n_steps,
        write_json=profile_write_json,
        output_dir=profile_output_dir,
    )
    wandb_run = None
    if args.track:
        import wandb
        import os
        import sys
        run_config = dict(vars(args))
        if str(os.environ.get("POLYVISION_COMBAT_MODE", "0")).strip() in ("1", "true") or \
                str(os.environ.get("POLYVISION_PHASE", "1")).strip() == "2":
            # Combat reward weights come from POLYVISION_COMBAT_REWARD_* env vars; record them with the run.
            run_config.update({f"combat_reward_{k}": v
                               for k, v in TribesGymWrapper._load_combat_reward_weights().items()})
            run_config["combat_max_turns"] = int(os.environ.get("POLYVISION_MAX_TURNS", "20"))
        wandb_run = wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=False,
            config=run_config,
            name=run_name,
            monitor_gym=True,
            save_code=True,
        )
        # Force W&B-native charts to use global_step as x-axis.
        wandb_run.define_metric("global_step")
        wandb_run.define_metric("*", step_metric="global_step")
    writer = SummaryWriter(run_dir)

    _LOG_SCALAR_BLOCKLIST = {"reward/terminal_spt_bonus"}

    def log_scalar(name, value, step):
        if name in _LOG_SCALAR_BLOCKLIST:
            return
        t0_log = time.perf_counter()
        writer.add_scalar(name, value, step)
        if wandb_run is not None:
            wandb_run.log({"global_step": int(step), name: float(value)})
        profiler.add("trainer/logging_scalar", time.perf_counter() - t0_log)

    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    # TRY NOT TO MODIFY: seeding
    if args.init_from:
        # Fail before the slow action-interface validation and env startup if the checkpoint is unusable.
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

    _combat_run = (
        str(os.environ.get("POLYVISION_PHASE", "1")).strip() == "2"
        or str(os.environ.get("POLYVISION_COMBAT_MODE", "0")).strip() in ("1", "true")
    )
    # --teacher checkpoint:PATH: KL to a frozen anchor policy in the learner (anchor_kl.py), no env-side teacher.
    anchor_teacher = anchor_path(args.teacher)
    teacher_mode = None if anchor_teacher else validate_teacher_args(
        args.teacher, float(args.teacher_coef), float(args.teacher_decay_frac), args.actor_mode, _combat_run)
    if anchor_teacher and args.actor_mode == "dense_debug":
        raise SystemExit("--teacher checkpoint:PATH needs a legal actor mode")
    if teacher_mode is not None and args.overlap_rollout:
        raise SystemExit("--teacher does not support --overlap-rollout (teacher labels are recorded on the plain path)")
    if os.environ.pop(TEACHER_ENV_VAR, None) is not None and teacher_mode is None:
        print(f"[TEACHER] ignoring {TEACHER_ENV_VAR} from the environment; use --teacher to enable it")
    if device.type != "cpu":
        # torch.distributions checks every Categorical's arguments with a device sync (it only ever raises; the
        # values are the same). On a GPU that is several syncs per env step; the CPU path stays as it was.
        torch.distributions.Distribution.set_default_validate_args(False)
    args.update_precision = str(args.update_precision).strip().lower()
    if args.update_precision not in ("fp32", "bf16", "fp16"):
        raise SystemExit("--update-precision must be fp32, bf16 or fp16")
    if args.async_update and args.overlap_rollout:
        raise SystemExit("--async-update and --overlap-rollout are exclusive (the latter splits one rollout's envs)")
    if args.async_update and teacher_mode is not None:
        raise SystemExit("--teacher does not support --async-update")
    if args.trim_legal_padding and (args.overlap_rollout or args.actor_mode == "dense_debug"):
        raise SystemExit("--trim-legal-padding needs a legal actor mode and no --overlap-rollout")
    legal_trim = int(args.trim_legal_padding_multiple) if args.trim_legal_padding else 0
    if args.trim_legal_padding and legal_trim <= 0:
        raise SystemExit("--trim-legal-padding-multiple must be >= 1")
    update_autocast_dtype = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[args.update_precision]
    print(f"[LEARNER] device={device} async_update={bool(args.async_update)} "
          f"trim_legal_padding={bool(args.trim_legal_padding)} update_precision={args.update_precision}")

    if args.validate_action_interface:
        # The validator samples from the global RNGs only when it actually runs (not on a cache hit).
        # Restore them afterwards so training randomness depends on --seed alone, not on the cache.
        rng_state = _snapshot_global_rngs()
        try:
            _validate_action_interface(
                args.env_id,
                args.validation_states,
                args.validation_seed,
                args.actor_mode,
                int(args.max_legal_actions),
                int(args.legal_action_feature_dim),
                cache_enabled=bool(args.validation_cache_enabled),
                force_revalidate=bool(args.force_revalidate_action_interface),
            )
        finally:
            _restore_global_rngs(rng_state)

    # env setup. The teacher is switched on only for the training workers (not the validator above); spawned
    # workers inherit os.environ.
    if teacher_mode is not None:
        os.environ[TEACHER_ENV_VAR] = teacher_mode
        print(f"[TEACHER] mode={teacher_mode} coef={args.teacher_coef} decay_frac={args.teacher_decay_frac}")
    _configure_privileged_obs_and_tribe_guess(args, _combat_run)
    from py_rl.cleanrl.cleanrl.shared_rows import ENV_VAR as SHM_PRIVILEGED_OBS_ENV_VAR
    # Spawned workers inherit os.environ; only --shm-privileged-obs turns this on.
    os.environ[SHM_PRIVILEGED_OBS_ENV_VAR] = "1" if (args.shm_privileged_obs and args.privileged_critic) else "0"
    envs = make_training_vector_env(
        [
            make_env(
                args.env_id,
                i,
                args.capture_video,
                run_name,
                args.startup_jitter_min_s,
                args.startup_jitter_max_s,
            )
            for i in range(args.num_envs)
        ],
        overlap_rollout=args.overlap_rollout,
    )
    assert isinstance(envs.single_action_space, gym.spaces.Discrete), "only discrete action space is supported"

    from py_rl.cleanrl.cleanrl.agent_factory import make_agent
    agent = make_agent(
        envs, network_arch=args.network_arch, actor_mode=args.actor_mode,
        max_legal_actions=args.max_legal_actions,
        legal_action_feature_dim=args.legal_action_feature_dim,
        observation_normalization=OBS_NORMALIZATION_VERSION if args.norm_obs else None,
    ).to(device)
    return_normalizer = ReturnNormalizer(args.num_envs, args.gamma) if args.norm_returns else None
    privileged_critic = None
    privileged_critic_loaded = False
    if args.privileged_critic:
        from py_rl.cleanrl.cleanrl.privileged_critic import (
            PRIVILEGED_CRITIC_VERSION, FlatCriticGuard, PrivilegedCritic, reinitialize_critic,
        )
        obs_dim_flat = int(np.prod(envs.single_observation_space.shape))
        if args.privileged_critic_flat_action not in ("reinit", "stop"):
            raise SystemExit("--privileged-critic-flat-action must be 'reinit' or 'stop'")
        privileged_critic = PrivilegedCritic(obs_dim_flat, norm_obs=bool(args.norm_obs),
                                             value_norm=bool(args.privileged_critic_value_norm)).to(device)
        privileged_critic_guard = FlatCriticGuard(int(args.privileged_critic_flat_patience))
        privileged_critic_reinits = 0
        print(f"[PRIVILEGED_CRITIC] value_norm={bool(args.privileged_critic_value_norm)} "
              f"flat_check: patience={int(args.privileged_critic_flat_patience)} action={args.privileged_critic_flat_action}")
        print(f"[PRIVILEGED_CRITIC] {sum(p.numel() for p in privileged_critic.parameters())} critic parameters")
        if args.init_from:
            from py_rl.cleanrl.cleanrl.privileged_critic import load_privileged_critic_for_init
            # Load the source run's critic when it saved one (then no --critic-warmup-steps is needed).
            privileged_critic_loaded = load_privileged_critic_for_init(privileged_critic, args.init_from, map_location=device)
    trainable_params = list(agent.parameters()) + (list(privileged_critic.parameters()) if privileged_critic is not None else [])
    optimizer = optim.Adam(trainable_params, lr=args.learning_rate, eps=1e-5)
    # --critic-warmup-steps: everything except the critic head stays frozen during the warm-up.
    non_critic_params = [p for n, p in agent.named_parameters() if not ("." + n).count(".critic.")]
    if privileged_critic is not None:
        # The policy's own critic head gets no loss with a privileged critic; warm-up then trains only the latter.
        non_critic_params = list(agent.parameters())
    if int(args.critic_warmup_steps) > 0:
        n_critic = sum(p.numel() for n, p in agent.named_parameters() if ("." + n).count(".critic."))
        if n_critic == 0:
            raise ValueError("--critic-warmup-steps: the agent has no parameters under 'critic.'")
        print(f"[CRITIC_WARMUP] critic only for the first {int(args.critic_warmup_steps)} steps ({n_critic} parameters)")

    # ALGO Logic: Storage setup. One set of rollout buffers, or two with --async-update (the envs fill one while
    # the learner reads the other). The loop binds the names below (obs, actions, ...) to the current set.
    def _alloc_rollout_buffers():
        R = {
            "obs": torch.zeros((args.num_steps, args.num_envs) + envs.single_observation_space.shape).to(device),
            "actions": torch.zeros((args.num_steps, args.num_envs) + envs.single_action_space.shape).to(device),
            "logprobs": torch.zeros((args.num_steps, args.num_envs)).to(device),
            "rewards": torch.zeros((args.num_steps, args.num_envs)).to(device),
            "dones": torch.zeros((args.num_steps, args.num_envs)).to(device),
            "values": torch.zeros((args.num_steps, args.num_envs)).to(device),
            "priv_obs": None,
            "selected_slots": torch.zeros((args.num_steps, args.num_envs), dtype=torch.long, device=device),
            "teacher_slots": None,
            "legal_global_ids": torch.zeros(
                (args.num_steps, args.num_envs, args.max_legal_actions), dtype=torch.long, device=device),
            "legal_action_valid_mask": torch.zeros(
                (args.num_steps, args.num_envs, args.max_legal_actions), dtype=torch.bool, device=device),
            "legal_action_features": None,
            "action_masks": None,
            # Columns written at each step (--trim-legal-padding writes fewer and zeroes what a wider earlier
            # rollout left there, so the buffers hold exactly what full-width writes would).
            "legal_width": [0] * args.num_steps,
        }
        if privileged_critic is not None:
            R["priv_obs"] = torch.zeros((args.num_steps, args.num_envs) + envs.single_observation_space.shape).to(device)
        if teacher_mode is not None:
            R["teacher_slots"] = torch.full((args.num_steps, args.num_envs), -1, dtype=torch.long, device=device)
        if args.actor_mode == "legal_features":
            R["legal_action_features"] = torch.zeros(
                (args.num_steps, args.num_envs, args.max_legal_actions, args.legal_action_feature_dim),
                dtype=torch.float32, device=device)
        if args.actor_mode == "dense_debug":
            R["action_masks"] = torch.zeros(
                (args.num_steps, args.num_envs, envs.single_action_space.n), dtype=torch.bool, device=device)
        return R

    rollout_buffer_sets = [_alloc_rollout_buffers() for _ in range(2 if args.async_update else 1)]

    def _bind_rollout_buffers(R):
        global obs, actions, logprobs, rewards, dones, values, priv_obs, selected_slots, teacher_slots_buf
        global legal_global_ids_buf, legal_action_valid_mask_buf, legal_action_features_buf, action_masks
        obs, actions, logprobs, rewards, dones, values = (
            R["obs"], R["actions"], R["logprobs"], R["rewards"], R["dones"], R["values"])
        priv_obs, selected_slots, teacher_slots_buf = R["priv_obs"], R["selected_slots"], R["teacher_slots"]
        legal_global_ids_buf, legal_action_valid_mask_buf = R["legal_global_ids"], R["legal_action_valid_mask"]
        legal_action_features_buf, action_masks = R["legal_action_features"], R["action_masks"]

    def _store_legal_step(R, step, ids, valid, feats):
        """Write one step's legal tensors (width k <= max_legal_actions) into the rollout buffers."""
        k, prev = int(ids.shape[1]), int(R["legal_width"][step])
        R["legal_global_ids"][step, :, :k] = ids
        R["legal_action_valid_mask"][step, :, :k] = valid
        if feats is not None:
            R["legal_action_features"][step, :, :k] = feats
        if prev > k:
            R["legal_global_ids"][step, :, k:prev] = 0
            R["legal_action_valid_mask"][step, :, k:prev] = False
            if feats is not None:
                R["legal_action_features"][step, :, k:prev] = 0
        R["legal_width"][step] = k

    _bind_rollout_buffers(rollout_buffer_sets[0])

    start_iteration, start_global_step = 1, 0
    if resume_state is not None:
        agent.load_state_dict(torch.load(resume_checkpoint, map_location=device, weights_only=True))
        if privileged_critic is not None:
            pc_path = privileged_critic_path(resume_checkpoint)
            if not os.path.isfile(pc_path):
                raise SystemExit(f"--resume: {pc_path} is missing")
            privileged_critic.load_state_dict(torch.load(pc_path, map_location=device, weights_only=True))
        optimizer.load_state_dict(resume_state["optimizer"])
        resume_lib.restore_return_normalizer(return_normalizer, resume_state["return_normalizer"])
        extras = resume_state.get("extras") or {}
        if privileged_critic is not None:
            privileged_critic_guard.flat_updates = int(extras.get("privileged_critic_flat_updates", 0))
            privileged_critic_reinits = int(extras.get("privileged_critic_reinits", 0))
        start_iteration = int(resume_state["iteration"]) + 1
        start_global_step = int(resume_state["global_step"])
    # TRY NOT TO MODIFY: start the game
    global_step = start_global_step
    profiler.start_perf = time.perf_counter()
    start_time = time.time()
    t0_env_reset = time.perf_counter()
    # A resumed run starts fresh episodes; offsetting the reset seed avoids replaying the run's first games.
    next_obs, reset_infos = envs.reset(seed=args.seed + (start_iteration - 1) * 7919)
    if resume_state is not None:
        resume_lib.restore_rng(resume_state["rng"])

    def _resume_extras():
        if privileged_critic is None:
            return {}
        return {"privileged_critic_flat_updates": int(privileged_critic_guard.flat_updates),
                "privileged_critic_reinits": int(privileged_critic_reinits)}

    def _save_checkpoint(path, completed_iteration, step_count, reason):
        """Weights + sidecar + resume bundle; returns the path. Used by periodic saves and by stop requests."""
        torch.save(agent.state_dict(), path)
        if privileged_critic is not None:
            torch.save(privileged_critic.state_dict(), privileged_critic_path(path))
        try:
            with open(path + ".action_interface.json", "w", encoding="utf-8") as f:
                json.dump(action_interface_meta, f, indent=2, sort_keys=True, default=str)
        except Exception as e:
            print(f"warning: failed to save action interface metadata: {e}")
        resume_lib.save_resume_bundle(path, global_step=step_count, iteration=completed_iteration, optimizer=optimizer,
                                      args=args, return_normalizer=return_normalizer, extras=_resume_extras(),
                                      reason=reason)
        return path

    # The last state that a resume can continue from exactly: after `completed` iterations.
    resume_point = {"completed": start_iteration - 1, "global_step": start_global_step}

    def _save_on_terminate():
        if not args.save_model:
            return
        if args.async_update:
            try:
                _finish_pending_update()  # never save weights the learner thread is still changing
            except BaseException as e:
                print(f"warning: the in-flight update failed while stopping: {e}")
        path = os.path.join(run_dir, f"model_checkpoint_{global_step}.cleanrl_model")
        _save_checkpoint(path, resume_point["completed"], resume_point["global_step"], "SIGTERM")
        print(f"checkpoint_saved={path} (SIGTERM; resumes after iteration {resume_point['completed']})", flush=True)
        _write_resume_marker("SIGTERM")

    def _write_resume_marker(reason):
        # Lets the sbatch script resubmit the run (AUTO_RESUME=1): logs/resume_<job id>.txt holds the run dir.
        job = os.environ.get("SLURM_JOB_ID")
        if job:
            try:
                os.makedirs("logs", exist_ok=True)
                with open(os.path.join("logs", f"resume_{job}.txt"), "w", encoding="utf-8") as f:
                    f.write(os.path.abspath(run_dir) + "\n" + reason + "\n")
            except OSError as e:
                print(f"warning: could not write the resume marker: {e}")

    stop_requests = resume_lib.StopRequests(run_dir, on_terminate=_save_on_terminate)
    stopped_early = None
    profiler.add("trainer/envs_reset_wall", time.perf_counter() - t0_env_reset)
    t0_reset_tensor = time.perf_counter()
    next_obs = torch.Tensor(next_obs).to(device)
    profiler.add("trainer/reset_tensor_conversion", time.perf_counter() - t0_reset_tensor)
    profiler.ingest_env_profile_infos(reset_infos, args.num_envs)
    next_done = torch.zeros(args.num_envs).to(device)
    combat_outcome_window = deque(maxlen=100)
    combat_potential_window = deque(maxlen=100)
    combat_games_completed = 0
    # End-of-game diagnostics (engine-side), rolling over the last 100 finished combat games.
    combat_end_keys = ("combat_end_enemy_cities", "combat_end_own_cities", "combat_end_enemy_capitals_held",
                       "combat_end_min_unit_dist_to_enemy_capital", "combat_first_contact_tick")
    combat_end_windows = {key: deque(maxlen=100) for key in combat_end_keys}
    # Closest unit to the enemy capital, split by result (a win ends on the capital, so the pooled mean hides timeouts).
    combat_dist_by_outcome = {o: deque(maxlen=100) for o in ("win", "loss", "timeout")}
    # End-of-game totals (combat_end_raw_*) and per-game reward by component (combat_end_component_*), logged
    # both as a 100-game rolling mean and as an exponential moving average over games (alpha = 2/101, a
    # comparable ~100-game horizon that weights recent games more and has no hard cut-off).
    combat_breakdown_windows = {}
    combat_outcome_500 = {}
    combat_ema = {}
    COMBAT_EMA_ALPHA = 2.0 / 101.0

    # Self-play league: per-opponent picks and results over all env workers (combat_selfplay.LeagueStatsTracker).
    league_stats = None
    league_stats_path = os.path.join(run_dir, "league_stats.json")
    if _env_flag_bool("POLYVISION_COMBAT_LEAGUE", default=False):
        from pol_env.Tribes.py.combat_selfplay import LeagueStatsTracker
        league_stats = LeagueStatsTracker(power=float(os.environ.get("POLYVISION_COMBAT_LEAGUE_PFSP_POWER", "2")))
    league_games_since_log = 0

    def combat_track(key, value):
        combat_breakdown_windows.setdefault(key, deque(maxlen=100)).append(float(value))
        combat_ema[key] = float(value) if key not in combat_ema else (
            (1.0 - COMBAT_EMA_ALPHA) * combat_ema[key] + COMBAT_EMA_ALPHA * float(value))
    next_action_mask = None
    next_legal_global_ids = None
    next_legal_action_valid_mask = None
    next_legal_action_features = None
    if args.actor_mode == "dense_debug":
        t0_extract_mask = time.perf_counter()
        next_action_mask = _extract_vector_action_mask(
            reset_infos,
            args.num_envs,
            envs.single_action_space.n,
            device,
        )
        profiler.add("trainer/reset_info_extract", time.perf_counter() - t0_extract_mask)
        if next_action_mask.shape[-1] != envs.single_action_space.n:
            raise RuntimeError(
                f"action_mask.shape[-1]={next_action_mask.shape[-1]} does not match action space n={envs.single_action_space.n}"
            )
    else:
        t0_extract_legal = time.perf_counter()
        next_legal_global_ids, next_legal_action_valid_mask = _extract_vector_legal_tensors(
            reset_infos,
            args.num_envs,
            int(args.max_legal_actions),
            envs.single_action_space.n,
            device,
            trim=legal_trim,
        )
        profiler.add("trainer/reset_info_extract", time.perf_counter() - t0_extract_legal)
        if args.actor_mode == "legal_features":
            t0_extract_features = time.perf_counter()
            next_legal_action_features = _extract_vector_legal_feature_tensors(
                reset_infos,
                args.num_envs,
                int(args.max_legal_actions),
                int(args.legal_action_feature_dim),
                device,
                width=int(next_legal_global_ids.shape[1]),
            )
            profiler.add("trainer/reset_feature_extract", time.perf_counter() - t0_extract_features)
    next_priv_obs = None
    if privileged_critic is not None:
        from py_rl.cleanrl.cleanrl.privileged_critic import extract_privileged_obs
        next_priv_obs = extract_privileged_obs(reset_infos, args.num_envs, priv_obs.shape[-1], device)
    next_teacher_slots = None
    teacher_workers_enabled = teacher_mode is not None
    if teacher_mode is not None:
        next_teacher_slots = extract_teacher_slots(reset_infos, args.num_envs, next_legal_action_valid_mask)
        # The Phase 1 teacher labels every decision; the combat teacher only tactical ones (-1 elsewhere).
        if teacher_mode == "lookahead_visible" and not bool((next_teacher_slots >= 0).all()):
            raise RuntimeError(f"--teacher is set but the envs did not report {TEACHER_SLOT_INFO_KEY} after reset")
    # Structural checks look at the network itself (inside the --norm-obs wrapper, if any).
    agent_net = agent.policy if isinstance(agent, ObsNormalizedAgent) else agent
    if args.actor_mode == "dense_debug":
        if agent_net.actor[-1].out_features != envs.single_action_space.n:
            raise RuntimeError(
                f"ppo_policy_output_dim={agent_net.actor[-1].out_features} does not match env.action_space.n={envs.single_action_space.n}"
            )
    else:
        if getattr(agent_net, "composed_actions", False):
            pass  # No per-ID table; the agent checked its type table against action_space.n.
        elif agent_net.action_embedding is None:
            raise RuntimeError("legal action modes require action_embedding to be initialized.")
        elif int(agent_net.action_embedding.num_embeddings) != int(envs.single_action_space.n):
            raise RuntimeError(
                f"action_embedding.num_embeddings={agent_net.action_embedding.num_embeddings} "
                f"does not match env.action_space.n={envs.single_action_space.n}"
            )
        if args.actor_mode == "legal_features":
            if agent_net.action_feature_encoder is None or agent_net.action_scorer is None:
                raise RuntimeError("legal_features mode requires action_feature_encoder and action_scorer.")
            if int(agent_net.legal_action_feature_dim) != int(args.legal_action_feature_dim):
                raise RuntimeError(
                    f"agent.legal_action_feature_dim={agent_net.legal_action_feature_dim} "
                    f"does not match args.legal_action_feature_dim={args.legal_action_feature_dim}"
                )
            feature_dim_values = _extract_vector_field(reset_infos, "legal_action_feature_dim", args.num_envs, default_value=None)
            reported_feature_dim = next((int(v) for v in feature_dim_values if v is not None), None)
            if reported_feature_dim is not None and reported_feature_dim != int(args.legal_action_feature_dim):
                raise RuntimeError(
                    f"Reported legal_action_feature_dim={reported_feature_dim} "
                    f"does not match --legal-action-feature-dim={int(args.legal_action_feature_dim)}"
                )
    action_interface_meta = {
        "actor_mode": args.actor_mode,
        "network_arch": args.network_arch,
        "vector_autoreset_mode": "SameStep",
        "gymnasium_version": gym.__version__,
        "catalog_version": None,
        "phase1_opening_version": None,
        "phase1_environment_version": None,
        "canonicalizer_version": None,
        "map_width": None,
        "map_height": None,
        "observation_dim": int(np.prod(envs.single_observation_space.shape)),
        "action_space_n": int(envs.single_action_space.n),
        "action_catalog_fingerprint": None,
        "global_action_space_n": int(envs.single_action_space.n),
        "action_offset_table_hash": None,
        "max_legal_actions": int(args.max_legal_actions),
        "legal_action_feature_dim": int(args.legal_action_feature_dim),
        "legal_action_feature_version": None,
    }
    if args.norm_obs:
        # Load-bearing: evaluators wrap the policy in the same normaliser (stats are in the state_dict).
        action_interface_meta["observation_normalization"] = OBS_NORMALIZATION_VERSION
    if args.norm_returns:
        # Informational only: reward scaling is training-only and does not change inference.
        action_interface_meta["return_normalization"] = "running_return_std_v1"
    if teacher_mode is not None:
        # Informational only: kickstarting changes the loss during training, not what a checkpoint sees or does.
        action_interface_meta["training_teacher"] = {
            "mode": teacher_mode, "coef": float(args.teacher_coef), "decay_frac": float(args.teacher_decay_frac),
            "loss": "kickstart_cross_entropy_v1",
        }
    if anchor_teacher:
        action_interface_meta["training_teacher"] = {
            "mode": "checkpoint", "path": anchor_teacher, "coef": float(args.teacher_coef),
            "decay_frac": float(args.teacher_decay_frac), "loss": "anchor_kl_v1"}
    for k in [
        "catalog_version",
        "phase1_opening_version",
        "phase1_environment_version",
        "canonicalizer_version",
        "map_width",
        "map_height",
        "observation_dim",
        "action_space_n",
        "action_catalog_fingerprint",
        "global_action_space_n",
        "action_offset_table_hash",
        "max_legal_actions",
        "legal_action_feature_version",
    ]:
        vals = _extract_vector_field(reset_infos, k, args.num_envs, default_value=None)
        first = next((v for v in vals if v is not None), None)
        action_interface_meta[k] = first
    if action_interface_meta.get("global_action_space_n") is not None:
        if int(action_interface_meta["global_action_space_n"]) != int(envs.single_action_space.n):
            raise RuntimeError(
                f"Reported global_action_space_n={action_interface_meta['global_action_space_n']} "
                f"does not match env action space n={envs.single_action_space.n}"
            )
    # Loaded before any update (also --async-update's learner thread): frozen, no gradients, read only. Refused if
    # its action interface differs from this run's (its embeddings would read the wrong slots).
    anchor_agent = load_anchor(anchor_teacher, envs, device, expected_meta=action_interface_meta) if anchor_teacher else None
    info_mode_values = _extract_vector_field(reset_infos, "info_mode", args.num_envs, default_value=None)
    detected_info_mode = next((str(v).strip().lower() for v in info_mode_values if v is not None), "fast")
    debug_chart_mode = detected_info_mode == "debug"
    print(
        "[ACTION_INTERFACE] "
        f"actor_mode={args.actor_mode} "
        f"autoreset=SameStep gymnasium={gym.__version__} "
        f"gamma={args.gamma} gamma_per_turn={args.gamma_per_turn} "
        f"info_mode={detected_info_mode} "
        f"catalog_version={action_interface_meta.get('catalog_version')} "
        f"action_space_n={envs.single_action_space.n} "
        f"max_legal_actions={args.max_legal_actions}"
    )
    if args.init_from:
        init_report = apply_init_from(
            agent, args.init_from, target_meta=action_interface_meta, network_arch=args.network_arch,
            reset=args.init_from_reset, fold_scalars=bool(args.init_from_fold_scalars),
        )
        for line in format_report(init_report):
            print(line)
        # Recorded with every checkpoint so a warm-started model's lineage is visible.
        action_interface_meta["init_from"] = {k: v for k, v in init_report.items() if k != "kept_fresh"}
        action_interface_meta["init_from"]["kept_fresh_count"] = len(init_report["kept_fresh"])
    if privileged_critic is not None:
        # Training-only: the policy checkpoint is unaffected; recorded so the run's lineage is visible.
        action_interface_meta["privileged_critic"] = PRIVILEGED_CRITIC_VERSION
        if args.init_from:
            action_interface_meta["privileged_critic_init"] = "loaded" if privileged_critic_loaded else "fresh"
    if resume_state is not None:
        action_interface_meta["resumed_from"] = {"checkpoint": os.path.basename(resume_checkpoint),
                                                 "global_step": start_global_step}
    writer.add_text("meta/action_interface", json.dumps(action_interface_meta, sort_keys=True, default=str))

    game_engine = None
    if args.game_store:
        if args.actor_mode == "dense_debug":
            raise ValueError("--game-store needs a legal-action actor mode (legal_only or legal_features)")
        from py_rl.cleanrl.cleanrl.game_store.engine import GameReplayEngine, GameStoreConfig

        store_dir = args.game_store_dir or (os.path.join(run_dir, "game_store") if args.save_model else None)
        game_engine = GameReplayEngine(
            GameStoreConfig(
                selector=args.game_store_selector, learner=args.game_store_learner, payload=args.game_store_payload,
                budget_mb=args.game_store_budget_mb, max_games=args.game_store_max_games, alpha=args.game_store_alpha,
                half_life=args.game_store_half_life, coef=args.game_store_coef, updates=args.game_store_updates,
                batch_size=args.game_store_batch_size, games_per_batch=args.game_store_games_per_batch,
                min_games=args.game_store_min_games, start_step=args.game_store_start_step,
                obs_dtype=args.game_store_obs_dtype, save_dir=store_dir, save_every=args.game_store_save_every,
                load_dir=args.game_store_load_dir, seed=args.seed,
            ),
            num_envs=args.num_envs, gamma=args.gamma, per_turn=args.gamma_per_turn, device=device,
            max_grad_norm=args.max_grad_norm,
            extra_meta={"run_name": run_name, "network_arch": args.network_arch},
        )
        print(f"[GAME_STORE] selector={game_engine.selector.describe()} learner={game_engine.learner.describe()} "
              f"payload={args.game_store_payload} budget_mb={args.game_store_budget_mb} dir={store_dir}")

    # --async-update: the rollout acts with a copy of the policy (policy_net) that is refreshed after each update;
    # behaviour_net keeps the parameters that collected the rollout being updated on (for the old-logprob check).
    policy_net = agent
    behaviour_net = agent
    learner_stream = None
    learner_pool = None
    pending_update = {"future": None, "iteration": None, "global_step": None}
    deferred_checkpoints = []
    class _NoGradScaler:
        """fp32/bf16: plain backward and step (torch.amp.GradScaler needs torch 2.3+; the requirements allow 2.2)."""

        def scale(self, loss):
            return loss

        def unscale_(self, _optimizer):
            pass

        def step(self, opt):
            opt.step()

        def update(self):
            pass

    grad_scaler = torch.amp.GradScaler(device.type) if update_autocast_dtype is torch.float16 else _NoGradScaler()
    if args.async_update:
        import copy
        from concurrent.futures import ThreadPoolExecutor

        policy_net, behaviour_net = copy.deepcopy(agent), copy.deepcopy(agent)
        for _net in (policy_net, behaviour_net):
            _net.requires_grad_(False)
        learner_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ppo-learner")
        if device.type == "cuda":
            learner_stream = torch.cuda.Stream()
        # Informational (training only): rollout k+1 is collected with the parameters from before update k.
        action_interface_meta["training_async_update"] = {"version": "async_update_v1", "policy_lag_updates": 1}
        print("[LEARNER] --async-update: rollouts act with the parameters one update behind the learner")
    if args.trim_legal_padding:
        action_interface_meta["training_legal_padding"] = "trimmed_to_batch_max_v1"
    if args.update_precision != "fp32":
        action_interface_meta["training_update_precision"] = args.update_precision

    def _finish_pending_update():
        """--async-update: wait for the learner, log its scalars at its rollout's step, advance the resume point,
        then write the checkpoints the rollout deferred (the learner's weights are stable only now)."""
        fut = pending_update["future"]
        if fut is not None:
            pending_update["future"] = None
            logs, _ = fut.result()
            for name, value in logs:
                log_scalar(name, value, pending_update["global_step"])
            speed["update_s"] = dict(logs).get("perf/update_s", 0.0)
            resume_point["completed"], resume_point["global_step"] = pending_update["iteration"], pending_update["global_step"]
        while deferred_checkpoints:
            checkpoint_path = os.path.join(run_dir, f"model_checkpoint_{deferred_checkpoints.pop(0)}.cleanrl_model")
            t0_ckpt = time.perf_counter()
            _save_checkpoint(checkpoint_path, resume_point["completed"], resume_point["global_step"], "periodic")
            print(f"checkpoint_saved={checkpoint_path}")
            profiler.add("trainer/checkpoint_save", time.perf_counter() - t0_ckpt)

    def _run_ppo_update(R, boot, it, rollout_step, teacher_coef_now, behaviour_net):
        """The PPO update on one rollout (buffers R, bootstrap tensors boot) for iteration `it`. Runs in the main
        thread, or with --async-update in the learner thread while the next rollout is collected. Returns the
        scalars to log (at the rollout's step) and the teacher statistics; the main thread does the logging.
        behaviour_net holds the parameters that collected R (the old-logprob check recomputes with it)."""
        global privileged_critic_reinits
        t0_update = time.perf_counter()
        out = []
        # Annealing the rate if instructed to do so.
        if args.anneal_lr:
            frac = 1.0 - (it - 1.0) / args.num_iterations
            optimizer.param_groups[0]["lr"] = frac * args.learning_rate
        obs, actions, logprobs, rewards = R["obs"], R["actions"], R["logprobs"], R["rewards"]
        dones, values, priv_obs, selected_slots = R["dones"], R["values"], R["priv_obs"], R["selected_slots"]
        teacher_slots_buf = R["teacher_slots"]
        next_obs, next_done, next_priv_obs = boot["next_obs"], boot["next_done"], boot["next_priv_obs"]

        # bootstrap value if not done (rollout buffers R)
        with torch.no_grad():
            if privileged_critic is not None:
                # The rollout's value estimates (from the policy's own head) are replaced by the privileged critic's.
                # copy_ keeps the buffer object the overlap stepper writes into.
                values.copy_(privileged_critic.values(priv_obs.reshape(-1, priv_obs.shape[-1])).view(args.num_steps, args.num_envs))
                next_value = privileged_critic.values(next_priv_obs).reshape(1, -1)
            else:
                next_value = agent.get_value(next_obs).reshape(1, -1)
            step_discounts = None
            if args.gamma_per_turn:
                step_discounts = per_turn_discounts(actions.long(), args.gamma).to(rewards.dtype)
            advantages, returns = compute_gae(
                rewards, values, dones, next_value, next_done, args.gamma, args.gae_lambda, step_discounts
            )
            if privileged_critic is not None:
                # Value normalisation: move the return statistics to this rollout (outputs preserved) before training.
                privileged_critic.update_return_stats(returns)

        if game_engine is not None:
            # Saved-game engine: split this rollout (buffers R; under --async-update the learner thread, which the
            # rollout never touches) into finished games. The reward scale is the one captured with the rollout.
            game_engine.ingest(
                obs=obs, legal_ids=R["legal_global_ids"], legal_valid=R["legal_action_valid_mask"],
                selected_slots=selected_slots, actions=actions, logprobs=logprobs, values=values, rewards=rewards,
                dones=dones, next_done=next_done, legal_features=R["legal_action_features"], global_step=rollout_step,
                reward_scale=boot["reward_scale"],
            )

        # flatten the batch
        b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + envs.single_action_space.shape)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)
        b_priv_obs = priv_obs.reshape(-1, priv_obs.shape[-1]) if priv_obs is not None else None
        b_action_masks = None
        b_selected_slots = selected_slots.reshape(-1)
        b_teacher_slots = teacher_slots_buf.reshape(-1) if teacher_slots_buf is not None else None
        critic_warmup_now = rollout_step <= int(args.critic_warmup_steps)
        use_teacher_loss = (not critic_warmup_now and b_teacher_slots is not None and teacher_coef_now > 0.0
                            and bool((b_teacher_slots >= 0).any()))
        use_anchor_loss = anchor_agent is not None and not critic_warmup_now and teacher_coef_now > 0.0
        # Both losses go through teacher_ce: the modes are exclusive (an anchor run has no teacher_mode / labels).
        assert not (use_anchor_loss and use_teacher_loss), "--teacher checkpoint: and a kickstart teacher are exclusive"
        teacher_ce_sum, teacher_ce_n, teacher_argmax_agree, teacher_argmax_n = 0.0, 0, 0, 0
        b_legal_global_ids = R["legal_global_ids"].reshape((-1, int(args.max_legal_actions)))
        b_legal_action_valid_mask = R["legal_action_valid_mask"].reshape((-1, int(args.max_legal_actions)))
        b_legal_action_features = None
        if args.actor_mode == "legal_features":
            b_legal_action_features = R["legal_action_features"].reshape(
                (-1, int(args.max_legal_actions), int(args.legal_action_feature_dim))
            )
        if args.actor_mode == "dense_debug":
            b_action_masks = R["action_masks"].reshape((-1, envs.single_action_space.n))
        # --trim-legal-padding: each forward pass sees the slots up to its batch's last valid one.
        b_widths = None
        if args.trim_legal_padding and args.actor_mode in ("legal_only", "legal_features"):
            b_widths = legal_widths_per_row(b_legal_action_valid_mask)
            out.append(("charts/update_legal_width_max", float(b_widths.max())))

        def _legal_batch(inds):
            """(ids, valid, features) for sample indices inds (None = the whole batch), trimmed if requested."""
            k = int(args.max_legal_actions)
            if b_widths is not None:
                k = round_legal_width(b_widths.max() if inds is None else b_widths[inds].max(), legal_trim, k)
            sel = slice(None) if inds is None else inds
            feats = None
            if b_legal_action_features is not None:
                feats = b_legal_action_features[sel, :k] if k < int(args.max_legal_actions) else b_legal_action_features[sel]
            if k < int(args.max_legal_actions):
                return b_legal_global_ids[sel, :k], b_legal_action_valid_mask[sel, :k], feats
            return b_legal_global_ids[sel], b_legal_action_valid_mask[sel], feats

        if args.actor_mode in ("legal_only", "legal_features"):
            with torch.no_grad():
                slot_valid = b_legal_action_valid_mask.gather(1, b_selected_slots.unsqueeze(1)).squeeze(1)
                if not bool(torch.all(slot_valid)):
                    raise RuntimeError("Pre-update invariant failed: selected_slot points to invalid slot.")
                slot_global_ids = b_legal_global_ids.gather(1, b_selected_slots.unsqueeze(1)).squeeze(1)
                if not bool(torch.equal(slot_global_ids.long(), b_actions.long().view(-1))):
                    raise RuntimeError("Pre-update invariant failed: selected_slot does not map to selected_global_id.")
                all_ids, all_valid, all_feats = _legal_batch(None)
                _, _, recomputed_old_logprob, _, _ = behaviour_net.get_action_and_value(
                    b_obs,
                    legal_global_ids=all_ids,
                    legal_action_valid_mask=all_valid,
                    legal_action_features=all_feats if args.actor_mode == "legal_features" else None,
                    selected_slot=b_selected_slots,
                )
                max_abs_diff = float(torch.max(torch.abs(recomputed_old_logprob - b_logprobs)).item())
                out.append(("losses/old_logprob_recompute_max_abs_diff", max_abs_diff))
                if max_abs_diff > float(args.old_logprob_recompute_tol):
                    raise RuntimeError(
                        f"Pre-update old_logprob invariant failed: max_abs_diff={max_abs_diff:.8f} "
                        f"> tol={float(args.old_logprob_recompute_tol):.8f}"
                    )

        # Opponent-tribe guess (--opponent-tribe-aux-coef): labels from the privileged observation.
        tribe_aux = None
        if float(args.opponent_tribe_aux_coef) > 0.0 and b_priv_obs is not None:
            from py_rl.cleanrl.cleanrl.tribe_guess import TribeGuessAux
            tribe_aux = TribeGuessAux(b_obs, b_priv_obs, max_turns=int(os.environ.get("POLYVISION_MAX_TURNS", "20")))

        # Optimizing the policy and value network
        t0_ppo_update = time.perf_counter()
        b_inds = np.arange(args.batch_size)
        clipfracs = []
        pcritic_grad_norms = []
        epochs_completed = 0
        teacher_ce = None
        first_mb_abs_logratio = None
        amp_on = update_autocast_dtype is not None
        for epoch in range(args.update_epochs):
            epochs_completed = epoch + 1
            np.random.shuffle(b_inds)
            for start in range(0, args.batch_size, args.minibatch_size):
                end = start + args.minibatch_size
                mb_inds = b_inds[start:end]

                with (torch.autocast(device_type=device.type, dtype=update_autocast_dtype) if amp_on else contextlib.nullcontext()):
                    if args.actor_mode == "dense_debug":
                        _, _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                            b_obs[mb_inds],
                            action=b_actions.long()[mb_inds],
                            action_mask=b_action_masks[mb_inds],
                        )
                    else:
                        mb_slots = b_selected_slots[mb_inds]
                        mb_legal_ids, mb_legal_valid, mb_legal_features = _legal_batch(mb_inds)
                        if args.actor_mode != "legal_features":
                            mb_legal_features = None
                        slot_global_ids = mb_legal_ids.gather(1, mb_slots.unsqueeze(1)).squeeze(1)
                        if not bool(torch.equal(slot_global_ids.long(), b_actions.long().view(-1)[mb_inds])):
                            raise RuntimeError("Minibatch invariant failed: legal_global_ids_padded[selected_slot] != selected_global_id.")
                        _, _, newlogprob, entropy, newvalue, *mb_dist = agent.get_action_and_value(
                            b_obs[mb_inds],
                            legal_global_ids=mb_legal_ids,
                            legal_action_valid_mask=mb_legal_valid,
                            legal_action_features=mb_legal_features,
                            selected_slot=mb_slots,
                            return_distribution=use_teacher_loss or use_anchor_loss,
                        )
                    if privileged_critic is not None and privileged_critic.value_norm:
                        pc_newvalue = privileged_critic.normalized(b_priv_obs[mb_inds])
                    elif privileged_critic is not None:
                        pc_newvalue = privileged_critic(b_priv_obs[mb_inds])
                tribe_guess_ce = None
                if tribe_aux is not None:
                    tribe_guess_ce = tribe_aux.loss(unwrap_policy(agent).last_tribe_guess_logits, mb_inds,
                                                    record=epoch == 0)
                if amp_on:
                    # Losses in float32 (the network ran under autocast).
                    newlogprob, entropy, newvalue = newlogprob.float(), entropy.float(), newvalue.float()
                    if privileged_critic is not None:
                        pc_newvalue = pc_newvalue.float()
                if args.actor_mode != "dense_debug" and use_anchor_loss:
                    # KL(anchor || policy) over the same (possibly trimmed) legal slots, in float32 (anchor_kl.py)
                    teacher_ce = anchor_kl(anchor_agent, mb_dist[0], b_obs[mb_inds], mb_legal_ids, mb_legal_valid,
                                           mb_legal_features)
                    teacher_ce_sum += float(teacher_ce.item()) * len(mb_inds)
                    teacher_ce_n += len(mb_inds)
                if args.actor_mode != "dense_debug" and use_teacher_loss:
                    mb_teacher = b_teacher_slots[mb_inds]
                    teacher_ce, n_lab = kickstart_cross_entropy(mb_dist[0], mb_teacher)
                    if n_lab > 0:
                        teacher_ce_sum += float(teacher_ce.item()) * n_lab
                        teacher_ce_n += n_lab
                        with torch.no_grad():
                            lab = mb_teacher >= 0
                            greedy = mb_dist[0].logits.argmax(dim=-1)
                            teacher_argmax_agree += int((greedy[lab] == mb_teacher[lab]).sum().item())
                            teacher_argmax_n += n_lab
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()
                if first_mb_abs_logratio is None:
                    # Before any step this measures only numerical noise (precision, trimming) or, with
                    # --async-update, the one-update policy lag.
                    first_mb_abs_logratio = float(logratio.detach().abs().mean().item())

                with torch.no_grad():
                    # calculate approx_kl http://joschu.net/blog/kl-approx.html
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]

                mb_advantages = b_advantages[mb_inds]
                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                # Policy loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                if privileged_critic is not None and privileged_critic.value_norm:
                    # Standardised targets (PopArt value normalisation); --clip-vloss's range applies in those units.
                    newvalue = pc_newvalue.view(-1)
                    v_target = privileged_critic.normalize_returns(b_returns[mb_inds])
                    v_old = privileged_critic.normalize_returns(b_values[mb_inds])
                else:
                    if privileged_critic is not None:
                        newvalue = pc_newvalue
                    newvalue = newvalue.view(-1)
                    v_target = b_returns[mb_inds]
                    v_old = b_values[mb_inds]
                if args.clip_vloss:
                    v_loss_unclipped = (newvalue - v_target) ** 2
                    v_clipped = v_old + torch.clamp(
                        newvalue - v_old,
                        -args.clip_coef,
                        args.clip_coef,
                    )
                    v_loss_clipped = (v_clipped - v_target) ** 2
                    v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                    v_loss = 0.5 * v_loss_max.mean()
                else:
                    v_loss = 0.5 * ((newvalue - v_target) ** 2).mean()

                entropy_loss = entropy.mean()
                if critic_warmup_now:
                    # Critic warm-up: value loss only, and only the critic head moves (gradients elsewhere dropped,
                    # so Adam leaves those parameters exactly as they are).
                    loss = v_loss * args.vf_coef
                else:
                    loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef
                    if teacher_ce is not None:
                        # Kickstarting: cross-entropy to the teacher's legal slot, weighted by the decaying coefficient.
                        loss = loss + teacher_coef_now * teacher_ce
                    if tribe_guess_ce is not None:
                        loss = loss + float(args.opponent_tribe_aux_coef) * tribe_guess_ce

                optimizer.zero_grad()
                grad_scaler.scale(loss).backward()
                if critic_warmup_now:
                    for p in non_critic_params:
                        p.grad = None
                grad_scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                if privileged_critic is not None:
                    pcritic_grad_norms.append(float(nn.utils.clip_grad_norm_(privileged_critic.parameters(), args.max_grad_norm)))
                grad_scaler.step(optimizer)
                grad_scaler.update()

            if args.target_kl is not None and approx_kl > args.target_kl:
                break
        profiler.add("trainer/ppo_update", time.perf_counter() - t0_ppo_update)
        if game_engine is not None:
            replay_metrics = game_engine.update(agent, optimizer, rollout_step, reward_scale_now=boot["reward_scale"])
            for key, value in {**replay_metrics, **game_engine.log_metrics()}.items():
                out.append((f"game_store/{key}", value))

        # Observation statistics change only here, after the update, so each rollout and its PPO
        # update (including the old-logprob recompute check) see one fixed normalisation.
        if args.norm_obs:
            agent.obs_normalizer.update(b_obs)
            if privileged_critic is not None:
                privileged_critic.update_normalizer(b_priv_obs)

        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        # TRY NOT TO MODIFY: record rewards for plotting purposes
        out.append(("charts/learning_rate", optimizer.param_groups[0]["lr"]))
        if int(args.critic_warmup_steps) > 0:
            out.append(("charts/critic_warmup", float(critic_warmup_now)))
        if privileged_critic is not None and privileged_critic.value_norm:
            # Trained in standardised units; logged in return units so the curve stays comparable with older runs.
            out.append(("privileged_critic/value_loss_normalized", v_loss.item()))
            out.append(("losses/value_loss", v_loss.item() * float(privileged_critic.return_std()) ** 2))
        else:
            out.append(("losses/value_loss", v_loss.item()))
        out.append(("losses/policy_loss", pg_loss.item()))
        out.append(("losses/entropy", entropy_loss.item()))
        if tribe_aux is not None:
            out.extend(tribe_aux.scalars())
        out.append(("losses/old_approx_kl", old_approx_kl.item()))
        out.append(("losses/approx_kl", approx_kl.item()))
        out.append(("losses/clipfrac", np.mean(clipfracs)))
        out.append(("losses/explained_variance", explained_var))
        out.append(("losses/first_minibatch_abs_logratio", first_mb_abs_logratio))
        # A collapsed critic shows up as value_std ~ 0 (explained_variance then sits at exactly 0).
        out.append(("losses/value_mean", float(np.mean(y_pred))))
        out.append(("losses/value_std", float(np.std(y_pred))))
        out.append(("losses/return_std", float(np.std(y_true))))
        if privileged_critic is not None:
            # Critic health (CHANGELOG 080): feature spread, tanh saturation, grad norm, return statistics.
            pc_diag = privileged_critic.diagnostics(b_priv_obs[: min(4096, b_priv_obs.shape[0])])
            for k, v in pc_diag.items():
                out.append((f"privileged_critic/{k}", v))
            if pcritic_grad_norms:
                out.append(("privileged_critic/grad_norm", float(np.mean(pcritic_grad_norms))))
            if privileged_critic.value_norm:
                out.append(("privileged_critic/return_mean", float(privileged_critic.return_mean)))
                out.append(("privileged_critic/return_scale", float(privileged_critic.return_std())))
            # Flat-critic guard: predictions with no spread while the returns have some.
            pc_value_std, pc_return_std = float(np.std(y_pred)), float(np.std(y_true))
            if privileged_critic_guard.observe(pc_value_std, pc_return_std):
                msg = (f"[PRIVILEGED_CRITIC] FLAT CRITIC at step {rollout_step}: value_std={pc_value_std:.3g} "
                       f"return_std={pc_return_std:.3g} for {privileged_critic_guard.patience} updates "
                       f"(tanh saturation {pc_diag['tanh1_sat_frac']:.2f}/{pc_diag['tanh2_sat_frac']:.2f})")
                if (args.privileged_critic_flat_action == "stop"
                        or privileged_critic_reinits >= int(args.privileged_critic_max_reinits)):
                    if wandb_run is not None:
                        try:
                            wandb_run.alert(title="Privileged critic collapsed", text=msg)
                        except Exception as e:  # alerts are best-effort; the stop below is what matters
                            print(f"warning: W&B alert failed: {e}")
                    raise SystemExit(msg + "; stopping (--privileged-critic-flat-action / max reinits)")
                privileged_critic_reinits += 1
                reinitialize_critic(privileged_critic, optimizer)
                print(msg + f"; reinitialising the critic ({privileged_critic_reinits}/{int(args.privileged_critic_max_reinits)})",
                      flush=True)
            print(f"[PRIVILEGED_CRITIC] step={rollout_step} value_std={pc_value_std:.3g} return_std={pc_return_std:.3g} "
                  + " ".join(f"{k}={v:.3g}" for k, v in pc_diag.items() if k != "value_std"), flush=True)
            out.append(("privileged_critic/flat_updates", privileged_critic_guard.flat_updates))
            out.append(("privileged_critic/reinits", privileged_critic_reinits))
        out.append(("losses/epochs_completed", epochs_completed))
        if learner_stream is not None:
            learner_stream.synchronize()
        profiler.add("trainer/update_total", time.perf_counter() - t0_update)
        out.append(("perf/update_s", time.perf_counter() - t0_update))
        if use_anchor_loss and teacher_ce_n > 0:  # logged with the update's scalars (also under --async-update)
            out.append(("losses/anchor_kl", teacher_ce_sum / teacher_ce_n))
        teacher_stats = (teacher_ce_sum, teacher_ce_n, teacher_argmax_agree, teacher_argmax_n)
        return out, teacher_stats

    def _run_ppo_update_on_learner_stream(*a):
        """--async-update on CUDA: the learner thread's kernels go to their own stream (after the rollout's writes),
        so the rollout's device syncs do not wait for them."""
        with torch.cuda.stream(learner_stream):
            learner_stream.wait_event(a[-1])
            return _run_ppo_update(*a[:-1])

    speed = {"rollout_s": 0.0, "rollout_main_cpu_s": 0.0, "update_s": 0.0, "wait_s": 0.0, "last_print": time.perf_counter()}
    overlap_stepper = None
    if args.overlap_rollout:
        overlap_stepper = _make_overlap_stepper(
            args, envs, agent, device, profiler, values, actions, selected_slots, logprobs,
        )

    for iteration in range(start_iteration, args.num_iterations + 1):
        t0_rollout_iter = time.perf_counter()
        cpu0_rollout_iter = time.thread_time()  # the main thread's own CPU time: the serial part of a rollout
        # Per-iteration diagnostics for dashboard clarity.
        iter_valid_actions_sum = 0.0
        iter_valid_actions_count = 0
        iter_non_endturn_count = 0
        iter_action_count = 0
        iter_delta_spt_sum = 0.0
        iter_delta_spt_count = 0
        tm_missed_move_onto_visible_village_num = 0.0
        tm_move_onto_visible_village_available_den = 0.0
        tm_ignored_capture_num = 0.0
        tm_capture_available_den = 0.0
        tm_end_turn_with_capture_available_num = 0.0
        tm_end_turn_with_capture_available_den = 0.0
        tm_end_turn_with_level_up_num = 0.0
        tm_level_up_available_den = 0.0
        tm_missed_city_upgrade_completion_num = 0.0
        tm_completion_gather_available_den = 0.0
        tm_move_off_neutral_village_before_capture_num = 0.0
        tm_unit_on_neutral_village_capture_illegal_den = 0.0
        tm_end_turn_with_useful_move_num = 0.0
        tm_useful_move_available_den = 0.0

        teacher_coef_now = 0.0
        iter_teacher_labelled = 0
        iter_teacher_agree = 0
        if teacher_mode is not None or anchor_agent is not None:
            teacher_coef_now = teacher_coef_at(iteration, args.num_iterations, args.teacher_coef, args.teacher_decay_frac)
            if teacher_coef_now <= 0.0 and teacher_workers_enabled and args.teacher_disable_after_decay:
                envs.call("set_teacher_enabled", False)
                teacher_workers_enabled = False
                print(f"[TEACHER] coefficient reached 0 at iteration {iteration}; teacher search switched off")

        # The learning rate is annealed in _run_ppo_update (same value: it depends on the iteration only).
        rollout_max_legal = 0
        R = rollout_buffer_sets[(iteration - start_iteration) % len(rollout_buffer_sets)]
        _bind_rollout_buffers(R)
        for step in range(0, args.num_steps):
            prev_global_step = global_step
            global_step += args.num_envs
            obs[step] = next_obs
            dones[step] = next_done
            if priv_obs is not None:
                priv_obs[step] = next_priv_obs
            if args.actor_mode == "dense_debug":
                action_masks[step] = next_action_mask > 0
            else:
                _store_legal_step(R, step, next_legal_global_ids, next_legal_action_valid_mask,
                                  next_legal_action_features if args.actor_mode == "legal_features" else None)

            if overlap_stepper is not None:
                # Double-buffered: policy and env step interleaved per half; buffers rows [step] are written
                # by the stepper (values/actions/selected_slots/logprobs) with the usual env-column layout.
                t0_env_step = time.perf_counter()
                (next_obs, reward, terminations, truncations, infos), action = overlap_stepper.step(
                    step,
                    _overlap_policy_inputs(next_obs, next_legal_global_ids, next_legal_action_valid_mask,
                                           next_legal_action_features, next_action_mask),
                    last_step=step == args.num_steps - 1,
                )
                infos = _normalize_final_infos(infos, args.num_envs)
                profiler.add("trainer/overlap_step_wall", time.perf_counter() - t0_env_step)
                action_host = action.cpu().numpy()
            else:
                # ALGO LOGIC: action logic
                t0_policy = time.perf_counter()
                with torch.no_grad():
                    if args.actor_mode == "dense_debug":
                        action, action_slot, logprob, _, value = policy_net.get_action_and_value(
                            next_obs,
                            action_mask=next_action_mask,
                        )
                    else:
                        action, action_slot, logprob, _, value = policy_net.get_action_and_value(
                            next_obs,
                            legal_global_ids=next_legal_global_ids,
                            legal_action_valid_mask=next_legal_action_valid_mask,
                            legal_action_features=next_legal_action_features if args.actor_mode == "legal_features" else None,
                        )
                        slot_valid = next_legal_action_valid_mask.gather(1, action_slot.unsqueeze(1)).squeeze(1)
                        if not bool(torch.all(slot_valid)):
                            raise RuntimeError("Illegal selected_slot sampled in rollout (invalid/padded slot).")
                        selected_global_from_slot = next_legal_global_ids.gather(1, action_slot.unsqueeze(1)).squeeze(1)
                        if not bool(torch.equal(selected_global_from_slot.long(), action.long())):
                            raise RuntimeError("selected_global_id mismatch with selected_slot mapping during rollout.")
                    values[step] = value.flatten()
                profiler.add("trainer/policy_forward_action_selection", time.perf_counter() - t0_policy)
                actions[step] = action
                if action_slot is not None:
                    selected_slots[step] = action_slot.long()
                if teacher_slots_buf is not None:
                    teacher_slots_buf[step] = next_teacher_slots
                    labelled = next_teacher_slots >= 0
                    iter_teacher_labelled += int(labelled.sum().item())
                    iter_teacher_agree += int((labelled & (action_slot.long() == next_teacher_slots)).sum().item())
                logprobs[step] = logprob

                # TRY NOT TO MODIFY: execute the game and log data.
                t0_action_numpy = time.perf_counter()
                action_np = action.cpu().numpy()
                profiler.add("trainer/action_to_numpy", time.perf_counter() - t0_action_numpy)
                action_host = action_np
                t0_env_step = time.perf_counter()
                next_obs, reward, terminations, truncations, infos = envs.step(action_np)
                infos = _normalize_final_infos(infos, args.num_envs)
                profiler.add("trainer/envs_step_wall", time.perf_counter() - t0_env_step)
            profiler.ingest_env_profile_infos(infos, args.num_envs)
            if game_engine is not None:
                game_engine.note_infos(step, infos)
            if privileged_critic is not None:
                next_priv_obs = extract_privileged_obs(infos, args.num_envs, priv_obs.shape[-1], device)
            # Same-step vector autoreset stores completed episode info separately.
            combat_outcomes = _extract_vector_field(infos, "combat_outcome", args.num_envs)
            final_infos = infos.get("final_info", [])
            for env_idx in range(args.num_envs):
                if env_idx < len(final_infos) and isinstance(final_infos[env_idx], dict):
                    combat_outcomes[env_idx] = final_infos[env_idx].get("combat_outcome", combat_outcomes[env_idx])
            completed_combat = [v for v in combat_outcomes if v in ("win", "loss", "timeout")]
            if completed_combat:
                for outcome in ("win", "loss", "timeout"):
                    log_scalar(f"combat/{outcome}_rate", completed_combat.count(outcome) / len(completed_combat), global_step)
            # Final "who is ahead" potential of finished combat games (positive = we were ahead).
            end_potentials = [
                float(row["combat_potential"]) for row in final_infos
                if isinstance(row, dict) and row.get("combat_potential") is not None
            ]
            if end_potentials:
                log_scalar("combat/episode_end_potential", float(np.mean(end_potentials)), global_step)
            # Rolling means over the last 100 finished games; the per-step rates above jump between 0 and 1.
            if completed_combat:
                combat_outcome_window.extend(completed_combat)
                combat_games_completed += len(completed_combat)
                combat_potential_window.extend(end_potentials)
                for outcome in ("win", "loss", "timeout"):
                    log_scalar(f"combat/{outcome}_rate_last100",
                               combat_outcome_window.count(outcome) / len(combat_outcome_window), global_step)
                if combat_potential_window:
                    log_scalar("combat/episode_end_potential_last100", float(np.mean(combat_potential_window)), global_step)
                log_scalar("combat/games_completed", combat_games_completed, global_step)
                for row in final_infos:
                    if isinstance(row, dict) and row.get("combat_end_enemy_cities") is not None:
                        for key in combat_end_keys:
                            combat_end_windows[key].append(float(row.get(key, -1)))
                        dist = float(row.get("combat_end_min_unit_dist_to_enemy_capital", -1))
                        if row.get("combat_outcome") in combat_dist_by_outcome and dist >= 0:
                            combat_dist_by_outcome[row["combat_outcome"]].append(dist)
                for row in final_infos:
                    if not isinstance(row, dict) or row.get("combat_outcome") not in ("win", "loss", "timeout"):
                        continue
                    for outcome in ("win", "loss", "timeout"):
                        combat_track(f"outcome/{outcome}_rate", float(row["combat_outcome"] == outcome))
                        # A 500-game window for the trend: the 100-game one swings about +/-4 points from sampling alone.
                        combat_outcome_500.setdefault(outcome, deque(maxlen=500)).append(float(row["combat_outcome"] == outcome))
                    for metric_key, raw_value in row.items():
                        if metric_key.startswith("combat_end_raw_"):
                            combat_track("end_raw/" + metric_key[len("combat_end_raw_"):], raw_value)
                        elif metric_key.startswith("combat_end_techturn_") and float(raw_value) >= 0:
                            # Turn a tech was researched, averaged over the games that researched it.
                            combat_track("tech_turn/" + metric_key[len("combat_end_techturn_"):], raw_value)
                    comps = {k[len("combat_end_component_"):]: float(v) for k, v in row.items()
                             if k.startswith("combat_end_component_")}
                    if comps:
                        total_abs = sum(abs(v) for v in comps.values())
                        for comp_name, comp_value in comps.items():
                            combat_track(f"reward_component/{comp_name}", comp_value)
                            # Share of the game's total |reward| that came from this component.
                            combat_track(f"reward_share/{comp_name}", abs(comp_value) / total_abs if total_abs > 0 else 0.0)
                        combat_track("reward_component/total", sum(comps.values()))
                if league_stats is not None:
                    league_games_since_log += sum(int(league_stats.add(row)) for row in final_infos)
                    # Every ~200 league games: dozens of per-opponent keys, so not on every finished game.
                    if league_games_since_log >= 200:
                        league_games_since_log = 0
                        for name, value in league_stats.scalars().items():
                            log_scalar(name, value, global_step)
                        try:
                            with open(league_stats_path, "w") as fh:
                                json.dump({"global_step": int(global_step), "opponents": league_stats.table()}, fh, indent=1)
                        except OSError:
                            pass
                for outcome, window500 in combat_outcome_500.items():
                    log_scalar(f"combat_outcome/{outcome}_rate_last500", float(np.mean(window500)), global_step)
                for metric_key, metric_window in combat_breakdown_windows.items():
                    log_scalar(f"combat_{metric_key}_last100", float(np.mean(metric_window)), global_step)
                    log_scalar(f"combat_{metric_key}_ema", combat_ema[metric_key], global_step)
                for outcome, dists in combat_dist_by_outcome.items():
                    if dists:
                        log_scalar(f"combat/{outcome}_min_dist_to_enemy_capital_last100", float(np.mean(dists)), global_step)
                if combat_dist_by_outcome["timeout"]:
                    log_scalar("combat/timeout_within_1_tile_of_enemy_capital_rate_last100",
                               float(np.mean([d <= 1 for d in combat_dist_by_outcome["timeout"]])), global_step)
                contact = combat_end_windows["combat_first_contact_tick"]
                if contact:
                    for key in combat_end_keys[:4]:
                        window_vals = [v for v in combat_end_windows[key] if v >= 0]
                        if window_vals:
                            log_scalar(f"combat/{key[len('combat_'):]}_last100", float(np.mean(window_vals)), global_step)
                    log_scalar("combat/enemy_contact_rate_last100", float(np.mean([v >= 0 for v in contact])), global_step)
                    seen = [v for v in contact if v >= 0]
                    if seen:
                        log_scalar("combat/first_contact_tick_last100", float(np.mean(seen)), global_step)
            next_done = np.logical_or(terminations, truncations)
            t0_step_tensor = time.perf_counter()
            train_reward = reward
            if return_normalizer is not None:
                # Only the training target is scaled; `reward` stays raw for anything that logs it.
                step_discount = None
                if args.gamma_per_turn:
                    # Read the stored actions: the --overlap-rollout path fills actions[step] per half and
                    # has no action_np.
                    step_discount = per_turn_discounts(
                        actions[step].reshape(-1).long().cpu().numpy().astype(np.int64), args.gamma)
                train_reward = return_normalizer(reward, next_done, step_discount)
            rewards[step] = torch.tensor(train_reward, dtype=torch.float32).to(device).view(-1)
            next_obs, next_done = torch.Tensor(next_obs).to(device), torch.Tensor(next_done).to(device)
            profiler.add("trainer/step_tensor_conversion", time.perf_counter() - t0_step_tensor)
            if args.actor_mode == "dense_debug":
                t0_extract_mask = time.perf_counter()
                next_action_mask = _extract_vector_action_mask(
                    infos,
                    args.num_envs,
                    envs.single_action_space.n,
                    device,
                )
                profiler.add("trainer/step_info_extract", time.perf_counter() - t0_extract_mask)
            else:
                t0_extract_legal = time.perf_counter()
                next_legal_global_ids, next_legal_action_valid_mask = _extract_vector_legal_tensors(
                    infos,
                    args.num_envs,
                    int(args.max_legal_actions),
                    envs.single_action_space.n,
                    device,
                    trim=legal_trim,
                )
                profiler.add("trainer/step_info_extract", time.perf_counter() - t0_extract_legal)
                if next_legal_action_valid_mask is not None:
                    rollout_max_legal = max(rollout_max_legal, int(next_legal_action_valid_mask.sum(dim=1).max().item()))
                if args.actor_mode == "legal_features":
                    t0_extract_features = time.perf_counter()
                    next_legal_action_features = _extract_vector_legal_feature_tensors(
                        infos,
                        args.num_envs,
                        int(args.max_legal_actions),
                        int(args.legal_action_feature_dim),
                        device,
                        width=int(next_legal_global_ids.shape[1]),
                    )
                    profiler.add("trainer/step_feature_extract", time.perf_counter() - t0_extract_features)
                if teacher_slots_buf is not None:
                    next_teacher_slots = extract_teacher_slots(infos, args.num_envs, next_legal_action_valid_mask)
                selected_global_values = _extract_vector_field(infos, "selected_global_id", args.num_envs, default_value=None)
                for env_i, v in enumerate(selected_global_values):
                    if v is None:
                        continue
                    # The actions as sent (host copy): one device sync per step instead of one per env.
                    if int(v) != int(action_host[env_i]):
                        raise RuntimeError(
                            f"Env selected_global_id mismatch at env={env_i}: env={int(v)} actor={int(action_host[env_i])}"
                        )

            collision_values = _extract_vector_field(infos, "duplicate_global_id_collisions", args.num_envs, default_value=0)
            if any(int(v) > 0 for v in collision_values if v is not None):
                raise RuntimeError(f"Detected duplicate_global_id_collisions in training step at global_step={global_step}")

            uncanonicalized_values = _extract_vector_field(infos, "uncanonicalized_legal_actions", args.num_envs, default_value=0)
            if any(int(v) > 0 for v in uncanonicalized_values if v is not None):
                raise RuntimeError(
                    f"Detected uncanonicalized_legal_actions in training step at global_step={global_step}"
                )

            illegal_rate_values = _extract_vector_field(infos, "illegal_sample_rate", args.num_envs, default_value=0.0)
            fallback_rate_values = _extract_vector_field(infos, "fallback_end_turn_rate", args.num_envs, default_value=0.0)
            max_illegal_rate = max(float(v) for v in illegal_rate_values if v is not None) if illegal_rate_values else 0.0
            max_fallback_rate = max(float(v) for v in fallback_rate_values if v is not None) if fallback_rate_values else 0.0
            if max_illegal_rate > float(args.max_illegal_sample_rate):
                raise RuntimeError(
                    f"illegal_sample_rate={max_illegal_rate:.6f} exceeded threshold={args.max_illegal_sample_rate:.6f} "
                    f"at global_step={global_step}"
                )
            if max_fallback_rate > float(args.max_fallback_end_turn_rate):
                raise RuntimeError(
                    f"fallback_end_turn_rate={max_fallback_rate:.6f} exceeded threshold={args.max_fallback_end_turn_rate:.6f} "
                    f"at global_step={global_step}"
                )

            # Tactical mistake counters (always-on). These are 0/1 per env step.
            tm_missed_move_onto_visible_village_num += sum(
                float(v) for v in _extract_vector_field(infos, "tm_missed_move_onto_visible_village_num", args.num_envs, default_value=0) if v is not None
            )
            tm_move_onto_visible_village_available_den += sum(
                float(v) for v in _extract_vector_field(infos, "tm_move_onto_visible_village_available_den", args.num_envs, default_value=0) if v is not None
            )
            tm_ignored_capture_num += sum(
                float(v) for v in _extract_vector_field(infos, "tm_ignored_capture_num", args.num_envs, default_value=0) if v is not None
            )
            tm_capture_available_den += sum(
                float(v) for v in _extract_vector_field(infos, "tm_capture_available_den", args.num_envs, default_value=0) if v is not None
            )
            tm_end_turn_with_capture_available_num += sum(
                float(v)
                for v in _extract_vector_field(
                    infos, "tm_end_turn_with_capture_available_num", args.num_envs, default_value=0
                )
                if v is not None
            )
            tm_end_turn_with_capture_available_den += sum(
                float(v)
                for v in _extract_vector_field(
                    infos, "tm_end_turn_with_capture_available_den", args.num_envs, default_value=0
                )
                if v is not None
            )
            tm_end_turn_with_level_up_num += sum(
                float(v) for v in _extract_vector_field(infos, "tm_end_turn_with_level_up_num", args.num_envs, default_value=0) if v is not None
            )
            tm_level_up_available_den += sum(
                float(v) for v in _extract_vector_field(infos, "tm_level_up_available_den", args.num_envs, default_value=0) if v is not None
            )
            tm_missed_city_upgrade_completion_num += sum(
                float(v) for v in _extract_vector_field(infos, "tm_missed_city_upgrade_completion_num", args.num_envs, default_value=0) if v is not None
            )
            tm_completion_gather_available_den += sum(
                float(v) for v in _extract_vector_field(infos, "tm_completion_gather_available_den", args.num_envs, default_value=0) if v is not None
            )
            tm_move_off_neutral_village_before_capture_num += sum(
                float(v) for v in _extract_vector_field(infos, "tm_move_off_neutral_village_before_capture_num", args.num_envs, default_value=0) if v is not None
            )
            tm_unit_on_neutral_village_capture_illegal_den += sum(
                float(v) for v in _extract_vector_field(infos, "tm_unit_on_neutral_village_capture_illegal_den", args.num_envs, default_value=0) if v is not None
            )
            tm_end_turn_with_useful_move_num += sum(
                float(v) for v in _extract_vector_field(infos, "tm_end_turn_with_useful_move_num", args.num_envs, default_value=0) if v is not None
            )
            tm_useful_move_available_den += sum(
                float(v) for v in _extract_vector_field(infos, "tm_useful_move_available_den", args.num_envs, default_value=0) if v is not None
            )

            # Always-on episode-end research telemetry (even when step diagnostics are disabled).
            if not args.enable_step_diagnostics:
                forestry_t10_values = []
                organization_t10_values = []
                techs_t10_values = []
                forestry_turn_values = []
                organization_turn_values = []
                done_episode_count = 0
                for env_idx in range(args.num_envs):
                    if not (truncations[env_idx] or terminations[env_idx]):
                        continue
                    done_episode_count += 1

                    def _extract_done_metric(metric_key):
                        if metric_key not in infos:
                            return None
                        raw = infos[metric_key]
                        mask = infos.get(f"_{metric_key}", None)
                        if mask is None:
                            if len(raw) > env_idx:
                                return raw[env_idx]
                        else:
                            if len(mask) > env_idx and mask[env_idx] and len(raw) > env_idx:
                                return raw[env_idx]
                        return None

                    forestry_researched_value = _extract_done_metric("forestry_researched")
                    organization_researched_value = _extract_done_metric("organization_researched")
                    techs_researched_value = _extract_done_metric("techs_researched")
                    forestry_turn_value = _extract_done_metric("turn_forestry_researched")
                    organization_turn_value = _extract_done_metric("turn_organization_researched")

                    if "final_info" in infos and len(infos["final_info"]) > env_idx:
                        finfo = infos["final_info"][env_idx]
                        if finfo is not None:
                            if forestry_researched_value is None and "forestry_researched" in finfo:
                                forestry_researched_value = finfo["forestry_researched"]
                            if organization_researched_value is None and "organization_researched" in finfo:
                                organization_researched_value = finfo["organization_researched"]
                            if techs_researched_value is None and "techs_researched" in finfo:
                                techs_researched_value = finfo["techs_researched"]
                            if forestry_turn_value is None and "turn_forestry_researched" in finfo:
                                forestry_turn_value = finfo["turn_forestry_researched"]
                            if organization_turn_value is None and "turn_organization_researched" in finfo:
                                organization_turn_value = finfo["turn_organization_researched"]

                    if forestry_researched_value is not None:
                        forestry_t10_values.append(float(forestry_researched_value))
                    if organization_researched_value is not None:
                        organization_t10_values.append(float(organization_researched_value))
                    if techs_researched_value is not None:
                        techs_t10_values.append(float(techs_researched_value))
                    if forestry_turn_value is not None and float(forestry_turn_value) >= 0:
                        forestry_turn_values.append(float(forestry_turn_value))
                    if organization_turn_value is not None and float(organization_turn_value) >= 0:
                        organization_turn_values.append(float(organization_turn_value))

                if done_episode_count > 0:
                    log_scalar(
                        "research/episode_end_techs_researched_t10",
                        float(np.mean(techs_t10_values)) if techs_t10_values else 0.0,
                        global_step,
                    )
                    log_scalar(
                        "research/episode_end_forestry_researched_t10_rate",
                        float(np.mean(forestry_t10_values)) if forestry_t10_values else 0.0,
                        global_step,
                    )
                    log_scalar(
                        "research/episode_end_organization_researched_t10_rate",
                        float(np.mean(organization_t10_values)) if organization_t10_values else 0.0,
                        global_step,
                    )
                    log_scalar(
                        "research/avg_turn_forestry_researched",
                        float(np.mean(forestry_turn_values)) if forestry_turn_values else 0.0,
                        global_step,
                    )
                    log_scalar(
                        "research/avg_turn_organization_researched",
                        float(np.mean(organization_turn_values)) if organization_turn_values else 0.0,
                        global_step,
                    )

            if args.enable_step_diagnostics:
                t0_step_diag = time.perf_counter()
                # ---- Custom diagnostics from wrapper infos ----
                valid_actions_values = _extract_vector_field(infos, "valid_actions", args.num_envs, default_value=None)
                for v in valid_actions_values:
                    if v is not None:
                        iter_valid_actions_sum += float(v)
                        iter_valid_actions_count += 1

                selected_action_type_values = _extract_vector_field(
                    infos, "selected_action_type", args.num_envs, default_value=None
                )
                for a_type in selected_action_type_values:
                    if a_type is not None:
                        iter_action_count += 1
                        if str(a_type) != "END_TURN":
                            iter_non_endturn_count += 1

                delta_spt_values = _extract_vector_field(infos, "delta_spt", args.num_envs, default_value=None)
                for dspt in delta_spt_values:
                    if dspt is not None:
                        iter_delta_spt_sum += float(dspt)
                        iter_delta_spt_count += 1

                # Core action-interface telemetry (means across envs where available).
                diagnostic_series = [
                    ("unit_count", "charts/unit_count"),
                    ("stars", "charts/stars"),
                    ("reward", "charts/reward"),
                ]
                # Low-signal internals are debug-only to keep dashboards clean.
                if debug_chart_mode:
                    diagnostic_series.extend(
                        [
                            ("turn", "charts/turn"),
                            ("selected_global_id", "charts/selected_global_id"),
                            ("selected_raw_java_index", "charts/selected_raw_java_index"),
                        ]
                    )
                env_step_index = global_step // args.num_envs
                should_log_step_diag_scalars = (env_step_index % int(args.step_diagnostics_log_every)) == 0
                if should_log_step_diag_scalars:
                    for key, chart_name in diagnostic_series:
                        vals = _extract_vector_field(infos, key, args.num_envs, default_value=None)
                        clean = [float(v) for v in vals if v is not None]
                        if len(clean) > 0:
                            log_scalar(chart_name, float(np.mean(clean)), global_step)

                # Custom Phase-1 telemetry:
                # Log SPT for envs that just ended (typically via truncation at turn horizon).
                techs_t10_values = []
                forestry_t10_values = []
                organization_t10_values = []
                forestry_turn_values = []
                organization_turn_values = []
                first_visible_turn_values = []
                second_city_turn_values = []
                animals_harvested_t10_values = []
                fruit_harvested_t10_values = []
                lumber_huts_built_t10_values = []
                sawmills_built_t10_values = []
                forests_cleared_t10_values = []
                village_capture_pct_t10_values = []
                terminal_spt_bonus_values = []
                final_spt_over_10_values = []
                final_spt_over_15_values = []
                done_episode_count = 0
                for env_idx in range(args.num_envs):
                    if truncations[env_idx] or terminations[env_idx]:
                        done_episode_count += 1
                        spt_value = None
                        city_count_value = None
                        fog_cleared_total_value = None
                        avg_city_level_value = None
                        techs_researched_value = None
                        forestry_researched_value = None
                        organization_researched_value = None
                        first_visible_turn_value = None
                        second_city_turn_value = None
                        forestry_turn_value = None
                        organization_turn_value = None
                        animals_harvested_t10_value = None
                        fruit_harvested_t10_value = None
                        lumber_huts_built_t10_value = None
                        sawmills_built_t10_value = None
                        forests_cleared_t10_value = None
                        village_capture_pct_t10_value = None
                        terminal_spt_bonus_value = None

                        def _extract_done_metric(metric_key):
                            final = infos.get("final_info", [])
                            if env_idx < len(final) and isinstance(final[env_idx], dict):
                                if metric_key in final[env_idx]:
                                    return final[env_idx][metric_key]
                            if metric_key not in infos:
                                return None
                            raw = infos[metric_key]
                            mask = infos.get(f"_{metric_key}", None)
                            if mask is None:
                                if len(raw) > env_idx:
                                    return raw[env_idx]
                            else:
                                if len(mask) > env_idx and mask[env_idx] and len(raw) > env_idx:
                                    return raw[env_idx]
                            return None

                        # Case 1: vector info carries per-env arrays and optional validity mask.
                        spt_value = _extract_done_metric("spt")
                        city_count_value = _extract_done_metric("city_count")
                        fog_cleared_total_value = _extract_done_metric("fog_tiles_cleared_total")
                        avg_city_level_value = _extract_done_metric("avg_city_level")
                        techs_researched_value = _extract_done_metric("techs_researched")
                        forestry_researched_value = _extract_done_metric("forestry_researched")
                        organization_researched_value = _extract_done_metric("organization_researched")
                        first_visible_turn_value = _extract_done_metric("turn_first_uncaptured_village_visible")
                        second_city_turn_value = _extract_done_metric("turn_second_city_captured")
                        forestry_turn_value = _extract_done_metric("turn_forestry_researched")
                        organization_turn_value = _extract_done_metric("turn_organization_researched")
                        animals_harvested_t10_value = _extract_done_metric("animals_harvested_t10")
                        fruit_harvested_t10_value = _extract_done_metric("fruit_harvested_t10")
                        lumber_huts_built_t10_value = _extract_done_metric("lumber_huts_built_t10")
                        sawmills_built_t10_value = _extract_done_metric("sawmills_built_t10")
                        forests_cleared_t10_value = _extract_done_metric("forests_cleared_t10")
                        village_capture_pct_t10_value = _extract_done_metric("village_capture_pct_t10")
                        terminal_spt_bonus_value = _extract_done_metric("terminal_spt_bonus")

                        # Case 2: final_info often carries final per-env info dicts.
                        if "final_info" in infos and len(infos["final_info"]) > env_idx:
                            finfo = infos["final_info"][env_idx]
                            if finfo is not None:
                                if spt_value is None and "spt" in finfo:
                                    spt_value = finfo["spt"]
                                if city_count_value is None and "city_count" in finfo:
                                    city_count_value = finfo["city_count"]
                                if fog_cleared_total_value is None and "fog_tiles_cleared_total" in finfo:
                                    fog_cleared_total_value = finfo["fog_tiles_cleared_total"]
                                if avg_city_level_value is None and "avg_city_level" in finfo:
                                    avg_city_level_value = finfo["avg_city_level"]
                                if techs_researched_value is None and "techs_researched" in finfo:
                                    techs_researched_value = finfo["techs_researched"]
                                if forestry_researched_value is None and "forestry_researched" in finfo:
                                    forestry_researched_value = finfo["forestry_researched"]
                                if organization_researched_value is None and "organization_researched" in finfo:
                                    organization_researched_value = finfo["organization_researched"]
                                if first_visible_turn_value is None and "turn_first_uncaptured_village_visible" in finfo:
                                    first_visible_turn_value = finfo["turn_first_uncaptured_village_visible"]
                                if second_city_turn_value is None and "turn_second_city_captured" in finfo:
                                    second_city_turn_value = finfo["turn_second_city_captured"]
                                if forestry_turn_value is None and "turn_forestry_researched" in finfo:
                                    forestry_turn_value = finfo["turn_forestry_researched"]
                                if organization_turn_value is None and "turn_organization_researched" in finfo:
                                    organization_turn_value = finfo["turn_organization_researched"]
                                if animals_harvested_t10_value is None and "animals_harvested_t10" in finfo:
                                    animals_harvested_t10_value = finfo["animals_harvested_t10"]
                                if fruit_harvested_t10_value is None and "fruit_harvested_t10" in finfo:
                                    fruit_harvested_t10_value = finfo["fruit_harvested_t10"]
                                if lumber_huts_built_t10_value is None and "lumber_huts_built_t10" in finfo:
                                    lumber_huts_built_t10_value = finfo["lumber_huts_built_t10"]
                                if sawmills_built_t10_value is None and "sawmills_built_t10" in finfo:
                                    sawmills_built_t10_value = finfo["sawmills_built_t10"]
                                if forests_cleared_t10_value is None and "forests_cleared_t10" in finfo:
                                    forests_cleared_t10_value = finfo["forests_cleared_t10"]
                                if village_capture_pct_t10_value is None and "village_capture_pct_t10" in finfo:
                                    village_capture_pct_t10_value = finfo["village_capture_pct_t10"]
                                if terminal_spt_bonus_value is None and "terminal_spt_bonus" in finfo:
                                    terminal_spt_bonus_value = finfo["terminal_spt_bonus"]

                        if spt_value is not None:
                            log_scalar("charts/custom_spt_return", float(spt_value), global_step)
                            log_scalar("charts/episode_end_spt", float(spt_value), global_step)
                            log_scalar("charts/final_spt_t10", float(spt_value), global_step)
                            final_spt_over_10_values.append(max(0.0, float(spt_value) - 10.0))
                            final_spt_over_15_values.append(max(0.0, float(spt_value) - 15.0))
                        if city_count_value is not None:
                            log_scalar("charts/episode_end_village_count_t10", float(city_count_value), global_step)
                        if fog_cleared_total_value is not None:
                            log_scalar("charts/episode_end_fog_tiles_cleared_t10", float(fog_cleared_total_value), global_step)
                        if avg_city_level_value is not None:
                            log_scalar("charts/episode_end_avg_city_level_t10", float(avg_city_level_value), global_step)
                        if techs_researched_value is not None:
                            techs_t10_values.append(float(techs_researched_value))
                        if forestry_researched_value is not None:
                            forestry_t10_values.append(float(forestry_researched_value))
                        if organization_researched_value is not None:
                            organization_t10_values.append(float(organization_researched_value))
                        if first_visible_turn_value is not None and float(first_visible_turn_value) >= 0:
                            first_visible_turn_values.append(float(first_visible_turn_value))
                        if second_city_turn_value is not None and float(second_city_turn_value) >= 0:
                            second_city_turn_values.append(float(second_city_turn_value))
                        if forestry_turn_value is not None and float(forestry_turn_value) >= 0:
                            forestry_turn_values.append(float(forestry_turn_value))
                        if organization_turn_value is not None and float(organization_turn_value) >= 0:
                            organization_turn_values.append(float(organization_turn_value))
                        if animals_harvested_t10_value is not None:
                            animals_harvested_t10_values.append(float(animals_harvested_t10_value))
                        if fruit_harvested_t10_value is not None:
                            fruit_harvested_t10_values.append(float(fruit_harvested_t10_value))
                        if lumber_huts_built_t10_value is not None:
                            lumber_huts_built_t10_values.append(float(lumber_huts_built_t10_value))
                        if sawmills_built_t10_value is not None:
                            sawmills_built_t10_values.append(float(sawmills_built_t10_value))
                        if forests_cleared_t10_value is not None:
                            forests_cleared_t10_values.append(float(forests_cleared_t10_value))
                        if village_capture_pct_t10_value is not None:
                            village_capture_pct_t10_values.append(float(village_capture_pct_t10_value))
                        if terminal_spt_bonus_value is not None:
                            terminal_spt_bonus_values.append(float(terminal_spt_bonus_value))
                if done_episode_count > 0:
                    log_scalar(
                        "research/episode_end_techs_researched_t10",
                        float(np.mean(techs_t10_values)) if techs_t10_values else 0.0,
                        global_step,
                    )
                    log_scalar(
                        "research/episode_end_forestry_researched_t10_rate",
                        float(np.mean(forestry_t10_values)) if forestry_t10_values else 0.0,
                        global_step,
                    )
                    log_scalar(
                        "research/episode_end_organization_researched_t10_rate",
                        float(np.mean(organization_t10_values)) if organization_t10_values else 0.0,
                        global_step,
                    )
                    log_scalar(
                        "reward/terminal_spt_bonus",
                        float(np.mean(terminal_spt_bonus_values)) if terminal_spt_bonus_values else 0.0,
                        global_step,
                    )
                    log_scalar(
                        "charts/final_spt_over_10",
                        float(np.mean(final_spt_over_10_values)) if final_spt_over_10_values else 0.0,
                        global_step,
                    )
                    log_scalar(
                        "charts/final_spt_over_15",
                        float(np.mean(final_spt_over_15_values)) if final_spt_over_15_values else 0.0,
                        global_step,
                    )
                    log_scalar(
                        "research/avg_turn_forestry_researched",
                        float(np.mean(forestry_turn_values)) if forestry_turn_values else 0.0,
                        global_step,
                    )
                    log_scalar(
                        "research/avg_turn_organization_researched",
                        float(np.mean(organization_turn_values)) if organization_turn_values else 0.0,
                        global_step,
                    )
                if first_visible_turn_values:
                    log_scalar(
                        "charts/avg_turn_first_uncaptured_village_visible",
                        float(np.mean(first_visible_turn_values)),
                        global_step,
                    )
                if second_city_turn_values:
                    log_scalar(
                        "charts/avg_turn_second_city_captured",
                        float(np.mean(second_city_turn_values)),
                        global_step,
                    )
                if animals_harvested_t10_values:
                    log_scalar(
                        "economy/episode_end_animals_harvested_t10",
                        float(np.mean(animals_harvested_t10_values)),
                        global_step,
                    )
                if fruit_harvested_t10_values:
                    log_scalar(
                        "economy/episode_end_fruit_harvested_t10",
                        float(np.mean(fruit_harvested_t10_values)),
                        global_step,
                    )
                if lumber_huts_built_t10_values:
                    log_scalar(
                        "economy/episode_end_lumber_huts_built_t10",
                        float(np.mean(lumber_huts_built_t10_values)),
                        global_step,
                    )
                if sawmills_built_t10_values:
                    log_scalar(
                        "economy/episode_end_sawmills_built_t10",
                        float(np.mean(sawmills_built_t10_values)),
                        global_step,
                    )
                if forests_cleared_t10_values:
                    log_scalar(
                        "economy/episode_end_forests_cleared_t10",
                        float(np.mean(forests_cleared_t10_values)),
                        global_step,
                    )
                if village_capture_pct_t10_values:
                    log_scalar(
                        "economy/episode_end_village_capture_pct_t10",
                        float(np.mean(village_capture_pct_t10_values)),
                        global_step,
                    )
                profiler.add("trainer/step_diagnostics", time.perf_counter() - t0_step_diag)

            if "final_info" in infos:
                for info in infos["final_info"]:
                    if info and "episode" in info:
                        print(f"global_step={global_step}, episodic_return={info['episode']['r']}")
                        log_scalar("charts/episodic_return", info["episode"]["r"], global_step)
                        log_scalar("charts/episodic_length", info["episode"]["l"], global_step)

            # Periodic checkpointing. Save every crossed frequency milestone in case
            # num_envs does not divide save_frequency exactly.
            if args.save_model and args.save_frequency > 0 and global_step > 0:
                first_checkpoint = ((prev_global_step // args.save_frequency) + 1) * args.save_frequency
                last_checkpoint = (global_step // args.save_frequency) * args.save_frequency
                if first_checkpoint <= last_checkpoint:
                    for checkpoint_step in range(first_checkpoint, last_checkpoint + 1, args.save_frequency):
                        if checkpoint_step > 0 and checkpoint_step % args.save_frequency == 0 and args.async_update:
                            deferred_checkpoints.append(checkpoint_step)  # saved once the in-flight update is done
                        elif checkpoint_step > 0 and checkpoint_step % args.save_frequency == 0:
                            checkpoint_path = os.path.join(run_dir, f"model_checkpoint_{checkpoint_step}.cleanrl_model")
                            t0_ckpt = time.perf_counter()
                            # Saved mid-rollout with the weights of the last update: resuming redoes this iteration.
                            _save_checkpoint(checkpoint_path, iteration - 1, (iteration - 1) * args.batch_size, "periodic")
                            print(f"checkpoint_saved={checkpoint_path}")
                            profiler.add("trainer/checkpoint_save", time.perf_counter() - t0_ckpt)

        profiler.add("trainer/rollout_collection", time.perf_counter() - t0_rollout_iter)
        speed["rollout_s"] = time.perf_counter() - t0_rollout_iter
        speed["rollout_main_cpu_s"] = time.thread_time() - cpu0_rollout_iter

        # The PPO update: now, or with --async-update in the learner thread while the next rollout is collected.
        t0_update_iter = time.perf_counter()
        boot = {"next_obs": next_obs.clone(), "next_done": next_done.clone(),
                "next_priv_obs": next_priv_obs.clone() if next_priv_obs is not None else None,
                # --game-store: the scale this rollout's training rewards were recorded in.
                "reward_scale": return_normalizer.scale if return_normalizer is not None else 1.0}
        teacher_ce_sum, teacher_ce_n, teacher_argmax_agree, teacher_argmax_n = 0.0, 0, 0, 0
        if args.async_update:
            t0_wait = time.perf_counter()
            _finish_pending_update()
            speed["wait_s"] = time.perf_counter() - t0_wait
            profiler.add("trainer/async_wait_for_learner", speed["wait_s"])
            behaviour_net.load_state_dict(policy_net.state_dict())
            policy_net.load_state_dict(agent.state_dict())
            job = (R, boot, iteration, global_step, teacher_coef_now, behaviour_net)
            if learner_stream is not None:
                rollout_done = torch.cuda.Event()
                rollout_done.record()
                fut = learner_pool.submit(_run_ppo_update_on_learner_stream, *job, rollout_done)
            else:
                fut = learner_pool.submit(_run_ppo_update, *job)
            pending_update.update(future=fut, iteration=iteration, global_step=global_step)
        else:
            update_logs, (teacher_ce_sum, teacher_ce_n, teacher_argmax_agree, teacher_argmax_n) = _run_ppo_update(
                R, boot, iteration, global_step, teacher_coef_now, agent)
            for name, value in update_logs:
                log_scalar(name, value, global_step)
            speed["update_s"] = dict(update_logs).get("perf/update_s", 0.0)
        if return_normalizer is not None:
            log_scalar("charts/return_norm_scale", return_normalizer.scale, global_step)
        log_scalar("charts/max_legal_action_count", rollout_max_legal, global_step)
        log_scalar("charts/max_legal_action_fraction", rollout_max_legal / float(args.max_legal_actions), global_step)
        if anchor_agent is not None:
            log_scalar("charts/teacher_coef", teacher_coef_now, global_step)
        if teacher_mode is not None:
            log_scalar("charts/teacher_coef", teacher_coef_now, global_step)
            if teacher_ce_n > 0:
                log_scalar("losses/teacher_ce", teacher_ce_sum / teacher_ce_n, global_step)
                log_scalar("charts/teacher_argmax_agreement", teacher_argmax_agree / max(1, teacher_argmax_n), global_step)
            if iter_teacher_labelled > 0:
                log_scalar("charts/teacher_agreement", iter_teacher_agree / iter_teacher_labelled, global_step)
                log_scalar("charts/teacher_label_coverage",
                           iter_teacher_labelled / float(args.num_steps * args.num_envs), global_step)
        if args.enable_step_diagnostics and iter_valid_actions_count > 0:
            log_scalar(
                "charts/mean_valid_actions",
                iter_valid_actions_sum / iter_valid_actions_count,
                global_step,
            )
        if args.enable_step_diagnostics and iter_action_count > 0:
            log_scalar(
                "charts/non_endturn_rate",
                iter_non_endturn_count / iter_action_count,
                global_step,
            )
        if args.enable_step_diagnostics and iter_delta_spt_count > 0:
            log_scalar(
                "charts/mean_delta_spt",
                iter_delta_spt_sum / iter_delta_spt_count,
                global_step,
            )
        log_scalar(
            "tactical_mistakes/missed_move_onto_visible_village_rate",
            (tm_missed_move_onto_visible_village_num / tm_move_onto_visible_village_available_den)
            if tm_move_onto_visible_village_available_den > 0
            else 0.0,
            global_step,
        )
        log_scalar(
            "tactical_mistakes/ignored_capture_rate",
            (tm_ignored_capture_num / tm_capture_available_den)
            if tm_capture_available_den > 0
            else 0.0,
            global_step,
        )
        log_scalar(
            "tactical_mistakes/end_turn_with_capture_available_rate",
            (tm_end_turn_with_capture_available_num / tm_end_turn_with_capture_available_den)
            if tm_end_turn_with_capture_available_den > 0
            else 0.0,
            global_step,
        )
        log_scalar(
            "tactical_mistakes/end_turn_with_level_up_available_rate",
            (tm_end_turn_with_level_up_num / tm_level_up_available_den)
            if tm_level_up_available_den > 0
            else 0.0,
            global_step,
        )
        log_scalar(
            "tactical_mistakes/missed_city_upgrade_completion_rate",
            (tm_missed_city_upgrade_completion_num / tm_completion_gather_available_den)
            if tm_completion_gather_available_den > 0
            else 0.0,
            global_step,
        )
        log_scalar(
            "tactical_mistakes/move_off_neutral_village_before_capture_rate",
            (tm_move_off_neutral_village_before_capture_num / tm_unit_on_neutral_village_capture_illegal_den)
            if tm_unit_on_neutral_village_capture_illegal_den > 0
            else 0.0,
            global_step,
        )
        log_scalar(
            "tactical_mistakes/end_turn_with_useful_move_available_rate",
            (tm_end_turn_with_useful_move_num / tm_useful_move_available_den)
            if tm_useful_move_available_den > 0
            else 0.0,
            global_step,
        )
        elapsed_seconds = max(1e-9, time.time() - start_time)
        average_sps = (global_step - start_global_step) / elapsed_seconds
        scheduled_total_steps = int(args.num_iterations * args.batch_size)
        remaining_steps = max(0, scheduled_total_steps - global_step)
        eta_seconds = remaining_steps / max(1e-9, average_sps)
        estimated_finish = datetime.now().astimezone() + timedelta(seconds=eta_seconds)
        progress_pct = 100.0 * global_step / max(1, scheduled_total_steps)
        print(
            f"SPS: {int(average_sps)} | progress={global_step:,}/{scheduled_total_steps:,} "
            f"({progress_pct:.1f}%) | ETA={_format_duration(eta_seconds)} | "
            f"finish~={estimated_finish.strftime('%Y-%m-%d %H:%M %Z')}"
            # Seconds this iteration: rollout wall (main-thread CPU in it), the learner's last update and, with
            # --async-update, the main thread's wait for it. tools/speed_report.py reads these.
            f" | rollout={speed['rollout_s']:.2f}s (main cpu {speed['rollout_main_cpu_s']:.2f}s)"
            f" update={speed['update_s']:.2f}s wait={speed['wait_s']:.2f}s"
            f" sps_now={args.batch_size / max(1e-9, time.perf_counter() - speed['last_print']):.0f}"
        )
        speed["last_print"] = time.perf_counter()
        for _k in ("rollout_s", "rollout_main_cpu_s", "wait_s"):
            log_scalar(f"perf/{_k}", speed[_k], global_step)
        log_scalar("charts/SPS", int(average_sps), global_step)
        profiler.add("trainer/update_and_logging_iteration", time.perf_counter() - t0_update_iter)
        profiler.maybe_report(global_step, args.num_envs)
        if not args.async_update:
            resume_point["completed"], resume_point["global_step"] = iteration, global_step

        stop_reason = stop_requests.requested()
        if stop_reason is not None and iteration < args.num_iterations:
            if args.async_update:
                _finish_pending_update()  # the update of this rollout; the resume point is then (iteration, global_step)
            if args.save_model:
                path = os.path.join(run_dir, f"model_checkpoint_{global_step}.cleanrl_model")
                _save_checkpoint(path, resume_point["completed"], resume_point["global_step"], stop_reason)
                print(f"checkpoint_saved={path}")
            print(f"[RESUME] stopped after iteration {iteration}/{args.num_iterations} ({stop_reason}); continue with "
                  f"--resume {run_dir}", flush=True)
            if stop_reason == "STOP file":
                try:
                    os.remove(stop_requests.stop_file())
                except OSError:
                    pass
            _write_resume_marker(stop_reason)
            stopped_early = stop_reason
            break

    if args.async_update:
        _finish_pending_update()
        learner_pool.shutdown()
    stop_requests.restore()
    if args.save_model and stopped_early is None:
        t0_final_save = time.perf_counter()
        model_path = args.model_path or os.path.join(run_dir, f"{args.exp_name}.cleanrl_model")
        _save_checkpoint(model_path, args.num_iterations, global_step, "final")
        print(f"model_saved={model_path}")
        profiler.add("trainer/final_model_save", time.perf_counter() - t0_final_save)

    if profiler.enabled:
        profile_summary = profiler.build_summary(global_step)
        profile_summary["run_name"] = run_name
        profile_summary["run_dir"] = run_dir
        profile_summary["actor_mode"] = str(args.actor_mode)
        profile_summary["num_envs"] = int(args.num_envs)
        profile_summary["num_steps"] = int(args.num_steps)
        profile_summary["total_timesteps"] = int(args.total_timesteps)
        profile_summary["env_id"] = str(args.env_id)
        profile_summary["enable_step_diagnostics"] = bool(args.enable_step_diagnostics)
        profile_summary["wandb_track_enabled"] = bool(args.track)
        profile_summary["detected_info_mode"] = str(detected_info_mode)
        profile_summary["legacy_sps_formula"] = int(global_step / max(1e-9, (time.time() - start_time)))
        print(
            "[SPS_PROFILE] FINAL "
            f"sps={profile_summary['sps']:.2f} "
            f"global_step={profile_summary['global_step']} "
            f"wall_s={profile_summary['total_wall_s']:.3f}"
        )
        if profiler.write_json:
            try:
                os.makedirs(profiler.output_dir, exist_ok=True)
                out_name = f"sps_profile_{run_name}.json"
                out_path = os.path.join(profiler.output_dir, out_name)
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(profile_summary, f, indent=2, sort_keys=True, default=str)
                print(f"[SPS_PROFILE] wrote_json={out_path}")
            except Exception as e:
                print(f"[SPS_PROFILE] warning: failed to write json summary: {e}")

    if game_engine is not None:
        saved = game_engine.save()
        if saved:
            print(f"[GAME_STORE] saved {len(game_engine.store)} games to {game_engine.cfg.save_dir}")
    envs.close()
    writer.close()
    if stopped_early is not None:
        # Not a finished run: a nonzero exit keeps SLURM `afterok` chains from starting the next segment from a
        # final model that does not exist (cluster/trainer_signals.sh resubmits with AUTO_RESUME=1).
        sys.exit(resume_lib.EXIT_STOPPED_EARLY)
