"""Privileged (full-information) critic for combat PPO (opt-in `--privileged-critic`).

Under fog of war the policy's own value head has to guess what it cannot see, so its advantage estimates are
noisy. The critic is only used during training (to compute advantages), never when the policy plays, so it may
see more than the policy: here it reads the same observation layout built from the true, unfogged game state,
which the env sends in info["privileged_obs"] when POLYVISION_PRIVILEGED_OBS=1 (combat only). This is the
"asymmetric actor-critic" used by AlphaStar (its value function saw the opponent's observations).

The policy network is unchanged and its checkpoint keeps exactly the same keys, so evaluation and every loader
work as before. The critic's own weights go to a separate training-only file next to the checkpoint
(`X.cleanrl_model.privileged_critic.pt`); losing it only means a resumed run retrains the critic.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from py_rl.cleanrl.cleanrl.obs_normalization import RunningObsNormalizer
from py_rl.cleanrl.cleanrl.spatial_agent import (
    BOARD_HEIGHT,
    BOARD_WIDTH,
    SpatialResNetBackbone,
    layer_init,
    observation_sizes,
)

PRIVILEGED_CRITIC_VERSION = "privileged_critic_v2"
PRIVILEGED_CRITIC_SUFFIX = ".privileged_critic.pt"

# CHANGELOG 173 (opt-in, POLYVISION_PRIVILEGED_CRITIC_ACTOR_PBX=1, ragged trainer): the merged (unfogged) view leaves
# the extra polybots block (POLYVISION_POLYBOTS_EXTRA: unit kills/stats, threat maps, city levels and connections,
# enemy techs, memory, legal-move counts) at zero, to save a third of a step. With this on, the critic's input takes
# that block from the actor's own observation of the same row (fogged, but already computed). The critic's version
# gains the suffix; a critic saved without it has zero input weights on that block (it never saw non-zero values
# there), and `zero_actor_pbx_weights` makes sure of that at --init-from, so V(s) is unchanged when it is switched on.
ACTOR_PBX_ENV_VAR = "POLYVISION_PRIVILEGED_CRITIC_ACTOR_PBX"
ACTOR_PBX_SUFFIX = "+actor_pbx_v1"
# CHANGELOG 183: under network_arch spatial_resnet_any the critic gets the same trunk as the policy (masked stem and
# blocks with global pooling biases, the shrink-and-grow level, the 3-way pool; spatial_any.AnySpatialTrunk), so it
# runs at any board size too. Its version gains this suffix; a saved critic without it is grown at --init-from
# (new trunk parameters at their zero init, the head's two new pool thirds at zero), so V(s) is unchanged.
ANY_TRUNK = "any"
ANY_TRUNK_SUFFIX = "+any_trunk_v1"


def actor_pbx_ranges(layout) -> list:
    """[(start, end)] of the extra polybots block (planes, then scalars) in the flat observation; [] when it is off."""
    out = []
    for lo, hi in ((layout.polybots_extra_start, layout.polybots_extra_end),
                   (layout.polybots_extra_scalar_start, layout.polybots_extra_scalar_end)):
        if int(hi) > int(lo):
            out.append((int(lo), int(hi)))
    return out


def merge_actor_pbx(priv, obs, ranges):
    """A copy of `priv` ([N, D] numpy) with the `ranges` columns taken from `obs` (same shape); None stays None."""
    if priv is None or not ranges:
        return priv
    if obs is None or tuple(obs.shape) != tuple(priv.shape):
        raise ValueError(f"actor pbx merge: obs {None if obs is None else tuple(obs.shape)} vs priv {tuple(priv.shape)}")
    out = np.array(priv, copy=True)
    for lo, hi in ranges:
        out[..., lo:hi] = obs[..., lo:hi]
    return out


def privileged_critic_source_meta(init_from: str) -> dict:
    """The checkpoint sidecar (X.action_interface.json) of --init-from X, {} without one."""
    import json
    import os

    path = init_from + ".action_interface.json"
    if not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        meta = json.load(fh)
    return meta if isinstance(meta, dict) else {}


def check_actor_pbx_source(model_path: str, merging: bool) -> None:
    """Refuse a critic saved with the actor pbx block (its sidecar's version has ACTOR_PBX_SUFFIX) when this run does
    not merge it: the critic would read zeros where it was trained on the actor's values (V and advantages biased)."""
    version = str(privileged_critic_source_meta(model_path).get("privileged_critic", ""))
    if ACTOR_PBX_SUFFIX in version and not merging:
        raise SystemExit(f"[PRIVILEGED_CRITIC] {model_path}: its critic was trained with the actor's extra polybots "
                         f"inputs ({version}); set {ACTOR_PBX_ENV_VAR}=1 (ragged trainer) to load it")


def all_opponent_views_suffix(environ=None) -> str:
    """The critic version suffix of POLYVISION_ALL_OPPONENT_VIEWS=1 (nplayers: its input merges every opponent's
    view), "" when the flag is off."""
    from pol_env.Tribes.py.environment_contract import ALL_OPPONENT_VIEWS_CRITIC_SUFFIX, resolve_all_opponent_views

    return ALL_OPPONENT_VIEWS_CRITIC_SUFFIX if resolve_all_opponent_views(environ) else ""


def check_all_opponent_views_source(model_path: str, on: bool) -> None:
    """Refuse a critic trained on all-opponent views (its version has the suffix) in a run without them: it would read
    one opponent where it learned to read all of them. The other way (a one-opponent critic grown into an
    all-opponent run) is a warm start: the same layout, with more of the board filled in."""
    from pol_env.Tribes.py.environment_contract import ALL_OPPONENT_VIEWS_CRITIC_SUFFIX, ALL_OPPONENT_VIEWS_ENV_VAR

    version = str(privileged_critic_source_meta(model_path).get("privileged_critic", ""))
    if ALL_OPPONENT_VIEWS_CRITIC_SUFFIX in version and not on:
        raise SystemExit(f"[PRIVILEGED_CRITIC] {model_path}: its critic was trained on every opponent's view "
                         f"({version}); set {ALL_OPPONENT_VIEWS_ENV_VAR}=1 to load it")


@torch.no_grad()
def zero_actor_pbx_weights(critic, layout) -> float:
    """Zero the critic's first-layer weights that read the extra polybots block (stem conv input channels, scalar MLP
    input columns), and with --norm-obs reset the block's normaliser statistics to mean 0 / var 1. Returns the absolute
    weight removed (0 for a critic that never saw the block)."""
    n = int(layout.n_tiles)
    removed = 0.0
    stem = critic.spatial_backbone.stem[0].weight
    if layout.polybots_extra_end > layout.polybots_extra_start:
        c0, c1 = layout.polybots_extra_start // n, layout.polybots_extra_end // n
        removed += float(stem[:, c0:c1].abs().sum())
        stem[:, c0:c1] = 0.0
    lin = critic.scalar_backbone[0].weight
    if layout.polybots_extra_scalar_end > layout.polybots_extra_scalar_start:
        s0 = layout.polybots_extra_scalar_start - layout.legacy_scalar_start
        s1 = layout.polybots_extra_scalar_end - layout.legacy_scalar_start
        removed += float(lin[:, s0:s1].abs().sum())
        lin[:, s0:s1] = 0.0
    norm = getattr(critic, "obs_normalizer", None)
    if norm is not None and getattr(norm, "mean", None) is not None:  # --norm-obs (per index): the block's statistics are degenerate (always zero, var ~0): start them at 0/1
        for lo, hi in actor_pbx_ranges(layout):
            norm.mean[lo:hi] = 0.0
            norm.var[lo:hi] = 1.0
    return removed


def privileged_critic_path(model_path: str) -> str:
    return f"{model_path}{PRIVILEGED_CRITIC_SUFFIX}"


def _grow_inputs_by_layout(state: dict, own: dict, init_from: str, target_layout=None) -> dict:
    """Input layers of a saved critic whose observation is contained in the run's (unit status, a rules change),
    remapped block by block with init_from's own code (new inputs at zero weight, new normaliser entries fresh).
    Needs the checkpoint's sidecar for its layout; {} without it or when nothing differs."""
    import json
    import os

    from pol_env.Tribes.py.environment_contract import observation_layout
    from py_rl.cleanrl.cleanrl.init_from import _remap_input_layer, observation_index_map, observation_layout_for

    keys = ("spatial_backbone.stem.0.weight", "scalar_backbone.0.weight", "obs_normalizer.mean", "obs_normalizer.var")
    differ = [k for k in keys if k in state and k in own and tuple(state[k].shape) != tuple(own[k].shape)]
    sidecar = init_from + ".action_interface.json"
    if not differ or not os.path.isfile(sidecar):
        return {}
    with open(sidecar, encoding="utf-8") as fh:
        src = observation_layout_for(json.load(fh))
    # the run's: the critic sized itself from the same settings (the any-size critic passes its padded layout)
    tgt = target_layout if target_layout is not None else observation_layout(BOARD_WIDTH, BOARD_HEIGHT)
    index_map = observation_index_map(src, tgt) if src.expected_obs_dim != tgt.expected_obs_dim else None
    if index_map is None:
        return {}
    out = {}
    for key in differ:
        tval = own[key].detach().clone()
        if _remap_input_layer(key, state[key].detach().to(dtype=tval.dtype), tval, src, tgt, index_map):
            out[key] = tval
    return out


def _grow_any_trunk(state: dict, own: dict) -> dict:
    """Tensors to add to a saved critic's state for the any-size trunk: every trunk key it lacks (global pooling
    biases and the shrink-and-grow level, all of which leave V unchanged at their init: the GPB outputs and the U's last
    conv are zero, and nothing else of the U reaches V), and its pool head grown from C to 3C columns (zeros on the
    size-scaled mean and the max). {} for a critic that already has the any trunk."""
    out = {}
    head = "spatial_backbone.head.0.weight"
    for key, tval in own.items():
        if not key.startswith("spatial_backbone.") or key in state:
            continue
        out[key] = tval.detach().clone()
    if head in state and head in own and state[head].dim() == 2 and own[head].dim() == 2 \
            and state[head].shape[0] == own[head].shape[0] and 3 * state[head].shape[1] == own[head].shape[1]:
        grown = torch.zeros_like(own[head])
        grown[:, : state[head].shape[1]] = state[head].to(grown.dtype)
        out[head] = grown
    if out and head not in out and head in state and tuple(state[head].shape) != tuple(own[head].shape):
        raise RuntimeError(f"[PRIVILEGED_CRITIC] cannot grow {head} {tuple(state[head].shape)} into the any trunk")
    return out


def load_privileged_critic_for_init(critic: nn.Module, init_from: str, map_location="cpu") -> bool:
    """With --init-from X: load the critic saved next to X (X.privileged_critic.pt) into `critic`.

    Returns True if it was loaded, False if X has no critic file (the critic then stays freshly initialised).
    Loading is strict: missing or unexpected keys (e.g. --norm-obs differing from the source run) and mismatched
    shapes raise instead of being skipped. Prints one line either way.
    """
    import os

    path = privileged_critic_path(init_from)
    if not os.path.exists(path):
        print(f"[PRIVILEGED_CRITIC] init: no saved critic at {path}; starting a fresh critic")
        return False
    state = torch.load(path, map_location=map_location)
    if not isinstance(state, dict):
        raise RuntimeError(f"[PRIVILEGED_CRITIC] {path} is not a state dict")
    own = critic.state_dict()
    stat_keys = ("return_mean", "return_sq_mean", "return_stats_initialised")
    has_stats = all(k in state for k in stat_keys)
    run_norm = bool(getattr(critic, "value_norm", False))
    if run_norm and not any(k in state for k in stat_keys):
        # Saved before value normalisation (CHANGELOG 080): its head emits raw returns. Mean 0 / std 1 (the std
        # floor) gives V exactly as saved; marking the statistics initialised makes the first PopArt update
        # preserve those outputs instead of overwriting them.
        state = dict(state)
        state["return_mean"] = torch.zeros((), dtype=torch.float32)
        state["return_sq_mean"] = torch.ones((), dtype=torch.float32)
        state["return_stats_initialised"] = torch.ones((), dtype=torch.float32)
        print(f"[PRIVILEGED_CRITIC] init: {path} has no value-normalisation statistics; starting them at mean 0, std 1")
    elif not run_norm and has_stats:
        # Saved with value normalisation, loaded without: fold mean/std into the output layer.
        state = dict(state)
        mean = state.pop("return_mean").float()
        var = (state.pop("return_sq_mean").float() - mean ** 2).clamp_min(0.0)
        std = var.sqrt().clamp_min(float(getattr(critic, "value_norm_min_std", 1.0)))
        state.pop("return_stats_initialised")
        state["value_head.4.weight"] = state["value_head.4.weight"] * std
        state["value_head.4.bias"] = state["value_head.4.bias"] * std + mean
        print(f"[PRIVILEGED_CRITIC] init: folded saved value-normalisation statistics into the output layer")
    if getattr(critic, "trunk", "resnet") == ANY_TRUNK:
        grown_any = _grow_any_trunk(state, own)
        if grown_any:
            state = dict(state)
            state.update(grown_any)
            print(f"[PRIVILEGED_CRITIC] init: grown into the any-size trunk (new parameters start at zero): "
                  f"{len(grown_any)} tensors")
    grown_inputs = _grow_inputs_by_layout(state, own, init_from, getattr(critic, "layout", None))
    if grown_inputs:
        state = dict(state)
        state.update(grown_inputs)
        print(f"[PRIVILEGED_CRITIC] init: observation grown by layout (new inputs start at zero weight): "
              f"{sorted(grown_inputs)}")
    stem = "spatial_backbone.stem.0.weight"
    # Without the checkpoint's sidecar: new spatial channels are taken to come after the saved ones.
    if stem in state and stem in own and state[stem].dim() == 4 and tuple(state[stem].shape) != tuple(own[stem].shape) \
            and state[stem].shape[0] == own[stem].shape[0] and state[stem].shape[2:] == own[stem].shape[2:] \
            and state[stem].shape[1] < own[stem].shape[1]:
        # The run's observation adds spatial channels after the saved ones (POLYVISION_UNIT_STATUS=1 appends its
        # planes after every existing plane): they start with zero weight, so V(s) is unchanged at first.
        grown = torch.zeros_like(own[stem])
        grown[:, : state[stem].shape[1]] = state[stem]
        state = dict(state)
        state[stem] = grown
        print(f"[PRIVILEGED_CRITIC] init: input channels grown to {own[stem].shape[1]}; the new ones start at zero")
    scalar = "scalar_backbone.0.weight"
    if scalar in state and scalar in own and state[scalar].dim() == 2 and own[scalar].dim() == 2 \
            and state[scalar].shape[0] == own[scalar].shape[0] and state[scalar].shape[1] < own[scalar].shape[1]:
        # The run's observation appends scalars after the saved ones (POLYVISION_TRIBE_INPUTS=1 adds its one-hots at
        # the very end): their weights start at zero, so V(s) is unchanged at first.
        n = state[scalar].shape[1]
        grown = torch.zeros_like(own[scalar])
        grown[:, :n] = state[scalar]
        state = dict(state)
        state[scalar] = grown
        for key in ("obs_normalizer.mean", "obs_normalizer.var"):
            if key in state and key in own and state[key].dim() == 1 and state[key].shape[0] < own[key].shape[0]:
                stat = own[key].clone()  # the new inputs keep their fresh statistics
                stat[: state[key].shape[0]] = state[key]
                state[key] = stat
        print(f"[PRIVILEGED_CRITIC] init: scalar inputs grown from {n} to {own[scalar].shape[1]}; the new ones start at zero")
    bad = [f"{k}: saved {tuple(v.shape)} vs run {tuple(own[k].shape)}" for k, v in state.items()
           if k in own and hasattr(v, "shape") and tuple(v.shape) != tuple(own[k].shape)]
    if bad:
        raise RuntimeError(f"[PRIVILEGED_CRITIC] {path}: shape mismatch: " + "; ".join(bad))
    critic.load_state_dict(state, strict=True)  # raises on missing / unexpected keys
    n = sum(int(v.numel()) for v in state.values() if hasattr(v, "numel"))
    print(f"[PRIVILEGED_CRITIC] init: loaded saved critic from {path} ({len(state)} tensors, {n} values)")
    return True


class PrivilegedCritic(nn.Module):
    """V(s) from the unfogged observation: spatial ResNet + scalar MLP + value MLP (the spatial agent's critic
    shape, with its own encoder so the policy's encoder is trained by the policy loss alone)."""

    def __init__(self, obs_dim: int, *, norm_obs: bool = False, hidden_channels: int = 64, value_norm: bool = True,
                 value_norm_beta: float = 0.1, value_norm_min_std: float = 1.0, trunk: str = "resnet",
                 obs_norm: str = "per_index"):
        super().__init__()
        if obs_norm not in ("per_index", "channel"):
            raise ValueError(f"privileged critic obs_norm {obs_norm!r}: per_index or channel")
        if trunk not in ("resnet", ANY_TRUNK):
            raise ValueError(f"privileged critic trunk {trunk!r}: resnet or {ANY_TRUNK}")
        self.trunk = trunk
        channels, scalar_dim = observation_sizes()
        spatial_dim = channels * BOARD_WIDTH * BOARD_HEIGHT
        self.any_size = False
        if trunk == ANY_TRUNK and int(obs_dim) != spatial_dim + scalar_dim:
            # POLYVISION_ANY_SIZE=1 (CHANGELOG 184): the any-size observation (planes padded to P, the mask plane last,
            # the any-size scalars last); P is read from each batch's width, the mask plane is the trunk's M
            from pol_env.Tribes.py.environment_contract import observation_layout
            from py_rl.cleanrl.cleanrl.spatial_any import any_size_pad_of

            lay = observation_layout(any_size_pad_of(int(obs_dim)), any_size_pad_of(int(obs_dim)), any_size=True)
            channels, scalar_dim = lay.spatial_channels, lay.scalar_dim
            spatial_dim = lay.legacy_scalar_start
            self.any_size = True
            self.layout = lay
        if int(obs_dim) != spatial_dim + scalar_dim:
            raise ValueError(
                f"Privileged critic needs the 11x11 spatial observation ({spatial_dim} + {scalar_dim}); got {obs_dim}"
            )
        self.obs_dim = int(obs_dim)
        self.scalar_dim = int(scalar_dim)
        self.spatial_channels = channels
        self.spatial_dim = spatial_dim
        self.hidden_channels = int(hidden_channels)
        self.obs_norm = obs_norm
        if norm_obs and obs_norm == "channel":
            # --norm-obs under POLYVISION_ANY_SIZE=1 (netobs): per-channel statistics over real tiles, the mask plane
            # raw (it is read from the raw observation anyway); size-free like the trunk
            if not self.any_size:
                raise ValueError("the per-channel observation normaliser needs the any-size observation")
            from py_rl.cleanrl.cleanrl.obs_normalization import ChannelObsNormalizer
            self.obs_normalizer = ChannelObsNormalizer(channels, scalar_dim, mask_channel=channels - 1)
        else:
            self.obs_normalizer = RunningObsNormalizer(self.obs_dim) if norm_obs else None
        # Value normalisation (PopArt, van Hasselt et al. 2016): the network predicts standardised returns and
        # V = mean + std * output. Without it the head has to emit raw returns (about -25 to +100 in combat) from
        # unit-scale activations, which drives its tanh layers into saturation and the critic goes flat.
        self.value_norm = bool(value_norm)
        self.value_norm_beta = float(value_norm_beta)
        self.value_norm_min_std = float(value_norm_min_std)
        if self.value_norm:
            self.register_buffer("return_mean", torch.zeros((), dtype=torch.float32))
            self.register_buffer("return_sq_mean", torch.ones((), dtype=torch.float32))
            self.register_buffer("return_stats_initialised", torch.zeros((), dtype=torch.float32))
        if trunk == ANY_TRUNK:
            from py_rl.cleanrl.cleanrl.spatial_any import AnySpatialTrunk
            self.spatial_backbone = AnySpatialTrunk(channels, hidden_channels, 128)
        else:
            self.spatial_backbone = SpatialResNetBackbone(in_channels=channels, hidden_channels=hidden_channels,
                                                          out_dim=128)
        self.scalar_backbone = nn.Sequential(
            layer_init(nn.Linear(scalar_dim, 64)),
            nn.ReLU(inplace=True),
            layer_init(nn.Linear(64, 64)),
            nn.ReLU(inplace=True),
        )
        self.value_head = nn.Sequential(
            layer_init(nn.Linear(128 + 64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0),
        )

    def extra_init_kwargs(self) -> dict:
        out = {"value_norm": self.value_norm, "value_norm_beta": self.value_norm_beta,
               "value_norm_min_std": self.value_norm_min_std}
        if self.trunk != "resnet":
            out["trunk"] = self.trunk
        if self.obs_norm != "per_index":
            out["obs_norm"] = self.obs_norm
        return out

    @staticmethod
    def is_statistic_key(key: str) -> bool:
        """State-dict entries that are running statistics, not learned weights."""
        return key.startswith("obs_normalizer.") or key.startswith("return_")

    def return_std(self) -> torch.Tensor:
        if not self.value_norm:
            return torch.ones((), device=next(self.parameters()).device)
        var = (self.return_sq_mean - self.return_mean ** 2).clamp_min(0.0)
        return var.sqrt().clamp_min(self.value_norm_min_std)

    def _features(self, x: torch.Tensor):
        """[B, obs_dim] raw observation -> (spatial embedding [B, 128], scalar embedding [B, 64])."""
        if self.any_size:
            # POLYVISION_ANY_SIZE=1 (CHANGELOG 184): P from the batch width; the board mask is read from the raw
            # observation (an observation normaliser must never rescale M)
            c = self.spatial_channels
            p = int(round(((x.shape[1] - self.scalar_dim) / c) ** 0.5))
            if c * p * p + self.scalar_dim != x.shape[1]:
                raise ValueError(f"privileged critic: a {x.shape[1]}-wide observation is no {c} x P x P + "
                                 f"{self.scalar_dim} any-size layout")
            mask = x[:, (c - 1) * p * p: c * p * p].contiguous().view(-1, 1, p, p)
            if self.obs_normalizer is not None:
                x = self.obs_normalizer(x)
            spatial = x[:, : c * p * p].contiguous().view(-1, c, p, p)
            return self.spatial_backbone(spatial, mask=mask), self.scalar_backbone(x[:, c * p * p:].contiguous())
        if self.obs_normalizer is not None:
            x = self.obs_normalizer(x)
        spatial = x[:, : self.spatial_dim].contiguous().view(-1, self.spatial_channels, BOARD_HEIGHT, BOARD_WIDTH)
        return self.spatial_backbone(spatial), self.scalar_backbone(x[:, self.spatial_dim :].contiguous())

    def normalized(self, x: torch.Tensor) -> torch.Tensor:
        """[B, obs_dim] -> [B, 1] standardised value (the raw value when value normalisation is off)."""
        return self.value_head(torch.cat(self._features(x), dim=-1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[B, obs_dim] -> [B, 1] value in return units."""
        out = self.normalized(x)
        if self.value_norm:
            out = self.return_mean + self.return_std() * out
        return out

    def normalize_returns(self, returns: torch.Tensor) -> torch.Tensor:
        if not self.value_norm:
            return returns
        return (returns - self.return_mean) / self.return_std()

    def value_loss(self, x: torch.Tensor, returns: torch.Tensor) -> torch.Tensor:
        """0.5 * mean squared error, measured in standardised units under value normalisation."""
        pred = self.normalized(x).view(-1)
        return 0.5 * ((pred - self.normalize_returns(returns.view(-1))) ** 2).mean()

    @torch.no_grad()
    def update_return_stats(self, returns: torch.Tensor) -> None:
        """Move the return statistics towards this rollout's returns and rescale the output layer so that every
        V(s) is unchanged (PopArt's "preserving outputs"). Call once per rollout, before the PPO update."""
        if not self.value_norm:
            return
        # float64 on the CPU (MPS has no float64; on the CPU this is the same computation as before).
        r = returns.detach().reshape(-1).cpu().double()
        if r.numel() == 0:
            return
        dev = self.return_mean.device
        b_mean, b_sq = r.mean().float().to(dev), (r ** 2).mean().float().to(dev)
        old_mean, old_std = self.return_mean.clone(), self.return_std().clone()
        if float(self.return_stats_initialised) == 0.0:
            # First rollout: take its statistics as they are, without preserving outputs. The fresh head's outputs
            # are unit-scale noise, which is what a standardised value should start as; preserving them would turn
            # the raw return offset (about -12 in combat) into a large standardised one the head must undo.
            self.return_mean.copy_(b_mean)
            self.return_sq_mean.copy_(b_sq)
            self.return_stats_initialised.fill_(1.0)
            return
        beta = self.value_norm_beta
        self.return_mean.mul_(1.0 - beta).add_(beta * b_mean)
        self.return_sq_mean.mul_(1.0 - beta).add_(beta * b_sq)
        new_mean, new_std = self.return_mean, self.return_std()
        last = self.value_head[-1]
        last.weight.mul_(old_std / new_std)
        last.bias.mul_(old_std).add_(old_mean - new_mean).div_(new_std)

    @torch.no_grad()
    def diagnostics(self, x: torch.Tensor) -> dict:
        """Health of the critic's features on a batch (a collapsed critic gives the same output for every state)."""
        s, c = self._features(x)  # the any-size layout too (CHANGELOG 184 review)
        h = torch.cat([s, c], dim=-1)
        pre1 = self.value_head[0](h)
        a1 = torch.tanh(pre1)
        pre2 = self.value_head[2](a1)
        a2 = torch.tanh(pre2)
        v = self.value_head[4](a2).view(-1) * (self.return_std() if self.value_norm else 1.0)
        return {
            "spatial_dead_frac": float((s.amax(dim=0) <= 0).float().mean()),
            "scalar_dead_frac": float((c.amax(dim=0) <= 0).float().mean()),
            "feature_std": float(h.std(dim=0).mean()),
            "tanh1_sat_frac": float((a1.abs() > 0.99).float().mean()),
            "tanh2_sat_frac": float((a2.abs() > 0.99).float().mean()),
            "hidden_std": float(a2.std(dim=0).mean()),
            "value_std": float(v.std()),
        }

    @torch.no_grad()
    def values(self, x: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
        """Batched no-grad V(s) for a whole rollout ([N, obs_dim] -> [N])."""
        out = [self(x[i : i + chunk]).view(-1) for i in range(0, x.shape[0], chunk)]
        return torch.cat(out) if out else x.new_zeros((0,))

    @torch.no_grad()
    def update_normalizer(self, x: torch.Tensor) -> None:
        if self.obs_normalizer is not None:
            self.obs_normalizer.update(x)


class FlatCriticGuard:
    """Detects a collapsed critic: its predictions have (almost) no spread across the rollout while the returns do.

    `observe()` is called once per PPO update with the std of the rollout's value predictions and of its returns;
    it returns True on the update where the critic has been flat for `patience` updates in a row."""

    def __init__(self, patience: int, min_value_std: float = 1e-3, min_return_std: float = 1e-2):
        self.patience = int(patience)
        self.min_value_std = float(min_value_std)
        self.min_return_std = float(min_return_std)
        self.flat_updates = 0

    def is_flat(self, value_std: float, return_std: float) -> bool:
        return value_std < self.min_value_std and return_std > self.min_return_std

    def observe(self, value_std: float, return_std: float) -> bool:
        if self.patience <= 0:
            return False
        self.flat_updates = self.flat_updates + 1 if self.is_flat(value_std, return_std) else 0
        if self.flat_updates >= self.patience:
            self.flat_updates = 0
            return True
        return False


def reinitialize_critic(critic: PrivilegedCritic, optimizer: torch.optim.Optimizer | None = None, seed: int | None = None) -> None:
    """Fresh weights for every learned layer (normaliser statistics kept) and no optimiser state for them, so Adam
    restarts its moment estimates for the critic. Parameter tensors are updated in place, so the optimiser keeps
    pointing at them."""
    if seed is not None:
        torch.manual_seed(int(seed))
    fresh = PrivilegedCritic(critic.obs_dim, norm_obs=critic.obs_normalizer is not None,
                             hidden_channels=critic.hidden_channels, **critic.extra_init_kwargs())
    current = critic.state_dict()
    keep = {k: v for k, v in current.items() if critic.is_statistic_key(k)}
    state = fresh.state_dict()
    state.update(keep)
    with torch.no_grad():
        critic.load_state_dict({k: v.to(current[k].device) for k, v in state.items()})
    if optimizer is not None:
        for p in critic.parameters():
            optimizer.state.pop(p, None)


def extract_privileged_obs(infos, num_envs: int, obs_dim: int, device) -> torch.Tensor:
    """Stack info["privileged_obs"] from a vector-env info dict into [num_envs, obs_dim]. Every env must send it."""
    from pol_env.Tribes.py.environment_contract import PRIVILEGED_OBS_INFO_KEY

    from py_rl.cleanrl.cleanrl.shared_rows import SHARED_ROW_SUFFIX, read_shared_rows

    shm_key = PRIVILEGED_OBS_INFO_KEY + SHARED_ROW_SUFFIX
    if isinstance(infos, dict) and shm_key in infos and PRIVILEGED_OBS_INFO_KEY not in infos:
        # --shm-privileged-obs: every env wrote its row into its shared-memory segment (shared_rows.py).
        present = infos.get("_" + shm_key, None)
        if present is not None and not np.asarray(present, dtype=bool).all():
            raise RuntimeError("--privileged-critic: some envs sent no privileged_obs this step")
        arr = read_shared_rows(infos[shm_key])
        if arr.shape != (int(num_envs), int(obs_dim)):
            raise RuntimeError(f"--privileged-critic: privileged_obs batch shape {arr.shape} != {(num_envs, obs_dim)}")
        return torch.from_numpy(arr).to(device)
    if not isinstance(infos, dict) or PRIVILEGED_OBS_INFO_KEY not in infos:
        raise RuntimeError(
            "--privileged-critic: the env info has no 'privileged_obs' (POLYVISION_PRIVILEGED_OBS=1 not reaching the env?)"
        )
    present = infos.get("_" + PRIVILEGED_OBS_INFO_KEY, None)
    if present is not None and not np.asarray(present, dtype=bool).all():
        raise RuntimeError("--privileged-critic: some envs sent no privileged_obs this step")
    rows = infos[PRIVILEGED_OBS_INFO_KEY]
    arr = np.asarray(np.stack([np.asarray(r, dtype=np.float32) for r in rows]) if not isinstance(rows, np.ndarray) else rows,
                     dtype=np.float32)
    if arr.shape != (int(num_envs), int(obs_dim)):
        raise RuntimeError(f"--privileged-critic: privileged_obs batch shape {arr.shape} != {(num_envs, obs_dim)}")
    return torch.from_numpy(arr).to(device)
