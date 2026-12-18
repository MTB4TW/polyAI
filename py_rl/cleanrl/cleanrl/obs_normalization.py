"""Observation normalisation that travels with the checkpoint (opt-in `--norm-obs`).

`ObsNormalizedAgent` wraps any policy from `agent_factory.make_agent`. It owns a
`RunningObsNormalizer` whose statistics are registered buffers, so they are saved in the
checkpoint's state_dict and restored by `load_state_dict`:

    policy.*              the wrapped network's parameters (unchanged names, prefixed)
    obs_normalizer.mean   per-dimension running mean           (float32, [obs_dim])
    obs_normalizer.var    per-dimension running variance       (float32, [obs_dim])
    obs_normalizer.count  number of observations merged so far (float32, scalar)
    obs_normalizer.epsilon, obs_normalizer.clip               (float32 scalars)

The normaliser only changes when the trainer calls `update()` explicitly (once per PPO iteration,
after the update), so rollouts, the PPO update and evaluation all see fixed statistics.

`ChannelObsNormalizer` (CHANNEL_OBS_NORMALIZATION_VERSION, opt-in `--norm-obs` under POLYVISION_ANY_SIZE=1) keeps
per-channel statistics over real board tiles instead, and never rescales the mask plane or the scalars the network
reads by value; its buffers are `obs_normalizer.channel_*` / `scalar_*`.

The sidecar records `"observation_normalization": OBS_NORMALIZATION_VERSION`; a sidecar without the
field means no normalisation (every checkpoint before this change). A normalised checkpoint loaded
without the wrapper, or a plain checkpoint loaded with it, fails `load_state_dict(strict=True)`
because the key sets differ, so mismatches are rejected rather than silently mis-evaluated.
"""

from typing import Mapping, Optional

import torch
import torch.nn as nn

OBS_NORMALIZATION_VERSION = "running_mean_std_v1"
# Per-channel, mask-aware statistics (opt-in --norm-obs under POLYVISION_ANY_SIZE=1 with spatial_resnet_any,
# docs/tribes-maps/changelog/netobs.md): size-free, so one checkpoint's statistics serve every board size.
CHANNEL_OBS_NORMALIZATION_VERSION = "per_channel_masked_v1"
SIDECAR_FIELD = "observation_normalization"
SUPPORTED_OBS_NORMALIZATIONS = (None, OBS_NORMALIZATION_VERSION, CHANNEL_OBS_NORMALIZATION_VERSION)


def observation_normalization_from_metadata(meta: Optional[Mapping]) -> Optional[str]:
    """Return the normalisation recorded in a checkpoint sidecar (None if absent); reject unknown values."""
    if not meta:
        return None
    value = meta.get(SIDECAR_FIELD)
    if value in (None, "", "none"):
        return None
    if value not in SUPPORTED_OBS_NORMALIZATIONS:
        raise ValueError(
            f"Checkpoint uses observation normalisation {value!r}, which this code does not support "
            f"(supported: {OBS_NORMALIZATION_VERSION!r}, {CHANNEL_OBS_NORMALIZATION_VERSION!r})."
        )
    return value


def observation_normalization_for(norm_obs: bool, environ=None) -> Optional[str]:
    """The `observation_normalization` a run records for `--norm-obs`: None when off, the per-index
    OBS_NORMALIZATION_VERSION as before, or under POLYVISION_ANY_SIZE=1 (where the observation width changes with the
    padded board and the network reads the mask plane and size scalars by value) CHANNEL_OBS_NORMALIZATION_VERSION."""
    if not norm_obs:
        return None
    from pol_env.Tribes.py.environment_contract import resolve_any_size

    return CHANNEL_OBS_NORMALIZATION_VERSION if resolve_any_size(environ) else OBS_NORMALIZATION_VERSION


class RunningObsNormalizer(nn.Module):
    """(x - mean) / sqrt(var + epsilon), clipped to [-clip, clip]; statistics merged in float64."""

    def __init__(self, obs_dim: int, epsilon: float = 1e-8, clip: float = 10.0, initial_count: float = 1e-4):
        super().__init__()
        self.register_buffer("mean", torch.zeros(int(obs_dim), dtype=torch.float32))
        self.register_buffer("var", torch.ones(int(obs_dim), dtype=torch.float32))
        self.register_buffer("count", torch.tensor(float(initial_count), dtype=torch.float32))
        self.register_buffer("epsilon", torch.tensor(float(epsilon), dtype=torch.float32))
        self.register_buffer("clip", torch.tensor(float(clip), dtype=torch.float32))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x = x.reshape(-1, self.mean.shape[0]).float()
        n = x.shape[0]
        if n == 0:
            return
        batch_mean = x.mean(dim=0).cpu().double()
        batch_var = x.var(dim=0, unbiased=False).cpu().double()
        mean = self.mean.cpu().double()
        var = self.var.cpu().double()
        count = float(self.count.item())
        total = count + n
        delta = batch_mean - mean
        new_mean = mean + delta * (n / total)
        m2 = var * count + batch_var * n + delta.pow(2) * (count * n / total)
        self.mean.copy_(new_mean.float())
        self.var.copy_((m2 / total).float())
        self.count.fill_(total)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = (x - self.mean) / torch.sqrt(self.var + self.epsilon)
        return torch.clamp(normed, -self.clip, self.clip)


class ChannelObsNormalizer(nn.Module):
    """Per-channel running statistics for a planes-then-scalars observation of any padded board side P
    (CHANNEL_OBS_NORMALIZATION_VERSION).

    The flat row is C planes of P x P (any P: read from the width) followed by S scalars. Statistics are kept per
    plane channel (C means / variances, merged over the *real* tiles only: those where the mask plane is 1, all tiles
    when there is no mask plane) and per scalar (S), so they do not depend on P and a checkpoint normalised on 11x11
    and 20x20 boards can be evaluated on 16x16 ones.

    Exempt (passed through bit-for-bit, never rescaled): the mask plane itself, the channels in `raw_channels` and the
    scalars in `raw_scalars` (the network reads them by value: the board size W/30, H/30, area, the seat count, the
    opponent slots' seat flags). Normalised planes are multiplied by the mask, so padding stays exactly 0 (not
    -mean/std). The exemption flags are saved buffers and checked on load: a checkpoint whose exemptions differ from
    the network's is refused rather than silently mis-normalised.

    Buffers (all float32 except the bool flags):
        channel_mean, channel_var [C], channel_count []  (real tiles merged so far)
        scalar_mean, scalar_var [S], scalar_count []     (rows merged so far)
        channel_raw [C], scalar_raw [S] (bool), epsilon, clip
    """

    def __init__(self, channels: int, scalar_dim: int, *, mask_channel=None, raw_channels=(), raw_scalars=(),
                 epsilon: float = 1e-8, clip: float = 10.0, initial_count: float = 1e-4):
        super().__init__()
        self.channels, self.scalar_dim = int(channels), int(scalar_dim)
        self.mask_channel = None if mask_channel is None else int(mask_channel) % self.channels
        c_raw = torch.zeros(self.channels, dtype=torch.bool)
        for c in raw_channels:
            c_raw[int(c)] = True
        if self.mask_channel is not None:
            c_raw[self.mask_channel] = True
        s_raw = torch.zeros(self.scalar_dim, dtype=torch.bool)
        for i in raw_scalars:
            s_raw[int(i)] = True
        self.register_buffer("channel_mean", torch.zeros(self.channels))
        self.register_buffer("channel_var", torch.ones(self.channels))
        self.register_buffer("channel_count", torch.tensor(float(initial_count)))
        self.register_buffer("scalar_mean", torch.zeros(self.scalar_dim))
        self.register_buffer("scalar_var", torch.ones(self.scalar_dim))
        self.register_buffer("scalar_count", torch.tensor(float(initial_count)))
        self.register_buffer("channel_raw", c_raw)
        self.register_buffer("scalar_raw", s_raw)
        self.register_buffer("epsilon", torch.tensor(float(epsilon)))
        self.register_buffer("clip", torch.tensor(float(clip)))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                              error_msgs):
        for name in ("channel_raw", "scalar_raw"):
            saved = state_dict.get(prefix + name)
            own = getattr(self, name)
            if saved is not None and (tuple(saved.shape) != tuple(own.shape)
                                      or not torch.equal(saved.to(own.device).bool(), own)):
                error_msgs.append(f"{prefix}{name}: the checkpoint's normalisation exemptions differ from this "
                                  "network's (another observation layout or network): refusing to load")
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                                      error_msgs)

    def pad_of(self, width: int) -> int:
        p = int(round(((int(width) - self.scalar_dim) / self.channels) ** 0.5))
        if self.channels * p * p + self.scalar_dim != int(width):
            raise ValueError(f"ChannelObsNormalizer: a {width}-wide row is no {self.channels} x P x P + "
                             f"{self.scalar_dim} layout")
        return p

    def _split(self, x):
        x = x.reshape(-1, x.shape[-1])
        p = self.pad_of(x.shape[-1])
        d = self.channels * p * p
        planes = x[:, :d].reshape(-1, self.channels, p, p)
        if self.mask_channel is None:
            mask = torch.ones_like(planes[:, :1])
        else:
            mask = planes[:, self.mask_channel:self.mask_channel + 1]
        return planes, x[:, d:], mask, p

    @staticmethod
    def _merge(mean, var, count, b_mean, b_var, n):
        total = count + n
        delta = b_mean - mean
        new_mean = mean + delta * (n / total)
        m2 = var * count + b_var * n + delta.pow(2) * (count * n / total)
        return new_mean, m2 / total, total

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        """Merge a batch of raw rows ([.., width]); plane statistics over the real (mask = 1) tiles only."""
        planes, scalars, mask, _ = self._split(x)
        if planes.shape[0] == 0:
            return
        pl = planes.double().cpu()
        m = (mask.double().cpu() > 0.5).double()
        n_tiles = float(m.sum())
        if n_tiles > 0:
            s1 = (pl * m).sum(dim=(0, 2, 3))
            b_mean = s1 / n_tiles
            b_var = (((pl - b_mean.view(1, -1, 1, 1)) ** 2) * m).sum(dim=(0, 2, 3)) / n_tiles
            mean, var, total = self._merge(self.channel_mean.cpu().double(), self.channel_var.cpu().double(),
                                           float(self.channel_count.item()), b_mean, b_var, n_tiles)
            self.channel_mean.copy_(mean.float())
            self.channel_var.copy_(var.float())
            self.channel_count.fill_(total)
        sc = scalars.double().cpu()
        n = sc.shape[0]
        mean, var, total = self._merge(self.scalar_mean.cpu().double(), self.scalar_var.cpu().double(),
                                       float(self.scalar_count.item()), sc.mean(dim=0), sc.var(dim=0, unbiased=False),
                                       float(n))
        self.scalar_mean.copy_(mean.float())
        self.scalar_var.copy_(var.float())
        self.scalar_count.fill_(total)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        planes, scalars, mask, p = self._split(x)
        dt = planes.dtype
        cm = self.channel_mean.to(dt).view(1, -1, 1, 1)
        cs = torch.sqrt(self.channel_var.to(dt) + self.epsilon.to(dt)).view(1, -1, 1, 1)
        clip = self.clip.to(dt)
        normed = torch.clamp((planes - cm) / cs, -clip, clip) * mask
        planes_out = torch.where(self.channel_raw.view(1, -1, 1, 1), planes, normed)
        sn = torch.clamp((scalars - self.scalar_mean.to(dt)) / torch.sqrt(self.scalar_var.to(dt) + self.epsilon.to(dt)),
                         -clip, clip)
        scalars_out = torch.where(self.scalar_raw.view(1, -1), scalars, sn)
        return torch.cat([planes_out.flatten(1), scalars_out], dim=1).reshape(shape)


class ObsNormalizedAgent(nn.Module):
    """Normalises the observation argument, then calls the wrapped policy.

    Wrapping (rather than patching the policy's methods) keeps the policy's internal calls, e.g.
    get_action_and_value -> get_action_distribution, from normalising twice. Other attributes are
    delegated to the wrapped policy.
    """

    _OBS_METHODS = ("get_value", "get_action_distribution", "get_action_and_value", "encode_state")

    def __init__(self, policy: nn.Module, obs_dim: int, epsilon: float = 1e-8, clip: float = 10.0,
                 normalizer: Optional[nn.Module] = None):
        super().__init__()
        self.policy = policy
        # `normalizer`: a ChannelObsNormalizer (CHANNEL_OBS_NORMALIZATION_VERSION); default the per-index one
        self.obs_normalizer = normalizer if normalizer is not None else RunningObsNormalizer(
            obs_dim, epsilon=epsilon, clip=clip)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return self.obs_normalizer(x)

    def get_value(self, x, *args, **kwargs):
        return self.policy.get_value(self.normalize(x), *args, **kwargs)

    def get_action_distribution(self, x, *args, **kwargs):
        return self.policy.get_action_distribution(self.normalize(x), *args, **kwargs)

    def get_action_and_value(self, x, *args, **kwargs):
        return self.policy.get_action_and_value(self.normalize(x), *args, **kwargs)

    def encode_state(self, x, *args, **kwargs):
        return self.policy.encode_state(self.normalize(x), *args, **kwargs)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            pass
        value = getattr(super().__getattr__("policy"), name)
        # Plain attributes (actor_mode, max_legal_actions, ...) are delegated. Submodules and other
        # methods are not: calling them directly would skip normalisation, so fail loudly instead.
        if callable(value):
            raise AttributeError(
                f"{name!r} is not exposed by ObsNormalizedAgent (calling it would bypass observation "
                f"normalisation); use agent.policy.{name} on agent.normalize(obs) explicitly."
            )
        return value
