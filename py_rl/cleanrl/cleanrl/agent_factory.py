"""Construct policies using recorded architecture metadata (legacy defaults to MLP)."""
def make_agent(envs, *, network_arch="mlp", observation_normalization=None, **kwargs):
    """Build the policy for `network_arch`.

    observation_normalization: None (default, every checkpoint before 053) or
    obs_normalization.OBS_NORMALIZATION_VERSION, which wraps the policy in ObsNormalizedAgent so the
    normalisation statistics are part of the state_dict. Pass the value recorded in the checkpoint
    sidecar (see obs_normalization.observation_normalization_from_metadata). CHANNEL_OBS_NORMALIZATION_VERSION
    (spatial_resnet_any only) uses the per-channel, mask-aware ChannelObsNormalizer laid out by the network's
    obs_norm_spec().
    """
    agent = _make_policy(envs, network_arch=network_arch, **kwargs)
    if observation_normalization is None:
        return agent
    from py_rl.cleanrl.cleanrl.obs_normalization import (CHANNEL_OBS_NORMALIZATION_VERSION, OBS_NORMALIZATION_VERSION,
                                                         ChannelObsNormalizer, ObsNormalizedAgent)
    if observation_normalization == CHANNEL_OBS_NORMALIZATION_VERSION:
        # per-channel statistics over real tiles (size-free); the network names what must stay raw
        spec = getattr(agent, "obs_norm_spec", None)
        if spec is None:
            raise ValueError(f"{CHANNEL_OBS_NORMALIZATION_VERSION} needs a network that declares its observation "
                             f"layout (spatial_resnet_any), not {network_arch}")
        return ObsNormalizedAgent(agent, 0, normalizer=ChannelObsNormalizer(**spec()))
    if observation_normalization != OBS_NORMALIZATION_VERSION:
        raise ValueError(f"Unknown observation normalisation: {observation_normalization!r}")
    import numpy as np
    obs_dim = int(np.prod(envs.single_observation_space.shape))
    return ObsNormalizedAgent(agent, obs_dim)


TRIBE_GUESS_ARCH_SUFFIX = "+tribe_guess"  # environment_contract.TRIBE_GUESS_ARCH_SUFFIX


NSEAT_VALUE_ARCH_SUFFIX = "+nseat_value"  # spatial_any.NSEAT_VALUE_ARCH_SUFFIX (spatial_resnet_any only)
FACTORED_SCORER_ARCH_SUFFIX = "+factored_scorer"  # spatial_any.FACTORED_SCORER_ARCH_SUFFIX (spatial_resnet_any only)
SEAT_RANK_ARCH_SUFFIX = "+seat_rank"  # spatial_any.SEAT_RANK_ARCH_SUFFIX (spatial_resnet_any only; nplayers)


def split_network_arch(network_arch: str):
    """(base architecture, whether it has the opponent-tribe guess head). The base keeps any other suffix
    (spatial_resnet_any's "+nseat_value"); "+tribe_guess" may stand anywhere among the suffixes."""
    arch = str(network_arch)
    if arch.endswith(TRIBE_GUESS_ARCH_SUFFIX):
        return arch[: -len(TRIBE_GUESS_ARCH_SUFFIX)], True
    if TRIBE_GUESS_ARCH_SUFFIX + "+" in arch:
        return arch.replace(TRIBE_GUESS_ARCH_SUFFIX + "+", "+", 1), True
    return arch, False


def unwrap_policy(agent):
    """The policy network inside an ObsNormalizedAgent (or the agent itself)."""
    return getattr(agent, "policy", agent)


def _make_policy(envs, *, network_arch="mlp", **kwargs):
    network_arch, guess = split_network_arch(network_arch)
    base = network_arch.split("+")[0]
    if base == "spatial_resnet_any":  # CHANGELOG 183: any size, any number of opponents, size-free actions
        suffixes = {"+" + p for p in network_arch.split("+")[1:]}
        from py_rl.cleanrl.cleanrl.spatial_any import COORD_PLANES_ARCH_SUFFIX, SpatialAnyAgent
        from py_rl.cleanrl.cleanrl.strategy_z import STRATZ_ARCH_SUFFIX  # strategy z (stratz_v1)
        unknown = suffixes - {NSEAT_VALUE_ARCH_SUFFIX, FACTORED_SCORER_ARCH_SUFFIX, COORD_PLANES_ARCH_SUFFIX,
                              STRATZ_ARCH_SUFFIX, SEAT_RANK_ARCH_SUFFIX}
        if unknown:
            raise ValueError(f"Unknown spatial_resnet_any suffix(es) {sorted(unknown)} in {network_arch}")
        if FACTORED_SCORER_ARCH_SUFFIX in suffixes:  # opt-in: "pick the source, then its action" (netobs)
            kwargs["factored_scorer"] = True
        if COORD_PLANES_ARCH_SUFFIX in suffixes:  # opt-in (sizecurr); absent: unchanged
            kwargs["coord_planes"] = True
        if STRATZ_ARCH_SUFFIX in suffixes:
            kwargs["strategy_z"] = True
        if SEAT_RANK_ARCH_SUFFIX in suffixes:  # only when asked: the constructor (and its RNG draws) is otherwise as before
            kwargs["seat_rank"] = True
        return SpatialAnyAgent(envs, opponent_tribe_guess=guess, nseat_value=NSEAT_VALUE_ARCH_SUFFIX in suffixes,
                               **kwargs)
    if guess:
        if network_arch not in ("spatial_resnet_composed", "spatial_resnet_composed_wide"):
            raise ValueError(f"{TRIBE_GUESS_ARCH_SUFFIX} needs a composed spatial network, not {network_arch}")
        kwargs["opponent_tribe_guess"] = True
    if network_arch == "mlp":
        from py_rl.cleanrl.cleanrl.ppo import Agent
        return Agent(envs, **kwargs)
    if network_arch in ("spatial_resnet", "spatial_resnet_local"):
        from py_rl.cleanrl.cleanrl.spatial_agent import SpatialResNetAgent
        return SpatialResNetAgent(envs, local_action_features=network_arch == "spatial_resnet_local", **kwargs)
    if network_arch == "spatial_resnet_composed":
        from py_rl.cleanrl.cleanrl.spatial_agent import SpatialResNetAgent
        return SpatialResNetAgent(envs, composed_actions=True, **kwargs)
    if network_arch == "spatial_resnet_composed_wide":
        from py_rl.cleanrl.cleanrl.spatial_agent import WIDE_WIDTHS, SpatialResNetAgent
        return SpatialResNetAgent(envs, composed_actions=True, widths=WIDE_WIDTHS, **kwargs)
    raise ValueError(f"Unknown network architecture: {network_arch}")
