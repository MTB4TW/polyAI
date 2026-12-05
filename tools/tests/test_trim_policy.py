"""polybots_trim_policy (approximate, opt-in): the valid-slot action head agrees with the padded one to float
rounding, keeps the padded slots at -1e8, and is off unless POLYVISION_POLICY_TRIM=1."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pol_env.Tribes.py import polybots_trim_policy as tp  # noqa: E402


def _agent():
    from types import SimpleNamespace

    from py_rl.cleanrl.cleanrl.agent_factory import make_agent
    from py_rl.cleanrl.cleanrl.spatial_agent import observation_sizes

    from py_rl.cleanrl.cleanrl.spatial_agent import BOARD_HEIGHT, BOARD_WIDTH

    channels, scalars = observation_sizes()
    obs_dim = channels * BOARD_WIDTH * BOARD_HEIGHT + scalars
    import gymnasium as gym

    space = SimpleNamespace(single_observation_space=gym.spaces.Box(-1e9, 1e9, (int(obs_dim),), np.float32),
                            single_action_space=gym.spaces.Discrete(78675))
    torch.manual_seed(0)
    return make_agent(space, network_arch="spatial_resnet_composed", actor_mode="legal_features",
                      max_legal_actions=64, legal_action_feature_dim=47).eval()


def _inputs(agent, b, k=64, seed=0):
    rng = np.random.default_rng(seed)
    obs_dim = agent.spatial_dim + agent.scalar_backbone[0].in_features
    x = torch.as_tensor(rng.standard_normal((b, obs_dim)).astype(np.float32))
    ids = torch.as_tensor(rng.integers(0, 78675, (b, k)), dtype=torch.long)
    n = rng.integers(1, k, b)
    valid = torch.as_tensor(np.arange(k)[None, :] < n[:, None])
    feats = torch.as_tensor(rng.random((b, k, 47)).astype(np.float32))
    return x, ids, valid, feats


def test_trimmed_head_matches_to_rounding_and_masks_padding():
    try:
        agent = _agent()
    except Exception as exc:  # the factory's signature or the observation layout changed
        pytest.skip(f"cannot build a composed spatial agent here: {exc}")
    for b in (1, 5, 17):
        x, ids, valid, feats = _inputs(agent, b, seed=b)
        with torch.inference_mode():
            full = agent.get_action_distribution(x, legal_global_ids=ids, legal_action_valid_mask=valid,
                                                 legal_action_features=feats).logits
            trim = tp.trimmed_distribution(agent, x, ids, valid, feats).logits
        assert trim.shape == full.shape
        assert torch.allclose(trim, full, rtol=0, atol=1e-4)
        assert torch.equal(trim.argmax(-1), full.argmax(-1))
        assert torch.equal(trim[~valid], full[~valid])  # padded slots: the same normalised mask value


def test_off_by_default_and_on_with_the_toggle(monkeypatch):
    try:
        agent = _agent()
    except Exception as exc:
        pytest.skip(f"cannot build a composed spatial agent here: {exc}")
    wrapped = tp.TrimDistribution(agent, agent.get_action_distribution)
    assert wrapped.ok
    x, ids, valid, feats = _inputs(agent, 3)
    monkeypatch.delenv(tp.TRIM_ENV_VAR, raising=False)
    before = dict(tp.STATS)
    with torch.inference_mode():
        a = wrapped(x, legal_global_ids=ids, legal_action_valid_mask=valid, legal_action_features=feats).logits
        b = agent.get_action_distribution(x, legal_global_ids=ids, legal_action_valid_mask=valid,
                                          legal_action_features=feats).logits
        assert torch.equal(a, b) and tp.STATS["trimmed"] == before["trimmed"]
        monkeypatch.setenv(tp.TRIM_ENV_VAR, "1")
        wrapped(x, legal_global_ids=ids, legal_action_valid_mask=valid, legal_action_features=feats)
        assert tp.STATS["trimmed"] == before["trimmed"] + 1
