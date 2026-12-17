"""APPROXIMATE, opt-in (default off): score only the legal slots in a composed spatial policy's action head.

POLYVISION_POLICY_TRIM=1 replaces `get_action_distribution` of a `spatial_resnet_composed` snapshot (actor mode
legal_features) by the same network run on the valid (state, slot) pairs only, instead of on every padded slot:
B0 pads each decision to 512 slots while an f3 decision has about 25 legal ones on average. The state trunk is
unchanged. The logits are written back into a (batch, 512) tensor filled with the original mask value -1e8, so
the Categorical (normalisation, argmax, sampling) is taken over the same slots as before.

This is NOT bit-exact: the action head's matrix products have another row count, and the CPU kernels then round
differently, so about a third of the logits differ in the last bit (up to ~2e-6 absolute in our measurements).
Argmax and sampled slots almost always agree, but a turn search can diverge after a near-tie, so games are not
guaranteed identical. Judge it by win rate, not by the identical-games test. Off (the default): no change.
"""

from __future__ import annotations

import os

TRIM_ENV_VAR = "POLYVISION_POLICY_TRIM"
STATS = {"trimmed": 0, "fallback": 0}


def trim_on(environ=None) -> bool:
    environ = os.environ if environ is None else environ
    return str(environ.get(TRIM_ENV_VAR, "0")).strip().lower() in ("1", "true", "on", "yes")


def _parts(agent):
    """(normalise(x) or None, the SpatialResNetAgent) when this agent's head can be trimmed, else None."""
    policy = getattr(agent, "policy", None) if hasattr(agent, "obs_normalizer") else agent
    if policy is None:
        return None
    if not (getattr(policy, "composed_actions", False) and getattr(policy, "actor_mode", None) == "legal_features"
            and getattr(policy, "action_feature_encoder", None) is not None
            and getattr(policy, "action_scorer", None) is not None
            # SpatialResNetAgent's id-decoding scorer only: spatial_resnet_any (CHANGELOG 183) is composed too but
            # reads (type, src, tgt) columns and a masked trunk, so it keeps its own (chunked) forward
            and getattr(policy, "action_type_starts", None) is not None and hasattr(policy, "action_types")):
        return None
    norm = agent.normalize if policy is not agent else None
    return norm, policy


def trimmed_distribution(agent, x, legal_global_ids, legal_action_valid_mask, legal_action_features):
    import torch
    from torch.distributions import Categorical

    from py_rl.cleanrl.cleanrl.spatial_agent import BOARD_HEIGHT, BOARD_WIDTH

    norm, pol = _parts(agent)
    xn = norm(x) if norm is not None else x
    h, _combined, grid = pol.encode_state(xn, return_grid=True)
    legal_ids = legal_global_ids.long()
    valid = legal_action_valid_mask.bool()
    if not valid.any(dim=-1).all():
        raise ValueError("Each policy decision requires at least one valid legal action")
    b_idx, k_idx = valid.nonzero(as_tuple=True)
    ids_v = legal_ids[b_idx, k_idx]
    feats_v = legal_action_features[b_idx, k_idx].float()
    types = pol.action_types(ids_v)
    legal_emb = pol.action_type_embedding(types)
    feat_emb = pol.action_feature_encoder(feats_v)
    coords = feats_v[:, 43:47].clamp(0, 1)
    xy = (coords * (BOARD_WIDTH - 1)).round().long()
    flat = grid.flatten(2).transpose(1, 2)  # (B, H*W, C), planes flattened as [x, y]
    local = torch.cat([flat[b_idx, xy[:, o] * BOARD_HEIGHT + xy[:, o + 1]] for o in (0, 2)], dim=-1)
    local = local * pol.action_type_has_tile[types].unsqueeze(-1).to(local.dtype)
    raw = pol.action_scorer(torch.cat([h[b_idx], legal_emb, feat_emb, local], dim=-1)).squeeze(-1).float()
    logits = torch.full(valid.shape, -1e8, dtype=raw.dtype)
    logits[b_idx, k_idx] = raw
    return Categorical(logits=logits)


class TrimDistribution:
    """Stands in for agent.get_action_distribution; trims only while POLYVISION_POLICY_TRIM=1 (see above)."""

    def __init__(self, agent, fn):
        self.agent, self.fn = agent, fn
        self.ok = _parts(agent) is not None

    def __call__(self, x, action_mask=None, legal_global_ids=None, legal_action_valid_mask=None,
                 legal_action_features=None):
        if (self.ok and trim_on() and action_mask is None and legal_global_ids is not None
                and legal_action_valid_mask is not None and legal_action_features is not None):
            import torch

            if torch.is_inference_mode_enabled():
                STATS["trimmed"] += 1
                return trimmed_distribution(self.agent, x, legal_global_ids, legal_action_valid_mask,
                                            legal_action_features)
        STATS["fallback"] += 1
        return self.fn(x, action_mask=action_mask, legal_global_ids=legal_global_ids,
                       legal_action_valid_mask=legal_action_valid_mask, legal_action_features=legal_action_features)
