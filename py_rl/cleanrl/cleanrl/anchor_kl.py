"""KL to a frozen anchor policy (`ppo.py --teacher checkpoint:PATH`): the hand-off from distillation to RL.

A distilled checkpoint (tools/kevinz_distill) starts RL near its teacher's strength; plain PPO tends to forget that
quickly while the critic and the advantages are still poor. As in AlphaStar's KL to its supervised policy, the PPO
loss gains

    coef(t) * mean_over_minibatch( KL(anchor(. | s) || pi(. | s)) )   over the legal slots of s

where the anchor is a frozen copy of a checkpoint (normally the distilled start) and coef(t) follows the existing
--teacher-coef / --teacher-decay-frac schedule (linear to 0). The anchor runs in the learner only, on the
minibatch the PPO update already holds (one forward without gradients), so it costs no env time and works on any
engine (Tribes, polybots-engine, kevinz917's) and device. Training only: the checkpoint format is unchanged.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Optional

import re

import torch

ANCHOR_PREFIX = "checkpoint:"
ENGINE_MARKER_RE = re.compile(r"\+(?:polybots|kevinz)_r\d+_v\d+")


def anchor_path(teacher: Optional[str]) -> Optional[str]:
    """PATH of `--teacher checkpoint:PATH`, else None."""
    if teacher and str(teacher).startswith(ANCHOR_PREFIX):
        path = str(teacher)[len(ANCHOR_PREFIX):]
        if not path:
            raise RuntimeError("--teacher checkpoint:PATH needs a path")
        return path
    return None


INTERFACE_KEYS = ("action_catalog_fingerprint", "legal_action_feature_version", "legal_action_feature_dim",
                  "observation_dim", "action_space_n", "actor_mode", "phase1_environment_version")


def _base_version(version) -> str:
    """The environment version without an engine marker (+polybots_r124_v1, +kevinz_r123_v1, ...): the same interface
    on any engine."""
    return ENGINE_MARKER_RE.sub("", str(version))


def check_interface(meta: dict, expected: dict, path: str = "") -> None:
    """Raise unless the anchor checkpoint `meta` has the run's action interface `expected` (keys the run has not
    filled in are skipped). The environment version is compared without the engine marker, so an anchor trained
    on Tribes, polybots-engine or kevinz917's engine fits a run on another of them with the same interface, but a
    riders-interface anchor (unit status, extra actions, rules off) never fits a default-interface run."""
    for key in INTERFACE_KEYS:
        a, b = meta.get(key), expected.get(key)
        if a is None or b is None:
            continue
        if key == "phase1_environment_version":
            a, b = _base_version(a), _base_version(b)
        if str(a) != str(b):
            raise RuntimeError(f"--teacher {ANCHOR_PREFIX}{path}: {key} {a!r} differs from the run's {b!r}")


def load_anchor(path: str, envs, device, expected_meta: Optional[dict] = None):
    """The frozen anchor agent of checkpoint `path` (its own architecture, from its sidecar). It must use the run's
    action interface (same catalog, legal-slot features): its KL is taken over the run's legal slots."""
    from pol_env.Tribes.py.environment_contract import read_checkpoint_metadata
    from py_rl.cleanrl.cleanrl.agent_factory import make_agent
    from py_rl.cleanrl.cleanrl.obs_normalization import observation_normalization_from_metadata

    meta = read_checkpoint_metadata(path)
    if expected_meta is not None:
        check_interface(meta, expected_meta, path)
    adapter = SimpleNamespace(single_observation_space=envs.single_observation_space,
                              single_action_space=envs.single_action_space)
    agent = make_agent(adapter, network_arch=meta.get("network_arch", "mlp"), actor_mode=meta["actor_mode"],
                       max_legal_actions=int(meta["max_legal_actions"]),
                       legal_action_feature_dim=int(meta["legal_action_feature_dim"]),
                       observation_normalization=observation_normalization_from_metadata(meta))
    agent.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    agent.to(device).eval()
    for p in agent.parameters():
        p.requires_grad_(False)
    return agent


def anchor_kl(anchor, dist: torch.distributions.Categorical, obs, legal_ids, legal_valid, legal_features):
    """Mean over the minibatch of KL(anchor || pi) over the valid legal slots; `dist` is the policy's distribution
    on the same rows (agent.get_action_and_value(..., return_distribution=True))."""
    with torch.no_grad():
        a = anchor.get_action_distribution(obs, legal_global_ids=legal_ids, legal_action_valid_mask=legal_valid,
                                           legal_action_features=legal_features)
        a_logp = torch.log_softmax(a.logits.float(), dim=-1)
        a_p = a_logp.exp()
    logp = torch.log_softmax(dist.logits.float(), dim=-1)
    valid = legal_valid.bool()
    kl = torch.where(valid, a_p * (a_logp - logp), torch.zeros_like(logp)).sum(-1)
    return kl.mean()


__all__ = ["ANCHOR_PREFIX", "anchor_path", "anchor_kl", "check_interface", "load_anchor"]
