#!/usr/bin/env python
"""Widen a combat checkpoint to a larger interface (today: unit status), with the new inputs at zero weight.

    python tools/widen_checkpoint.py runs/init/b0/model_checkpoint_6832896.cleanrl_model --unit-status \\
        --output runs/init/b0_unit_status/b0_unit_status.cleanrl_model

The copy is what `ppo.py --init-from SOURCE` builds at step 0 in a POLYVISION_UNIT_STATUS=1 run (the same code:
init_from.apply_init_from for the policy, privileged_critic.load_privileged_critic_for_init for the critic), saved
as a unit-status checkpoint:
- the policy: the spatial stem gains the 5 unit-status planes and the legal-action feature encoder the 4
  attack-outcome features (CHANGELOG 087), all with zero weight; every other tensor is copied unchanged;
- the sidecar: observation_dim, legal_action_feature_dim, legal_action_feature_version and
  phase1_environment_version as a run trained with POLYVISION_UNIT_STATUS=1 records them, plus `widened_from`
  (the source's path, SHA-256 and interface);
- the privileged critic (X.privileged_critic.pt) when the source has one, its stem grown the same way.

So the copy loads wherever a unit-status checkpoint loads (`--teacher checkpoint:PATH` in a unit-status run, a
league snapshot, evaluate_polybots.py) and computes exactly what the source computes: the new inputs are read by
zero weights. tools/check_widened_logits.py checks that on real polybots decisions.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

WIDEN_VERSION = "widen_unit_status_v1"
# Suffixes that come after "+unit_status_v1" in an environment version (register_env builds base, fog memory,
# unit status, extra actions, then the wrapper rules off and the game rules; the engine marker goes before those).
_AFTER_UNIT_STATUS = ("+extra_actions_", "+polybots_r", "+kevinz_r", "+wrapper_rules_off_", "+rules_")


def sha256_of(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def unit_status_version(version: str) -> str:
    """The environment version a run with POLYVISION_UNIT_STATUS=1 reports, from one without it."""
    from pol_env.Tribes.py.environment_contract import UNIT_STATUS_VERSION_SUFFIX, unit_status_of_version

    v = str(version)
    if unit_status_of_version(v):
        return v
    cut = [i for i in (v.find(s) for s in _AFTER_UNIT_STATUS) if i >= 0]
    i = min(cut) if cut else len(v)
    return v[:i] + UNIT_STATUS_VERSION_SUFFIX + v[i:]


def _like(source_value, value):
    """`value` with the type the source sidecar used for the field (some sidecars hold numbers as strings)."""
    return str(value) if isinstance(source_value, str) else value


def widened_meta(meta: dict, extra: bool = False) -> dict:
    """The sidecar of the unit-status copy of a checkpoint with sidecar `meta` (without the provenance); with
    `extra`, also the extra polybots inputs (POLYVISION_POLYBOTS_EXTRA=1, CHANGELOG 117)."""
    from pol_env.Tribes.py.environment_contract import (
        UNIT_STATUS_ACTION_FEATURES, UNIT_STATUS_FEATURE_VERSION_SUFFIX, unit_status_of_version,
    )
    from py_rl.cleanrl.cleanrl.init_from import observation_layout_for

    version = str(meta.get("phase1_environment_version", ""))
    if not version.startswith("combat_"):
        raise SystemExit(f"unit status is combat-only; this checkpoint's environment version is {version!r}")
    if unit_status_of_version(version):
        raise SystemExit("the checkpoint already has unit status")
    if str(meta.get("actor_mode", "")).strip().lower() != "legal_features":
        raise SystemExit("the attack-outcome features need --actor-mode legal_features")
    out = dict(meta)
    out["phase1_environment_version"] = unit_status_version(version)
    layout = observation_layout_for({k: v for k, v in out.items() if k != "observation_dim"})
    out["observation_dim"] = _like(meta.get("observation_dim"), layout.expected_obs_dim)
    out["legal_action_feature_dim"] = _like(meta.get("legal_action_feature_dim"),
                                            int(meta["legal_action_feature_dim"]) + len(UNIT_STATUS_ACTION_FEATURES))
    out["legal_action_feature_version"] = str(meta["legal_action_feature_version"]) + UNIT_STATUS_FEATURE_VERSION_SUFFIX
    if extra:
        from pol_env.Tribes.py.environment_contract import (
            POLYBOTS_EXTRA_FEATURE_VERSION_SUFFIX, POLYBOTS_EXTRA_VERSION_SUFFIX, UNIT_STATUS_VERSION_SUFFIX,
            polybots_extra_sizes,
        )
        v = out["phase1_environment_version"]
        out["phase1_environment_version"] = v.replace(UNIT_STATUS_VERSION_SUFFIX,
                                                      UNIT_STATUS_VERSION_SUFFIX + POLYBOTS_EXTRA_VERSION_SUFFIX, 1)
        layout = observation_layout_for({k: v for k, v in out.items() if k != "observation_dim"})
        out["observation_dim"] = _like(meta.get("observation_dim"), layout.expected_obs_dim)
        out["legal_action_feature_dim"] = _like(meta.get("legal_action_feature_dim"),
                                                int(out["legal_action_feature_dim"]) + polybots_extra_sizes()[2])
        out["legal_action_feature_version"] += POLYBOTS_EXTRA_FEATURE_VERSION_SUFFIX
    observation_layout_for(out)  # now consistent
    return out


def interface_environ(meta: dict) -> dict:
    """The settings a network for checkpoint `meta` is sized from (rules, fog memory, unit status, extra actions)."""
    from pol_env.Tribes.py.environment_contract import fog_memory_of_version
    from pol_env.Tribes.py.polybots_env import checkpoint_interface
    from py_rl.cleanrl.cleanrl.init_from import rules_of_version

    version = meta.get("phase1_environment_version")
    env = {"POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1", "POLYVISION_RULES": rules_of_version(version),
           "POLYVISION_FOG_MEMORY": "1" if fog_memory_of_version(version) else "0"}
    for key, value in checkpoint_interface(meta).items():
        env[key] = value or ("none" if key.endswith("EXTRA_ACTIONS") else "")
    return env


@contextlib.contextmanager
def patched_environ(values: dict):
    saved = {k: os.environ.get(k) for k in values}
    os.environ.update({k: str(v) for k, v in values.items()})
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def make_policy(meta: dict, state=None):
    """The checkpoint's network (its own architecture and interface), optionally with `state` loaded, in eval mode."""
    import gymnasium as gym
    import numpy as np

    from py_rl.cleanrl.cleanrl.agent_factory import make_agent
    from py_rl.cleanrl.cleanrl.obs_normalization import observation_normalization_from_metadata

    obs_dim = int(meta["observation_dim"])
    adapter = SimpleNamespace(
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32),
        single_action_space=gym.spaces.Discrete(int(meta["action_space_n"])))
    with patched_environ(interface_environ(meta)):
        agent = make_agent(adapter, network_arch=meta.get("network_arch", "mlp"), actor_mode=meta["actor_mode"],
                           max_legal_actions=int(meta["max_legal_actions"]),
                           legal_action_feature_dim=int(meta["legal_action_feature_dim"]),
                           observation_normalization=observation_normalization_from_metadata(meta))
    if state is not None:
        agent.load_state_dict(state)
    return agent.eval()


def grow_policy(source: str, target_meta: dict):
    """(network for `target_meta` grown from checkpoint `source` by init_from, its report). Refuses a growth that
    leaves any tensor freshly initialised or any source tensor unused: the copy must be exact."""
    from py_rl.cleanrl.cleanrl.init_from import apply_init_from

    agent = make_policy(target_meta)
    with patched_environ(interface_environ(target_meta)):
        report = apply_init_from(agent, source, target_meta=target_meta,
                                 network_arch=target_meta.get("network_arch", "mlp"), reset="none")
    if report["kept_fresh"] or report["unused_source_keys"] or report["reset"]:
        raise SystemExit(f"growth is not exact: kept_fresh={report['kept_fresh']} "
                         f"unused={report['unused_source_keys']} reset={report['reset']}")
    return agent.eval(), report


def make_privileged_critic(meta: dict, saved_state: dict):
    """A PrivilegedCritic for `meta`'s observation, configured like the saved one (normaliser, value norm)."""
    from py_rl.cleanrl.cleanrl.privileged_critic import PrivilegedCritic

    with patched_environ(interface_environ(meta)):
        return PrivilegedCritic(int(meta["observation_dim"]),
                                norm_obs=any(k.startswith("obs_normalizer.") for k in saved_state),
                                value_norm="return_mean" in saved_state).eval()


def grow_privileged_critic(source: str, target_meta: dict):
    """The source's privileged critic grown to `target_meta` (load_privileged_critic_for_init), or None."""
    import torch

    from py_rl.cleanrl.cleanrl.privileged_critic import load_privileged_critic_for_init, privileged_critic_path

    path = privileged_critic_path(source)
    if not os.path.isfile(path):
        return None
    critic = make_privileged_critic(target_meta, torch.load(path, map_location="cpu"))
    with patched_environ(interface_environ(target_meta)):
        load_privileged_critic_for_init(critic, source)
    return critic.eval()


def new_input_slices(source_meta: dict, target_meta: dict) -> dict:
    """{tensor name: (dim, [indices])} of the inputs the widening added (they must hold zero weight)."""
    from py_rl.cleanrl.cleanrl.init_from import observation_index_map, observation_layout_for

    src, tgt = observation_layout_for(source_meta), observation_layout_for(target_meta)
    index_map = observation_index_map(src, tgt)
    kept_channels = {index_map[c * src.n_tiles] // tgt.n_tiles for c in range(src.spatial_channels)}
    new_channels = [c for c in range(tgt.spatial_channels) if c not in kept_channels]
    kept_scalars = {index_map[src.legacy_scalar_start + j] - tgt.legacy_scalar_start for j in range(src.scalar_dim)}
    new_scalars = [j for j in range(tgt.scalar_dim) if j not in kept_scalars]
    fdim_s, fdim_t = int(source_meta["legal_action_feature_dim"]), int(target_meta["legal_action_feature_dim"])
    return {"spatial_backbone.stem.0.weight": (1, new_channels), "scalar_backbone.0.weight": (1, new_scalars),
            "action_feature_encoder.0.weight": (1, list(range(fdim_s, fdim_t)))}


def check_zero_growth(source_state: dict, grown_state: dict, source_meta: dict, target_meta: dict) -> dict:
    """Raise unless the grown state is the source state plus zero weights on the new inputs; returns counts."""
    import torch

    slices = new_input_slices(source_meta, target_meta)
    same = grown = 0
    for key, value in source_state.items():
        g = grown_state[key]
        if tuple(g.shape) == tuple(value.shape):
            if not torch.equal(g, value.to(g.dtype)):
                raise AssertionError(f"{key} changed")
            same += 1
            continue
        dim, new = slices.get(key.split("policy.", 1)[-1], (None, None))
        if dim is None:
            raise AssertionError(f"{key}: {tuple(value.shape)} -> {tuple(g.shape)} is not an input unit status adds")
        keep = [i for i in range(g.shape[dim]) if i not in set(new)]
        if not torch.equal(g.index_select(dim, torch.tensor(keep)), value.to(g.dtype)):
            raise AssertionError(f"{key}: the source's weights moved")
        if new and bool(g.index_select(dim, torch.tensor(new)).abs().max() != 0):
            raise AssertionError(f"{key}: the new inputs do not start at zero")
        grown += 1
    if set(grown_state) != set(source_state):
        raise AssertionError(f"keys differ: {sorted(set(grown_state) ^ set(source_state))}")
    return {"same": same, "grown": grown}


def widen(source: str, output: str, overwrite: bool = False, extra: bool = False) -> dict:
    """Write the unit-status copy of checkpoint `source` to `output` (+ sidecar, + privileged critic); returns its
    sidecar."""
    import torch

    from py_rl.cleanrl.cleanrl.init_from import load_checkpoint
    from py_rl.cleanrl.cleanrl.privileged_critic import privileged_critic_path

    source = str(Path(source).resolve())
    output = str(Path(output).resolve())
    if output == source:
        raise SystemExit("--output must differ from the source")
    targets = [output, output + ".action_interface.json", privileged_critic_path(output)]
    if not overwrite and any(os.path.exists(p) for p in targets):
        raise SystemExit(f"{output} (or its sidecar / critic) exists; pass --overwrite")
    source_state, source_meta = load_checkpoint(source)
    meta = widened_meta(source_meta, extra=extra)
    agent, report = grow_policy(source, meta)
    state = agent.state_dict()
    counts = check_zero_growth(source_state, state, source_meta, meta)
    critic = grow_privileged_critic(source, meta)
    critic_src = privileged_critic_path(source)
    if critic is not None:
        check_zero_growth(torch.load(critic_src, map_location="cpu"), critic.state_dict(), source_meta, meta)
    meta["widened_from"] = {
        "tool": "tools/widen_checkpoint.py", "version": WIDEN_VERSION, "added": "unit_status+polybots_extra" if extra else "unit_status",
        "path": source, "sha256": sha256_of(source),
        "privileged_critic_sha256": sha256_of(critic_src) if critic is not None else None,
        **{f"source_{k}": source_meta.get(k) for k in ("phase1_environment_version", "observation_dim",
                                                       "legal_action_feature_dim", "legal_action_feature_version")},
        "tensors_copied": counts["same"], "tensors_grown": counts["grown"],
        "grown": sorted(set(report["remapped"]) | set(report["extended"])),
    }
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, output)
    with open(output + ".action_interface.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, sort_keys=True, default=str)
    if critic is not None:
        torch.save(critic.state_dict(), privileged_critic_path(output))
    return meta


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("source", help="X.cleanrl_model (its .action_interface.json beside it)")
    p.add_argument("--unit-status", action="store_true", required=True,
                   help="add POLYVISION_UNIT_STATUS=1's planes and attack-outcome features (the only target today)")
    p.add_argument("--extra", action="store_true", help="also the extra polybots inputs (POLYVISION_POLYBOTS_EXTRA=1)")
    p.add_argument("--output", required=True, help="the widened X.cleanrl_model to write")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    meta = widen(args.source, args.output, overwrite=args.overwrite, extra=args.extra)
    w = meta["widened_from"]
    print(f"[WIDEN] {w['path']} (sha256 {w['sha256'][:12]}...) -> {Path(args.output).resolve()}")
    print(f"[WIDEN] {w['source_phase1_environment_version']} -> {meta['phase1_environment_version']}")
    print(f"[WIDEN] observation {w['source_observation_dim']} -> {meta['observation_dim']}, legal-action features "
          f"{w['source_legal_action_feature_dim']} -> {meta['legal_action_feature_dim']}; "
          f"{w['tensors_copied']} tensors copied, {w['tensors_grown']} grown with zero weights: {w['grown']}")
    print(f"[WIDEN] privileged critic: {'grown' if w['privileged_critic_sha256'] else 'none beside the source'}")
    return meta


if __name__ == "__main__":
    main()
