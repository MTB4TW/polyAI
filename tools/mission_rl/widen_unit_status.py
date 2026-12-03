"""Widen a combat checkpoint without unit status into one with it (B0 -> B0-US), new weights at zero.

    .venv/bin/python tools/mission_rl/widen_unit_status.py --src runs/init/b0_oumaji_s1.cleanrl_model \
        --out runs/init/b0us.cleanrl_model

The target interface is the source's plus POLYVISION_UNIT_STATUS=1 (environment version +unit_status_v1: five
observation planes after the existing ones, four attack-outcome legal-action features after the existing ones,
feature version +attack_outcome_v1). Weights are copied with `init_from.apply_init_from(reset="none")`: the ResNet
stem's new input channels and the feature encoder's new input columns start at zero, so the widened network computes
what the source computed. The privileged critic file is copied as is (its loader grows the stem the same way).

Self-check before saving: on random observations and legal-action features, the widened network's logits equal the
source's on the same inputs with the new planes and columns removed (max abs difference printed; must be < 1e-5).
`ppo.py --init-from` pins the run to the init checkpoint's interface, which is why this file exists: start PPO
from the widened checkpoint instead of the source.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def unit_status_version(version: str) -> str:
    """The version the wrapper reports with POLYVISION_UNIT_STATUS=1 (register_env.py: the unit-status suffix comes
    right after the fog-memory one, before extra actions, rules-off and rules; polybots_env puts its engine marker
    before rules-off / rules), i.e. the suffix goes before the first of those parts."""
    from pol_env.Tribes.py.environment_contract import (
        COMBAT_EXTRA_ACTIONS_PREFIX, COMBAT_RULES_OFF_PREFIX, UNIT_STATUS_VERSION_SUFFIX)

    parts = ["+rules_", COMBAT_RULES_OFF_PREFIX, "+polybots_", "+kevinz", COMBAT_EXTRA_ACTIONS_PREFIX]
    cut = [i for i in (version.find(p) for p in parts) if i >= 0]
    i = min(cut) if cut else len(version)
    return version[:i] + UNIT_STATUS_VERSION_SUFFIX + version[i:]


def target_meta_for(src_meta: dict) -> dict:
    from pol_env.Tribes.py.environment_contract import (
        UNIT_STATUS_ACTION_FEATURES, UNIT_STATUS_FEATURE_VERSION_SUFFIX, observation_layout, unit_status_of_version,
    )
    from py_rl.cleanrl.cleanrl.init_from import rules_of_version

    version = str(src_meta["phase1_environment_version"])
    if unit_status_of_version(version):
        raise SystemExit(f"the source already has unit status ({version})")
    meta = {k: v for k, v in src_meta.items() if k not in ("resumed_from", "init_from")}
    meta["phase1_environment_version"] = unit_status_version(version)
    meta["legal_action_feature_dim"] = int(src_meta["legal_action_feature_dim"]) + len(UNIT_STATUS_ACTION_FEATURES)
    meta["legal_action_feature_version"] = str(src_meta["legal_action_feature_version"]) + UNIT_STATUS_FEATURE_VERSION_SUFFIX
    w, h = int(src_meta.get("map_width", 11)), int(src_meta.get("map_height", 11))
    layout = observation_layout(w, h, rules_of_version(version), False, True)
    meta["observation_dim"] = str(layout.expected_obs_dim)
    return meta


def build(meta: dict, unit_status: bool):
    import gymnasium as gym

    from py_rl.cleanrl.cleanrl.agent_factory import make_agent
    from py_rl.cleanrl.cleanrl.init_from import rules_of_version
    from py_rl.cleanrl.cleanrl.obs_normalization import observation_normalization_from_metadata

    os.environ["POLYVISION_RULES"] = rules_of_version(str(meta["phase1_environment_version"]))
    os.environ["POLYVISION_UNIT_STATUS"] = "1" if unit_status else "0"
    adapter = SimpleNamespace(
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (int(meta["observation_dim"]),), np.float32),
        single_action_space=gym.spaces.Discrete(int(meta["action_space_n"])))
    return make_agent(adapter, network_arch=meta.get("network_arch", "mlp"), actor_mode=meta["actor_mode"],
                      max_legal_actions=int(meta["max_legal_actions"]),
                      legal_action_feature_dim=int(meta["legal_action_feature_dim"]),
                      observation_normalization=observation_normalization_from_metadata(meta))


def logits(agent, obs, ids, valid, feats):
    import torch

    with torch.inference_mode():
        dist = agent.get_action_distribution(torch.as_tensor(obs), legal_global_ids=torch.as_tensor(ids),
                                             legal_action_valid_mask=torch.as_tensor(valid),
                                             legal_action_features=torch.as_tensor(feats))
    return dist.logits.numpy()


def self_check(src_agent, tgt_agent, src_meta, tgt_meta, n: int = 16, seed: int = 0) -> float:
    """Max |logit difference| on random inputs: the target sees extra planes/columns, the source the rest."""
    from pol_env.Tribes.py.environment_contract import observation_layout
    from py_rl.cleanrl.cleanrl.init_from import observation_index_map, rules_of_version

    rules = rules_of_version(str(src_meta["phase1_environment_version"]))
    src_l, tgt_l = observation_layout(11, 11, rules, False, False), observation_layout(11, 11, rules, False, True)
    index_map = observation_index_map(src_l, tgt_l)
    rng = np.random.default_rng(seed)
    big = rng.random((n, tgt_l.expected_obs_dim), dtype=np.float32)
    small = np.ascontiguousarray(big[:, index_map])
    L = int(src_meta["max_legal_actions"])
    fs, ft = int(src_meta["legal_action_feature_dim"]), int(tgt_meta["legal_action_feature_dim"])
    ids = rng.integers(0, int(src_meta["action_space_n"]), size=(n, L)).astype(np.int64)
    valid = rng.random((n, L)) < 0.3
    valid[:, 0] = True
    feats_t = rng.random((n, L, ft), dtype=np.float32)
    a = logits(src_agent, small, ids, valid, np.ascontiguousarray(feats_t[:, :, :fs]))
    b = logits(tgt_agent, big, ids, valid, feats_t)
    return float(np.max(np.abs(a[valid] - b[valid])))


def main(argv=None):
    import torch

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    os.environ.setdefault("POLYVISION_COMBAT_MODE", "1")
    os.environ.setdefault("POLYVISION_PHASE", "2")
    os.environ["POLYVISION_FOG_MEMORY"] = "0"

    from py_rl.cleanrl.cleanrl.init_from import apply_init_from, load_checkpoint

    _, src_meta = load_checkpoint(args.src)
    tgt_meta = target_meta_for(src_meta)
    src_agent = build(src_meta, False)
    src_agent.load_state_dict(torch.load(args.src, map_location="cpu"))
    tgt_agent = build(tgt_meta, True)
    report = apply_init_from(tgt_agent, args.src, target_meta=tgt_meta,
                             network_arch=str(src_meta.get("network_arch", "mlp")), reset="none")
    problems = {k: report[k] for k in ("reset", "kept_fresh", "unused_source_keys") if report[k]}
    print(f"[WIDEN] copied={report['copied']} remapped={report['remapped']} extended={report['extended']}")
    if problems:
        raise SystemExit(f"[WIDEN] not a clean widening: {problems}")
    src_agent.eval()
    tgt_agent.eval()
    diff = self_check(src_agent, tgt_agent, src_meta, tgt_meta)
    print(f"[WIDEN] self-check: max |logit difference| = {diff:.3g}")
    if not diff < 1e-5:
        raise SystemExit("[WIDEN] the widened network does not compute the source's logits")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tgt_agent.state_dict(), out)
    with open(args.src, "rb") as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()
    tgt_meta["widened_from"] = {"path": os.path.abspath(args.src), "sha256": sha, "added": "unit_status_v1",
                                "self_check_max_logit_diff": diff}
    Path(str(out) + ".action_interface.json").write_text(json.dumps(tgt_meta, indent=2, sort_keys=True))
    critic = Path(args.src + ".privileged_critic.pt")
    if critic.exists():
        shutil.copyfile(critic, str(out) + ".privileged_critic.pt")
    print(f"[WIDEN] wrote {out} (+ sidecar{', privileged critic' if critic.exists() else ''})")


if __name__ == "__main__":
    main()
