#!/usr/bin/env python
"""Diagnostic (data seeds 30300+): how much policy mass B0 grown by --init-from puts on each action type at step 0 in
a run with the extra polybots inputs, wrapper rules off and extra action families (CHANGELOG 117). Not an evaluation.

    POLYVISION_COMBAT_EXTRA_ACTIONS=MAKE_VETERAN,BUILD_ROAD,... python tools/diag_step0_extra_actions.py --decisions 300
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from pol_env.Tribes.py import polybots_env as pe  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default=str(REPO_ROOT / "runs/init/b0/model_checkpoint_6832896.cleanrl_model"))
    p.add_argument("--decisions", type=int, default=300)
    p.add_argument("--seed-start", type=int, default=30300)
    args = p.parse_args(argv)
    import gymnasium as gym
    import torch

    from pol_env.Tribes.py.environment_contract import read_checkpoint_metadata
    from py_rl.cleanrl.cleanrl.agent_factory import make_agent
    from py_rl.cleanrl.cleanrl.init_from import apply_init_from

    os.environ.update({"POLYVISION_ENGINE": "polybots", "POLYVISION_PHASE": "2", "POLYVISION_COMBAT_MODE": "1",
                       "POLYVISION_POLYBOTS_OPPONENT": "rush", "POLYVISION_POLYBOTS_LEARNER_TRIBES": "10",
                       "POLYVISION_POLYBOTS_SWAP_PROB": "0.5", "POLYVISION_MAX_TURNS": "20"})
    meta = read_checkpoint_metadata(args.model_path)
    pe.use_checkpoint_interface(meta, source="--init-from checkpoint",
                                growable=("POLYVISION_UNIT_STATUS", "POLYVISION_POLYBOTS_EXTRA",
                                          "POLYVISION_COMBAT_RULES_OFF", "POLYVISION_COMBAT_EXTRA_ACTIONS"))
    encoder = pe.WrapperEncoder(pe.start_tribes_wrapper(rules="polytopia_2_15", max_turns=20, max_legal_actions=512))
    env = pe.PolybotsCombatEnv(encoder=encoder)
    w = encoder.wrapper
    adapter = type("A", (), {"single_observation_space": w.observation_space, "single_action_space": w.action_space})
    agent = make_agent(adapter, network_arch=meta["network_arch"], actor_mode="legal_features", max_legal_actions=512,
                       legal_action_feature_dim=int(w.ACTION_FEATURE_DIM))
    tmeta = encoder.metadata(actor_mode="legal_features", max_legal_actions=512)
    report = apply_init_from(agent, args.model_path, target_meta=tmeta, network_arch=meta["network_arch"], reset="none")
    print("[DIAG] init_from:", {k: (len(v) if isinstance(v, (list, dict)) else v) for k, v in report.items()
                                if k in ("copied", "extended", "remapped", "kept_fresh", "unused_source_keys", "reset")})
    print("[DIAG] kept_fresh:", report.get("kept_fresh"))
    agent.eval()
    mass = collections.Counter()
    legal_count = collections.Counter()
    chosen = collections.Counter()
    n = 0
    seed = args.seed_start
    rng = np.random.default_rng(0)
    while n < args.decisions:
        obs, info = env.reset(seed=seed, options={"map_seed": seed})
        seed += 1
        done = False
        while not done and n < args.decisions:
            ids = np.asarray(info["legal_global_ids_padded"])
            valid = np.asarray(info["legal_action_valid_mask"], bool)
            feats = np.asarray(info["legal_action_features_padded"], np.float32).reshape(len(ids), -1)
            with torch.no_grad():
                d = agent.get_action_distribution(torch.as_tensor(obs).reshape(1, -1),
                                                  legal_global_ids=torch.as_tensor(ids).reshape(1, -1),
                                                  legal_action_valid_mask=torch.as_tensor(valid).reshape(1, -1),
                                                  legal_action_features=torch.as_tensor(feats).unsqueeze(0))
            probs = d.probs[0].numpy()
            types = {}
            for slot in np.flatnonzero(valid):
                raw = env._enc.id_to_raw[int(ids[slot])]
                t = env._tr.legal[raw]["type"]
                mass[t] += float(probs[slot])
                legal_count[t] += 1
                types[slot] = t
            k = int(rng.choice(len(probs), p=probs / probs.sum()))
            chosen[types.get(k, "?")] += 1
            obs, r, term, trunc, info = env.step(int(ids[k]))
            done = term or trunc
            n += 1
    out = {"decisions": n, "mean_mass_by_type": {t: round(m / n, 4) for t, m in mass.most_common()},
           "legal_per_decision": {t: round(c / n, 2) for t, c in legal_count.most_common()},
           "sampled_by_type": dict(chosen.most_common()), "label": "diagnostic, data seeds 30300+, vs rush"}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
