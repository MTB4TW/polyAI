"""Golden digests that lock every existing network_arch and two shipped checkpoints bitwise (CHANGELOG 150).

    python tools/arch_golden.py --write tools/tests/data/arch_golden.json   # record (done once, on the base commit)
    python tools/arch_golden.py --check tools/tests/data/arch_golden.json   # compare (tools/tests/test_transformer_agent.py)

Records sha256 digests of
  - the seeded (seed 7) fresh state_dict of mlp, spatial_resnet, spatial_resnet_local, spatial_resnet_composed and
    spatial_resnet_composed_wide, built under the coach-v1 interface environment and under the default environment;
  - the logits, values and log-probs of the allfeat 1M and coach-v1 s11 1.5M checkpoints on 8 seeded synthetic
    inputs (CPU, float32, one torch thread).
Checkpoints that are absent on this machine are skipped (their entries stay in the file but are not checked); --check
prints each skipped entry, and --require-checkpoints turns a skip into a failure.
Each environment runs in its own subprocess, because the observation layout is read from the environment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

COACH_INTERFACE_ENV = {
    "POLYVISION_COMBAT_MODE": "1", "POLYVISION_ENGINE": "polybots", "POLYVISION_RULES": "polytopia_2_15",
    "POLYVISION_UNIT_STATUS": "1", "POLYVISION_POLYBOTS_EXTRA": "1",
    "POLYVISION_COMBAT_EXTRA_ACTIONS": "BUILD_ROAD,DISBAND,BURN_FOREST,DESTROY,MAKE_VETERAN,HEAL_OTHERS,CONVERT",
}
INTERFACE_VARS = tuple(COACH_INTERFACE_ENV) + ("POLYVISION_PHASE", "POLYVISION_FOG_MEMORY", "POLYVISION_PRIVILEGED_OBS")
ARCHS = ("mlp", "spatial_resnet", "spatial_resnet_local", "spatial_resnet_composed", "spatial_resnet_composed_wide")
CHECKPOINTS = {
    "allfeat_1m": [REPO / "runs/init/allfeat_1m/model_checkpoint_1000000.cleanrl_model",
                   Path.home() / "repos/polyAI-batched/runs/init/allfeat_1m/model_checkpoint_1000000.cleanrl_model"],
    "s11_1500k": [Path.home() / "repos/polyAI-coach/runs/modal/devin_coach_v1_modal_s11/"
                  "PolybotsCombat-v0__devin_coach_v1_modal_s11__11__1796389101/model_checkpoint_1500000.cleanrl_model"],
}


def _sha(t) -> str:
    import numpy as np
    a = np.ascontiguousarray(t.detach().cpu().numpy())
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def _state_sha(sd) -> str:
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode())
        h.update(_sha(sd[k]).encode())
    return h.hexdigest()


def _spaces(obs_dim, n):
    from types import SimpleNamespace

    import gymnasium as gym
    return SimpleNamespace(single_observation_space=gym.spaces.Box(-1e9, 1e9, (int(obs_dim),)),
                           single_action_space=gym.spaces.Discrete(int(n)))


def synthetic_inputs(obs_dim, n_actions, feat_dim, seed, batch=8, k=40):
    """Seeded synthetic (obs, ids, valid, feats, slot): coordinates in features[..., 43:47] stay in [0, 1]."""
    import torch
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(batch, obs_dim, generator=g)
    ids = torch.randint(0, n_actions, (batch, k), generator=g)
    valid = torch.rand(batch, k, generator=g) < 0.8
    valid[:, 0] = True
    feats = torch.rand(batch, k, feat_dim, generator=g)
    slot = torch.zeros(batch, dtype=torch.long)
    return x, ids, valid, feats, slot


def _env_section(env_name):
    """Digests under the current process environment (called in a subprocess)."""
    import torch
    torch.set_num_threads(1)
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from pol_env.Tribes.py.environment_contract import observation_layout
    from py_rl.cleanrl.cleanrl.agent_factory import make_agent

    layout = observation_layout(11, 11)
    coach = env_name == "coach"
    n, fdim, kmax = (108821, 161, 512) if coach else (63913, 47, 256)
    out = {"observation_dim": layout.expected_obs_dim, "archs": {}, "checkpoints": {}}
    for arch in ARCHS:
        try:
            torch.manual_seed(7)
            agent = make_agent(_spaces(layout.expected_obs_dim, n), network_arch=arch, actor_mode="legal_features",
                               max_legal_actions=kmax, legal_action_feature_dim=fdim)
            out["archs"][arch] = {"state_sha256": _state_sha(agent.state_dict()),
                                  "params": int(sum(p.numel() for p in agent.parameters()))}
        except Exception as e:  # noqa: BLE001 - an arch that cannot be built here is recorded as such
            out["archs"][arch] = {"error": f"{type(e).__name__}: {e}"[:200]}
    if coach:
        for name, cands in CHECKPOINTS.items():
            path = next((p for p in cands if p.is_file()), None)
            if path is None:
                continue
            meta = json.load(open(str(path) + ".action_interface.json"))
            agent = make_agent(_spaces(meta["observation_dim"], meta["action_space_n"]),
                               network_arch=meta.get("network_arch", "mlp"), actor_mode=meta["actor_mode"],
                               max_legal_actions=int(meta["max_legal_actions"]),
                               legal_action_feature_dim=int(meta["legal_action_feature_dim"]),
                               observation_normalization=meta.get("observation_normalization"))
            agent.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            agent.eval()
            entry = {"weights_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "inputs": []}
            for seed in range(8):
                x, ids, valid, feats, slot = synthetic_inputs(int(meta["observation_dim"]), int(meta["action_space_n"]),
                                                              int(meta["legal_action_feature_dim"]), 1000 + seed)
                with torch.no_grad():
                    gid, s, lp, ent, v, dist = agent.get_action_and_value(
                        x, legal_global_ids=ids, legal_action_valid_mask=valid, legal_action_features=feats,
                        selected_slot=slot, return_distribution=True)
                entry["inputs"].append({"logits": _sha(dist.logits), "value": _sha(v), "logprob": _sha(lp),
                                        "value_0": float(v[0, 0]), "logprob_0": float(lp[0])})
            out["checkpoints"][name] = entry
    return out


def compute():
    res = {}
    for env_name in ("coach", "default"):
        env = {k: v for k, v in os.environ.items() if k not in INTERFACE_VARS}
        if env_name == "coach":
            env.update(COACH_INTERFACE_ENV)
        p = subprocess.run([sys.executable, __file__, "--section", env_name], env=env, cwd=str(REPO),
                           capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(p.stdout[-2000:] + p.stderr[-3000:])
        res[env_name] = json.loads(p.stdout.strip().splitlines()[-1])
    return res


def compare(golden, current, require_checkpoints=False):
    """(mismatches, skipped): mismatch descriptions, and the golden checkpoint entries absent from `current`
    (checkpoint files missing on this machine). With require_checkpoints, an absent entry is a mismatch too."""
    bad, skipped = [], []
    for env_name, g in golden.items():
        c = current.get(env_name, {})
        for arch, ga in g["archs"].items():
            if c.get("archs", {}).get(arch) != ga:
                bad.append(f"{env_name}/{arch}: {ga} != {c.get('archs', {}).get(arch)}")
        for name, gc in g.get("checkpoints", {}).items():
            cc = c.get("checkpoints", {}).get(name)
            if cc is None:
                (bad if require_checkpoints else skipped).append(f"{env_name}/{name}: checkpoint absent here")
            elif cc != gc:
                bad.append(f"{env_name}/{name}: checkpoint outputs differ")
    return bad, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write")
    ap.add_argument("--check")
    ap.add_argument("--section", choices=("coach", "default"))
    ap.add_argument("--require-checkpoints", action="store_true",
                    help="fail instead of skipping golden checkpoint entries whose files are absent here")
    a = ap.parse_args()
    if a.section:
        print(json.dumps(_env_section(a.section)))
        return 0
    cur = compute()
    if a.write:
        Path(a.write).parent.mkdir(parents=True, exist_ok=True)
        Path(a.write).write_text(json.dumps(cur, indent=1, sort_keys=True) + "\n")
        print(f"wrote {a.write}")
    if a.check:
        golden = json.loads(Path(a.check).read_text())
        bad, skipped = compare(golden, cur, a.require_checkpoints)
        for line in skipped:
            print(f"SKIPPED (not checked) {line}")
        n_ck = sum(len(g.get("checkpoints", {})) for g in golden.values())
        print("\n".join(bad) if bad else f"golden OK ({n_ck - len(skipped)} of {n_ck} checkpoint entries checked)")
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
