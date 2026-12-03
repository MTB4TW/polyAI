"""Unit status on the polybots path, on the real engine: are the planes filled, and do the attack-outcome features
predict what the attack does? (polybots diagnostic; needs engine_fast and the Tribes wrapper.)

    .venv/bin/python tools/mission_rl/unit_status_probe.py --model-path runs/init/b0us.cleanrl_model --steps 3000

Plays one PolybotsCombatEnv (POLYVISION_UNIT_STATUS=1 from the checkpoint's interface) against rush, taking a random
legal attack whenever one is offered (else the checkpoint's sampled move), and checks:
- the five planes against the translated unit dicts (HP / maxHP, HP / 40, veteran, own units' move / attack flags);
- every attack taken: predicted damage and retaliation vs the HP changes in the next observation (same turn), and the
  kill / attacker-dies flags vs whether the target / attacker is still there.
Prints counts and mismatches; exit code 1 if any plane cell or attack outcome disagrees.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def units_at(obs: dict) -> dict:
    return {(int(u["x"]), int(u["y"])): u for u in (obs.get("unit") or obs.get("units") or {}).values()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=30001)
    args = ap.parse_args(argv)
    from tools.profile_polybots import TRAINING_ENV, load_policy

    for k, v in TRAINING_ENV.items():
        os.environ.setdefault(k, v)
    os.chdir(ROOT)
    import torch

    torch.set_num_threads(1)
    from pol_env.Tribes.py import polybots_env as pe
    from pol_env.Tribes.py.environment_contract import (
        UNIT_STATUS_CHANNELS, UNIT_STATUS_DAMAGE_SCALE, UNIT_STATUS_HP_SCALE, observation_layout,
        read_checkpoint_metadata,
    )

    meta = read_checkpoint_metadata(args.model_path)
    pe.use_checkpoint_interface(meta)
    env = pe.PolybotsCombatEnv()
    policy = load_policy(env, args.model_path, meta)
    lay = observation_layout(11, 11, "polytopia_2_15", False, True)
    n = 121
    base = int(meta["legal_action_feature_dim"]) - 4
    rng = np.random.default_rng(args.seed)
    c = {k: 0 for k in ("steps", "unit_cells", "damaged", "veteran", "can_move", "can_attack", "plane_bad",
                        "attack_offers", "attack_feat_rows", "kill_offers", "attacks", "dmg_ok", "dmg_bad", "ret_ok",
                        "ret_bad", "kill_ok", "kill_bad", "dies_ok", "dies_bad", "unchecked")}
    bad_examples = []
    obs, info = env.reset(seed=args.seed)
    for _ in range(args.steps):
        c["steps"] += 1
        tr = env._tr
        planes = {name: np.asarray(obs[lay.unit_status_start + i * n: lay.unit_status_start + (i + 1) * n]).reshape(11, 11)
                  for i, name in enumerate(UNIT_STATUS_CHANNELS)}
        for (x, y), u in units_at(tr.obs).items():
            c["unit_cells"] += 1
            hp, mx = float(u["currentHP"]), float(u["maxHP"])
            ok = abs(planes["unit_hp_fraction"][x, y] - min(hp / mx, 1.0)) < 1e-6 and \
                abs(planes["unit_hp_absolute"][x, y] - hp / UNIT_STATUS_HP_SCALE) < 1e-6 and \
                planes["unit_veteran"][x, y] == (1.0 if u["isVeteran"] else 0.0)
            c["damaged"] += hp < mx
            c["veteran"] += bool(u["isVeteran"])
            if int(u["tribeId"]) == 0:
                c["can_move"] += planes["unit_can_move"][x, y] == 1.0
                c["can_attack"] += planes["unit_can_attack"][x, y] == 1.0
            if not ok:
                c["plane_bad"] += 1
                if len(bad_examples) < 5:
                    bad_examples.append(("plane", (x, y), u, {k: float(v[x, y]) for k, v in planes.items()}))
        ids = np.asarray(info["legal_global_ids_padded"])
        valid = np.asarray(info["legal_action_valid_mask"], dtype=bool)
        feats = np.asarray(info["legal_action_features_padded"])
        attacks = []
        for slot in np.flatnonzero(valid):
            raw = env._enc.id_to_raw.get(int(ids[slot]))
            if raw is not None and tr.legal[raw]["type"] == "ATTACK":
                attacks.append((int(ids[slot]), tr.legal[raw], feats[slot, base:base + 4]))
        c["attack_offers"] += len(attacks)
        c["attack_feat_rows"] += sum(1 for _, a, f in attacks if "attack_damage" in a and f[0] > 0)
        c["kill_offers"] += sum(1 for _, a, f in attacks if f[2] == 1.0)
        if attacks:
            gid, a, f = attacks[int(rng.integers(len(attacks)))]
            before = units_at(tr.obs)
        else:
            gid, a = policy(obs, info), None
        obs, _r, term, trunc, info = env.step(gid)
        if a is not None and "attack_damage" in a:
            c["attacks"] += 1
            src, dst = (a["src_x"], a["src_y"]), (a["dst_x"], a["dst_y"])
            after = units_at(env._tr.obs) if not (term or trunc) else None
            if after is None or env._tr.obs is tr.obs:
                c["unchecked"] += 1
            else:
                tgt0, att0 = before[dst], before[src]
                tgt1 = after.get(dst)
                kills = bool(a["attack_kills"])
                killed = tgt1 is None or int(tgt1["tribeId"]) == 0
                c["kill_ok" if kills == killed else "kill_bad"] += 1
                if not kills and tgt1 is not None and int(tgt1["tribeId"]) != 0:
                    dealt = int(tgt0["currentHP"]) - int(tgt1["currentHP"])
                    c["dmg_ok" if dealt == int(a["attack_damage"]) else "dmg_bad"] += 1
                    att1 = after.get(src)
                    dies = att1 is None or int(att1["tribeId"]) != 0
                    c["dies_ok" if dies == bool(a["attack_attacker_dies"]) else "dies_bad"] += 1
                    if att1 is not None and not dies:
                        back = int(att0["currentHP"]) - int(att1["currentHP"])
                        c["ret_ok" if back == int(a["attack_retaliation"]) else "ret_bad"] += 1
                    if dealt != int(a["attack_damage"]) and len(bad_examples) < 10:
                        bad_examples.append(("attack", a, tgt0, tgt1, list(map(float, f))))
                assert abs(f[0] * UNIT_STATUS_DAMAGE_SCALE - a["attack_damage"]) < 1e-4
        if term or trunc:
            obs, info = env.reset()
    print(" ".join(f"{k}={v}" for k, v in c.items()))
    for e in bad_examples:
        print("BAD", e)
    fails = c["plane_bad"] + c["dmg_bad"] + c["ret_bad"] + c["kill_bad"] + c["dies_bad"]
    print("PROBE", "OK" if fails == 0 and c["attacks"] > 0 and c["damaged"] > 0 else "FAIL")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
