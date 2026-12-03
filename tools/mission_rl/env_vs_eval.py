"""Does the training env (polybots_env.PolybotsCombatEnv, training settings) play B0 game-for-game like the evaluator?"""
import json, os, sys
sys.path.insert(0, os.getcwd())
from pol_env.Tribes.py import polybots_env as pe
b0, base = sys.argv[1], sys.argv[2]
ref = {(r["seed"], r["seat"]): r for r in map(json.loads, open(base + "/episodes.jsonl"))}
env = pe.PolybotsCombatEnv()
snap = pe.load_snapshot(b0, env.encoder)
snap.deterministic = True
same = n = 0
rows = []
for seed in range(1, int(sys.argv[3]) + 1):
    for seat in (1, 2):
        obs, info = env.reset(options={"map_seed": seed, "learner_seat": seat, "map": 1, "learner_tribe": pe.TRIBE_OUMAJI})
        done = False
        while not done:
            a = snap.act(obs, info["legal_global_ids_padded"], info["legal_action_valid_mask"], info["legal_action_features_padded"])
            obs, r, term, trunc, info = env.step(a)
            done = term or trunc
        out = info.get("combat_outcome")
        e = ref[(seed, seat)]["outcome"]
        n += 1; same += int(out == e)
        rows.append((seed, seat, out, e))
print("ENV_VS_EVAL", f"{same}/{n} outcomes equal", [r for r in rows if r[2] != r[3]][:12])
