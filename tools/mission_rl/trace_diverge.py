"""First learner decision where the training env and the evaluator differ (obs hash, legal ids, chosen action)."""
import hashlib, json, os, sys
import numpy as np
sys.path.insert(0, os.getcwd())
from pol_env.Tribes.py import polybots_env as pe
from pol_env.Tribes.py import combat_selfplay as cs
mode, b0, seed, seat = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
log = []
orig = cs.SnapshotOpponent.act
def act(self, vec, ids, valid, feats):
    g = orig(self, vec, ids, valid, feats)
    v = np.asarray(valid, bool); i = np.asarray(ids)[v]; f = np.asarray(feats, np.float32)[v]
    log.append({"obs": hashlib.md5(np.asarray(vec, np.float32).tobytes()).hexdigest()[:10],
                "ids": hashlib.md5(np.sort(i).tobytes()).hexdigest()[:10], "nlegal": int(v.sum()),
                "feats": hashlib.md5(f[np.argsort(i)].tobytes()).hexdigest()[:10], "act": int(g),
                "vec": np.asarray(vec, np.float32).tolist()})
    return g
cs.SnapshotOpponent.act = act
if mode == "env":
    env = pe.PolybotsCombatEnv()
    snap = pe.load_snapshot(b0, env.encoder); snap.deterministic = True
    obs, info = env.reset(options={"map_seed": seed, "learner_seat": seat, "map": 1, "learner_tribe": pe.TRIBE_OUMAJI})
    done = False
    while not done:
        a = snap.act(obs, info["legal_global_ids_padded"], info["legal_action_valid_mask"], info["legal_action_features_padded"])
        obs, r, term, trunc, info = env.step(a); done = term or trunc
else:
    import tools.evaluate_polybots as ev
    for k in [k for k in os.environ if k.startswith("POLYVISION_")]:
        pass
    ev.main(["--model-path", b0, "--opponents", "rush", "--learner-tribe", "oumaji", "--seeds", str(seed), "--seats", str(seat),
             "--eval-id", f"trace_{seed}_{seat}", "--output-root", "/tmp/trace_evals"])
    # keep only the last game's decisions: the evaluator plays seeds 1..seed; split on the first decision of each game
json.dump(log, open(f"/tmp/trace_{mode}.json", "w"))
print(mode, len(log))
