"""Pipeline check: a trainer-saved checkpoint vs B0. Weights, sidecar, and logits on positions from real games."""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.getcwd())
a_path, b_path = sys.argv[1], sys.argv[2]
sa, sb = torch.load(a_path, map_location="cpu", weights_only=True), torch.load(b_path, map_location="cpu", weights_only=True)
print("keys only in A:", sorted(set(sa) - set(sb))[:10], "only in B:", sorted(set(sb) - set(sa))[:10])
diffs = {k: float((sa[k].float() - sb[k].float()).abs().max()) for k in sa if k in sb and sa[k].shape == sb[k].shape}
bad = {k: v for k, v in diffs.items() if v > 0}
print(f"tensors {len(diffs)}, differing {len(bad)}; largest:", sorted(bad.items(), key=lambda kv: -kv[1])[:8])
ja = json.load(open(a_path + ".action_interface.json")); jb = json.load(open(b_path + ".action_interface.json"))
print("sidecar keys differing:", {k: (ja.get(k), jb.get(k)) for k in set(ja) | set(jb) if ja.get(k) != jb.get(k)})
# logits on positions: B0 plays champion:sample; the other checkpoint scores the same inputs
import tools.evaluate_polybots as ev
from pol_env.Tribes.py import combat_selfplay as cs
other = {}
stats = {"n": 0, "maxdiff": 0.0, "argmax_disagree": 0}
orig = cs.SnapshotOpponent.act
def act(self, vec, ids, valid, feats):
    if self.path.endswith(os.path.basename(b_path)) and "snap" in other:
        o = other["snap"]
        kw = dict(legal_global_ids=torch.as_tensor(ids, dtype=torch.long).reshape(1, -1),
                  legal_action_valid_mask=torch.as_tensor(valid, dtype=torch.bool).reshape(1, -1),
                  legal_action_features=torch.as_tensor(feats, dtype=torch.float32).unsqueeze(0))
        x = torch.as_tensor(vec, dtype=torch.float32).reshape(1, -1)
        with torch.inference_mode():
            la = self.agent.get_action_distribution(x, **kw).logits[0]
            lb = o.agent.get_action_distribution(x, **kw).logits[0]
        m = torch.as_tensor(valid, dtype=torch.bool)
        stats["n"] += 1
        stats["maxdiff"] = max(stats["maxdiff"], float((la[m] - lb[m]).abs().max()))
        stats["argmax_disagree"] += int(int(torch.argmax(la)) != int(torch.argmax(lb)))
    return orig(self, vec, ids, valid, feats)
cs.SnapshotOpponent.act = act
orig_load = ev.pe.load_snapshot
def load(path, encoder):
    s = orig_load(path, encoder)
    if "snap" not in other:
        other["snap"] = orig_load(a_path, encoder)
    return s
ev.pe.load_snapshot = load
ev.main(["--model-path", b_path, "--opponents", "champion_polybots:sample", "--learner-tribe", "oumaji", "--seeds", "6",
         "--eval-id", "pipecheck_logits", "--output-root", "/tmp/pipecheck_evals"])
print("LOGITS", stats)
