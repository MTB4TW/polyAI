"""Evaluator loss analysis (diagnostic): run tools/search_champion_candidates.py from a frozen checkout unchanged,
with two read-only hooks:
  1. play_game is the evaluator branch's version with trace=True (identical otherwise), so each row gets per-turn
     state ("trace") and spending ("spend");
  2. every candidate set the search scores is logged (score, fork k, move kinds) to PLANLOG, one JSON line per plan.

    cd <frozen checkout> && PLANLOG=plans.jsonl EVAL_BRANCH=<evaluator checkout> python traced_search.py <flags>
"""
import builtins
import functools
import importlib.util
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, os.getcwd())
from tools import evaluate_polybots as ev  # noqa: E402  (frozen checkout)
from tools import search_polybots as sp  # noqa: E402
from tools import search_champion_candidates as scc  # noqa: E402

spec = importlib.util.spec_from_file_location("ev_eval", Path(os.environ["EVAL_BRANCH"]) / "tools/evaluate_polybots.py")
ev_eval = importlib.util.module_from_spec(spec)
sys.modules["ev_eval"] = ev_eval
spec.loader.exec_module(ev_eval)
# `tools` is a namespace package: keep only the frozen checkout on the path, or its other modules (world_sampler)
# would be taken from the evaluator branch.
_eval_root = str(Path(os.environ["EVAL_BRANCH"]).resolve())
sys.path[:] = [p for p in sys.path if str(Path(p).resolve()) != _eval_root]
sys.path.insert(0, os.getcwd())
for name in [m for m in sys.modules if m.startswith("tools.") and m != "tools.evaluate_polybots"]:
    f = getattr(sys.modules[name], "__file__", "") or ""
    if f.startswith(_eval_root):
        del sys.modules[name]
ev.play_game = functools.partial(ev_eval.play_game, trace=True)

LOG = open(os.environ["PLANLOG"], "a")
STATE = {"turn": None}
KINDS = ("Train", "Capture", "Attack", "Research", "Build", "Move", "Upgrade", "CityReward")


def kinds(c):
    k = Counter(c[3])
    return {x: k.get(x, 0) for x in KINDS}


def logging_max(*a, **kw):
    out = builtins.max(*a, **kw)
    cands = a[0] if len(a) == 1 else None
    if isinstance(cands, list) and cands and isinstance(cands[0], tuple) and len(cands[0]) == 6:
        rows = sorted(cands, key=lambda c: -c[0])
        k0 = next((c for c in cands if c[1] == 0), None)
        LOG.write(json.dumps({
            "turn": STATE["turn"], "n": len(cands), "chosen_k": out[1], "chosen_score": out[0],
            "chosen_worlds": list(out[5]), "chosen_kinds": kinds(out), "chosen_len": len(out[2]),
            "k0_score": k0[0] if k0 else None, "k0_kinds": kinds(k0) if k0 else None,
            "scores": [round(c[0], 2) for c in rows],
            "kinds_by_rank": [kinds(c) for c in rows],
        }) + "\n")
        LOG.flush()
    return out


sp.max = logging_max  # module global shadows the builtin inside search_polybots only
_orig = sp.TurnSearchSeat._plan_worlds


def _plan_worlds(self, view):
    STATE["turn"] = int(view.turns_ended[view.mover()])
    return _orig(self, view)


sp.TurnSearchSeat._plan_worlds = _plan_worlds

if __name__ == "__main__":
    scc.main()
