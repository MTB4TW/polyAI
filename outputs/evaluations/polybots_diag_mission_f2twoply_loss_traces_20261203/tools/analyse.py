"""Loss analysis of traced f2+two-ply games vs the argmax champion (polybots diagnostic, not canonical).

    python analyse.py OUTDIR   (OUTDIR holds loss_s<seed>_seat<seat>/episodes.jsonl and plans_s<seed>_seat<seat>.jsonl)
"""
import glob
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

F = ["turn", "own_cities", "enemy_cities", "kills_ours", "kills_theirs", "explored", "own_units", "enemy_units",
     "own_score", "enemy_score"]
SP = ["turn", "stars_start", "stars_unspent", "train", "research", "build", "capture", "city_reward", "upgrade",
      "move", "attack"]
KINDS = ("Train", "Capture", "Attack", "Research", "Build")


def first(xs, cond):
    for x in xs:
        if cond(x):
            return x["turn"]
    return None


def game(d):
    ep = [json.loads(l) for l in open(glob.glob(d + "/episodes.jsonl")[0]) if l.strip()][0]
    base = os.path.basename(d)
    plans = [json.loads(l) for l in open(os.path.join(os.path.dirname(d), base.replace("loss_", "plans_") + ".jsonl"))]
    tr = [dict(zip(F, t)) for t in ep["trace"]]
    sp = [dict(zip(SP, t)) for t in ep["spend"]]
    g = {"seed": ep["seed"], "seat": ep["seat"], "outcome": ep["outcome"], "turns": ep["learner_turns"]}
    g["gap2"] = first(tr, lambda t: t["enemy_units"] - t["own_units"] >= 2)
    g["gap4"] = first(tr, lambda t: t["enemy_units"] - t["own_units"] >= 4)
    peak = 0
    g["first_city_lost"] = None
    for t in tr:
        if t["own_cities"] < peak and g["first_city_lost"] is None:
            g["first_city_lost"] = t["turn"]
        peak = max(peak, t["own_cities"])
    g["peak_cities"] = peak
    g["behind_cities"] = first(tr, lambda t: t["enemy_cities"] > t["own_cities"])
    g["kill_ratio"] = ep["kills_ours"] / max(1, ep["kills_theirs"])
    g["trains_t0_5"] = sum(s["train"] for s in sp if s["turn"] <= 5)
    g["research_total"] = sum(s["research"] for s in sp)
    g["captures"] = sum(s["capture"] for s in sp)
    g["unspent_t6plus"] = float(np.mean([s["stars_unspent"] for s in sp if s["turn"] >= 6])) if any(
        s["turn"] >= 6 for s in sp) else None
    g["units_t6"] = next((t["own_units"] - t["enemy_units"] for t in tr if t["turn"] == 6), None)
    # per plan: what the search had and what it chose
    by_turn = defaultdict(list)
    for p in plans:
        by_turn[p["turn"]].append(p)
    g["plans"] = len(plans)
    g["chose_k0"] = sum(p["chosen_k"] == 0 for p in plans)
    g["mean_unique"] = float(np.mean([p["n"] for p in plans]))
    g["single_candidate"] = sum(p["n"] == 1 for p in plans)
    miss = Counter()
    for p in plans:
        mx = {k: max(c[k] for c in p["kinds_by_rank"]) for k in KINDS}
        for k in KINDS:
            if mx[k] > p["chosen_kinds"][k]:
                miss[k] += 1  # some candidate did more of k than the chosen one
    g["proposed_more"] = dict(miss)
    g["never_research2"] = all(max(c["Research"] for c in p["kinds_by_rank"]) == 0 for p in plans if p["turn"] >= 2)
    g["plans_all_lose"] = sum(all(v <= -29.9 for v in p["chosen_worlds"]) for p in plans)
    g["first_all_lose"] = next((p["turn"] for p in plans if all(v <= -29.9 for v in p["chosen_worlds"])), None)
    g["spread_t0_6"] = float(np.mean([p["scores"][0] - p["scores"][-1] for p in plans if p["turn"] <= 6]))
    # capture missed: a candidate captured this turn but the chosen one did not
    g["capture_proposed_not_chosen"] = sorted({p["turn"] for p in plans
                                               if max(c["Capture"] for c in p["kinds_by_rank"]) > p["chosen_kinds"]["Capture"]})
    g["trace"] = tr
    return g


def main():
    out = sys.argv[1]
    gs = [game(d) for d in sorted(glob.glob(out + "/loss_s*")) if os.path.isdir(d) and glob.glob(d + "/episodes.jsonl")]
    keys = ["seed", "seat", "outcome", "turns", "gap2", "gap4", "behind_cities", "first_city_lost", "peak_cities",
            "units_t6", "trains_t0_5", "research_total", "captures", "kill_ratio", "unspent_t6plus", "plans",
            "chose_k0", "mean_unique", "single_candidate", "first_all_lose", "capture_proposed_not_chosen",
            "never_research2", "proposed_more"]
    print("| " + " | ".join(keys) + " |")
    print("|" + "---|" * len(keys))
    for g in gs:
        print("| " + " | ".join(str(round(g[k], 2)) if isinstance(g[k], float) else str(g[k]) for k in keys) + " |")
    n = len(gs)
    print(f"\n{n} games; outcomes {dict(Counter(g['outcome'] for g in gs))}")

    def m(k):
        v = [g[k] for g in gs if g[k] is not None]
        return f"{np.mean(v):.1f} (n={len(v)})" if v else "-"
    for k in ("gap2", "gap4", "behind_cities", "first_city_lost", "first_all_lose", "units_t6", "trains_t0_5",
              "research_total", "captures", "kill_ratio", "unspent_t6plus", "mean_unique"):
        print(f"- mean {k}: {m(k)}")
    print(f"- army gap >= 2 by t6: {sum(g['gap2'] is not None and g['gap2'] <= 6 for g in gs)}/{n}; "
          f"never more than 1 research: {sum(g['research_total'] <= 1 for g in gs)}/{n}; "
          f"no candidate researched after t1 at any plan: {sum(g['never_research2'] for g in gs)}/{n}")
    print(f"- plans where the search kept B0's own turn (k=0): {sum(g['chose_k0'] for g in gs)}/{sum(g['plans'] for g in gs)}; "
          f"single-candidate plans {sum(g['single_candidate'] for g in gs)}")
    tot = Counter()
    for g in gs:
        tot.update(g["proposed_more"])
    print(f"- plans where some candidate had more X than the chosen one: {dict(tot)} of {sum(g['plans'] for g in gs)}")
    print(f"- games with a capture proposed but not chosen: {sum(bool(g['capture_proposed_not_chosen']) for g in gs)}/{n}")


if __name__ == "__main__":
    main()
