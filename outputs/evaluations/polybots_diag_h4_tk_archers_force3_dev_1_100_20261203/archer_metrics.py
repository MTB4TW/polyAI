"""Per arm: W/L/T and archer metrics from the eval folders (episodes.jsonl counts) and the health traces.
Usage: archer_metrics.py C_DIR [BASELINE_HEALTH_DIR]"""
import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

c = Path(sys.argv[1])
base = Path(sys.argv[2]) if len(sys.argv) > 2 else None


def attacks(health_dir):
    by = defaultdict(Counter)  # unit type -> counts
    games = 0
    for f in glob.glob(str(Path(health_dir) / "*.jsonl")):
        rows = [json.loads(line) for line in open(f)]
        if not any(r.get("e") == "end" for r in rows):
            continue
        games += 1
        for r in rows:
            if r.get("e") == "dec" and r.get("side") == "us" and r.get("kind") == "Attack" and "pv" in r:
                t = r["att"]["type"]
                dealt, taken, flags = r["pv"]
                by[t]["n"] += 1
                by[t]["dies"] += bool(flags & 2)
                by[t]["kills"] += bool(flags & 1)
                by[t]["retaliated"] += bool(flags & 4)
                # losing trade as mission_health_diag: attacker dies, or loses more cost-weighted HP than it removes
                a, d = r["att"], r["def"]
                lost = a["cost"] * min(taken, a["hp"]) / max(1, a["maxHp"])
                removed = d["cost"] * min(dealt, d["hp"]) / max(1, d["maxHp"])
                by[t]["losing"] += bool(flags & 2) or lost > removed
    return games, by


def report(name, health_dir, out_glob=None):
    games, by = attacks(health_dir)
    print(f"== {name}: {games} traced games")
    tot = sum(v["n"] for v in by.values())
    for t, v in sorted(by.items(), key=lambda kv: -kv[1]["n"]):
        print(f"  {t:9s} attacks {v['n']:5d} ({v['n'] / max(1, tot):.0%})  per game {v['n'] / max(1, games):.2f}  "
              f"losing {v['losing'] / max(1, v['n']):.0%}  dies {v['dies'] / max(1, v['n']):.0%}  "
              f"retaliated {v['retaliated'] / max(1, v['n']):.0%}  kills {v['kills'] / max(1, v['n']):.0%}")
    if out_glob:
        rows = [json.loads(line) for f in glob.glob(out_glob) for line in open(f)]
        seen = {}
        for r in rows:
            seen[(r["seed"], r["seat"])] = r
        rows = list(seen.values())
        o = Counter(r["outcome"] for r in rows)
        k = lambda key: sum(r.get(f"learner_kevinz_{key}", 0) for r in rows) / max(1, len(rows))
        at = [r.get("learner_kevinz_archery_turn", 0) for r in rows]
        got = [x for x in at if x]
        print(f"  games {len(rows)} W/L/T {o['win']}/{o['loss']}/{o['timeout']} win {o['win'] / max(1, len(rows)):.1%}; "
              f"archers trained per game {k('real_train_archer'):.2f}, warriors/riders {k('real_train_warrior_rider'):.2f}; "
              f"Archery researched in {len(got)}/{len(rows)} games, mean turn {sum(got) / max(1, len(got)):.1f}; "
              f"real-game overrides {k('force_real_override'):.3f}/game")


for arm in ("tkf1", "tkf3"):
    report(arm, c / "done" / arm, str(c / "out" / f"{arm}_s*" / "episodes.jsonl"))
if base is not None:
    report("baseline", base)
