"""Bradley-Terry Elo with bootstrap intervals over polybots evaluation folders (polybots diagnostic, not canonical).

Reads every `outputs/evaluations/*/` folder with a polybots `config.json` and `episodes.jsonl` (both
`tools/evaluate_polybots.py` and `tools/search_polybots.py`), keeps the games of the mission's DEV benchmark (Oumaji,
map 1, 20 turns, argmax, seeds 1-100) or, with `--held-out`, of the final set (seeds 20000-29999), names each side,
and fits one Elo per agent: win = 1, loss = 0, timeout = draw (0.5), stopped games are dropped. Intervals come from
a bootstrap over map seeds (every game on a resampled seed comes along, so paired games stay together).

Agents are named by `mission/agents.json`: {"models": {"<checkpoint file name>": "B0"}, "folders": {"<eval folder>":
"<name>"}, "names": {"<derived name>": "<name>"}}. A search agent is "<model name>+search(k=32,w=4,reply=champion,critic=<file>)" unless a folder alias names
it. ORACLE searches (forks of the true state) are left out unless `--include-oracle`.

Also prints each agent's record per opponent and paired differences against reference agents (same opponent, seed
and seat), with the standard error of the mean paired difference.

    python tools/mission_ratings.py [--held-out] [--markdown out.md]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
MISSION = Path("/Users/devin/repos/polyAI/mission")
FIXED = {"champion_polybots": "champion", "champion_polybots:sample": "champion:sample", "rush": "rush",
         "heuristic": "heuristic", "random": "random"}
SCORE = {"win": 1.0, "loss": 0.0, "timeout": 0.5}


def load_aliases(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {"models": {}, "folders": {}}


def model_name(path: str, aliases: dict) -> str:
    """Alias by "<run dir>/<file>" or "<file>"; else "<run tag>@<step>" for files in a run dir."""
    path = Path(path)
    base, parent = path.name, path.parent.name
    for key in (f"{parent}/{base}", base):
        if key in aliases["models"]:
            return aliases["models"][key]
    step = base.replace(".cleanrl_model", "").replace("model_checkpoint_", "")
    if "__" in parent:
        return f"{parent.split('__')[1]}@{step}"
    return f"{parent}/{step}"


def learner_name(folder: str, cfg: dict, aliases: dict) -> tuple[str, bool]:
    """(name, oracle)."""
    s = cfg.get("search")
    oracle = bool(s and s.get("oracle") and int(s.get("k", 1)) > 1)  # k = 1 is the plain policy
    if folder in aliases["folders"]:
        return aliases["folders"][folder], oracle
    if cfg.get("model_path"):
        name = model_name(cfg["model_path"], aliases)
    else:
        name = str(cfg.get("learner"))
    if s and int(s.get("k", 1)) > 1:
        critic = Path(s["fog_critic"]).name if s.get("fog_critic") else "privileged"
        name += (f"+search(k={s['k']},w={s.get('worlds', 0)},reply={s.get('reply_model') if s.get('reply') else 'none'},"
                 f"critic={critic})")
    return aliases.get("names", {}).get(name, name), oracle


def opponent_name(spec: str, aliases: dict) -> str:
    if spec in FIXED:
        return FIXED[spec]
    if spec.startswith("snapshot:"):
        return model_name(spec.split(":", 1)[1], aliases)
    return spec


def dev_config(cfg: dict) -> bool:
    return (cfg.get("engine") == "polybots" and cfg.get("learner_tribe") == "oumaji" and int(cfg.get("map", 0)) == 1
            and int(cfg.get("max_turns") or 0) == 20 and cfg.get("policy", "argmax") == "argmax"
            and int(cfg.get("size", 11)) == 11 and "snapshot_sampled" not in cfg)


def collect(root: Path, aliases: dict, held_out: bool, include_oracle: bool):
    """Games as dicts {a, b, seed, seat, score_a, folder}; one game per (agent, opponent, seed, seat)."""
    games, seen, used = [], set(), defaultdict(int)
    for d in sorted(root.iterdir()):
        cfg_p, ep_p = d / "config.json", d / "episodes.jsonl"
        if not (cfg_p.exists() and ep_p.exists()):
            continue
        try:
            cfg = json.loads(cfg_p.read_text())
        except json.JSONDecodeError:
            continue
        if not dev_config(cfg):
            continue
        a, oracle = learner_name(d.name, cfg, aliases)
        if oracle and not include_oracle:
            continue
        if oracle:
            a += " [ORACLE]"
        for line in ep_p.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            seed = int(r["seed"])
            if held_out != (20000 <= seed <= 29999):
                continue
            if not held_out and seed > 100:
                continue
            if r["outcome"] not in SCORE:
                continue
            b = opponent_name(r["opponent"], aliases)
            if a == b:  # self-play carries no rating information
                continue
            key = (a, b, seed, int(r["seat"]))
            if key in seen:  # the same deterministic game evaluated twice: keep the first folder
                continue
            seen.add(key)
            used[d.name] += 1
            games.append({"a": a, "b": b, "seed": seed, "seat": int(r["seat"]), "s": SCORE[r["outcome"]],
                          "outcome": r["outcome"], "folder": d.name,
                          "snapshot": r["opponent"].startswith("snapshot:")})
    return games, dict(used)


def fit_bt(games, players, anchor: str, iters: int = 2000, prior: float = 0.5) -> dict:
    """Bradley-Terry strengths by MM (Hunter 2004) with draws as half wins and a weak prior (each player gets
    `prior` virtual wins and losses against a 1000-rated ghost), returned as Elo with `anchor` = 1000."""
    idx = {p: i for i, p in enumerate(players)}
    n = len(players)
    wins = np.full(n, prior)
    pair = defaultdict(float)
    for g in games:
        i, j = idx[g["a"]], idx[g["b"]]
        wins[i] += g["s"]
        wins[j] += 1.0 - g["s"]
        pair[(min(i, j), max(i, j))] += 1.0
    gamma = np.ones(n)
    for _ in range(iters):
        denom = 2 * prior / (gamma + 1.0)  # the ghost (strength 1): 2 * prior virtual games
        for (i, j), c in pair.items():
            t = c / (gamma[i] + gamma[j])
            denom[i] += t
            denom[j] += t
        new = wins / denom
        new /= math.exp(np.mean(np.log(new)))
        if np.max(np.abs(np.log(new) - np.log(gamma))) < 1e-10:
            gamma = new
            break
        gamma = new
    elo = 400 * np.log10(gamma)
    elo += 1000 - elo[idx[anchor]]
    return {p: float(elo[idx[p]]) for p in players}


def bootstrap(games, players, anchor, n_boot: int, rng) -> dict:
    by_seed = defaultdict(list)
    for g in games:
        by_seed[g["seed"]].append(g)
    seeds = sorted(by_seed)
    draws = defaultdict(list)
    for _ in range(n_boot):
        pick = rng.choice(len(seeds), len(seeds), replace=True)
        sample = [g for k in pick for g in by_seed[seeds[k]]]
        present = sorted({g["a"] for g in sample} | {g["b"] for g in sample})
        if anchor not in present:
            continue
        elo = fit_bt(sample, present, anchor, iters=500)
        for p, e in elo.items():
            draws[p].append(e)
    return {p: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for p, v in draws.items()}


def records(games):
    out = defaultdict(lambda: defaultdict(lambda: {"n": 0, "win": 0, "loss": 0, "timeout": 0}))
    for g in games:
        r = out[g["a"]][g["b"]]
        r["n"] += 1
        r[g["outcome"]] += 1
        if g["seat"] == 1:
            r["n1"] = r.get("n1", 0) + 1
            r["w1"] = r.get("w1", 0) + (g["outcome"] == "win")
        else:
            r["n2"] = r.get("n2", 0) + 1
            r["w2"] = r.get("w2", 0) + (g["outcome"] == "win")
    return out


def paired_diff(games, cand, ref, opp):
    """Mean paired win-rate difference cand - ref on the games both played against opp, and its standard error."""
    w = {}
    for g in games:
        if g["b"] == opp and g["a"] in (cand, ref):
            w[(g["a"], g["seed"], g["seat"])] = float(g["outcome"] == "win")
    d = [w[(cand, s, t)] - w[(ref, s, t)] for (a, s, t) in w if a == cand and (ref, s, t) in w]
    if not d:
        return None
    d = np.array(d)
    se = float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else float("nan")
    return float(d.mean()), se, len(d)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=REPO / "outputs/evaluations")
    p.add_argument("--aliases", type=Path, default=MISSION / "agents.json")
    p.add_argument("--held-out", action="store_true", help="seeds 20000-29999 only (final validation)")
    p.add_argument("--include-oracle", action="store_true")
    p.add_argument("--anchor", default="B0")
    p.add_argument("--refs", nargs="+", default=["B0", "B1"], help="paired differences against these agents")
    p.add_argument("--boot", type=int, default=500)
    p.add_argument("--with-snapshots", action="store_true", help="also fit on games against snapshot: opponents "
                   "(biased: the learner seat beats the same checkpoint as a snapshot 60.5%%)")
    p.add_argument("--markdown", type=Path, default=None, help="write the tables here")
    p.add_argument("--json", type=Path, default=None)
    args = p.parse_args(argv)

    aliases = load_aliases(args.aliases)
    games, used = collect(args.root, aliases, args.held_out, args.include_oracle)
    if not games:
        sys.exit("no games")
    fit = [g for g in games if args.with_snapshots or not g.get("snapshot")]
    players = sorted({g["a"] for g in fit} | {g["b"] for g in fit})
    if args.anchor not in players:
        sys.exit(f"anchor {args.anchor} has no games")
    elo = fit_bt(fit, players, args.anchor)
    ci = bootstrap(fit, players, args.anchor, args.boot, np.random.default_rng(0))
    rec = records(games)
    for g in games:  # agents seen only as snapshot opponents
        elo.setdefault(g["b"], float("nan"))
    count = defaultdict(int)
    for g in fit:
        count[g["a"]] += 1
        count[g["b"]] += 1

    lines = [f"Bradley-Terry Elo ({'held-out seeds 20000-29999' if args.held_out else 'DEV seeds 1-100'}; "
             f"timeout = draw; {args.anchor} = 1000; 95% bootstrap over map seeds, {args.boot} resamples; "
             f"{len(fit)} games{'' if args.with_snapshots else ', games against snapshot: opponents left out of the fit'}). "
             f"Polybots diagnostic (not canonical).", "",
             "| Agent | Elo | 95% interval | Games |", "|---|---:|---|---:|"]
    for pl in sorted(players, key=lambda x: -elo[x]):  # fitted players only
        lo, hi = ci.get(pl, (float("nan"), float("nan")))
        lines.append(f"| {pl} | {elo[pl]:.0f} | {lo:.0f} to {hi:.0f} | {count[pl]} |")
    lines += ["", "Records (W/L/T, win rate, seat 1 / seat 2 win rate) and paired win-rate differences "
              "(same opponent, seed, seat; +- one standard error):", "",
              "| Agent | Opponent | Games | W/L/T | Win | Seat 1 | Seat 2 | " +
              " | ".join(f"vs {r} (paired)" for r in args.refs) + " |",
              "|---|---|---:|---|---:|---:|---:|" + "---:|" * len(args.refs)]
    for a in sorted(rec, key=lambda x: -(elo.get(x) if elo.get(x) == elo.get(x) else -1e9)):
        for b in sorted(rec[a]):
            r = rec[a][b]
            s1 = f"{r['w1'] / r['n1']:.0%}" if r.get("n1") else "-"
            s2 = f"{r['w2'] / r['n2']:.0%}" if r.get("n2") else "-"
            cells = []
            for ref in args.refs:
                pd = paired_diff(games, a, ref, b) if ref != a else None
                cells.append(f"{pd[0]:+.1%} +- {pd[1]:.1%} (n={pd[2]})" if pd else "-")
            lines.append(f"| {a} | {b} | {r['n']} | {r['win']}/{r['loss']}/{r['timeout']} | "
                         f"{r['win'] / r['n']:.0%} | {s1} | {s2} | " + " | ".join(cells) + " |")
    lines += ["", "Folders used (games): " + ", ".join(f"`{k}` ({v})" for k, v in sorted(used.items()))]
    text = "\n".join(lines) + "\n"
    print(text)
    if args.markdown:
        args.markdown.write_text(text)
    if args.json:
        args.json.write_text(json.dumps({"elo": elo, "ci": ci, "games": len(games), "used": used}, indent=2) + "\n")


if __name__ == "__main__":
    main()
