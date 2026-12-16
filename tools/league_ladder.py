#!/usr/bin/env python
"""League ladder (stage A0): a payoff table and Bradley-Terry Elo over polybots combat players.

    python tools/league_ladder.py play [--roster outputs/league/roster.json] [--seeds 40] [--seed-start 5001]
                                       [--jobs 2] [--only NAME] [--out outputs/league]
    python tools/league_ladder.py add NAME SPEC [--held-out] [--note TEXT]
    python tools/league_ladder.py fit [--anchor champion] [--bootstrap 200]

The roster (outputs/league/roster.json) lists players {name, spec, held_out, note}; spec is `model:PATH` (a
.cleanrl_model with its .action_interface.json sidecar; a relative PATH is relative to the repository),
`champion_polybots` (kevinz917's champion ported onto engine_fast, argmax), `heuristic` or `rush`. Held-out players
are validation agents never used as training opponents: they get a ladder row but are left out of the minimum win
rate.

`play` plays every missing pair with tools/evaluate_polybots.py (one subprocess per pair, under `nice`, --jobs at a
time): map seeds --seed-start .. --seed-start + --seeds - 1, both seats, our side Oumaji, argmax, CPU, each side's
turn limit --max-turns (20, the checkpoints' horizon, also for champion-vs-bot pairs, whose evaluator default would be
30), unit safety off (whatever POLYVISION_POLYBOTS_UNIT_SAFETY says). A pair is played once, in one orientation: a
model is the learner when there is one (two models: one with monuments_v1 in its interface first, since the evaluator
builds its encoder from the learner and can hide monuments from an older snapshot but not show them to it; then roster
order), else the champion. Two fixed bots (heuristic, rush) never play each other. Results land in
<out>/games/<LEARNER>__vs__<OPPONENT>/ (the evaluator's config.json, episodes.jsonl, summary.json, plus
ladder_pair.json); a folder with a finished summary.json is done, so re-running plays only what is missing (an
unfinished folder is removed and replayed).

`fit` reads every pair folder and writes <out>/ladder.json and <out>/ladder.md: Bradley-Terry Elo (a win scores 1, a
timeout 0.5, a loss 0; `stopped` games are left out and counted), anchored so --anchor (default: the
champion_polybots player) is 1000, with one virtual draw of every player against the anchor as a weak prior (finite
Elo for perfect records), 95% intervals from a bootstrap over games (resampled within each pair, fixed seed), and
per player: games, win rate vs the anchor, the minimum win rate over the other non-held-out players (and which),
the win rate vs held-out players, and the payoff matrix. Win rates count a timeout as half a win.

Every number here is a polybots diagnostic (not canonical): CLAUDE.md rule 2. See docs/league-ladder.md.
"""

from __future__ import annotations

import argparse
import itertools
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "outputs/league"
LABEL = "polybots diagnostic (not canonical)"
SCHEMA_VERSION = "league_ladder_v1"
FIXED_BOTS = ("heuristic", "rush")
CHAMPION = "champion_polybots"
SPEC_KINDS = ("model", CHAMPION) + FIXED_BOTS
ANCHOR_ELO = 1000.0
ELO_SCALE = 400.0
SCORES = {"win": 1.0, "timeout": 0.5, "loss": 0.0}  # `stopped` games carry no result
PAIR_SEP = "__vs__"
MONUMENTS_TAG = "monuments_v1"  # polybots_env MONUMENTS_VERSION_SUFFIX, in phase1_environment_version


# ---------------------------------------------------------------------------------------------------- roster

@dataclass(frozen=True)
class Player:
    name: str
    spec: str
    held_out: bool = False
    note: str = ""

    @property
    def kind(self) -> str:
        return "model" if self.spec.startswith("model:") else self.spec

    @property
    def is_model(self) -> bool:
        return self.kind == "model"

    @property
    def is_fixed_bot(self) -> bool:
        return self.kind in FIXED_BOTS

    def model_path(self, root: Path = REPO_ROOT) -> Path:
        path = Path(self.spec.split(":", 1)[1])
        return path if path.is_absolute() else root / path


def validate_spec(spec: str) -> str:
    spec = str(spec).strip()
    if spec.startswith("model:"):
        if not spec.split(":", 1)[1].endswith(".cleanrl_model"):
            raise ValueError(f"spec {spec!r}: model:PATH names a .cleanrl_model file")
        return spec
    if spec not in SPEC_KINDS[1:]:
        raise ValueError(f"unknown spec {spec!r}: model:PATH, {CHAMPION}, heuristic or rush")
    return spec


def validate_name(name: str) -> str:
    name = str(name).strip()
    if not name or PAIR_SEP in name or "/" in name or name.startswith((".", "_")):
        raise ValueError(f"bad player name {name!r} (non-empty, no '/', no {PAIR_SEP!r}, no leading '.' or '_')")
    return name


def parse_roster(data) -> list[Player]:
    """A roster is {"players": [...]} (or a bare list) of {name, spec, held_out, note}."""
    rows = data["players"] if isinstance(data, dict) else data
    players, seen = [], set()
    for row in rows:
        p = Player(validate_name(row["name"]), validate_spec(row["spec"]), bool(row.get("held_out", False)),
                   str(row.get("note", "")))
        if p.name in seen:
            raise ValueError(f"player {p.name!r} appears twice in the roster")
        seen.add(p.name)
        players.append(p)
    return players


def load_roster(path: Path) -> list[Player]:
    return parse_roster(json.loads(Path(path).read_text()))


def write_roster(path: Path, players: list[Player], header: dict | None = None):
    data = dict(header or {})
    data.setdefault("label", LABEL)
    data["players"] = [asdict(p) for p in players]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2) + "\n")


def add_player(path: Path, name: str, spec: str, held_out: bool = False, note: str = "") -> Player:
    path = Path(path)
    data = json.loads(path.read_text()) if path.exists() else {"label": LABEL, "players": []}
    players = parse_roster(data)
    new = Player(validate_name(name), validate_spec(spec), bool(held_out), note)
    if any(p.name == new.name for p in players):
        raise ValueError(f"player {new.name!r} is already in {path}")
    header = {k: v for k, v in data.items() if k != "players"} if isinstance(data, dict) else {}
    write_roster(path, players + [new], header)
    return new


# ---------------------------------------------------------------------------------------------------- pairs

def has_monuments(p: Player, root: Path = REPO_ROOT) -> bool:
    """Whether a model's sidecar says it was trained with monuments (False for bots and unreadable sidecars)."""
    if not p.is_model:
        return False
    try:
        meta = json.loads(Path(str(p.model_path(root)) + ".action_interface.json").read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return MONUMENTS_TAG in str(meta.get("phase1_environment_version", ""))


def orient(a: Player, b: Player, order: dict[str, int], monuments=frozenset()) -> tuple[Player, Player] | None:
    """(learner, opponent) for a pair, or None when it is not played (two fixed bots). `monuments`: names of models
    trained with monuments, which go first between two models (the evaluator hides monuments from an older snapshot
    opponent, but a learner without them cannot face a snapshot that has them: CheckpointCompatibilityError)."""
    if a.is_fixed_bot and b.is_fixed_bot:
        return None
    rank = lambda p: (0 if p.is_model else 1 if p.kind == CHAMPION else 2,  # noqa: E731
                      0 if p.name in monuments else 1, order[p.name])
    first, second = sorted((a, b), key=rank)
    return first, second


def all_pairs(players: list[Player], root: Path = REPO_ROOT) -> list[tuple[Player, Player]]:
    order = {p.name: i for i, p in enumerate(players)}
    monuments = frozenset(p.name for p in players if has_monuments(p, root))
    return [o for a, b in itertools.combinations(players, 2) for o in [orient(a, b, order, monuments)] if o is not None]


def pair_id(learner: str, opponent: str) -> str:
    return f"{learner}{PAIR_SEP}{opponent}"


def is_finished(folder: Path) -> bool:
    summary = folder / "summary.json"
    if not summary.exists():
        return False
    try:
        return bool(json.loads(summary.read_text()).get("finished"))
    except (json.JSONDecodeError, OSError):
        return False


def missing_pairs(players: list[Player], games_dir: Path, only: str | None = None,
                  root: Path = REPO_ROOT) -> list[tuple[Player, Player]]:
    """Pairs with no finished folder in either orientation (only: pairs that include that player)."""
    out = []
    for learner, opp in all_pairs(players, root):
        if only is not None and only not in (learner.name, opp.name):
            continue
        if any(is_finished(games_dir / pair_id(x, y)) for x, y in ((learner.name, opp.name), (opp.name, learner.name))):
            continue
        out.append((learner, opp))
    return out


def opponent_arg(p: Player, root: Path = REPO_ROOT) -> str:
    return f"snapshot:{p.model_path(root)}" if p.is_model else p.spec


def build_command(learner: Player, opp: Player, args, games_dir: Path, python: str = sys.executable,
                  root: Path = REPO_ROOT) -> list[str]:
    cmd = [python, str(root / "tools/evaluate_polybots.py")]
    cmd += (["--model-path", str(learner.model_path(root))] if learner.is_model else ["--learner", learner.spec])
    cmd += ["--opponents", opponent_arg(opp, root), "--seats", "1", "2", "--learner-tribe", "oumaji",
            "--policy", "argmax", "--device", "cpu", "--seeds", str(args.seeds), "--seed-start", str(args.seed_start),
            "--max-turns", str(args.max_turns), "--unit-safety", "off", "--output-root", str(games_dir),
            "--eval-id", pair_id(learner.name, opp.name)]
    if args.nice is not None and shutil.which("nice"):
        cmd = ["nice", "-n", str(args.nice)] + cmd
    return cmd


def check_player(p: Player, root: Path = REPO_ROOT) -> str | None:
    """Why a player cannot play (a missing checkpoint or sidecar), or None."""
    if not p.is_model:
        return None
    path = p.model_path(root)
    if not path.exists():
        return f"{path} does not exist"
    if not Path(str(path) + ".action_interface.json").exists():
        return f"{path} has no .action_interface.json sidecar beside it"
    return None


def play_pair(learner: Player, opp: Player, args, games_dir: Path) -> tuple[str, int]:
    """(pair id, exit code); -1 when the pair could not be started or recorded (the error goes to stdout)."""
    pid = pair_id(learner.name, opp.name)
    try:
        return pid, _play_pair(learner, opp, args, games_dir, pid)
    except Exception as exc:  # one broken pair must not stop the run
        print(f"error in {pid}: {type(exc).__name__}: {exc}", flush=True)
        return pid, -1


def _play_pair(learner: Player, opp: Player, args, games_dir: Path, pid: str) -> int:
    folder = games_dir / pid
    if folder.exists():  # an unfinished earlier attempt: the evaluator refuses an existing folder
        shutil.rmtree(folder)
    log_dir = games_dir / "_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    cmd = build_command(learner, opp, args, games_dir)
    with open(log_dir / f"{pid}.log", "w") as log:
        log.write(" ".join(cmd) + "\n")
        log.flush()
        code = subprocess.run(cmd, cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
    if code == 0 and is_finished(folder):
        meta = {"schema_version": SCHEMA_VERSION, "label": LABEL, "learner": asdict(learner), "opponent": asdict(opp),
                "seeds": [args.seed_start, args.seed_start + args.seeds - 1], "seats": [1, 2],
                "learner_tribe": "oumaji", "policy": "argmax", "max_turns": args.max_turns, "unit_safety": "off",
                "played": datetime.now(timezone.utc).isoformat()}
        (folder / "ladder_pair.json").write_text(json.dumps(meta, indent=2) + "\n")
    return code


def cmd_play(args) -> int:
    players = load_roster(args.roster)
    games_dir = Path(args.out) / "games"
    games_dir.mkdir(parents=True, exist_ok=True)
    if args.only is not None and args.only not in {p.name for p in players}:
        raise SystemExit(f"--only {args.only!r} is not in {args.roster}")
    bad = {p.name: why for p in players for why in [check_player(p)] if why}
    todo = []
    for learner, opp in missing_pairs(players, games_dir, args.only):
        if learner.name in bad or opp.name in bad:
            print(f"skip {pair_id(learner.name, opp.name)}: {bad.get(learner.name) or bad.get(opp.name)}")
            continue
        todo.append((learner, opp))
    print(f"{len(todo)} pair(s) to play ({args.seeds} seeds x 2 seats from {args.seed_start}, {args.jobs} at a time); "
          f"{LABEL}")
    if args.dry_run:
        for learner, opp in todo:
            print(" ".join(build_command(learner, opp, args, games_dir)))
        return 0
    failed = []
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = [pool.submit(play_pair, learner, opp, args, games_dir) for learner, opp in todo]
        for future in as_completed(futures):
            pid, code = future.result()
            print(f"{'done' if code == 0 else 'FAILED'} {pid} (exit {code})", flush=True)
            if code != 0:
                failed.append(pid)
    if failed:
        print(f"{len(failed)} pair(s) failed; logs under {games_dir / '_logs'}")
    return 1 if failed else 0


# ---------------------------------------------------------------------------------------------------- games

def read_pair_folder(folder: Path) -> tuple[str, str, list[float], int] | None:
    """(learner name, opponent name, learner scores, stopped games) of a finished pair folder."""
    if not is_finished(folder):
        return None
    meta_path = folder / "ladder_pair.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        learner, opp = meta["learner"]["name"], meta["opponent"]["name"]
    elif PAIR_SEP in folder.name:
        learner, opp = folder.name.split(PAIR_SEP, 1)
    else:
        return None
    scores, stopped = [], 0
    with open(folder / "episodes.jsonl") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            outcome = row.get("outcome") or next((o for o in ("win", "loss", "timeout") if row.get(o)), "stopped")
            if outcome in SCORES:
                scores.append(SCORES[outcome])
            else:
                stopped += 1
    return learner, opp, scores, stopped


def collect_games(games_dir: Path, names: list[str]) -> tuple[dict, dict]:
    """{(i, j): array of i's scores vs j} with i < j (roster indices), and stopped counts per pair."""
    index = {n: k for k, n in enumerate(names)}
    games, stopped = {}, {}
    if not Path(games_dir).exists():
        return games, stopped
    for folder in sorted(Path(games_dir).iterdir()):
        if not folder.is_dir() or folder.name.startswith("_"):
            continue
        got = read_pair_folder(folder)
        if got is None:
            continue
        a, b, scores, n_stopped = got
        if a not in index or b not in index or a == b:
            print(f"note: {folder.name} names a player not in the roster; left out")
            continue
        i, j = index[a], index[b]
        s = np.asarray(scores, dtype=float)
        if i > j:
            i, j, s = j, i, 1.0 - s
        games[(i, j)] = np.concatenate([games.get((i, j), np.zeros(0)), s])
        stopped[(i, j)] = stopped.get((i, j), 0) + n_stopped
    return games, stopped


# ---------------------------------------------------------------------------------------------------- Bradley-Terry

def totals(games: dict, n: int) -> tuple[np.ndarray, np.ndarray]:
    """W[i, j] = i's total score vs j; N[i, j] = games between i and j."""
    W, N = np.zeros((n, n)), np.zeros((n, n))
    for (i, j), s in games.items():
        W[i, j] += s.sum()
        W[j, i] += len(s) - s.sum()
        N[i, j] += len(s)
        N[j, i] += len(s)
    return W, N


def fit_bt(W: np.ndarray, N: np.ndarray, anchor: int, prior_draws: float = 1.0, active=None,
           iters: int = 10000, tol: float = 1e-7) -> np.ndarray:
    """Bradley-Terry Elo by the MM algorithm (Hunter 2004) on fractional scores, anchor at ANCHOR_ELO.

    prior_draws virtual draws of every active player against the anchor keep perfect records finite. Players not in
    `active` (default: everyone with a game) get NaN."""
    n = len(W)
    W, N = W.astype(float).copy(), N.astype(float).copy()
    if active is None:
        active = N.sum(axis=1) > 0
    active = np.asarray(active, dtype=bool).copy()
    active[anchor] = True
    for i in np.flatnonzero(active):
        if i != anchor and prior_draws > 0:
            W[i, anchor] += prior_draws / 2
            W[anchor, i] += prior_draws / 2
            N[i, anchor] += prior_draws
            N[anchor, i] += prior_draws
    idx = np.flatnonzero(active)
    W, N = W[np.ix_(idx, idx)], N[np.ix_(idx, idx)]
    wins = W.sum(axis=1)
    gamma = np.ones(len(idx))
    a = int(np.flatnonzero(idx == anchor)[0])
    for _ in range(iters):
        denom = (N / (gamma[:, None] + gamma[None, :])).sum(axis=1)
        new = np.where(denom > 0, wins / np.maximum(denom, 1e-300), gamma)
        new = np.maximum(new, 1e-300)
        new /= new[a]
        if np.max(np.abs(np.log(new) - np.log(gamma))) < tol:
            gamma = new
            break
        gamma = new
    elo = np.full(n, np.nan)
    elo[idx] = ANCHOR_ELO + ELO_SCALE * np.log10(gamma / gamma[a])
    return elo


def expected_score(elo_a: float, elo_b: float) -> float:
    return 1.0 / (1.0 + 10 ** ((elo_b - elo_a) / ELO_SCALE))


def bootstrap(games: dict, n: int, anchor: int, reps: int = 200, seed: int = 0, prior_draws: float = 1.0,
              active=None) -> np.ndarray:
    """reps x n Elo, each refit on games resampled with replacement within each pair."""
    rng = np.random.default_rng(seed)
    out = np.full((reps, n), np.nan)
    keys = sorted(games)
    for r in range(reps):
        sample = {k: games[k][rng.integers(0, len(games[k]), len(games[k]))] for k in keys if len(games[k])}
        W, N = totals(sample, n)
        out[r] = fit_bt(W, N, anchor, prior_draws, active=active)
    return out


# ---------------------------------------------------------------------------------------------------- fit

def rate(W: np.ndarray, N: np.ndarray, i: int, cols) -> tuple[float | None, int]:
    cols = list(cols)
    n = float(N[i, cols].sum()) if cols else 0.0
    return (float(W[i, cols].sum() / n) if n else None), int(n)


def build_ladder(players: list[Player], games: dict, stopped: dict, anchor_name: str, reps: int = 200,
                 seed: int = 0, prior_draws: float = 1.0) -> dict:
    names = [p.name for p in players]
    if anchor_name not in names:
        raise ValueError(f"anchor {anchor_name!r} is not in the roster")
    n, anchor = len(players), names.index(anchor_name)
    W, N = totals(games, n)
    played = N.sum(axis=1) > 0
    if not played[anchor]:
        raise ValueError(f"the anchor {anchor_name!r} has no games yet: play pairs with it first")
    elo = fit_bt(W, N, anchor, prior_draws, active=played)
    boot = bootstrap(games, n, anchor, reps, seed, prior_draws, active=played) if reps > 0 else None
    held = [k for k, p in enumerate(players) if p.held_out]
    rows = []
    for i, p in enumerate(players):
        row = {"name": p.name, "spec": p.spec, "held_out": p.held_out, "note": p.note, "games": int(N[i].sum()),
               "elo": None, "elo_low": None, "elo_high": None}
        if played[i]:
            row["elo"] = round(float(elo[i]), 1)
            if boot is not None:
                lo, hi = np.nanpercentile(boot[:, i], [2.5, 97.5])
                row["elo_low"], row["elo_high"] = round(float(lo), 1), round(float(hi), 1)
        own = [s for (a, b), s in games.items() if i in (a, b) and len(s)]
        # every pair of this player has one outcome only: resampling cannot vary it, so the interval understates
        row["one_sided"] = bool(own) and all(np.all(s == s[0]) for s in own)
        row["score"], _ = rate(W, N, i, [j for j in range(n) if j != i])
        row["win_rate_vs_anchor"], row["games_vs_anchor"] = (rate(W, N, i, [anchor]) if i != anchor else (None, 0))
        others = [j for j in range(n) if j != i and not players[j].held_out and N[i, j] > 0]
        if others:
            worst = min(others, key=lambda j: (W[i, j] / N[i, j], names[j]))
            row["min_win_rate"], row["min_win_rate_vs"] = float(W[i, worst] / N[i, worst]), names[worst]
        else:
            row["min_win_rate"], row["min_win_rate_vs"] = None, None
        row["win_rate_vs_held_out"], row["games_vs_held_out"] = rate(W, N, i, [j for j in held if j != i])
        rows.append(row)
    rows.sort(key=lambda r: (r["elo"] is None, -(r["elo"] or 0.0), r["name"]))
    matrix = {a: {b: ({"win_rate": float(W[i, j] / N[i, j]), "games": int(N[i, j])} if N[i, j] else None)
                  for j, b in enumerate(names) if j != i} for i, a in enumerate(names)}
    pairs = [{"players": [names[i], names[j]], "games": int(len(s)), "score_first": float(s.mean()) if len(s) else None,
              "stopped": int(stopped.get((i, j), 0))} for (i, j), s in sorted(games.items())]
    return {"schema_version": SCHEMA_VERSION, "label": LABEL, "anchor": anchor_name, "anchor_elo": ANCHOR_ELO,
            "prior": f"{prior_draws:g} virtual draw(s) of every player against the anchor",
            "scoring": "win 1, timeout 0.5, loss 0; stopped games left out",
            "bootstrap": {"reps": reps, "seed": seed, "interval": "95% percentile, games resampled within each pair"},
            "games": int(N.sum() / 2), "stopped_games": int(sum(stopped.values())), "players": rows,
            "payoff": matrix, "pairs": pairs, "fitted": datetime.now(timezone.utc).isoformat()}


def fmt_rate(x, n=None) -> str:
    if x is None:
        return "-"
    return f"{100 * x:.0f}%" + (f" ({n})" if n is not None else "")


def render_markdown(ladder: dict, players: list[Player]) -> str:
    lines = [f"# League ladder: {ladder['label']}", "",
             f"Bradley-Terry Elo, {ladder['anchor']} anchored at {ladder['anchor_elo']:g}; "
             f"{ladder['scoring']}; prior: {ladder['prior']}; 95% intervals from {ladder['bootstrap']['reps']} "
             f"bootstrap resamples of games within each pair (seed {ladder['bootstrap']['seed']}). "
             f"{ladder['games']} games, {ladder['stopped_games']} stopped. Win rates count a timeout as half a win. "
             "Held-out players (H) are never training opponents and are left out of the minimum win rate. "
             "* every pair of that player had a single outcome, so its interval understates the uncertainty.", "",
             "| Player | Elo | 95% interval | Games | vs anchor | Min win rate (vs) | vs held-out |",
             "|---|---:|---|---:|---:|---|---:|"]
    for r in ladder["players"]:
        elo = "-" if r["elo"] is None else f"{r['elo']:.0f}"
        ci = "-" if r["elo_low"] is None else f"{r['elo_low']:.0f} to {r['elo_high']:.0f}"
        ci += " *" if r.get("one_sided") else ""
        mn = "-" if r["min_win_rate"] is None else f"{fmt_rate(r['min_win_rate'])} ({r['min_win_rate_vs']})"
        name = r["name"] + (" (H)" if r["held_out"] else "")
        lines.append(f"| {name} | {elo} | {ci} | {r['games']} | {fmt_rate(r['win_rate_vs_anchor'])} | {mn} | "
                     f"{fmt_rate(r['win_rate_vs_held_out'])} |")
    names = [p.name for p in players]
    lines += ["", f"## Payoff matrix ({ladder['label']})", "",
              "Row player's win rate against the column player (games in brackets).", "",
              "| | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    for a in names:
        cells = ["" if a == b else ("-" if ladder["payoff"][a][b] is None else
                                    fmt_rate(ladder["payoff"][a][b]["win_rate"], ladder["payoff"][a][b]["games"]))
                 for b in names]
        lines.append(f"| {a} | " + " | ".join(cells) + " |")
    lines += ["", f"Fitted {ladder['fitted']}. Every number on this page is a {LABEL}.", ""]
    return "\n".join(lines)


def default_anchor(players: list[Player]) -> str:
    champs = [p.name for p in players if p.kind == CHAMPION]
    if not champs:
        raise SystemExit("no champion_polybots player in the roster: give --anchor NAME")
    return champs[0]


def cmd_fit(args) -> int:
    players = load_roster(args.roster)
    out = Path(args.out)
    games, stopped = collect_games(out / "games", [p.name for p in players])
    ladder = build_ladder(players, games, stopped, args.anchor or default_anchor(players), args.bootstrap,
                          args.bootstrap_seed, args.prior_draws)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ladder.json").write_text(json.dumps(ladder, indent=2) + "\n")
    md = render_markdown(ladder, players)
    (out / "ladder.md").write_text(md)
    print(md)
    print(f"wrote {out / 'ladder.json'} and {out / 'ladder.md'}")
    return 0


def cmd_add(args) -> int:
    p = add_player(args.roster, args.name, args.spec, args.held_out, args.note)
    why = check_player(p)
    print(f"added {p.name} ({p.spec}{', held out' if p.held_out else ''}) to {args.roster}")
    if why:
        print(f"warning: {why}")
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--roster", type=Path, default=None, help="default: <out>/roster.json")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="ladder folder (games/, ladder.json, ladder.md)")
    sub = p.add_subparsers(dest="command", required=True)
    play = sub.add_parser("play", help="play every missing pair")
    play.add_argument("--seeds", type=int, default=40)
    play.add_argument("--seed-start", type=int, default=5001)
    play.add_argument("--max-turns", type=int, default=20, help="each side's turn limit (same for every pair)")
    play.add_argument("--jobs", type=int, default=2)
    play.add_argument("--nice", type=int, default=10, help="niceness of the evaluator subprocesses")
    play.add_argument("--only", default=None, help="only pairs that include this player")
    play.add_argument("--dry-run", action="store_true", help="print the commands only")
    add = sub.add_parser("add", help="append a player to the roster")
    add.add_argument("name")
    add.add_argument("spec", help=f"model:PATH | {CHAMPION} | heuristic | rush")
    add.add_argument("--held-out", action="store_true", help="a validation agent never used in training")
    add.add_argument("--note", default="")
    fit = sub.add_parser("fit", help="fit the ladder from every pair folder")
    fit.add_argument("--anchor", default=None, help="player pinned at 1000 (default: the champion_polybots player)")
    fit.add_argument("--bootstrap", type=int, default=200, help="bootstrap resamples for the intervals")
    fit.add_argument("--bootstrap-seed", type=int, default=0)
    fit.add_argument("--prior-draws", type=float, default=1.0, help="virtual draws of each player vs the anchor")
    args = p.parse_args(argv)
    if args.roster is None:
        args.roster = Path(args.out) / "roster.json"
    if args.command == "play":
        if args.seeds < 1 or args.seed_start < 1:
            p.error("--seeds and --seed-start must be >= 1")
        last = args.seed_start + args.seeds - 1
        if not (last <= 100 or 5001 <= args.seed_start and last <= 5200):
            p.error("the ladder plays development seeds only: 1-100 or 5001-5200")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    return {"play": cmd_play, "add": cmd_add, "fit": cmd_fit}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
