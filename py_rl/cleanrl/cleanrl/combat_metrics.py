"""Per-game combat charts for the ragged trainer (CHANGELOG 168): ppo.py's finished-game block, ported.

ppo.py logs, from the final info of each finished combat game, the combat_outcome/*, combat/*, combat_end_raw/*,
combat_reward_component/* and combat_reward_share/* families (py_rl/cleanrl/cleanrl/ppo.py, the `completed_combat`
block). The ragged trainer receives the same final infos (RaggedBatch.final_infos; every key is a scalar, so it
survives the shards' `_small_info`) but logged only combat/*_rate_last100. `CombatMetrics` keeps ppo.py's state
(100-game windows, a 500-game outcome window, an EMA over games with alpha 2/101) and returns the same keys. The
one difference is cadence: ppo.py logs on each env step on which a game finished, ragged once per rollout, so the
per-step keys (combat/{o}_rate, combat/episode_end_potential) are means over the rollout's finished games.

Not ported: research/* and tactical_mistakes/*, which only the Java Tribes env produces (a polybots ppo.py run
logs them as constant 0), and combat_tech_turn/*, which polybots never emits.
"""
from __future__ import annotations

import math
import os
from collections import deque
from typing import Dict, Iterable

import numpy as np

OUTCOMES = ("win", "loss", "timeout")
ALPHA = 2.0 / 101.0
END_KEYS = ("combat_end_enemy_cities", "combat_end_own_cities", "combat_end_enemy_capitals_held",
            "combat_end_min_unit_dist_to_enemy_capital", "combat_first_contact_tick")


class CombatMetrics:
    def __init__(self):
        self.outcomes = deque(maxlen=100)
        self.potentials = deque(maxlen=100)
        self.returns = deque(maxlen=100)
        self.lengths = deque(maxlen=100)
        self.games = 0
        self.end = {k: deque(maxlen=100) for k in END_KEYS}
        self.dist_by_outcome = {o: deque(maxlen=100) for o in OUTCOMES}
        self.windows: Dict[str, deque] = {}
        self.outcome_500: Dict[str, deque] = {}
        self.ema: Dict[str, float] = {}
        self._rollout_outcomes, self._rollout_potentials = [], []
        self._rollout_returns, self._rollout_lengths = [], []

    def track(self, key: str, value) -> None:
        v = float(value)
        self.windows.setdefault(key, deque(maxlen=100)).append(v)
        self.ema[key] = v if key not in self.ema else (1.0 - ALPHA) * self.ema[key] + ALPHA * v

    def add_episode(self, ret: float, length: int) -> None:
        """One finished learner episode from the rollout rows (raw reward sum, learner decisions)."""
        self._rollout_returns.append(float(ret))
        self._rollout_lengths.append(int(length))
        self.returns.append(float(ret))
        self.lengths.append(int(length))

    def add_game(self, info: dict) -> bool:
        """One finished game's final info; False (ignored) if it has no win/loss/timeout outcome."""
        if not isinstance(info, dict):
            return False
        o = info.get("combat_outcome")
        if o not in OUTCOMES:
            return False
        self.games += 1
        self.outcomes.append(o)
        self._rollout_outcomes.append(o)
        if info.get("combat_potential") is not None:
            p = float(info["combat_potential"])
            self.potentials.append(p)
            self._rollout_potentials.append(p)
        if info.get("combat_end_enemy_cities") is not None:
            for k in END_KEYS:
                self.end[k].append(float(info.get(k, -1)))
            dist = float(info.get("combat_end_min_unit_dist_to_enemy_capital", -1))
            if dist >= 0:
                self.dist_by_outcome[o].append(dist)
        for x in OUTCOMES:
            self.track(f"outcome/{x}_rate", float(o == x))
            self.outcome_500.setdefault(x, deque(maxlen=500)).append(float(o == x))
        for k, v in info.items():
            if k.startswith("combat_end_raw_") and isinstance(v, (int, float)) and not isinstance(v, bool):
                self.track("end_raw/" + k[len("combat_end_raw_"):], v)
        comps = {k[len("combat_end_component_"):]: float(v) for k, v in info.items()
                 if k.startswith("combat_end_component_") and isinstance(v, (int, float))}
        if comps:
            total_abs = sum(abs(v) for v in comps.values())
            for name, v in comps.items():
                self.track(f"reward_component/{name}", v)
                self.track(f"reward_share/{name}", abs(v) / total_abs if total_abs > 0 else 0.0)
            self.track("reward_component/total", sum(comps.values()))
        return True

    def add_games(self, final_infos: Iterable) -> int:
        """RaggedBatch.final_infos: (slot, info) pairs."""
        return sum(int(self.add_game(info)) for _slot, info in final_infos)

    def scalars(self) -> Dict[str, float]:
        """This rollout's scalars (ppo.py's key names); clears the per-rollout lists."""
        out: Dict[str, float] = {}
        ro, rp = self._rollout_outcomes, self._rollout_potentials
        if self._rollout_returns:
            out["charts/episodic_return"] = float(np.mean(self._rollout_returns))
            out["charts/episodic_length"] = float(np.mean(self._rollout_lengths))
        if self.returns:
            out["charts/episodic_return_last100"] = float(np.mean(self.returns))
            out["charts/episodic_length_last100"] = float(np.mean(self.lengths))
        if ro:
            for x in OUTCOMES:
                out[f"combat/{x}_rate"] = ro.count(x) / len(ro)
        if rp:
            out["combat/episode_end_potential"] = float(np.mean(rp))
        if ro:  # as ppo.py: the windowed keys only on a rollout in which a game finished
            for x in OUTCOMES:
                out[f"combat/{x}_rate_last100"] = self.outcomes.count(x) / len(self.outcomes)
            if self.potentials:
                out["combat/episode_end_potential_last100"] = float(np.mean(self.potentials))
            out["combat/games_completed"] = float(self.games)
            for x, w in self.outcome_500.items():
                out[f"combat_outcome/{x}_rate_last500"] = float(np.mean(w))
            for k, w in self.windows.items():
                out[f"combat_{k}_last100"] = float(np.mean(w))
                out[f"combat_{k}_ema"] = self.ema[k]
            for x, d in self.dist_by_outcome.items():
                if d:
                    out[f"combat/{x}_min_dist_to_enemy_capital_last100"] = float(np.mean(d))
            if self.dist_by_outcome["timeout"]:
                out["combat/timeout_within_1_tile_of_enemy_capital_rate_last100"] = float(
                    np.mean([d <= 1 for d in self.dist_by_outcome["timeout"]]))
            contact = self.end["combat_first_contact_tick"]
            if contact:
                for k in END_KEYS[:4]:
                    vals = [v for v in self.end[k] if v >= 0]
                    if vals:
                        out[f"combat/{k[len('combat_'):]}_last100"] = float(np.mean(vals))
                out["combat/enemy_contact_rate_last100"] = float(np.mean([v >= 0 for v in contact]))
                seen = [v for v in contact if v >= 0]
                if seen:
                    out["combat/first_contact_tick_last100"] = float(np.mean(seen))
        self._rollout_outcomes, self._rollout_potentials = [], []
        self._rollout_returns, self._rollout_lengths = [], []
        return out


ELO_ANCHORS_ENV = "POLYVISION_ELO_ANCHORS"
ELO_SCORES = {"win": 1.0, "timeout": 0.5, "loss": 0.0}  # as tools/league_ladder.py


def parse_elo_anchors(spec: str) -> Dict[str, float]:
    """"opp=rating,opp=rating" -> {opp: rating}; opp is a league opponent name (combat_league_opponent)."""
    out: Dict[str, float] = {}
    for part in (spec or "").split(","):
        if "=" in part:
            name, rating = part.rsplit("=", 1)
            if name.strip():
                out[name.strip()] = float(rating)
    return out


def _elo_rows(games, prior_games: float = 1.0, fixed_ratings=None):
    """[(anchor rating, score + virtual draws' points, games + virtual draws)] per anchor rating. fixed_ratings None:
    `prior_games` virtual draws against each rating seen (CHANGELOG 179). Otherwise (CHANGELOG 228, snapshot anchors)
    each rating in fixed_ratings keeps its `prior_games`, and the other ratings (the snapshots) share one prior of
    `prior_games` draws split evenly, so the prior does not grow with the number of rated snapshots in the window."""
    by: Dict[float, list] = {}
    for rating, score in games:
        by.setdefault(float(rating), []).append(float(score))
    fixed = None if fixed_ratings is None else {float(r) for r in fixed_ratings}
    n_pooled = 0 if fixed is None else sum(1 for r in by if r not in fixed)
    rows = []
    for r, s in by.items():
        p = prior_games if fixed is None or r in fixed else prior_games / n_pooled
        rows.append((r, sum(s) + p / 2, len(s) + p))
    return rows


def elo_from_games(games, prior_games: float = 1.0, fixed_ratings=None) -> float:
    """Maximum-likelihood Elo of one player from (anchor_rating, score) games against fixed-rating anchors,
    with `prior_games` virtual draws against each anchor seen (keeps a perfect record finite), as
    league_ladder.fit_bt's prior (fixed_ratings: see _elo_rows). Solved by bisection on the score equation (monotone
    in the rating)."""
    rows = _elo_rows(games, prior_games, fixed_ratings)
    if not rows:
        return float("nan")

    def excess(x):  # actual score minus expected score; decreasing in x
        return sum(w - n / (1.0 + 10 ** ((r - x) / 400.0)) for r, w, n in rows)

    lo, hi = min(r for r, _w, _n in rows) - 1500.0, max(r for r, _w, _n in rows) + 1500.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if excess(mid) > 0 else (lo, mid)
    return (lo + hi) / 2


def elo_fit(games, prior_games: float = 1.0, fixed_ratings=None):
    """(elo_from_games estimate, its standard error) (CHANGELOG 228). The error is 1 / sqrt(Fisher information) at the
    MLE: sum over anchors of (n + prior draws) * p * (1 - p) * (ln 10 / 400)^2, p the expected score against that
    anchor, with the same virtual draws as the estimate (fixed_ratings: see _elo_rows). (nan, nan) without games."""
    est = elo_from_games(games, prior_games, fixed_ratings)
    if not math.isfinite(est):
        return float("nan"), float("nan")
    info = 0.0
    for r, _w, n in _elo_rows(games, prior_games, fixed_ratings):
        p = 1.0 / (1.0 + 10 ** ((r - est) / 400.0))
        info += n * p * (1.0 - p)
    info *= (math.log(10.0) / 400.0) ** 2
    return est, (1.0 / math.sqrt(info) if info > 0 else float("inf"))


# --- CHANGELOG 228 (all opt-in): snapshot anchors, a step-bounded window, uncertainty and splits ------------------------
ELO_SNAPSHOT_ANCHORS_ENV = "POLYVISION_ELO_SNAPSHOT_ANCHORS"  # 1: rated pool snapshots are anchors too
ELO_SNAPSHOT_DIR_ENV = "POLYVISION_ELO_SNAPSHOT_DIR"  # the pool folder (default <POLYVISION_LEAGUE_ROOT>/pool)
ELO_SNAPSHOT_RELOAD_ENV = "POLYVISION_ELO_SNAPSHOT_RELOAD"  # rollouts between rescans of the rating sidecars (10)
ELO_SNAPSHOT_MIN_GAMES_ENV = "POLYVISION_ELO_SNAPSHOT_MIN_GAMES"  # games in the window before a publish is rated (20)
ELO_WINDOW_STEPS_ENV = "POLYVISION_ELO_WINDOW_STEPS"  # K > 0: games older than K steps behind the newest are dropped
ELO_DETAIL_ENV = "POLYVISION_ELO_DETAIL"  # 1: elo/ci95_*, per-anchor win/timeout/loss rates, elo_split/*
ELO_RATING_SUFFIX = ".elo.json"  # <pool>/<snapshot stem>.elo.json: the snapshot's frozen rating
ELO_SPLIT_MIN_GAMES = 20  # an elo_split/<name> estimate needs this many champion games in the window
OUMAJI_TRIBE = 10


def snapshot_rating_path(snapshot_path: str) -> str:
    """<dir>/<stem>.elo.json beside <dir>/<stem>.cleanrl_model (never matches a *.cleanrl_model* glob)."""
    stem = os.path.basename(snapshot_path)
    if stem.endswith(".cleanrl_model"):
        stem = stem[: -len(".cleanrl_model")]
    return os.path.join(os.path.dirname(snapshot_path), stem + ELO_RATING_SUFFIX)


def write_snapshot_rating(snapshot_path: str, rating: float, **extra) -> "str | None":
    """Write a snapshot's frozen rating to its own sidecar (temporary file + os.replace: a reader sees the old file
    or the new one, and each snapshot is written by the one role that published it, so the three roles never need a
    lock). Returns the sidecar path, None if the rating is not finite or the write failed (never raises)."""
    import json

    try:
        rating = float(rating)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(rating):
        return None
    path = snapshot_rating_path(snapshot_path)
    try:
        tmp = f"{path}.tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(dict(extra, rating=rating), f, sort_keys=True)
        os.replace(tmp, path)
    except OSError:
        return None
    return path


def read_snapshot_ratings(pool_dir: str) -> Dict[str, float]:
    """{snapshot stem: frozen rating} from the pool's *.elo.json sidecars (unreadable or non-finite ones skipped)."""
    import glob
    import json

    out: Dict[str, float] = {}
    for p in glob.glob(os.path.join(pool_dir, "*" + ELO_RATING_SUFFIX)):
        try:
            with open(p, encoding="utf-8") as f:
                r = float(json.load(f)["rating"])
        except (OSError, ValueError, TypeError, KeyError):
            continue
        if math.isfinite(r):
            out[os.path.basename(p)[: -len(ELO_RATING_SUFFIX)]] = r
    return out


SELF_CHECKPOINT_PREFIX = "model_checkpoint_"


def snapshot_stem(label, pool_dir: str, self_alias: "str | None" = None) -> "str | None":
    """The pool snapshot a combat_league_opponent label names, or None. combat_selfplay labels a pool file
    '<pool folder name>/<stem>' (e.g. 'pool/main_250000', 'pool/mexp_c3'); 'self/<stem>' (the role's own run folder),
    'main/latest' (main's live weights, the main exploiter's target), the champion and the simple bot are not pool
    snapshots, and 'latest' never is (current weights: an uninformative anchor). With `self_alias` (main: 'main'),
    'self/model_checkpoint_<N>' names '<self_alias>_<N>', the pool copy main publishes of its weights at step N."""
    if label is None or not pool_dir:
        return None
    head, _, stem = str(label).rpartition("/")
    if self_alias and head == "self" and stem.startswith(SELF_CHECKPOINT_PREFIX):
        n = stem[len(SELF_CHECKPOINT_PREFIX):]
        return f"{self_alias}_{n}" if n.isdigit() else None
    if not stem or stem == "latest" or head != os.path.basename(os.path.normpath(pool_dir)):
        return None
    return stem


def _game_int(info: dict, *keys):
    for k in keys:
        v = info.get(k)
        if v is None or isinstance(v, bool):
            continue
        try:
            return int(v)
        except (TypeError, ValueError):
            continue
    return None


class EloTracker:
    """Running Elo of the learner (CHANGELOG 179) from its training games against league opponents whose ratings
    are fixed (POLYVISION_ELO_ANCHORS, e.g. the champion at 1000 and ladder-rated frozen checkpoints). Keeps the
    last `window` games against each anchor and returns elo/estimate (MLE, see elo_from_games), elo/score_<opp>
    and elo/games_<opp>. Training games sample actions, so the estimate is a diagnostic below an argmax ladder.

    CHANGELOG 228 (each off unless given): `snapshot_dir` (POLYVISION_ELO_SNAPSHOT_ANCHORS=1): pool snapshots with a
    rating sidecar (write_snapshot_rating, written when a role publishes) are anchors at that frozen rating, with
    their own `window`-game windows; the fixed anchors win a name clash and keep the scale. `window_steps` (> 0): a
    game more than that many steps behind the newest game is dropped (the maxlen caps stay). `detail`: elo/ci95_low
    and _high, elo/{win,timeout,loss}_rate_<opp> and elo_split/* over the fixed-anchor games. The fixed anchors keep
    one prior each and the snapshots share one (_elo_rows), so many lightly played snapshots do not shrink the
    estimate. `self_alias` (main): its games against its own checkpoints count against the pool copy (snapshot_stem).
    reset_windows() empties every window (an exploiter's weight reset)."""

    def __init__(self, anchors: Dict[str, float], window: int = 300, window_steps: int = 0,
                 snapshot_dir: "str | None" = None, snapshot_reload: int = 10, snapshot_min_games: int = 20,
                 detail: bool = False, self_alias: "str | None" = None):
        self.anchors = dict(anchors)
        self.window = int(window)
        # fixed-anchor games: (score, step, board size, learner seat, learner tribe id); step etc. None when unknown
        self.games = {name: deque(maxlen=self.window) for name in self.anchors}
        # CHANGELOG 223: games against the anchors per learner tribe (polybots_learner_tribe), as (rating, score, step)
        self.tribe_games: Dict[str, deque] = {}
        self.added = 0
        self.window_steps = max(0, int(window_steps or 0))
        self.snapshot_dir = snapshot_dir or None
        self.snapshot_reload = max(1, int(snapshot_reload))
        self.snapshot_min_games = max(0, int(snapshot_min_games))
        self.detail = bool(detail)
        self.snapshot_ratings: Dict[str, float] = {}
        self.snapshot_games: Dict[str, deque] = {}  # stem -> (frozen rating, score, step)
        self.latest_step = None
        self._adds = 0
        self.self_alias = self_alias or None

    @staticmethod
    def from_env(environ=None, pool_dir: "str | None" = None, self_alias: "str | None" = None) -> "EloTracker | None":
        env = environ if environ is not None else os.environ
        anchors = parse_elo_anchors(env.get(ELO_ANCHORS_ENV, ""))
        if not anchors:  # the fixed anchors are the scale: nothing without them
            return None
        snap = None
        if str(env.get(ELO_SNAPSHOT_ANCHORS_ENV, "") or "").strip() == "1":
            root = str(env.get("POLYVISION_LEAGUE_ROOT", "") or "").strip()
            snap = (str(env.get(ELO_SNAPSHOT_DIR_ENV, "") or "").strip() or pool_dir
                    or (os.path.join(root, "pool") if root else None))
            if not snap:
                print(f"[ELO] warning: {ELO_SNAPSHOT_ANCHORS_ENV}=1 without a pool folder (set {ELO_SNAPSHOT_DIR_ENV} "
                      "or run as a league role): snapshot anchors off", flush=True)
        return EloTracker(anchors, window_steps=int(env.get(ELO_WINDOW_STEPS_ENV) or 0), snapshot_dir=snap,
                          snapshot_reload=int(env.get(ELO_SNAPSHOT_RELOAD_ENV) or 10),
                          snapshot_min_games=int(env.get(ELO_SNAPSHOT_MIN_GAMES_ENV) or 20),
                          detail=str(env.get(ELO_DETAIL_ENV, "") or "").strip() == "1",
                          self_alias=self_alias if snap else None)

    def reload_ratings(self) -> int:
        """Rescan the pool's rating sidecars; returns how many snapshots are rated."""
        if self.snapshot_dir:
            self.snapshot_ratings = read_snapshot_ratings(self.snapshot_dir)
        return len(self.snapshot_ratings)

    def add(self, final_infos: Iterable, step=None) -> int:
        """Score the finished games (RaggedBatch.final_infos); `step` (the global step) dates them for window_steps."""
        if self.snapshot_dir and self._adds % self.snapshot_reload == 0:
            self.reload_ratings()
        self._adds += 1
        step = None if step is None else int(step)
        n = 0
        for _slot, info in final_infos:
            if not isinstance(info, dict):
                continue
            opp, outcome = info.get("combat_league_opponent"), info.get("combat_outcome")
            if opp is None or outcome not in ELO_SCORES:
                continue
            opp, score = str(opp), ELO_SCORES[outcome]
            tribe_id = _game_int(info, "polybots_learner_tribe")
            if opp in self.games:
                rating = float(self.anchors[opp])
                self.games[opp].append((score, step, _game_int(info, "polybots_board_size"),
                                        _game_int(info, "polybots_learner_seat", "combat_end_raw_learner_seat"),
                                        tribe_id))
            else:
                stem = snapshot_stem(opp, self.snapshot_dir, self.self_alias) if self.snapshot_dir else None
                if stem is None or stem not in self.snapshot_ratings:
                    continue  # not an anchor, or a snapshot nobody rated
                rating = float(self.snapshot_ratings[stem])
                self.snapshot_games.setdefault(stem, deque(maxlen=self.window)).append((rating, score, step))
            tribe = tribe_label(info.get("polybots_learner_tribe"))
            if tribe is not None:
                self.tribe_games.setdefault(tribe, deque(maxlen=self.window)).append((rating, score, step))
            n += 1
        if step is not None:
            self.latest_step = step if self.latest_step is None else max(self.latest_step, step)
        self._prune()
        self.added += n
        return n

    def _windows(self):
        """(deque, index of the step in its records) for every window."""
        yield from ((d, 1) for d in self.games.values())
        yield from ((d, 2) for d in self.snapshot_games.values())
        yield from ((d, 2) for d in self.tribe_games.values())

    def _prune(self) -> None:
        if self.window_steps <= 0 or self.latest_step is None:
            return
        cutoff = self.latest_step - self.window_steps
        for d, i in self._windows():  # every window is in step order (games arrive with non-decreasing steps)
            while d and d[0][i] is not None and d[0][i] < cutoff:
                d.popleft()
        for stem in [s for s, d in self.snapshot_games.items() if not d]:
            del self.snapshot_games[stem]

    def reset_windows(self) -> None:
        """Forget every game in the windows (CHANGELOG 228): after an exploiter's weights reset, the old agent's
        games must not enter the rating of the next snapshot it publishes. The step clock is kept."""
        for d in self.games.values():
            d.clear()
        self.snapshot_games.clear()
        self.tribe_games.clear()

    def fixed_ratings(self):
        """The ratings that keep a prior each (elo_fit's fixed_ratings); None (every rating) without snapshots."""
        return [float(r) for r in self.anchors.values()] if self.snapshot_dir else None

    def fixed_pairs(self):
        return [(float(self.anchors[o]), r[0]) for o, d in self.games.items() for r in d]

    def snapshot_pairs(self):
        return [(r[0], r[1]) for d in self.snapshot_games.values() for r in d]

    def scalars(self) -> Dict[str, float]:
        if not self.added:
            return {}
        fixed = self.fixed_pairs()
        snaps = self.snapshot_pairs()
        games = fixed + snaps
        est, se = elo_fit(games, fixed_ratings=self.fixed_ratings())
        out = {"elo/estimate": est, "elo/games_in_window": float(len(games))}
        for o, d in self.games.items():
            short = o.split("/")[0]
            if d:
                scores = [r[0] for r in d]
                out[f"elo/score_{short}"] = float(np.mean(scores))
                if self.detail:  # CHANGELOG 228: the 0.5-scored score split into its outcomes
                    for x, v in ELO_SCORES.items():
                        out[f"elo/{x}_rate_{short}"] = float(np.mean([s == v for s in scores]))
            out[f"elo/games_{short}"] = float(len(d))
        if self.detail and math.isfinite(est) and math.isfinite(se):
            out["elo/ci95_low"], out["elo/ci95_high"] = est - 1.96 * se, est + 1.96 * se
        if self.snapshot_dir:  # CHANGELOG 228: the snapshot games and the fixed-anchor-only estimate beside it
            out["elo/games_snapshots"] = float(len(snaps))
            out["elo/snapshots_rated"] = float(len(self.snapshot_ratings))
            if fixed:
                out["elo/estimate_fixed_only"] = elo_from_games(fixed)
        if self.window_steps > 0:
            steps = [d[0][i] for d, i in self._windows() if d and d[0][i] is not None]
            if steps:
                out["elo/window_oldest_step"] = float(min(steps))
        if self.detail:
            out.update(self.split_scalars())
        if len(self.tribe_games) > 1:  # a tribe mix: one estimate per learner tribe (one tribe = elo/estimate)
            for tribe, d in sorted(self.tribe_games.items()):
                if len(d) >= ELO_TRIBE_MIN_GAMES:
                    out[f"elo_tribe/{tribe}"] = elo_from_games([(r[0], r[1]) for r in d],
                                                               fixed_ratings=self.fixed_ratings())
                out[f"elo_tribe_games/{tribe}"] = float(len(d))
        return out

    def split_scalars(self) -> Dict[str, float]:
        """elo_split/<name> (at least ELO_SPLIT_MIN_GAMES games) and elo_split_games/<name> over the fixed-anchor
        games: by board size (polybots_board_size, any-size runs), learner seat, and Oumaji vs the other tribes."""
        splits: Dict[str, list] = {}
        for o, d in self.games.items():
            rating = float(self.anchors[o])
            for score, _step, size, seat, tribe in d:
                names = []
                if size is not None:
                    names.append(f"size{size}")
                if seat is not None:
                    names.append(f"seat{seat}")
                if tribe is not None:
                    names.append("oumaji" if tribe == OUMAJI_TRIBE else "non_oumaji")
                for name in names:
                    splits.setdefault(name, []).append((rating, score))
        out: Dict[str, float] = {}
        for name, g in sorted(splits.items()):
            if len(g) >= ELO_SPLIT_MIN_GAMES:
                out[f"elo_split/{name}"] = elo_from_games(g)
            out[f"elo_split_games/{name}"] = float(len(g))
        return out

    def publish_rating(self, snapshot_path: str, step=None, role=None) -> "str | None":
        """With snapshot anchors on: freeze the current elo/estimate as the rating of the snapshot just published
        (its sidecar), if the window holds at least snapshot_min_games games. Returns the sidecar path or None."""
        if not self.snapshot_dir:
            return None
        games = self.fixed_pairs() + self.snapshot_pairs()
        if len(games) < max(1, self.snapshot_min_games):
            return None
        est, se = elo_fit(games, fixed_ratings=self.fixed_ratings())
        extra = {"games": len(games), "source": "live"}
        if math.isfinite(se):
            extra["se"] = se
        if step is not None:
            extra["step"] = int(step)
        if role is not None:
            extra["role"] = str(role)
        path = write_snapshot_rating(snapshot_path, est, **extra)
        if path is not None and os.path.abspath(os.path.dirname(path)) == os.path.abspath(self.snapshot_dir):
            self.snapshot_ratings[os.path.basename(path)[: -len(ELO_RATING_SUFFIX)]] = float(est)
        return path


ELO_TRIBE_MIN_GAMES = 20  # an elo_tribe/<tribe> estimate needs this many games in its window


def tribe_label(tribe_id):
    """The learner tribe's name for elo_tribe/<name> (the game's ids, environment_contract.GAME_TRIBE_NAMES), or
    None when the info has none."""
    if tribe_id is None:
        return None
    try:
        tid = int(tribe_id)
    except (TypeError, ValueError):
        return None
    names = {2: "Ai-Mo", 3: "Aquarion", 4: "Bardur", 5: "Elyrion", 6: "Hoodrick", 7: "Imperius", 8: "Kickoo",
             9: "Luxidoor", 10: "Oumaji", 11: "Quetzali", 12: "Vengir", 13: "Xin-xi", 14: "Yadakk", 15: "Zebasi",
             16: "Polaris", 17: "Cymanti"}
    return names.get(tid, f"tribe{tid}")


class WallClock:
    """Training wall-clock time that survives --resume (CHANGELOG 223): the hours of every earlier process of this
    run folder (saved in WALL_CLOCK_FILE after each rollout) plus this process's. Time while no trainer runs (a
    crash before the restart) is not counted. time/wall_hours is the x-axis of the live Elo charts."""

    def __init__(self, path: str, now=None):
        import time

        self.path = path
        self._now = now or time.monotonic
        self.offset_s = 0.0
        self._t0 = self._now()

    def resume(self) -> float:
        """Continue from the saved hours (0 if no file); returns them."""
        import json

        try:
            with open(self.path, encoding="utf-8") as f:
                self.offset_s = max(0.0, float(json.load(f).get("wall_seconds", 0.0)))
        except (OSError, ValueError, TypeError, AttributeError):
            self.offset_s = 0.0
        self._t0 = self._now()
        return self.offset_s / 3600.0

    def seconds(self) -> float:
        return self.offset_s + (self._now() - self._t0)

    def hours(self) -> float:
        return self.seconds() / 3600.0

    def save(self) -> None:
        """Atomic write of the hours so far; never raises."""
        import json
        import os

        try:
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"wall_seconds": self.seconds()}, f)
            os.replace(tmp, self.path)
        except OSError:
            pass


WALL_CLOCK_FILE = "wall_clock.json"


ELO_WINDOW_FILE = "elo_window.json"


def _elo_save(self, path: str) -> None:
    """Write the per-anchor windows (atomic replace), so --resume continues them (CHANGELOG 180). Never raises.
    CHANGELOG 228: the older keys keep their shapes ("games": scores, "tribe_games": [rating, score] pairs); the
    steps and game details go in parallel lists ("game_meta", "tribe_steps"), the snapshot games in
    "snapshot_games" ([rating, score, step]), so an older reader still loads the file."""
    import json
    import os

    try:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"anchors": self.anchors, "games": {o: [r[0] for r in d] for o, d in self.games.items()},
                       "game_meta": {o: [list(r[1:]) for r in d] for o, d in self.games.items()},
                       "tribe_games": {t: [[g[0], g[1]] for g in d] for t, d in self.tribe_games.items()},
                       "tribe_steps": {t: [g[2] for g in d] for t, d in self.tribe_games.items()},
                       "snapshot_games": {s: [list(g) for g in d] for s, d in self.snapshot_games.items()},
                       "latest_step": self.latest_step}, f)
        os.replace(tmp, path)
    except OSError:
        pass


def _opt_int(v):
    try:
        return None if v is None else int(v)
    except (TypeError, ValueError):
        return None


def _elo_load(self, path: str, step=None) -> int:
    """Refill the windows from _elo_save's file (anchors present in both); returns the games loaded, 0 if none.
    Games saved without a step (files before CHANGELOG 228) are dated `step` (the resume step), so under
    window_steps they age out window_steps after the resume; without `step` they stay undated (never step-pruned).
    A saved step past `step` (the file is written every rollout, the checkpoint less often) is clamped to it.
    Snapshot games load only when snapshot anchors are on (with the frozen rating they were played at)."""
    import json

    try:
        with open(path, encoding="utf-8") as f:
            saved = json.load(f)
    except (OSError, ValueError):
        return 0
    step = _opt_int(step)

    def date(x):  # a saved step past the resume step (the file is newer than the checkpoint) becomes the resume step
        x = _opt_int(x)
        return step if x is None else (min(x, step) if step is not None else x)

    n = 0
    metas = saved.get("game_meta") or {}
    for o, scores in (saved.get("games") or {}).items():
        if o not in self.games:
            continue
        meta = metas.get(o)
        if not isinstance(meta, list) or len(meta) != len(scores):
            meta = [[step, None, None, None]] * len(scores)
        for s, m in zip(scores, meta):
            m = (list(m) + [None] * 4)[:4]
            self.games[o].append((float(s), date(m[0]),
                                  _opt_int(m[1]), _opt_int(m[2]), _opt_int(m[3])))
        n += len(scores)
    for s, games in (saved.get("snapshot_games") or {}).items() if self.snapshot_dir else ():
        try:
            rows = [(float(g[0]), float(g[1]), date(g[2] if len(g) > 2 else None)) for g in games]
        except (TypeError, ValueError, IndexError):
            continue
        self.snapshot_games.setdefault(str(s), deque(maxlen=self.window)).extend(rows)
        n += len(rows)
    tsteps = saved.get("tribe_steps") or {}
    ratings = set(float(v) for v in self.anchors.values())
    for t, games in (saved.get("tribe_games") or {}).items():  # CHANGELOG 223 (absent in older files)
        try:
            pairs = [(float(g[0]), float(g[1])) for g in games]
        except (TypeError, ValueError, IndexError):
            continue
        st = tsteps.get(t)
        if not isinstance(st, list) or len(st) != len(pairs):
            st = [step] * len(pairs)
        rows = [(r, sc, date(x)) for (r, sc), x in zip(pairs, st)]
        if not self.snapshot_dir:  # games against a dropped or re-rated anchor are left out
            rows = [g for g in rows if g[0] in ratings]
        if rows:
            self.tribe_games.setdefault(str(t), deque(maxlen=self.window)).extend(rows)
    latest = step if step is not None else _opt_int(saved.get("latest_step"))
    if latest is not None:
        self.latest_step = latest if self.latest_step is None else max(self.latest_step, latest)
    self._prune()
    if self.snapshot_dir:
        self.reload_ratings()
    self.added += n
    return n


EloTracker.save = _elo_save
EloTracker.load = _elo_load


# --- CHANGELOG 229 (opt-in): Elo change per wall-clock hour ------------------------------------------------------------
ELO_RATE_HOURS_ENV = "POLYVISION_ELO_RATE_HOURS"  # H > 0: log elo/per_hour (slope over the last H wall hours)
ELO_RATE_FILE = "elo_rate.json"
ELO_RATE_MIN_SPAN = 0.25  # hours of samples a rate needs (the trailing slope also needs H/4)
ELO_RATE_MAX_SAMPLES = 20000


class EloRate:
    """How fast the training Elo moves with wall-clock time (CHANGELOG 229). Fed (time/wall_hours, elo/estimate) after
    every Elo update; wall hours survive --resume (WallClock), and so do the samples (save/load, ELO_RATE_FILE).
    Logs elo/per_hour: least-squares slope of the estimate over the last `hours` wall hours (needs >= 3 samples
    spanning at least max(ELO_RATE_MIN_SPAN, hours/4)); elo/per_hour_since_start: (latest - first estimate) / hours
    between them; elo/change_since_start. A diagnostic: the estimate itself is a windowed training-game MLE."""

    def __init__(self, hours: float):
        self.hours = float(hours)
        self.samples: deque = deque(maxlen=ELO_RATE_MAX_SAMPLES)
        self.first = None  # (hours, estimate) of the first sample ever (kept across resume and pruning)

    @staticmethod
    def from_env(environ=None) -> "EloRate | None":
        try:
            h = float((environ if environ is not None else os.environ).get(ELO_RATE_HOURS_ENV, "") or 0)
        except ValueError:
            return None
        return EloRate(h) if h > 0 and math.isfinite(h) else None

    def add(self, wall_hours: float, estimate: float) -> None:
        h, e = float(wall_hours), float(estimate)
        if not (math.isfinite(h) and math.isfinite(e)):
            return
        if self.samples and h < self.samples[-1][0]:  # a clock that went back (a lost wall_clock.json): start over
            self.samples.clear()
            self.first = None
        if self.first is None:
            self.first = (h, e)
        self.samples.append((h, e))
        while self.samples and self.samples[0][0] < h - self.hours:
            self.samples.popleft()

    def scalars(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        if not self.samples:
            return out
        h1, e1 = self.samples[-1]
        if self.first is not None:
            h0, e0 = self.first
            out["elo/change_since_start"] = e1 - e0
            if h1 - h0 >= ELO_RATE_MIN_SPAN:
                out["elo/per_hour_since_start"] = (e1 - e0) / (h1 - h0)
        xs = [s[0] for s in self.samples]
        if len(xs) >= 3 and xs[-1] - xs[0] >= max(ELO_RATE_MIN_SPAN, self.hours / 4):
            ys = [s[1] for s in self.samples]
            mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
            sxx = sum((x - mx) ** 2 for x in xs)
            if sxx > 0:
                out["elo/per_hour"] = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
        return out

    def save(self, path: str) -> None:
        """Atomic write of the samples and the first sample; never raises."""
        import json

        try:
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"hours": self.hours, "first": self.first, "samples": [list(s) for s in self.samples]}, f)
            os.replace(tmp, path)
        except OSError:
            pass

    def load(self, path: str) -> int:
        """Refill from save()'s file; returns the samples loaded (0 if none or unreadable)."""
        import json

        try:
            with open(path, encoding="utf-8") as f:
                saved = json.load(f)
            first = saved.get("first")
            samples = [(float(h), float(e)) for h, e in saved.get("samples") or []]
            first = (float(first[0]), float(first[1])) if first else None
        except (OSError, ValueError, TypeError, AttributeError, IndexError):
            return 0
        self.first = first
        for h, e in samples:
            self.add(h, e)
        if self.first is None and self.samples:
            self.first = self.samples[0]
        return len(samples)
