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


def elo_from_games(games, prior_games: float = 1.0) -> float:
    """Maximum-likelihood Elo of one player from (anchor_rating, score) games against fixed-rating anchors,
    with `prior_games` virtual draws against each anchor seen (keeps a perfect record finite), as
    league_ladder.fit_bt's prior. Solved by bisection on the score equation (monotone in the rating)."""
    by: Dict[float, list] = {}
    for rating, score in games:
        by.setdefault(float(rating), []).append(float(score))
    if not by:
        return float("nan")
    rows = [(r, sum(s) + prior_games / 2, len(s) + prior_games) for r, s in by.items()]

    def excess(x):  # actual score minus expected score; decreasing in x
        return sum(w - n / (1.0 + 10 ** ((r - x) / 400.0)) for r, w, n in rows)

    lo, hi = min(by) - 1500.0, max(by) + 1500.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if excess(mid) > 0 else (lo, mid)
    return (lo + hi) / 2


class EloTracker:
    """Running Elo of the learner (CHANGELOG 179) from its training games against league opponents whose ratings
    are fixed (POLYVISION_ELO_ANCHORS, e.g. the champion at 1000 and ladder-rated frozen checkpoints). Keeps the
    last `window` games against each anchor and returns elo/estimate (MLE, see elo_from_games), elo/score_<opp>
    and elo/games_<opp>. Training games sample actions, so the estimate is a diagnostic below an argmax ladder."""

    def __init__(self, anchors: Dict[str, float], window: int = 300):
        self.anchors = dict(anchors)
        self.window = int(window)
        self.games = {name: deque(maxlen=self.window) for name in self.anchors}
        # CHANGELOG 223: games against the anchors per learner tribe (polybots_learner_tribe), as (rating, score)
        self.tribe_games: Dict[str, deque] = {}
        self.added = 0

    @staticmethod
    def from_env(environ=None) -> "EloTracker | None":
        import os

        anchors = parse_elo_anchors((environ if environ is not None else os.environ).get(ELO_ANCHORS_ENV, ""))
        return EloTracker(anchors) if anchors else None

    def add(self, final_infos: Iterable) -> int:
        n = 0
        for _slot, info in final_infos:
            if not isinstance(info, dict):
                continue
            opp, outcome = info.get("combat_league_opponent"), info.get("combat_outcome")
            if opp is None or outcome not in ELO_SCORES:
                continue
            opp = str(opp)
            if opp in self.games:
                self.games[opp].append(ELO_SCORES[outcome])
                tribe = tribe_label(info.get("polybots_learner_tribe"))
                if tribe is not None:
                    self.tribe_games.setdefault(tribe, deque(maxlen=self.window)).append(
                        (float(self.anchors[opp]), ELO_SCORES[outcome]))
                n += 1
        self.added += n
        return n

    def scalars(self) -> Dict[str, float]:
        if not self.added:
            return {}
        games = [(self.anchors[o], s) for o, d in self.games.items() for s in d]
        out = {"elo/estimate": elo_from_games(games), "elo/games_in_window": float(len(games))}
        for o, d in self.games.items():
            short = o.split("/")[0]
            if d:
                out[f"elo/score_{short}"] = float(np.mean(d))
            out[f"elo/games_{short}"] = float(len(d))
        if len(self.tribe_games) > 1:  # a tribe mix: one estimate per learner tribe (one tribe = elo/estimate)
            for tribe, d in sorted(self.tribe_games.items()):
                if len(d) >= ELO_TRIBE_MIN_GAMES:
                    out[f"elo_tribe/{tribe}"] = elo_from_games(list(d))
                out[f"elo_tribe_games/{tribe}"] = float(len(d))
        return out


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
    """Write the per-anchor windows (atomic replace), so --resume continues them (CHANGELOG 180). Never raises."""
    import json
    import os

    try:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"anchors": self.anchors, "games": {o: list(d) for o, d in self.games.items()},
                       "tribe_games": {t: [list(g) for g in d] for t, d in self.tribe_games.items()}}, f)
        os.replace(tmp, path)
    except OSError:
        pass


def _elo_load(self, path: str) -> int:
    """Refill the windows from _elo_save's file (anchors present in both); returns the games loaded, 0 if none."""
    import json

    try:
        with open(path, encoding="utf-8") as f:
            saved = json.load(f)
    except (OSError, ValueError):
        return 0
    n = 0
    for o, scores in (saved.get("games") or {}).items():
        if o in self.games:
            self.games[o].extend(float(s) for s in scores)
            n += len(scores)
    for t, games in (saved.get("tribe_games") or {}).items():  # CHANGELOG 223 (absent in older files)
        try:
            pairs = [(float(r), float(sc)) for r, sc in games]
        except (TypeError, ValueError):
            continue
        ratings = set(float(v) for v in self.anchors.values())
        pairs = [g for g in pairs if g[0] in ratings]  # games against a dropped or re-rated anchor are left out
        self.tribe_games.setdefault(str(t), deque(maxlen=self.window)).extend(pairs)
    self.added += n
    return n


EloTracker.save = _elo_save
EloTracker.load = _elo_load
