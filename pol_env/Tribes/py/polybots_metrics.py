"""Per-game metrics of polybots training games, for W&B (opt-in: POLYVISION_POLYBOTS_METRICS=1, default off).

Training-time companion of tools/coach_metrics.py (CHANGELOG 121), which stays the evaluation tool. This module
skips its threat maps (too slow for every training step) and counts what the env already sees:

- each move either seat plays (EngineGame.play), read before it is applied: its kind, option and price, and for an
  Attack the two unit kinds and the engine's attack preview (tools/arena_bot.attack_outcome);
- the mover's own view at each END_TURN (stars, city levels, units, explored share), and at its first move of a
  turn (stars after income);
- the step info at the end of the game (outcome, turns).

Nothing is copied and nothing the env, the reward or the policy reads is changed. The totals go into the info of
the game's last step as "pbm/<name>" floats (learner seat; "pbm/opp_<name>" are the opponent's totals). ppo.py
averages them over the games that finished in each iteration and logs them as "metrics/<name>".

    metrics = install(env)          # PolybotsCombatEnv.__init__; None (and the env untouched) when off

A metrics error never stops training: it is printed once, and that game's metrics are dropped ("pbm/failed").

Economy by game stage: for each turn bucket (TURN_BUCKETS: turns 1-5, 6-10, 11-15, 16-20, 21-30, 31+) the learner's
mean over its turns in that bucket of the stars held at END_TURN ("stage/stars_end_<b>"), the stars spent in the
turn ("stage/spent_<b>"), the share of the turn's stars it spent ("stage/spend_share_<b>": spent / (spent + held at
the end)) and its income ("stage/income_<b>": stars at the turn's first move minus stars at the last END_TURN; from
turn 2). A game only has the buckets it reached, and ppo.py's IntervalMeans averages "stage/" keys over the games
that have them (not counting a missing bucket as 0), so a late bucket is the mean over the long games only and is
left out of an iteration where no game reached it. "reached_<b>" (1 in every game that reached the bucket, missing
counts as 0) is the share of games that got there. "turns_max" / "opp_turns_max" are the longest game of the
iteration; "opp_turns" are the opponent's turns ended. With a timeout, "trunc/<reason>" is 1 (the env's
truncation_reason: turn_limit, max_decisions, action_limit, engine_stopped).

Damage is in shown health (a full warrior has 10). Splash, explosions and poison are not attacks and are not
counted. Conversions (a mind bender's attack) count as attacks with no damage, and in "converts".
"""

from __future__ import annotations

import os
from collections import defaultdict
from typing import Dict, Optional

import numpy as np

from tools import arena_bot as ab
from tools.coach_metrics import MONUMENT_IMPROVEMENTS, own_cities

ENV_VAR = "POLYVISION_POLYBOTS_METRICS"
INFO_PREFIX = "pbm/"
LOG_PREFIX = "metrics/"
# an explorer from a level-up after we have seen this share of the map counts as "late": the same share as the
# explorer_waste reward's threshold (winter_rewards), so the metric measures what the penalty targets
MAP_REVEALED = float(os.environ.get("POLYVISION_COMBAT_REWARD_EXPLORER_WASTE_THRESHOLD") or 0.85)

UNIT_NAMES = {k: v.lower() for k, v in ab.UNIT_TO_OURS.items()}
UNIT_NAMES.update({1: "explorer", 12: "giant"})  # arena 1 is the scout (explorer); our SUPERUNIT is the Giant
UNIT_GIANT, UNIT_MIND_BENDER = 12, ab.UNIT_MIND_BENDER
REWARD_NAMES = {k: v.lower() for k, v in ab.REWARD_TO_OURS.items()}
REWARD_EXPLORER, REWARD_GIANT = 4, 6
SPEND_CATEGORIES = ("tech", "unit", "build", "road", "monument", "upgrade", "other")
# turn buckets for the economy-by-stage metrics: (name, first turn, last turn), turns counted from 1
TURN_BUCKETS = (("t01_05", 1, 5), ("t06_10", 6, 10), ("t11_15", 11, 15), ("t16_20", 16, 20), ("t21_30", 21, 30),
                ("t31p", 31, 10 ** 9))
STAGE_PREFIX = "stage/"  # IntervalMeans averages these over the games that have them
MAX_KEYS = ("turns", "opp_turns")  # IntervalMeans also logs their largest value of the iteration as <key>_max

_warned = False


def metrics_enabled(environ=None) -> bool:
    env = os.environ if environ is None else environ
    return str(env.get(ENV_VAR, "0")).strip().lower() in ("1", "true", "yes", "on")  # as ppo.py's _env_flag_bool


def unit_name(kind: int) -> str:
    return UNIT_NAMES.get(int(kind), f"kind{int(kind)}")


def _warn(err: Exception):
    global _warned
    if not _warned:
        _warned = True
        print(f"[POLYBOTS] WARNING: polybots metrics failed ({type(err).__name__}: {err}); that game's metrics are "
              "dropped (printed once)", flush=True)


class _Side:
    """One seat's running totals for one game."""

    def __init__(self):
        self.n: Dict[str, float] = defaultdict(float)
        self.stars_start, self.stars_end = [], []
        self.spent_by_turn = []  # stars spent in each ended turn (lines up with stars_end)
        self.spent_now = 0
        self.turn_start = True


class GameMetrics:
    """The bookkeeping of one game. `start(learner_seat)`, then `before_move(turn, index)` for every move of either
    seat before it is played, then `finish(info)` with the last step's info."""

    def __init__(self):
        self.seat = 1
        self.sides = {}
        self.failed = False
        self._cols = None

    def start(self, learner_seat: int):
        self.seat = int(learner_seat)
        self.sides = {"me": _Side(), "opp": _Side()}
        self.failed = False

    def _columns(self, turn):
        if self._cols is None:
            mf, sf = list(turn.names["move_fields"]), list(turn.names["scalar_fields"])
            kinds = {int(v): str(k) for k, v in turn.names["kinds"].items()}
            self._cols = (mf.index("kind"), mf.index("source"), mf.index("target"), mf.index("option"),
                          mf.index("price") if "price" in mf else -1, sf.index("viewer"), sf.index("stars"), kinds)
        return self._cols

    def before_move(self, turn, index: int):
        if self.failed or not self.sides:
            return
        kc, sc, tc, oc, pc, vc, stc, kinds = self._columns(turn)
        moves = np.asarray(turn.moves)
        if not 0 <= int(index) < len(moves):
            return  # EngineGame.play raises for it
        row = moves[int(index)]
        kind, option = kinds.get(int(row[kc]), ""), int(row[oc])
        mover = int(turn.scalars[vc])
        mine = mover == self.seat
        side = self.sides["me" if mine else "opp"]
        n = side.n
        stars = int(turn.scalars[stc])
        if side.turn_start:
            side.stars_start.append(stars)
            side.turn_start = False
        price = int(row[pc]) if pc >= 0 else 0
        if price > 0:
            side.spent_now += price
            n["stars_spent"] += price
            n["stars_spent/" + self._category(kind, option)] += price
        if kind == "EndTurn":
            self._end_turn(turn, side, mover, mine, stars)
        elif kind == "Attack":
            self._attack(turn, index, int(row[sc]), int(row[tc]), mine)
        elif kind == "Train":
            n["units_trained"] += 1
            if mine:
                n["trained/" + unit_name(option)] += 1
            if option == UNIT_GIANT:
                n["giants_trained"] += 1
                n["giants_gained"] += 1
        elif kind == "Research":
            n["techs"] += 1
        elif kind == "Build":
            if option == ab.IMPROVEMENT_ROAD:
                n["roads"] += 1
            elif option in MONUMENT_IMPROVEMENTS:
                n["monuments"] += 1
            else:
                n["buildings"] += 1
        elif kind == "CityReward":
            n["level_ups"] += 1
            if mine:
                n["city_reward/" + REWARD_NAMES.get(option, f"option{option}")] += 1
            if option == REWARD_GIANT:
                n["giants_gained"] += 1
            if option == REWARD_EXPLORER:
                n["explorers"] += 1
                if mine and self._explored(turn) >= MAP_REVEALED:
                    n["explorers_late"] += 1
        elif kind == "Capture":
            n["captures"] += 1

    @staticmethod
    def _category(kind: str, option: int) -> str:
        if kind == "Research":
            return "tech"
        if kind == "Train":
            return "unit"
        if kind == "Upgrade":
            return "upgrade"
        if kind == "Build":
            if option == ab.IMPROVEMENT_ROAD:
                return "road"
            return "monument" if option in MONUMENT_IMPROVEMENTS else "build"
        return "other"

    @staticmethod
    def _explored(turn) -> float:
        return float((ab.planes(turn)["explored"] == 1).mean())

    def _end_turn(self, turn, side: _Side, mover: int, mine: bool, stars: int):
        n = side.n
        side.stars_end.append(stars)
        side.spent_by_turn.append(side.spent_now)
        side.spent_now = 0
        side.turn_start = True
        p = ab.planes(turn)
        levels = own_cities(turn, mover)
        n["cities_max"] = max(n["cities_max"], len(levels))
        n["city_level_max"] = max(n["city_level_max"], max(levels, default=0))
        n["city_levels_sum_end"] = float(sum(levels))
        units = p["unit_owner"] == mover
        n["units_max_alive"] = max(n["units_max_alive"], int(((p["unit_kind"] > 0) & units).sum()))
        n["giants_max_alive"] = max(n["giants_max_alive"], int(((p["unit_kind"] == UNIT_GIANT) & units).sum()))
        if mine:
            n["explored_end"] = float((p["explored"] == 1).mean())
            held = np.isin(p["improvement"], list(MONUMENT_IMPROVEMENTS)) & (p["owner"] == mover)
            n["monuments_held_max"] = max(n["monuments_held_max"], int(held.sum()))

    def _attack(self, turn, index: int, src: int, dst: int, mine: bool):
        if src < 0 or dst < 0:
            return
        p = ab.planes(turn)
        s, d = p.xy(src), p.xy(dst)
        a_kind, d_kind = int(p["unit_kind"][s]), int(p["unit_kind"][d])
        a, b = unit_name(a_kind), unit_name(d_kind)
        att, dfn = (self.sides["me"], self.sides["opp"]) if mine else (self.sides["opp"], self.sides["me"])
        att.n["attacks"] += 1
        pair = ("attack/" if mine else "attacked_by/") + f"{a}_vs_{b}"
        me = self.sides["me"].n
        me[pair + "_n"] += 1
        if a_kind == UNIT_MIND_BENDER:
            att.n["converts"] += 1
            return
        out = ab.attack_outcome(turn, p, int(index), s, d)
        if not out:
            return
        dealt, back = int(out["attack_damage"]), int(out["attack_retaliation"])
        kills, dies = bool(out["attack_kills"]), bool(out["attack_attacker_dies"])
        me[pair + "_dmg"] += dealt
        for side, ours, theirs, given, taken, killed, lost in (
                (att, a, b, dealt, back, kills, dies), (dfn, b, a, back, dealt, dies, kills)):
            n = side.n
            n["dmg_dealt"] += given
            n["dmg_taken"] += taken
            n["kills"] += killed
            n["losses"] += lost
            if side is self.sides["me"]:
                n["dmg_dealt/" + ours] += given
                n["dmg_taken/" + ours] += taken
                n["kills/" + ours] += killed
                n["losses/" + ours] += lost
                if ours == "giant":
                    n["giant_dmg"] += given

    @staticmethod
    def _stages(side: _Side) -> Dict[str, float]:
        """The economy-by-stage means of one side (only the buckets with an ended turn)."""
        out = {}
        ends, spent, starts = side.stars_end, side.spent_by_turn, side.stars_start
        for name, lo, hi in TURN_BUCKETS:
            turns = range(lo - 1, min(hi, len(ends)))  # 0-based indexes of the ended turns in the bucket
            if not len(turns):
                continue
            out["reached_" + name] = 1.0
            e = [float(ends[i]) for i in turns]
            sp = [float(spent[i]) for i in turns]
            out[STAGE_PREFIX + "stars_end_" + name] = float(np.mean(e))
            out[STAGE_PREFIX + "spent_" + name] = float(np.mean(sp))
            out[STAGE_PREFIX + "spend_share_" + name] = float(np.mean([s / (s + h) if s + h > 0 else 0.0
                                                                        for s, h in zip(sp, e)]))
            inc = [float(starts[i] - ends[i - 1]) for i in turns if i >= 1 and i < len(starts)]
            if inc:
                out[STAGE_PREFIX + "income_" + name] = float(np.mean(inc))
        return out

    def finish(self, info: dict, truncation: str = "") -> dict:
        """The game's "pbm/..." fields (all floats). `truncation`: the env's reason for a timeout."""
        if self.failed or not self.sides:
            return {INFO_PREFIX + "failed": 1.0}
        out = {}
        for key, side in self.sides.items():
            pre = INFO_PREFIX + ("" if key == "me" else "opp_")
            n = dict(side.n)
            for name, values in (("stars_start", side.stars_start), ("stars_end", side.stars_end)):
                n[name + "_mean"] = float(np.mean(values)) if values else 0.0
                n[name + "_max"] = float(max(values, default=0))
            if key == "opp":  # totals only for the opponent
                n = {k: v for k, v in n.items() if "/" not in k}
                n["turns"] = float(len(side.stars_end))
            else:
                n.update(self._stages(side))
            out.update({pre + k: float(v) for k, v in n.items()})
        outcome = str(info.get("combat_outcome", ""))
        out.update({INFO_PREFIX + "turns": float(info.get("turn_count", 0)), INFO_PREFIX + "failed": 0.0,
                    INFO_PREFIX + "win": float(outcome == "win"), INFO_PREFIX + "loss": float(outcome == "loss"),
                    INFO_PREFIX + "timeout": float(outcome == "timeout")})
        if outcome == "timeout" and truncation:
            out[INFO_PREFIX + "trunc/" + str(truncation)] = 1.0
        return out


def install(env, environ=None) -> Optional[GameMetrics]:
    """With POLYVISION_POLYBOTS_METRICS on, follow `env` (a PolybotsCombatEnv): wraps env.game.reset/play and
    env.step on the instance. Off: returns None and changes nothing."""
    if not metrics_enabled(environ):
        return None
    m = GameMetrics()
    game, play, reset, step = env.game, env.game.play, env.game.reset, env.step

    def guarded(fn, *args):
        try:
            fn(*args)
        except Exception as err:  # never stop training for a metric
            m.failed = True
            _warn(err)

    def wrapped_reset(*args, **kwargs):
        out = reset(*args, **kwargs)
        guarded(m.start, getattr(env, "learner_seat", 1))
        return out

    def wrapped_play(index):
        if not m.failed:
            guarded(lambda: m.before_move(game.turn(), index))
        return play(index)

    def wrapped_step(action):
        obs, reward, terminated, truncated, info = step(action)
        if terminated or truncated:
            try:
                info.update(m.finish(info, getattr(env, "truncation_reason", "")))
            except Exception as err:
                _warn(err)
                info[INFO_PREFIX + "failed"] = 1.0
        return obs, reward, terminated, truncated, info

    game.reset, game.play, env.step = wrapped_reset, wrapped_play, wrapped_step
    print(f"[POLYBOTS] {ENV_VAR}=1: per-game metrics in the last step's info ({INFO_PREFIX}*)")
    return m


class IntervalMeans:
    """ppo.py side: the mean of each "pbm/" field over the games added since the last `flush` (a field a game
    lacks counts as 0 for it, so attack counts are per game). A key seen in an earlier iteration is still logged
    (as 0) when no game had it, so a sparse key is not averaged only over the iterations where it happened.
    Failed games count only in "failed"; the other means are over the games that did not fail.
    "stage/" keys are the exception: each is the mean over the games that have it (a game that never reached a
    turn bucket is not counted as 0 there), and it is not logged in an iteration where no game had it. MAX_KEYS
    are also logged as "<key>_max", their largest value in the iteration."""

    def __init__(self):
        self.sums: Dict[str, float] = defaultdict(float)
        self.counts: Dict[str, int] = defaultdict(int)  # games that had each "stage/" key
        self.maxes: Dict[str, float] = {}
        self.games = 0
        self.failed = 0
        self.known = set()

    def add(self, row) -> bool:
        if not isinstance(row, dict) or (INFO_PREFIX + "failed") not in row:
            return False
        try:
            values = {k[len(INFO_PREFIX):]: float(v) for k, v in row.items()
                      if isinstance(k, str) and k.startswith(INFO_PREFIX)}
        except (TypeError, ValueError):
            return False
        self.games += 1
        if values.get("failed", 0.0):
            self.failed += 1
            return True
        for k, v in values.items():
            self.sums[k] += v
            if k.startswith(STAGE_PREFIX):
                self.counts[k] += 1
            if k in MAX_KEYS:
                self.maxes[k] = max(self.maxes.get(k, v), v)
        return True

    def flush(self) -> Dict[str, float]:
        if self.games == 0:
            return {}
        ok = self.games - self.failed
        self.known.update(k for k in self.sums if not k.startswith(STAGE_PREFIX))
        out = {LOG_PREFIX + k: self.sums.get(k, 0.0) / ok for k in self.known} if ok else {}
        out.update({LOG_PREFIX + k: self.sums[k] / c for k, c in self.counts.items() if c})
        out.update({LOG_PREFIX + k + "_max": v for k, v in self.maxes.items()})
        out[LOG_PREFIX + "failed"] = self.failed / self.games
        out[LOG_PREFIX + "games"] = float(self.games)
        self.sums, self.counts, self.maxes, self.games, self.failed = defaultdict(float), defaultdict(int), {}, 0, 0
        return out
