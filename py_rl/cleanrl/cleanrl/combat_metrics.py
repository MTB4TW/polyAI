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
