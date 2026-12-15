"""Piecewise-linear shaping-scale schedule for the ragged trainer (ppo_batched --shaping-scale-schedule, CHANGELOG 159).

"F0:S0,F1:S1,..." gives the shaping scale S at fraction F of --total-timesteps; between points the scale is linear
in the fraction, before the first point it is S0 and after the last point it is the last S. Example:
"0:1.0,0.6:1.0,1.0:0.0" keeps the full shaping for 60% of the run and fades it out linearly to outcome-only.

The trainer evaluates the schedule at the global step of each rollout boundary (so a resumed run, whose global step
is restored, continues the schedule where it stopped) and sends the value to every slot of every shard
(PolybotsCombatEnv.set_shaping_scale): the reward's shaping part (everything except register_env's
COMBAT_OUTCOME_TERMS) is multiplied by it from each slot's next step.
"""

from __future__ import annotations

import math
from typing import List, Tuple

SCHEDULE_VERSION = "piecewise_linear_fraction_v1"


def parse_schedule(text: str) -> List[Tuple[float, float]]:
    """[(fraction, scale), ...] from "F0:S0,F1:S1,..."; fractions in [0, 1] strictly increasing, scales finite >= 0."""
    raw = str(text or "").strip()
    if not raw:
        raise ValueError("--shaping-scale-schedule: empty schedule")
    points: List[Tuple[float, float]] = []
    for part in raw.split(","):
        part = part.strip()
        if ":" not in part:
            raise ValueError(f"--shaping-scale-schedule: {part!r} is not FRACTION:SCALE")
        f_s, s_s = part.split(":", 1)
        try:
            f, s = float(f_s), float(s_s)
        except ValueError:
            raise ValueError(f"--shaping-scale-schedule: {part!r} is not FRACTION:SCALE (numbers)")
        if not (math.isfinite(f) and 0.0 <= f <= 1.0):
            raise ValueError(f"--shaping-scale-schedule: fraction {f_s!r} must be in [0, 1]")
        if not (math.isfinite(s) and s >= 0.0):
            raise ValueError(f"--shaping-scale-schedule: scale {s_s!r} must be finite and >= 0")
        if points and f <= points[-1][0]:
            raise ValueError("--shaping-scale-schedule: fractions must be strictly increasing")
        points.append((f, s))
    return points


def scale_at(points: List[Tuple[float, float]], global_step: int, total_timesteps: int) -> float:
    """The schedule's scale at `global_step` of `total_timesteps` (fraction clipped to [0, 1])."""
    if not points:
        return 1.0
    frac = float(global_step) / float(max(1, int(total_timesteps)))
    frac = min(1.0, max(0.0, frac))
    if frac <= points[0][0]:
        return float(points[0][1])
    for (f0, s0), (f1, s1) in zip(points, points[1:]):
        if frac <= f1:
            t = (frac - f0) / (f1 - f0)
            return float(s0 + (s1 - s0) * t)
    return float(points[-1][1])


def schedule_meta(points: List[Tuple[float, float]], total_timesteps: int, text: str) -> dict:
    """The sidecar / checkpoint record (training_shaping_scale_schedule)."""
    return {"version": SCHEDULE_VERSION, "schedule": str(text), "points": [[f, s] for f, s in points],
            "total_timesteps": int(total_timesteps),
            "scaled": "potential shaping (incl. its terminal payout) and every event except turn_penalty; "
                      "win / loss / timeout, early_win and turn_penalty are never scaled"}
