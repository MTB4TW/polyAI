"""Training records written beside the existing training_* sidecar keys (CHANGELOG 163, 164). Metadata only: nothing
that loads a checkpoint reads them, and they never change what a run computes.

- training_reward_weights / training_reward_weights_sha256: the resolved combat reward weights of the run's
  environment (TribesGymWrapper._load_combat_reward_weights, POLYVISION_COMBAT_REWARD_SHAPING_SCALE applied) and the
  sha256 of their canonical JSON.
- training_wallclock_seconds / training_started_at: wall-clock seconds the run has trained (process start of the
  first leg to this save, summed over --resume legs: the bundle stores the seconds accumulated so far) and the ISO
  time the first leg started. Hours to a given win rate = training_wallclock_seconds / 3600 of the checkpoint that
  reached it.
- training_run_config / training_run_config_sha256: run_config.RunConfig (POLYVISION_* variables + CLI args).
- CpuSpeedLimitMonitor (CHANGELOG 164): CPU_Speed_Limit from `pmset -g therm` on macOS, sampled on a daemon thread
  (timeout 2 s per call) so a hung pmset never blocks the training loop; `latest` is None elsewhere or before the
  first sample. The trainers append cpu_limit=<N> to their per-iteration line and log charts/cpu_speed_limit.
"""
from __future__ import annotations

import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from typing import Mapping, Optional

from py_rl.cleanrl.cleanrl.run_config import RunConfig, sha256_of

# Top-level resume-bundle keys (resume.save_resume_bundle(records=...)); compare tools skip them (wall clock).
BUNDLE_WALLCLOCK_KEY = "training_wallclock_seconds"
BUNDLE_STARTED_KEY = "training_started_at"
# Sidecar keys that differ between two otherwise identical runs (equivalence comparisons leave them out).
VOLATILE_SIDECAR_KEYS = ("training_wallclock_seconds", "training_started_at", "training_run_config",
                         "training_run_config_sha256")


def resolved_reward_weights(environ: Optional[Mapping[str, str]] = None) -> dict:
    """{"training_reward_weights": {...}, "training_reward_weights_sha256": hex}; an invalid setting is recorded as
    {"error": ...} instead of raising (the environment itself reports it)."""
    try:
        # = polybots_env.load_combat_reward_weights (which delegates here) without importing the polybots engine
        from pol_env.Tribes.py.register_env import TribesGymWrapper
        weights = {k: float(v) for k, v in sorted(TribesGymWrapper._load_combat_reward_weights(environ).items())}
    except Exception as exc:  # noqa: BLE001 (a record must never stop a run)
        weights = {"error": f"{type(exc).__name__}: {exc}"}
    return {"training_reward_weights": weights, "training_reward_weights_sha256": sha256_of(weights)}


class WallClock:
    """Seconds trained across --resume legs: `prior` from the bundle plus this leg's monotonic time."""

    def __init__(self, resume_state: Optional[Mapping] = None, now=time.monotonic):
        self._now = now
        self._t0 = now()
        rs = resume_state or {}
        self.prior = float(rs.get(BUNDLE_WALLCLOCK_KEY) or 0.0)
        started = rs.get(BUNDLE_STARTED_KEY)
        self.started_at = str(started) if started else datetime.now(timezone.utc).isoformat(timespec="seconds")

    def seconds(self) -> float:
        return self.prior + max(0.0, self._now() - self._t0)

    def sidecar_fields(self) -> dict:
        return {"training_wallclock_seconds": round(self.seconds(), 3), "training_started_at": self.started_at}

    def bundle_fields(self) -> dict:
        return {BUNDLE_WALLCLOCK_KEY: float(self.seconds()), BUNDLE_STARTED_KEY: self.started_at}


def static_sidecar_fields(args, extra: Optional[Mapping] = None, environ: Optional[Mapping[str, str]] = None) -> dict:
    """The records fixed for the run (reward weights, run config), taken once the environment is set up."""
    rc = RunConfig.capture(args, environ=environ, extra=extra)
    return {**resolved_reward_weights(environ), **rc.sidecar_fields()}


def describe(fields: Mapping) -> str:
    """The start-of-run log line."""
    return (f"[RECORDS] reward_weights_sha256={str(fields.get('training_reward_weights_sha256'))[:16]} "
            f"run_config_sha256={str(fields.get('training_run_config_sha256'))[:16]} "
            f"polyvision_vars={len((fields.get('training_run_config') or {}).get('env') or {})}")


# --- CPU speed limit (CHANGELOG 164) -------------------------------------------------------------------------------
_SPEED_RE = re.compile(r"CPU_Speed_Limit\s*=\s*(\d+)")


def parse_cpu_speed_limit(text: str) -> Optional[int]:
    """CPU_Speed_Limit (percent) from `pmset -g therm` output; None when absent."""
    m = _SPEED_RE.search(text or "")
    return int(m.group(1)) if m else None


def cpu_speed_limit(timeout: float = 2.0) -> Optional[int]:
    """CPU_Speed_Limit (percent, 100: no thermal throttling) from `pmset -g therm` on macOS; None elsewhere."""
    if sys.platform != "darwin":
        return None
    try:
        out = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True, timeout=timeout).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_cpu_speed_limit(out)


class CpuSpeedLimitMonitor:
    """Samples cpu_speed_limit() every `interval` seconds on a daemon thread; `latest` is the last value (None until
    the first sample, and always None off macOS, where no thread is started). Reading it never blocks."""

    def __init__(self, interval: float = 30.0, sampler=cpu_speed_limit, enabled: Optional[bool] = None):
        self.interval = float(interval)
        self.latest: Optional[int] = None
        self._sampler = sampler
        self._stop = threading.Event()
        self._thread = None
        self.enabled = (sys.platform == "darwin") if enabled is None else bool(enabled)

    def start(self) -> "CpuSpeedLimitMonitor":
        if self.enabled and self._thread is None:
            self._thread = threading.Thread(target=self._run, name="cpu-speed-limit", daemon=True)
            self._thread.start()
        return self

    def _run(self):
        while not self._stop.is_set():
            try:
                v = self._sampler()
            except Exception:  # noqa: BLE001
                v = None
            if v is not None:
                self.latest = int(v)
            self._stop.wait(self.interval)

    def stop(self):
        self._stop.set()

    def suffix(self) -> str:
        """' cpu_limit=<N>' for the log line, '' when unknown."""
        return "" if self.latest is None else f" cpu_limit={self.latest}"
