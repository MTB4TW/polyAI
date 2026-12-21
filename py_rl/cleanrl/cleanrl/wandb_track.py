"""Opt-in W&B logging for the ragged trainer (`ppo_batched.py --scheduler ragged --track`, CHANGELOG 166).

The ragged trainer writes its scalars to TensorBoard only. With --track, `WandbTee` stands in for the
SummaryWriter: each add_scalar goes to TensorBoard at once, as before, and to one W&B run, with `global_step` as the
x-axis (as ppo.py's log_scalar). Scalars of the same step are sent as one W&B row, in step order.

Rows wait for a checkpoint: with --save-model, a row is sent only once a saved checkpoint covers its step (`save` and
`save_snapshot` call `checkpoint(step)`), and at the end of the run. After a crash the W&B run therefore ends at the
last checkpoint, which is where `--resume` restarts, so the resumed trainer continues it with no overlapping or
back-tracking steps; TensorBoard keeps everything (wandb_backfill_tb.py merges the same way). Without --save-model
(no resume possible) rows are sent as their step completes.

One W&B run per run folder: the id is kept in `<run dir>/wandb_run_id.txt`, so --resume (same folder) continues it.

Project: --wandb-project-name, except that ppo.py's default "cleanRL" becomes $WANDB_PROJECT or "polyAI" (the team
project). Entity: --wandb-entity, else W&B's default entity. Config: ppo.py's args, the batched options and the run
records (CHANGELOG 163), with absolute paths shortened (`scrub_paths`: relative to the repository when inside it,
else the file name).

The run is started after the argument checks (no empty run for a refused launch) and finished by `close()` at the
normal end, or by `abort_active(exc)` (ppo_batched.py) on an exception or SystemExit, e.g. 143 after SIGTERM, with
that exit code. W&B is never called from the signal handler: `checkpoint()` only records a step.

Off (no --track): this module is not imported and nothing changes.
"""
from __future__ import annotations

import math
import os
import secrets
import string
from pathlib import Path
from typing import Mapping, Optional

RUN_ID_FILE = "wandb_run_id.txt"
PPO_DEFAULT_PROJECT = "cleanRL"  # ppo.py Args.wandb_project_name default
TEAM_PROJECT = "polyAI"
REPO_ROOT = Path(__file__).resolve().parents[3]

_ACTIVE: Optional["WandbTee"] = None


def project_name(args, environ: Optional[Mapping[str, str]] = None) -> str:
    environ = os.environ if environ is None else environ
    name = getattr(args, "wandb_project_name", None)
    if not name or name == PPO_DEFAULT_PROJECT:
        return environ.get("WANDB_PROJECT") or TEAM_PROJECT
    return str(name)


def new_run_id(length: int = 8) -> str:
    """A W&B-style run id (lowercase letters and digits; wandb.util.generate_id is gone in newer wandb)."""
    alphabet = string.ascii_lowercase + string.digits
    return "".join(secrets.choice(alphabet) for _ in range(length))


def write_run_id(run_dir: str, run_id: str) -> str:
    path = os.path.join(run_dir, RUN_ID_FILE)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(run_id + "\n")
    os.replace(tmp, path)
    return run_id


def read_run_id(run_dir: str) -> Optional[str]:
    try:
        with open(os.path.join(run_dir, RUN_ID_FILE), encoding="utf-8") as f:
            return f.read().strip() or None
    except FileNotFoundError:
        return None


def run_id_for(run_dir: str, new_id=None) -> str:
    """The W&B run id of this run folder: read from RUN_ID_FILE, else a new one written there."""
    return read_run_id(run_dir) or write_run_id(run_dir, str((new_id or new_run_id)()))


def scrub_path(value: str, root: Path = REPO_ROOT) -> str:
    """An absolute path made relative to the repository (or the worktree) when inside it, else its file name;
    comma- or colon-separated lists (e.g. 'checkpoint:/abs/path') are handled item by item."""
    if not isinstance(value, str) or "/" not in value:
        return value
    for sep in (",", ";"):
        if sep in value:
            return sep.join(scrub_path(v, root) for v in value.split(sep))
    if not value.startswith("/") and ":/" in value:
        head, tail = value.split(":", 1)
        return f"{head}:{scrub_path(tail, root)}"
    if not value.startswith("/"):
        return value
    p = Path(value)
    for base in (root, root.parent.parent if root.parent.name == ".worktrees" else root):
        try:
            return str(p.relative_to(base))
        except ValueError:
            pass
    return p.name


def scrub_paths(obj, root: Path = REPO_ROOT):
    if isinstance(obj, str):
        return scrub_path(obj, root)
    if isinstance(obj, Mapping):
        return {k: scrub_paths(v, root) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(scrub_paths(v, root) for v in obj)
    return obj


def run_config(args, opts: Optional[Mapping] = None) -> dict:
    config = dict(vars(args))
    config.update({f"batched_{k}": v for k, v in (opts or {}).items()})
    return scrub_paths(config)


class WandbTee:
    """SummaryWriter stand-in: TensorBoard as before, plus the same scalars to a W&B run (see the module doc)."""

    def __init__(self, writer, run, defer_to_checkpoints: bool = True, covered_step: int = -1):
        self._writer = writer
        self._run = run
        self._defer = bool(defer_to_checkpoints)
        self._rows = {}  # step -> {name: value}, not sent yet
        self._covered = int(covered_step)  # highest step a saved checkpoint covers
        self._newest = None  # the step of the latest add_scalar
        self._finished = False
        self.live = None  # LiveRun (POLYVISION_WANDB_LIVE, CHANGELOG 223), finished with this run

    @property
    def run(self):
        return self._run

    def add_scalar(self, name, value, step, *a, **k):
        self._writer.add_scalar(name, value, step, *a, **k)
        try:
            v = float(value)
        except (TypeError, ValueError):
            return
        step = int(step)
        if self._newest is not None and step != self._newest:
            self._send()
        self._newest = step
        if math.isfinite(v):  # a non-finite value stays TensorBoard-only (W&B charts break on it)
            self._rows.setdefault(step, {})[str(name)] = v

    def checkpoint(self, step) -> None:
        """A checkpoint at `step` was saved; may run in the signal handler, so it only records the step."""
        self._covered = max(self._covered, int(step))

    def _send(self, upto: Optional[int] = None):
        if upto is None:
            upto = self._covered if self._defer else (self._newest if self._newest is not None else -1)
        for step in sorted(s for s in self._rows if s <= upto):
            # step=: W&B's own Step axis is the environment step, not the row count (CHANGELOG 174)
            self._run.log({"global_step": int(step), **self._rows.pop(step)}, step=int(step))

    def flush(self):
        """Send every row a checkpoint covers (every row without --save-model)."""
        upto = self._covered if self._defer else max(self._rows, default=-1)
        self._send(upto)
        if hasattr(self._writer, "flush"):
            self._writer.flush()

    def add_text(self, tag, text, *a, **k):
        self._writer.add_text(tag, text, *a, **k)

    def update_config(self, values: Mapping):
        self._run.config.update(scrub_paths(dict(values)), allow_val_change=True)

    def close(self, exit_code: int = 0):
        """Normal end: every row is sent (the final checkpoint covers them all)."""
        global _ACTIVE
        self._send(max(self._rows, default=-1))
        self._writer.close()
        self._finish(exit_code)
        if _ACTIVE is self:
            _ACTIVE = None

    def abort(self, exit_code: int = 1):
        """Exception or SystemExit: rows a checkpoint covers are sent, the rest stay TensorBoard-only (a resume
        logs them again), and the run is finished with the exit code."""
        global _ACTIVE
        try:
            self._send(self._covered if self._defer else max(self._rows, default=-1))
        finally:
            try:
                self._writer.close()
            finally:
                self._finish(exit_code)
                if _ACTIVE is self:
                    _ACTIVE = None

    def _finish(self, exit_code: int):
        if not self._finished:
            self._finished = True
            if self.live is not None:
                self.live.finish(exit_code)
            self._run.finish(exit_code=int(exit_code))

    def __getattr__(self, name):  # anything else the SummaryWriter has
        return getattr(self._writer, name)


def exit_code_of(exc: BaseException) -> int:
    if isinstance(exc, SystemExit):
        code = exc.code
        if code is None:
            return 0
        return code if isinstance(code, int) else 1
    if isinstance(exc, KeyboardInterrupt):
        return 130
    return 1


def abort_active(exc: BaseException) -> None:
    """ppo_batched.py: finish the active --track run after an exception or SystemExit escaping the trainer."""
    tee = _ACTIVE
    if tee is not None:
        try:
            tee.abort(exit_code_of(exc))
        except Exception as e:  # never hide the original error
            print(f"[WANDB] could not finish the run: {e!r}", flush=True)


def start(writer, args, opts, run_dir: str, run_name: str, start_step: int = 0, init=None) -> WandbTee:
    """Open (or, after --resume, continue) this run folder's W&B run and wrap `writer`. `start_step` is the step the
    run starts from (the resumed checkpoint's), which W&B already holds."""
    global _ACTIVE
    if init is None:
        import wandb
        init = wandb.init
    config = run_config(args, opts)
    run = init(project=project_name(args), entity=getattr(args, "wandb_entity", None) or None,
               id=run_id_for(run_dir), resume="allow", name=run_name, job_type="train",
               config=config, sync_tensorboard=False, save_code=False)
    run.config.update(config, allow_val_change=True)  # a resume may change e.g. total_timesteps
    run.define_metric("global_step")
    run.define_metric("*", step_metric="global_step")
    print(f"[WANDB] tracking {getattr(run, 'entity', '?')}/{getattr(run, 'project', '?')} run "
          f"{getattr(run, 'id', '?')} ({run_name})", flush=True)
    _ACTIVE = WandbTee(writer, run, defer_to_checkpoints=bool(getattr(args, "save_model", False)),
                       covered_step=int(start_step))
    return _ACTIVE


# --- live wall-clock Elo (CHANGELOG 223) -----------------------------------------------------------------------------
# The main run's rows wait for a checkpoint (see the module doc), so its Elo chart moves only every --save steps.
# With POLYVISION_WANDB_LIVE=1 (and --track), a second W&B run "<run name>-live" in the same group gets the Elo
# scalars, time/wall_hours and global_step after every rollout, at once, with time/wall_hours as its x-axis. Its own
# Step is W&B's row counter (no step=), so a resume (which repeats the steps after the last checkpoint) appends rows
# instead of being dropped; time/wall_hours (combat_metrics.WallClock) keeps increasing across the resume.
LIVE_ENV = "POLYVISION_WANDB_LIVE"
LIVE_RUN_ID_FILE = "wandb_live_run_id.txt"
# elo_split/ and elo_split_games/ (CHANGELOG 228) exist only with POLYVISION_ELO_DETAIL=1
LIVE_PREFIXES = ("elo/", "elo_tribe/", "elo_tribe_games/", "elo_split/", "elo_split_games/", "time/",
                 "league/win_rate", "charts/combat_win_rate")


def live_enabled(environ: Optional[Mapping[str, str]] = None) -> bool:
    environ = os.environ if environ is None else environ
    return str(environ.get(LIVE_ENV, "")).strip().lower() in ("1", "true", "yes", "on")


class LiveRun:
    """The companion run: `log(scalars, wall_hours, global_step)` sends one row now. Never raises (a W&B problem
    stops the live run, not the training)."""

    def __init__(self, run):
        self._run = run
        self._ok = True

    @property
    def run(self):
        return self._run

    def log(self, scalars: Mapping[str, float], wall_hours: float, global_step: int) -> None:
        if not self._ok:
            return
        row = {k: float(v) for k, v in scalars.items()
               if k.startswith(LIVE_PREFIXES) and math.isfinite(float(v))}
        row["time/wall_hours"] = float(wall_hours)
        row["global_step"] = int(global_step)
        try:
            self._run.log(row)
        except Exception as e:
            self._ok = False
            print(f"[WANDB] live run stopped: {e!r}", flush=True)

    def finish(self, exit_code: int = 0) -> None:
        if self._run is None:
            return
        run, self._run, self._ok = self._run, None, False
        try:
            run.finish(exit_code=int(exit_code))
        except Exception as e:
            print(f"[WANDB] could not finish the live run: {e!r}", flush=True)


def start_live(args, run_dir: str, run_name: str, init=None) -> Optional[LiveRun]:
    """Open (or after --resume continue) the run folder's live run; None (with a message) if W&B refuses."""
    try:
        if init is None:
            import wandb
            init = wandb.init
        live_id = read_run_id_file(run_dir, LIVE_RUN_ID_FILE) or write_run_id_file(
            run_dir, LIVE_RUN_ID_FILE, new_run_id())
        run = init(project=project_name(args), entity=getattr(args, "wandb_entity", None) or None,
                   id=live_id, resume="allow", name=f"{run_name}-live", group=run_name, job_type="train-live",
                   config={"main_run_id": read_run_id(run_dir), "run_name": run_name},
                   reinit="create_new", sync_tensorboard=False, save_code=False)
        run.define_metric("time/wall_hours")
        run.define_metric("*", step_metric="time/wall_hours")
        print(f"[WANDB] live Elo run {getattr(run, 'id', '?')} ({run_name}-live), x-axis time/wall_hours", flush=True)
        return LiveRun(run)
    except Exception as e:
        print(f"[WANDB] no live run: {e!r}", flush=True)
        return None


def read_run_id_file(run_dir: str, name: str) -> Optional[str]:
    try:
        with open(os.path.join(run_dir, name), encoding="utf-8") as f:
            return f.read().strip() or None
    except FileNotFoundError:
        return None


def write_run_id_file(run_dir: str, name: str, run_id: str) -> str:
    path = os.path.join(run_dir, name)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        f.write(run_id + "\n")
    os.replace(path + ".tmp", path)
    return run_id
