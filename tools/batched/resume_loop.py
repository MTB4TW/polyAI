#!/usr/bin/env python
"""Run one league role in the foreground and restart it from its newest finite checkpoint whenever it crashes
(CHANGELOG 195). Made for this Mac's GPU, which silently drops Metal work and kills long MPS runs every ~40-50k steps
(docs/tribes-maps/REPORT.md A4): with the trainer's --fault-recovery most faults are absorbed in-process, and the rest
end the process, which this loop restarts in a fresh one.

    PYTHONPATH=... nice -n 15 .venv/bin/python tools/batched/resume_loop.py [--run RUN_DIR] [--fault-recovery] \\
        [--max-restarts 20] [--delay 30] [--dump-dir DIR] [--log FILE] [--dry-run] \\
        -- <tools/batched/launch_league.py arguments for exactly one role> [-- trainer flags]

- The launcher's own command and environment are built (launch_league.build_all); --roles must name one role.
- --trainer: the arguments after -- are instead the trainer's own command (`py_rl/cleanrl/cleanrl/ppo_batched.py
  ...`, run with this interpreter and this process's environment), for a run started by hand; needs --log.
- --run RUN_DIR: resume that run from the start. Without it the first attempt starts fresh (--init-from) and the run
  folder is learned from the trainer's `checkpoint_saved=` lines; a crash before the first checkpoint restarts fresh.
- Each restart drops --init-from and passes --resume <newest model_checkpoint_N.cleanrl_model whose weights (and
  privileged critic) are all finite and whose resume bundle loads with finite Adam state>, after --delay seconds, up
  to --max-restarts times; --max-no-progress (5) restarts in a row from the same checkpoint end the loop (exit 1).
- Exit 0 (finished) or 3 (resume.EXIT_STOPPED_EARLY: a STOP file or SIGTERM) ends the loop; so does SIGTERM/SIGINT to
  the loop itself, which is forwarded to the trainer (it saves a checkpoint on SIGTERM).
- --fault-recovery adds the trainer's --fault-recovery (and --fault-max-dropped-batches with --max-dropped).
- The trainer's output is appended to --log (default <league root>/logs/<role>.log) with the loop's [RESUME_LOOP]
  lines; <league root>/pids.json gets the trainer's and the loop's pids.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

EXIT_STOPPED_EARLY = 3  # py_rl/cleanrl/cleanrl/resume.py
CKPT_RE = re.compile(r"model_checkpoint_(\d+)\.cleanrl_model$")
SAVED_RE = re.compile(r"checkpoint_saved=(\S+\.cleanrl_model)")


def split_argv(argv):
    """(loop arguments, launcher arguments): split at the first '--'."""
    argv = list(argv)
    if "--" not in argv:
        return argv, []
    i = argv.index("--")
    return argv[:i], argv[i + 1:]


def checkpoint_finite(path: str) -> bool:
    import torch

    try:
        files = [path]
        pc = path + ".privileged_critic.pt"
        if os.path.isfile(pc):
            files.append(pc)
        for f in files:
            sd = torch.load(f, map_location="cpu", weights_only=True)
            for v in sd.values():
                if torch.is_tensor(v) and v.is_floating_point() and not bool(torch.isfinite(v).all()):
                    return False
        # the resume bundle (written last, atomically, by the trainer itself; loaded as resume.load_resume_bundle
        # does): readable, and its Adam state finite
        bundle = torch.load(path + ".resume.pt", map_location="cpu", weights_only=False)
        for st in (bundle.get("optimizer") or {}).get("state", {}).values():
            for v in st.values():
                if torch.is_tensor(v) and v.is_floating_point() and not bool(torch.isfinite(v).all()):
                    return False
        return True
    except Exception as e:  # unreadable (e.g. cut short by the crash): not valid
        print(f"[RESUME_LOOP] {path}: unreadable ({e!r})", flush=True)
        return False


def newest_valid_checkpoint(run_dir: str):
    """(path, step) of the newest checkpoint with a resume bundle and finite weights, or (None, None)."""
    found = []
    for p in glob.glob(os.path.join(run_dir, "model_checkpoint_*.cleanrl_model")):
        m = CKPT_RE.search(p)
        if m and os.path.isfile(p + ".resume.pt"):
            found.append((int(m.group(1)), p))
    for step, p in sorted(found, reverse=True):
        if checkpoint_finite(p):
            return p, step
        print(f"[RESUME_LOOP] skipping {p}: non-finite or unreadable weights / resume bundle", flush=True)
    return None, None


def insert_trainer_flags(argv, flags):
    argv = list(argv)
    i = argv.index("--total-timesteps") if "--total-timesteps" in argv else len(argv)
    return argv[:i] + list(flags) + argv[i:]


def resume_argv(argv, checkpoint: str):
    argv = list(argv)
    if "--init-from" in argv:
        i = argv.index("--init-from")
        del argv[i:i + 2]
    if "--resume" in argv:
        i = argv.index("--resume")
        del argv[i:i + 2]
    return argv + ["--resume", checkpoint]


def build(loop, launcher_argv):
    if loop.trainer:  # a hand-written trainer command, this process's environment
        if not loop.log:
            raise SystemExit("--trainer needs --log")
        argv = list(launcher_argv)
        if argv and Path(argv[0]).name.startswith("python"):
            argv = argv[1:]
        if argv[:2] == ["-W", "ignore"]:
            argv = argv[2:]
        if loop.fault_recovery and "--fault-recovery" not in argv:
            argv = insert_trainer_flags(argv, ["--fault-recovery", "--fault-max-dropped-batches",
                                               str(loop.max_dropped)])
        env = dict(os.environ)
        if loop.dump_dir:
            env["POLYVISION_DEBUG_DUMP_DIR"] = str(Path(loop.dump_dir).resolve())
        steps = int(argv[argv.index("--total-timesteps") + 1]) if "--total-timesteps" in argv else 1 << 62
        return argparse.Namespace(steps=steps), Path(loop.log).resolve().parent, "trainer", argv, env

    from tools.batched import launch_league as LL

    a = LL.parse_args(launcher_argv)
    root, cmds = LL.build_all(a)
    if len(cmds) != 1:
        raise SystemExit(f"resume_loop runs exactly one role (--roles); got {[c[0] for c in cmds]}")
    role, argv, env = cmds[0]
    if loop.fault_recovery:
        argv = insert_trainer_flags(argv, ["--fault-recovery", "--fault-max-dropped-batches", str(loop.max_dropped)])
    if loop.dump_dir:
        env = dict(env, POLYVISION_DEBUG_DUMP_DIR=str(Path(loop.dump_dir).resolve()))
    return a, root, role, argv, env


class Loop:
    def __init__(self, loop, a, root, role, argv, env):
        self.loop, self.a, self.root, self.role, self.argv, self.env = loop, a, Path(root), role, argv, env
        self.run_dir = str(Path(loop.run).resolve()) if loop.run else None
        if self.run_dir is None and "--resume" in argv:  # a command that already resumes: that run
            r = Path(argv[argv.index("--resume") + 1]).resolve()
            self.run_dir = str(r if r.is_dir() else r.parent)
        self.log_path = Path(loop.log) if loop.log else self.root / "logs" / f"{role}.log"
        self.child = None
        self.stop = False

    def say(self, msg):
        line = f"[RESUME_LOOP] {time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def command(self):
        if self.run_dir is None:
            return self.argv, None
        ckpt, step = newest_valid_checkpoint(self.run_dir)
        if ckpt is None:
            if self.loop.run:
                raise SystemExit(f"--run {self.run_dir}: no checkpoint with a resume bundle and finite weights")
            return self.argv, None
        return resume_argv(self.argv, ckpt), step

    def _on_signal(self, signum, _frame):
        self.stop = True
        if self.child is not None and self.child.poll() is None:
            self.say(f"signal {signum}: forwarding SIGTERM to the trainer (pid {self.child.pid})")
            try:
                self.child.send_signal(signal.SIGTERM)
            except OSError:
                pass

    def run_once(self, argv) -> int:
        self.child = subprocess.Popen([sys.executable, "-W", "ignore", *argv], cwd=str(REPO), env=self.env,
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True,
                                      text=True, errors="replace", bufsize=1)
        if self.loop.trainer:
            self.say(f"started trainer pid {self.child.pid} (loop pid {os.getpid()})")
            return self._stream()
        pids_path = self.root / "pids.json"
        try:
            pids = json.loads(pids_path.read_text()) if pids_path.is_file() else {}
        except Exception:
            pids = {}
        pids.update({self.role: self.child.pid, f"{self.role}_resume_loop": os.getpid()})
        pids_path.write_text(json.dumps(pids, indent=2))
        self.say(f"started trainer pid {self.child.pid}")
        return self._stream()

    def _stream(self) -> int:
        with open(self.log_path, "a", encoding="utf-8") as log:
            for line in self.child.stdout:
                log.write(line)
                log.flush()
                m = SAVED_RE.search(line)
                if m and self.run_dir is None:
                    self.run_dir = str(Path(m.group(1)).resolve().parent)
                    self.say(f"run folder: {self.run_dir}")
        return self.child.wait()

    def main(self) -> int:
        self.root.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        signal.signal(signal.SIGTERM, self._on_signal)
        signal.signal(signal.SIGINT, self._on_signal)
        restarts = 0
        last_step, no_progress = None, 0
        while True:
            argv, step = self.command()
            if step is not None and step >= int(self.a.steps):
                self.say(f"newest checkpoint is at step {step} >= --steps {self.a.steps}: done")
                return 0
            if restarts:  # a restart that resumes from the same checkpoint as the last one made no progress
                no_progress = no_progress + 1 if step == last_step else 0
                if self.loop.max_no_progress and no_progress >= self.loop.max_no_progress:
                    self.say(f"{no_progress} restarts in a row without a newer checkpoint (still at step {step}): "
                             "giving up (a crash that recurs before the next save; save more often or look at it)")
                    return 1
            last_step = step
            self.say(("resuming from step %d" % step if step is not None else "starting fresh")
                     + f" (restart {restarts}/{self.loop.max_restarts}); ARGV tail {argv[-4:]}")
            rc = self.run_once(argv)
            if rc == 0:
                self.say("trainer finished (exit 0)")
                return 0
            if rc == EXIT_STOPPED_EARLY or self.stop:
                self.say(f"trainer stopped on request (exit {rc}); not restarting")
                return rc
            if restarts >= self.loop.max_restarts:
                self.say(f"trainer exited {rc}; {restarts} restarts used, giving up")
                return rc
            restarts += 1
            self.say(f"trainer exited {rc}; restart {restarts}/{self.loop.max_restarts} in {self.loop.delay:g} s")
            t_end = time.time() + float(self.loop.delay)
            while time.time() < t_end and not self.stop:
                time.sleep(min(1.0, max(0.0, t_end - time.time())))
            if self.stop:
                self.say("stopped during the restart delay")
                return rc


def parse_loop_args(argv):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", help="the run folder to resume from the start (default: start fresh, then resume)")
    p.add_argument("--max-restarts", type=int, default=20)
    p.add_argument("--delay", type=float, default=30.0, help="seconds before each restart")
    p.add_argument("--max-no-progress", type=int, default=5,
                   help="give up after this many restarts in a row that resume from the same checkpoint (0: never)")
    p.add_argument("--fault-recovery", action="store_true", help="pass --fault-recovery to the trainer")
    p.add_argument("--max-dropped", type=int, default=5, help="--fault-max-dropped-batches for the trainer")
    p.add_argument("--dump-dir", help="POLYVISION_DEBUG_DUMP_DIR for the trainer")
    p.add_argument("--log", help="log file (default <league root>/logs/<role>.log)")
    p.add_argument("--dry-run", action="store_true", help="print the first command and exit")
    p.add_argument("--trainer", action="store_true",
                   help="the arguments after -- are the trainer's own command, not launch_league.py's")
    return p.parse_args(argv)


def main(argv=None):
    loop_argv, launcher_argv = split_argv(sys.argv[1:] if argv is None else argv)
    loop = parse_loop_args(loop_argv)
    if not launcher_argv:
        raise SystemExit("give the launch_league.py (or, with --trainer, the trainer's) arguments after --")
    a, root, role, argv_, env = build(loop, launcher_argv)
    lp = Loop(loop, a, root, role, argv_, env)
    if loop.dry_run:
        cmd, step = lp.command()
        print(f"[RESUME_LOOP] role={role} root={root} resume_step={step}")
        print("[RESUME_LOOP] ARGV " + " ".join(cmd))
        return 0
    return lp.main()


if __name__ == "__main__":
    sys.exit(main())
