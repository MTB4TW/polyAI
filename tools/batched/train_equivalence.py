"""T0 trainer equivalence: run two PPO trainers with identical arguments and compare everything they saved.

Compares, for every checkpoint the two runs wrote (periodic and final):
  - the policy state dict and the privileged critic state dict (torch.equal, dtype and shape included),
  - the resume bundle: Adam moments and steps, param groups, return normalizer, RNG states, extras
    (the PopArt buffers live in the privileged critic's state dict),
  - the action-interface sidecar (JSON equality),
and every TensorBoard scalar both runs logged (exact float equality), except wall-clock timings.

Typical use (the reference is ppo.py as of a git commit, written next to the current one for the duration of the
run and removed afterwards, so it imports exactly the same sibling modules):

    python tools/batched/train_equivalence.py --reference-ref c200dd6c -- --total-timesteps 384 --num-envs 4 ...

    python tools/batched/train_equivalence.py --compare-only runs/A runs/B

--ignore-tags REGEX leaves matching scalar tags out of the comparison (they are listed in the summary). Use it for
diagnostics that a candidate flag is expected to change or add, e.g. for --old-logprob-recompute-mode grouped:
    --candidate-args "--old-logprob-recompute-mode grouped" --ignore-tags "^losses/old_logprob_recompute_"

Exit status 0 when every compared tensor and scalar is bitwise equal, 1 otherwise.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import subprocess
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PPO_REL = os.path.join("py_rl", "cleanrl", "cleanrl", "ppo.py")
REFERENCE_REL = os.path.join("py_rl", "cleanrl", "cleanrl", "_ppo_equivalence_reference.py")
# The commit the M0a extraction started from (ppo.py before ppo_update.py existed).
DEFAULT_REFERENCE_REF = "c200dd6c"

# Wall-clock measurements differ between any two runs; everything else must match exactly.
TIMING_TAG = re.compile(r"(^perf/|^charts/SPS|^charts/cpu_speed_limit|^trainer/|^profile|_seconds$|_s$|sps)",
                        re.IGNORECASE)
# training_wallclock_seconds / training_started_at: resume-bundle and sidecar records (CHANGELOG 163) that differ
# between any two runs; training_run_config(_sha256) records the exp name and env (e.g. the serial-reference switch).
RESUME_SKIP = {"saved_utc", "args", "checkpoint", "reason", "training_wallclock_seconds", "training_started_at"}
SIDECAR_SKIP = {"training_wallclock_seconds", "training_started_at", "training_run_config",
                "training_run_config_sha256"}


def _torch():
    import torch
    return torch


def _equal(a, b, path, diffs):
    torch = _torch()
    import numpy as np
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)):
            diffs.append(f"{path}: tensor vs {type(b).__name__}")
        elif a.dtype != b.dtype or a.shape != b.shape:
            diffs.append(f"{path}: {a.dtype}{tuple(a.shape)} vs {b.dtype}{tuple(b.shape)}")
        elif not torch.equal(a, b):
            d = (a.double() - b.double()).abs().max().item() if a.is_floating_point() else float("nan")
            diffs.append(f"{path}: tensors differ (max abs diff {d:.3g})")
        return
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        if not np.array_equal(np.asarray(a), np.asarray(b)):
            diffs.append(f"{path}: arrays differ")
        return
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                diffs.append(f"{path}.{k}: present in only one run")
            else:
                _equal(a[k], b[k], f"{path}.{k}", diffs)
        return
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            diffs.append(f"{path}: length {len(a)} vs {len(b)}")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            _equal(x, y, f"{path}[{i}]", diffs)
        return
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return
    if a != b:
        diffs.append(f"{path}: {a!r} vs {b!r}")


def _checkpoints(run_dir):
    """{normalized name: path}; the final model (EXP.cleanrl_model) is named 'final'."""
    out = {}
    for p in glob.glob(os.path.join(run_dir, "*.cleanrl_model")):
        base = os.path.basename(p)
        out[base if base.startswith("model_checkpoint_") else "final"] = p
    return out


def _scalars(run_dir):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(run_dir, size_guidance={"scalars": 0})
    acc.Reload()
    return {tag: [(e.step, e.value) for e in acc.Scalars(tag)] for tag in acc.Tags().get("scalars", [])}


def compare_runs(dir_a, dir_b, verbose=True, ignore_tags=None):
    """Returns (number of compared items, list of differences). ignore_tags: a regex of scalar tags to skip."""
    ignore = re.compile(ignore_tags) if ignore_tags else None
    torch = _torch()
    diffs, n = [], 0
    ca, cb = _checkpoints(dir_a), _checkpoints(dir_b)
    if set(ca) != set(cb):
        diffs.append(f"checkpoint sets differ: {sorted(ca)} vs {sorted(cb)}")
    for name in sorted(set(ca) & set(cb)):
        pa, pb = ca[name], cb[name]
        _equal(torch.load(pa, map_location="cpu", weights_only=False),
               torch.load(pb, map_location="cpu", weights_only=False), f"{name}:state_dict", diffs)
        n += 1
        for suffix in (".privileged_critic.pt",):
            if os.path.exists(pa + suffix) or os.path.exists(pb + suffix):
                _equal(torch.load(pa + suffix, map_location="cpu", weights_only=False),
                       torch.load(pb + suffix, map_location="cpu", weights_only=False), f"{name}{suffix}", diffs)
                n += 1
        ra, rb = pa.replace(".cleanrl_model", ".cleanrl_model.resume.pt"), pb.replace(".cleanrl_model", ".cleanrl_model.resume.pt")
        if os.path.exists(ra) or os.path.exists(rb):
            sa = torch.load(ra, map_location="cpu", weights_only=False)
            sb = torch.load(rb, map_location="cpu", weights_only=False)
            _equal({k: v for k, v in sa.items() if k not in RESUME_SKIP},
                   {k: v for k, v in sb.items() if k not in RESUME_SKIP}, f"{name}:resume", diffs)
            n += 1
        ja, jb = pa + ".action_interface.json", pb + ".action_interface.json"
        if os.path.exists(ja) or os.path.exists(jb):
            with open(ja) as fa, open(jb) as fb:
                _equal({k: v for k, v in json.load(fa).items() if k not in SIDECAR_SKIP},
                       {k: v for k, v in json.load(fb).items() if k not in SIDECAR_SKIP}, f"{name}:action_interface",
                       diffs)
            n += 1
    sa, sb = _scalars(dir_a), _scalars(dir_b)
    ignored = sorted(t for t in set(sa) | set(sb) if ignore is not None and ignore.search(t))
    tags = sorted(t for t in set(sa) | set(sb) if not TIMING_TAG.search(t) and t not in ignored)
    for tag in tags:
        if tag not in sa or tag not in sb:
            diffs.append(f"scalar {tag}: logged by only one run")
            continue
        _equal(sa[tag], sb[tag], f"scalar {tag}", diffs)
        n += len(sa[tag])
    if verbose:
        print(f"[EQUIV] compared {len(set(ca) & set(cb))} checkpoints and {len(tags)} scalar tags "
              f"({n} items); skipped timing tags: {sorted(t for t in set(sa) | set(sb) if TIMING_TAG.search(t))}")
        if ignored:
            print(f"[EQUIV] ignored by --ignore-tags: {ignored}")
    return n, diffs


def _run(ppo_rel, exp_name, ppo_args, log_path):
    cmd = [sys.executable, ppo_rel, *ppo_args, "--exp-name", exp_name]
    with open(log_path, "w") as log:
        rc = subprocess.call(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
    if rc != 0:
        raise SystemExit(f"[EQUIV] {ppo_rel} exited with {rc}; see {log_path}")
    dirs = sorted(glob.glob(os.path.join(REPO, "runs", f"*__{exp_name}__*")), key=os.path.getmtime)
    if not dirs:
        raise SystemExit(f"[EQUIV] no run directory for {exp_name}")
    return dirs[-1]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference-ref", default=DEFAULT_REFERENCE_REF,
                    help="git ref whose ppo.py is the reference (default: the pre-extraction commit)")
    ap.add_argument("--candidate-args", default="", help="extra arguments for the candidate run only (quoted)")
    ap.add_argument("--ignore-tags", default=None,
                    help="regex of scalar tags to leave out (expected candidate-only or changed diagnostics)")
    ap.add_argument("--compare-only", nargs=2, metavar=("RUN_A", "RUN_B"))
    ap.add_argument("--log-dir", default=os.path.join(REPO, "runs", "equivalence_logs"))
    ap.add_argument("ppo_args", nargs=argparse.REMAINDER, help="-- then the ppo.py arguments (without --exp-name)")
    ns = ap.parse_args(argv)
    if ns.compare_only:
        dir_a, dir_b = ns.compare_only
    else:
        ppo_args = ns.ppo_args[1:] if ns.ppo_args[:1] == ["--"] else ns.ppo_args
        os.makedirs(ns.log_dir, exist_ok=True)
        src = subprocess.check_output(["git", "show", f"{ns.reference_ref}:{PPO_REL.replace(os.sep, '/')}"], cwd=REPO)
        ref_path = os.path.join(REPO, REFERENCE_REL)
        tag = f"{int(time.time())}_{os.getpid()}"
        with open(ref_path, "wb") as f:
            f.write(src)
        try:
            dir_a = _run(REFERENCE_REL, f"equiv_ref_{tag}", ppo_args, os.path.join(ns.log_dir, f"ref_{tag}.log"))
        finally:
            os.remove(ref_path)
        extra = ns.candidate_args.split() if ns.candidate_args else []
        dir_b = _run(PPO_REL, f"equiv_new_{tag}", ppo_args + extra, os.path.join(ns.log_dir, f"new_{tag}.log"))
        print(f"[EQUIV] reference {ns.reference_ref}: {dir_a}\n[EQUIV] candidate HEAD: {dir_b}")
    n, diffs = compare_runs(dir_a, dir_b, ignore_tags=ns.ignore_tags)
    if diffs:
        print(f"[EQUIV] FAIL: {len(diffs)} differences")
        for d in diffs[:50]:
            print("  " + d)
        return 1
    print(f"[EQUIV] PASS: {n} items bitwise equal")
    return 0


if __name__ == "__main__":
    sys.exit(main())
