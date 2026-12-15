"""Typed record of a training run's configuration (CHANGELOG 163): every POLYVISION_* variable in effect plus the parsed
CLI arguments, written to the checkpoint sidecar as `training_run_config` with `training_run_config_sha256`.

This is the first step of replacing the ~191 POLYVISION_* environment variables with one typed config. For now it is a
read-only record: the environment variables stay the source of truth, and nothing reads the record back to configure
a run. Checkpoint loading ignores it (it is metadata like the other training_* keys).

Secrets are never stored: a variable or argument whose name contains KEY, TOKEN, SECRET or PASSWORD (any case) is
left out, and only its name is listed under `skipped_secret_names`.

    python -m py_rl.cleanrl.cleanrl.run_config show A
    python -m py_rl.cleanrl.cleanrl.run_config diff A B

A and B are checkpoints (X.cleanrl_model), their sidecars (X.cleanrl_model.action_interface.json) or run directories
(the newest checkpoint in it). `diff` exits 0 when the two run configs are equal, 1 otherwise.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

RUN_CONFIG_VERSION = "run_config_v1"
ENV_PREFIX = "POLYVISION_"
SECRET_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD")


def is_secret_name(name: str) -> bool:
    upper = str(name).upper()
    return any(m in upper for m in SECRET_MARKERS)


def _json_safe(value):
    """A JSON value for an argument (tuples become lists, unknown objects their str)."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    return str(value)


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str, allow_nan=True)


def sha256_of(obj) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RunConfig:
    """env: POLYVISION_* variables in effect (sorted, secrets left out); args: the parsed CLI arguments; extra: other
    trainer options (ppo_ragged's batched options); skipped_secret_names: names left out (values never stored)."""

    env: Dict[str, str] = field(default_factory=dict)
    args: Dict[str, Any] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)
    skipped_secret_names: Tuple[str, ...] = ()
    version: str = RUN_CONFIG_VERSION

    @classmethod
    def capture(cls, args=None, environ: Optional[Mapping[str, str]] = None,
                extra: Optional[Mapping[str, Any]] = None) -> "RunConfig":
        environ = os.environ if environ is None else environ
        skipped: List[str] = []
        env = {}
        for name in sorted(environ):
            if not name.startswith(ENV_PREFIX):
                continue
            if is_secret_name(name):
                skipped.append(name)
                continue
            env[name] = str(environ[name])
        raw_args = vars(args) if args is not None and not isinstance(args, Mapping) else dict(args or {})
        clean_args = {}
        for name in sorted(raw_args):
            if is_secret_name(name):
                skipped.append(f"args.{name}")
                continue
            clean_args[name] = _json_safe(raw_args[name])
        clean_extra = {}
        for name in sorted(extra or {}):
            if is_secret_name(name):
                skipped.append(f"extra.{name}")
                continue
            clean_extra[str(name)] = _json_safe(extra[name])
        return cls(env=env, args=clean_args, extra=clean_extra, skipped_secret_names=tuple(skipped))

    def to_dict(self) -> dict:
        return {"version": self.version, "env": dict(sorted(self.env.items())),
                "args": dict(sorted(self.args.items())), "extra": dict(sorted(self.extra.items())),
                "skipped_secret_names": list(self.skipped_secret_names)}

    @classmethod
    def from_dict(cls, d: Mapping) -> "RunConfig":
        return cls(env=dict(d.get("env") or {}), args=dict(d.get("args") or {}), extra=dict(d.get("extra") or {}),
                   skipped_secret_names=tuple(d.get("skipped_secret_names") or ()),
                   version=str(d.get("version") or RUN_CONFIG_VERSION))

    def sha256(self) -> str:
        return sha256_of(self.to_dict())

    def sidecar_fields(self) -> dict:
        return {"training_run_config": self.to_dict(), "training_run_config_sha256": self.sha256()}


def diff(a: RunConfig, b: RunConfig) -> List[str]:
    """Lines `section.name: a -> b` for every difference (missing values shown as <unset>)."""
    out = []
    for section in ("env", "args", "extra"):
        da, db = getattr(a, section), getattr(b, section)
        for k in sorted(set(da) | set(db)):
            va, vb = da.get(k, "<unset>"), db.get(k, "<unset>")
            if va != vb:
                out.append(f"{section}.{k}: {va!r} -> {vb!r}")
    if a.version != b.version:
        out.append(f"version: {a.version!r} -> {b.version!r}")
    return out


def sidecar_path(path: str) -> str:
    """The sidecar for a checkpoint, a sidecar, or a run directory (its newest model_checkpoint_N)."""
    if os.path.isdir(path):
        cands = glob.glob(os.path.join(path, "*.cleanrl_model.action_interface.json"))
        if not cands:
            raise FileNotFoundError(f"no checkpoint sidecar in {path}")

        def step(p):
            m = re.search(r"model_checkpoint_(\d+)\.cleanrl_model", os.path.basename(p))
            return (1, int(m.group(1))) if m else (0, os.path.getmtime(p))
        return max(cands, key=step)
    if path.endswith(".action_interface.json"):
        return path
    return path + ".action_interface.json"


def load_from_sidecar(path: str) -> Tuple[Optional[RunConfig], dict]:
    """(RunConfig or None if the sidecar predates CHANGELOG 163, the whole sidecar)."""
    with open(sidecar_path(path), "r", encoding="utf-8") as f:
        meta = json.load(f)
    rc = meta.get("training_run_config")
    return (RunConfig.from_dict(rc) if isinstance(rc, dict) else None), meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("show", help="print a checkpoint's run config and training records")
    s.add_argument("path")
    d = sub.add_parser("diff", help="differences between two checkpoints' run configs (and reward weights)")
    d.add_argument("a")
    d.add_argument("b")
    ns = ap.parse_args(argv)
    if ns.cmd == "show":
        rc, meta = load_from_sidecar(ns.path)
        if rc is None:
            print(f"{sidecar_path(ns.path)}: no training_run_config (saved before CHANGELOG 163)")
            return 1
        out = {"training_run_config_sha256": meta.get("training_run_config_sha256"), **rc.to_dict()}
        for k in ("training_reward_weights_sha256", "training_wallclock_seconds", "training_started_at"):
            if k in meta:
                out[k] = meta[k]
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0
    (ra, ma), (rb, mb) = load_from_sidecar(ns.a), load_from_sidecar(ns.b)
    if ra is None or rb is None:
        print("one of the sidecars has no training_run_config (saved before CHANGELOG 163)")
        return 1
    lines = diff(ra, rb)
    wa, wb = ma.get("training_reward_weights") or {}, mb.get("training_reward_weights") or {}
    for k in sorted(set(wa) | set(wb)):
        if wa.get(k, "<unset>") != wb.get(k, "<unset>"):
            lines.append(f"reward_weights.{k}: {wa.get(k, '<unset>')!r} -> {wb.get(k, '<unset>')!r}")
    print(f"A: {sidecar_path(ns.a)} ({ma.get('training_run_config_sha256', '?')[:12]})")
    print(f"B: {sidecar_path(ns.b)} ({mb.get('training_run_config_sha256', '?')[:12]})")
    if not lines:
        print("run configs are equal")
        return 0
    print(f"{len(lines)} difference(s):")
    for line in lines:
        print("  " + line)
    return 1


if __name__ == "__main__":
    sys.exit(main())
