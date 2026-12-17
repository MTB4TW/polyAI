#!/usr/bin/env python
"""Move a training run to another computer through one W&B artifact, so it can be resumed there.

`tools/wandb_checkpoint.py` shares one checkpoint (model + sidecar + critic). Resuming a league run needs more: the
newest checkpoint's resume bundle (optimizer, RNG, return normaliser), the run's earlier checkpoints (the league's
self-play snapshots), its W&B run id and Elo window, and the checkpoints it started from. This tool uploads files
under their repo-relative paths and restores them to the same paths, verifying SHA-256 on download.

What `upload RUN_DIR` takes from the run directory: every model_checkpoint_N.cleanrl_model with its
.action_interface.json (league snapshots), the newest checkpoint's .privileged_critic.pt and .resume.pt (only the
newest; the older resume bundles are not needed), latest.cleanrl_model (+ sidecar), wandb_run_id.txt and
elo_window.json. Not taken: TensorBoard event files and LATEST_RESUME.json (it holds an absolute path; resume falls
back to the newest .resume.pt). `--also PATH` adds more checkpoints (each with its sidecar, critic and resume bundle
when present), such as the run's init and league anchors.

Usage:
    python tools/wandb_run_bundle.py upload runs/RUN_DIR --name NAME [--also runs/.../X.cleanrl_model ...]
    python tools/wandb_run_bundle.py download NAME:latest            # restores into the repo root
Weights never go into git (CLAUDE.md rule 3); this is the W&B route. Run `wandb login` once first.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ARTIFACT_TYPE = "polyvision-run-bundle"
CKPT_RE = re.compile(r"^model_checkpoint_(\d+)\.cleanrl_model$")
EXTRAS = (".action_interface.json", ".privileged_critic.pt", ".resume.pt")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_files(run_dir: Path) -> list[Path]:
    ckpts = sorted((int(m.group(1)), p) for p in run_dir.iterdir() if (m := CKPT_RE.match(p.name)))
    if not ckpts:
        raise SystemExit(f"no model_checkpoint_N.cleanrl_model in {run_dir}")
    newest = ckpts[-1][1]
    if not Path(str(newest) + ".resume.pt").is_file():
        raise SystemExit(f"the newest checkpoint {newest.name} has no .resume.pt")
    files = []
    for _, p in ckpts:
        files += [p, Path(str(p) + ".action_interface.json")]
    files += [Path(str(newest) + ".privileged_critic.pt"), Path(str(newest) + ".resume.pt")]
    for name in ("latest.cleanrl_model", "latest.cleanrl_model.action_interface.json", "wandb_run_id.txt",
                 "elo_window.json"):
        files.append(run_dir / name)
    return [f for f in files if f.is_file()]


def checkpoint_files(model: Path) -> list[Path]:
    if not model.is_file():
        raise SystemExit(f"missing {model}")
    return [model] + [Path(str(model) + s) for s in EXTRAS if Path(str(model) + s).is_file()]


def rel(path: Path) -> str:
    return path.resolve().relative_to(REPO).as_posix()


def project_and_entity(args):
    return (args.project or os.environ.get("WANDB_PROJECT") or "polyAI",
            args.entity or os.environ.get("WANDB_ENTITY") or "polyai-stanford")


def upload(args) -> None:
    import wandb

    files = run_files(Path(args.run_dir))
    for extra in args.also or ():
        files += checkpoint_files(Path(extra))
    files = list(dict.fromkeys(f.resolve() for f in files))
    manifest = {rel(f): sha256(f) for f in files}
    size = sum(f.stat().st_size for f in files)
    print(f"{len(files)} files, {size / 1e6:.0f} MB")
    if args.dry_run:
        for k in manifest:
            print(" ", k)
        return
    project, entity = project_and_entity(args)
    run = wandb.init(project=project, entity=entity, job_type="upload-run-bundle", name=f"upload-{args.name}")
    art = wandb.Artifact(args.name, type=ARTIFACT_TYPE, metadata={"files": manifest, "run_dir": rel(Path(args.run_dir))})
    for f in files:
        art.add_file(str(f), name=rel(f))
    logged = run.log_artifact(art)
    logged.wait()
    print(f"uploaded {run.entity}/{project}/{args.name}:{logged.version}")
    run.finish()


def download(args) -> None:
    import wandb

    project, entity = project_and_entity(args)
    ref = args.artifact if "/" in args.artifact else f"{entity}/{project}/{args.artifact}"
    art = wandb.Api().artifact(ref, type=ARTIFACT_TYPE)
    dest = Path(args.dest).resolve() if args.dest else REPO
    art.download(root=str(dest))
    bad = [k for k, h in art.metadata["files"].items() if sha256(dest / k) != h]
    if bad:
        raise SystemExit(f"SHA-256 mismatch: {bad}")
    print(f"restored {len(art.metadata['files'])} files under {dest}; run dir {art.metadata['run_dir']}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--project")
    p.add_argument("--entity")
    sub = p.add_subparsers(dest="cmd", required=True)
    up = sub.add_parser("upload")
    up.add_argument("run_dir")
    up.add_argument("--name", required=True)
    up.add_argument("--also", nargs="*", help="more checkpoints to include (init, league anchors)")
    up.add_argument("--dry-run", action="store_true")
    down = sub.add_parser("download")
    down.add_argument("artifact", help="NAME:VERSION or entity/project/NAME:VERSION")
    down.add_argument("--dest", help="repo root to restore into (default: this repo)")
    a = p.parse_args()
    upload(a) if a.cmd == "upload" else download(a)


if __name__ == "__main__":
    sys.exit(main())
