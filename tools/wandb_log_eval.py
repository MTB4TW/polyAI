#!/usr/bin/env python
"""Log a finished Phase 1 or polybots combat evaluation to W&B as a read-only copy of the results.

Git stays the source of truth for results; this makes them visible next to the
checkpoint and training runs in W&B. It creates one W&B run (job type
"evaluation", named after the evaluation folder) with:

  - summary metrics per policy (mean SPT, median, 95% CI) and the built-in
    paired comparisons against the baselines,
  - optionally, the paired difference against a reference evaluation,
  - a per-map table of every policy's SPT,
  - the evaluation folder itself as an artifact of type "polyvision-evaluation",
  - optionally, a lineage link to the checkpoint artifact that was evaluated.

A polybots combat evaluation (summary.json schema_version polybots_eval_*, from tools/evaluate_polybots.py or
tools/eval_protocol.py; CHANGELOG 166) gets instead: per-opponent summary metrics (<opponent>/win_rate, ...), the
folder's paired.json against its baseline when present (vs_baseline/<opponent>/difference, standard_error, ...), a
per-opponent table, tags "polybots" and "diagnostic", and the same evaluation artifact. --reference is Phase 1 only.

Usage:
    python tools/wandb_log_eval.py EVAL [--reference REF] [--checkpoint-artifact NAME[:VERSION]]

EVAL and REF are folder paths or folder names under outputs/evaluations/.
Project and entity come from --project/--entity, else WANDB_PROJECT/WANDB_ENTITY,
else project "polyAI" under your default W&B entity.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_evals import ComparisonError, paired_comparison, resolve  # noqa: E402

DEFAULT_PROJECT = "polyAI"
CHECKPOINT_ARTIFACT_TYPE = "polyvision-checkpoint"
EVALUATION_ARTIFACT_TYPE = "polyvision-evaluation"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def summary_metrics(summary: dict) -> dict:
    metrics = {}
    for policy, stats in summary.get("policies", {}).items():
        headline = stats[stats["headline_level"]]
        low, high = headline["mean_ci95"]
        metrics.update({
            f"{policy}/mean_spt": headline["mean"],
            f"{policy}/median_spt": headline["median"],
            f"{policy}/ci95_low": low,
            f"{policy}/ci95_high": high,
            f"{policy}/maps": stats["maps"],
            f"{policy}/episodes": stats["episodes"],
        })
    for name, paired in (summary.get("paired") or {}).items():
        if not paired:
            continue
        low, high = paired["mean_difference_ci95"]
        metrics.update({
            f"paired/{name}/mean_difference": paired["mean_difference"],
            f"paired/{name}/ci95_low": low,
            f"paired/{name}/ci95_high": high,
            f"paired/{name}/wins": paired["wins"],
            f"paired/{name}/ties": paired["ties"],
            f"paired/{name}/losses": paired["losses"],
        })
    return metrics


POLYBOTS_SCHEMA_PREFIX = "polybots_eval"


def is_polybots(summary: dict) -> bool:
    return str(summary.get("schema_version", "")).startswith(POLYBOTS_SCHEMA_PREFIX)


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value


def opponent_label(name: str) -> str:
    """A W&B-safe opponent label: 'snapshot:/abs/.../model_checkpoint_5.cleanrl_model' -> 'snapshot:<run>_<file stem>'
    (no local path, no '/', which W&B uses for panel sections)."""
    name = str(name)
    if name.startswith("snapshot:"):
        p = Path(name[len("snapshot:"):])
        name = f"snapshot:{p.parent.name}_{p.stem}" if p.parent.name else f"snapshot:{p.stem}"
    return name.replace("/", "_")


def polybots_metrics(summary: dict, paired: dict | None = None) -> dict:
    """<opponent>/<metric> for every numeric per-opponent statistic, plus paired.json's differences."""
    metrics = {"games": summary.get("games")}
    for name, stats in sorted((summary.get("by_opponent") or {}).items()):
        opponent = opponent_label(name)
        for key, value in sorted(stats.items()):
            if _number(value) is not None:
                metrics[f"{opponent}/{key}"] = value
    for name, cmp in sorted(((paired or {}).get("by_opponent") or {}).items()):
        opponent = opponent_label(name)
        for key in ("difference", "standard_error", "candidate_win_rate", "baseline_win_rate",
                    "candidate_only_wins", "baseline_only_wins", "games"):
            if _number(cmp.get(key)) is not None:
                metrics[f"vs_baseline/{opponent}/{key}"] = cmp[key]
        for name, m in sorted((cmp.get("metrics") or {}).items()):
            for key in ("difference", "standard_error"):
                if _number(m.get(key)) is not None:
                    metrics[f"vs_baseline/{opponent}/{name}/{key}"] = m[key]
    if paired and paired.get("baseline"):
        metrics["vs_baseline/evaluation"] = Path(str(paired["baseline"])).name
    return {k: v for k, v in metrics.items() if v is not None}


def polybots_config(config: dict, folder: Path) -> dict:
    model_path = config.get("model_path")
    seeds = config.get("seeds")
    return {
        "evaluation_id": folder.name,
        "evaluation_kind": "polybots",
        "canonical": False,
        "label": config.get("label"),
        "protocol": (config.get("protocol") or {}).get("name") if isinstance(config.get("protocol"), dict) else
        config.get("protocol"),
        "policy": config.get("policy"),
        "unit_safety": config.get("unit_safety"),
        "opponents": [opponent_label(o) for o in config.get("opponents") or []],
        "seeds": seeds,
        "seats": config.get("seats"),
        "evaluation_seed": config.get("seed"),
        "learner_tribe": config.get("learner_tribe"),
        "engine_rules_version": config.get("engine_rules_version"),
        "environment_version": config.get("environment_version"),
        "checkpoint": Path(model_path).name if model_path else None,
        "run": Path(model_path).parent.name if model_path else None,
        "checkpoint_sha256": config.get("checkpoint_sha256") or config.get("model_sha256"),
    }


def polybots_rows(summary: dict) -> tuple[list[str], list[list]]:
    by_opp = summary.get("by_opponent") or {}
    keys = sorted({k for stats in by_opp.values() for k, v in stats.items() if _number(v) is not None})
    return ["opponent"] + keys, [[opponent_label(opp)] + [stats.get(k) for k in keys]
                                 for opp, stats in sorted(by_opp.items())]


def log_polybots(wandb, folder: Path, config: dict, summary: dict, args) -> None:
    project = args.project or os.environ.get("WANDB_PROJECT") or DEFAULT_PROJECT
    entity = args.entity or os.environ.get("WANDB_ENTITY") or None
    paired = load_json(folder / "paired.json") or None
    run_config = polybots_config(config, folder)
    run = wandb.init(project=project, entity=entity, job_type="evaluation", name=folder.name,
                     tags=["polybots", "diagnostic", str(run_config.get("policy") or "unknown-policy")],
                     config=run_config)
    warnings = []
    if args.reference:
        warnings.append("--reference is Phase 1 only; a polybots evaluation logs its own paired.json")
    if args.checkpoint_artifact:
        ref = args.checkpoint_artifact if ":" in args.checkpoint_artifact else f"{args.checkpoint_artifact}:latest"
        try:
            run.use_artifact(ref, type=CHECKPOINT_ARTIFACT_TYPE)
        except Exception as e:  # missing artifact should not lose the evaluation log
            warnings.append(f"could not link checkpoint artifact {ref}: {e}")
    metrics = polybots_metrics(summary, paired)
    run.summary.update(metrics)
    columns, rows = polybots_rows(summary)
    run.log({"by_opponent": wandb.Table(columns=columns, data=rows)})
    results = wandb.Artifact(folder.name, type=EVALUATION_ARTIFACT_TYPE,
                             metadata={"canonical": False, "kind": "polybots", "label": config.get("label"),
                                       "checkpoint": run_config.get("checkpoint")})
    results.add_dir(str(folder))
    run.log_artifact(results)
    for w in warnings:
        print(f"WARNING: {w}", file=sys.stderr)
    rates = ", ".join(f"{k.split('/')[0]} {v:.3f}" for k, v in metrics.items()
                      if k.endswith("/win_rate") and not k.startswith("vs_baseline/"))
    print(f"logged {folder.name} to W&B (polybots diagnostic): {run.url}" + (f"  (win rate {rates})" if rates else ""))
    run.finish()


def resolve_any(path_or_id: str) -> Path | None:
    """A Phase 1 folder (compare_evals.resolve: per_map.csv) or a polybots one (summary.json schema polybots_eval_*),
    given as a path or a folder name under outputs/evaluations/."""
    try:
        return resolve(path_or_id)
    except ComparisonError:
        pass
    root = Path(__file__).resolve().parents[1] / "outputs" / "evaluations"
    for candidate in (Path(path_or_id), root / path_or_id):
        if is_polybots(load_json(candidate / "summary.json")):
            return candidate
    return None


def per_map_rows(folder: Path) -> tuple[list[str], list[list]]:
    by_map: dict[str, dict] = {}
    policies: list[str] = []
    with (folder / "per_map.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["policy"] not in policies:
                policies.append(row["policy"])
            by_map.setdefault(row["map_filename"], {})[row["policy"]] = float(row["mean_spt"])
    columns = ["map"] + [f"{p}_spt" for p in policies]
    rows = [[m] + [scores.get(p) for p in policies] for m, scores in sorted(by_map.items())]
    return columns, rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("evaluation")
    p.add_argument("--reference", help="evaluation to compare against (paired, ppo_argmax)")
    p.add_argument("--checkpoint-artifact", help="checkpoint artifact that was evaluated, e.g. NAME or NAME:v0")
    p.add_argument("--project")
    p.add_argument("--entity")
    args = p.parse_args()

    try:
        import wandb
    except ModuleNotFoundError:
        sys.exit("wandb is not installed in this environment: pip install wandb")

    folder = resolve_any(args.evaluation)
    if folder is None:
        sys.exit(f"No evaluation folder (per_map.csv, or a polybots summary.json) found for: {args.evaluation}")
    config = load_json(folder / "config.json")
    summary = load_json(folder / "summary.json")
    if not summary:
        sys.exit(f"{folder}: summary.json missing; is the evaluation finished?")
    if is_polybots(summary):
        log_polybots(wandb, folder, config, summary, args)
        return

    checkpoint_meta = config.get("checkpoint_metadata") or {}
    canonical = bool(config.get("canonical"))
    project = args.project or os.environ.get("WANDB_PROJECT") or DEFAULT_PROJECT
    entity = args.entity or os.environ.get("WANDB_ENTITY") or None

    run = wandb.init(
        project=project,
        entity=entity,
        job_type="evaluation",
        name=folder.name,
        tags=[config.get("pool", "unknown-pool"), "canonical" if canonical else "noncanonical",
              checkpoint_meta.get("network_arch", "mlp")],
        config={
            "evaluation_id": folder.name,
            "pool": config.get("pool"),
            "canonical": canonical,
            "classification": config.get("classification"),
            "evaluation_seed": config.get("evaluation_seed"),
            "repeats_per_map": config.get("repeats_per_stochastic_map"),
            "evaluated_map_count": config.get("evaluated_map_count"),
            "checkpoint_sha256": config.get("checkpoint_sha256"),
            "network_arch": checkpoint_meta.get("network_arch", "mlp"),
            "actor_mode": checkpoint_meta.get("actor_mode"),
            "environment_version": checkpoint_meta.get("phase1_environment_version"),
            "git_commit": (config.get("runtime") or {}).get("git_commit"),
            "git_dirty": (config.get("runtime") or {}).get("git_dirty"),
        },
    )
    warnings = []

    if args.checkpoint_artifact:
        ref = args.checkpoint_artifact if ":" in args.checkpoint_artifact else f"{args.checkpoint_artifact}:latest"
        try:
            checkpoint = run.use_artifact(ref, type=CHECKPOINT_ARTIFACT_TYPE)
            expected = (checkpoint.metadata or {}).get("model_sha256")
            if expected and expected != config.get("checkpoint_sha256"):
                warnings.append(f"checkpoint artifact {ref} has sha256 {expected[:16]}..., but the evaluation "
                                f"used {str(config.get('checkpoint_sha256'))[:16]}...; lineage link may be wrong")
        except Exception as e:  # missing artifact should not lose the evaluation log
            warnings.append(f"could not link checkpoint artifact {ref}: {e}")

    metrics = summary_metrics(summary)
    if args.reference:
        try:
            comparison = paired_comparison(args.reference, folder)
            low, high = comparison["difference_ci95"]
            metrics.update({
                "vs_reference/evaluation": comparison["baseline"]["evaluation"],
                "vs_reference/reference_mean_spt": comparison["baseline"]["mean_spt"],
                "vs_reference/mean_difference": comparison["mean_difference"],
                "vs_reference/ci95_low": low,
                "vs_reference/ci95_high": high,
                "vs_reference/wins": comparison["wins"],
                "vs_reference/ties": comparison["ties"],
                "vs_reference/losses": comparison["losses"],
            })
            warnings.extend(comparison["warnings"])
        except ComparisonError as e:
            warnings.append(f"reference comparison skipped: {e}")
            metrics["vs_reference/error"] = str(e)
    run.summary.update(metrics)

    columns, rows = per_map_rows(folder)
    run.log({"per_map": wandb.Table(columns=columns, data=rows)})

    results = wandb.Artifact(folder.name, type=EVALUATION_ARTIFACT_TYPE,
                             metadata={"canonical": canonical, "pool": config.get("pool"),
                                       "checkpoint_sha256": config.get("checkpoint_sha256")})
    results.add_dir(str(folder))
    run.log_artifact(results)

    for w in warnings:
        print(f"WARNING: {w}", file=sys.stderr)
    headline = metrics.get("ppo_argmax/mean_spt")
    print(f"logged {folder.name} to W&B: {run.url}" + (f"  (ppo_argmax {headline:.2f} SPT)" if headline is not None else ""))
    run.finish()


if __name__ == "__main__":
    main()
