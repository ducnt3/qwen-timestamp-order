"""Evaluate a run directory and compare runs for reproducibility."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from research_lab import paths
from research_lab.config import ResolvedConfig
from research_lab.datasets import read_manifest
from research_lab.evaluation.scorer import load_predictions, score
from research_lab.tracking.mlflow_tracker import log_run


def load_run_config(run_path: Path) -> ResolvedConfig:
    return ResolvedConfig(**json.loads((run_path / "config.resolved.json").read_text()))


def evaluate_run(run_path: Path, repo_root: Path, log_mlflow: bool = True) -> dict:
    cfg = load_run_config(run_path)
    manifest = json.loads((run_path / "manifest.json").read_text())
    samples, sha = read_manifest(paths.manifest_path(cfg, repo_root))
    if sha != manifest["dataset_manifest_checksum"]:
        raise RuntimeError("dataset manifest checksum mismatch; refusing to score")
    selected = set(json.loads((run_path / "selection.json").read_text()))
    preds = load_predictions(run_path / "predictions.jsonl")
    preds = preds[preds.question_id.isin(selected)]
    per, summary = score(preds, [s for s in samples if s.question_id in selected])
    per.to_csv(run_path / "scores.csv", index=False)
    res_path = run_path / "resources.json"
    resources = json.loads(res_path.read_text()) if res_path.exists() else {}
    n = max(summary["n_scored"], 1)
    gpu_s = resources.get("gpu_seconds_this_session")
    rate = cfg.experiment.gpu_hourly_rate_usd
    summary.update(
        {
            "run_id": manifest["run_id"],
            "n_selected": len(selected),
            "complete": summary["n_scored"] == len(selected),
            "peak_vram_gib": (resources.get("peak_vram_bytes") or 0) / 2**30 or None,
            "gpu_seconds_per_question": (gpu_s / n) if gpu_s else None,
            "est_usd_per_1000_questions": (gpu_s / n * 1000 / 3600 * rate) if (gpu_s and rate is not None) else None,
            "mean_video_tokens": float(preds.video_tokens.mean()) if "video_tokens" in preds and len(preds) else None,
            "evaluated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
    )
    (run_path / "summary.json").write_text(json.dumps(summary, indent=2))
    if log_mlflow:
        mlflow_uri = cfg.experiment.mlflow_tracking_uri
        if mlflow_uri and mlflow_uri.startswith("sqlite:///") and not mlflow_uri.startswith("sqlite:////"):
            mlflow_uri = f"sqlite:///{repo_root / mlflow_uri.removeprefix('sqlite:///')}"
        summary["mlflow_run_id"] = log_run(
            mlflow_uri,
            cfg.experiment.mlflow_experiment,
            manifest["run_id"],
            params={k: v for k, v in manifest.items() if k != "environment"},
            metrics={k: v for k, v in summary.items() if k != "by_dim"}
            | {f"acc_{d}": v["accuracy"] for d, v in summary.get("by_dim", {}).items()},
            artifact_dir=run_path,
        )
        (run_path / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def compare_runs(a: Path, b: Path) -> dict:
    pa = load_predictions(a / "predictions.jsonl").set_index("question_id")
    pb = load_predictions(b / "predictions.jsonl").set_index("question_id")
    common = pa.index.intersection(pb.index)
    same_resp = pa.loc[common, "response"] == pb.loc[common, "response"]
    sa, sb = (pd.read_csv(p / "scores.csv").set_index("question_id") for p in (a, b))
    cs = sa.index.intersection(sb.index)
    same_pred = sa.loc[cs, "pred"].fillna("∅") == sb.loc[cs, "pred"].fillna("∅")
    return {
        "run_a": a.name,
        "run_b": b.name,
        "n_common": int(len(common)),
        "response_exact_match_rate": float(same_resp.mean()) if len(common) else None,
        "parsed_choice_match_rate": float(same_pred.mean()) if len(cs) else None,
        "mismatched_question_ids": sorted(same_pred[~same_pred].index.tolist()),
        "accuracy_a": float(sa.correct.mean()),
        "accuracy_b": float(sb.correct.mean()),
    }
