"""Thin MLflow wrapper. Run artifacts on disk are the source of truth; MLflow is an index over them."""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, f"{key}."))
        else:
            out[key] = v
    return out


def log_run(
    tracking_uri: str | None, experiment: str, run_id: str, params: dict, metrics: dict, artifact_dir: Path
) -> str | None:
    if not tracking_uri:
        return None
    import mlflow

    # MLflow prints run banners to stdout; keep stdout reserved for the CLI's JSON output.
    with contextlib.redirect_stdout(sys.stderr):
        return _log(mlflow, tracking_uri, experiment, run_id, params, metrics, artifact_dir)


def _log(mlflow, tracking_uri, experiment, run_id, params, metrics, artifact_dir) -> str:
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_id) as r:
        flat = {k: str(v)[:500] for k, v in _flatten(params).items()}
        mlflow.log_params(flat)
        mlflow.log_metrics(
            {
                k: float(v)
                for k, v in _flatten(metrics).items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            }
        )
        mlflow.set_tag("research_lab.run_id", run_id)
        mlflow.log_artifacts(str(artifact_dir), artifact_path="run")
        return r.info.run_id
