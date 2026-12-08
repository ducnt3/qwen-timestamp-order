"""Factorial sweeps: model × frame budget × condition, executed with one model load per model.

Each cell is an ordinary experiment (own run dir, manifest, fingerprint), so any cell can be rerun,
resumed or reproduced on its own with `research-lab reproduce`.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict

from research_lab.config import (
    DatasetConfig,
    DecodingConfig,
    ExperimentConfig,
    ModelConfig,
    ResolvedConfig,
    SamplingConfig,
    SelectionConfig,
)


class Condition(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    perturbation: Literal["none", "reverse", "shuffle", "reverse_blocks", "shuffle_blocks"]
    timestamp_mode: Literal["source", "positional", "none", "reversed"]
    seed: int = 42

    @property
    def tag(self) -> str:
        base = {"none": "chrono"}.get(self.perturbation, self.perturbation)
        return f"{base}-ts{self.timestamp_mode}" + (f"-s{self.seed}" if self.perturbation.startswith("shuffle") else "")


class SweepConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    sweep_name: str
    paper: str = "paper1"
    model_config_paths: list[str]
    dataset_config_path: str
    frame_budgets: list[int]
    conditions: list[Condition]
    selection: SelectionConfig
    decoding: DecodingConfig = DecodingConfig()
    prompt_template_version: Literal["v1"] = "v1"
    mlflow_experiment: str = "temporal-vlm-phase2"


def load_sweep(path: Path) -> SweepConfig:
    return SweepConfig(**yaml.safe_load(path.read_text()))


def expand(sweep: SweepConfig, root: Path) -> list[tuple[str, ResolvedConfig]]:
    """Ordered list of (model_config_path, cell config); order = model, budget, condition."""
    dataset = DatasetConfig(**yaml.safe_load((root / sweep.dataset_config_path).read_text()))
    cells = []
    for mpath in sweep.model_config_paths:
        model = ModelConfig(**yaml.safe_load((root / mpath).read_text()))
        for k in sweep.frame_budgets:
            for c in sweep.conditions:
                exp = ExperimentConfig(
                    run_name=f"{sweep.sweep_name}-{model.name}-{k}f-{c.tag}",
                    paper=sweep.paper,
                    model_config_path=mpath,
                    dataset_config_path=sweep.dataset_config_path,
                    sampling=SamplingConfig(
                        frame_budget=k, perturbation=c.perturbation, timestamp_mode=c.timestamp_mode, seed=c.seed
                    ),
                    selection=sweep.selection,
                    decoding=sweep.decoding,
                    prompt_template_version=sweep.prompt_template_version,
                    mlflow_experiment=sweep.mlflow_experiment,
                )
                cells.append((mpath, ResolvedConfig(experiment=exp, model=model, dataset=dataset)))
    return cells


def run_sweep(sweep: SweepConfig, root: Path, only_model: str | None = None, dry_run: bool = False) -> Path:
    from research_lab.evaluation.pipeline import evaluate_run
    from research_lab.inference.runner import make_run_id, run
    from research_lab.models import load_model

    cells = expand(sweep, root)
    index_path = root / "results" / "sweeps" / f"{sweep.sweep_name}.json"
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index = {
        "sweep_name": sweep.sweep_name,
        "config": sweep.model_dump(mode="json"),
        "runs": [
            {"run_id": make_run_id(c), "model": c.model.name, "frame_budget": c.experiment.sampling.frame_budget}
            | c.experiment.sampling.model_dump()
            for _, c in cells
        ],
    }
    index_path.write_text(json.dumps(index, indent=2))
    if dry_run:
        return index_path
    loaded: tuple[str, object] | None = None
    for mpath, cfg in cells:
        if only_model and cfg.model.name != only_model:
            continue
        run_id = make_run_id(cfg)
        summary_path = root / "results" / "runs" / run_id / "summary.json"
        if summary_path.exists() and json.loads(summary_path.read_text()).get("complete"):
            continue
        if loaded is None or loaded[0] != mpath:
            loaded = None
            gc.collect()
            _empty_cuda_cache()
            loaded = (mpath, load_model(cfg.model))
        out = run(cfg, root, run_id=run_id, model=loaded[1])
        evaluate_run(out, root)
    return index_path


def _empty_cuda_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
