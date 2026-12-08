"""Typed experiment configuration. Experiment YAML references model and dataset YAML by path."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelConfig(_Strict):
    name: str
    adapter: Literal["qwen3_vl", "qwen3_5", "mock"]
    hf_id: str | None = None
    revision: str | None = None  # full commit SHA; required for non-mock
    license: str | None = None
    dtype: Literal["bfloat16", "float16", "float32", "auto"] = "bfloat16"
    attn_implementation: Literal["sdpa", "eager", "flash_attention_2"] = "sdpa"
    quantization: str = "none"
    # Per-frame pixel budget passed to the video processor (min/max pixels per frame).
    max_pixels_per_frame: int = 448 * 448
    min_pixels_per_frame: int = 128 * 128
    # Passed to apply_chat_template; Qwen3.5 defaults to thinking, which would consume the answer budget.
    enable_thinking: bool | None = None

    @field_validator("revision")
    @classmethod
    def _sha(cls, v: str | None) -> str | None:
        if v is not None and len(v) != 40:
            raise ValueError("revision must be a full 40-char commit SHA")
        return v


class DatasetConfig(_Strict):
    name: str
    adapter: Literal["tempcompass", "tvbench", "mock"]
    hf_repo: str | None = None
    revision: str | None = None
    task_format: Literal["multi-choice"] = "multi-choice"
    video_dir: str = "data/cache/videos"  # resolved relative to $RESEARCH_LAB_DATA or repo root
    manifest_path: str = "data/manifests/dataset.jsonl"
    license_note: str = ""
    # Video-grouped split. Groups are hashed into dev/test; the test split is frozen.
    dev_fraction: float = Field(0.3, gt=0, lt=1)
    split_salt: str = "tvr-split-v1"
    mock_num_videos: int = 12
    tasks: list[str] = []  # tvbench: subset of task json names


class SamplingConfig(_Strict):
    frame_budget: int = Field(8, ge=2)
    strategy: Literal["uniform"] = "uniform"
    perturbation: Literal["none", "reverse", "shuffle", "reverse_blocks", "shuffle_blocks"] = "none"
    # source: timestamps travel with frames (reverse => descending clock).
    # positional: clock stays monotonic, only frame content is permuted.
    # none: timestamp text is removed entirely (model sees only frame order).
    # reversed: the clock of the reversed sampling (descending), whatever the frame order; with chronological
    #   frames it is the only arm where the clock alone disagrees with presentation order.
    timestamp_mode: Literal["source", "positional", "none", "reversed"] = "positional"
    seed: int = 42

    @field_validator("frame_budget")
    @classmethod
    def _even(cls, v: int) -> int:
        # Qwen3-VL merges 2 consecutive frames per temporal patch; odd budgets get padded silently.
        if v % 2:
            raise ValueError("frame_budget must be even (temporal_patch_size=2)")
        return v


class SelectionConfig(_Strict):
    split: Literal["dev", "test", "all"] = "dev"
    max_samples: int | None = None
    stratify_by: str | None = "dim"
    seed: int = 42


class DecodingConfig(_Strict):
    temperature: float = 0.0
    max_new_tokens: int = 32
    do_sample: bool = False


class ExperimentConfig(_Strict):
    run_name: str
    paper: str = "paper1"
    model_config_path: str
    dataset_config_path: str
    sampling: SamplingConfig = SamplingConfig()
    selection: SelectionConfig = SelectionConfig()
    decoding: DecodingConfig = DecodingConfig()
    prompt_template_version: Literal["v1"] = "v1"
    seed: int = 42
    output_root: str = "results/runs"
    # Inside the mounted mlruns/ dir: sqlite needs a writable directory for its journal file.
    mlflow_tracking_uri: str | None = "sqlite:///mlruns/mlflow.db"
    mlflow_experiment: str = "temporal-vlm"
    flush_every: int = 10
    # Used only to compute estimated USD/question; null => cost not reported (no guessing).
    gpu_hourly_rate_usd: float | None = None


class ResolvedConfig(_Strict):
    experiment: ExperimentConfig
    model: ModelConfig
    dataset: DatasetConfig

    def fingerprint(self) -> str:
        """Hash of everything that can change predictions; tracking/output plumbing is excluded."""
        d = self.model_dump(mode="json")
        for k in ("output_root", "mlflow_tracking_uri", "mlflow_experiment", "flush_every", "gpu_hourly_rate_usd"):
            d["experiment"].pop(k, None)
        # Fields added after runs already exist are hashed only when set to a non-default value,
        # so adding a field never changes the run ID of an existing experiment.
        for section, key, default in _ADDED_FIELDS:
            if d[section].get(key) == default:
                d[section].pop(key, None)
        blob = json.dumps(d, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:12]


# (section, field, default) for every field introduced after the first recorded runs.
_ADDED_FIELDS: tuple[tuple[str, str, object], ...] = (("dataset", "tasks", []), ("model", "enable_thinking", None))


def _load_yaml(path: Path) -> dict:
    with path.open() as f:
        return yaml.safe_load(f) or {}


def load_config(path: str | Path, repo_root: Path | None = None) -> ResolvedConfig:
    path = Path(path)
    root = repo_root or find_repo_root(path)
    exp = ExperimentConfig(**_load_yaml(path))
    model = ModelConfig(**_load_yaml(root / exp.model_config_path))
    dataset = DatasetConfig(**_load_yaml(root / exp.dataset_config_path))
    if model.adapter != "mock" and not (model.hf_id and model.revision):
        raise ValueError(f"model {model.name}: hf_id and pinned revision required")
    return ResolvedConfig(experiment=exp, model=model, dataset=dataset)


def find_repo_root(start: Path) -> Path:
    for p in [start.resolve(), *start.resolve().parents]:
        if (p / "pyproject.toml").exists():
            return p
    return Path.cwd()
