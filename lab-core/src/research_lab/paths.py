"""Path resolution. $RESEARCH_LAB_DATA relocates data caches (e.g. a large disk on the GPU host)."""

from __future__ import annotations

import os
from pathlib import Path

from research_lab.config import ResolvedConfig


def data_root(repo_root: Path) -> Path:
    env = os.environ.get("RESEARCH_LAB_DATA")
    return Path(env) if env else repo_root


def video_dir(cfg: ResolvedConfig, repo_root: Path) -> Path:
    p = Path(cfg.dataset.video_dir)
    return p if p.is_absolute() else data_root(repo_root) / p


def manifest_path(cfg: ResolvedConfig, repo_root: Path) -> Path:
    p = Path(cfg.dataset.manifest_path)
    return p if p.is_absolute() else data_root(repo_root) / p


def run_dir(cfg: ResolvedConfig, repo_root: Path, run_id: str) -> Path:
    p = Path(cfg.experiment.output_root)
    return (p if p.is_absolute() else repo_root / p) / run_id
