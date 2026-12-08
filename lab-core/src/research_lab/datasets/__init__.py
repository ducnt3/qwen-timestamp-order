from pathlib import Path

from research_lab.config import DatasetConfig
from research_lab.datasets.base import Sample, read_manifest, select_samples, write_manifest

__all__ = ["Sample", "read_manifest", "write_manifest", "select_samples", "build_manifest"]


def build_manifest(cfg: DatasetConfig, video_dir: Path, download: bool = True) -> list[Sample]:
    if cfg.adapter == "mock":
        from research_lab.datasets.mock import MockAdapter

        return MockAdapter(cfg, video_dir).build_manifest()
    if cfg.adapter == "tvbench":
        from research_lab.datasets.tvbench import TVBenchAdapter

        return TVBenchAdapter(cfg, video_dir, download=download).build_manifest()
    from research_lab.datasets.tempcompass import TempCompassAdapter

    ad = TempCompassAdapter(cfg, video_dir, download=download)
    ad.ensure_videos()
    return ad.build_manifest()
