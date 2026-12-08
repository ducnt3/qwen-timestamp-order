"""Provider-neutral execution interface.

Only `LocalDockerRunner` and `DryRunRunner` exist. Azure/Alibaba adapters are intentionally absent
until the owner picks a provider, region and budget cap (spec §4, §15). Nothing here provisions or
pays for anything.
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class JobSpec:
    config_path: str
    image: str
    gpu_count: int = 1
    max_runtime_s: int = 6 * 3600
    est_gpu_hourly_usd: float | None = None


@dataclass(frozen=True)
class JobPlan:
    provider: str
    command: list[str]
    est_cost_usd: float | None
    requires_human_approval: bool


class Runner(Protocol):
    provider: str

    def plan(self, job: JobSpec) -> JobPlan: ...


class LocalDockerRunner:
    provider = "local-docker"

    def plan(self, job: JobSpec) -> JobPlan:
        cmd = [
            "docker",
            "run",
            "--rm",
            "--gpus",
            "all",
            "--ipc=host",
            "-v",
            "$PWD/results:/app/results",
            "-v",
            "$RESEARCH_LAB_DATA:/data",
            "-v",
            "$HOME/.cache/huggingface:/hf",
            "-e",
            "RESEARCH_LAB_DATA=/data",
            job.image,
            "research-lab",
            "run",
            "--config",
            job.config_path,
        ]
        return JobPlan(self.provider, cmd, est_cost_usd=0.0, requires_human_approval=False)


class DryRunRunner:
    """Stand-in for a cloud provider: computes an upper-bound cost and always requires approval."""

    provider = "cloud-dry-run"

    def plan(self, job: JobSpec) -> JobPlan:
        cost = (
            job.est_gpu_hourly_usd * job.gpu_count * job.max_runtime_s / 3600
            if job.est_gpu_hourly_usd is not None
            else None
        )
        return JobPlan(self.provider, ["echo", "DRY-RUN:", shlex.quote(job.config_path)], cost, True)
