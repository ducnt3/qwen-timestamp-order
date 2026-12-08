"""Environment diagnostics. Reports presence of credentials only as booleans, never values."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from research_lab.tracking.provenance import environment


def _cmd(args: list[str]) -> str | None:
    if not shutil.which(args[0]):
        return None
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=15, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _torch_info() -> dict:
    try:
        import torch
    except ImportError:
        return {"installed": False}
    info = {
        "installed": True,
        "version": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(
            gpu=p.name,
            vram_gib=round(p.total_memory / 2**30, 1),
            compute_capability=f"{p.major}.{p.minor}",
            bf16=torch.cuda.is_bf16_supported(),
            gpu_count=torch.cuda.device_count(),
        )
        try:
            x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
            info["matmul_ok"] = bool(torch.isfinite(x @ x).all().item())
        except Exception as exc:  # report, don't crash doctor
            info["matmul_ok"] = f"failed: {exc}"
    return info


def _transformers_info() -> dict:
    try:
        import transformers
        from transformers import Qwen3VLForConditionalGeneration  # noqa: F401

        return {"version": transformers.__version__, "qwen3_vl": True}
    except ImportError as exc:
        return {"version": None, "qwen3_vl": False, "error": str(exc)[:200]}


def run_doctor(data_root: Path) -> dict:
    env = environment()
    smi = _cmd(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
    docker_rt = _cmd(["docker", "info", "--format", "{{json .Runtimes}}"])
    du = shutil.disk_usage(data_root if data_root.exists() else Path.cwd())
    hf_token = bool(os.environ.get("HF_TOKEN")) or (Path.home() / ".cache/huggingface/token").exists()
    report = {
        "environment": env,
        "in_container": Path("/.dockerenv").exists(),
        "nvidia_smi": smi,
        "docker": {
            "cli": shutil.which("docker") is not None,
            "nvidia_runtime": ("nvidia" in docker_rt) if docker_rt else None,
        },
        "ffmpeg_cli": shutil.which("ffmpeg") is not None,
        "torch": _torch_info(),
        "transformers": _transformers_info(),
        "data_root": str(data_root),
        "disk_free_gib": round(du.free / 2**30, 1),
        "credentials_present": {"hf_token": hf_token, "mlflow_uri_env": bool(os.environ.get("MLFLOW_TRACKING_URI"))},
    }
    t = report["torch"]
    report["verdict"] = {
        "cpu_mock_pipeline": True,
        "gpu_inference": bool(
            t.get("cuda_available") and t.get("matmul_ok") is True and report["transformers"]["qwen3_vl"]
        ),
        "disk_ok_for_tempcompass": report["disk_free_gib"] > 30,
    }
    return report
