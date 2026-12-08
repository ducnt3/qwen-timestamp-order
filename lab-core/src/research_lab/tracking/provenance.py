"""Collect reproducibility provenance: git state, environment, container digest. Never reads secrets."""

from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

PACKAGES = ["torch", "transformers", "accelerate", "av", "numpy", "pandas", "mlflow", "research-lab", "lab-core"]
# Root of the lab-core checkout (src/research_lab/tracking/provenance.py -> lab-core/).
LAB_CORE_ROOT = Path(__file__).resolve().parents[3]


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def git_state(repo_root: Path) -> dict:
    # Inside the container the build bakes GIT_COMMIT/GIT_DIRTY since .git is not copied.
    commit = _git(["rev-parse", "HEAD"], repo_root) or os.environ.get("GIT_COMMIT")
    status = _git(["status", "--porcelain", "--untracked-files=no"], repo_root)
    dirty = bool(status) if status is not None else os.environ.get("GIT_DIRTY", "unknown") == "1"
    # The harness is a separate repo; record its commit too so a run traces to both.
    core_commit = _git(["rev-parse", "HEAD"], LAB_CORE_ROOT) or os.environ.get("LAB_CORE_COMMIT")
    core_status = _git(["status", "--porcelain", "--untracked-files=no"], LAB_CORE_ROOT)
    core_dirty = bool(core_status) if core_status is not None else os.environ.get("LAB_CORE_DIRTY", "unknown") == "1"
    return {"git_commit": commit, "git_dirty": dirty, "lab_core_commit": core_commit, "lab_core_dirty": core_dirty}


def package_versions() -> dict:
    out = {}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def environment() -> dict:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname_sha8": hashlib.sha256(platform.node().encode()).hexdigest()[:8],
        "container_image": os.environ.get("RESEARCH_LAB_IMAGE"),
        "container_digest": os.environ.get("RESEARCH_LAB_IMAGE_DIGEST"),
        "packages": package_versions(),
    }
