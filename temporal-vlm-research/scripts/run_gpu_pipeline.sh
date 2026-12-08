#!/usr/bin/env bash
# One-command GPU run on a Docker + NVIDIA host. Idempotent: dataset prep and runs resume.
# Usage: scripts/run_gpu_pipeline.sh configs/experiments/smoke_qwen3vl4b_8frames.yaml
set -euo pipefail
CONFIG=${1:?experiment config path}
cd "$(dirname "$0")/.."
export RESEARCH_LAB_DATA=${RESEARCH_LAB_DATA:-$PWD/data}
mkdir -p "$RESEARCH_LAB_DATA" results mlruns
export HOST_UID=$(id -u) HOST_GID=$(id -g)
export GIT_COMMIT=$(git rev-parse HEAD 2>/dev/null || echo unknown)
export GIT_DIRTY=$([ -z "$(git status --porcelain --untracked-files=no 2>/dev/null)" ] && echo 0 || echo 1)
export LAB_CORE_COMMIT=$(git -C ../lab-core rev-parse HEAD 2>/dev/null || echo unknown)
export LAB_CORE_DIRTY=$([ -z "$(git -C ../lab-core status --porcelain --untracked-files=no 2>/dev/null)" ] && echo 0 || echo 1)
docker compose build lab
export RESEARCH_LAB_IMAGE_DIGEST=$(docker image inspect research-lab:gpu --format '{{.Id}}')
DC="docker compose run --rm lab"
$DC doctor --require-gpu > results/doctor-latest.json
$DC datasets prepare --config "$CONFIG"
$DC datasets validate --config "$CONFIG"
$DC run --config "$CONFIG"
