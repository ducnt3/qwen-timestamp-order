# GPU runtime image. CUDA user-space libs come from the pinned torch wheels (cu13); the host driver
# is injected by the NVIDIA Container Toolkit (`docker run --gpus all`). Verified host: driver 580.142.
FROM ubuntu:24.04
COPY --from=ghcr.io/astral-sh/uv:0.11.17 /uv /uvx /usr/local/bin/
ENV DEBIAN_FRONTEND=noninteractive UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy \
    UV_PYTHON_INSTALL_DIR=/opt/python PYTHONUNBUFFERED=1 HF_HOME=/hf
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates git \
    && rm -rf /var/lib/apt/lists/*
# Build context is the workspace root (papers/) so the shared lab-core package is available.
WORKDIR /work/temporal-vlm-research
# Dependency layer depends only on manifests and locks, so source edits don't reinstall torch.
COPY lab-core/pyproject.toml lab-core/README.md /work/lab-core/
COPY temporal-vlm-research/pyproject.toml temporal-vlm-research/uv.lock temporal-vlm-research/.python-version ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra gpu --no-install-project --no-install-package lab-core
COPY lab-core/src /work/lab-core/src
COPY temporal-vlm-research/README.md ./
COPY temporal-vlm-research/configs ./configs
COPY temporal-vlm-research/publication ./publication
COPY temporal-vlm-research/scripts ./scripts
COPY temporal-vlm-research/tests ./tests
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --extra gpu
ARG GIT_COMMIT=unknown
ARG GIT_DIRTY=unknown
ARG LAB_CORE_COMMIT=unknown
ARG LAB_CORE_DIRTY=unknown
ENV GIT_COMMIT=${GIT_COMMIT} GIT_DIRTY=${GIT_DIRTY} LAB_CORE_COMMIT=${LAB_CORE_COMMIT} LAB_CORE_DIRTY=${LAB_CORE_DIRTY} RESEARCH_LAB_IMAGE=research-lab:gpu \
    PATH=/work/temporal-vlm-research/.venv/bin:$PATH RESEARCH_LAB_DATA=/data
ENTRYPOINT ["research-lab"]
CMD ["doctor"]
