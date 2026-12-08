# temporal-vlm-research

This repository runs reproducible evaluations of temporal reasoning in open video-language models. The variables are frame budget, temporal perturbation and model scale. The spec is `../AI_Research_Lab_Implementation_Spec.md`. Agent rules are in `AGENTS.md`. Workspace playbook and lessons learned: `../playbook/`.

**Status:** Phase 0 docs are drafted and await the research lead's approval. A Phase 1 vertical slice is implemented: TempCompass multi-choice with Qwen3-VL-4B at 8 frames, uniform sampling.

## Layout
```
configs/        model / dataset / experiment YAML (revisions pinned)
../lab-core/     shared harness (package research_lab, CLI research-lab), installed as a uv path dependency;
                 extracted from this repo on 2026-11-22. Runs before that date were made with the in-repo copy.
research/       literature matrix, novelty, protocol, licenses, decisions
publication/    venues.yaml (unverified fields = null), checklists, submission tracker
results/runs/   raw run artifacts (git-ignored)    results/verified/  promoted runs only
```

## Quick start (CPU, no GPU or data needed)
```bash
uv sync --group dev                 # uv >= 0.11; needs ../lab-core next to this repo
uv run pytest -q                    # paper-specific tests; harness tests: cd ../lab-core && uv run --group dev pytest -q
uv run research-lab doctor
uv run research-lab datasets prepare --config configs/experiments/mock_ci.yaml
uv run research-lab run --config configs/experiments/mock_ci.yaml
```

## GPU pilot (RTX 4090 host with Docker and the NVIDIA Container Toolkit)
```bash
export RESEARCH_LAB_DATA=$HOME/research-lab-data     # videos, about 0.5 GB
scripts/run_gpu_pipeline.sh configs/experiments/smoke_qwen3vl4b_8frames.yaml   # 10 questions
scripts/run_gpu_pipeline.sh configs/experiments/pilot_qwen3vl4b_8frames.yaml   # 100 questions
docker compose run --rm lab reproduce --run-id <run_id>                        # rerun and diff
docker compose --profile ui up mlflow                                          # http://127.0.0.1:5000
```
The Docker build context is the workspace root (`..`), so `lab-core/` and this repo must sit side by side on the GPU host (sync both, e.g. `rsync -a --exclude .venv ../lab-core ./ ai-pc:~/Projects/`, with no `--delete` because results live there). The script builds the image, runs `doctor --require-gpu`, prepares and validates the dataset manifest, then runs and evaluates. An interrupted run resumes by question ID.

Run artifacts are written to `results/runs/<run_id>/`:
- `manifest.json`: spec §11 contract, plus git dirty flag, image ID and package versions.
- `config.resolved.json` and `selection.json`.
- `predictions.jsonl`: raw responses, latency, frame indices, timestamps and token counts.
- `scores.csv` and `summary.json`: accuracy, cluster-bootstrap CI, invalid rate, per-dimension results, p50/p95 latency, peak VRAM, GPU-seconds per question.
- `resources.json` and `errors.log`.

## CLI
`research-lab doctor | datasets prepare|validate | run | evaluate | analyze | reproduce | venues verify|shortlist | paper audit`. All commands are non-interactive. Nothing in the CLI provisions cloud resources or submits anything.
