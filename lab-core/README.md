# lab-core

Shared evaluation harness for the papers in this workspace. Package `research_lab`, CLI `research-lab`. It was extracted on 2026-11-22 from `temporal-vlm-research` (commit 440b030) without changing behaviour. Paper 1's verified results refer to that repo's earlier commits.

```
src/research_lab/
  datasets/     TempCompass, TVBench and mock adapters; manifest; video-grouped splits
  sampling/     frame samplers, perturbations, timestamp policy, PyAV decoding
  models/       Qwen3-VL / Qwen3.5 adapters (fixed per-frame resolution, explicit timestamps), mock model
  inference/    resumable runner, factorial sweeps, versioned prompts
  evaluation/   rule-based multi-choice parser, scorer, run comparison
  statistics/   cluster and paired bootstrap, Holm
  analysis/     sweep tables and figures; paper-1 hypothesis family and direction errors (see below)
  tracking/     provenance, MLflow
  cloud/        provider-neutral interface (dry-run only)
  publication/  venue registry checks
```

## Use from a paper repo
Add it as a path dependency and run the CLI from the paper's root. Configs, data, results and runs all resolve relative to the root of the calling repo (the nearest `pyproject.toml`).

```toml
[project]
dependencies = ["lab-core"]
[project.optional-dependencies]
gpu = ["lab-core[gpu]"]
[tool.uv.sources]
lab-core = { path = "../lab-core", editable = true }
```

## Tests
`uv run --group dev pytest -q` runs on CPU with the mock model and the fixtures in `tests/fixtures/configs/`. GPU tests live in the paper repos.

## Rules
- A behaviour change that affects results needs a new version of the relevant marker: `SCORER_VERSION` for the parser and scorer, `prompt_template_version` for prompts, and a new sampler or perturbation name for sampling. Old runs must stay reproducible.
- `analysis/confirmatory_hypotheses.py` (C1–C4) and `analysis/direction_errors.py` are specific to Paper 1. When another paper needs its own confirmatory family, pass the family into `confirmatory_table` instead of adding to this file.
