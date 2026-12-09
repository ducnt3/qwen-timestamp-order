# When Do Text Timestamps Recover Temporal Order? Code, preregistration and per-question results

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24980611.svg)](https://doi.org/10.5281/zenodo.24980611)

Companion repository for the preprint *When Do Text Timestamps Recover Temporal Order? A Preregistered Replication and
Extension in Qwen Video-Language Models* (Duc Nguyen Tien, Independent Researcher, ORCID 0009-0008-7075-4496, duc@ducnt.dev).
Preprint: Research Square, [doi:10.21203/rs.3.rs-12033485](https://doi.org/10.21203/rs.3.rs-12033485/v1).

## Contents
- `temporal-vlm-research/research/preregistration.md`: the preregistration, its two amendments and the deviation log, as
  committed before the corresponding runs.
- `temporal-vlm-research/research/protocol.md`: frame sampling, timestamp modes, prompts and scoring.
- `temporal-vlm-research/configs/`: frozen model, dataset, experiment and sweep configurations (pinned revisions).
- `temporal-vlm-research/results/verified/`: one folder per reported run (372 runs) with the resolved config, the question
  selection, resource use, the summary and per-question scores (`scores.csv.gz`: question id, source-clip group,
  dimension, valid, correct, latency). Answer keys and model responses are not included (benchmark licences).
  `index_*.json` lists the runs of each promotion with the SHA-256 of the raw predictions and the promotion basis.
  `reproduce_report.json` files record byte-identical re-executions.
- `temporal-vlm-research/results/analysis/`: the aggregated tables the paper is built from.
- `temporal-vlm-research/scripts/build_paper_assets.py` and `amendment2_robustness.py`: regenerate every number, table and
  figure of the paper (`paper/tables/numbers.tex`, `paper/claims.json` maps each number to its source file).
- `temporal-vlm-research/paper/`: LaTeX source and the compiled PDF.
- `lab-core/`: the shared experiment harness (frame sampling, inference, scoring, statistics), at the commit used.

## Reproduce the paper's numbers (CPU, minutes)
```bash
cd temporal-vlm-research
uv sync
uv run python scripts/build_paper_assets.py   # rewrites paper/tables/*, paper/figures/*, paper/claims.json
```
Re-running inference needs an NVIDIA GPU (the study used one RTX 4090), the Docker image in `Dockerfile`, and the
benchmark videos, which you must obtain yourself from TempCompass and TVBench under their terms.

## Licences
- Code (`lab-core/`, `temporal-vlm-research/src`, `scripts`, `tests`): MIT, see `LICENSE`.
- Paper text and figures (`temporal-vlm-research/paper/`): CC BY 4.0, the licence of the Research Square preprint.
- Results and preregistration: CC BY-NC 4.0, because the per-question results derive from TempCompass
  (CC BY-NC 4.0). TVBench is CC BY 4.0. No video, frame, question text or answer key is redistributed.

## Use of AI tools
The author conceived and directed the study and is responsible for all claims. An AI coding assistant (Claude Code,
Anthropic) implemented code, operated the runs and drafted text under the author's direction; see the paper.
