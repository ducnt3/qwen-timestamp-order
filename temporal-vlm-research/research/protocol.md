# Experimental protocol v0.1 (pilot scope)

Status: **draft**. The research lead approves this protocol before Phase 2 begins.

## Data
- **Benchmark:** TempCompass multi-choice, 1,580 questions on 410 videos. Annotations come from HF `lmms-lab/TempCompass` (→ `lmms-eval/TempCompass`) at commit `c8a67d88a3bc6fd4b2f9ae2f9e112668fbe05722`. Videos come from the same repo's `tempcompass_videos.zip` and are cached locally only.
- **Question IDs:** `tc-mc-{video_id}-{sha1(raw_question)[:10]}`, because the benchmark has no IDs of its own. Option order is kept exactly as published.
- **Leakage unit:** `group_id`. It is the union-find component over the numeric source-clip IDs in `video_id`, so `X`, `X_reverse` and `X_Y_0` all share group `X`.
- **Split:** groups are hashed (`sha256("tvr-split-v1:"+group_id)`). 30% go to **dev** and 70% to **test**. The test split stays untouched until the hypotheses are frozen.
- **Manifest:** `data/manifests/tempcompass_mc.jsonl`, sorted by question ID. Every run records its SHA-256. Each video's SHA-256 and duration are stored in the manifest.

## Pilot selection
- **Population:** the dev split, stratified round-robin over `dim` with seed 42.
- **Sizes:** 100 questions for the pilot and 10 for the smoke test. The smoke-test questions are a strict subset of the pilot's.
- **Video variants:** conflicting variants (`_reverse`, concatenations) are included and flagged in `extra.is_conflicting_variant`.

## Model and inputs
- **Model:** Qwen3-VL-4B-Instruct at revision `ebb281ec…`, bf16, SDPA attention. transformers is pinned at 5.23.0.
- **Frame sampling:** segment-centre uniform sampling, `idx_i = floor((i+0.5)·N/k)`. The frame count N comes from full PyAV decoding, not container metadata.
- **Budget:** k = 8, and budgets must be even. Qwen3-VL merges 2 frames per temporal patch, so the model receives k/2 timestamped temporal tokens groups.
- **Resolution:** fixed per frame (≤448×448 px, multiple of 32) regardless of budget. The stock processor applies one pixel budget to the whole video, which would confound frame budget with resolution. We resize the frames ourselves and pass `do_resize=False`.
- **Timestamps:** `video_metadata.frames_indices` = the plan's `clock_indices` and `fps` = the decoded average rate. Mode `positional` (the default) keeps the clock monotonic under any permutation. Mode `source` lets each timestamp move with its frame.
- **Prompt v1:** `{question}\n{A. …}\nPlease directly give the best option:`. The post-prompt matches TempCompass/lmms-eval.
- **Decoding:** greedy (`do_sample=False`), at most 32 new tokens.

## Scoring
- **Scorer `mc-rule-v1`:**
  - A leading option letter wins.
  - Otherwise, a match succeeds only if exactly one option's text appears in the answer. When several match, the longest wins if the others are substrings of it.
  - Anything else is **invalid** and counts as incorrect. The invalid rate is reported separately.
- **Deviation from the official protocol:** TempCompass falls back to `gpt-3.5-turbo-1106` at temperature 1.0. We do not use an LLM judge, which is equivalent to running the official script with `--disable_llm`. This keeps scoring deterministic and offline.
- **Known parser limitation:** a reply that opens with the article "A …" parses as option A. The invalid rate and the manual review of the `response` field will show how often this happens.
- **Uncertainty:** 95% CIs come from a cluster bootstrap over `group_id` with 2,000 resamples.

## Logged per question
The raw response, decode and generate latency, content frame indices, clock indices, timestamps, unique-frame count, input, output and video token counts, frame size, and any error.

## Logged per run
The manifest (spec §11 contract, plus git dirty flag, image ID and package versions), the resolved config, the selection list, resources (peak VRAM and GPU-seconds), scores.csv, summary.json and an MLflow run.

## Out of scope for the pilot
Other budgets, perturbations, the 2B and 8B models, and any statistical claims. The pilot validates the pipeline only.

## Phase 2 (v0.2, Angle A) — exploratory sweep on dev
- **Sweep file:** `configs/sweeps/phase2_dev.yaml`. Each cell is a normal run (own manifest and fingerprint), and each model is loaded once.
- **Conditions per (model, budget):**
  - chrono with `positional` timestamps (**reference**), and chrono with `none`;
  - reverse with `positional`, `source` and `none`;
  - shuffle (seed 1) with `positional`, `source` and `none`;
  - shuffle with `positional` at seeds 2 and 3, to measure answer instability.
- **Timestamp policies:**
  - `positional`: the clock is monotonic and stays with the original slots.
  - `source`: each timestamp moves with its frame, so the text tells the true time of each frame.
  - `none`: timestamp text is removed, and the frame-separator layout is otherwise identical.
- **Metrics:**
  - agreement with the original label;
  - flip rate vs the reference;
  - invalid rate;
  - generate-only GPU-seconds per question;
  - peak VRAM and video tokens;
  - mean GPU utilization (from nvidia-smi).
- **Planned contrasts:** 7 per (model, budget); see `CONTRASTS` in `src/research_lab/analysis/sweep_analysis.py`.
  - Each is a paired difference with a cluster-bootstrap 95% CI (5,000 resamples by `group_id`).
  - Holm correction runs across the whole planned family. Per-dimension breakdowns are labelled exploratory.
- **Regeneration:** every table and figure comes from `research-lab analyze --sweep p2dev`, which writes to `results/analysis/p2dev/`.
