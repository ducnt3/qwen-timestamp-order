# Pre-registration: pixel order vs timestamp text in Qwen3-VL (Paper 1, Angle A)

Frozen: 2026-11-15, before any run on the TempCompass test split or on TVBench. The git commit that adds this file
is the registration point. Any later change to this file, `src/research_lab/analysis/confirmatory_hypotheses.py`,
`configs/sweeps/phase2_test.yaml` or `configs/sweeps/phase2_tvbench.yaml` is a deviation and must be logged
in the Deviations section with its reason.

## Basis
Exploratory dev sweep `p2dev`: 168 cells covering {2B, 4B, 8B} × {4, 8, 16, 32} frames × 14 conditions, on the
590 dev questions (56 groups). Zero invalid answers and zero errors. Tables are regenerated with
`research-lab analyze --sweep p2dev` into `results/analysis/p2dev/`. On dev, every cell of C1–C4 comes out in
the expected direction with confirmatory-family Holm p < 0.05. Effect sizes:

| Contrast (dev) | Range across model × budget |
|---|---|
| Reverse, monotonic clock vs reference (C1) | −0.17 to −0.26 |
| Patch-level shuffle: source vs positional clock (C2; 4B and 8B, ≥8 frames) | +0.031 to +0.054 |
| Patch-level reverse with exact source timestamps vs reference (C3) | −0.15 to −0.24 |
| Patch-level shuffle with exact source timestamps vs reference (C4, ≥8 frames) | −0.05 to −0.11 |
| 2B: any timestamp recovery | ≈ 0 (not registered) |

## Data
- **Confirmatory:** the TempCompass multi-choice **test** split, i.e. 990 questions in the 70% of source-clip
  groups given by `sha256("tvr-split-v1:"+group_id)`. The manifest SHA-256 is recorded in each run.
- **Replication:** TVBench (HF `FunAILab/TVBench` @ `1d933b2a`), five tasks, all 1,550 questions. The manifest
  SHA-256 is `0e4892b4…e079e`.

## Design (fixed)
- **Models:** Qwen3-VL-{2B, 4B, 8B}-Instruct at the pinned revisions, bf16, greedy decoding, 32 new tokens, prompt v1.
- **Budgets:** {4, 8, 16, 32} frames on TempCompass and {8, 32} on TVBench. Frames are uniformly sampled at
  segment centres, with a fixed per-frame resolution (protocol v0.1).
- **Conditions (10):** `chrono` with `positional` timestamps (reference) and with `none`. For each of `reverse`,
  `reverse_blocks`, `shuffle` (seed 1) and `shuffle_blocks` (seed 1): one arm with `positional` and one with
  `source` timestamps. In the `_blocks` variants whole 2-frame temporal patches move, so `source` timestamps are
  exact.
- **Metric:** agreement with the original-video label, scored by `mc-rule-v1`. Invalid answers count as
  disagreement.
- **Execution:** each cell runs once. Crashed cells are resumed, never re-drawn. No cell is dropped after its
  results have been seen.

## Confirmatory hypotheses
Each test compares the paired per-question difference `metric(b) − metric(a)` with the sign given in the table.
P-values come from a 5,000-resample cluster bootstrap over `group_id` (two-sided). Holm correction is applied
over exactly the cells listed here, separately for each sweep. A cell counts as **supported** if the sign
matches and its Holm p is below 0.05. The machine-readable definition is
`research_lab.analysis.confirmatory_hypotheses.CONFIRMATORY`; results go to `confirmatory.csv`.

| ID | Contrast (a → b) | Sign | Cells | Claim if supported |
|---|---|---|---|---|
| C1 | `chrono-tspositional` → `reverse-tspositional` | − | 3 models × 4 budgets (12) | Reversing pixel order under a monotonic clock lowers agreement with the original label. The model reads chronology from pixels. |
| C2 | `shuffle_blocks-tspositional-s1` → `shuffle_blocks-tssource-s1` | + | 4B, 8B × {8, 16, 32} (6) | Exact timestamps that travel with the frames recover part of the chronology. Timestamp text is used, a little. |
| C3 | `chrono-tspositional` → `reverse_blocks-tssource` | − | 3 × 4 (12) | Even with exact travelling timestamps, a reversed patch order stays below the reference. Text does not override pixel order. |
| C4 | `chrono-tspositional` → `shuffle_blocks-tssource-s1` | − | 3 × {8, 16, 32} (9) | The same holds for a patch-level shuffle. |

**Headline decision rule (stated in advance):**
- **"Pixel order dominates timestamp text"** is claimed only if C1, C3 and C4 are each supported in at least 80%
  of their cells.
- **"Timestamp text contributes a small, scale-dependent signal"** is claimed only if C2 is supported in at least
  4 of its 6 cells.
- Anything weaker is reported as **not supported**, with the estimates and CIs.
- The 2B null for timestamp recovery is **exploratory**. We will not claim "2B ignores timestamps" from a failure
  to reject.

**Replication (TVBench):** the same family is restricted to the budgets that exist there (8 and 32), with its own
Holm correction. Agreement in direction counts as replication; a significant reversal of sign counts as
non-replication. Two TVBench tasks have only 2 options (chance 0.5), so we report per-task results.
`action_count` is treated as an order-invariant control: we expect a drop near 0.

## Exploratory (labelled as such in the paper)
- All other contrasts in `CONTRASTS`.
- Per-dimension and per-task breakdowns.
- Trends in budget and scale.
- The recovery ratio (C2 effect / |shuffle_blocks drop|).
- The `none` arms.
- Seed instability (dev only).
- The H1 static proxy (`action`).
- Compute and VRAM.

## Known limitations, declared in advance
- **C2 cells were chosen from dev.** They are 4B and 8B at ≥8 frames, where dev showed recovery. The held-out test
  is the confirmation.
- **Agreement under perturbation is not accuracy.** For `direction`, `order` and `attribute_change` the perturbed
  clip may have a different true answer. This is the intended measure of "did the model recover chronology", and
  the paper must word it so.
- **Single model family and single prompt.** The rule parser (`mc-rule-v1`) gave 0% invalid answers on dev.
- **License restrictions on media.** TempCompass is CC BY-NC 4.0, and its video rights are unverified. No frames
  appear in the paper without approval.

## Amendment 1 (2026-11-19): generalization to Qwen3.5
Registered after the Qwen3-VL confirmatory and replication results were known, but **before any Qwen3.5 inference
on the test split or on TVBench**. Qwen3.5 has been run only on the dev split, and no hypothesis-relevant contrast was computed. The checks were:
- 20-question smoke tests at 32 frames: 9B accuracy 0.70 and 2B 0.75, with 0 invalid answers, 16 timestamp tags per
  video and peak VRAM of 18.5 and 4.7 GiB;
- a 3-question check that `timestamp_mode: none` leaves 0 timestamp tags;
- a `reproduce` rerun that matched 20/20. This amendment adds a new family and
leaves every Qwen3-VL result above unchanged: the Qwen3-VL Holm families were regenerated and are byte-identical.
- **Why:** test whether the effects carry over to the next Qwen generation. It uses the same `Qwen3VLProcessor` and
  identical video-processor settings (`temporal_patch_size` 2, text timestamps), but a different language backbone
  (hybrid linear and full attention).
- **Models:** Qwen3.5-{2B, 4B, 9B} at the pinned revisions in `configs/models/qwen3_5_*.yaml`. They are post-trained
  hybrid-thinking models, so thinking is disabled through `enable_thinking=false`. Qwen3.6 and Qwen3.8 are excluded:
  their smallest models (27B) do not fit an RTX 4090 in bf16, and quantization would confound the comparison.
- **Design:** identical to the main study in splits, budgets, conditions, metric, prompt, decoding, resolution and
  statistics. The sweeps are `q35test` (`configs/sweeps/qwen35_test.yaml`, 120 cells) and `q35tvb`
  (`configs/sweeps/qwen35_tvbench.yaml`, 60 cells). There is no dev sweep, because the hypotheses are fixed.
- **Hypotheses:** C1–C4, with the same contrasts and signs.
  - **C2 cells:** the two larger models, `qwen3.5-4b` and `qwen3.5-9b`, at {8, 16, 32} frames. This mirrors the
    4B/8B choice for Qwen3-VL. It is a structural choice, not one made from Qwen3.5 data.
  - **Holm correction:** applied over the Qwen3.5 cells of each sweep separately.
  - **Code:** `QWEN3_5` in `confirmatory_hypotheses.py`.
- **Decision rule:** the same thresholds as above (80% of cells for C1, C3 and C4; 4 of 6 for C2), applied to Qwen3.5 on
  its own. The result is reported as **generalizes / partially / does not**. A Qwen3.5 failure does not
  retract the Qwen3-VL claims; the paper reports both.

## Amendment 2 (2026-12-08): post-hoc robustness checks, all exploratory
Written after every result in the paper was known and after arXiv moderation declined submit/8409157 (2026-12-08). It is
committed **before any of the runs below starts**. None of these runs can change C1–C4 or the registered outcomes. Each
answers a weakness that the paper states in its Limitations. All results are reported, whatever their direction.
- **R1 Shuffle seeds.** Sweep `p2seed` (`configs/sweeps/phase2_test_seeds.yaml`): `shuffle_blocks` with `positional` and
  `source` timestamps, seeds 2 and 3, Qwen3-VL-{2B, 4B, 8B}, k in {4, 8, 16, 32}, TempCompass test (48 cells).
  - **Report:** C2 difference, shuffle recovery and recovered share per seed and as the mean over seeds 1–3, with the seed range.
  - **Robustness rule, fixed now:** the shuffle-versus-reversal statement for 8B is kept only if, at every k in {8, 16, 32},
    all three seeds give shuffle recovery minus reversal recovery > 0. Otherwise the paper says it depends on the seed.
- **R2 Forward frames, reversed clock.** New `timestamp_mode: reversed` (chronological frames, the clock of the reversed
  sampling). Sweep `p2revclock` (`configs/sweeps/phase2_test_revclock.yaml`): `perturbation: none` with `reversed`
  timestamps, Qwen3-VL-{2B, 4B, 8B}, k in {4, 8, 16, 32}, TempCompass test (12 cells). This is the only arm where frames are
  unperturbed and the clock alone disagrees.
  - **Report:** paired difference to the reference (chronological, `positional`), with a 95% group-bootstrap CI, uncorrected.
  - **Expectation, fixed now:** a drop smaller than the C1 drop at the same cell. This would agree with the paper's reading
    that presentation order dominates. Rahman reports 5.1 (4B) and 2.0 (8B) points on TempCompass.
- **R3 Qwen3.5 timestamp removal with room to answer.** Sweep `q35tokens`
  (`configs/sweeps/qwen35_test_tokens.yaml`): chronological frames with `positional` and with `none` timestamps,
  Qwen3.5-{2B, 4B, 9B}, k in {8, 32}, `max_new_tokens` 128 (12 cells). It tests whether the uninterpretable `none` arm
  was an artefact of the 32-token budget.
  - **Report:** invalid-answer rate per arm, and the paired `none` minus `positional` difference.
  - **Rule:** interpret the difference only where both arms have < 5% invalid answers.
- **R4 Qwen3.5 re-execution.** Run `research-lab reproduce` on four `q35test` cells: 9B 32f `shuffle_blocks`
  `positional` and `source` (the unsupported C2 cell), 2B 8f chronological `positional`, and 4B 16f `reverse` `positional`.
  - **Pass:** byte-identical responses in all four. Any mismatch is reported as such.
- **Host and stopping rule.** The runs use the same RTX 4090 host, power limits and frozen code path. If the host hard-resets
  three times during this amendment, the unfinished sweeps are reported as incomplete and not resumed further.

## Deviations
- **D1 (2026-11-21): the Qwen3.5 TVBench sweep `q35tvb` was stopped at 14 of 60 complete cells and will not be completed.**
  - **Reason:** hardware failure only. The ai-pc host hard-reset five times during the Qwen3.5 runs. The GPU limit was lowered from 350 to 300 to 250 W and CPU PL1/PL2 were capped at 253 W. The fifth reset came about 12 minutes after resuming.
  - **Decided before any `q35tvb` result was seen:** no `q35tvb` prediction or summary was copied off the host, and no contrast was computed. Only cell counts were monitored.
  - **Consequence:** Amendment 1 is evaluated on TempCompass (`q35test`, complete, 120/120) only. There is no Qwen3.5 TVBench replication. The partial cells are not analysed, so cell selection cannot depend on outcomes. The paper reports this as a limitation.
  - **Unaffected:** every Qwen3-VL result (`p2test`, `p2tvb`) and all of `q35test`.
- **D2 (2026-12-01, after all results; approved by the owner 2026-12-01): narrower reading of C1, C3 and C4.**
  - **Reason:** with `positional` timestamps the clock ascends in presentation order, so the C1 arm is a coherent backwards video and not a conflict between clock and order. C3 and C4 compare with unperturbed input, so they show incomplete restoration, not that the text is ignored. RoPE follows presentation order in every arm, so "pixel order" means presentation order.
  - **Unchanged:** data, contrasts, cells, statistics, thresholds and the registered outcomes, which the paper still reports.
  - **Added, exploratory:** the difference between timestamp recovery under `shuffle_blocks` and `reverse_blocks`, formulated after the results. The paper is reframed as a replication and extension of arXiv:2607.12304.
- **D3 (found 2026-12-08): `q35tvb` kept running after D1.** The host's `@reboot` hook (`~/q35-onboot.sh`) resumed the
  Qwen3.5 sweeps on every boot. Between 2026-11-21 and 2026-11-25, `q35tvb` grew from 14 to 30 complete cells; the
  2026-12-07 boot attempt failed on a corrupt prediction file.
  - **No result was looked at:** no `q35tvb` prediction, summary or contrast was copied off the host or computed.
  - **Consequence:** none for the paper. D1 stands: `q35tvb` is not analysed or reported beyond this note, because a
    sweep completed by an unattended hook after the stop decision is still selected by hardware luck, not by design.
