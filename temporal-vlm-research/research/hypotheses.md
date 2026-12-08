# Hypotheses (provisional, not pre-registered)

Status: **Angle A approved (G1, 2026-11-15)**. Confirmatory versions C1–C4 frozen in `preregistration.md` (2026-11-15). Dev result: strong-form H2a (answers follow timestamp text) not supported; weak form (small, scale-dependent text signal) supported for 4B/8B.

| ID | Statement | Testable on current data? | Notes |
|---|---|---|---|
| H1 | Shrinking the frame budget hurts temporal questions more than static ones. | **No, not yet.** TempCompass has no static category. | Needs a definition; see novelty_assessment.md. |
| H2 | Order perturbations reveal how much the model depends on chronology. | Yes, as a sensitivity test (prediction flip rate). Accuracy only on label-valid subsets. | Reversal changes the gold answer for direction, order and attribute_change. |
| **H2a (primary)** | When frame order and timestamp text disagree, Qwen3-VL's answers follow the timestamp text: reverse/shuffle with timestamps travelling with frames (`source`) recovers original-label agreement relative to a monotonic clock (`positional`). | Yes (`timestamp_mode`). | Effect size and its dependence on budget and scale are exploratory on dev. |
| H2b | Removing timestamp text changes accuracy on chronological input, so timestamps carry information beyond pixel order. | Yes. | |
| H3 | Adaptive sampling improves the accuracy–compute frontier. | Deferred to Paper 2. | |

## Scoring rules carried into every analysis
- Reverse and shuffle conditions report the **prediction change rate** for every dimension.
- Reverse and shuffle conditions report **accuracy against unchanged ground truth** only for dimensions the research lead marks as order-invariant.
- Hallucination is not measured until an annotation protocol exists (spec §5).
