"""Confirmatory hypothesis family, frozen in research/preregistration.md before any test-split run.

Each entry: contrast name (see CONTRASTS in sweep_analysis), expected sign of metric(b) - metric(a),
and the (model, budget) cells it is tested in. Holm correction runs over exactly these cells, per sweep;
cells absent from a sweep (e.g. TVBench budgets) are skipped, never substituted.
"""

from __future__ import annotations

QWEN3_VL = ("qwen3-vl-2b-instruct", "qwen3-vl-4b-instruct", "qwen3-vl-8b-instruct")
# Generalization family, registered 2026-11-19 before any Qwen3.5 run (preregistration.md, Amendment 1).
QWEN3_5 = ("qwen3.5-2b", "qwen3.5-4b", "qwen3.5-9b")
ALL_MODELS = QWEN3_VL + QWEN3_5
ALL_BUDGETS = (4, 8, 16, 32)

CONFIRMATORY: dict[str, dict] = {
    # C1: reversing pixel order under a monotonic clock lowers agreement with the original label.
    "C1": {"contrast": "reverse_drop_monotonic_clock", "sign": -1, "models": ALL_MODELS, "budgets": ALL_BUDGETS},
    # C2: exact, frame-travelling timestamps partly recover chronology after a patch-level shuffle (two larger models per family).
    "C2": {
        "contrast": "shuffle_blocks_recovery_by_traveling_ts",
        "sign": +1,
        "models": ("qwen3-vl-4b-instruct", "qwen3-vl-8b-instruct", "qwen3.5-4b", "qwen3.5-9b"),
        "budgets": (8, 16, 32),
    },
    # C3/C4: even with exact travelling timestamps, agreement stays below the chronological reference.
    "C3": {"contrast": "reverse_blocks_source_residual_gap", "sign": -1, "models": ALL_MODELS, "budgets": ALL_BUDGETS},
    "C4": {"contrast": "shuffle_blocks_source_residual_gap", "sign": -1, "models": ALL_MODELS, "budgets": (8, 16, 32)},
}
ALPHA = 0.05


def confirmatory_cells() -> list[tuple[str, str, str, int, int]]:
    """(hypothesis, contrast, model, budget, sign) for every pre-registered test."""
    return [
        (h, spec["contrast"], m, k, spec["sign"])
        for h, spec in CONFIRMATORY.items()
        for m in spec["models"]
        for k in spec["budgets"]
    ]
