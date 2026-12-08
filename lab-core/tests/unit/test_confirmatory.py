import pandas as pd

from research_lab.analysis.sweep_analysis import confirmatory_table


def _row(contrast, model, k, diff, p):
    return {
        "contrast": contrast,
        "model": model,
        "frame_budget": k,
        "scope": "all",
        "diff": diff,
        "ci_lo": diff - 0.01,
        "ci_hi": diff + 0.01,
        "p_boot": p,
        "n": 100,
    }


def test_confirmatory_uses_only_registered_cells_and_checks_direction():
    df = pd.DataFrame(
        [
            _row("reverse_drop_monotonic_clock", "qwen3-vl-4b-instruct", 8, -0.2, 0.0002),  # C1, right sign
            _row("reverse_drop_monotonic_clock", "qwen3-vl-2b-instruct", 8, +0.2, 0.0002),  # C1, wrong sign
            _row("shuffle_blocks_recovery_by_traveling_ts", "qwen3-vl-2b-instruct", 8, 0.1, 0.0002),  # not registered
            _row("shuffle_blocks_recovery_by_traveling_ts", "qwen3-vl-8b-instruct", 32, 0.05, 0.0002),  # C2
        ]
    )
    out = confirmatory_table(df)
    assert len(out) == 3 and set(out.hypothesis) == {"C1", "C2"}
    got = dict(zip(zip(out.model, out.frame_budget, out.hypothesis), out.supported))
    assert got[("qwen3-vl-4b-instruct", 8, "C1")] and not got[("qwen3-vl-2b-instruct", 8, "C1")]
    assert got[("qwen3-vl-8b-instruct", 32, "C2")]
