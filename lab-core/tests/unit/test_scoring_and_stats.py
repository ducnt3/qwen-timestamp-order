import pandas as pd

from research_lab.datasets.base import Sample
from research_lab.evaluation.scorer import score
from research_lab.statistics.bootstrap import cluster_bootstrap_ci


def _s(i, gold, group):
    return Sample(f"q{i}", f"v{group}", f"g{group}", "x", "mc", "d", "q", ["x", "y", "z"], gold, "x", "u")


def test_score_counts_invalid_as_wrong():
    samples = [_s(0, "A", 0), _s(1, "B", 0), _s(2, "C", 1), _s(3, "A", 1)]
    preds = pd.DataFrame(
        {
            "question_id": ["q0", "q1", "q2", "q3"],
            "response": ["A", "B", "nonsense", "B"],
            "latency_s": [1.0] * 4,
            "error": [None] * 4,
        }
    )
    per, s = score(preds, samples, n_boot=200)
    assert s["accuracy"] == 0.5 and s["invalid_rate"] == 0.25
    assert abs(s["accuracy_valid_only"] - 2 / 3) < 1e-9
    assert s["accuracy_ci95"][0] <= 0.5 <= s["accuracy_ci95"][1]


def test_errors_excluded_and_reported():
    samples = [_s(0, "A", 0), _s(1, "A", 1)]
    preds = pd.DataFrame(
        {"question_id": ["q0", "q1"], "response": ["A", None], "latency_s": [1.0, None], "error": [None, "OOM"]}
    )
    _, s = score(preds, samples, n_boot=50)
    assert s["n_errors"] == 1 and s["n_scored"] == 1


def test_cluster_bootstrap_wider_than_naive_for_clustered_data():
    df = pd.DataFrame({"c": [0] * 10 + [1] * 10, "v": [1] * 10 + [0] * 10})
    mean, lo, hi = cluster_bootstrap_ci(df, "v", "c", n_boot=500)
    assert mean == 0.5 and lo == 0.0 and hi == 1.0
