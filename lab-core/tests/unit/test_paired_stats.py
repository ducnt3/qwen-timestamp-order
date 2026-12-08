import pandas as pd

from research_lab.statistics.paired import holm, paired_cluster_bootstrap


def test_holm_matches_hand_computation():
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    assert holm([0.5]) == [0.5]


def test_paired_bootstrap_detects_consistent_drop():
    n = 200
    a = pd.Series([1] * n)
    b = pd.Series([0 if i % 2 else 1 for i in range(n)])
    g = pd.Series([i // 4 for i in range(n)])
    r = paired_cluster_bootstrap(a, b, g, n_boot=2000)
    assert abs(r["diff"] + 0.5) < 1e-9 and r["ci_hi"] < 0 and r["p_boot"] < 0.01


def test_paired_bootstrap_null_effect_not_significant():
    a = pd.Series([1, 0] * 50)
    r = paired_cluster_bootstrap(a, a.copy(), pd.Series(range(100)), n_boot=1000)
    assert r["diff"] == 0 and r["p_boot"] >= 0.5
