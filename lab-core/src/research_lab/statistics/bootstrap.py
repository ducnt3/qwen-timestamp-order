"""Cluster (video-group) bootstrap confidence intervals."""

from __future__ import annotations

import numpy as np
import pandas as pd


def cluster_bootstrap_ci(
    df: pd.DataFrame, value: str, cluster: str, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """Mean of `value` with percentile CI, resampling whole clusters with replacement."""
    if df.empty:
        return float("nan"), float("nan"), float("nan")
    g = df.groupby(cluster)[value].agg(["sum", "count"])
    sums, counts = g["sum"].to_numpy(float), g["count"].to_numpy(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    boots = sums[idx].sum(1) / counts[idx].sum(1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(sums.sum() / counts.sum()), float(lo), float(hi)
