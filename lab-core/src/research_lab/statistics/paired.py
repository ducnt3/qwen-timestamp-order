"""Paired, video-group-clustered comparisons and multiplicity correction."""

from __future__ import annotations

import numpy as np
import pandas as pd


def paired_cluster_bootstrap(a: pd.Series, b: pd.Series, groups: pd.Series, n_boot: int = 5000, seed: int = 0) -> dict:
    """Mean of (b - a) over paired questions; CI and two-sided p from resampling whole groups.

    p is the bootstrap tail probability of the centred distribution crossing the observed value
    (percentile-t-free; adequate for a planning-stage family, reported alongside CIs).
    """
    df = pd.DataFrame({"d": b.to_numpy(float) - a.to_numpy(float), "g": groups.to_numpy()})
    agg = df.groupby("g")["d"].agg(["sum", "count"])
    sums, counts = agg["sum"].to_numpy(), agg["count"].to_numpy(float)
    obs = float(sums.sum() / counts.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(agg), size=(n_boot, len(agg)))
    boots = sums[idx].sum(1) / counts[idx].sum(1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    centred = boots - boots.mean()
    p = float((np.abs(centred) >= abs(obs)).mean())
    return {"diff": obs, "ci_lo": float(lo), "ci_hi": float(hi), "p_boot": max(p, 1.0 / n_boot), "n": int(len(df))}


def holm(pvals: list[float]) -> list[float]:
    """Holm–Bonferroni adjusted p-values (monotone, capped at 1)."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj.tolist()
