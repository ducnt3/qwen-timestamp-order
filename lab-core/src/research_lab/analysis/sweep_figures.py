"""Figures for sweep analysis (matplotlib, Agg backend, deterministic file output)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

STYLE = {  # condition -> (colour, linestyle); colour = order, linestyle = timestamp policy
    "chrono-tspositional": ("#222222", "-"),
    "chrono-tsnone": ("#222222", ":"),
    "reverse-tspositional": ("#c0392b", "-"),
    "reverse-tssource": ("#c0392b", "--"),
    "reverse-tsnone": ("#c0392b", ":"),
    "shuffle-tspositional-s1": ("#2471a3", "-"),
    "shuffle-tssource-s1": ("#2471a3", "--"),
    "shuffle-tsnone-s1": ("#2471a3", ":"),
}


def make_figures(cond: pd.DataFrame, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = sorted(cond.model.unique())
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.6), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], models, strict=True):
        g = cond[cond.model == m]
        for c, (col, ls) in STYLE.items():
            s = g[g.condition == c].sort_values("frame_budget")
            if s.empty:
                continue
            ax.plot(s.frame_budget, s.accuracy, color=col, ls=ls, marker="o", ms=3, label=c)
            ax.fill_between(s.frame_budget, s.ci_lo, s.ci_hi, color=col, alpha=0.08)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(g.frame_budget.unique()), labels=[str(x) for x in sorted(g.frame_budget.unique())])
        ax.set_title(m)
        ax.set_xlabel("frames")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("agreement with original label")
    axes[0][-1].legend(fontsize=6, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "accuracy_vs_budget.png", dpi=160)
    plt.close(fig)

    ref = cond[cond.condition == "chrono-tspositional"]
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    for m, g in ref.groupby("model"):
        g = g.sort_values("gpu_s_per_q")
        ax.plot(g.gpu_s_per_q, g.accuracy, marker="o", label=m)
        for _, r in g.iterrows():
            ax.annotate(
                f"{int(r.frame_budget)}f",
                (r.gpu_s_per_q, r.accuracy),
                fontsize=6,
                xytext=(3, -8),
                textcoords="offset points",
            )
    ax.set_xscale("log")
    ax.set_xlabel("GPU-seconds / question (RTX 4090, generate only)")
    ax.set_ylabel("accuracy (chronological, monotonic ts)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "pareto_accuracy_vs_gpu_seconds.png", dpi=160)
    plt.close(fig)
