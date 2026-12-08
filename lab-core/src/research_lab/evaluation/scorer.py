"""Score raw predictions against the manifest; produce per-sample and aggregate results."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from research_lab.datasets.base import Sample
from research_lab.evaluation.parser import SCORER_VERSION, parse_choice
from research_lab.statistics.bootstrap import cluster_bootstrap_ci


def load_predictions(path: Path) -> pd.DataFrame:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.drop_duplicates("question_id", keep="last")
    return df


def score(predictions: pd.DataFrame, samples: list[Sample], n_boot: int = 2000) -> tuple[pd.DataFrame, dict]:
    by_id = {s.question_id: s for s in samples}
    ok = predictions[predictions["error"].isna()] if "error" in predictions else predictions
    recs = []
    for r in ok.itertuples(index=False):
        s = by_id[r.question_id]
        choice = parse_choice(r.response, s.options)
        recs.append(
            {
                "question_id": s.question_id,
                "video_id": s.video_id,
                "group_id": s.group_id,
                "dim": s.dim,
                "gold": s.answer_letter,
                "pred": choice,
                "valid": choice is not None,
                "correct": int(choice == s.answer_letter),
                "latency_s": r.latency_s,
            }
        )
    per = pd.DataFrame(recs)
    n_err = int(len(predictions) - len(ok))
    summary: dict = {
        "scorer_version": SCORER_VERSION,
        "n_predictions": int(len(predictions)),
        "n_errors": n_err,
        "n_scored": int(len(per)),
    }
    if per.empty:
        return per, summary
    acc, lo, hi = cluster_bootstrap_ci(per, "correct", "group_id", n_boot=n_boot)
    valid = per[per.valid]
    summary.update(
        {
            "accuracy": acc,
            "accuracy_ci95": [lo, hi],
            "ci_method": f"cluster_bootstrap(group_id,n={n_boot})",
            "invalid_rate": float(1 - per.valid.mean()),
            "accuracy_valid_only": float(valid.correct.mean()) if len(valid) else None,
            "n_videos": int(per.video_id.nunique()),
            "n_groups": int(per.group_id.nunique()),
            "by_dim": {
                d: {"n": int(len(g)), "accuracy": float(g.correct.mean()), "invalid_rate": float(1 - g.valid.mean())}
                for d, g in per.groupby("dim")
            },
            "latency_p50_s": float(np.percentile(per.latency_s, 50)),
            "latency_p95_s": float(np.percentile(per.latency_s, 95)),
        }
    )
    return per, summary
