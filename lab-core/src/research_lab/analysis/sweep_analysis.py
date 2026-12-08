"""Regenerate Phase-2 tables and figures from immutable run artifacts of one sweep.

Reference condition per (model, budget): chronological frames, monotonic (positional) timestamps.
Accuracy under reverse/shuffle is *agreement with the original-video label*: under Angle A this is the
quantity of interest (did the model recover chronology, e.g. from timestamp text?), not a claim
that the perturbed clip has that label.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from research_lab.statistics.bootstrap import cluster_bootstrap_ci
from research_lab.statistics.paired import holm, paired_cluster_bootstrap

REF = "chrono-tspositional"
# (name, condition a, condition b): effect = metric(b) - metric(a)
CONTRASTS = [
    ("ts_text_effect_chrono", "chrono-tsnone", REF),
    ("reverse_drop_monotonic_clock", REF, "reverse-tspositional"),
    ("reverse_recovery_by_traveling_ts", "reverse-tspositional", "reverse-tssource"),
    ("reverse_none_vs_monotonic", "reverse-tspositional", "reverse-tsnone"),
    ("shuffle_drop_monotonic_clock", REF, "shuffle-tspositional-s1"),
    ("shuffle_recovery_by_traveling_ts", "shuffle-tspositional-s1", "shuffle-tssource-s1"),
    ("shuffle_none_vs_monotonic", "shuffle-tspositional-s1", "shuffle-tsnone-s1"),
    # Patch-level controls: whole 2-frame temporal patches move, so source timestamps stay exact.
    ("reverse_blocks_drop_monotonic_clock", REF, "reverse_blocks-tspositional"),
    ("reverse_blocks_recovery_by_traveling_ts", "reverse_blocks-tspositional", "reverse_blocks-tssource"),
    ("shuffle_blocks_drop_monotonic_clock", REF, "shuffle_blocks-tspositional-s1"),
    ("shuffle_blocks_recovery_by_traveling_ts", "shuffle_blocks-tspositional-s1", "shuffle_blocks-tssource-s1"),
    # Residual gap: how far exact travelling timestamps stay from the chronological reference.
    ("reverse_blocks_source_residual_gap", REF, "reverse_blocks-tssource"),
    ("shuffle_blocks_source_residual_gap", REF, "shuffle_blocks-tssource-s1"),
]
STATIC_PROXY_DIMS = {"action"}  # declared proxy (TempCompass has no static category); exploratory only


def _tag(r: dict) -> str:
    base = {"none": "chrono"}.get(r["perturbation"], r["perturbation"])
    return f"{base}-ts{r['timestamp_mode']}" + (f"-s{r['seed']}" if r["perturbation"].startswith("shuffle") else "")


def load_long(root: Path, sweep_name: str) -> pd.DataFrame:
    index = json.loads((root / "results" / "sweeps" / f"{sweep_name}.json").read_text())
    frames = []
    for r in index["runs"]:
        d = root / "results" / "runs" / r["run_id"]
        if not (d / "scores.csv").exists():
            continue
        sc = pd.read_csv(d / "scores.csv", dtype={"video_id": str, "group_id": str})
        preds = pd.read_json(d / "predictions.jsonl", lines=True).drop_duplicates("question_id", keep="last")
        res = json.loads((d / "resources.json").read_text()) if (d / "resources.json").exists() else {}
        sc = sc.merge(preds[["question_id", "video_tokens", "response"]], on="question_id", how="left")
        sc = sc.assign(
            run_id=r["run_id"],
            model=r["model"],
            frame_budget=r["frame_budget"],
            perturbation=r["perturbation"],
            timestamp_mode=r["timestamp_mode"],
            seed=r["seed"],
            condition=_tag(r),
            gpu_s_per_q=(res.get("gpu_seconds_this_session") or np.nan) / max(len(sc), 1),
            peak_vram_gib=(res.get("peak_vram_bytes") or np.nan) / 2**30,
            gpu_util_mean_pct=res.get("gpu_util_mean_pct"),
        )
        frames.append(sc)
    if not frames:
        raise RuntimeError(f"no scored runs for sweep {sweep_name}")
    return pd.concat(frames, ignore_index=True)


def condition_table(long: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    rows = []
    ref = long[long.condition == REF].set_index(["model", "frame_budget", "question_id"])["pred"]
    for (m, k, c), g in long.groupby(["model", "frame_budget", "condition"]):
        acc, lo, hi = cluster_bootstrap_ci(g, "correct", "group_id", n_boot=n_boot)
        r = ref.reindex(pd.MultiIndex.from_arrays([[m] * len(g), [k] * len(g), g.question_id]))
        flip = float((r.fillna("∅").to_numpy() != g.pred.fillna("∅").to_numpy()).mean()) if c != REF else 0.0
        rows.append(
            {
                "model": m,
                "frame_budget": k,
                "condition": c,
                "n": len(g),
                "accuracy": acc,
                "ci_lo": lo,
                "ci_hi": hi,
                "invalid_rate": float(1 - g.valid.mean()),
                "flip_rate_vs_ref": flip,
                "latency_p50_s": float(g.latency_s.median()),
                "gpu_s_per_q": float(g.gpu_s_per_q.iloc[0]),
                "video_tokens_mean": float(g.video_tokens.mean()),
                "peak_vram_gib": float(g.peak_vram_gib.iloc[0]),
            }
        )
    return pd.DataFrame(rows).sort_values(["model", "frame_budget", "condition"])


def contrast_table(long: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    rows = []
    for (m, k), g in long.groupby(["model", "frame_budget"]):
        wide = g.pivot_table(index=["question_id", "group_id", "dim"], columns="condition", values="correct")
        wide = wide.reset_index()
        for name, a, b in CONTRASTS:
            if a not in wide or b not in wide:
                continue
            w = wide.dropna(subset=[a, b])
            for scope, sub in [("all", w), *[(f"dim:{d}", s) for d, s in w.groupby("dim")]]:
                res = paired_cluster_bootstrap(sub[a], sub[b], sub["group_id"], n_boot=n_boot)
                rows.append({"model": m, "frame_budget": k, "contrast": name, "a": a, "b": b, "scope": scope} | res)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    primary = df.scope == "all"  # Holm family = all planned contrasts on the full set
    df.loc[primary, "p_holm"] = holm(df.loc[primary, "p_boot"].tolist())
    df["family"] = np.where(primary, "planned", "exploratory_per_dim")
    return df


def confirmatory_table(contrasts: pd.DataFrame) -> pd.DataFrame:
    """Pre-registered tests only: own Holm family, direction-aware verdict per cell."""
    from research_lab.analysis.confirmatory_hypotheses import ALPHA, confirmatory_cells

    if contrasts.empty:
        return pd.DataFrame()
    allc = contrasts[contrasts.scope == "all"].set_index(["contrast", "model", "frame_budget"])
    rows = []
    for h, name, m, k, sign in confirmatory_cells():
        if (name, m, k) not in allc.index:
            continue
        r = allc.loc[(name, m, k)]
        rows.append(
            {"hypothesis": h, "contrast": name, "model": m, "frame_budget": k, "expected_sign": sign}
            | {c: r[c] for c in ("diff", "ci_lo", "ci_hi", "p_boot", "n")}
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["p_holm_confirmatory"] = holm(df.p_boot.tolist())
    df["supported"] = (np.sign(df["diff"]) == df.expected_sign) & (df.p_holm_confirmatory < ALPHA)
    return df


def seed_instability(long: pd.DataFrame) -> pd.DataFrame:
    sh = long[(long.perturbation == "shuffle") & (long.timestamp_mode == "positional")]
    rows = []
    for (m, k), g in sh.groupby(["model", "frame_budget"]):
        w = g.pivot_table(index="question_id", columns="seed", values="pred", aggfunc="first").fillna("∅")
        if w.shape[1] < 2:
            continue
        unstable = (w.nunique(axis=1) > 1).mean()
        rows.append({"model": m, "frame_budget": k, "n_seeds": w.shape[1], "answer_instability": float(unstable)})
    return pd.DataFrame(rows)


def static_proxy(long: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    ref = long[long.condition == REF].assign(
        question_type=lambda d: np.where(d.dim.isin(STATIC_PROXY_DIMS), "static_proxy(action)", "temporal")
    )
    rows = []
    for (m, k, t), g in ref.groupby(["model", "frame_budget", "question_type"]):
        acc, lo, hi = cluster_bootstrap_ci(g, "correct", "group_id", n_boot=n_boot)
        rows.append(
            {"model": m, "frame_budget": k, "question_type": t, "n": len(g), "accuracy": acc, "ci_lo": lo, "ci_hi": hi}
        )
    return pd.DataFrame(rows)


def error_summary(long: pd.DataFrame) -> dict:
    inv = long[~long.valid]
    return {
        "n_rows": int(len(long)),
        "n_invalid": int(len(inv)),
        "invalid_by_condition": inv.groupby(["model", "frame_budget", "condition"])
        .size()
        .astype(int)
        .reset_index(name="n")
        .to_dict("records"),
        "top_invalid_responses": inv.response.fillna("<none>").str.slice(0, 80).value_counts().head(15).to_dict(),
        "ref_error_rate_by_dim": (1 - long[long.condition == REF].groupby(["model", "dim"]).correct.mean())
        .round(4)
        .reset_index(name="error_rate")
        .to_dict("records"),
    }


def analyze_sweep(root: Path, sweep_name: str, n_boot: int = 5000) -> Path:
    from research_lab.analysis.sweep_figures import make_figures

    out = root / "results" / "analysis" / sweep_name
    out.mkdir(parents=True, exist_ok=True)
    long = load_long(root, sweep_name)
    long.to_parquet(out / "long.parquet", index=False)  # per-question; git-ignored
    cond = condition_table(long, n_boot)
    cond.to_csv(out / "conditions.csv", index=False)
    contrasts = contrast_table(long, n_boot)
    contrasts.to_csv(out / "contrasts.csv", index=False)
    confirmatory_table(contrasts).to_csv(out / "confirmatory.csv", index=False)
    seed_instability(long).to_csv(out / "shuffle_seed_instability.csv", index=False)
    static_proxy(long, n_boot).to_csv(out / "static_proxy_h1_exploratory.csv", index=False)
    by_dim = long.groupby(["model", "frame_budget", "condition", "dim"]).correct.mean().reset_index(name="accuracy")
    by_dim.to_csv(out / "accuracy_by_dim.csv", index=False)
    (out / "errors.json").write_text(json.dumps(error_summary(long), indent=2, default=str))
    make_figures(cond, out)
    provenance = {
        "sweep_name": sweep_name,
        "runs": sorted(long.run_id.unique().tolist()),
        "n_boot": n_boot,
        "reference_condition": REF,
        "contrasts": CONTRASTS,
        "static_proxy_dims": sorted(STATIC_PROXY_DIMS),
        "generated_by": "research_lab.analysis.sweep_analysis.analyze_sweep",
    }
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2))
    return out
