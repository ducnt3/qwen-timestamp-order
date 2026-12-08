"""Amendment 2 robustness checks R1-R4 (research/preregistration.md), all exploratory.

Called by build_paper_assets.py, which passes its `macro` writer and `verified_arm` loader, so every number here
comes from results/verified/ like the rest of the paper.
  R1  shuffle seeds 2 and 3 (p2seed) next to seed 1 (p2test): C2 difference, recovery, recovered share, 8B rule
  R2  chronological frames with a reversed clock (p2revclock) against the reference and against C1
  R3  Qwen3.5 timestamp removal with max_new_tokens 128 (q35tokens): invalid rates and none - positional
  R4  byte-identical re-execution of four q35test cells (reproduce_report.json)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import pandas as pd

QVL = ["qwen3-vl-2b-instruct", "qwen3-vl-4b-instruct", "qwen3-vl-8b-instruct"]
Q35 = ["qwen3.5-2b", "qwen3.5-4b", "qwen3.5-9b"]
WORD = {"qwen3-vl-2b-instruct": "Two", "qwen3-vl-4b-instruct": "Four", "qwen3-vl-8b-instruct": "Eight"}


def pp(x: float) -> float:
    return 100 * x


def _correct(arm: pd.DataFrame, index: pd.Index) -> pd.Series:
    return arm.loc[index].correct.astype(float)


def seed_rows(arm: Callable) -> pd.DataFrame:
    """R1: one row per model x budget x seed. Seed 1 comes from p2test, seeds 2 and 3 from p2seed."""
    from research_lab.statistics.paired import paired_cluster_bootstrap

    rows = []
    for model in QVL:
        for budget in [4, 8, 16, 32]:
            ref = arm("p2test", model, budget, "chrono-tspositional")
            idx = ref.index
            rev = _correct(arm("p2test", model, budget, "reverse_blocks-tssource"), idx) - _correct(
                arm("p2test", model, budget, "reverse_blocks-tspositional"), idx
            )
            for seed in [1, 2, 3]:
                sw = "p2test" if seed == 1 else "p2seed"
                pos = _correct(arm(sw, model, budget, f"shuffle_blocks-tspositional-s{seed}"), idx)
                src = _correct(arm(sw, model, budget, f"shuffle_blocks-tssource-s{seed}"), idx)
                c2 = paired_cluster_bootstrap(pos, src, ref.group_id)
                loss = (ref.correct.astype(float) - pos).mean()
                rows.append(
                    {"model": model, "budget": budget, "seed": seed, "rec": c2["diff"], "lo": c2["ci_lo"]}
                    | {"hi": c2["ci_hi"], "loss": loss, "share": c2["diff"] / loss, "rev": rev.mean()}
                )
    return pd.DataFrame(rows)


def revclock_rows(arm: Callable, a_dir: Path) -> pd.DataFrame:
    """R2: reversed clock on chronological frames, paired against the reference, next to the C1 drop."""
    from research_lab.statistics.paired import paired_cluster_bootstrap

    conf = pd.read_csv(a_dir / "p2test" / "confirmatory.csv")
    c1 = conf[conf.hypothesis == "C1"].set_index(["model", "frame_budget"])["diff"]
    rows = []
    for model in QVL:
        for budget in [4, 8, 16, 32]:
            ref = arm("p2test", model, budget, "chrono-tspositional")
            new = _correct(arm("p2revclock", model, budget, "chrono-tsreversed"), ref.index)
            r = paired_cluster_bootstrap(ref.correct.astype(float), new, ref.group_id)
            rows.append({"model": model, "budget": budget, "diff": r["diff"], "lo": r["ci_lo"], "hi": r["ci_hi"]})
            rows[-1]["c1"] = c1[(model, budget)]
    return pd.DataFrame(rows)


def tokens_rows(arm: Callable) -> pd.DataFrame:
    """R3: Qwen3.5 `none` vs `positional` on chronological frames with room to answer (128 tokens)."""
    from research_lab.statistics.paired import paired_cluster_bootstrap

    rows = []
    for model in Q35:
        for budget in [8, 32]:
            pos = arm("q35tokens", model, budget, "chrono-tspositional")
            none = arm("q35tokens", model, budget, "chrono-tsnone").loc[pos.index]
            r = paired_cluster_bootstrap(pos.correct.astype(float), none.correct.astype(float), pos.group_id)
            rows.append(
                {"model": model, "budget": budget, "inv_pos": 1 - pos.valid.mean(), "inv_none": 1 - none.valid.mean()}
                | {"diff": r["diff"], "lo": r["ci_lo"], "hi": r["ci_hi"]}
            )
    t = pd.DataFrame(rows)
    t["interpretable"] = (t.inv_pos < 0.05) & (t.inv_none < 0.05)
    return t


def amendment2_numbers(lines: list[str], macro: Callable, arm: Callable, root: Path) -> tuple[pd.DataFrame, ...]:
    """Write the R1-R4 macros; returns the R1, R2 and R3 tables."""
    src = "results/verified/{p2test,p2seed}-*/scores.csv.gz (amendment2_robustness.seed_rows)"
    s = seed_rows(arm)
    big = s[(s.model != QVL[0]) & (s.budget >= 8)]
    lines.append(macro("SeedCTwoMin", pp(big.rec.min()), src, "{:+.1f}"))
    lines.append(macro("SeedCTwoMax", pp(big.rec.max()), src, "{:+.1f}"))
    lines.append(macro("SeedCTwoCIPos", f"{int((big.lo > 0).sum())} of {len(big)}", src))
    lines.append(macro("SeedCTwoLoMin", pp(big.lo.min()), src, "{:+.1f}"))
    for model in QVL:
        g = s[(s.model == model) & (s.budget >= 8)]
        w = WORD[model]
        span = g.groupby("budget").rec.agg(lambda x: x.max() - x.min())
        lines.append(macro(f"SeedRecSpan{w}BMax", pp(span.max()), src, "{:.1f}"))
        lines.append(macro(f"SeedShare{w}BMin", pp(g.share.min()), src, "{:.0f}"))
        lines.append(macro(f"SeedShare{w}BMax", pp(g.share.max()), src, "{:.0f}"))
        gap = g.rec - g.rev
        lines.append(macro(f"SeedGapPos{w}B", f"{int((gap > 0).sum())} of {len(g)}", src))
    e = s[(s.model == QVL[2]) & (s.budget >= 8)]
    rule = bool(((e.rec - e.rev) > 0).all())
    lines.append(macro("SeedRuleEightB", "holds" if rule else "fails", src, "{}"))
    for b, w in [(8, "Eight"), (32, "ThirtyTwo")]:
        m = e[e.budget == b]
        lines.append(macro(f"SeedShareEightB{w}Mean", pp(m.rec.sum() / m.loss.sum()), src, "{:.0f}"))
        lines.append(macro(f"SeedShareEightB{w}Min", pp(m.share.min()), src, "{:.0f}"))
        lines.append(macro(f"SeedShareEightB{w}Max", pp(m.share.max()), src, "{:.0f}"))
    lines.append(macro("SeedLossSpanMax", pp(s.groupby(["model", "budget"]).loss.agg(lambda x: x.max() - x.min()).max()), src, "{:.1f}"))

    src = "results/verified/{p2test,p2revclock}-*/scores.csv.gz (amendment2_robustness.revclock_rows)"
    r = revclock_rows(arm, root / "results" / "analysis")
    lines.append(macro("RevClockMin", pp(r["diff"].min()), src, "{:+.1f}"))
    lines.append(macro("RevClockMax", pp(r["diff"].max()), src, "{:+.1f}"))
    lines.append(macro("RevClockCINeg", f"{int((r.hi < 0).sum())} of {len(r)}", src))
    lines.append(macro("RevClockSmaller", f"{int((r['diff'].abs() < r.c1.abs()).sum())} of {len(r)}", src))
    lines.append(macro("RevClockCOneMin", pp(r.c1.abs().min()), src, "{:.1f}"))
    for model, w in [(QVL[1], "Four"), (QVL[2], "Eight")]:
        g = r[r.model == model]
        lines.append(macro(f"RevClock{w}BMin", pp(g["diff"].min()), src, "{:+.1f}"))
        lines.append(macro(f"RevClock{w}BMax", pp(g["diff"].max()), src, "{:+.1f}"))

    src = "results/verified/q35tokens-*/scores.csv.gz (amendment2_robustness.tokens_rows)"
    t = tokens_rows(arm)
    lines.append(macro("TokInvPosMax", pp(t.inv_pos.max()), src, "{:.1f}"))
    lines.append(macro("TokInvNoneMin", pp(t.inv_none.min()), src, "{:.1f}"))
    lines.append(macro("TokInvNoneMax", pp(t.inv_none.max()), src, "{:.1f}"))
    ok = t[t.interpretable]
    lines.append(macro("TokInterp", f"{len(ok)} of {len(t)}", src))
    if len(ok):
        lines.append(macro("TokDiffMin", pp(ok["diff"].min()), src, "{:+.1f}"))
        lines.append(macro("TokDiffMax", pp(ok["diff"].max()), src, "{:+.1f}"))

    reps = [json.loads(p.read_text()) for p in sorted((root / "results/verified").glob("q35test-*/reproduce_report.json"))]
    src = "results/verified/q35test-*/reproduce_report.json"
    if not all(x["response_exact_match_rate"] == 1.0 for x in reps):
        raise ValueError("a Qwen3.5 reproduction is not an exact match")
    lines.append(macro("QReproCells", len(reps), src))
    lines.append(macro("QReproResponses", f"{sum(x['n_common'] for x in reps):,}", src))
    out = root / "results" / "analysis" / "amend2"
    out.mkdir(parents=True, exist_ok=True)
    s.to_csv(out / "r1_seeds.csv", index=False)
    r.to_csv(out / "r2_reversed_clock.csv", index=False)
    t.to_csv(out / "r3_qwen35_tokens.csv", index=False)
    return s, r, t


def seed_table(s: pd.DataFrame) -> str:
    """R1 table: recovery under shuffle per seed, recovered share (pooled over seeds, seed range) and reversal recovery."""
    names = {QVL[0]: "2B", QVL[1]: "4B", QVL[2]: "8B"}
    body = []
    for model in QVL:
        body.append(r"\midrule")
        for i, budget in enumerate([8, 16, 32]):
            g = s[(s.model == model) & (s.budget == budget)].sort_values("seed")
            recs = " & ".join(f"${pp(x):+.1f}$" for x in g.rec)
            share = f"${pp(g.rec.sum() / g.loss.sum()):.0f}$ [${pp(g.share.min()):.0f}$, ${pp(g.share.max()):.0f}$]"
            body.append(f"{names[model] if i == 0 else ''} & {budget} & {recs} & {share} & ${pp(g.rev.iloc[0]):+.1f}$ \\\\")
    return "\n".join(
        [
            r"\begin{tabular}{@{}llrrrcr@{}}",
            r"\toprule",
            r" & & \multicolumn{3}{c}{shuffle recovery, seed} & share \% & reversal \\",
            r"Model & $k$ & 1 & 2 & 3 & pooled [range] & recovery \\",
            *body,
            r"\bottomrule",
            r"\end{tabular}",
        ]
    )
