"""Build every number, table and figure the manuscript uses from results/analysis/<sweep>/ CSVs.

Outputs (all regenerated, never hand-edited):
  paper/tables/numbers.tex       \\newcommand macros used in the text
  paper/tables/confirmatory.tex  preregistered C1-C4 summary
  paper/tables/recovery.tex      exploratory timestamp recovery under shuffle vs reversal
  paper/tables/seeds.tex         Amendment 2 R1: recovery per shuffle seed (scripts/amendment2_robustness.py)
  paper/figures/effects.pdf      per-cell confirmatory estimates with 95% CIs
  paper/figures/direction.pdf    TVBench moving_direction answer decomposition
  paper/claims.json              macro -> value -> source file, for the claim-evidence map
Run: uv run python scripts/build_paper_assets.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from amendment2_robustness import amendment2_numbers, seed_table  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "results" / "analysis"
PAPER = ROOT / "paper"
SWEEPS = {"p2test": "Qwen3-VL, TempCompass", "p2tvb": "Qwen3-VL, TVBench", "q35test": "Qwen3.5, TempCompass"}
MODELS = {
    "qwen3-vl-2b-instruct": "2B",
    "qwen3-vl-4b-instruct": "4B",
    "qwen3-vl-8b-instruct": "8B",
    "qwen3.5-2b": "2B",
    "qwen3.5-4b": "4B",
    "qwen3.5-9b": "9B",
}
HYP = ["C1", "C2", "C3", "C4"]

claims: dict[str, dict] = {}


def macro(name: str, value, source: str, fmt: str = "{:.3f}") -> str:
    if not re.fullmatch(r"[A-Za-z]+", name):
        raise ValueError(name)
    text = fmt.format(value) if isinstance(value, float) else str(value)
    if fmt.startswith("{:+") or (isinstance(value, float) and value < 0):
        text = f"\\ensuremath{{{text}}}"  # true minus sign in running text
    claims[name] = {"value": text, "source": source}
    return f"\\newcommand{{\\{name}}}{{{text}}}"


def pp(x: float) -> float:
    return 100 * x


def load(sweep: str, name: str) -> pd.DataFrame:
    return pd.read_csv(A / sweep / name)


def confirmatory_numbers(lines: list[str]) -> dict[str, pd.DataFrame]:
    tables = {}
    for sw, tag in [("p2test", "TC"), ("p2tvb", "TVB"), ("q35test", "QTC")]:
        conf = load(sw, "confirmatory.csv")
        tables[sw] = conf
        src = f"results/analysis/{sw}/confirmatory.csv"
        for h, word in zip(HYP, ["One", "Two", "Three", "Four"]):
            g = conf[conf.hypothesis == h]
            lines.append(macro(f"C{word}{tag}Sup", f"{int(g.supported.sum())}/{len(g)}", src))
            lines.append(macro(f"C{word}{tag}Min", pp(g["diff"].abs().min()), src, "{:.1f}"))
            lines.append(macro(f"C{word}{tag}Max", pp(g["diff"].abs().max()), src, "{:.1f}"))
        lines.append(macro(f"Holm{tag}Max", float(conf.p_holm_confirmatory.max()), src, "{:.4f}"))
        lines.append(macro(f"Sup{tag}Total", int(conf.supported.sum()), src))
        lines.append(macro(f"Cells{tag}Total", len(conf), src))
    q = tables["q35test"]
    fail = q[(q.hypothesis == "C2") & (~q.supported)].iloc[0]
    src = "results/analysis/q35test/confirmatory.csv"
    lines.append(macro("QTwoFailModel", MODELS[fail.model], src))
    lines.append(macro("QTwoFailBudget", int(fail.frame_budget), src))
    lines.append(macro("QTwoFailDiff", pp(fail["diff"]), src, "{:+.1f}"))
    lines.append(macro("QTwoFailLo", pp(fail.ci_lo), src, "{:+.1f}"))
    lines.append(macro("QTwoFailHi", pp(fail.ci_hi), src, "{:+.1f}"))
    lines.append(macro("QTwoFailP", float(fail.p_holm_confirmatory), src, "{:.2f}"))
    return tables


def condition_numbers(lines: list[str]) -> None:
    for sw, tag in [("p2test", "TC"), ("p2tvb", "TVB"), ("q35test", "QTC")]:
        c = load(sw, "conditions.csv")
        src = f"results/analysis/{sw}/conditions.csv"
        ref = c[c.condition == "chrono-tspositional"]
        lines.append(macro(f"Ref{tag}Min", ref.accuracy.min(), src, "{:.2f}"))
        lines.append(macro(f"Ref{tag}Max", ref.accuracy.max(), src, "{:.2f}"))
        answers = int(c.n.sum())
        invalid = int(round((c.invalid_rate * c.n).sum()))
        lines.append(macro(f"Answers{tag}", f"{answers:,}", src))
        lines.append(macro(f"Invalid{tag}", f"{invalid:,}", src))
        cells = len(c)
        ref_n = ref.n.unique()
        if len(ref_n) != 1:
            raise ValueError(f"{sw}: reference cells disagree on question count {ref_n}")
        lines.append(macro(f"Questions{tag}", f"{int(ref_n[0]):,}", src))
        lines.append(macro(f"Cells{tag}", cells, src))
    dev = load("p2dev", "conditions.csv")
    dev_n = dev[dev.condition == "chrono-tspositional"].n.unique()
    if len(dev_n) != 1:
        raise ValueError(f"p2dev: reference cells disagree on question count {dev_n}")
    lines.append(macro("QuestionsDev", int(dev_n[0]), "results/analysis/p2dev/conditions.csv"))
    for sw, tag in [("p2test", "TC"), ("p2tvb", "TVB")]:  # clusters of the group bootstrap
        f = sorted((ROOT / "results" / "verified").glob(f"{sw}-*/scores.csv.gz"))[0]
        lines.append(macro(f"Groups{tag}", f"{pd.read_csv(f).group_id.nunique():,}", f"results/verified/{sw}-*/scores.csv.gz (unique group_id)"))
    c = load("q35test", "conditions.csv")
    src = "results/analysis/q35test/conditions.csv"
    none = c[c.condition == "chrono-tsnone"]
    other = c[c.condition != "chrono-tsnone"]
    lines.append(macro("QNoneInvalidMin", pp(none.invalid_rate.min()), src, "{:.0f}"))
    lines.append(macro("QNoneInvalidMax", pp(none.invalid_rate.max()), src, "{:.0f}"))
    lines.append(macro("QOtherInvalidMax", pp(other.invalid_rate.max()), src, "{:.1f}"))


def exploratory_numbers(lines: list[str]) -> None:
    for sw, tag in [("p2test", "TC"), ("p2tvb", "TVB")]:
        k = load(sw, "contrasts.csv")
        src = f"results/analysis/{sw}/contrasts.csv"
        k = k[k.scope == "all"]
        ts = k[k.contrast == "ts_text_effect_chrono"]
        for mid, word in [("qwen3-vl-2b-instruct", "Two"), ("qwen3-vl-4b-instruct", "Four"), ("qwen3-vl-8b-instruct", "Eight")]:
            g = ts[ts.model == mid]
            lines.append(macro(f"TsText{tag}{word}Min", pp(g["diff"].min()), src, "{:+.1f}"))
            lines.append(macro(f"TsText{tag}{word}Max", pp(g["diff"].max()), src, "{:+.1f}"))
        rec = k[(k.contrast == "shuffle_blocks_recovery_by_traveling_ts") & (k.model == "qwen3-vl-2b-instruct")]
        lines.append(macro(f"TwoBRec{tag}Min", pp(rec["diff"].min()), src, "{:+.1f}"))
        lines.append(macro(f"TwoBRec{tag}Max", pp(rec["diff"].max()), src, "{:+.1f}"))

    d = load("p2tvb", "accuracy_by_dim.csv")
    src = "results/analysis/p2tvb/accuracy_by_dim.csv"
    piv = d.pivot_table(index=["model", "frame_budget", "dim"], columns="condition", values="accuracy")
    ac = piv.xs("action_count", level="dim")
    rev = ac["reverse-tspositional"] - ac["chrono-tspositional"]
    lines.append(macro("CountRevMin", pp(rev.min()), src, "{:+.1f}"))
    lines.append(macro("CountRevMax", pp(rev.max()), src, "{:+.1f}"))
    sb = (ac["shuffle_blocks-tspositional-s1"] - ac["chrono-tspositional"]).xs(32, level="frame_budget")
    sb = sb.drop("qwen3-vl-2b-instruct")
    lines.append(macro("CountShufBigMin", pp(sb.abs().min()), src, "{:.1f}"))
    lines.append(macro("CountShufBigMax", pp(sb.abs().max()), src, "{:.1f}"))
    md = piv.xs("moving_direction", level="dim").loc[("qwen3-vl-4b-instruct", 32)]
    lines.append(
        macro("MovFourPos", pp(md["shuffle_blocks-tspositional-s1"] - md["chrono-tspositional"]), src, "{:+.1f}")
    )
    lines.append(
        macro("MovFourSrc", pp(md["shuffle_blocks-tssource-s1"] - md["chrono-tspositional"]), src, "{:+.1f}")
    )


def qwen35_valid_only_c2(lines: list[str]) -> None:
    """Exploratory: C2 on questions answered validly in both arms, from the promoted Qwen3.5 scores."""
    from research_lab.statistics.paired import paired_cluster_bootstrap

    src = "results/verified/q35test-*/scores.csv.gz (both-valid subset)"
    rows = []
    for model in ["qwen3.5-4b", "qwen3.5-9b"]:
        for budget in [8, 16, 32]:
            a = verified_arm("q35test", model, budget, "shuffle_blocks-tspositional-s1")
            b = verified_arm("q35test", model, budget, "shuffle_blocks-tssource-s1").loc[a.index]
            keep = a.valid & b.valid
            r = paired_cluster_bootstrap(a.correct[keep], b.correct[keep], a.group_id[keep])
            rows.append(r | {"model": model, "budget": budget, "inv_pos": 1 - a.valid.mean(), "inv_src": 1 - b.valid.mean()})
    t = pd.DataFrame(rows)
    lines.append(macro("QTwoValidMin", pp(t["diff"].min()), src, "{:+.1f}"))
    lines.append(macro("QTwoValidMax", pp(t["diff"].max()), src, "{:+.1f}"))
    lines.append(macro("QTwoValidCIExcl", f"{int((t.ci_lo > 0).sum())}/{len(t)}", src))
    f = t[(t.model == "qwen3.5-9b") & (t.budget == 32)].iloc[0]
    lines.append(macro("QTwoFailValidDiff", pp(f["diff"]), src, "{:+.1f}"))
    lines.append(macro("QTwoFailValidLo", pp(f.ci_lo), src, "{:+.1f}"))
    lines.append(macro("QTwoFailValidHi", pp(f.ci_hi), src, "{:+.1f}"))
    lines.append(macro("QTwoFailValidN", int(f.n), src))
    lines.append(macro("QTwoFailInvPos", pp(f.inv_pos), src, "{:.1f}"))
    lines.append(macro("QTwoFailInvSrc", pp(f.inv_src), src, "{:.1f}"))


def verified_arm(sweep: str, model: str, budget: int, cond: str) -> pd.DataFrame:
    hits = sorted((ROOT / "results/verified").glob(f"{sweep}-{model}-{budget}f-{cond}-*"))
    if len(hits) != 1:
        raise FileNotFoundError(f"{sweep} {model} {budget} {cond}: {hits}")
    return pd.read_csv(hits[0] / "scores.csv.gz").set_index("question_id")


def ratio_ci(num: pd.Series, den: pd.Series, groups: pd.Series, n_boot: int = 5000, seed: int = 0) -> tuple:
    """Percentile CI of sum(num) / sum(den) from resampling whole source-clip groups."""
    agg = pd.DataFrame({"n": num, "d": den, "g": groups}).groupby("g").sum()
    idx = np.random.default_rng(seed).integers(0, len(agg), size=(n_boot, len(agg)))
    n, d = agg.n.to_numpy(), agg.d.to_numpy()
    lo, hi = np.quantile(n[idx].sum(1) / d[idx].sum(1), [0.025, 0.975])
    return n.sum() / d.sum(), lo, hi


def recovery_rows() -> pd.DataFrame:
    """Exploratory: what exact travelling timestamps restore under patch shuffle and under patch reversal."""
    from research_lab.statistics.paired import paired_cluster_bootstrap

    rows = []
    for sw in SWEEPS:
        conf = load(sw, "conditions.csv")
        cells = conf[conf.frame_budget >= 8][["model", "frame_budget"]].drop_duplicates()
        for model, budget in cells.itertuples(index=False):
            ref = verified_arm(sw, model, budget, "chrono-tspositional")
            arms = {
                (pert, mode): verified_arm(sw, model, budget, f"{pert}-ts{mode}{seed}")
                .loc[ref.index]
                .correct.astype(float)
                for pert, seed in [("shuffle_blocks", "-s1"), ("reverse_blocks", "")]
                for mode in ["positional", "source"]
            }
            rec = {p: arms[p, "source"] - arms[p, "positional"] for p in ["shuffle_blocks", "reverse_blocks"]}
            drop = ref.correct.astype(float) - arms["shuffle_blocks", "positional"]
            share, share_lo, share_hi = ratio_ci(rec["shuffle_blocks"], drop, ref.group_id)
            gap = paired_cluster_bootstrap(rec["reverse_blocks"], rec["shuffle_blocks"], ref.group_id)
            rows.append(
                {"sweep": sw, "model": model, "budget": budget, "shuffle": rec["shuffle_blocks"].mean()}
                | {"reverse": rec["reverse_blocks"].mean(), "share": share, "share_lo": share_lo, "share_hi": share_hi}
                | {"gap": gap["diff"], "gap_lo": gap["ci_lo"], "gap_hi": gap["ci_hi"]}
            )
    return pd.DataFrame(rows)


def recovery_numbers(lines: list[str], t: pd.DataFrame) -> None:
    src = "results/verified/*/scores.csv.gz (recovery_rows in build_paper_assets.py)"
    word = {8: "Eight", 16: "Sixteen", 32: "ThirtyTwo"}
    tc = t[t.sweep == "p2test"]
    for r in tc[tc.model == "qwen3-vl-8b-instruct"].itertuples():
        for suffix, v in [("", r.share), ("Lo", r.share_lo), ("Hi", r.share_hi)]:
            lines.append(macro(f"ShareEightB{word[r.budget]}{suffix}", pp(v), src, "{:.0f}"))
    for mid, tag in [("2b", "Two"), ("4b", "Four"), ("8b", "Eight")]:
        g = tc[tc.model == f"qwen3-vl-{mid}-instruct"]
        for col, name in [("reverse", "RevRec"), ("shuffle", "ShufRec")]:
            lines.append(macro(f"{name}{tag}BMin", pp(g[col].min()), src, "{:+.1f}"))
            lines.append(macro(f"{name}{tag}BMax", pp(g[col].max()), src, "{:+.1f}"))
        lines.append(macro(f"Share{tag}BMin", pp(g.share.min()), src, "{:.0f}"))
        lines.append(macro(f"Share{tag}BMax", pp(g.share.max()), src, "{:.0f}"))
        both = t[t.model == f"qwen3-vl-{mid}-instruct"]
        lines.append(macro(f"GapPos{tag}B", f"{int((both.gap_lo > 0).sum())} of {len(both)}", src))
        lines.append(macro(f"GapNeg{tag}B", int((both.gap_hi < 0).sum()), src))
    eight = t[t.model == "qwen3-vl-8b-instruct"]
    lines.append(macro("RevRecEightBAllMax", pp(eight.reverse.max()), src, "{:.1f}"))
    q = t[t.sweep == "q35test"]
    lines.append(macro("QGapPos", f"{int((q.gap_lo > 0).sum())} of {len(q)}", src))
    lines.append(macro("QShareMin", pp(q.share.min()), src, "{:.0f}"))
    lines.append(macro("QShareMax", pp(q.share.max()), src, "{:.0f}"))
    lines.append(macro("QRevRecMin", pp(q.reverse.min()), src, "{:+.1f}"))
    lines.append(macro("QRevRecMax", pp(q.reverse.max()), src, "{:+.1f}"))
    md = load("p2tvb", "accuracy_by_dim.csv")
    md = md[(md.dim == "moving_direction") & (md.model == "qwen3-vl-4b-instruct") & (md.frame_budget == 32)]
    a = md.set_index("condition").accuracy
    pos, rec = a["shuffle_blocks-tspositional-s1"], a["shuffle_blocks-tssource-s1"]
    src = "results/analysis/p2tvb/accuracy_by_dim.csv"
    lines.append(macro("MovFourShare", pp((rec - pos) / (a["chrono-tspositional"] - pos)), src, "{:.0f}"))


def recovery_table(t: pd.DataFrame) -> str:
    budgets = [8, 16, 32]
    body = []
    for sw, title in SWEEPS.items():
        body.append(r"\midrule")
        g = t[t.sweep == sw]
        for i, model in enumerate(sorted(g.model.unique())):
            cells = []
            for b in budgets:
                r = g[(g.model == model) & (g.budget == b)]
                if r.empty:
                    cells.append("-- & -- & --")
                    continue
                r = r.iloc[0]
                gap = f"${pp(r.gap):+.1f}$ [${pp(r.gap_lo):+.1f}$, ${pp(r.gap_hi):+.1f}$]"
                cells.append(f"${pp(r.shuffle):+.1f}$ (${pp(r.share):.0f}$\\%) & ${pp(r.reverse):+.1f}$ & {gap}")
            body.append(f"{title if i == 0 else ''} & {MODELS[model]} & " + " & ".join(cells) + r" \\")
    return "\n".join(
        [
            r"\begin{tabular}{@{}ll" + "rrr" * len(budgets) + "@{}}",
            r"\toprule",
            " & & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{b} frames}}" for b in budgets) + r" \\",
            " & & " + " & ".join(["shuffle", "reverse", "difference [CI]"] * len(budgets)) + r" \\",
            *body,
            r"\bottomrule",
            r"\end{tabular}",
        ]
    )


def support_and_repro_numbers(lines: list[str], tables: dict[str, pd.DataFrame]) -> None:
    q = tables["q35test"]
    src = "results/analysis/q35test/confirmatory.csv"
    lines.append(macro("QSupTotal", f"{int(q.supported.sum())} of {len(q)}", src))
    reps = [json.loads(p.read_text()) for p in sorted((ROOT / "results/verified").glob("p2*/reproduce_report.json"))]
    src = "results/verified/p2*/reproduce_report.json"
    if not all(r["response_exact_match_rate"] == 1.0 for r in reps):
        raise ValueError("a reproduction report is not an exact match")
    lines.append(macro("ReproCells", len(reps), src))
    lines.append(macro("ReproResponses", f"{sum(r['n_common'] for r in reps):,}", src))


def direction_numbers(lines: list[str]) -> pd.DataFrame:
    de = load("p2tvb", "direction_errors.csv")
    src = "results/analysis/p2tvb/direction_errors.csv"
    sweep = pd.DataFrame(json.loads((ROOT / "results/sweeps/p2tvb.json").read_text())["runs"])
    de = de.merge(sweep[["run_id", "model", "frame_budget", "perturbation", "timestamp_mode"]], on="run_id")
    coherent = (de.timestamp_mode == "positional") & de.perturbation.isin(["none", "reverse"])
    conflict = (de.timestamp_mode == "source") & (de.perturbation == "reverse_blocks")
    de = de[coherent | conflict]
    chrono, rev = de[de.perturbation == "none"], de[de.perturbation == "reverse"]
    conf = de[de.perturbation == "reverse_blocks"]
    lines.append(macro("MovConfOppMin", pp(conf.opposite.min()), src, "{:.0f}"))
    lines.append(macro("MovConfOppMax", pp(conf.opposite.max()), src, "{:.0f}"))
    lines.append(macro("MovConfCorMin", pp(conf.correct.min()), src, "{:.0f}"))
    lines.append(macro("MovConfCorMax", pp(conf.correct.max()), src, "{:.0f}"))
    two32 = chrono[(chrono.model == "qwen3-vl-2b-instruct") & (chrono.frame_budget == 32)].iloc[0]
    two8 = chrono[(chrono.model == "qwen3-vl-2b-instruct") & (chrono.frame_budget == 8)].iloc[0]
    lines.append(macro("MovTwoAcc", two32.correct, src, "{:.3f}"))
    lines.append(macro("MovTwoOpp", pp(two32.opposite), src, "{:.0f}"))
    lines.append(macro("MovTwoOppEight", pp(two8.opposite), src, "{:.0f}"))
    big = chrono[chrono.model != "qwen3-vl-2b-instruct"]
    lines.append(macro("MovBigOppMin", pp(big.opposite.min()), src, "{:.0f}"))
    lines.append(macro("MovBigOppMax", pp(big.opposite.max()), src, "{:.0f}"))
    lines.append(macro("MovRevOppMin", pp(rev.opposite.min()), src, "{:.0f}"))
    lines.append(macro("MovRevOppMax", pp(rev.opposite.max()), src, "{:.0f}"))
    return de


def confirmatory_table(tables: dict[str, pd.DataFrame]) -> str:
    desc = {
        "C1": r"reverse, monotonic clock $-$ ref.",
        "C2": r"shuffle\_blocks: source $-$ positional clock",
        "C3": r"reverse\_blocks, exact clock $-$ ref.",
        "C4": r"shuffle\_blocks, exact clock $-$ ref.",
    }
    rows = []
    for h in HYP:
        cells = []
        for sw in SWEEPS:
            g = tables[sw][tables[sw].hypothesis == h]
            lo, hi = sorted([pp(g["diff"].min()), pp(g["diff"].max())])
            cells.append(f"{int(g.supported.sum())}/{len(g)} & ${lo:+.1f}$ to ${hi:+.1f}$")
        rows.append(f"{h} & {desc[h]} & " + " & ".join(cells) + r" \\")
    head = " & ".join(rf"\multicolumn{{2}}{{c}}{{{v}}}" for v in SWEEPS.values())
    return "\n".join(
        [
            r"\begin{tabular}{@{}ll" + "rr" * len(SWEEPS) + "@{}}",
            r"\toprule",
            rf" & Contrast & {head} \\",
            r" & & " + " & ".join(["sup. & range (pp)"] * len(SWEEPS)) + r" \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
        ]
    )


def effects_figure(tables: dict[str, pd.DataFrame]) -> None:
    colors = {"2B": "#1b9e77", "4B": "#d95f02", "8B": "#7570b3", "9B": "#7570b3"}
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3), sharey=True)
    for ax, (sw, title) in zip(axes, SWEEPS.items()):
        conf = tables[sw]
        for hi, h in enumerate(HYP):
            g = conf[conf.hypothesis == h].sort_values(["model", "frame_budget"]).reset_index(drop=True)
            offs = [(i - (len(g) - 1) / 2) * (0.7 / max(len(g), 1)) for i in range(len(g))]
            for off, r in zip(offs, g.itertuples()):
                m = MODELS[r.model]
                ax.errorbar(
                    hi + off,
                    pp(r.diff),
                    yerr=[[pp(r.diff - r.ci_lo)], [pp(r.ci_hi - r.diff)]],
                    fmt="o" if r.supported else "x",
                    ms=2.5,
                    lw=0.6,
                    color=colors[m],
                )
        ax.axhline(0, color="0.5", lw=0.5)
        ax.set_xticks(range(len(HYP)), HYP)
        ax.set_title(title, fontsize=7.5)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("paired difference (pp)", fontsize=7.5)
    handles = [plt.Line2D([], [], color=c, marker="o", ls="", ms=3) for c in ["#1b9e77", "#d95f02", "#7570b3"]]
    axes[1].legend(handles, ["2B", "4B", "8B / 9B"], fontsize=6.5, loc="upper right", frameon=False)
    fig.tight_layout(pad=0.3)
    fig.savefig(PAPER / "figures" / "effects.pdf")
    plt.close(fig)


def direction_figure(de: pd.DataFrame) -> None:
    order = ["correct", "opposite", "vflip", "hflip"]
    colors = ["#1b9e77", "#d95f02", "#bdbdbd", "#7a7a7a"]
    de = de.copy()
    de["label"] = de.model.map(MODELS) + "/" + de.frame_budget.astype(str) + "f"
    fig, axes = plt.subplots(1, 3, figsize=(3.3, 2.2), sharey=True)
    panels = [
        ("none", "chronological"),
        ("reverse", "reversed,\nclock agrees"),
        ("reverse_blocks", "reversed,\nclock conflicts"),
    ]
    for ax, (pert, title) in zip(axes, panels):
        g = de[de.perturbation == pert].sort_values(["model", "frame_budget"])
        bottom = [0.0] * len(g)
        for k, c in zip(order, colors):
            ax.bar(g.label, g[k], bottom=bottom, color=c, width=0.75, label=k)
            bottom = [b + v for b, v in zip(bottom, g[k])]
        ax.set_title(title, fontsize=6.5)
        ax.tick_params(axis="x", labelrotation=90, labelsize=6)
        ax.tick_params(axis="y", labelsize=6.5)
    axes[0].set_ylabel("fraction of answers", fontsize=7)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=6, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(pad=0.3, rect=(0, 0.07, 1, 1))
    fig.savefig(PAPER / "figures" / "direction.pdf")
    plt.close(fig)


def main() -> None:
    (PAPER / "tables").mkdir(exist_ok=True)
    (PAPER / "figures").mkdir(exist_ok=True)
    lines = ["% Generated by scripts/build_paper_assets.py; do not edit."]
    tables = confirmatory_numbers(lines)
    condition_numbers(lines)
    exploratory_numbers(lines)
    qwen35_valid_only_c2(lines)
    support_and_repro_numbers(lines, tables)
    recovery = recovery_rows()
    recovery_numbers(lines, recovery)
    (PAPER / "tables" / "recovery.tex").write_text(recovery_table(recovery) + "\n")
    de = direction_numbers(lines)
    seeds, _, _ = amendment2_numbers(lines, macro, verified_arm, ROOT)
    (PAPER / "tables" / "seeds.tex").write_text(seed_table(seeds) + "\n")
    (PAPER / "tables" / "numbers.tex").write_text("\n".join(lines) + "\n")
    (PAPER / "tables" / "confirmatory.tex").write_text(confirmatory_table(tables) + "\n")
    effects_figure(tables)
    direction_figure(de)
    (PAPER / "claims.json").write_text(json.dumps(claims, indent=1) + "\n")
    print(f"{len(claims)} macros")


if __name__ == "__main__":
    main()
