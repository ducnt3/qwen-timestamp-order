import json

import pandas as pd
from typer.testing import CliRunner

from research_lab.cli import app

runner = CliRunner()


def _ok(args):
    r = runner.invoke(app, args)
    assert r.exit_code == 0, r.output + str(r.exception)
    return r.stdout


def test_sweep_then_analysis_end_to_end(repo):
    root = ["--repo-root", str(repo)]
    _ok(["datasets", "prepare", "--config", str(repo / "configs/experiments/mock_ci.yaml"), *root])
    out = json.loads(_ok(["sweep", "--config", str(repo / "configs/sweeps/mock_sweep.yaml"), *root]))
    assert out["n_cells"] == 18
    # second invocation is a no-op resume (all cells complete)
    _ok(["sweep", "--config", str(repo / "configs/sweeps/mock_sweep.yaml"), *root])
    a = json.loads(_ok(["analyze", "--sweep", "mocksweep", "--n-boot", "300", *root]))
    d = repo / "results/analysis/mocksweep"
    for f in (
        "conditions.csv",
        "contrasts.csv",
        "accuracy_vs_budget.png",
        "pareto_accuracy_vs_gpu_seconds.png",
        "shuffle_seed_instability.csv",
        "errors.json",
        "provenance.json",
    ):
        assert f in a["files"], f
    cond = pd.read_csv(d / "conditions.csv")
    ref = cond[cond.condition == "chrono-tspositional"]
    assert (ref.accuracy == 1.0).all()
    rev = cond[cond.condition == "reverse-tspositional"]
    assert (rev.accuracy == 0.5).all() and (rev.flip_rate_vs_ref == 0.5).all()  # direction flips, colour stays
    c = pd.read_csv(d / "contrasts.csv")
    drop = c[(c.contrast == "reverse_drop_monotonic_clock") & (c.scope == "all")]
    assert (drop["diff"] == -0.5).all() and drop.p_holm.notna().all()
