import json

from typer.testing import CliRunner

from research_lab.cli import app

runner = CliRunner()


def _ok(args):
    r = runner.invoke(app, args)
    assert r.exit_code == 0, r.output + str(r.exception)
    return r.stdout


def test_prepare_validate_run_evaluate_reproduce(repo):
    cfg = str(repo / "configs/experiments/mock_ci.yaml")
    root = ["--repo-root", str(repo)]
    _ok(["datasets", "prepare", "--config", cfg, *root])
    _ok(["datasets", "validate", "--config", cfg, *root])
    out = json.loads(_ok(["run", "--config", cfg, *root]))
    s = out["summary"]
    assert s["complete"] and s["n_scored"] == 24
    assert s["accuracy"] == 1.0  # oracle mock on chronological frames
    run_id = s["run_id"]
    rep = json.loads(_ok(["reproduce", "--run-id", run_id, *root]))
    assert rep["response_exact_match_rate"] == 1.0 and rep["mismatched_question_ids"] == []
    man = json.loads((repo / "results/runs" / run_id / "manifest.json").read_text())
    for k in ("run_id", "dataset_manifest_checksum", "model_id", "frame_budget", "sampling", "seed", "status"):
        assert k in man
    assert man["status"] == "completed"


def test_resume_skips_completed(repo):
    cfg = str(repo / "configs/experiments/mock_ci.yaml")
    root = ["--repo-root", str(repo)]
    _ok(["datasets", "prepare", "--config", cfg, *root])
    first = json.loads(_ok(["run", "--config", cfg, *root, "--no-evaluate"]))
    pred = repo / "results/runs" / first["run_dir"].split("/")[-1] / "predictions.jsonl"
    lines = pred.read_text().splitlines()
    pred.write_text("\n".join(lines[:5]) + "\n")  # simulate interruption
    _ok(["run", "--config", cfg, *root, "--no-evaluate"])
    assert len(pred.read_text().splitlines()) == len(lines)


def test_reverse_perturbation_flips_direction_only(repo):
    p = repo / "configs/experiments/mock_rev.yaml"
    p.write_text(
        (repo / "configs/experiments/mock_ci.yaml")
        .read_text()
        .replace("mock-ci", "mock-rev")
        .replace("{frame_budget: 8}", "{frame_budget: 8, perturbation: reverse}")
    )
    root = ["--repo-root", str(repo)]
    _ok(["datasets", "prepare", "--config", str(p), *root])
    s = json.loads(_ok(["run", "--config", str(p), *root]))["summary"]
    assert s["by_dim"]["direction"]["accuracy"] == 0.0
    assert s["by_dim"]["static_colour"]["accuracy"] == 1.0


def test_doctor_runs_without_gpu(repo):
    rep = json.loads(_ok(["doctor", "--repo-root", str(repo)]))
    assert "verdict" in rep and "hf_token" in rep["credentials_present"]
    assert isinstance(rep["credentials_present"]["hf_token"], bool)


def test_mlflow_logging_to_local_sqlite(repo):
    p = repo / "configs/experiments/mock_mlflow.yaml"
    p.write_text(
        (repo / "configs/experiments/mock_ci.yaml")
        .read_text()
        .replace("mock-ci", "mock-mlflow")
        .replace("mlflow_tracking_uri: null", "mlflow_tracking_uri: sqlite:///mlflow.db")
    )
    root = ["--repo-root", str(repo)]
    _ok(["datasets", "prepare", "--config", str(p), *root])
    s = json.loads(_ok(["run", "--config", str(p), *root]))["summary"]
    assert s["mlflow_run_id"]
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{repo / 'mlflow.db'}")
    run = mlflow.get_run(s["mlflow_run_id"])
    assert run.data.metrics["accuracy"] == 1.0
    assert run.data.params["frame_budget"] == "8"
