"""research-lab CLI. Non-interactive; all paid/cloud actions are dry-run only."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer

from research_lab import paths
from research_lab.config import find_repo_root, load_config

app = typer.Typer(no_args_is_help=True, add_completion=False)
datasets_app = typer.Typer(no_args_is_help=True)
venues_app = typer.Typer(no_args_is_help=True)
paper_app = typer.Typer(no_args_is_help=True)
app.add_typer(datasets_app, name="datasets")
app.add_typer(venues_app, name="venues")
app.add_typer(paper_app, name="paper")

ConfigOpt = Annotated[Path, typer.Option("--config", "-c", exists=True, dir_okay=False)]
ROOT = Annotated[Path | None, typer.Option("--repo-root", help="defaults to nearest pyproject.toml")]


def _root(p: Path | None) -> Path:
    return (p or find_repo_root(Path.cwd())).resolve()


def _echo(obj: object) -> None:
    typer.echo(json.dumps(obj, indent=2, default=str))


def _run_path(root: Path, run_id: str) -> Path:
    p = root / "results" / "runs" / run_id
    if not p.exists():
        raise typer.BadParameter(f"run not found: {p}")
    return p


@app.command()
def doctor(repo_root: ROOT = None, require_gpu: bool = False) -> None:
    """Report Python/GPU/driver/container compatibility (no secret values)."""
    from research_lab.doctor import run_doctor

    rep = run_doctor(paths.data_root(_root(repo_root)))
    _echo(rep)
    if require_gpu and not rep["verdict"]["gpu_inference"]:
        raise typer.Exit(1)


@datasets_app.command("prepare")
def datasets_prepare(config: ConfigOpt, repo_root: ROOT = None, no_download: bool = False) -> None:
    """Download (if permitted) and build the versioned dataset manifest."""
    from research_lab.datasets import build_manifest, write_manifest

    root = _root(repo_root)
    cfg = load_config(config, root)
    samples = build_manifest(cfg.dataset, paths.video_dir(cfg, root), download=not no_download)
    sha = write_manifest(samples, paths.manifest_path(cfg, root))
    splits = {k: sum(s.split == k for s in samples) for k in ("dev", "test")}
    _echo({"manifest": str(paths.manifest_path(cfg, root)), "sha256": sha, "n": len(samples), "splits": splits})


@datasets_app.command("validate")
def datasets_validate(config: ConfigOpt, repo_root: ROOT = None) -> None:
    """Check manifest integrity: unique ids, videos present, checksums, no group leakage across splits."""
    from research_lab.datasets import read_manifest
    from research_lab.datasets.base import sha256_file

    root = _root(repo_root)
    cfg = load_config(config, root)
    samples, sha = read_manifest(paths.manifest_path(cfg, root))
    vdir = paths.video_dir(cfg, root)
    ids = [s.question_id for s in samples]
    group_splits: dict[str, set] = {}
    for s in samples:
        group_splits.setdefault(s.group_id, set()).add(s.split)
    missing, bad_sha = [], []
    for vid, s in {s.video_id: s for s in samples}.items():
        p = vdir / s.video_uri
        if not p.exists():
            missing.append(vid)
        elif s.video_sha256 and sha256_file(p) != s.video_sha256:
            bad_sha.append(vid)
    rep = {
        "manifest_sha256": sha,
        "n": len(samples),
        "duplicate_ids": len(ids) - len(set(ids)),
        "missing_videos": len(missing),
        "checksum_mismatch": len(bad_sha),
        "leaking_groups": sum(len(v) > 1 for v in group_splits.values()),
    }
    _echo(rep)
    if rep["duplicate_ids"] or rep["missing_videos"] or rep["checksum_mismatch"] or rep["leaking_groups"]:
        raise typer.Exit(1)


@app.command()
def run(
    config: ConfigOpt,
    repo_root: ROOT = None,
    run_id: str | None = None,
    dry_run: bool = False,
    evaluate_after: Annotated[bool, typer.Option("--evaluate/--no-evaluate")] = True,
) -> None:
    """Run (or resume) inference for an experiment config."""
    from research_lab.evaluation.pipeline import evaluate_run
    from research_lab.inference.runner import run as do_run

    root = _root(repo_root)
    out = do_run(load_config(config, root), root, run_id=run_id, dry_run=dry_run)
    result = {"run_dir": str(out), "manifest": json.loads((out / "manifest.json").read_text())["status"]}
    if evaluate_after and not dry_run:
        result["summary"] = evaluate_run(out, root)
    _echo(result)


@app.command()
def evaluate(run_id: Annotated[str, typer.Option("--run-id")], repo_root: ROOT = None, no_mlflow: bool = False) -> None:
    """Score raw predictions of a run (deterministic, offline)."""
    from research_lab.evaluation.pipeline import evaluate_run

    root = _root(repo_root)
    _echo(evaluate_run(_run_path(root, run_id), root, log_mlflow=not no_mlflow))


@app.command()
def analyze(
    run_ids: Annotated[list[str] | None, typer.Option("--run-ids")] = None,
    sweep: Annotated[str | None, typer.Option("--sweep", help="regenerate tables/figures for a sweep")] = None,
    n_boot: int = 5000,
    repo_root: ROOT = None,
) -> None:
    """Side-by-side run table (--run-ids) or full sweep analysis (--sweep)."""
    root = _root(repo_root)
    if sweep:
        from research_lab.analysis.sweep_analysis import analyze_sweep

        out = analyze_sweep(root, sweep, n_boot=n_boot)
        _echo({"analysis_dir": str(out), "files": sorted(p.name for p in out.iterdir())})
        return
    rows = []
    for r in run_ids or []:
        s = json.loads((_run_path(root, r) / "summary.json").read_text())
        m = json.loads((_run_path(root, r) / "manifest.json").read_text())
        keys = ("run_id", "model_id", "frame_budget", "perturbation", "timestamp_mode")
        rows.append(
            {k: m.get(k) for k in keys}
            | {
                k: s.get(k)
                for k in ("n_scored", "accuracy", "accuracy_ci95", "invalid_rate", "latency_p50_s", "peak_vram_gib")
            }
        )
    _echo(rows)


@app.command("direction-errors")
def direction_errors(
    sweep: Annotated[str, typer.Option("--sweep", help="a TVBench sweep, e.g. p2tvb")],
    repo_root: ROOT = None,
) -> None:
    """Classify moving_direction answers as correct / opposite / one-axis flip per run."""
    import yaml

    from research_lab.analysis.direction_errors import decompose_sweep, load_annotations

    root = _root(repo_root)
    spec = json.loads((root / "results" / "sweeps" / f"{sweep}.json").read_text())
    ds = yaml.safe_load((root / "configs" / "datasets" / "tvbench.yaml").read_text())
    runs = {r["run_id"]: _run_path(root, r["run_id"]) / "scores.csv" for r in spec["runs"]}
    out = root / "results" / "analysis" / sweep / "direction_errors.csv"
    table = decompose_sweep(runs, load_annotations(ds["hf_repo"], ds["revision"]), out)
    _echo({"out": str(out), "runs": len(table)})


@app.command("sweep")
def sweep_cmd(
    config: ConfigOpt,
    repo_root: ROOT = None,
    only_model: Annotated[str | None, typer.Option(help="run cells of one model name only")] = None,
    dry_run: bool = False,
) -> None:
    """Run a factorial sweep (model x budget x condition), loading each model once; resumable."""
    from research_lab.inference.sweep import load_sweep, run_sweep

    root = _root(repo_root)
    idx = run_sweep(load_sweep(config), root, only_model=only_model, dry_run=dry_run)
    index = json.loads(idx.read_text())
    _echo({"index": str(idx), "n_cells": len(index["runs"])})


@app.command()
def reproduce(run_id: Annotated[str, typer.Option("--run-id")], repo_root: ROOT = None) -> None:
    """Re-execute a run from its frozen resolved config into a new run dir and diff predictions."""
    from research_lab.config import ResolvedConfig
    from research_lab.evaluation.pipeline import compare_runs, evaluate_run
    from research_lab.inference.runner import run as do_run

    root = _root(repo_root)
    src = _run_path(root, run_id)
    cfg = ResolvedConfig(**json.loads((src / "config.resolved.json").read_text()))
    new_id = f"{run_id}-repro-{datetime.now(UTC).strftime('%Y%m%dT%H%M%S')}"
    out = do_run(cfg, root, run_id=new_id)
    evaluate_run(out, root)
    if not (src / "scores.csv").exists():
        evaluate_run(src, root, log_mlflow=False)
    report = compare_runs(src, out)
    (out / "reproduce_report.json").write_text(json.dumps(report, indent=2))
    _echo(report)


@venues_app.command("verify")
def venues_verify(venue: str | None = None, repo_root: ROOT = None) -> None:
    """Offline schema/verification-status check of publication/venues.yaml (does not browse)."""
    from research_lab.publication.registry import load_venues, verify_venue

    vs = load_venues(_root(repo_root) / "publication" / "venues.yaml")
    _echo([verify_venue(v) for v in vs if venue in (None, v["venue_id"])])


@venues_app.command("shortlist")
def venues_shortlist(paper: Annotated[str, typer.Option("--paper")], repo_root: ROOT = None) -> None:
    from research_lab.publication.registry import load_venues, shortlist

    _echo(shortlist(load_venues(_root(repo_root) / "publication" / "venues.yaml"), paper))


@paper_app.command("audit")
def paper_audit(paper: Annotated[str, typer.Option("--paper")], repo_root: ROOT = None) -> None:
    """List runs eligible as evidence. Only runs under results/verified/ may back manuscript claims."""
    root = _root(repo_root)
    verified = sorted(p.name for p in (root / "results" / "verified").glob("*") if p.is_dir())
    _echo(
        {
            "paper": paper,
            "verified_runs": verified,
            "status": "no verified evidence yet" if not verified else "ok",
            "note": "pilot runs are pipeline validation only and must not be cited as findings",
        }
    )
