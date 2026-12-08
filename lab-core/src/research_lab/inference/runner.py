"""Resumable inference runner. Predictions are append-only JSONL keyed by question_id."""

from __future__ import annotations

import json
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path

from research_lab import paths
from research_lab.config import ResolvedConfig
from research_lab.datasets import read_manifest, select_samples
from research_lab.inference.prompts import render
from research_lab.models import VideoInput, VideoQAModel, load_model
from research_lab.sampling import plan_frames
from research_lab.sampling.video_io import decode_video, trim
from research_lab.tracking.gpu_monitor import GpuMonitor
from research_lab.tracking.provenance import environment, git_state


def make_run_id(cfg: ResolvedConfig) -> str:
    return f"{cfg.experiment.run_name}-{cfg.fingerprint()}"


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _done_ids(pred_path: Path) -> set[str]:
    if not pred_path.exists():
        return set()
    out = set()
    for line in pred_path.read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec.get("error") is None:
                out.add(rec["question_id"])
    return out


def build_run_manifest(cfg: ResolvedConfig, run_id: str, repo_root: Path, manifest_sha: str, n: int) -> dict:
    e, m, s = cfg.experiment, cfg.model, cfg.experiment.sampling
    git = git_state(repo_root)
    env = environment()
    return {
        "run_id": run_id,
        "paper": e.paper,
        "git_commit": git["git_commit"],
        "git_dirty": git["git_dirty"],
        "lab_core_commit": git["lab_core_commit"],
        "lab_core_dirty": git["lab_core_dirty"],
        "container_image": env["container_image"],
        "container_digest": env["container_digest"],
        "dataset_name": cfg.dataset.name,
        "dataset_revision": cfg.dataset.revision,
        "dataset_manifest_checksum": manifest_sha,
        "model_id": m.hf_id or m.name,
        "model_revision": m.revision,
        "quantization": m.quantization,
        "dtype": m.dtype,
        "frame_budget": s.frame_budget,
        "sampling": f"{s.strategy}_{'chronological' if s.perturbation == 'none' else s.perturbation}",
        "perturbation": s.perturbation,
        "timestamp_mode": s.timestamp_mode,
        "seed": e.seed,
        "prompt_template_version": e.prompt_template_version,
        "decoding": e.decoding.model_dump(),
        "selection": e.selection.model_dump(),
        "sample_count": n,
        "config_fingerprint": cfg.fingerprint(),
        "environment": env,
        "status": "planned",
        "created_at": _now(),
    }


def run(
    cfg: ResolvedConfig,
    repo_root: Path,
    run_id: str | None = None,
    dry_run: bool = False,
    model: VideoQAModel | None = None,
) -> Path:
    """Run or resume one experiment. Pass a preloaded `model` to reuse weights across a sweep."""
    run_id = run_id or make_run_id(cfg)
    out = paths.run_dir(cfg, repo_root, run_id)
    samples, manifest_sha = read_manifest(paths.manifest_path(cfg, repo_root))
    sel = cfg.experiment.selection
    chosen = select_samples(samples, sel.split, sel.max_samples, sel.stratify_by, sel.seed)
    out.mkdir(parents=True, exist_ok=True)
    man_path = out / "manifest.json"
    manifest = (
        json.loads(man_path.read_text())
        if man_path.exists()
        else build_run_manifest(cfg, run_id, repo_root, manifest_sha, len(chosen))
    )
    if manifest["dataset_manifest_checksum"] != manifest_sha:
        raise RuntimeError("dataset manifest changed since this run started; use a new run id")
    (out / "config.resolved.json").write_text(json.dumps(cfg.model_dump(mode="json"), indent=2))
    (out / "selection.json").write_text(json.dumps([s.question_id for s in chosen], indent=1))
    if dry_run:
        man_path.write_text(json.dumps(manifest, indent=2))
        return out

    pred_path = out / "predictions.jsonl"
    done = _done_ids(pred_path)
    todo = [s for s in chosen if s.question_id not in done]
    manifest.update(status="running", started_at=manifest.get("started_at") or _now())
    man_path.write_text(json.dumps(manifest, indent=2))

    if not todo:
        manifest.update(status="completed", n_completed=len(done))
        man_path.write_text(json.dumps(manifest, indent=2))
        return out
    model = model or load_model(cfg.model)
    vdir = paths.video_dir(cfg, repo_root)
    gpu_s, cache = 0.0, {}
    _reset_peak_vram()
    wall0 = time.perf_counter()
    with GpuMonitor() as mon, pred_path.open("a") as fh:
        for i, s in enumerate(todo):
            rec = {"question_id": s.question_id, "video_id": s.video_id, "error": None}
            try:
                t0 = time.perf_counter()
                ckey = (s.video_id, s.extra.get("clip_start_s"), s.extra.get("clip_end_s"))
                if ckey not in cache:
                    cache.clear()
                    cache[ckey] = trim(decode_video(vdir / s.video_uri), ckey[1], ckey[2])
                vid = cache[ckey]
                plan = plan_frames(vid.total_frames, cfg.experiment.sampling, key=s.question_id)
                vin = VideoInput(
                    vid.frames[plan.content_indices],
                    plan.clock_indices,
                    vid.fps,
                    vid.total_frames,
                    show_timestamps=plan.timestamp_mode != "none",
                )
                t1 = time.perf_counter()
                gen = model.generate(vin, render(s, cfg.experiment.prompt_template_version), cfg.experiment.decoding)
                t2 = time.perf_counter()
                gpu_s += gen.extra.get("generate_s", 0.0)
                rec.update(
                    response=gen.text,
                    latency_s=t2 - t1,
                    decode_s=t1 - t0,
                    fps=vid.fps,
                    total_frames=vid.total_frames,
                    content_indices=plan.content_indices,
                    clock_indices=plan.clock_indices,
                    timestamps_s=[round(c / vid.fps, 3) for c in plan.clock_indices],
                    n_unique_frames=plan.n_unique,
                    input_tokens=gen.input_tokens,
                    output_tokens=gen.output_tokens,
                    video_tokens=gen.video_tokens,
                    model_extra=gen.extra,
                )
            except Exception as exc:  # recorded, run continues; errors are retried on resume
                rec.update(error=f"{type(exc).__name__}: {exc}", response=None, latency_s=None)
                with (out / "errors.log").open("a") as el:
                    el.write(f"[{_now()}] {s.question_id}\n{traceback.format_exc()}\n")
            fh.write(json.dumps(rec) + "\n")
            if (i + 1) % cfg.experiment.flush_every == 0:
                fh.flush()

    res_path = out / "resources.json"
    prev = json.loads(res_path.read_text()) if res_path.exists() else {}
    resources = {
        "device": model.device_info(),
        # Accumulated across resumed sessions so per-question cost stays correct.
        "peak_vram_bytes": max(_peak_vram() or 0, prev.get("peak_vram_bytes") or 0) or None,
        "gpu_seconds_this_session": gpu_s + (prev.get("gpu_seconds_this_session") or 0.0),
        "wall_seconds": time.perf_counter() - wall0 + (prev.get("wall_seconds") or 0.0),
        "n_attempted_this_session": len(todo) + (prev.get("n_attempted_this_session") or 0),
        **mon.summary(),
    }
    res_path.write_text(json.dumps(resources, indent=2))
    n_ok = len(_done_ids(pred_path))
    manifest.update(
        status="completed" if n_ok == len(chosen) else "incomplete",
        finished_at=_now(),
        gpu_model=resources["device"].get("gpu_model"),
        gpu_count=resources["device"].get("gpu_count"),
        n_completed=n_ok,
    )
    man_path.write_text(json.dumps(manifest, indent=2))
    return out


def _reset_peak_vram() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass


def _peak_vram() -> int | None:
    try:
        import torch

        return int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None
    except ImportError:
        return None
