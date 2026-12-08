"""Deterministic frame selection and temporal perturbations.

`content_indices` is the order in which decoded frames are fed to the model.
`clock_indices` are the source frame indices reported to the model as timestamps
(Qwen3-VL renders `<t seconds>` from `frames_indices / fps`, averaged per 2-frame temporal patch).
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from research_lab.config import SamplingConfig


@dataclass(frozen=True)
class FramePlan:
    content_indices: list[int]
    clock_indices: list[int]
    n_unique: int
    total_frames: int
    perturbation: str
    timestamp_mode: str


def uniform_indices(total_frames: int, budget: int) -> list[int]:
    """Segment-centre uniform sampling; duplicates appear only when total_frames < budget."""
    if total_frames <= 0:
        raise ValueError("video has no frames")
    return [min(total_frames - 1, int((i + 0.5) * total_frames / budget)) for i in range(budget)]


TEMPORAL_PATCH = 2  # Qwen3-VL merges this many consecutive frames into one temporal patch


def permutation(n: int, kind: str, seed: int, key: str) -> list[int]:
    if kind.endswith("_blocks"):
        # Permute whole temporal patches, keeping frame order inside each patch, so every patch still holds
        # two adjacent source frames and its (averaged) source timestamp is exact.
        if n % TEMPORAL_PATCH:
            raise ValueError(f"block perturbation needs a multiple of {TEMPORAL_PATCH} frames")
        blocks = permutation(n // TEMPORAL_PATCH, kind.removesuffix("_blocks"), seed, key)
        return [b * TEMPORAL_PATCH + j for b in blocks for j in range(TEMPORAL_PATCH)]
    if kind == "none":
        return list(range(n))
    if kind == "reverse":
        return list(range(n - 1, -1, -1))
    if kind == "shuffle":
        # Per-sample deterministic shuffle; rejects identity so the condition is always a perturbation.
        rng = random.Random(f"{seed}:{key}")
        order = list(range(n))
        for _ in range(100):
            rng.shuffle(order)
            if n < 2 or order != list(range(n)):
                return order
        raise RuntimeError("could not draw non-identity permutation")
    raise ValueError(f"unknown perturbation {kind}")


def plan_frames(total_frames: int, cfg: SamplingConfig, key: str) -> FramePlan:
    if cfg.strategy != "uniform":
        raise NotImplementedError(cfg.strategy)
    base = uniform_indices(total_frames, cfg.frame_budget)
    perm = permutation(len(base), cfg.perturbation, cfg.seed, key)
    content = [base[p] for p in perm]
    if cfg.timestamp_mode == "source":
        clock = content
    elif cfg.timestamp_mode == "reversed":
        clock = base[::-1]
    else:
        clock = base
    return FramePlan(
        content_indices=content,
        clock_indices=list(clock),
        n_unique=len(set(base)),
        total_frames=total_frames,
        perturbation=cfg.perturbation,
        timestamp_mode=cfg.timestamp_mode,
    )
