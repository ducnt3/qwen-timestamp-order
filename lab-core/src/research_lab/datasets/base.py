"""Dataset sample record, manifest IO, video-grouped splits and deterministic selection."""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class Sample:
    question_id: str
    video_id: str
    group_id: str  # leakage unit: all videos sharing source footage share a group
    source: str
    task_format: str
    dim: str
    question: str  # stem without options
    options: list[str]  # option texts in benchmark order, letter = A + index
    answer_letter: str
    answer_text: str
    video_uri: str
    split: str = "unassigned"
    duration_s: float | None = None
    video_sha256: str | None = None
    license: str = ""
    extra: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, ensure_ascii=False)


class DatasetAdapter(Protocol):
    def build_manifest(self) -> list[Sample]: ...


def write_manifest(samples: list[Sample], path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [s.to_json() for s in sorted(samples, key=lambda s: s.question_id)]
    payload = ("\n".join(lines) + "\n").encode()
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def read_manifest(path: Path) -> tuple[list[Sample], str]:
    payload = path.read_bytes()
    samples = [Sample(**json.loads(line)) for line in payload.decode().splitlines() if line.strip()]
    return samples, hashlib.sha256(payload).hexdigest()


def assign_split(group_id: str, dev_fraction: float, salt: str) -> str:
    h = int(hashlib.sha256(f"{salt}:{group_id}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "dev" if h < dev_fraction else "test"


def select_samples(
    samples: list[Sample], split: str, max_samples: int | None, stratify_by: str | None, seed: int
) -> list[Sample]:
    """Deterministic, stratified (round-robin across strata) selection, sorted by question_id."""
    pool = sorted((s for s in samples if split == "all" or s.split == split), key=lambda s: s.question_id)
    if max_samples is None or max_samples >= len(pool):
        return pool
    rng = random.Random(seed)
    if not stratify_by:
        return sorted(rng.sample(pool, max_samples), key=lambda s: s.question_id)
    strata: dict[str, list[Sample]] = defaultdict(list)
    for s in pool:
        strata[str(getattr(s, stratify_by))].append(s)
    for k in sorted(strata):
        rng.shuffle(strata[k])
    picked: list[Sample] = []
    keys = sorted(strata)
    while len(picked) < max_samples:
        for k in keys:
            if strata[k] and len(picked) < max_samples:
                picked.append(strata[k].pop())
    return sorted(picked, key=lambda s: s.question_id)


def connected_groups(video_ids: list[str], components: dict[str, list[str]]) -> dict[str, str]:
    """Union-find over shared source components -> stable group id (min component)."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for vid in video_ids:
        comps = components[vid]
        for c in comps[1:]:
            ra, rb = find(comps[0]), find(c)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    return {vid: find(components[vid][0]) for vid in video_ids}


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()
