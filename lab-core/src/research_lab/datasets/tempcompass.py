"""TempCompass multi-choice adapter (annotations from the lmms-lab HF mirror, pinned revision).

Videos are downloaded to a local cache on the execution host and never committed.
"""

from __future__ import annotations

import hashlib
import re
import zipfile
from pathlib import Path

import pandas as pd

from research_lab.config import DatasetConfig
from research_lab.datasets.base import Sample, assign_split, connected_groups, sha256_file

_OPTION = re.compile(r"^([A-Z])\.\s*(.*\S)\s*$")
_SOURCE_ID = re.compile(r"^\d{6,}$")
PARQUET = {"multi-choice": "multi-choice/test-00000-of-00001.parquet"}
VIDEO_ZIP = "tempcompass_videos.zip"


def parse_mc_question(raw: str) -> tuple[str, list[str]]:
    stem, options = [], []
    for line in raw.strip().splitlines():
        m = _OPTION.match(line.strip())
        if m:
            if m.group(1) != chr(ord("A") + len(options)):
                raise ValueError(f"non-sequential option letters in: {raw!r}")
            options.append(m.group(2))
        elif options:
            raise ValueError(f"text after options in: {raw!r}")
        else:
            stem.append(line.strip())
    if len(options) < 2:
        raise ValueError(f"fewer than 2 options in: {raw!r}")
    return " ".join(stem).strip(), options


def parse_mc_answer(raw: str, options: list[str]) -> tuple[str, str]:
    m = _OPTION.match(raw.strip())
    if not m:
        raise ValueError(f"unparseable answer {raw!r}")
    letter, text = m.group(1), m.group(2)
    idx = ord(letter) - ord("A")
    if idx >= len(options) or options[idx].strip().lower() != text.strip().lower():
        raise ValueError(f"answer {raw!r} inconsistent with options {options}")
    return letter, text


def source_components(video_id: str) -> list[str]:
    """'1024867412_1034049020_0' -> ['1024867412','1034049020']; '123_reverse' -> ['123']."""
    comps = [p for p in video_id.split("_") if _SOURCE_ID.match(p)]
    return comps or [video_id]


class TempCompassAdapter:
    def __init__(self, cfg: DatasetConfig, video_dir: Path, download: bool = True):
        self.cfg = cfg
        self.video_dir = video_dir
        self.download = download

    def _fetch(self, filename: str) -> Path:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(self.cfg.hf_repo, filename, repo_type="dataset", revision=self.cfg.revision))

    def ensure_videos(self) -> None:
        if any(self.video_dir.rglob("*.mp4")):
            return
        if not self.download:
            raise FileNotFoundError(f"no videos under {self.video_dir}; run prepare with download")
        zpath = self._fetch(VIDEO_ZIP)
        self.video_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath) as zf:
            for m in zf.infolist():
                if m.filename.endswith(".mp4"):
                    (self.video_dir / Path(m.filename).name).write_bytes(zf.read(m))

    def build_manifest(self, with_videos: bool = True) -> list[Sample]:
        df = pd.read_parquet(self._fetch(PARQUET[self.cfg.task_format]))
        vids = sorted(df.video_id.unique())
        groups = connected_groups(vids, {v: source_components(v) for v in vids})
        index = {p.stem: p for p in self.video_dir.rglob("*.mp4")} if with_videos else {}
        meta: dict[str, tuple[float | None, str | None]] = {}
        samples, seen = [], set()
        for row in df.itertuples(index=False):
            stem, options = parse_mc_question(row.question)
            letter, text = parse_mc_answer(row.answer, options)
            qhash = hashlib.sha1(row.question.encode()).hexdigest()[:10]
            qid = f"tc-mc-{row.video_id}-{qhash}"
            if qid in seen:
                raise ValueError(f"duplicate question id {qid}")
            seen.add(qid)
            vpath = index.get(row.video_id)
            if vpath is not None and row.video_id not in meta:
                meta[row.video_id] = (probe_duration(vpath), sha256_file(vpath))
            dur, sha = meta.get(row.video_id, (None, None))
            g = groups[row.video_id]
            samples.append(
                Sample(
                    question_id=qid,
                    video_id=row.video_id,
                    group_id=g,
                    source=f"hf://datasets/{self.cfg.hf_repo}@{self.cfg.revision}",
                    task_format=self.cfg.task_format,
                    dim=row.dim,
                    question=stem,
                    options=options,
                    answer_letter=letter,
                    answer_text=text,
                    video_uri=str(vpath.name) if vpath else f"{row.video_id}.mp4",
                    split=assign_split(g, self.cfg.dev_fraction, self.cfg.split_salt),
                    duration_s=dur,
                    video_sha256=sha,
                    license=self.cfg.license_note,
                    extra={"is_conflicting_variant": "_" in row.video_id},
                )
            )
        return samples


def probe_duration(path: Path) -> float | None:
    import av

    with av.open(str(path)) as c:
        s = c.streams.video[0]
        if s.duration is not None and s.time_base is not None:
            return float(s.duration * s.time_base)
        return float(c.duration / 1e6) if c.duration else None
