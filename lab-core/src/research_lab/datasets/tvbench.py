"""TVBench adapter (HF FunAILab/TVBench, CC-BY-4.0, pinned revision) for external validation.

Options keep the published `candidates` order. Rows with `start`/`end` are trimmed to that window
after decoding. Videos are extracted per task into a git-ignored cache.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

from research_lab.config import DatasetConfig
from research_lab.datasets.base import Sample, assign_split, sha256_file
from research_lab.datasets.tempcompass import probe_duration


class TVBenchAdapter:
    def __init__(self, cfg: DatasetConfig, video_dir: Path, download: bool = True):
        if not cfg.tasks:
            raise ValueError("tvbench config needs `tasks`")
        self.cfg, self.video_dir, self.download = cfg, video_dir, download

    def _fetch(self, filename: str) -> Path:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(self.cfg.hf_repo, filename, repo_type="dataset", revision=self.cfg.revision))

    def _ensure_task_videos(self, task: str) -> Path:
        tdir = self.video_dir / task
        if any(tdir.rglob("*.mp4")):
            return tdir
        if not self.download:
            raise FileNotFoundError(tdir)
        with zipfile.ZipFile(self._fetch(f"video/{task}.zip")) as zf:
            tdir.mkdir(parents=True, exist_ok=True)
            for m in zf.infolist():
                if m.filename.endswith(".mp4") and not m.filename.startswith("__MACOSX"):
                    (tdir / Path(m.filename).name).write_bytes(zf.read(m))
        return tdir

    def build_manifest(self) -> list[Sample]:
        samples, meta = [], {}
        for task in self.cfg.tasks:
            rows = json.loads(self._fetch(f"json/{task}.json").read_text())
            tdir = self._ensure_task_videos(task)
            for i, r in enumerate(rows):
                opts = [str(c) for c in r["candidates"]]
                ans = str(r["answer"])
                if ans not in opts:
                    raise ValueError(f"{task}[{i}]: answer not in candidates")
                vid = f"{task}/{Path(r['video']).stem}"
                path = tdir / r["video"]
                if path.exists() and vid not in meta:
                    meta[vid] = (probe_duration(path), sha256_file(path))
                dur, sha = meta.get(vid, (None, None))
                key = r.get("question_id") or hashlib.sha1(json.dumps(r, sort_keys=True).encode()).hexdigest()[:10]
                extra = {"task": task}
                if "start" in r and "end" in r:
                    extra |= {"clip_start_s": float(r["start"]), "clip_end_s": float(r["end"])}
                samples.append(
                    Sample(
                        question_id=f"tvb-{task}-{i:04d}-{key}",
                        video_id=vid,
                        group_id=vid,
                        source=f"hf://datasets/{self.cfg.hf_repo}@{self.cfg.revision}",
                        task_format="multi-choice",
                        dim=task,
                        question=r["question"],
                        options=opts,
                        answer_letter=chr(65 + opts.index(ans)),
                        answer_text=ans,
                        video_uri=f"{task}/{r['video']}",
                        split=assign_split(vid, self.cfg.dev_fraction, self.cfg.split_salt),
                        duration_s=dur,
                        video_sha256=sha,
                        license=self.cfg.license_note,
                        extra=extra,
                    )
                )
        return samples
