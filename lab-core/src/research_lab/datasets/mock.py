"""Synthetic, license-free dataset for CI: a coloured square moving horizontally.

Each video gets one temporal question (direction) and one static question (colour), so the
temporal/static split and reverse-perturbation logic can be tested end to end without real data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from research_lab.config import DatasetConfig
from research_lab.datasets.base import Sample, assign_split, sha256_file

COLOURS = {"red": (220, 30, 30), "green": (30, 200, 30), "blue": (30, 30, 220)}
W, H, FPS, N_FRAMES = 96, 64, 8, 24


def write_mock_video(path: Path, colour: str, left_to_right: bool) -> None:
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as c:
        s = c.add_stream("mpeg4", rate=FPS)
        s.width, s.height, s.pix_fmt = W, H, "yuv420p"
        for i in range(N_FRAMES):
            frame = np.full((H, W, 3), 245, np.uint8)
            t = i / (N_FRAMES - 1)
            x = int((t if left_to_right else 1 - t) * (W - 16))
            frame[24:40, x : x + 16] = COLOURS[colour]
            for pkt in s.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)


class MockAdapter:
    def __init__(self, cfg: DatasetConfig, video_dir: Path):
        self.cfg = cfg
        self.video_dir = video_dir

    def build_manifest(self) -> list[Sample]:
        samples = []
        names = sorted(COLOURS)
        for i in range(self.cfg.mock_num_videos):
            colour, l2r = names[i % 3], bool(i % 2 == 0)
            vid = f"mock{i:03d}"
            path = self.video_dir / f"{vid}.mp4"
            if not path.exists():
                write_mock_video(path, colour, l2r)
            split = assign_split(vid, self.cfg.dev_fraction, self.cfg.split_salt)
            common = dict(
                video_id=vid,
                group_id=vid,
                source="synthetic",
                task_format="multi-choice",
                video_uri=path.name,
                split=split,
                duration_s=N_FRAMES / FPS,
                video_sha256=sha256_file(path),
                license="synthetic, CC0",
            )
            dir_opts = ["left to right", "right to left"]
            samples.append(
                Sample(
                    question_id=f"mock-{vid}-direction",
                    dim="direction",
                    question="In which direction is the square moving?",
                    options=dir_opts,
                    answer_letter="A" if l2r else "B",
                    answer_text=dir_opts[0 if l2r else 1],
                    extra={"reverse_answer_letter": "B" if l2r else "A"},
                    **common,
                )
            )
            samples.append(
                Sample(
                    question_id=f"mock-{vid}-colour",
                    dim="static_colour",
                    question="What colour is the square?",
                    options=names,
                    answer_letter=chr(65 + names.index(colour)),
                    answer_text=colour,
                    **common,
                )
            )
        return samples
