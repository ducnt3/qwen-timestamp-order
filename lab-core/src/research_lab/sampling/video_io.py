"""Video decoding with PyAV. Decodes every frame once so frame counts are exact (not container metadata)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class DecodedVideo:
    frames: np.ndarray  # (T, H, W, 3) uint8 RGB
    fps: float

    @property
    def total_frames(self) -> int:
        return int(self.frames.shape[0])


def decode_video(path: Path) -> DecodedVideo:
    import av

    with av.open(str(path)) as c:
        stream = c.streams.video[0]
        fps = float(stream.average_rate) if stream.average_rate else 0.0
        frames = [f.to_ndarray(format="rgb24") for f in c.decode(stream)]
    if not frames:
        raise ValueError(f"no decodable frames in {path}")
    if fps <= 0:
        raise ValueError(f"unknown fps for {path}")
    return DecodedVideo(frames=np.stack(frames), fps=fps)


def trim(video: DecodedVideo, start_s: float | None, end_s: float | None) -> DecodedVideo:
    """Cut to [start_s, end_s]; the result is treated as the whole clip (timestamps restart at 0)."""
    if start_s is None and end_s is None:
        return video
    import math

    lo = max(0, math.floor((start_s or 0.0) * video.fps))
    hi = video.total_frames if end_s is None else min(video.total_frames, math.ceil(end_s * video.fps))
    if hi - lo < 2:
        raise ValueError(f"clip window [{start_s}, {end_s}] has < 2 frames")
    return DecodedVideo(frames=video.frames[lo:hi], fps=video.fps)
