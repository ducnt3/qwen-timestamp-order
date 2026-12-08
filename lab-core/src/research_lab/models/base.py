"""Model adapter interface. Adapters receive already-selected frames plus explicit clock indices."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from research_lab.config import DecodingConfig


@dataclass(frozen=True)
class VideoInput:
    frames: np.ndarray  # (T, H, W, 3) uint8, in presentation order
    clock_indices: list[int]  # source frame indices used to render timestamps
    fps: float
    total_frames: int
    show_timestamps: bool = True


@dataclass(frozen=True)
class Generation:
    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    video_tokens: int | None = None
    extra: dict = field(default_factory=dict)


class VideoQAModel(Protocol):
    model_id: str

    def generate(self, video: VideoInput, prompt: str, decoding: DecodingConfig) -> Generation: ...

    def device_info(self) -> dict: ...
