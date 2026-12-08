"""Deterministic mock model for CI.

For the synthetic dataset it 'sees' the square: colour from pixels, direction from the x-centroid of
the first vs last presented frame. So reversing frame order flips its direction answer, which lets
tests exercise perturbation sensitivity without a GPU.
"""

from __future__ import annotations

import re

import numpy as np

from research_lab.config import DecodingConfig
from research_lab.models.base import Generation, VideoInput


class MockModel:
    model_id = "mock/oracle-v1"

    def _centroid_x(self, frame: np.ndarray) -> float:
        mask = frame.astype(int).sum(axis=2) < 600
        xs = np.nonzero(mask)[1]
        return float(xs.mean()) if xs.size else 0.0

    def generate(self, video: VideoInput, prompt: str, decoding: DecodingConfig) -> Generation:
        opts = dict(re.findall(r"^([A-Z])\. (.+)$", prompt, flags=re.M))
        letter = "A"
        if "direction" in prompt:
            l2r = self._centroid_x(video.frames[-1]) > self._centroid_x(video.frames[0])
            want = "left to right" if l2r else "right to left"
            letter = next((k for k, v in opts.items() if v == want), "A")
        elif "colour" in prompt:
            mean = video.frames.reshape(-1, 3)[video.frames.reshape(-1, 3).sum(1) < 600].mean(0)
            want = ["red", "green", "blue"][int(np.argmax(mean))]
            letter = next((k for k, v in opts.items() if v == want), "A")
        return Generation(text=f"{letter}.", input_tokens=len(prompt.split()), output_tokens=1)

    def device_info(self) -> dict:
        return {"device": "cpu", "gpu_model": None, "gpu_count": 0}
