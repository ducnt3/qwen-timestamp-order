"""Qwen3-VL / Qwen3.5 adapter (transformers 5.23). Both use Qwen3VLProcessor with identical video settings.

Controls two confounds explicitly instead of delegating to the processor:
1. Resolution: the stock video processor applies a *total* pixel budget across frames, so more frames
   silently means lower per-frame resolution. We resize every frame ourselves to a fixed per-frame
   size (multiple of patch*merge=32) and pass do_resize=False.
2. Timestamps: the processor renders `<t seconds>` from video_metadata.frames_indices / fps. We pass
   the plan's clock indices so the timestamp policy is set by config, not by implementation detail.
"""

from __future__ import annotations

import math
import time
import types

import numpy as np

from research_lab.config import DecodingConfig, ModelConfig
from research_lab.models.base import Generation, VideoInput

FACTOR = 32  # patch_size(16) * merge_size(2)


def per_frame_size(h: int, w: int, min_pixels: int, max_pixels: int) -> tuple[int, int]:
    hb, wb = max(FACTOR, round(h / FACTOR) * FACTOR), max(FACTOR, round(w / FACTOR) * FACTOR)
    if hb * wb > max_pixels:
        beta = math.sqrt(h * w / max_pixels)
        hb = max(FACTOR, math.floor(h / beta / FACTOR) * FACTOR)
        wb = max(FACTOR, math.floor(w / beta / FACTOR) * FACTOR)
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        hb, wb = math.ceil(h * beta / FACTOR) * FACTOR, math.ceil(w * beta / FACTOR) * FACTOR
    return hb, wb


def resize_frames(frames: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    from PIL import Image

    h, w = size
    return np.stack([np.asarray(Image.fromarray(f).resize((w, h), Image.BICUBIC)) for f in frames])


def _replace_video_token_without_timestamps(processor, video_inputs: dict, video_idx: int, **kwargs) -> str:
    """Same layout as Qwen3VLProcessor.replace_video_token (transformers 5.23) minus `<t seconds>` text."""
    merge_length = processor.video_processor.merge_size**2
    num_frames = video_inputs["video_grid_thw"][video_idx][0]
    frame_seqlen = video_inputs["video_grid_thw"][video_idx][1:].prod() // merge_length
    one = processor.vision_start_token + processor.video_token * frame_seqlen + processor.vision_end_token
    return one * int(num_frames)


class Qwen3VLModel:
    def __init__(self, cfg: ModelConfig):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, Qwen3VLForConditionalGeneration

        self.cfg = cfg
        self.model_id = cfg.hf_id
        self._torch = torch
        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}.get(cfg.dtype, "auto")
        self.processor = AutoProcessor.from_pretrained(cfg.hf_id, revision=cfg.revision)
        model_cls = Qwen3VLForConditionalGeneration if cfg.adapter == "qwen3_vl" else AutoModelForImageTextToText
        self.model = model_cls.from_pretrained(
            cfg.hf_id,
            revision=cfg.revision,
            dtype=dtype,
            attn_implementation=cfg.attn_implementation,
            device_map="cuda",
        ).eval()

    def generate(self, video: VideoInput, prompt: str, decoding: DecodingConfig) -> Generation:
        from transformers.video_utils import VideoMetadata

        torch = self._torch
        h, w = video.frames.shape[1:3]
        size = per_frame_size(h, w, self.cfg.min_pixels_per_frame, self.cfg.max_pixels_per_frame)
        frames = resize_frames(video.frames, size)
        meta = VideoMetadata(
            total_num_frames=video.total_frames,
            fps=video.fps,
            frames_indices=list(video.clock_indices),
            duration=video.total_frames / video.fps,
            height=size[0],
            width=size[1],
        )
        messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt}]}]
        template_kwargs = {} if self.cfg.enable_thinking is None else {"enable_thinking": self.cfg.enable_thinking}
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **template_kwargs)
        call = self.processor
        if not video.show_timestamps:
            # Instance-level override keeps the stock processor untouched for other calls.
            call.replace_video_token = types.MethodType(_replace_video_token_without_timestamps, call)
        try:
            inputs = call(
                text=[text],
                videos=[frames],
                video_metadata=[meta],
                do_sample_frames=False,
                do_resize=False,
                return_tensors="pt",
            ).to(self.model.device)
        finally:
            call.__dict__.pop("replace_video_token", None)
        gen_kwargs = {"max_new_tokens": decoding.max_new_tokens, "do_sample": decoding.do_sample}
        if decoding.do_sample:
            gen_kwargs["temperature"] = decoding.temperature
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(**inputs, **gen_kwargs)
        torch.cuda.synchronize()
        gen_s = time.perf_counter() - t0
        new = out[0, inputs["input_ids"].shape[1] :]
        grid = inputs["video_grid_thw"][0].tolist()
        n_ts_text = self.processor.decode(inputs["input_ids"][0]).count(" seconds>")
        return Generation(
            text=self.processor.decode(new, skip_special_tokens=True).strip(),
            input_tokens=int(inputs["input_ids"].shape[1]),
            output_tokens=int(new.shape[0]),
            video_tokens=int(grid[0] * grid[1] * grid[2] // 4),
            extra={"frame_hw": list(size), "video_grid_thw": grid, "generate_s": gen_s, "n_timestamp_tags": n_ts_text},
        )

    def device_info(self) -> dict:
        torch = self._torch
        return {
            "device": "cuda",
            "gpu_model": torch.cuda.get_device_name(0),
            "gpu_count": torch.cuda.device_count(),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
        }
