"""Real-model check; runs only on a CUDA host with weights (pytest -m gpu)."""

from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]


@pytest.mark.gpu
def test_qwen3_vl_4b_generates_and_reports_tokens():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    from research_lab.config import DecodingConfig, load_config
    from research_lab.models import VideoInput, load_model

    cfg = load_config(REPO / "configs/experiments/smoke_qwen3vl4b_8frames.yaml", REPO)
    model = load_model(cfg.model)
    frames = np.zeros((8, 240, 320, 3), np.uint8)
    frames[:, 100:140, :, 0] = 255
    gen = model.generate(
        VideoInput(frames, list(range(0, 80, 10)), 10.0, 80),
        "What colour is the bar?\nA. red\nB. green\nPlease directly give the best option:",
        DecodingConfig(),
    )
    assert gen.text and gen.video_tokens and gen.video_tokens > 0
    assert gen.extra["frame_hw"][0] % 32 == 0 and gen.extra["frame_hw"][1] % 32 == 0
    assert gen.extra["n_timestamp_tags"] == 4  # 8 frames / temporal_patch_size 2
    no_ts = model.generate(
        VideoInput(frames, list(range(0, 80, 10)), 10.0, 80, show_timestamps=False),
        "What colour is the bar?\nA. red\nB. green\nPlease directly give the best option:",
        DecodingConfig(),
    )
    assert no_ts.extra["n_timestamp_tags"] == 0 and no_ts.video_tokens == gen.video_tokens
