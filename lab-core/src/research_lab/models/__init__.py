from research_lab.config import ModelConfig
from research_lab.models.base import Generation, VideoInput, VideoQAModel

__all__ = ["Generation", "VideoInput", "VideoQAModel", "load_model"]


def load_model(cfg: ModelConfig) -> VideoQAModel:
    if cfg.adapter == "mock":
        from research_lab.models.mock import MockModel

        return MockModel()
    from research_lab.models.qwen3_vl import Qwen3VLModel

    return Qwen3VLModel(cfg)
