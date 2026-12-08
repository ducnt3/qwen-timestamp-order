"""Versioned prompt templates. Changing wording requires a new version id."""

from __future__ import annotations

from research_lab.datasets.base import Sample

# v1 mirrors the multi-choice post-prompt used by TempCompass/lmms-eval
# ("Please directly give the best option:"); see research/protocol.md for provenance status.
TEMPLATES = {"v1": "{question}\n{options}\nPlease directly give the best option:"}


def render(sample: Sample, version: str) -> str:
    opts = "\n".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(sample.options))
    return TEMPLATES[version].format(question=sample.question, options=opts)
