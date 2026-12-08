"""Decompose TVBench moving_direction answers by how the chosen direction relates to the gold direction.

Each option text ("up and to the left", "down", ...) maps to a sign vector (vertical, horizontal) in {-1,0,1}^2.
A prediction is classified against the original-video gold answer as:
  correct   same vector
  opposite  both components negated (the motion read backwards)
  vflip     only the vertical component negated
  hflip     only the horizontal component negated
  other     any other mismatch
  invalid   unparsed answer
Under `reverse`, "opposite" is the answer that is correct for the perturbed clip, so it measures how often
the model followed the pixels rather than the original label.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

TASK = "moving_direction"
CLASSES = ("correct", "opposite", "vflip", "hflip", "other", "invalid")
_QID = re.compile(rf"^tvb-{TASK}-(\d{{4}})-")


def direction_vector(text: str) -> tuple[int, int]:
    t = text.lower()
    has = lambda w: re.search(rf"\b{w}(ward|wards)?\b", t) is not None  # noqa: E731
    return (has("up") - has("down"), has("right") - has("left"))


def classify(pred_text: str | None, gold_text: str) -> str:
    if pred_text is None:
        return "invalid"
    p, g = direction_vector(pred_text), direction_vector(gold_text)
    if p == g:
        return "correct"
    if p == (-g[0], -g[1]):
        return "opposite"
    if p == (-g[0], g[1]):
        return "vflip"
    if p == (g[0], -g[1]):
        return "hflip"
    return "other"


def load_annotations(hf_repo: str, revision: str) -> list[dict]:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(hf_repo, f"json/{TASK}.json", repo_type="dataset", revision=revision)
    return json.loads(Path(path).read_text())


def decompose_run(scores_csv: Path, rows: list[dict]) -> Counter:
    counts: Counter = Counter()
    with open(scores_csv) as f:
        for r in csv.DictReader(f):
            m = _QID.match(r["question_id"])
            if not m:
                continue
            ann = rows[int(m.group(1))]
            opts = [str(c) for c in ann["candidates"]]
            letter = r["pred"]
            pred = opts[ord(letter) - 65] if letter and len(letter) == 1 and 0 <= ord(letter) - 65 < len(opts) else None
            counts[classify(pred, str(ann["answer"]))] += 1
    return counts


def decompose_sweep(runs: dict[str, Path], rows: list[dict], out_csv: Path) -> list[dict]:
    """`runs` maps a run label (run_id) to its scores.csv; writes one row per run with class fractions."""
    table = []
    for run_id, scores in sorted(runs.items()):
        c = decompose_run(scores, rows)
        n = sum(c.values())
        table.append({"run_id": run_id, "n": n} | {k: c[k] / n if n else None for k in CLASSES})
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run_id", "n", *CLASSES])
        w.writeheader()
        w.writerows(table)
    return table
