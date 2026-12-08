from pathlib import Path

import pytest

from research_lab.config import ModelConfig, load_config
from research_lab.publication.registry import load_venues, verify_venue

REPO = Path(__file__).resolve().parents[2]


def test_pilot_config_loads_and_pins_revisions():
    cfg = load_config(REPO / "configs/experiments/pilot_qwen3vl4b_8frames.yaml", REPO)
    assert cfg.model.revision and len(cfg.model.revision) == 40
    assert cfg.dataset.revision and cfg.experiment.selection.max_samples == 100


def test_smoke_and_pilot_have_distinct_fingerprints():
    a = load_config(REPO / "configs/experiments/pilot_qwen3vl4b_8frames.yaml", REPO)
    b = load_config(REPO / "configs/experiments/smoke_qwen3vl4b_8frames.yaml", REPO)
    assert a.fingerprint() != b.fingerprint()


def test_short_revision_rejected():
    with pytest.raises(ValueError):
        ModelConfig(name="x", adapter="qwen3_vl", hf_id="a/b", revision="main")


def test_venue_registry_has_no_fabricated_verified_entries():
    for v in load_venues(REPO / "publication/venues.yaml"):
        r = verify_venue(v)
        assert not r["missing_fields"], r
        assert not r["issues"], r


def test_fingerprint_ignores_tracking_settings():
    a = load_config(REPO / "configs/experiments/pilot_qwen3vl4b_8frames.yaml", REPO)
    exp = a.experiment.model_copy(update={"mlflow_tracking_uri": None, "output_root": "/elsewhere"})
    assert a.model_copy(update={"experiment": exp}).fingerprint() == a.fingerprint()


def test_fingerprint_is_stable_for_recorded_runs():
    # Golden value: the Phase 1 pilot run ID. Adding config fields must not change it.
    from pathlib import Path

    from research_lab.config import load_config

    root = Path(__file__).resolve().parents[2]
    cfg = load_config(root / "configs/experiments/pilot_qwen3vl4b_8frames.yaml", repo_root=root)
    assert cfg.fingerprint() == "eda3620ac0a2"
