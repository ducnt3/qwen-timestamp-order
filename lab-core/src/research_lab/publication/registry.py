"""Venue registry: schema validation and verification-status reporting. No network, no submission."""

from __future__ import annotations

from pathlib import Path

import yaml

REQUIRED_FIELDS = [
    "venue_id",
    "name",
    "type",
    "publisher",
    "official_home_url",
    "submission_portal_url",
    "scope_notes",
    "paper_fit",
    "indexing_status",
    "indexing_sources",
    "submission_fee_usd",
    "apc_usd",
    "subscription_option",
    "other_author_charges",
    "review_first_decision_days",
    "review_acceptance_days",
    "acceptance_rate",
    "acceptance_rate_source",
    "review_model",
    "preprint_policy",
    "ai_policy",
    "dual_submission_policy",
    "deadline_or_rolling",
    "sources",
    "last_verified_at",
    "verification_status",
    "notes",
]
STATES = ["DISCOVERED", "VERIFIED", "SHORTLISTED"]


def load_venues(path: Path) -> list[dict]:
    return yaml.safe_load(path.read_text())["venues"]


def verify_venue(v: dict) -> dict:
    missing = [f for f in REQUIRED_FIELDS if f not in v]
    unknown = [f for f in REQUIRED_FIELDS if f in v and v[f] is None]
    issues = []
    if v.get("verification_status") == "VERIFIED" and (unknown or not v.get("last_verified_at")):
        issues.append("marked VERIFIED but has null fields or no last_verified_at")
    if v.get("acceptance_rate") is not None and not v.get("acceptance_rate_source"):
        issues.append("acceptance_rate without source")
    return {
        "venue_id": v.get("venue_id"),
        "status": v.get("verification_status"),
        "missing_fields": missing,
        "unverified_fields": unknown,
        "issues": issues,
    }


def shortlist(venues: list[dict], paper: str) -> list[dict]:
    """Candidates whose paper_fit mentions the paper. Ranking weights are a heuristic (spec §9)."""
    return [
        {"venue_id": v["venue_id"], "name": v["name"], "status": v["verification_status"]}
        for v in venues
        if paper in (v.get("paper_fit") or [])
    ]
