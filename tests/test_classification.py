"""Unit tests for preprocessing, entity extraction, and ML lead classification."""

from __future__ import annotations

import pytest

from src.classification import LeadClassifier
from src.extraction import extract_lead_entities
from src.preprocessing import preprocess_inquiry


def test_validation_rejects_short_or_empty_input() -> None:
    empty = preprocess_inquiry("   ")
    assert not empty.is_valid
    assert empty.validation_error is not None

    short = preprocess_inquiry("hi")
    assert not short.is_valid


@pytest.mark.parametrize(
    ("text", "expected_category"),
    [
        (
            "Need an autonomous AI agent to parse insurance claims PDFs and sync with HubSpot.",
            "AI & Autonomous Agents",
        ),
        (
            "Looking to build a custom React and FastAPI SaaS portal with Stripe billing.",
            "Full-Stack Software",
        ),
        (
            "Require AWS EKS Kubernetes autoscaling, Terraform IaC, and GitHub Actions CI/CD.",
            "Cloud & DevOps",
        ),
        (
            "Need a technical SEO audit, Core Web Vitals fixes, and JSON-LD schema markup.",
            "Growth & Technical SEO",
        ),
    ],
)
def test_classifier_routes_core_service_pillars(text: str, expected_category: str) -> None:
    prep = preprocess_inquiry(text)
    ext = extract_lead_entities(prep)
    clf = LeadClassifier().load_or_train()
    res = clf.predict(prep.cleaned_text, extracted=ext)
    assert res.primary_category == expected_category
    assert 0.0 <= res.confidence <= 1.0


def test_inr_and_usd_budget_and_timeline_extraction() -> None:
    prep_inr = preprocess_inquiry(
        "We need a healthcare clinic portal with automated WhatsApp reminders. Budget INR 10 Lakhs, launch in 45 days."
    )
    ext_inr = extract_lead_entities(prep_inr)
    assert ext_inr.industry == "Healthcare"
    assert ext_inr.budget_usd_est is not None and ext_inr.budget_usd_est > 10_000
    assert ext_inr.timeline_days == 45
    assert ext_inr.urgency_level == "Short-Term"

    prep_usd = preprocess_inquiry(
        "Need AWS cloud migration within 2 weeks. Budget $25,000."
    )
    ext_usd = extract_lead_entities(prep_usd)
    assert ext_usd.budget_usd_est == 25_000.0
    assert ext_usd.budget_tier == "Enterprise"
    assert ext_usd.timeline_days == 14
    assert ext_usd.urgency_level == "Immediate"
