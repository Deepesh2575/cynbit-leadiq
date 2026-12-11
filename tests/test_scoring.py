"""Unit tests for explainable lead scoring and team routing."""

from __future__ import annotations

from src.classification import LeadClassifier
from src.extraction import extract_lead_entities
from src.lead_scoring import ScoringWeights, score_lead
from src.preprocessing import preprocess_inquiry


def test_high_priority_healthcare_ai_lead() -> None:
    inquiry = (
        "We are a healthcare startup looking to develop an AI-powered appointment "
        "booking platform. We need a web application, automated WhatsApp responses, "
        "and cloud deployment. Budget $25,000 and initial version within 30 days."
    )
    prep = preprocess_inquiry(inquiry)
    ext = extract_lead_entities(prep)
    clf = LeadClassifier().load_or_train()
    cls_res = clf.predict(prep.cleaned_text, extracted=ext)
    scr = score_lead(cls_res, ext, prep.word_count)

    assert scr.priority_tier == "High"
    assert scr.total_score >= 75.0
    assert scr.budget_score == 100.0
    assert scr.timeline_score >= 85.0
    assert "AI" in scr.assigned_team or "Full-Stack" in scr.assigned_team


def test_spam_inquiry_capped_in_low_priority() -> None:
    inquiry = (
        "We offer cheap guest posting and 5000 DA50+ backlinks for $99! "
        "Reply now to boost your website ranking guaranteed."
    )
    prep = preprocess_inquiry(inquiry)
    ext = extract_lead_entities(prep)
    clf = LeadClassifier().load_or_train()
    cls_res = clf.predict(prep.cleaned_text, extracted=ext)
    scr = score_lead(cls_res, ext, prep.word_count)

    assert cls_res.primary_category == "General / Out-of-Scope"
    assert scr.priority_tier == "Low"
    assert scr.total_score <= 30.0


def test_custom_weights_are_normalized() -> None:
    weights = ScoringWeights(budget=6.0, timeline=2.0, clarity=1.0, service_fit=1.0).normalized()
    total = weights.budget + weights.timeline + weights.clarity + weights.service_fit
    assert abs(total - 1.0) < 1e-6
