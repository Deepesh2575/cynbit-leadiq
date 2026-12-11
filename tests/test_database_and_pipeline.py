"""Integration tests for LeadIQPipeline, SQLite LeadDatabase, and response generation."""

from __future__ import annotations

from pathlib import Path

from src.database import LeadDatabase
from src.pipeline import LeadIQPipeline


def test_end_to_end_pipeline_and_sqlite_review_cycle(tmp_path: Path) -> None:
    db = LeadDatabase(db_path=tmp_path / "test_leadiq.db")
    pipeline = LeadIQPipeline()

    analysis = pipeline.analyze(
        raw_inquiry=(
            "We are a fintech company needing an LLM KYC document extraction agent "
            "integrated with HubSpot and AWS. Budget $28,000, launch in 30 days."
        ),
        company_name="FinTest Corp",
        contact_name="Rohan",
        llm_provider="Template Only (Zero-API)",
    )

    assert analysis.classification.primary_category == "AI & Autonomous Agents"
    assert analysis.extracted.industry == "FinTech"
    assert analysis.scoring.priority_tier == "High"
    assert "FinTest Corp" in analysis.generated.project_brief
    assert len(analysis.generated.discovery_questions) >= 3

    lead_id = db.insert_lead("Email", "FinTest Corp", "Rohan", analysis)
    stored = db.get_lead(lead_id)
    assert stored is not None
    assert stored["company_name"] == "FinTest Corp"

    # Record a human override to verify Human Correction Rate tracking
    db.record_human_review(
        lead_id=lead_id,
        status="Approved",
        corrected_category="Full-Stack Software",
        corrected_priority="High",
        notes="Adjusted primary team ownership",
    )
    metrics = db.get_review_metrics()
    assert metrics["reviewed_count"] == 1
    assert metrics["corrected_count"] == 1
    assert metrics["correction_rate_pct"] == 100.0
