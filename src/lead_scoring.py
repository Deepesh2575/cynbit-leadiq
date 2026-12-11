"""Explainable weighted lead scoring and team routing engine for Cynbit LeadIQ."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.classification import ClassificationResult
from src.extraction import ExtractedLead

TEAM_ROUTING: dict[str, str] = {
    "AI & Autonomous Agents": "AI & Automation Solutions Team",
    "Full-Stack Software": "Full-Stack Engineering Team",
    "Cloud & DevOps": "Cloud & Infrastructure Team",
    "Growth & Technical SEO": "Digital Growth & Technical SEO Team",
    "General / Out-of-Scope": "Operations / Triage Desk",
}


@dataclass(frozen=True)
class ScoringWeights:
    """Configurable weights for transparent lead prioritization.

    Default assumptions (0.30, 0.25, 0.25, 0.20) are configurable and intended
    to be calibrated against historical Cynbit conversion outcomes in production.
    """

    budget: float = 0.30
    timeline: float = 0.25
    clarity: float = 0.25
    service_fit: float = 0.20

    def normalized(self) -> "ScoringWeights":
        total = self.budget + self.timeline + self.clarity + self.service_fit
        if total <= 0:
            return ScoringWeights()
        return ScoringWeights(
            budget=self.budget / total,
            timeline=self.timeline / total,
            clarity=self.clarity / total,
            service_fit=self.service_fit / total,
        )


@dataclass
class ScoringResult:
    """Detailed scoring breakdown, priority tier, and routing recommendation."""

    total_score: float
    budget_score: float
    timeline_score: float
    clarity_score: float
    service_fit_score: float
    priority_tier: str
    estimated_complexity: str
    assigned_team: str
    recommended_next_action: str
    needs_human_review: bool
    review_reason: str | None
    score_reasons: dict[str, str] = field(default_factory=dict)


def _score_budget(extracted: ExtractedLead) -> tuple[float, str]:
    usd = extracted.budget_usd_est
    if usd is None:
        return 35.0, "No explicit budget stated (neutral baseline 35/100; confirm in discovery)."
    if usd >= 25_000:
        return 100.0, f"Enterprise budget signal ({extracted.budget_raw}, ~${usd:,.0f})."
    if usd >= 12_000:
        return 85.0, f"Strong mid-market budget ({extracted.budget_raw}, ~${usd:,.0f})."
    if usd >= 5_000:
        return 65.0, f"SMB/startup budget ({extracted.budget_raw}, ~${usd:,.0f})."
    return 25.0, f"Micro/constrained budget ({extracted.budget_raw}, ~${usd:,.0f})."


def _score_timeline(extracted: ExtractedLead) -> tuple[float, str]:
    days = extracted.timeline_days
    urgency = extracted.urgency_level
    if days is None:
        if urgency == "Flexible":
            return 35.0, "Flexible / exploratory timeline with no urgency."
        return 45.0, "No explicit deadline provided."
    if days <= 21:
        return 98.0, f"Immediate urgency ({extracted.timeline_raw})."
    if days <= 45:
        return 90.0, f"Short-term delivery target ({extracted.timeline_raw})."
    if days <= 90:
        return 70.0, f"Planned quarterly rollout ({extracted.timeline_raw})."
    return 45.0, f"Long-horizon timeline ({extracted.timeline_raw})."


def _score_clarity(extracted: ExtractedLead, word_count: int) -> tuple[float, str]:
    signals = extracted.clarity_signals
    base = 40.0 if word_count >= 18 else 20.0
    tech_bonus = min(len(extracted.tech_stack_mentions) * 10.0, 25.0)
    signal_bonus = min(len(signals) * 15.0, 45.0)
    commercial_context = 10.0 if (extracted.budget_usd_est is not None and extracted.timeline_days is not None) else 0.0
    score = min(100.0, round(base + tech_bonus + signal_bonus + commercial_context, 1))
    summary = ", ".join(signals) if signals else "Brief inquiry; technical scope needs discovery."
    return score, f"{summary} ({word_count} words, {len(extracted.tech_stack_mentions)} tech mentions)."


def _score_service_fit(classification: ClassificationResult, extracted: ExtractedLead) -> tuple[float, str]:
    primary = classification.primary_category
    if primary == "General / Out-of-Scope" or extracted.spam_flags:
        return 10.0, "Classified as non-sales / out-of-scope for Cynbit core engineering services."

    conf = classification.confidence
    multi_service_bonus = min((len(classification.all_required_services) - 1) * 10.0, 20.0)
    # High confidence alignment with Cynbit's core AI / Full-Stack / Cloud / SEO pillars
    base = 60.0 + (conf * 30.0) + multi_service_bonus
    score = min(100.0, round(base, 1))
    services_str = ", ".join(classification.all_required_services)
    return score, f"Strong alignment with Cynbit pillars ({services_str}; confidence {conf:.0%})."


def _estimate_complexity(classification: ClassificationResult, extracted: ExtractedLead) -> str:
    if classification.primary_category == "General / Out-of-Scope":
        return "N/A (Non-Project)"
    complexity_points = len(classification.all_required_services)
    if any("Security/compliance" in s for s in extracted.clarity_signals):
        complexity_points += 1
    if len(extracted.tech_stack_mentions) >= 3:
        complexity_points += 1
    if complexity_points >= 4:
        return "High (Multi-Service / Regulated)"
    if complexity_points >= 2:
        return "Medium (Integrated Build)"
    return "Low-Medium (Focused Scope)"


def score_lead(
    classification: ClassificationResult,
    extracted: ExtractedLead,
    word_count: int,
    weights: ScoringWeights | None = None,
) -> ScoringResult:
    """Compute transparent weighted score, priority tier, routing, and review flags."""
    w = (weights or ScoringWeights()).normalized()

    b_score, b_reason = _score_budget(extracted)
    t_score, t_reason = _score_timeline(extracted)
    r_score, r_reason = _score_clarity(extracted, word_count)
    s_score, s_reason = _score_service_fit(classification, extracted)

    raw_total = (
        w.budget * b_score
        + w.timeline * t_score
        + w.clarity * r_score
        + w.service_fit * s_score
    )

    # Guardrail: non-sales / spam inquiries are capped in Low tier regardless of budget keywords.
    if classification.primary_category == "General / Out-of-Scope" or extracted.spam_flags:
        total = min(round(raw_total, 1), 28.0)
        priority = "Low"
    else:
        total = round(raw_total, 1)
        # Strong urgent multi-service inquiries with clear deliverables can qualify High at >=72
        # if budget simply wasn't disclosed yet; standard High band is 75-100.
        if total >= 75.0:
            priority = "High"
        elif total >= 45.0:
            priority = "Medium"
        else:
            priority = "Low"

    assigned_team = TEAM_ROUTING.get(classification.primary_category, "Operations / Triage Desk")
    complexity = _estimate_complexity(classification, extracted)

    # Determine whether human verification is required
    review_reasons: list[str] = []
    if classification.confidence < 0.55:
        review_reasons.append(f"Low classifier confidence ({classification.confidence:.0%})")
    if priority == "Medium" and extracted.budget_usd_est is None and classification.primary_category != "General / Out-of-Scope":
        review_reasons.append("Budget unspecified on active inquiry")
    if len(classification.all_required_services) >= 3:
        review_reasons.append("Cross-functional scope spans 3+ service lines")
    if 70.0 <= total < 75.0:
        review_reasons.append("Borderline score near High-priority threshold")

    needs_review = len(review_reasons) > 0
    review_reason = "; ".join(review_reasons) if review_reasons else None

    if classification.primary_category == "General / Out-of-Scope":
        next_action = "Triage as non-sales inquiry (route to HR/operations or archive if spam)."
    elif priority == "High":
        next_action = f"Schedule a discovery call within 24h and assign to {assigned_team}."
    elif priority == "Medium":
        next_action = f"Send qualification follow-up to confirm budget/scope before routing to {assigned_team}."
    else:
        next_action = "Send polite automated discovery questionnaire or nurture response."

    return ScoringResult(
        total_score=total,
        budget_score=round(b_score, 1),
        timeline_score=round(t_score, 1),
        clarity_score=round(r_score, 1),
        service_fit_score=round(s_score, 1),
        priority_tier=priority,
        estimated_complexity=complexity,
        assigned_team=assigned_team,
        recommended_next_action=next_action,
        needs_human_review=needs_review,
        review_reason=review_reason,
        score_reasons={
            "Budget Readiness (B)": b_reason,
            "Timeline Urgency (T)": t_reason,
            "Requirement Clarity (R)": r_reason,
            "Service Fit (S)": s_reason,
        },
    )
