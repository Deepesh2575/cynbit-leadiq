"""End-to-end inquiry processing orchestrator for Cynbit LeadIQ."""

from __future__ import annotations

import time
from dataclasses import dataclass

from src.classification import ClassificationResult, LeadClassifier
from src.extraction import ExtractedLead, extract_lead_entities
from src.lead_scoring import ScoringResult, ScoringWeights, score_lead
from src.preprocessing import PreprocessedInquiry, preprocess_inquiry
from src.response_generator import GeneratedBriefAndReply, generate_brief_and_reply


@dataclass
class LeadAnalysisOutput:
    """Complete pipeline output for a single customer inquiry."""

    preprocessed: PreprocessedInquiry
    extracted: ExtractedLead
    classification: ClassificationResult
    scoring: ScoringResult
    generated: GeneratedBriefAndReply
    latency_ms: float


class LeadIQPipeline:
    """Orchestrates preprocessing, extraction, ML classification, scoring, and NLG."""

    def __init__(self, classifier: LeadClassifier | None = None) -> None:
        self.classifier = classifier or LeadClassifier().load_or_train()

    def analyze(
        self,
        raw_inquiry: str,
        company_name: str = "Unknown",
        contact_name: str = "Unknown",
        weights: ScoringWeights | None = None,
        llm_provider: str = "Auto (Env or Template)",
        api_key: str | None = None,
        model_name: str | None = None,
    ) -> LeadAnalysisOutput:
        """Analyze an inquiry end-to-end and return structured intelligence."""
        t0 = time.perf_counter()

        preprocessed = preprocess_inquiry(raw_inquiry)
        if not preprocessed.is_valid:
            raise ValueError(preprocessed.validation_error or "Invalid customer inquiry.")

        extracted = extract_lead_entities(preprocessed)
        classification = self.classifier.predict(preprocessed.cleaned_text, extracted=extracted)
        scoring = score_lead(
            classification=classification,
            extracted=extracted,
            word_count=preprocessed.word_count,
            weights=weights,
        )
        generated = generate_brief_and_reply(
            contact_name=contact_name,
            company_name=company_name,
            raw_inquiry=preprocessed.cleaned_text,
            classification=classification,
            extracted=extracted,
            scoring=scoring,
            llm_provider=llm_provider,
            api_key=api_key,
            model_name=model_name,
        )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return LeadAnalysisOutput(
            preprocessed=preprocessed,
            extracted=extracted,
            classification=classification,
            scoring=scoring,
            generated=generated,
            latency_ms=latency_ms,
        )
