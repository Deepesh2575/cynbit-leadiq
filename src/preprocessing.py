"""Input validation and deterministic text preprocessing for Cynbit LeadIQ."""

from __future__ import annotations

import re
from dataclasses import dataclass

# Lightweight English stopword set kept inline to avoid runtime corpus downloads.
STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "by", "can", "could",
        "do", "does", "for", "from", "had", "has", "have", "he", "her", "here",
        "him", "his", "how", "i", "if", "in", "into", "is", "it", "its", "just",
        "me", "my", "of", "on", "or", "our", "out", "please", "she", "so",
        "some", "than", "that", "the", "their", "them", "then", "there", "these",
        "they", "this", "to", "us", "was", "we", "were", "what", "when", "where",
        "which", "who", "will", "with", "would", "you", "your",
    }
)

_WHITESPACE_RE = re.compile(r"\s+")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_PUNCT_RE = re.compile(r"[^a-z0-9\s\+\-/]")


@dataclass(frozen=True)
class PreprocessedInquiry:
    """Validated and normalized inquiry text plus extracted metadata."""

    raw_text: str
    cleaned_text: str
    model_text: str
    tokens: list[str]
    word_count: int
    emails: list[str]
    urls: list[str]
    is_valid: bool
    validation_error: str | None = None


def validate_inquiry(text: str, min_chars: int = 12, max_chars: int = 8000) -> tuple[bool, str | None]:
    """Validate raw customer inquiry text before NLP/ML processing."""
    if not isinstance(text, str):
        return False, "Inquiry must be a text string."
    stripped = text.strip()
    if not stripped:
        return False, "Inquiry text cannot be empty."
    if len(stripped) < min_chars:
        return False, f"Inquiry is too short ({len(stripped)} chars); minimum is {min_chars} characters."
    if len(stripped) > max_chars:
        return False, f"Inquiry exceeds maximum length of {max_chars} characters."
    alnum_count = sum(ch.isalnum() for ch in stripped)
    if alnum_count < 6:
        return False, "Inquiry must contain meaningful alphanumeric text."
    return True, None


def normalize_for_model(text: str) -> tuple[str, list[str]]:
    """Normalize text into classifier-friendly string and filtered token list."""
    lowered = text.lower()
    lowered = _EMAIL_RE.sub(" ", lowered)
    lowered = _URL_RE.sub(" ", lowered)
    # Keep high-signal domain compounds intact (e.g., ci/cd, next.js, core web vitals)
    lowered = lowered.replace("next.js", "nextjs").replace("node.js", "nodejs")
    lowered = lowered.replace("ci/cd", "cicd").replace("e-commerce", "ecommerce")
    cleaned = _PUNCT_RE.sub(" ", lowered)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    tokens = [tok for tok in cleaned.split() if tok not in STOPWORDS and len(tok) > 1]
    return " ".join(tokens), tokens


def preprocess_inquiry(text: str) -> PreprocessedInquiry:
    """Run validation, contact-metadata extraction, and normalization."""
    raw = text or ""
    is_valid, err = validate_inquiry(raw)
    cleaned = _WHITESPACE_RE.sub(" ", raw.strip())
    emails = _EMAIL_RE.findall(cleaned)
    urls = _URL_RE.findall(cleaned)
    model_text, tokens = normalize_for_model(cleaned)
    word_count = len(cleaned.split()) if cleaned else 0
    return PreprocessedInquiry(
        raw_text=raw,
        cleaned_text=cleaned,
        model_text=model_text,
        tokens=tokens,
        word_count=word_count,
        emails=emails,
        urls=urls,
        is_valid=is_valid,
        validation_error=err,
    )
