"""Structured information extraction from unstructured customer inquiries."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.preprocessing import PreprocessedInquiry

# Ordered industry keyword map (specific phrases checked via word boundaries)
INDUSTRY_PATTERNS: dict[str, tuple[str, ...]] = {
    "LegalTech": (
        "legal", "law firm", "lawyer", "contract", "litigation",
        "deposition", "case brief", "compliance memo", "juris",
    ),
    "Healthcare": (
        "healthcare", "clinic", "clinics", "hospital", "hospitals", "patient",
        "patients", "doctor", "doctors", "medical", "telemedicine", "pharmacy",
        "prescription", "prescriptions", "hipaa", "ehr", "emr", "dental",
        "diagnostics", "appointment booking", "symptoms",
    ),
    "FinTech": (
        "fintech", "bank", "banks", "loan", "loans", "underwriting", "kyc",
        "payment", "payments", "merchant", "merchants", "settlement", "invoice",
        "invoices", "gst", "tax", "insurance", "claim", "claims", "portfolio",
        "fraud", "finance", "credit",
    ),
    "E-Commerce": (
        "ecommerce", "e-commerce", "shopify", "woocommerce", "online store",
        "d2c", "retail", "abandoned cart", "abandoned-cart", "product catalog",
        "marketplace", "dealer ordering", "checkout", "mega sale", "storefront",
    ),
    "Real Estate": (
        "real estate", "property", "properties", "broker", "brokers", "tenant",
        "tenants", "lease", "housing", "site visit", "villa", "villas", "commercial space",
    ),
    "EdTech": (
        "edtech", "student", "students", "lms", "course", "courses", "tutor",
        "tutoring", "test-prep", "learning", "instructor", "instructors",
        "assignment", "assignments", "college", "cohort",
    ),
    "Logistics": (
        "logistics", "freight", "shipping", "manifest", "manifests", "fleet",
        "driver", "drivers", "warehouse", "customs", "carrier", "delivery",
        "dispatch", "supply chain",
    ),
    "Hospitality": (
        "hotel", "hotels", "hospitality", "restaurant", "restaurants", "homestay",
        "homestays", "guest", "guests", "table reservation", "pos", "food delivery",
    ),
    "Manufacturing": (
        "factory", "manufacturing", "plant", "sensor", "sensors",
        "predictive maintenance", "production scheduling", "iot telemetry",
        "erp inventory", "agronomy",
    ),
    "SaaS/Tech": (
        "saas", "b2b", "api", "apis", "microservices", "webhook", "webhooks",
        "sso", "multi-tenant", "software", "platform", "dashboard", "startup",
    ),
}

SERVICE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "AI & Autonomous Agents": (
        "ai", "llm", "agent", "autonomous", "chatbot", "copilot", "rag",
        "nlp", "ocr", "document extraction", "whatsapp", "voice", "triage",
        "cognitive", "openai", "claude", "gemini", "summarizer", "automation",
    ),
    "Full-Stack Software": (
        "web app", "web application", "portal", "saas", "dashboard", "react",
        "nextjs", "next.js", "django", "fastapi", "node.js", "nodejs", "postgresql",
        "postgres", "graphql", "rest api", "backend", "frontend", "mobile", "erp",
        "booking platform", "marketplace", "full-stack", "full stack",
    ),
    "Cloud & DevOps": (
        "cloud", "aws", "gcp", "azure", "kubernetes", "eks", "docker",
        "terraform", "ci/cd", "cicd", "devops", "autoscaling", "load balancing",
        "cdn", "cloudfront", "redis", "rds", "vpc", "iam", "prometheus", "grafana",
        "soc2", "hipaa", "migration", "hosting",
    ),
    "Growth & Technical SEO": (
        "seo", "core web vitals", "schema markup", "json-ld", "google indexing",
        "crawl", "canonical", "sitemap", "conversion rate", "cro", "ga4",
        "organic traffic", "page speed", "programmatic seo", "local search",
    ),
}

TECH_STACK_TERMS: tuple[str, ...] = (
    "WhatsApp", "HubSpot", "Salesforce", "Zendesk", "Shopify", "WooCommerce",
    "Stripe", "Razorpay", "AWS", "GCP", "Azure", "Kubernetes", "Docker",
    "Terraform", "React", "Next.js", "Node.js", "Python", "FastAPI", "Django",
    "PostgreSQL", "Redis", "GraphQL", "OpenAI", "Claude", "RAG", "SAP",
    "GitHub Actions", "Prometheus", "Grafana", "GA4", "Slack",
)

SPAM_OR_NON_LEAD_PATTERNS: tuple[str, ...] = (
    "internship", "job opening", "resume attached", "send my cv", "applying for",
    "backlinks", "guaranteed #1", "social media followers", "testing contact form",
    "testing form", "please ignore", "crypto returns", "trading bot group",
    "office chairs", "stationery", "catering services", "buy verified b2b email",
)

# Regex patterns for currency/budget and timeline extraction
_USD_RE = re.compile(
    r"(?:\$|usd\s*)\s*(\d[\d,]*(?:\.\d+)?)\s*(k|m|thousand|million)?\b",
    re.IGNORECASE,
)
_INR_RE = re.compile(
    r"(?:inr|rs\.?|₹)\s*(\d[\d,]*(?:\.\d+)?)\s*(lakh|lakhs|lac|crore|crores|k)?\b",
    re.IGNORECASE,
)
_RUPEE_WORD_RE = re.compile(r"\b(\d[\d,]*)\s*(?:rupees|inr)\b", re.IGNORECASE)

_DURATION_RE = re.compile(
    r"\b(?:within|in|next|over|target|deadline|launch in|go-live in|timeline)?\s*"
    r"(\d+)\s*(day|days|week|weeks|month|months)\b",
    re.IGNORECASE,
)
_QUARTER_RE = re.compile(r"\b(q[1-4]|next quarter|this quarter)\b", re.IGNORECASE)
_IMMEDIATE_WORDS = ("asap", "immediately", "urgent", "urgently", "right away", "this week")


@dataclass
class ExtractedLead:
    """Structured business entities extracted from an inquiry."""

    industry: str
    budget_raw: str
    budget_usd_est: float | None
    budget_tier: str
    timeline_raw: str
    timeline_days: int | None
    urgency_level: str
    required_services: list[str] = field(default_factory=list)
    tech_stack_mentions: list[str] = field(default_factory=list)
    clarity_signals: list[str] = field(default_factory=list)
    spam_flags: list[str] = field(default_factory=list)
    emails: list[str] = field(default_factory=list)
    urls: list[str] = field(default_factory=list)


def _contains_term(text_lower: str, term: str) -> bool:
    escaped = re.escape(term.lower())
    return re.search(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", text_lower) is not None


def extract_industry(text_lower: str) -> str:
    """Identify the most likely industry vertical via weighted keyword hits."""
    best_industry = "General"
    best_hits = 0
    for industry, keywords in INDUSTRY_PATTERNS.items():
        hits = sum(1 for kw in keywords if _contains_term(text_lower, kw))
        if hits > best_hits:
            best_hits = hits
            best_industry = industry
    return best_industry


def extract_budget(text: str) -> tuple[str, float | None, str]:
    """Extract raw budget phrase, estimated USD value, and budget tier."""
    usd_match = _USD_RE.search(text)
    if usd_match:
        num = float(usd_match.group(1).replace(",", ""))
        unit = (usd_match.group(2) or "").lower()
        if unit in {"k", "thousand"}:
            num *= 1_000
        elif unit in {"m", "million"}:
            num *= 1_000_000
        return usd_match.group(0).strip(), num, _classify_budget_tier(num)

    inr_match = _INR_RE.search(text)
    if inr_match:
        num = float(inr_match.group(1).replace(",", ""))
        unit = (inr_match.group(2) or "").lower()
        if unit in {"lakh", "lakhs", "lac"}:
            inr_val = num * 100_000
        elif unit in {"crore", "crores"}:
            inr_val = num * 10_000_000
        elif unit == "k":
            inr_val = num * 1_000
        else:
            inr_val = num
        usd_est = round(inr_val / 84.0, 2)
        return inr_match.group(0).strip(), usd_est, _classify_budget_tier(usd_est)

    rupee_match = _RUPEE_WORD_RE.search(text)
    if rupee_match:
        inr_val = float(rupee_match.group(1).replace(",", ""))
        usd_est = round(inr_val / 84.0, 2)
        return rupee_match.group(0).strip(), usd_est, _classify_budget_tier(usd_est)

    return "Not specified", None, "Unspecified"


def _classify_budget_tier(usd_est: float) -> str:
    if usd_est >= 25_000:
        return "Enterprise"
    if usd_est >= 10_000:
        return "Mid-Market"
    if usd_est >= 2_000:
        return "Startup/SMB"
    return "Micro / Low"


def extract_timeline(text: str) -> tuple[str, int | None, str]:
    """Extract raw timeline phrase, normalized days, and urgency tier."""
    text_lower = text.lower()
    dur_match = _DURATION_RE.search(text)
    has_immediate = any(_contains_term(text_lower, word) for word in _IMMEDIATE_WORDS)

    if dur_match:
        val = int(dur_match.group(1))
        unit = dur_match.group(2).lower()
        multiplier = 1 if "day" in unit else (7 if "week" in unit else 30)
        days = val * multiplier
        raw = f"{val} {unit}"
        if days <= 21 or has_immediate:
            urgency = "Immediate"
        elif days <= 45:
            urgency = "Short-Term"
        elif days <= 90:
            urgency = "Planned"
        else:
            urgency = "Flexible"
        return raw, days, urgency

    if has_immediate:
        return "Immediate / ASAP", 14, "Immediate"

    quarter_match = _QUARTER_RE.search(text)
    if quarter_match:
        return quarter_match.group(1).upper(), 75, "Planned"

    if "flexible" in text_lower or "no rush" in text_lower or "exploring" in text_lower:
        return "Flexible / Exploring", None, "Flexible"

    return "Not specified", None, "Unspecified"


def extract_services(text_lower: str) -> list[str]:
    """Detect all matching Cynbit service lines referenced in the inquiry."""
    matched: list[str] = []
    for service, keywords in SERVICE_KEYWORDS.items():
        if any(_contains_term(text_lower, kw) for kw in keywords):
            matched.append(service)
    return matched


def extract_clarity_signals(text_lower: str, word_count: int) -> list[str]:
    """Identify concrete requirement clarity indicators."""
    signals: list[str] = []
    if word_count >= 25:
        signals.append("Detailed problem description")
    if any(_contains_term(text_lower, t) for t in ("integrat", "crm", "api", "sync", "webhook", "erp", "sap")):
        signals.append("Integration requirements specified")
    if any(_contains_term(text_lower, t) for t in ("portal", "dashboard", "platform", "chatbot", "agent", "pipeline", "audit")):
        signals.append("Clear deliverable format")
    if any(_contains_term(text_lower, t) for t in ("soc2", "hipaa", "rbac", "role-based", "encrypted", "audit log", "compliance")):
        signals.append("Security/compliance constraints")
    if any(_contains_term(text_lower, t) for t in ("users", "clinics", "branches", "pages", "daily", "weekly", "scale", "multi-tenant")):
        signals.append("Scale/volume context provided")
    return signals


def extract_lead_entities(preprocessed: PreprocessedInquiry) -> ExtractedLead:
    """Extract structured business, technical, and risk attributes from an inquiry."""
    cleaned = preprocessed.cleaned_text
    text_lower = cleaned.lower()

    spam_flags = [pat for pat in SPAM_OR_NON_LEAD_PATTERNS if pat in text_lower]
    if spam_flags:
        industry = "General"
    else:
        industry = extract_industry(text_lower)
    budget_raw, budget_usd_est, budget_tier = extract_budget(cleaned)
    timeline_raw, timeline_days, urgency_level = extract_timeline(cleaned)
    required_services = extract_services(text_lower)
    tech_stack = [term for term in TECH_STACK_TERMS if _contains_term(text_lower, term)]
    clarity_signals = extract_clarity_signals(text_lower, preprocessed.word_count)

    return ExtractedLead(
        industry=industry,
        budget_raw=budget_raw,
        budget_usd_est=budget_usd_est,
        budget_tier=budget_tier,
        timeline_raw=timeline_raw,
        timeline_days=timeline_days,
        urgency_level=urgency_level,
        required_services=required_services,
        tech_stack_mentions=tech_stack,
        clarity_signals=clarity_signals,
        spam_flags=spam_flags,
        emails=preprocessed.emails,
        urls=preprocessed.urls,
    )
