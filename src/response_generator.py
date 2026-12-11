"""Hybrid AI response, project brief, and discovery question generator."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import requests

from src.classification import ClassificationResult
from src.extraction import ExtractedLead
from src.lead_scoring import ScoringResult


@dataclass
class GeneratedBriefAndReply:
    """Generated customer reply, internal technical brief, and discovery questions."""

    suggested_reply: str
    project_brief: str
    discovery_questions: list[str]
    generation_mode: str


def _build_discovery_questions(
    classification: ClassificationResult,
    extracted: ExtractedLead,
) -> list[str]:
    questions: list[str] = []
    if classification.primary_category == "General / Out-of-Scope":
        return [
            "Could you clarify whether your request relates to a custom software, AI, cloud, or SEO project?",
            "If you are applying for a role or internship at Cynbit Technologies, please submit via our careers portal.",
        ]

    if extracted.budget_usd_est is None:
        questions.append(
            "Do you have an allocated budget range or target engagement model (fixed-scope MVP vs. monthly retainer)?"
        )
    if extracted.timeline_days is None:
        questions.append(
            "What is your target launch window or key business milestone for Phase 1?"
        )

    services = set(classification.all_required_services)
    if "AI & Autonomous Agents" in services:
        questions.append(
            "What data sources, APIs, or messaging channels (e.g., WhatsApp Business API, internal PDFs, CRM) must the AI workflow connect to?"
        )
        questions.append(
            "What accuracy guardrails, human-approval checkpoints, or latency targets are expected for automated responses?"
        )
    if "Full-Stack Software" in services:
        questions.append(
            "Who are the primary user roles (admins, staff, end customers), and what existing authentication or billing systems are needed?"
        )
    if "Cloud & DevOps" in services:
        questions.append(
            "Which cloud provider (AWS, GCP, Azure) and expected concurrent traffic/SLA targets should the architecture support?"
        )
    if "Growth & Technical SEO" in services:
        questions.append(
            "Which CMS/frontend stack powers your site today, and do you have Search Console / GA4 access ready for audit?"
        )

    if extracted.industry == "Healthcare":
        questions.append(
            "Are there patient privacy or compliance constraints (e.g., HIPAA, encrypted audit logs, data residency) we must design for?"
        )
    elif extracted.industry == "FinTech":
        questions.append(
            "What regulatory, KYC, or audit-logging controls are required before production deployment?"
        )

    questions.append("What expected daily/monthly user or transaction volume should we size the initial release for?")
    return questions[:6]


def _template_generate(
    contact_name: str,
    company_name: str,
    raw_inquiry: str,
    classification: ClassificationResult,
    extracted: ExtractedLead,
    scoring: ScoringResult,
) -> GeneratedBriefAndReply:
    """Deterministic, zero-cost NLG fallback tailored to extracted lead context."""
    greeting_name = contact_name.strip() if contact_name and contact_name != "Unknown" else "there"
    org_label = company_name.strip() if company_name and company_name != "Unknown" else "your team"
    services_text = ", ".join(classification.all_required_services)
    questions = _build_discovery_questions(classification, extracted)

    if classification.primary_category == "General / Out-of-Scope":
        reply = (
            f"Hi {greeting_name},\n\n"
            "Thank you for reaching out to Cynbit Technologies. Our automated triage system routed your "
            "message to our general operations desk. If you are inquiring about custom AI automation, "
            "full-stack software engineering, cloud architecture, or technical SEO services, please reply "
            "with a brief overview of your project goals and timeline.\n\n"
            "For careers and internship applications, please check our official careers page at cynbit.in/careers.\n\n"
            "Best regards,\nCynbit Technologies Team"
        )
        brief = (
            f"### Non-Sales / Triage Brief\n"
            f"- **Organization / Contact:** {org_label} ({greeting_name})\n"
            f"- **Classification:** {classification.primary_category} ({classification.confidence:.0%} confidence)\n"
            f"- **Flags:** {', '.join(extracted.spam_flags) if extracted.spam_flags else 'Low engineering signal'}\n"
            f"- **Recommended Action:** {scoring.recommended_next_action}\n"
        )
        return GeneratedBriefAndReply(
            suggested_reply=reply,
            project_brief=brief,
            discovery_questions=questions,
            generation_mode="Template Engine (Zero-API)",
        )

    tech_phrase = (
        f" involving {', '.join(extracted.tech_stack_mentions[:4])}"
        if extracted.tech_stack_mentions
        else ""
    )
    timeline_phrase = (
        f" within your {extracted.timeline_raw} target"
        if extracted.timeline_raw != "Not specified"
        else ""
    )
    industry_phrase = (
        f"{extracted.industry} " if extracted.industry != "General" else ""
    )

    reply = (
        f"Hi {greeting_name},\n\n"
        f"Thank you for contacting Cynbit Technologies. Your proposed {industry_phrase}initiative"
        f"{tech_phrase} aligns closely with our {classification.primary_category} practice"
        f"{timeline_phrase}.\n\n"
        f"Before preparing a tailored technical roadmap and effort estimate for {org_label}, "
        f"our {scoring.assigned_team} would like to clarify a few details:\n"
        + "\n".join(f"- {q}" for q in questions[:4])
        + "\n\nWould you be available for a 25-minute discovery call this week to walk through your workflows?\n\n"
        "Best regards,\nCynbit Technologies Solutions Team"
    )

    stack_str = ", ".join(extracted.tech_stack_mentions) if extracted.tech_stack_mentions else "To be confirmed in discovery"
    clarity_str = "; ".join(extracted.clarity_signals) if extracted.clarity_signals else "Initial concept stage"

    brief = (
        f"### Internal Project Discovery Brief — {org_label}\n"
        f"- **Priority & Score:** {scoring.priority_tier} ({scoring.total_score}/100) | **Complexity:** {scoring.estimated_complexity}\n"
        f"- **Assigned Team:** {scoring.assigned_team}\n"
        f"- **Primary Category:** {classification.primary_category} (`{classification.lead_label}`, {classification.confidence:.0%} confidence)\n"
        f"- **Required Services:** {services_text}\n"
        f"- **Industry Vertical:** {extracted.industry}\n"
        f"- **Budget Signal:** {extracted.budget_raw} ({extracted.budget_tier})\n"
        f"- **Timeline & Urgency:** {extracted.timeline_raw} ({extracted.urgency_level})\n"
        f"- **Detected Stack / Integrations:** {stack_str}\n"
        f"- **Clarity Assessment:** {clarity_str}\n"
        f"- **Human Review Status:** {'Flagged — ' + scoring.review_reason if scoring.needs_human_review else 'Auto-qualified (ready for outreach)'}\n\n"
        f"**Inquiry Summary:**\n> {raw_inquiry.strip()}\n\n"
        f"**Recommended Next Action:** {scoring.recommended_next_action}"
    )

    return GeneratedBriefAndReply(
        suggested_reply=reply,
        project_brief=brief,
        discovery_questions=questions,
        generation_mode="Template Engine (Zero-API)",
    )


def _call_openai_compatible(
    prompt: str,
    api_key: str,
    model: str = "gpt-4o-mini",
    base_url: str = "https://api.openai.com/v1",
) -> dict | None:
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "temperature": 0.3,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a senior solutions architect at Cynbit Technologies. "
                    "Return valid JSON only with keys: suggested_reply (string), "
                    "project_brief (markdown string), discovery_questions (list of 4-5 strings). "
                    "Never invent pricing commitments or unverified facts."
                ),
            },
            {"role": "user", "content": prompt},
        ],
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=15)
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]
    return json.loads(content)


def _call_gemini(prompt: str, api_key: str, model: str = "gemini-2.0-flash") -> dict | None:
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        f"?key={api_key}"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.3,
            "responseMimeType": "application/json",
        },
    }
    resp = requests.post(url, json=payload, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    text = data["candidates"][0]["content"]["parts"][0]["text"]
    return json.loads(text)


def generate_brief_and_reply(
    contact_name: str,
    company_name: str,
    raw_inquiry: str,
    classification: ClassificationResult,
    extracted: ExtractedLead,
    scoring: ScoringResult,
    llm_provider: str = "Auto (Env or Template)",
    api_key: str | None = None,
    model_name: str | None = None,
) -> GeneratedBriefAndReply:
    """Generate personalized reply and internal brief using LLM if configured, else template."""
    baseline = _template_generate(
        contact_name=contact_name,
        company_name=company_name,
        raw_inquiry=raw_inquiry,
        classification=classification,
        extracted=extracted,
        scoring=scoring,
    )

    if llm_provider == "Template Only (Zero-API)":
        return baseline

    resolved_openai = api_key if (llm_provider == "OpenAI" and api_key) else os.getenv("OPENAI_API_KEY")
    resolved_gemini = api_key if (llm_provider == "Gemini" and api_key) else os.getenv("GEMINI_API_KEY")

    prompt = (
        "Generate a client-ready outreach reply, an internal technical project discovery brief, "
        "and 4-5 concise discovery call questions as JSON with keys "
        "`suggested_reply`, `project_brief`, `discovery_questions`.\n\n"
        f"Company: {company_name}\nContact: {contact_name}\n"
        f"Primary Category: {classification.primary_category}\n"
        f"Required Services: {', '.join(classification.all_required_services)}\n"
        f"Industry: {extracted.industry}\n"
        f"Budget: {extracted.budget_raw} ({extracted.budget_tier})\n"
        f"Timeline: {extracted.timeline_raw} ({extracted.urgency_level})\n"
        f"Tech Stack: {', '.join(extracted.tech_stack_mentions) or 'Not specified'}\n"
        f"Priority Score: {scoring.total_score}/100 ({scoring.priority_tier})\n"
        f"Assigned Team: {scoring.assigned_team}\n"
        f"Customer Inquiry:\n{raw_inquiry}\n"
    )

    try:
        parsed = None
        mode_label = ""
        if (llm_provider == "Gemini" or (llm_provider == "Auto (Env or Template)" and resolved_gemini)) and resolved_gemini:
            mdl = model_name or "gemini-2.0-flash"
            parsed = _call_gemini(prompt, resolved_gemini, model=mdl)
            mode_label = f"Hybrid LLM (Gemini: {mdl})"
        elif (llm_provider == "OpenAI" or (llm_provider == "Auto (Env or Template)" and resolved_openai)) and resolved_openai:
            mdl = model_name or "gpt-4o-mini"
            parsed = _call_openai_compatible(prompt, resolved_openai, model=mdl)
            mode_label = f"Hybrid LLM (OpenAI: {mdl})"

        if parsed and isinstance(parsed, dict):
            reply = str(parsed.get("suggested_reply") or baseline.suggested_reply)
            brief = str(parsed.get("project_brief") or baseline.project_brief)
            questions = parsed.get("discovery_questions") or baseline.discovery_questions
            if isinstance(questions, list):
                questions = [str(q) for q in questions][:6]
            else:
                questions = baseline.discovery_questions
            return GeneratedBriefAndReply(
                suggested_reply=reply,
                project_brief=brief,
                discovery_questions=questions,
                generation_mode=mode_label,
            )
    except Exception:
        # Graceful degradation back to deterministic engine on any API/network error
        pass

    return baseline
