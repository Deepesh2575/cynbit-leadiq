"""Cynbit LeadIQ — AI-Powered Lead Intelligence & Project Discovery Dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.classification import PILLAR_DESCRIPTIONS
from src.database import LeadDatabase
from src.lead_scoring import ScoringWeights
from src.pipeline import LeadAnalysisOutput, LeadIQPipeline
from src.response_generator import generate_brief_and_reply

ROOT_DIR = Path(__file__).resolve().parent
SAMPLE_CSV = ROOT_DIR / "data" / "sample_leads.csv"
METRICS_JSON = ROOT_DIR / "models" / "evaluation_metrics.json"

st.set_page_config(
    page_title="Cynbit LeadIQ | AI Lead Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle dark-theme card & badge styling
st.markdown(
    """
    <style>
    .metric-card {
        background: #1E293B;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 16px 18px;
    }
    .metric-label { color: #94A3B8; font-size: 0.82rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; }
    .metric-value { color: #F8FAFC; font-size: 1.85rem; font-weight: 700; margin-top: 4px; }
    .metric-sub { color: #64748B; font-size: 0.78rem; margin-top: 2px; }
    .badge-high { background: #991B1B; color: #FEE2E2; padding: 3px 10px; border-radius: 999px; font-weight: 600; font-size: 0.82rem; }
    .badge-medium { background: #92400E; color: #FEF3C7; padding: 3px 10px; border-radius: 999px; font-weight: 600; font-size: 0.82rem; }
    .badge-low { background: #1E3A8A; color: #DBEAFE; padding: 3px 10px; border-radius: 999px; font-weight: 600; font-size: 0.82rem; }
    .tag-pill {
        display: inline-block; background: #0F172A; border: 1px solid #334155;
        color: #93C5FD; padding: 2px 10px; border-radius: 999px; font-size: 0.78rem; margin: 2px 4px 2px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_pipeline() -> LeadIQPipeline:
    return LeadIQPipeline()


@st.cache_resource
def get_database() -> LeadDatabase:
    db = LeadDatabase()
    db.seed_initial_leads(get_pipeline(), SAMPLE_CSV, limit=18)
    return db


def priority_badge(tier: str) -> str:
    cls = {"High": "badge-high", "Medium": "badge-medium"}.get(tier, "badge-low")
    return f'<span class="{cls}">{tier} Priority</span>'


def render_kpi_card(label: str, value: str, sub: str = "") -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_overview_page(db: LeadDatabase) -> None:
    st.title("Overview Dashboard")
    st.caption(
        "Real-time pipeline intelligence converting unstructured customer inquiries into qualified Cynbit opportunities."
    )

    leads = db.fetch_leads()
    review_stats = db.get_review_metrics()
    if not leads:
        st.info("No leads in database yet. Submit an inquiry in the AI Inquiry Analyzer tab.")
        return

    df = pd.DataFrame(leads)
    total = len(df)
    high_cnt = int((df["priority_tier"] == "High").sum())
    review_cnt = int(df["needs_review"].sum())
    avg_score = round(float(df["score_total"].mean()), 1)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Total Inquiries", str(total), "Stored in SQLite pipeline")
    with c2:
        render_kpi_card("High Priority Leads", str(high_cnt), f"{high_cnt / total:.0%} of total pipeline")
    with c3:
        render_kpi_card("Needs Human Review", str(review_cnt), f"Correction rate: {review_stats['correction_rate_pct']}%")
    with c4:
        render_kpi_card("Mean Lead Score", f"{avg_score}/100", f"Avg latency: {df['latency_ms'].mean():.1f} ms")

    st.markdown("---")
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Priority Distribution")
        pri_counts = df["priority_tier"].value_counts().reindex(["High", "Medium", "Low"], fill_value=0).reset_index()
        pri_counts.columns = ["Priority", "Count"]
        fig_pri = px.pie(
            pri_counts,
            names="Priority",
            values="Count",
            hole=0.52,
            color="Priority",
            color_discrete_map={"High": "#EF4444", "Medium": "#F59E0B", "Low": "#3B82F6"},
        )
        fig_pri.update_layout(margin=dict(t=10, b=10, l=10, r=10), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_pri, use_container_width=True)

    with col_right:
        st.subheader("Inquiries by Service Category")
        cat_counts = df["primary_category"].value_counts().reset_index()
        cat_counts.columns = ["Category", "Count"]
        fig_cat = px.bar(
            cat_counts,
            x="Count",
            y="Category",
            orientation="h",
            color="Category",
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig_cat.update_layout(
            showlegend=False,
            margin=dict(t=10, b=10, l=10, r=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_cat, use_container_width=True)

    col_ind, col_scatter = st.columns(2)
    with col_ind:
        st.subheader("Industry Breakdown")
        ind_counts = df["industry"].value_counts().reset_index()
        ind_counts.columns = ["Industry", "Count"]
        fig_ind = px.bar(ind_counts, x="Industry", y="Count", color="Count", color_continuous_scale="Blues")
        fig_ind.update_layout(
            coloraxis_showscale=False,
            margin=dict(t=10, b=10, l=10, r=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_ind, use_container_width=True)

    with col_scatter:
        st.subheader("Score vs. Classifier Confidence")
        fig_sc = px.scatter(
            df,
            x="confidence",
            y="score_total",
            color="priority_tier",
            hover_data=["company_name", "primary_category", "budget_raw"],
            color_discrete_map={"High": "#EF4444", "Medium": "#F59E0B", "Low": "#3B82F6"},
            labels={"confidence": "ML Confidence", "score_total": "Lead Score (0–100)"},
        )
        fig_sc.update_layout(
            margin=dict(t=10, b=10, l=10, r=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_sc, use_container_width=True)

    st.subheader("Top Priority Opportunities")
    top_df = df.sort_values(by="score_total", ascending=False)[
        ["id", "company_name", "industry", "lead_label", "budget_raw", "timeline_raw", "score_total", "priority_tier", "assigned_team", "human_status"]
    ].head(8)
    st.dataframe(top_df, use_container_width=True, hide_index=True)


def _display_analysis_result(
    analysis: LeadAnalysisOutput,
    company_name: str,
    contact_name: str,
) -> None:
    ext = analysis.extracted
    clf = analysis.classification
    scr = analysis.scoring
    gen = analysis.generated

    st.markdown(
        f"### AI Intelligence Result — {company_name or 'Prospective Client'} &nbsp; {priority_badge(scr.priority_tier)}",
        unsafe_allow_html=True,
    )
    st.caption(
        f"Analyzed in {analysis.latency_ms:.1f} ms | Mode: {gen.generation_mode} | "
        "*Note: Prototype priority score using configurable assumptions, not a validated revenue forecast.*"
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Priority Score", f"{scr.total_score}/100", scr.priority_tier)
    m2.metric("Lead Category", clf.lead_label, f"{clf.confidence:.0%} confidence")
    m3.metric("Industry", ext.industry, ext.budget_tier)
    m4.metric("Timeline / Urgency", ext.timeline_raw, ext.urgency_level)

    if scr.needs_human_review:
        st.warning(f"Human Verification Recommended: {scr.review_reason}")
    else:
        st.success(f"Auto-Qualified — {scr.recommended_next_action}")

    col_ent, col_scr = st.columns([1.05, 1.0])
    with col_ent:
        st.subheader("Extracted Entities & Signals")
        st.markdown(f"**Primary Service Pillar:** `{clf.primary_category}`")
        st.markdown(f"**Required Services:** {', '.join(clf.all_required_services)}")
        st.markdown(f"**Assigned Team:** {scr.assigned_team}")
        st.markdown(f"**Estimated Complexity:** {scr.estimated_complexity}")
        st.markdown(f"**Budget Signal:** {ext.budget_raw} ({ext.budget_tier})")
        if ext.tech_stack_mentions:
            pills = "".join(f'<span class="tag-pill">{t}</span>' for t in ext.tech_stack_mentions)
            st.markdown(f"**Detected Stack / Channels:**<br>{pills}", unsafe_allow_html=True)
        if ext.clarity_signals:
            st.markdown("**Clarity Indicators:** " + " · ".join(ext.clarity_signals))

    with col_scr:
        st.subheader("Explainable Score Breakdown")
        score_df = pd.DataFrame(
            {
                "Dimension": ["Budget (30%)", "Timeline (25%)", "Clarity (25%)", "Service Fit (20%)"],
                "Score": [scr.budget_score, scr.timeline_score, scr.clarity_score, scr.service_fit_score],
            }
        )
        fig_bar = px.bar(
            score_df,
            x="Score",
            y="Dimension",
            orientation="h",
            range_x=[0, 100],
            text="Score",
            color="Score",
            color_continuous_scale="Tealgrn",
        )
        fig_bar.update_layout(
            coloraxis_showscale=False,
            height=240,
            margin=dict(t=5, b=5, l=5, r=5),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_bar, use_container_width=True)
        with st.expander("View scoring rationale"):
            for k, reason in scr.score_reasons.items():
                st.write(f"- **{k}:** {reason}")

    with st.expander("ML Class Probabilities & Semantic Pillar Alignment"):
        prob_df = pd.DataFrame(
            {
                "Category": list(clf.class_probabilities.keys()),
                "ML Probability": list(clf.class_probabilities.values()),
                "Semantic Cosine Sim": [clf.semantic_scores.get(c, 0.0) for c in clf.class_probabilities],
            }
        )
        st.dataframe(prob_df, use_container_width=True, hide_index=True)

    tab_reply, tab_brief, tab_qs = st.tabs(
        ["Suggested Customer Reply", "Internal Project Brief", "Discovery Questions"]
    )
    with tab_reply:
        st.text_area("Draft Outreach Email", value=gen.suggested_reply, height=220, key=f"reply_{analysis.latency_ms}")
    with tab_brief:
        st.markdown(gen.project_brief)
    with tab_qs:
        for i, q in enumerate(gen.discovery_questions, start=1):
            st.write(f"{i}. {q}")


def render_analyzer_page(
    pipeline: LeadIQPipeline,
    db: LeadDatabase,
    weights: ScoringWeights,
    llm_provider: str,
    api_key: str,
) -> None:
    st.title("AI Inquiry Analyzer")
    st.caption("Paste a raw customer message or load a sample scenario to test extraction, ML classification, scoring, and brief generation.")

    samples = {
        "Healthcare AI + WhatsApp (Assessment Example)": (
            "MedPulse Clinics",
            "Dr. Aarav Mehta",
            "Website Form",
            "We are a healthcare startup looking to develop an AI-powered appointment booking platform. "
            "We need a web application, automated WhatsApp responses, and cloud deployment. "
            "We want an initial version within 30 days.",
        ),
        "FinTech Document AI Agent": (
            "FinBridge Advisors",
            "Rohan Kapoor",
            "Email",
            "Looking to deploy an autonomous AI agent that reads incoming loan PDFs, extracts KYC fields into "
            "our HubSpot CRM, and flags missing compliance documents. Budget around $28,000 and target go-live in 6 weeks.",
        ),
        "Cloud Kubernetes Scale Remediation": (
            "ScaleHealth Systems",
            "Rishabh Jain",
            "Referral",
            "We are experiencing severe latency spikes and need AWS EKS Kubernetes migration, Terraform IaC, "
            "and auto-scaling architecture. Budget $24,000, urgent 3-week remediation.",
        ),
        "Out-of-Scope / Spam Example": (
            "Global Backlinks Agency",
            "Alex Turner",
            "Email",
            "We offer cheap guest posting and 5000 DA50+ backlinks for $99! Reply now to boost your website ranking guaranteed.",
        ),
    }

    selected_preset = st.selectbox("Load sample customer inquiry (optional)", ["Custom Input", *samples.keys()])
    default_company, default_contact, default_channel, default_text = (
        samples[selected_preset] if selected_preset != "Custom Input" else ("", "", "Website Form", "")
    )

    with st.form("inquiry_form"):
        col1, col2, col3 = st.columns(3)
        company_name = col1.text_input("Company / Organization", value=default_company, placeholder="e.g., ApexMed Clinics")
        contact_name = col2.text_input("Contact Name", value=default_contact, placeholder="e.g., Dr. Neeraj Verma")
        source_channel = col3.selectbox(
            "Source Channel",
            ["Website Form", "Email", "LinkedIn", "Referral", "SaaS Inquiry", "Manual Entry"],
            index=["Website Form", "Email", "LinkedIn", "Referral", "SaaS Inquiry", "Manual Entry"].index(default_channel),
        )
        raw_inquiry = st.text_area(
            "Customer Inquiry Message",
            value=default_text,
            height=135,
            placeholder="Paste customer email, website contact submission, or discovery note...",
        )
        save_to_db = st.checkbox("Save analyzed lead to SQLite pipeline", value=True)
        submitted = st.form_submit_button("Run AI Lead Intelligence", type="primary")

    if submitted:
        try:
            analysis = pipeline.analyze(
                raw_inquiry=raw_inquiry,
                company_name=company_name or "Unknown",
                contact_name=contact_name or "Unknown",
                weights=weights,
                llm_provider=llm_provider,
                api_key=api_key or None,
            )
            if save_to_db:
                lead_id = db.insert_lead(
                    source_channel=source_channel,
                    company_name=company_name or "Unknown",
                    contact_name=contact_name or "Unknown",
                    analysis=analysis,
                )
                st.session_state["last_lead_id"] = lead_id
                st.toast(f"Saved as Lead #{lead_id} in SQLite database.")
            st.session_state["last_analysis"] = (analysis, company_name or "Unknown", contact_name or "Unknown")
        except ValueError as exc:
            st.error(str(exc))

    if "last_analysis" in st.session_state:
        st.markdown("---")
        a, comp, cont = st.session_state["last_analysis"]
        _display_analysis_result(a, comp, cont)


def render_lead_management_page(db: LeadDatabase) -> None:
    st.title("Lead Management & Human Review")
    st.caption("Search, filter, inspect structured profiles, and record human-in-the-loop approvals or corrections.")

    f1, f2, f3 = st.columns([2, 1, 1])
    search_query = f1.text_input("Search company, contact, industry, or text")
    priority_filter = f2.selectbox("Priority Filter", ["All", "High", "Medium", "Low"])
    category_filter = f3.selectbox("Service Category", ["All", *PILLAR_DESCRIPTIONS.keys()])

    leads = db.fetch_leads(
        priority_filter=priority_filter,
        category_filter=category_filter,
        search_query=search_query,
    )
    if not leads:
        st.info("No matching leads found.")
        return

    df = pd.DataFrame(leads)
    display_cols = [
        "id", "company_name", "contact_name", "source_channel", "industry",
        "primary_category", "budget_raw", "timeline_raw", "score_total",
        "priority_tier", "human_status",
    ]
    st.dataframe(df[display_cols], use_container_width=True, hide_index=True)

    csv_bytes = df[display_cols + ["assigned_team", "next_action"]].to_csv(index=False).encode("utf-8")
    st.download_button("Export Filtered Leads (CSV)", csv_bytes, file_name="cynbit_leadiq_export.csv", mime="text/csv")

    st.markdown("---")
    st.subheader("Inspect & Verify Lead")
    lead_options = {f"#{r['id']} — {r['company_name']} ({r['priority_tier']} | {r['score_total']}/100)": r["id"] for r in leads}
    selected_label = st.selectbox("Select a lead to inspect", list(lead_options.keys()))
    lead = db.get_lead(lead_options[selected_label])
    if not lead:
        return

    c_left, c_right = st.columns([1.2, 1.0])
    with c_left:
        st.markdown(f"**Contact:** {lead['contact_name']} ({lead['source_channel']}) | **Industry:** {lead['industry']}")
        st.markdown(f"**Inquiry:** {lead['raw_inquiry']}")
        st.markdown(f"**Required Services:** {', '.join(lead['required_services'])}")
        st.markdown(f"**Budget:** {lead['budget_raw']} ({lead['budget_tier']}) | **Timeline:** {lead['timeline_raw']}")
        st.markdown(f"**Assigned Team:** {lead['assigned_team']} | **Complexity:** {lead['estimated_complexity']}")
        st.info(f"Next Action: {lead['next_action']}")

    with c_right:
        with st.form(f"review_form_{lead['id']}"):
            st.markdown("**Human-in-the-Loop Verification**")
            categories = list(PILLAR_DESCRIPTIONS.keys())
            cat_idx = categories.index(lead["primary_category"]) if lead["primary_category"] in categories else 0
            corrected_cat = st.selectbox("Confirm / Correct Category", categories, index=cat_idx)

            priorities = ["High", "Medium", "Low"]
            pri_idx = priorities.index(lead["priority_tier"]) if lead["priority_tier"] in priorities else 1
            corrected_pri = st.selectbox("Confirm / Override Priority", priorities, index=pri_idx)

            status = st.selectbox("Review Status", ["Approved", "Needs Follow-up", "Disqualified / Archived"])
            notes = st.text_input("Reviewer Notes", value=lead.get("human_notes") or "")
            if st.form_submit_button("Save Verification Decision", type="primary"):
                db.record_human_review(
                    lead_id=lead["id"],
                    status=status,
                    corrected_category=corrected_cat,
                    corrected_priority=corrected_pri,
                    notes=notes,
                )
                st.success("Verification logged to SQLite audit history.")
                st.rerun()


def render_response_studio_page(
    pipeline: LeadIQPipeline,
    db: LeadDatabase,
    llm_provider: str,
    api_key: str,
) -> None:
    st.title("Response & Project Brief Studio")
    st.caption("Review, refine, or regenerate tailored customer outreach emails and internal technical discovery briefs.")

    leads = db.fetch_leads()
    if not leads:
        st.info("No leads saved yet.")
        return

    options = {f"#{r['id']} — {r['company_name']} ({r['lead_label']}, {r['priority_tier']})": r["id"] for r in leads}
    chosen = st.selectbox("Choose Lead", list(options.keys()))
    lead = db.get_lead(options[chosen])
    if not lead:
        return

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Client Outreach Draft")
        edited_reply = st.text_area("Editable Email Draft", value=lead["suggested_reply"], height=280)
        b_save, b_regen = st.columns(2)
        if b_save.button("Approve & Save Draft", type="primary"):
            db.record_human_review(
                lead_id=lead["id"],
                status="Approved",
                corrected_category=lead["primary_category"],
                corrected_priority=lead["priority_tier"],
                edited_reply=edited_reply,
                notes="Approved edited draft in Response Studio",
            )
            st.success("Draft approved and saved.")
        if b_regen.button("Regenerate with Current Engine"):
            fresh = pipeline.analyze(
                raw_inquiry=lead["raw_inquiry"],
                company_name=lead["company_name"],
                contact_name=lead["contact_name"],
                llm_provider=llm_provider,
                api_key=api_key or None,
            )
            db.record_human_review(
                lead_id=lead["id"],
                status=lead["human_status"],
                edited_reply=fresh.generated.suggested_reply,
                notes=f"Regenerated via {fresh.generated.generation_mode}",
            )
            st.success(f"Regenerated via {fresh.generated.generation_mode}.")
            st.rerun()

    with col2:
        st.subheader("Internal Discovery Project Brief")
        st.markdown(lead["project_brief"])
        st.markdown("**Discovery Call Checklist:**")
        for idx, q in enumerate(lead["discovery_questions"], start=1):
            st.write(f"{idx}. {q}")
        st.download_button(
            "Download Brief (.md)",
            data=lead["project_brief"].encode("utf-8"),
            file_name=f"lead_{lead['id']}_brief.md",
            mime="text/markdown",
        )


def render_evaluation_page(db: LeadDatabase) -> None:
    st.title("Model Evaluation & System Architecture")
    st.caption("Observed offline evaluation on the 35-inquiry held-out synthetic benchmark (`data/eval_leads.csv`).")

    if not METRICS_JSON.exists():
        st.warning("Evaluation metrics file not found. Run `python models/model_training.py` to generate it.")
        return

    metrics = json.loads(METRICS_JSON.read_text(encoding="utf-8"))
    cls_m = metrics["classification"]
    ext_m = metrics["extraction"]
    lat_m = metrics["latency_ms"]
    review_stats = db.get_review_metrics()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Classification Accuracy", f"{cls_m['accuracy']:.1%}", f"{metrics['eval_samples']} held-out inquiries")
    with c2:
        render_kpi_card("Macro F1-Score", f"{cls_m['macro_f1']:.3f}", "Balanced across 5 categories")
    with c3:
        render_kpi_card("Budget / Timeline F1", f"{ext_m['budget_detection']['f1']:.2f} / {ext_m['timeline_detection']['f1']:.2f}", f"Industry Acc: {ext_m['industry_accuracy']:.1%}")
    with c4:
        render_kpi_card("Mean Latency", f"{lat_m['mean']:.2f} ms", f"P95: {lat_m['p95']:.2f} ms | Human Corr: {review_stats['correction_rate_pct']}%")

    st.markdown("---")
    col_cm, col_cls = st.columns(2)

    with col_cm:
        st.subheader("Confusion Matrix (Held-Out Set)")
        labels = cls_m["labels"]
        short_labels = ["AI/Agents", "Full-Stack", "Cloud", "Growth/SEO", "Out-of-Scope"]
        cm = cls_m["confusion_matrix"]
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=short_labels,
                y=short_labels,
                text=cm,
                texttemplate="%{text}",
                colorscale="Blues",
            )
        )
        fig_cm.update_layout(
            xaxis_title="Predicted",
            yaxis_title="Actual",
            margin=dict(t=10, b=10, l=10, r=10),
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    with col_cls:
        st.subheader("Per-Class Classification Metrics")
        per_cls_rows = [
            {"Category": k, **v} for k, v in cls_m["per_class"].items()
        ]
        st.dataframe(pd.DataFrame(per_cls_rows), use_container_width=True, hide_index=True)

        st.subheader("Error Analysis (Misclassified Inquiries)")
        errors = cls_m.get("misclassified_examples", [])
        if not errors:
            st.success("Zero misclassifications on held-out split.")
        else:
            for err in errors:
                with st.expander(f"{err['lead_id']} ({err['company_name']}): True={err['true_category']} → Pred={err['predicted_category']}"):
                    st.write(f"**Confidence:** {err['confidence']:.2f}")
                    st.write(f"**Inquiry:** {err['inquiry']}")


def main() -> None:
    pipeline = get_pipeline()
    db = get_database()

    with st.sidebar:
        st.markdown("## ⚡ Cynbit LeadIQ")
        st.caption("AI Lead Intelligence & Project Discovery Copilot")
        page = st.radio(
            "Navigation",
            [
                "Overview Dashboard",
                "AI Inquiry Analyzer",
                "Lead Management & Review",
                "Response & Brief Studio",
                "Model Evaluation & Architecture",
            ],
        )

        st.markdown("---")
        st.subheader("Hybrid NLG / LLM Settings")
        llm_provider = st.selectbox(
            "Generation Engine",
            ["Auto (Env or Template)", "Template Only (Zero-API)", "OpenAI", "Gemini"],
        )
        api_key = ""
        if llm_provider in {"OpenAI", "Gemini"}:
            api_key = st.text_input(f"{llm_provider} API Key (session-only)", type="password")

        st.markdown("---")
        with st.expander("Scoring Weights (Configurable)"):
            w_b = st.slider("Budget Readiness (B)", 0.0, 1.0, 0.30, 0.05)
            w_t = st.slider("Timeline Urgency (T)", 0.0, 1.0, 0.25, 0.05)
            w_r = st.slider("Requirement Clarity (R)", 0.0, 1.0, 0.25, 0.05)
            w_s = st.slider("Service Fit (S)", 0.0, 1.0, 0.20, 0.05)
            weights = ScoringWeights(budget=w_b, timeline=w_t, clarity=w_r, service_fit=w_s)

        st.markdown("---")
        st.caption("Built for Cynbit Technologies AI/ML Engineer Assessment · Synthetic data only.")

    if page == "Overview Dashboard":
        render_overview_page(db)
    elif page == "AI Inquiry Analyzer":
        render_analyzer_page(pipeline, db, weights, llm_provider, api_key)
    elif page == "Lead Management & Review":
        render_lead_management_page(db)
    elif page == "Response & Brief Studio":
        render_response_studio_page(pipeline, db, llm_provider, api_key)
    else:
        render_evaluation_page(db)


if __name__ == "__main__":
    main()
