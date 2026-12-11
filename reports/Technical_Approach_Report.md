# Technical Architecture and Implementation of Cynbit LeadIQ

**Deliverable 2 — Technical Approach Report**  
**System:** Cynbit LeadIQ — AI-Powered Lead Intelligence & Project Discovery System  
**Stack:** Python 3.11 · Streamlit · Scikit-learn · Regex/NLP · SQLite · Plotly · Optional OpenAI/Gemini LLM  

---

## 1. Problem Statement

Inbound B2B project inquiries arriving via web forms, emails, and partner referrals are unstructured natural-language messages. Operations and pre-sales teams must manually read each message to determine:
1. Whether the message is a legitimate engineering opportunity (versus job applications, spam, or vendor pitches).
2. Which Cynbit service lines are involved (`AI & Autonomous Agents`, `Full-Stack Software`, `Cloud & DevOps`, `Growth & Technical SEO`).
3. Commercial readiness (budget, timeline urgency, requirement clarity).
4. Priority tier, team routing, and relevant technical discovery questions.

Manual triage does not scale consistently and produces uneven handoff briefs. **Cynbit LeadIQ** automates this conversion into a structured, auditable pipeline while keeping humans in control of final outreach and overrides.

---

## 2. Proposed Solution

Rather than relying on a single black-box LLM prompt for every step, **Cynbit LeadIQ** uses a **hybrid AI/ML architecture**:
- **Deterministic Validation & NLP Rules** handle strict input constraints, currency parsing (USD and INR Lakhs/Crores), timeline normalization, and spam/non-sales guardrails.
- **Supervised Machine Learning (`TF-IDF + LogisticRegression`)** handles primary service-line classification with calibrated class probabilities.
- **Transparent Weighted Scoring** calculates an explainable `0–100` priority score with explicit sub-scores and human-review triggers.
- **Hybrid NLG (Template Engine + Optional Live LLM)** generates tailored customer replies, internal project discovery briefs, and discovery questions, functioning with zero external API keys out of the box and upgrading seamlessly when an OpenAI or Gemini key is supplied.
- **SQLite Persistence & Review Audit Log** stores every lead alongside human approvals and corrections, enabling measurement of the live **Human Correction Rate**.

---

## 3. System Architecture

```mermaid
flowchart TD
    A["Customer Inquiry (Web Form / Email / Manual)"] --> B["Input Validation & Text Preprocessing (src/preprocessing.py)"]
    B --> C["Rule & Regex Entity Extraction (src/extraction.py)"]
    B --> D["TF-IDF + Logistic Regression Classifier (src/classification.py)"]
    C --> D
    C --> E["Explainable Lead Scoring Engine (src/lead_scoring.py)"]
    D --> E
    E --> F{"Needs Human Review?"}
    F -- "Confidence < 0.55 or Borderline/Missing Budget" --> G["Flagged: Human Verification"]
    F -- "Auto-Qualified" --> H["Priority Routing (High / Medium / Low)"]
    E --> I["Hybrid Response & Brief Generator (src/response_generator.py)"]
    G --> I
    H --> I
    I --> J["SQLite Database & Review Audit Log (src/database.py)"]
    J --> K["Streamlit 5-View Dashboard (app.py)"]
```

---

## 4. Technology Stack & Component Selection Rationale

| Component | Selected Technology | Engineering Rationale |
| :--- | :--- | :--- |
| **Application & UI** | Python 3.11 + Streamlit + Plotly | Rapid interactive prototyping, clean multi-page analytics, native Streamlit Cloud deployment |
| **Text Preprocessing** | Custom Regex + lightweight inline stopword filtering | Deterministic, zero runtime corpus downloads (avoids NLTK download failures in containerized cloud environments) |
| **Service Classification** | Scikit-learn `TfidfVectorizer` (1–2 n-grams) + `LogisticRegression` (`class_weight="balanced"`) | Fast training/inference (`<10 ms`), calibrated probabilities, interpretable feature weights, no GPU required |
| **Semantic Cross-Check** | TF-IDF cosine similarity against service-pillar prototypes | Provides secondary semantic alignment without adding heavy transformer weights to the base deployment (Sentence Transformers can be plugged in via the same interface) |
| **Entity Extraction** | Compiled regex + word-boundary domain lexicons | Exact parsing of USD (`$25k`, `$28,000`) and INR (`INR 12 Lakhs`), timelines (`30 days`, `6 weeks`, `ASAP`), tech stack, and industry verticals |
| **Lead Scoring** | Configurable weighted formula ($B, T, R, S$) + spam guardrail | Fully explainable to sales/leadership; avoids opaque LLM numerical scoring |
| **Brief & Reply NLG** | Template NLG baseline + OpenAI / Gemini REST integration | Zero-cost offline reliability with instant upgrade to frontier LLMs via environment variable or UI key |
| **Persistence** | SQLite (`data/leadiq.db`) | Zero-setup relational persistence for leads, scoring breakdowns, and human review audit logs |

---

## 5. Data Collection and Preprocessing

### 5.1 Synthetic Datasets (`data/build_datasets.py`)
Because confidential client inquiries cannot be used in an assessment repository, two strictly separated synthetic datasets were created:
- **Training Set (`data/sample_leads.csv`):** `100` labelled synthetic inquiries across all 5 categories (`AI & Autonomous Agents`, `Full-Stack Software`, `Cloud & DevOps`, `Growth & Technical SEO`, `General / Out-of-Scope`).
- **Held-Out Evaluation Set (`data/eval_leads.csv`):** `35` distinct, separately authored inquiries—including intentionally ambiguous multi-service cases (e.g., `EVL-031` combining clinic web pages, WhatsApp automation, and cloud hosting; `EVL-035` combining a Next.js web app with Google indexing/SEO).

### 5.2 Preprocessing Pipeline (`src/preprocessing.py`)
1. **Validation:** Rejects empty strings, inputs under 12 characters, inputs over 8,000 characters, or inputs with fewer than 6 alphanumeric characters.
2. **Metadata Extraction:** Extracts contact emails and URLs before normalization.
3. **Domain-Preserving Normalization:** Preserves high-signal compounds (`next.js` → `nextjs`, `node.js` → `nodejs`, `ci/cd` → `cicd`, `e-commerce` → `ecommerce`), strips punctuation, and removes stopwords.

---

## 6. Model Selection and Justification

### 6.1 Classifier Design (`src/classification.py`)
The primary classifier uses a Scikit-learn `Pipeline`:
- `TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=4000, sublinear_tf=True)`
- `LogisticRegression(C=2.5, max_iter=1000, class_weight="balanced", random_state=42)`

**Why Logistic Regression over Zero-Shot LLM or Deep Transformers for Classification?**
- **Latency & Cost:** Predicts in `< 7 ms` on CPU at zero marginal API cost.
- **Calibration:** `predict_proba` yields meaningful confidence scores; low-confidence multi-service inquiries (`< 0.55`) reliably trigger human verification.
- **Deterministic Guardrail:** If `src/extraction.py` detects explicit spam or non-sales flags (e.g., internship requests, backlink spam, test submissions), the classifier applies a deterministic override to `General / Out-of-Scope`.
- **Multi-Service Synthesis:** Beyond the single `primary_category`, `_merge_required_services` combines ML class probabilities (`>= 0.28`) with extracted domain keywords to output full multi-service requirements (e.g., `AI + SaaS` or `AI + Web/App + Cloud`).

---

## 7. Prompt Engineering Strategy (`src/response_generator.py`)

When live LLM generation is enabled (OpenAI `gpt-4o-mini` or Google `gemini-2.0-flash`), the system uses **structured JSON-constrained prompting**:
- **Role Conditioning:** Instructs the model to act as a senior solutions architect at Cynbit Technologies.
- **Grounded Context Injection:** Passes only verified extracted fields (`industry`, `budget_raw`, `timeline_raw`, `tech_stack_mentions`, `priority_tier`, `assigned_team`) plus the customer inquiry.
- **Guardrail Constraints:** Explicitly forbids inventing pricing commitments or unverified delivery guarantees, and requests strict JSON output (`suggested_reply`, `project_brief`, `discovery_questions`).
- **Graceful Degradation:** Any timeout, network failure, or invalid JSON automatically falls back to the deterministic template engine (`Template Engine (Zero-API)`), ensuring 100% uptime.

---

## 8. Lead-Scoring Algorithm (`src/lead_scoring.py`)

Each inquiry receives a normalized score in $[0, 100]$:

$$\text{Score} = 0.30\,B + 0.25\,T + 0.25\,R + 0.20\,S$$

Where:
- **$B$ (Budget Readiness, 0–100):** Enterprise ($\ge \$25\text{k}$ or INR equivalent) = `100`; Mid-Market ($\ge \$12\text{k}$) = `85`; SMB ($\ge \$5\text{k}$) = `65`; Unspecified = `35` (neutral baseline pending discovery); Micro ($< \$5\text{k}$) = `25`.
- **$T$ (Timeline Urgency, 0–100):** $\le 21$ days / ASAP = `98`; $\le 45$ days = `90`; $\le 90$ days = `70`; $> 90$ days / Unspecified = `45`; Flexible/Exploring = `35`.
- **$R$ (Requirement Clarity, 0–100):** Combines message length baseline, detected tech stack mentions, clarity indicators (integration needs, deliverables, compliance/scale constraints), and joint budget+timeline specification.
- **$S$ (Service Fit, 0–100):** Scaled by ML classifier confidence plus multi-service overlap across Cynbit's 4 core pillars (`General / Out-of-Scope` is fixed at `10`).

**Priority Bands & Guardrails:**
- `75–100` → **High** (24h discovery outreach + team routing)
- `45–74` → **Medium** (qualification follow-up)
- `0–44` → **Low** (automated nurture or triage)
- **Non-Sales Cap:** `General / Out-of-Scope` or spam-flagged leads are capped at `28.0` (`Low`) regardless of numbers in the message.

*Note: Weights are exposed as configurable sliders in the Streamlit sidebar and must be calibrated against historical Cynbit conversion data before production rollout.*

---

## 9. Implementation Details & Repository Structure

```text
cynbit-leadiq/
├── app.py                          # 5-screen Streamlit dashboard & human review UI
├── requirements.txt                # Reproducible Python dependencies
├── README.md                       # Setup, architecture, and deployment guide
├── .streamlit/config.toml          # Streamlit dark-theme UI configuration
├── src/
│   ├── preprocessing.py            # Input validation & deterministic normalization
│   ├── extraction.py               # Industry, USD/INR budget, timeline, stack, spam extraction
│   ├── classification.py           # TF-IDF + LogisticRegression + semantic pillar alignment
│   ├── lead_scoring.py             # Configurable weighted scoring, routing & review flags
│   ├── response_generator.py       # Zero-API template NLG + optional OpenAI/Gemini JSON LLM
│   ├── pipeline.py                 # End-to-end LeadIQPipeline orchestrator with timing
│   └── database.py                 # SQLite persistence & human correction rate tracking
├── models/
│   ├── model_training.py           # Training & held-out benchmark evaluation script
│   ├── lead_classifier.joblib      # Persisted Scikit-learn artifact
│   └── evaluation_metrics.json     # Observed evaluation metrics
├── data/
│   ├── build_datasets.py           # Deterministic synthetic dataset generator
│   ├── sample_leads.csv            # 100 labelled training inquiries
│   └── eval_leads.csv              # 35 held-out evaluation inquiries
├── reports/
│   ├── AI_Opportunity_Report.md
│   └── Technical_Approach_Report.md
└── tests/
    ├── test_classification.py
    └── test_scoring.py
```

---

## 10. Testing and Evaluation

All metrics below were measured directly by running `python models/model_training.py` on the **35 held-out synthetic inquiries** in `data/eval_leads.csv` (trained on `100` inquiries in `data/sample_leads.csv`), saved in `models/evaluation_metrics.json`.

### 10.1 Service Classification Metrics
- **Overall Accuracy:** **94.29%** (`33 / 35`)
- **Macro F1-Score:** **0.9491**
- **Weighted F1-Score:** **0.9440**

| Category | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `AI & Autonomous Agents` | 1.0000 | 0.9000 | 0.9474 | 10 |
| `Full-Stack Software` | 0.8000 | 1.0000 | 0.8889 | 8 |
| `Cloud & DevOps` | 1.0000 | 1.0000 | 1.0000 | 7 |
| `Growth & Technical SEO` | 1.0000 | 0.8333 | 0.9091 | 6 |
| `General / Out-of-Scope` | 1.0000 | 1.0000 | 1.0000 | 4 |

### 10.2 Information Extraction & Latency Metrics
| Metric | Observed Result | Notes |
| :--- | :---: | :--- |
| **Budget Detection (Precision / Recall / F1)** | **1.0000 / 1.0000 / 1.0000** | Evaluated on 28 positive budget inquiries (USD & INR Lakhs) |
| **Timeline Detection (Precision / Recall / F1)** | **0.9655 / 1.0000 / 0.9825** | Evaluated on 28 positive timeline inquiries |
| **Industry Vertical Accuracy** | **88.57%** (`31 / 35`) | Remaining 4 had no vertical keyword in message body (only in company name) |
| **Priority Agreement vs. Heuristic Hint** | **68.57%** (`Macro F1: 0.6222`) | Reflects uncalibrated initial scoring weights on INR 7–8L mid-market boundary leads |
| **End-to-End Processing Latency** | **6.80 ms mean** (`7.21 ms` p95, `29.18 ms` max) | Excludes optional external LLM API calls |
| **Human Correction Rate** | Tracked live in SQLite `review_logs` | Updated automatically when reviewers override category or priority in UI |

### 10.3 Error Analysis
Two held-out inquiries were misclassified on primary category:
1. **`EVL-031` (`MediCloud Connect`):** *"We are launching a digital clinic platform that needs patient booking web pages, automated WhatsApp reminders, and scalable cloud hosting."*  
   - **True:** `AI & Autonomous Agents` | **Predicted:** `Full-Stack Software` (Confidence: `0.3199`)  
   - **Root Cause & Mitigation:** Strong web-portal phrasing (`clinic platform`, `booking web pages`) outweighed `automated WhatsApp reminders`. Crucially, the low confidence (`0.3199 < 0.55`) automatically triggered `needs_human_review = True`, and multi-service extraction still surfaced all three pillars (`Full-Stack`, `AI`, `Cloud`).
2. **`EVL-035` (`LawPortal`):** *"Our legal marketplace web app is built in Next.js, and we need better Google indexing plus structured schema markup..."*  
   - **True:** `Growth & Technical SEO` | **Predicted:** `Full-Stack Software` (Confidence: `0.2955`)  
   - **Root Cause & Mitigation:** Tech-stack tokens (`marketplace`, `web app`, `Next.js`) pulled the linear classifier toward software development despite the user asking for indexing/schema. Confidence (`0.2955 < 0.55`) again flagged the lead for human verification.

---

## 11. Production Deployment Strategy

1. **Application Hosting:** Deploy `app.py` to Streamlit Cloud (for PoC/internal pilot) or containerize via Docker on AWS ECS / Cloud Run behind SSO authentication.
2. **API Separation:** Extract `LeadIQPipeline` behind a FastAPI microservice (`POST /v1/leads/analyze`) triggered asynchronously by website webhooks (Typeform/Webflow) and Gmail/IMAP ingestion workers.
3. **Database Upgrade:** Swap SQLite in `src/database.py` for managed PostgreSQL (RDS / Supabase) with Alembic migrations.
4. **CRM Sync:** Push approved High/Medium leads via HubSpot or Salesforce REST webhooks after human sign-off.
5. **Monitoring & Retraining:** Log `review_logs` human correction rate weekly; when corrections exceed 10% or new service lines launch, export verified records to retrain the classifier.

---

## 12. Security and Privacy

- **Zero Secrets in Repository:** API keys (`OPENAI_API_KEY`, `GEMINI_API_KEY`) are supplied only via environment variables, `.streamlit/secrets.toml` (gitignored), or ephemeral session password fields.
- **Synthetic Data Only:** All training, evaluation, and seeded leads are synthetic; no real client PII is stored in Git.
- **PII Redaction Readiness:** In production, email/phone regex hooks in `src/preprocessing.py` enable PII masking before sending inquiry bodies to third-party LLM endpoints.
- **Human-in-the-Loop Gate:** Automated emails are saved as editable drafts—never sent autonomously without human approval.

---

## 13. Future Enhancements

1. **Company Domain & LinkedIn Enrichment:** Look up sender domain metadata to resolve implicit industry verticals (addressing the 4 implicit-vertical cases observed in Section 10.2).
2. **Dense Embedding Classifier:** Upgrade or ensemble TF-IDF with lightweight sentence embeddings (`all-MiniLM-L6-v2`) once training volume grows past 500+ real historical inquiries.
3. **Weight Calibration via Logistic Regression on Win/Loss:** Fit scoring weights $(w_B, w_T, w_R, w_S)$ empirically against closed-won CRM outcomes.
4. **Two-Way HubSpot / Slack Bot Integration:** Post high-priority project briefs directly into `#sales-triage` Slack channels with interactive Approve/Override buttons.
