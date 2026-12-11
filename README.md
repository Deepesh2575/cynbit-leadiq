# Cynbit LeadIQ — AI-Powered Lead Intelligence & Project Discovery System

**Cynbit LeadIQ** is a hybrid AI/ML proof-of-concept built for **Cynbit Technologies** (`cynbit.in`). It transforms unstructured inbound customer inquiries (website contact forms, emails, SaaS inquiries, referrals) into structured lead profiles, explainable priority scores, team routing decisions, tailored outreach replies, and internal technical discovery briefs.

> **Disclaimer:** All sample, training, evaluation, and seeded database records in this repository are synthetic. Priority scores are transparent prototype heuristics intended to be calibrated against historical CRM conversion outcomes before production use.

---

## Key Capabilities

1. **Input Validation & Preprocessing (`src/preprocessing.py`):** Validates inquiry length/quality, extracts emails/URLs, and normalizes domain terms (`Next.js`, `CI/CD`, `e-commerce`).
2. **Structured Entity Extraction (`src/extraction.py`):** Extracts industry vertical, USD & INR (`Lakhs`/`Crores`) budgets, timelines and urgency levels, tech stack mentions, requirement clarity signals, and spam/non-sales flags.
3. **Hybrid ML + Semantic Classification (`src/classification.py`):** Uses a `TF-IDF + LogisticRegression` classifier paired with prototype cosine similarity and multi-service detection across Cynbit's core pillars:
   - `AI & Autonomous Agents`
   - `Full-Stack Software`
   - `Cloud & DevOps`
   - `Growth & Technical SEO`
   - `General / Out-of-Scope`
4. **Explainable Lead Scoring & Routing (`src/lead_scoring.py`):** Computes a configurable weighted score:
   $$\text{Score} = 0.30\,B + 0.25\,T + 0.25\,R + 0.20\,S$$
   assigning `High` (75–100), `Medium` (45–74), or `Low` (0–44) priority, routing to the matching engineering team, and flagging low-confidence (`< 0.55`) or ambiguous leads for human verification.
5. **Hybrid Response & Project Brief Studio (`src/response_generator.py`):** Works **100% offline/free** via a contextual template engine (`Template Engine (Zero-API)`), and optionally upgrades to **OpenAI** (`gpt-4o-mini`) or **Google Gemini** (`gemini-2.0-flash`) when an API key is provided.
6. **SQLite Persistence & Human-in-the-Loop Review (`src/database.py`):** Persists leads, supports search/filter/CSV export, and logs reviewer approvals and overrides to measure the **Human Correction Rate**.
7. **5-Screen Streamlit Dashboard (`app.py`):**
   - **Overview Dashboard** (KPIs, priority & category charts, industry breakdown)
   - **AI Inquiry Analyzer** (interactive live analysis + preset examples)
   - **Lead Management & Review** (search, filter, human verification workflow, CSV export)
   - **Response & Brief Studio** (edit/approve drafts, regenerate with LLM, download `.md` briefs)
   - **Model Evaluation & Architecture** (confusion matrix, per-class metrics, latency, error analysis)

---

## Measured Benchmark Results (Held-Out Synthetic Set, `n = 35`)

Reproducible via `python models/model_training.py`:
- **Service Classification Accuracy:** **94.29%** (`33/35`) | **Macro F1:** **0.9491**
- **Budget Extraction F1:** **1.0000** (`Precision: 1.00`, `Recall: 1.00`)
- **Timeline Extraction F1:** **0.9825** (`Precision: 0.9655`, `Recall: 1.00`)
- **Industry Vertical Accuracy:** **88.57%** (`31/35`)
- **End-to-End Pipeline Latency:** **6.80 ms** mean (`7.21 ms` p95)

---

## Local Setup & Execution

### 1. Create a Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. (Optional) Re-train & Benchmark the Classifier
Pre-trained artifacts (`models/lead_classifier.joblib` and `models/evaluation_metrics.json`) are already included. To re-run training and evaluation:
```bash
python models/model_training.py
```

### 3. Run Unit Tests
```bash
pytest -v
```

### 4. Launch the Streamlit Dashboard
```bash
streamlit run app.py
```
Then open `http://localhost:8501` in your browser.

### Optional Live LLM Configuration
By default, **Cynbit LeadIQ** runs with zero API keys using its deterministic NLG engine. To enable optional LLM-enhanced replies and briefs, either set `OPENAI_API_KEY` or `GEMINI_API_KEY` in your environment / `.streamlit/secrets.toml`, or paste a session-only key in the Streamlit sidebar.

---

## Deliverables Included
- **AI Opportunity Report:** [reports/AI_Opportunity_Report.md](reports/AI_Opportunity_Report.md)
- **Technical Approach Report:** [reports/Technical_Approach_Report.md](reports/Technical_Approach_Report.md)
- **Working PoC Application:** [app.py](app.py) and [src/](src/)
- **Automated Tests:** [tests/test_classification.py](tests/test_classification.py) and [tests/test_scoring.py](tests/test_scoring.py)
