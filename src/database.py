"""SQLite persistence and human-in-the-loop review tracking for Cynbit LeadIQ."""

from __future__ import annotations

import csv
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.pipeline import LeadAnalysisOutput, LeadIQPipeline

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = ROOT_DIR / "data" / "leadiq.db"


class LeadDatabase:
    """Thread-safe SQLite store for analyzed leads and human review audit logs."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS leads (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    source_channel TEXT NOT NULL,
                    company_name TEXT NOT NULL,
                    contact_name TEXT NOT NULL,
                    raw_inquiry TEXT NOT NULL,
                    primary_category TEXT NOT NULL,
                    lead_label TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    required_services_json TEXT NOT NULL,
                    industry TEXT NOT NULL,
                    budget_raw TEXT NOT NULL,
                    budget_tier TEXT NOT NULL,
                    timeline_raw TEXT NOT NULL,
                    timeline_days INTEGER,
                    urgency_level TEXT NOT NULL,
                    tech_stack_json TEXT NOT NULL,
                    score_total REAL NOT NULL,
                    score_b REAL NOT NULL,
                    score_t REAL NOT NULL,
                    score_r REAL NOT NULL,
                    score_s REAL NOT NULL,
                    priority_tier TEXT NOT NULL,
                    estimated_complexity TEXT NOT NULL,
                    assigned_team TEXT NOT NULL,
                    next_action TEXT NOT NULL,
                    needs_review INTEGER NOT NULL,
                    review_reason TEXT,
                    human_status TEXT NOT NULL DEFAULT 'Pending Review',
                    human_corrected_category TEXT,
                    human_corrected_priority TEXT,
                    human_notes TEXT,
                    suggested_reply TEXT NOT NULL,
                    project_brief TEXT NOT NULL,
                    discovery_questions_json TEXT NOT NULL,
                    generation_mode TEXT NOT NULL,
                    latency_ms REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS review_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    lead_id INTEGER NOT NULL,
                    reviewed_at TEXT NOT NULL,
                    reviewer_action TEXT NOT NULL,
                    was_corrected INTEGER NOT NULL,
                    notes TEXT,
                    FOREIGN KEY (lead_id) REFERENCES leads (id)
                )
                """
            )

    def insert_lead(
        self,
        source_channel: str,
        company_name: str,
        contact_name: str,
        analysis: LeadAnalysisOutput,
    ) -> int:
        """Persist a newly analyzed inquiry and return its SQLite row ID."""
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        ext = analysis.extracted
        clf = analysis.classification
        scr = analysis.scoring
        gen = analysis.generated

        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO leads (
                    created_at, source_channel, company_name, contact_name, raw_inquiry,
                    primary_category, lead_label, confidence, required_services_json,
                    industry, budget_raw, budget_tier, timeline_raw, timeline_days,
                    urgency_level, tech_stack_json, score_total, score_b, score_t,
                    score_r, score_s, priority_tier, estimated_complexity, assigned_team,
                    next_action, needs_review, review_reason, human_status,
                    suggested_reply, project_brief, discovery_questions_json,
                    generation_mode, latency_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_iso,
                    source_channel,
                    company_name or "Unknown",
                    contact_name or "Unknown",
                    analysis.preprocessed.cleaned_text,
                    clf.primary_category,
                    clf.lead_label,
                    clf.confidence,
                    json.dumps(clf.all_required_services),
                    ext.industry,
                    ext.budget_raw,
                    ext.budget_tier,
                    ext.timeline_raw,
                    ext.timeline_days,
                    ext.urgency_level,
                    json.dumps(ext.tech_stack_mentions),
                    scr.total_score,
                    scr.budget_score,
                    scr.timeline_score,
                    scr.clarity_score,
                    scr.service_fit_score,
                    scr.priority_tier,
                    scr.estimated_complexity,
                    scr.assigned_team,
                    scr.recommended_next_action,
                    1 if scr.needs_human_review else 0,
                    scr.review_reason,
                    "Needs Verification" if scr.needs_human_review else "Pending Review",
                    gen.suggested_reply,
                    gen.project_brief,
                    json.dumps(gen.discovery_questions),
                    gen.generation_mode,
                    analysis.latency_ms,
                ),
            )
            return int(cursor.lastrowid)

    def fetch_leads(
        self,
        priority_filter: str | None = None,
        category_filter: str | None = None,
        search_query: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query stored leads with optional priority, category, and text search filters."""
        clauses: list[str] = []
        params: list[Any] = []
        if priority_filter and priority_filter != "All":
            clauses.append("priority_tier = ?")
            params.append(priority_filter)
        if category_filter and category_filter != "All":
            clauses.append("primary_category = ?")
            params.append(category_filter)
        if search_query and search_query.strip():
            q = f"%{search_query.strip()}%"
            clauses.append("(company_name LIKE ? OR contact_name LIKE ? OR raw_inquiry LIKE ? OR industry LIKE ?)")
            params.extend([q, q, q, q])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM leads {where_sql} ORDER BY id DESC"

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def get_lead(self, lead_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM leads WHERE id = ?", (lead_id,)).fetchone()
            return self._row_to_dict(row) if row else None

    def record_human_review(
        self,
        lead_id: int,
        status: str,
        corrected_category: str | None = None,
        corrected_priority: str | None = None,
        edited_reply: str | None = None,
        notes: str | None = None,
    ) -> None:
        """Save human reviewer approval/override and log whether AI output was corrected."""
        lead = self.get_lead(lead_id)
        if not lead:
            return

        was_corrected = int(
            (corrected_category is not None and corrected_category != lead["primary_category"])
            or (corrected_priority is not None and corrected_priority != lead["priority_tier"])
        )
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

        with self._connect() as conn:
            conn.execute(
                """
                UPDATE leads
                SET human_status = ?,
                    human_corrected_category = ?,
                    human_corrected_priority = ?,
                    human_notes = ?,
                    suggested_reply = COALESCE(?, suggested_reply),
                    needs_review = 0
                WHERE id = ?
                """,
                (status, corrected_category, corrected_priority, notes, edited_reply, lead_id),
            )
            conn.execute(
                """
                INSERT INTO review_logs (lead_id, reviewed_at, reviewer_action, was_corrected, notes)
                VALUES (?, ?, ?, ?, ?)
                """,
                (lead_id, now_iso, status, was_corrected, notes),
            )

    def get_review_metrics(self) -> dict[str, Any]:
        """Compute total reviewed leads and observed human correction rate."""
        with self._connect() as conn:
            total_leads = conn.execute("SELECT COUNT(*) FROM leads").fetchone()[0]
            reviewed = conn.execute("SELECT COUNT(*) FROM review_logs").fetchone()[0]
            corrected = conn.execute("SELECT COUNT(*) FROM review_logs WHERE was_corrected = 1").fetchone()[0]
            correction_rate = round((corrected / reviewed) * 100.0, 1) if reviewed > 0 else 0.0
            return {
                "total_leads": total_leads,
                "reviewed_count": reviewed,
                "corrected_count": corrected,
                "correction_rate_pct": correction_rate,
            }

    def seed_initial_leads(self, pipeline: LeadIQPipeline, csv_path: Path, limit: int = 18) -> int:
        """Populate initial synthetic leads on first run so the dashboard is ready immediately."""
        with self._connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM leads").fetchone()[0]
        if count > 0 or not Path(csv_path).exists():
            return 0

        inserted = 0
        with Path(csv_path).open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                if inserted >= limit:
                    break
                analysis = pipeline.analyze(
                    raw_inquiry=row["inquiry"],
                    company_name=row["company_name"],
                    contact_name=row["contact_name"],
                    llm_provider="Template Only (Zero-API)",
                )
                self.insert_lead(
                    source_channel=row["source_channel"],
                    company_name=row["company_name"],
                    contact_name=row["contact_name"],
                    analysis=analysis,
                )
                inserted += 1
        return inserted

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["required_services"] = json.loads(d.pop("required_services_json"))
        d["tech_stack"] = json.loads(d.pop("tech_stack_json"))
        d["discovery_questions"] = json.loads(d.pop("discovery_questions_json"))
        d["needs_review"] = bool(d["needs_review"])
        return d
