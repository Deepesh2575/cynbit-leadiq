"""Hybrid ML + prototype similarity lead classification for Cynbit LeadIQ."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import Pipeline

from src.extraction import ExtractedLead
from src.preprocessing import normalize_for_model

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_TRAIN_CSV = ROOT_DIR / "data" / "sample_leads.csv"
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "lead_classifier.joblib"

# Service-pillar semantic descriptions used as interpretable similarity anchors.
PILLAR_DESCRIPTIONS: dict[str, str] = {
    "AI & Autonomous Agents": (
        "autonomous ai agent llm integration rag knowledge assistant chatbot "
        "whatsapp voice triage cognitive document extraction workflow automation"
    ),
    "Full-Stack Software": (
        "custom web application saas portal react nextjs fastapi django "
        "postgresql rest api dashboard marketplace billing backend frontend"
    ),
    "Cloud & DevOps": (
        "aws gcp azure cloud architecture kubernetes docker terraform cicd "
        "autoscaling migration security vpc monitoring grafana prometheus"
    ),
    "Growth & Technical SEO": (
        "technical seo audit core web vitals schema markup json-ld indexing "
        "crawl optimization sitemap programmatic seo conversion rate analytics"
    ),
    "General / Out-of-Scope": (
        "internship job application resume backlink spam testing form "
        "office supplies catering non-technical general question"
    ),
}


@dataclass
class ClassificationResult:
    """Output of the hybrid ML + service-mapping classifier."""

    primary_category: str
    lead_label: str
    confidence: float
    class_probabilities: dict[str, float]
    semantic_scores: dict[str, float]
    all_required_services: list[str]


class LeadClassifier:
    """TF-IDF + LogisticRegression classifier with semantic pillar alignment."""

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        self.pipeline: Pipeline | None = None
        self.prototype_vectorizer: TfidfVectorizer | None = None
        self.prototype_matrix = None
        self.prototype_labels: list[str] = list(PILLAR_DESCRIPTIONS.keys())

    def fit(self, texts: list[str], labels: list[str]) -> "LeadClassifier":
        """Train TF-IDF + LogisticRegression pipeline on normalized inquiry texts."""
        normalized_texts = [normalize_for_model(t)[0] for t in texts]
        self.pipeline = Pipeline(
            steps=[
                (
                    "tfidf",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        min_df=1,
                        max_features=4000,
                        sublinear_tf=True,
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        C=2.5,
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        )
        self.pipeline.fit(normalized_texts, labels)

        # Fit lightweight prototype similarity index for semantic cross-checking
        self.prototype_vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        proto_corpus = [normalize_for_model(desc)[0] for desc in PILLAR_DESCRIPTIONS.values()]
        self.prototype_matrix = self.prototype_vectorizer.fit_transform(proto_corpus)
        return self

    def train_from_csv(self, csv_path: Path = DEFAULT_TRAIN_CSV) -> "LeadClassifier":
        """Load labelled synthetic leads CSV, train classifier, and persist artifact."""
        texts: list[str] = []
        labels: list[str] = []
        with Path(csv_path).open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                texts.append(row["inquiry"])
                labels.append(row["category"])
        self.fit(texts, labels)
        self.save()
        return self

    def save(self) -> None:
        """Persist trained pipeline and prototype index to disk."""
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "pipeline": self.pipeline,
                "prototype_vectorizer": self.prototype_vectorizer,
                "prototype_matrix": self.prototype_matrix,
                "prototype_labels": self.prototype_labels,
            },
            self.model_path,
        )

    def load_or_train(self, train_csv: Path = DEFAULT_TRAIN_CSV) -> "LeadClassifier":
        """Load persisted model if available; otherwise train cleanly from CSV."""
        if self.model_path.exists():
            bundle = joblib.load(self.model_path)
            self.pipeline = bundle["pipeline"]
            self.prototype_vectorizer = bundle["prototype_vectorizer"]
            self.prototype_matrix = bundle["prototype_matrix"]
            self.prototype_labels = bundle["prototype_labels"]
            return self
        return self.train_from_csv(train_csv)

    def predict(self, raw_text: str, extracted: ExtractedLead | None = None) -> ClassificationResult:
        """Classify an inquiry and synthesize a business-friendly multi-service label."""
        if self.pipeline is None:
            self.load_or_train()

        norm_text, _ = normalize_for_model(raw_text)
        probs = self.pipeline.predict_proba([norm_text])[0]
        classes = list(self.pipeline.classes_)
        prob_map = {cls: round(float(p), 4) for cls, p in zip(classes, probs)}

        # Compute prototype cosine similarity for secondary explainability
        semantic_scores: dict[str, float] = {}
        if self.prototype_vectorizer is not None and self.prototype_matrix is not None:
            vec = self.prototype_vectorizer.transform([norm_text])
            sims = cosine_similarity(vec, self.prototype_matrix)[0]
            semantic_scores = {
                lbl: round(float(score), 4) for lbl, score in zip(self.prototype_labels, sims)
            }

        # Deterministic safeguard: strong spam/non-lead flags override ambiguous ML predictions
        if extracted and extracted.spam_flags:
            primary = "General / Out-of-Scope"
            confidence = max(prob_map.get(primary, 0.0), 0.88)
        else:
            primary = max(prob_map, key=prob_map.get)
            confidence = prob_map[primary]

        all_services = _merge_required_services(primary, prob_map, extracted)
        lead_label = _format_lead_label(primary, all_services, extracted)

        return ClassificationResult(
            primary_category=primary,
            lead_label=lead_label,
            confidence=round(confidence, 4),
            class_probabilities=dict(sorted(prob_map.items(), key=lambda kv: kv[1], reverse=True)),
            semantic_scores=semantic_scores,
            all_required_services=all_services,
        )


def _merge_required_services(
    primary: str,
    prob_map: dict[str, float],
    extracted: ExtractedLead | None,
) -> list[str]:
    if primary == "General / Out-of-Scope":
        return ["Out-of-Scope / Triage"]

    services: list[str] = [primary]
    if extracted:
        for svc in extracted.required_services:
            if svc not in services:
                services.append(svc)
    for cls, prob in prob_map.items():
        if cls != "General / Out-of-Scope" and prob >= 0.28 and cls not in services:
            services.append(cls)
    return services


def _format_lead_label(
    primary: str,
    services: list[str],
    extracted: ExtractedLead | None,
) -> str:
    if primary == "General / Out-of-Scope":
        return "Non-Sales / Out-of-Scope"
    has_saas = extracted is not None and (
        "SaaS" in " ".join(extracted.tech_stack_mentions)
        or extracted.industry == "SaaS/Tech"
        or "Full-Stack Software" in services
    )
    if primary == "AI & Autonomous Agents" and has_saas:
        return "AI + SaaS"
    if len(services) > 1:
        short = {
            "AI & Autonomous Agents": "AI",
            "Full-Stack Software": "Web/App",
            "Cloud & DevOps": "Cloud",
            "Growth & Technical SEO": "SEO",
        }
        tags = [short.get(s, s) for s in services[:3]]
        return " + ".join(tags)
    return primary
