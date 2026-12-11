"""Train LeadClassifier and run reproducible evaluation on held-out synthetic inquiries."""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.classification import LeadClassifier, PILLAR_DESCRIPTIONS  # noqa: E402
from src.extraction import extract_lead_entities  # noqa: E402
from src.lead_scoring import score_lead  # noqa: E402
from src.preprocessing import preprocess_inquiry  # noqa: E402

TRAIN_CSV = ROOT_DIR / "data" / "sample_leads.csv"
EVAL_CSV = ROOT_DIR / "data" / "eval_leads.csv"
METRICS_JSON = ROOT_DIR / "models" / "evaluation_metrics.json"


def _binary_prf(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "support_positive": sum(y_true),
    }


def train_and_evaluate() -> dict:
    """Train classifier on sample_leads.csv and benchmark end-to-end on eval_leads.csv."""
    clf = LeadClassifier().train_from_csv(TRAIN_CSV)

    labels_order = list(PILLAR_DESCRIPTIONS.keys())
    y_true_cat: list[str] = []
    y_pred_cat: list[str] = []

    y_true_ind: list[str] = []
    y_pred_ind: list[str] = []

    y_true_budget: list[int] = []
    y_pred_budget: list[int] = []

    y_true_timeline: list[int] = []
    y_pred_timeline: list[int] = []

    y_true_priority: list[str] = []
    y_pred_priority: list[str] = []

    latencies_ms: list[float] = []
    misclassified: list[dict] = []

    with EVAL_CSV.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    for row in rows:
        t0 = time.perf_counter()
        prep = preprocess_inquiry(row["inquiry"])
        ext = extract_lead_entities(prep)
        pred = clf.predict(prep.cleaned_text, extracted=ext)
        scr = score_lead(pred, ext, prep.word_count)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        y_true_cat.append(row["category"])
        y_pred_cat.append(pred.primary_category)

        y_true_ind.append(row["industry"])
        y_pred_ind.append(ext.industry)

        y_true_budget.append(int(row["budget_present"]))
        y_pred_budget.append(1 if ext.budget_usd_est is not None else 0)

        y_true_timeline.append(int(row["timeline_present"]))
        y_pred_timeline.append(1 if ext.timeline_raw != "Not specified" else 0)

        y_true_priority.append(row["priority_hint"])
        y_pred_priority.append(scr.priority_tier)

        if pred.primary_category != row["category"]:
            misclassified.append(
                {
                    "lead_id": row["lead_id"],
                    "company_name": row["company_name"],
                    "true_category": row["category"],
                    "predicted_category": pred.primary_category,
                    "confidence": pred.confidence,
                    "inquiry": row["inquiry"],
                }
            )

    acc = accuracy_score(y_true_cat, y_pred_cat)
    macro_f1 = f1_score(y_true_cat, y_pred_cat, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true_cat, y_pred_cat, average="weighted", zero_division=0)
    cls_report = classification_report(
        y_true_cat, y_pred_cat, labels=labels_order, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true_cat, y_pred_cat, labels=labels_order).tolist()

    ind_acc = accuracy_score(y_true_ind, y_pred_ind)
    pri_acc = accuracy_score(y_true_priority, y_pred_priority)
    pri_macro_f1 = f1_score(y_true_priority, y_pred_priority, average="macro", zero_division=0)

    metrics = {
        "train_samples": sum(1 for _ in TRAIN_CSV.open("r", encoding="utf-8")) - 1,
        "eval_samples": len(rows),
        "classification": {
            "accuracy": round(float(acc), 4),
            "macro_f1": round(float(macro_f1), 4),
            "weighted_f1": round(float(weighted_f1), 4),
            "labels": labels_order,
            "confusion_matrix": cm,
            "per_class": {
                k: {
                    "precision": round(v["precision"], 4),
                    "recall": round(v["recall"], 4),
                    "f1": round(v["f1-score"], 4),
                    "support": int(v["support"]),
                }
                for k, v in cls_report.items()
                if k in labels_order
            },
            "misclassified_examples": misclassified,
        },
        "extraction": {
            "industry_accuracy": round(float(ind_acc), 4),
            "budget_detection": _binary_prf(y_true_budget, y_pred_budget),
            "timeline_detection": _binary_prf(y_true_timeline, y_pred_timeline),
        },
        "scoring": {
            "priority_agreement_accuracy": round(float(pri_acc), 4),
            "priority_macro_f1": round(float(pri_macro_f1), 4),
        },
        "latency_ms": {
            "mean": round(sum(latencies_ms) / len(latencies_ms), 2),
            "p95": round(sorted(latencies_ms)[int(0.95 * len(latencies_ms)) - 1], 2),
            "max": round(max(latencies_ms), 2),
        },
    }

    METRICS_JSON.parent.mkdir(parents=True, exist_ok=True)
    METRICS_JSON.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    results = train_and_evaluate()
    print(json.dumps(results, indent=2))
