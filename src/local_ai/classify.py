"""Hybrid document classification."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Mapping, Sequence

from .embeddings import SupportsEncode, cosine_similarity
from .ingest import text_quality_score


CLASS_LABELS = ("Invoice", "Resume", "Utility Bill")

CLASS_PROTOTYPES: dict[str, str] = {
    "Invoice": (
        "Invoice with invoice number, issue date, company name, billing details, subtotal, total amount, "
        "payment terms, and due date."
    ),
    "Resume": (
        "Professional resume or curriculum vitae containing a person's name, email, phone number, skills, "
        "experience, education, and employment history."
    ),
    "Utility Bill": (
        "Utility bill or statement with account number, service address, billing period, energy usage in kwh, "
        "meter readings, amount due, and payment due date."
    ),
}

RULE_PATTERNS: dict[str, Sequence[tuple[re.Pattern[str], float]]] = {
    "Invoice": (
        (re.compile(r"\binvoice\b", re.IGNORECASE), 0.30),
        (re.compile(r"\binvoice\s*(?:number|no\.?|#)\b", re.IGNORECASE), 0.25),
        (re.compile(r"\bsubtotal\b", re.IGNORECASE), 0.10),
        (re.compile(r"\bbill to\b", re.IGNORECASE), 0.10),
        (re.compile(r"\bpayment terms\b", re.IGNORECASE), 0.10),
        (re.compile(r"\btotal(?: amount)?\b", re.IGNORECASE), 0.15),
        (re.compile(r"\bdue date\b", re.IGNORECASE), 0.10),
    ),
    "Resume": (
        (re.compile(r"\b(resume|curriculum vitae|cv)\b", re.IGNORECASE), 0.20),
        (re.compile(r"\b(experience|work experience|employment history)\b", re.IGNORECASE), 0.20),
        (re.compile(r"\b(education|qualifications)\b", re.IGNORECASE), 0.15),
        (re.compile(r"\b(skills|technical skills|core competencies)\b", re.IGNORECASE), 0.15),
        (re.compile(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", re.IGNORECASE), 0.15),
        (re.compile(r"(?:\+?\d[\d(). -]{7,}\d)"), 0.15),
    ),
    "Utility Bill": (
        (re.compile(r"\butility\b", re.IGNORECASE), 0.15),
        (re.compile(r"\b(account|acct)\s*(?:number|no\.?|#)\b", re.IGNORECASE), 0.20),
        (re.compile(r"\bservice address\b", re.IGNORECASE), 0.10),
        (re.compile(r"\bmeter(?: reading)?\b", re.IGNORECASE), 0.10),
        (re.compile(r"\bbilling period\b", re.IGNORECASE), 0.10),
        (re.compile(r"\b(?:usage|energy use|electric usage)\b", re.IGNORECASE), 0.10),
        (re.compile(r"\bkwh\b", re.IGNORECASE), 0.20),
        (re.compile(r"\bamount due\b", re.IGNORECASE), 0.05),
    ),
}


@dataclass(slots=True)
class ClassificationResult:
    """Structured output from the classifier."""

    label: str
    confidence: float
    rule_scores: dict[str, float]
    embedding_scores: dict[str, float]
    combined_scores: dict[str, float]


def classify_document(
    text: str,
    embedder: SupportsEncode | None = None,
) -> ClassificationResult:
    """Classify a document into one of the required assessment labels."""

    quality = text_quality_score(text)
    if quality < 0.2 or len(text.strip()) < 20:
        return ClassificationResult(
            label="Unclassifiable",
            confidence=1.0 - quality,
            rule_scores={label: 0.0 for label in CLASS_LABELS},
            embedding_scores={label: 0.0 for label in CLASS_LABELS},
            combined_scores={label: 0.0 for label in CLASS_LABELS},
        )

    rule_scores = score_with_rules(text)
    embedding_scores = score_with_embeddings(text, embedder) if embedder is not None else {label: 0.0 for label in CLASS_LABELS}
    combined_scores = combine_scores(rule_scores, embedding_scores)

    best_label = max(CLASS_LABELS, key=lambda label: combined_scores[label])
    best_score = combined_scores[best_label]
    sorted_scores = sorted(combined_scores.values(), reverse=True)
    runner_up = sorted_scores[1] if len(sorted_scores) > 1 else 0.0

    if best_score < 0.32:
        label = "Other" if quality >= 0.35 else "Unclassifiable"
        confidence = 1.0 - best_score
    elif best_score - runner_up < 0.05 and best_score < 0.55:
        label = "Other"
        confidence = best_score
    else:
        label = best_label
        confidence = best_score

    return ClassificationResult(
        label=label,
        confidence=round(confidence, 4),
        rule_scores=rule_scores,
        embedding_scores=embedding_scores,
        combined_scores=combined_scores,
    )


def score_with_rules(text: str) -> dict[str, float]:
    """Score each class using deterministic regex-based rules."""

    scores: dict[str, float] = {}
    for label, patterns in RULE_PATTERNS.items():
        score = 0.0
        for pattern, weight in patterns:
            if pattern.search(text):
                score += weight
        scores[label] = min(score, 1.0)
    return scores


def score_with_embeddings(
    text: str,
    embedder: SupportsEncode,
) -> dict[str, float]:
    """Score each class by similarity to short prototype descriptions."""

    summary = summarize_text(text)
    prototype_texts = [CLASS_PROTOTYPES[label] for label in CLASS_LABELS]
    vectors = embedder.encode([summary, *prototype_texts])
    document_vector = vectors[0]
    scores: dict[str, float] = {}
    for index, label in enumerate(CLASS_LABELS, start=1):
        similarity = cosine_similarity(document_vector, vectors[index])
        scores[label] = max(0.0, min(1.0, (similarity + 1.0) / 2.0))
    return scores


def combine_scores(
    rule_scores: Mapping[str, float],
    embedding_scores: Mapping[str, float],
    rule_weight: float = 0.65,
    embedding_weight: float = 0.35,
) -> dict[str, float]:
    """Blend deterministic and semantic class scores."""

    combined: dict[str, float] = {}
    for label in CLASS_LABELS:
        combined[label] = round(
            (rule_scores.get(label, 0.0) * rule_weight) + (embedding_scores.get(label, 0.0) * embedding_weight),
            4,
        )
    return combined


def summarize_text(text: str, max_chars: int = 1600) -> str:
    """Truncate text to a stable summary for embedding-based comparison."""

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    summary = "\n".join(lines[:40]).strip()
    if len(summary) <= max_chars:
        return summary
    return summary[:max_chars]
