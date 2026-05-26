"""Field extraction for the required document classes."""

from __future__ import annotations

from datetime import datetime
import re
from typing import Any


EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
PHONE_RE = re.compile(r"(?:(?:\+?\d{1,3}[ .-]?)?(?:\(?\d{2,4}\)?[ .-]?)?\d[\d ().-]{6,}\d)")
AMOUNT_RE = re.compile(r"(?<!\d)(?:USD|US\$|\$)?\s*([0-9]{1,3}(?:,[0-9]{3})*(?:\.[0-9]{2})|[0-9]+(?:\.[0-9]{2}))")
DATE_VALUE_RE = re.compile(
    r"\b("
    r"\d{4}[-/]\d{1,2}[-/]\d{1,2}|"
    r"\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4}|"
    r"\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\s+\d{4}"
    r")\b",
    re.IGNORECASE,
)


def extract_fields(document_class: str, text: str) -> dict[str, Any]:
    """Return the structured output payload for a classified document."""

    if document_class == "Invoice":
        data = extract_invoice(text)
    elif document_class == "Resume":
        data = extract_resume(text)
    elif document_class == "Utility Bill":
        data = extract_utility_bill(text)
    else:
        data = {}
    return {"class": document_class, **data}


def extract_invoice(text: str) -> dict[str, Any]:
    """Extract invoice fields."""

    return {
        "invoice_number": find_labeled_value(text, ("invoice number", "invoice no", "invoice #", "inv no", "inv #")),
        "date": find_labeled_date(text, ("invoice date", "date", "issue date", "billing date")),
        "company": extract_company_name(text),
        "total_amount": find_labeled_amount(text, ("total amount", "amount due", "balance due", "total")),
    }


def extract_resume(text: str) -> dict[str, Any]:
    """Extract resume fields."""

    return {
        "name": extract_person_name(text),
        "email": first_match(EMAIL_RE, text),
        "phone": first_match(PHONE_RE, text),
        "experience_years": extract_experience_years(text),
    }


def extract_utility_bill(text: str) -> dict[str, Any]:
    """Extract utility-bill fields."""

    return {
        "account_number": find_labeled_value(text, ("account number", "account no", "acct no", "acct #", "customer account")),
        "date": find_labeled_date(text, ("bill date", "statement date", "date", "issue date")),
        "usage_kwh": find_usage_kwh(text),
        "amount_due": find_labeled_amount(text, ("amount due", "current charges", "total due", "balance due")),
    }


def first_match(pattern: re.Pattern[str], text: str) -> str | None:
    """Return the first regex match or ``None``."""

    match = pattern.search(text)
    if not match:
        return None
    return match.group(0).strip()


def find_labeled_value(text: str, labels: tuple[str, ...]) -> str | None:
    """Find a text value that follows a label."""

    label_pattern = "|".join(re.escape(label) for label in labels)
    pattern = re.compile(
        rf"(?im)^\s*(?:{label_pattern})\s*[:#-]?\s*(.+?)\s*$",
    )
    for match in pattern.finditer(text):
        value = match.group(1).strip()
        if value:
            return sanitize_value(value)
    return None


def find_labeled_date(text: str, labels: tuple[str, ...]) -> str | None:
    """Find and normalize a labeled date."""

    value = find_labeled_value(text, labels)
    if value:
        date_match = DATE_VALUE_RE.search(value)
        if date_match:
            return normalize_date(date_match.group(1))
    generic = DATE_VALUE_RE.search(text)
    if generic:
        return normalize_date(generic.group(1))
    return None


def find_labeled_amount(text: str, labels: tuple[str, ...]) -> float | None:
    """Find a labeled monetary value and parse it as float."""

    value = find_labeled_value(text, labels)
    if value:
        parsed = parse_amount(value)
        if parsed is not None:
            return parsed
    for label in labels:
        pattern = re.compile(rf"(?im){re.escape(label)}\s*[:#-]?\s*([^\n]+)")
        match = pattern.search(text)
        if match:
            parsed = parse_amount(match.group(1))
            if parsed is not None:
                return parsed
    return None


def parse_amount(value: str) -> float | None:
    """Parse an amount-like string into a float."""

    match = AMOUNT_RE.search(value)
    if not match:
        return None
    try:
        return float(match.group(1).replace(",", ""))
    except ValueError:
        return None


def normalize_date(value: str) -> str:
    """Normalize common date formats to YYYY-MM-DD when possible."""

    cleaned = value.strip().replace(",", "")
    formats = (
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%d/%m/%Y",
        "%m/%d/%Y",
        "%d-%m-%Y",
        "%m-%d-%Y",
        "%d %b %Y",
        "%d %B %Y",
        "%b %d %Y",
        "%B %d %Y",
        "%d/%m/%y",
        "%m/%d/%y",
    )
    for fmt in formats:
        try:
            return datetime.strptime(cleaned, fmt).date().isoformat()
        except ValueError:
            continue
    return value.strip()


def extract_company_name(text: str) -> str | None:
    """Guess the invoice issuer or company name."""

    company = find_labeled_value(text, ("company", "from", "vendor", "issuer"))
    if company:
        return company

    ignored = {"invoice", "bill to", "ship to", "date", "invoice number", "subtotal", "total"}
    for line in text.splitlines()[:8]:
        candidate = sanitize_value(line)
        if not candidate or any(marker in candidate.lower() for marker in ignored):
            continue
        if any(char.isdigit() for char in candidate):
            continue
        words = candidate.split()
        if 1 <= len(words) <= 6:
            return candidate
    return None


def extract_person_name(text: str) -> str | None:
    """Guess the person's name from the top of a resume."""

    ignored_terms = {"resume", "curriculum vitae", "cv", "profile", "summary"}
    for line in text.splitlines()[:8]:
        candidate = sanitize_value(line)
        lower = candidate.lower()
        if not candidate or lower in ignored_terms:
            continue
        if "@" in candidate or any(char.isdigit() for char in candidate):
            continue
        words = candidate.split()
        if 2 <= len(words) <= 4 and all(any(char.isalpha() for char in word) for word in words):
            return candidate
    return None


def extract_experience_years(text: str) -> float | int | None:
    """Extract stated or inferred years of experience from resume text."""

    explicit_patterns = (
        re.compile(r"(\d+(?:\.\d+)?)\+?\s+years? of experience", re.IGNORECASE),
        re.compile(r"experience\s*[:\-]?\s*(\d+(?:\.\d+)?)\+?\s+years?", re.IGNORECASE),
        re.compile(r"(\d+(?:\.\d+)?)\+?\s+years?\s+experience", re.IGNORECASE),
    )
    for pattern in explicit_patterns:
        match = pattern.search(text)
        if match:
            value = float(match.group(1))
            if value.is_integer():
                return int(value)
            return value
    inferred = infer_experience_from_date_ranges(text)
    return inferred


def infer_experience_from_date_ranges(text: str) -> int | None:
    """Estimate experience by combining detected employment year ranges."""

    range_pattern = re.compile(
        r"\b((?:19|20)\d{2})\s*(?:-|–|to)\s*((?:19|20)\d{2}|present|current|now)\b",
        re.IGNORECASE,
    )
    covered_years: set[int] = set()
    current_year = datetime.now().year
    for match in range_pattern.finditer(text):
        start = int(match.group(1))
        end_text = match.group(2).lower()
        end = current_year if end_text in {"present", "current", "now"} else int(end_text)
        if end < start:
            continue
        for year in range(start, end + 1):
            covered_years.add(year)
    return len(covered_years) if covered_years else None


def find_usage_kwh(text: str) -> float | None:
    """Extract utility usage in kWh."""

    labeled = find_labeled_value(text, ("usage kwh", "usage", "energy usage", "electric usage"))
    if labeled:
        match = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*kwh", labeled, re.IGNORECASE)
        if match:
            return float(match.group(1))
        numeric = re.search(r"([0-9]+(?:\.[0-9]+)?)", labeled)
        if numeric:
            return float(numeric.group(1))

    match = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*kwh", text, re.IGNORECASE)
    if match:
        return float(match.group(1))
    return None


def sanitize_value(value: str) -> str:
    """Collapse whitespace and strip trailing punctuation noise."""

    cleaned = " ".join(value.split()).strip()
    cleaned = cleaned.strip(":- ")
    return cleaned or ""
