from __future__ import annotations

import re


def classify_document(text: str) -> str:
    s = text.lower()
    gmc_terms = [
        "group medical", "group health", "group care", "health plus",
        "maternity", "pre-existing disease", "room rent", "hospitalization",
    ]
    accident_terms = [
        "group personal accident", "accidental death", "permanent total disability",
        "temporary total disability", "accidental medical expenses",
    ]
    generic_policy_terms = [
        "policy", "insurance", "hospital", "medical", "claim", "benefit", "sum insured",
        "premium", "coverage",
    ]

    gmc_score = sum(1 for term in gmc_terms if term in s)
    accident_score = sum(1 for term in accident_terms if term in s)
    generic_policy_score = sum(1 for term in generic_policy_terms if term in s)

    if accident_score >= 2:
        return "group_personal_accident"
    if gmc_score >= 2 and gmc_score >= accident_score:
        return "gmc_health_policy"
    if generic_policy_score >= 1:
        return "gmc_health_policy"
    return "unknown"


def detect_insurer(text: str) -> str | None:
    # any "... Insurance (Company) Limited/Ltd" name written in capitalised words
    match = re.search(
        r"([A-Z][A-Za-z&.']*(?: [A-Z][A-Za-z&.']*)* (?i:insurance(?: company)? (?:limited|ltd\.?)))", text
    )
    return match.group(1).strip() if match else None


def detect_tpa(text: str) -> str | None:
    patterns = [
        r"(?:TPA|Third Party Administrator)\s*[:\-]\s*([^\n]+)",
        r"Claims Administrator\s*[:\-]?\s*([^\n]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.I)
        if match:
            value = match.group(1).strip()
            if value and value.lower() not in {"na", "n/a", "not covered"}:
                return value
    return None
