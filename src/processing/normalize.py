from __future__ import annotations

import re
from datetime import datetime
from decimal import Decimal, InvalidOperation


MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}


def normalize_amount(value: str | int | float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).lower().strip()
    s = s.replace("₹", "").replace("rs.", "").replace("rs", "")
    s = s.replace(",", "").replace("inr", "").strip()
    multiplier = 1
    if "crore" in s:
        multiplier = 10_000_000
        s = s.replace("crore", "")
    elif "lakh" in s or "lac" in s:
        multiplier = 100_000
        s = s.replace("lakh", "").replace("lac", "")
    elif "million" in s:
        multiplier = 1_000_000
        s = s.replace("million", "")
    match = re.search(r"-?\d+(?:\.\d+)?", s)
    if not match:
        return None
    try:
        return float(Decimal(match.group()) * multiplier)
    except InvalidOperation:
        return None


def normalize_date(value: str | None) -> str | None:
    if not value:
        return None
    raw = re.sub(r"(\d)(st|nd|rd|th)", r"\1", str(value).strip())
    raw = raw.replace(",", " ")
    raw = re.sub(r"\s+", " ", raw)

    formats = [
        "%d-%b-%Y", "%d-%B-%Y", "%d/%m/%Y", "%d-%m-%Y",
        "%d %B %Y", "%d %b %Y", "%Y-%m-%d", "%d.%m.%Y",
    ]
    for fmt in formats:
        try:
            return datetime.strptime(raw, fmt).date().isoformat()
        except ValueError:
            pass

    match = re.search(r"(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})", raw)
    if match and match.group(2).lower() in MONTHS:
        return f"{match.group(3)}-{MONTHS[match.group(2).lower()]:02d}-{int(match.group(1)):02d}"

    return None


def normalize_status(value: str | None) -> str:
    if not value:
        return "not_stated"
    s = value.lower().replace("-", " ").strip()
    if "waived" in s:
        return "waived_off"
    if "not covered" in s or "excluded" in s:
        return "not_covered"
    if "covered" in s:
        return "covered"
    if "applied" in s:
        return "applied"
    if "not applicable" in s or s == "na":
        return "not_applicable"
    return "not_stated"
