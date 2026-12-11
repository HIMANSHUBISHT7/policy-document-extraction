from __future__ import annotations

import re
from pathlib import Path
from typing import Any


SECTION_RULES = [
    ("policy", ["policy number", "policy period", "policyholder", "inception", "expiry"]),
    ("premium", ["premium", "total premium", "gross premium", "net premium"]),
    ("family_structure", ["family structure", "self + spouse", "employee", "dependent children"]),
    ("demographics", ["primary insured", "insured members", "employees", "dependents", "total lives"]),
    ("sum_insured", ["sum insured", "aggregate sum insured", "inpatient si"]),
    ("room_rent", ["room rent", "room rent/day", "hospital accommodation"]),
    ("icu", ["icu", "intensive care", "ventilator"]),
    ("hospitalization", ["in-patient", "inpatient", "hospitalization", "pre & post hospitalization"]),
    ("maternity", ["maternity", "normal delivery", "c-section", "c section", "lscs", "new born"]),
    ("waiting_period", ["waiting period", "30 days", "pre-existing", "ped", "first & second year"]),
    ("day_care", ["day care", "daycare"]),
    ("opd", ["opd", "outpatient"]),
    ("teleconsultation", ["teleconsultation", "econsultation", "tele consultation"]),
    ("pharmacy", ["pharmacy discount", "pharmacy"]),
    ("domiciliary", ["domiciliary"]),
    ("health_checkup", ["health check", "annual health check"]),
    ("modern_treatment", ["modern treatment", "robotic surgery", "cyberknife"]),
    ("bariatric", ["bariatric"]),
    ("psychiatric", ["psychiatric", "mental illness"]),
    ("ayush", ["ayush"]),
    ("lgbtq", ["lgbtq", "same sex"]),
    ("live_in_partner", ["live-in", "live in partner"]),
    ("organ_donor", ["organ donor", "donor expenses"]),
    ("infertility", ["infertility", "male sterility"]),
    ("surrogacy", ["surrogacy", "surrogate"]),
    ("ambulance", ["ambulance", "air ambulance"]),
    ("buffer", ["corporate buffer", "corporate floater", "buffer"]),
    ("disease_capping", ["disease wise capping", "disease-wise capping", "sublimit", "sub-limit"]),
    ("waiver", ["waived off", "waived", "waiver"]),
    ("copay", ["co-pay", "copay", "co pay"]),
]


def clean_text(value: str | None) -> str:
    if not value:
        return ""
    value = value.replace("\u00a0", " ").replace("\u00ad", "")
    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r"\n+", "\n", value)
    return value.strip()


def detect_sections(text: str) -> list[str]:
    lower = text.lower()
    matched = []
    for section, terms in SECTION_RULES:
        if any(term in lower for term in terms):
            matched.append(section)
    return matched or ["unclassified"]


def keyword_hits(text: str) -> list[str]:
    lower = text.lower()
    hits = []
    for _, terms in SECTION_RULES:
        hits.extend(term for term in terms if term in lower)
    return sorted(set(hits))


def make_text_evidence(page: dict[str, Any]) -> list[dict[str, Any]]:
    evidence = []
    for block in page.get("blocks", []):
        text = clean_text(block.get("text"))
        if not text:
            continue
        evidence.append({
            "document": page["file_name"],
            "page": page["page_number"],
            "source_type": "text_block",
            "source_id": f'{page["file_name"]}:p{page["page_number"]}:b{block["block_id"]}',
            "bbox": block.get("bbox"),
            "section_candidates": detect_sections(text),
            "keywords": keyword_hits(text),
            "text": text,
        })
    return evidence


def make_line_evidence(page: dict[str, Any]) -> list[dict[str, Any]]:
    evidence = []
    for line in page.get("lines", []):
        text = clean_text(line.get("text"))
        if not text:
            continue
        evidence.append({
            "document": page["file_name"],
            "page": page["page_number"],
            "source_type": "text_line",
            "source_id": f'{page["file_name"]}:p{page["page_number"]}:l{line["line_id"]}',
            "bbox": line.get("bbox"),
            "section_candidates": detect_sections(text),
            "keywords": keyword_hits(text),
            "text": text,
            "spans": line.get("spans", []),
        })
    return evidence


def make_table_evidence(page: dict[str, Any]) -> list[dict[str, Any]]:
    evidence = []
    for table in page.get("tables", []):
        rows = table.get("rows", [])
        if not rows:
            continue

        header = [clean_text(str(x)) for x in rows[0]]
        for row_index, row in enumerate(rows[1:], start=1):
            cells = [clean_text("" if x is None else str(x)) for x in row]
            row_text = " | ".join(x for x in cells if x)
            if not row_text:
                continue

            key = cells[0] if cells else ""
            value = cells[1] if len(cells) > 1 else ""
            evidence.append({
                "document": page["file_name"],
                "page": page["page_number"],
                "source_type": "table_row",
                "source_id": f'{page["file_name"]}:p{page["page_number"]}:t{table["table_id"]}:r{row_index}',
                "bbox": table.get("bbox"),
                "table_id": table["table_id"],
                "row_index": row_index,
                "headers": header,
                "key": key,
                "value": value,
                "cells": cells,
                "section_candidates": detect_sections(row_text),
                "keywords": keyword_hits(row_text),
                "text": row_text,
            })
    return evidence


def build_evidence_store(pages: list[dict[str, Any]]) -> dict[str, Any]:
    items = []
    for page in pages:
        items.extend(make_text_evidence(page))
        items.extend(make_line_evidence(page))
        items.extend(make_table_evidence(page))

    return {
        "version": "1.0",
        "description": "Layout-aware evidence store generated from PDF pages.",
        "documents": sorted(set(item["document"] for item in items)),
        "items": items,
        "stats": {
            "total_items": len(items),
            "text_blocks": sum(i["source_type"] == "text_block" for i in items),
            "text_lines": sum(i["source_type"] == "text_line" for i in items),
            "table_rows": sum(i["source_type"] == "table_row" for i in items),
        },
    }


def search_evidence(
    evidence_store: dict[str, Any],
    query: str,
    *,
    document: str | None = None,
    top_k: int = 8,
) -> list[dict[str, Any]]:
    query_terms = set(re.findall(r"[a-z0-9]+", query.lower()))
    results = []

    for item in evidence_store.get("items", []):
        if document and item["document"] != document:
            continue

        haystack = " ".join([
            item.get("text", ""),
            item.get("key", ""),
            item.get("value", ""),
            " ".join(item.get("keywords", [])),
            " ".join(item.get("section_candidates", [])),
        ]).lower()

        exact = haystack.count(query.lower())
        tokens = set(re.findall(r"[a-z0-9]+", haystack))
        overlap = len(query_terms & tokens)
        section_bonus = 2 if query.lower() in item.get("section_candidates", []) else 0

        score = exact * 5 + overlap + section_bonus
        if score:
            results.append({**item, "score": score})

    return sorted(
        results,
        key=lambda x: (-x["score"], x["page"], x["source_id"])
    )[:top_k]
