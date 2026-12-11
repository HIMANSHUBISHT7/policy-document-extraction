from __future__ import annotations

import re
from typing import Any

from src.retrieval.qms_fields import FIELD_BY_NAME, QMSField


def _normalize_text(value: str | None) -> str:
    if not value:
        return ""
    text = value.lower()
    text = text.replace("&", " and ")
    text = text.replace("–", " ").replace("—", " ").replace("-", " ")
    text = text.replace("/", " ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _tokenize(value: str | None) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", (value or "").lower()))


def _section_variants(section: str | None) -> set[str]:
    values: set[str] = set()
    if not section:
        return values
    for text in {section, section.replace("_", " "), section.replace(" ", "_")}:
        normalized = _normalize_text(text)
        values.add(normalized)
        values.add(normalized.replace(" periods", " period"))
        values.add(normalized.replace(" waivers", " waiver"))
        values.add(normalized.replace(" conditions", " condition"))
    return values


def _match_alias_scores(text: str, aliases: tuple[str, ...]) -> tuple[int, str | None]:
    normalized_text = _normalize_text(text)
    exact_phrase = None
    score = 0

    for alias in aliases:
        alias_norm = _normalize_text(alias)
        if not alias_norm:
            continue

        if alias_norm in normalized_text:
            score += 16 + min(len(alias_norm.split()), 8)
            if exact_phrase is None:
                exact_phrase = alias

        alias_tokens = set(alias_norm.split())
        if alias_tokens:
            overlap = len(alias_tokens & set(normalized_text.split()))
            if overlap:
                score += overlap * 2

    return score, exact_phrase


def _build_searchable_text(item: dict[str, Any]) -> str:
    return " ".join([
        str(item.get("text") or ""),
        str(item.get("key") or ""),
        str(item.get("value") or ""),
        " ".join(str(x) for x in item.get("keywords", []) or []),
        " ".join(str(x) for x in item.get("section_candidates", []) or []),
        " ".join(str(x) for x in item.get("headers", []) or []),
    ])


def _field_matches_section(item: dict[str, Any], field: QMSField) -> int:
    item_sections = item.get("section_candidates", []) or []
    field_variants = _section_variants(field.section)
    if field.name:
        field_variants |= _section_variants(field.name)

    score = 0
    for candidate in item_sections:
        candidate_norm = _normalize_text(str(candidate))
        if candidate_norm in field_variants:
            score += 8
        elif candidate_norm.replace(" ", "_") in field_variants:
            score += 8
        elif any(token in candidate_norm for token in ("wait", "period", "waiver", "room", "maternity", "ambulance")) and field.name in {"waiting_periods", "room_rent", "maternity", "ambulance"}:
            score += 4
    return score


def _table_bonus(item: dict[str, Any], field: QMSField) -> int:
    if item.get("source_type") != "table_row":
        return 0

    key_text = " ".join([str(item.get("key") or ""), str(item.get("value") or "")])
    searchable = _build_searchable_text(item)
    bonus = 0
    # strong boost when the table row key exactly matches a field alias (normalized)
    key_norm = _normalize_text(str(item.get("key") or ""))
    alias_norms = [a_norm for a_norm in (_normalize_text(a) for a in field.aliases if _normalize_text(a))]
    if key_norm and any(key_norm == a for a in alias_norms):
        bonus += 16
    if any(alias in _normalize_text(key_text) for alias in alias_norms):
        bonus += 4
    if any(alias in _normalize_text(searchable) for alias in (_normalize_text(a) for a in field.aliases if _normalize_text(a))):
        bonus += 2
    return bonus


def retrieve_field_evidence(
    evidence_store: dict[str, Any],
    field_name: str,
    document: str | None = None,
    top_k: int = 8,
) -> list[dict[str, Any]]:
    if field_name not in FIELD_BY_NAME:
        raise ValueError(f"Unknown QMS field: {field_name}")

    field = FIELD_BY_NAME[field_name]
    ranked: list[dict[str, Any]] = []

    for item in evidence_store.get("items", []):
        if document and item.get("document") != document:
            continue

        searchable = _build_searchable_text(item)
        if not searchable:
            continue

        alias_score, _ = _match_alias_scores(searchable, field.aliases)
        token_overlap = len(_tokenize(searchable) & set().union(*[_tokenize(alias) for alias in field.aliases]))
        section_score = _field_matches_section(item, field)
        table_score = _table_bonus(item, field)
        score = alias_score + token_overlap * 2 + section_score + table_score

        if score <= 0:
            continue

        result = dict(item)
        result["retrieval_score"] = score
        ranked.append(result)

    ranked.sort(key=lambda x: (-float(x["retrieval_score"]), str(x.get("document", "")), int(x.get("page", 0)), str(x.get("source_id", ""))))
    # Field-aware ordering: for demographics, lift exact table-row key matches to the front
    if field.name == "demographics":
        alias_norms = set(_normalize_text(a) for a in field.aliases if _normalize_text(a))
        exact_matches: list[dict[str, Any]] = []
        others: list[dict[str, Any]] = []
        for item in ranked:
            if item.get("source_type") == "table_row":
                key_norm = _normalize_text(str(item.get("key") or ""))
                value_norm = _normalize_text(str(item.get("value") or ""))
                if (key_norm and key_norm in alias_norms) or (value_norm and value_norm in alias_norms):
                    exact_matches.append(item)
                    continue
            others.append(item)
        # keep exact matches ordered by their original retrieval_score descending
        exact_matches.sort(key=lambda x: -float(x.get("retrieval_score", 0)))
        ranked = exact_matches + others
    return ranked[:top_k]


def retrieve_document_evidence(
    evidence_store: dict[str, Any],
    document: str,
    field_names: list[str] | None = None,
    top_k_per_field: int = 6,
) -> dict[str, list[dict[str, Any]]]:
    if field_names is None:
        names = [field.name for field in FIELD_BY_NAME.values()]
    else:
        names = []
        for field_name in field_names:
            if field_name not in FIELD_BY_NAME:
                raise ValueError(f"Unknown QMS field: {field_name}")
            names.append(field_name)

    return {
        field_name: retrieve_field_evidence(
            evidence_store,
            field_name,
            document=document,
            top_k=top_k_per_field,
        )
        for field_name in names
    }


__all__ = [
    "retrieve_field_evidence",
    "retrieve_document_evidence",
]
