from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.retrieval.qms_fields import FIELD_BY_NAME
from src.retrieval.qms_retrieval import retrieve_field_evidence

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE_PATH = ROOT / "data" / "intermediate" / "evidence_store.json"


def _dedupe(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for item in items:
        key = (
            str(item.get("document") or ""),
            str(item.get("page") or ""),
            str(item.get("source_type") or ""),
            str(item.get("source_id") or ""),
            str(item.get("text") or ""),
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped


def build_evidence_context(
    evidence_store: dict[str, Any],
    field_names: list[str] | None = None,
    *,
    top_k_per_field: int = 6,
    max_context_items: int = 25,
    document: str | None = None,
) -> dict[str, list[dict[str, Any]]]:
    if field_names is None:
        field_names = sorted(FIELD_BY_NAME)

    context: dict[str, list[dict[str, Any]]] = {}
    for field_name in field_names:
        if field_name not in FIELD_BY_NAME:
            continue
        hits = retrieve_field_evidence(
            evidence_store,
            field_name,
            document=document,
            top_k=top_k_per_field,
        )
        hits = sorted(
            hits,
            key=lambda item: (
                -float(item.get("retrieval_score", 0)),
                str(item.get("document", "")),
                int(item.get("page", 0)),
                str(item.get("source_id", "")),
            ),
        )
        unique_hits = _dedupe(hits)
        context[field_name] = unique_hits[:max_context_items]
    return context


def load_evidence_store(path: str | Path | None = None) -> dict[str, Any]:
    evidence_path = Path(path) if path else EVIDENCE_PATH
    if not evidence_path.exists():
        raise FileNotFoundError(f"Evidence store not found at {evidence_path}")
    return json.loads(evidence_path.read_text(encoding="utf-8"))


__all__ = ["build_evidence_context", "load_evidence_store"]
