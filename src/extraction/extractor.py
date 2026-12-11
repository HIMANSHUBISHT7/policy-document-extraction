from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.extraction.evidence_context import build_evidence_context, load_evidence_store
from src.extraction.llm_client import LLMClient
from src.extraction.normalizer import (
    normalize_date,
    normalize_duration,
    normalize_money,
    normalize_percentage,
    normalize_extraction,
)
from src.extraction.prompts import SYSTEM_PROMPT, build_extraction_prompt
from src.extraction.schemas import GMCExtraction
from src.retrieval.qms_fields import FIELD_BY_NAME

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "data" / "output"


def _serialize_evidence(item: dict[str, Any]) -> str:
    return (
        f"Document: {item.get('document')}\n"
        f"Page: {item.get('page')}\n"
        f"Source: {item.get('source_type')}\n"
        f"Source ID: {item.get('source_id')}\n"
        f"Text: {item.get('text')}\n"
    )


def _evidence_prompt_for_field(field_name: str, field_evidence: list[dict[str, Any]]) -> str:
    lines = [f"FIELD: {field_name}"]
    for index, item in enumerate(field_evidence, start=1):
        lines.append(f"[ {index} ]")
        lines.append(_serialize_evidence(item))
    return "\n".join(lines)


def _run_validation(data: dict[str, Any]) -> dict[str, Any]:
    bad = []
    for key, value in data.items():
        if key == "confidence":
            if not isinstance(value, (int, float)) or not 0 <= float(value) <= 1:
                bad.append(key)
    if bad:
        raise ValueError(f"Invalid output fields: {bad}")
    return data


def _json_from_model(raw: dict[str, Any], document_name: str) -> GMCExtraction:
    normalized = normalize_extraction(raw, document_name)
    try:
        return GMCExtraction.model_validate(normalized)
    except ValidationError as exc:
        raise ValueError(
            f"Extraction output failed Pydantic validation: {exc}"
        ) from exc


def _dedupe_evidence_items(items: list[dict[str, Any]], seen: set[tuple[str, ...]] | None = None) -> list[dict[str, Any]]:
    seen_keys = seen if seen is not None else set()
    deduped: list[dict[str, Any]] = []
    for item in items:
        source_id = str(item.get("source_id") or "").strip()
        if source_id:
            key: tuple[str, ...] = ("source_id", source_id)
        else:
            key = (
                "document",
                str(item.get("document") or ""),
                "page",
                str(item.get("page") or ""),
                "source_type",
                str(item.get("source_type") or ""),
                "text",
                str(item.get("text") or ""),
            )
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append(item)
    return deduped


def extract_document(document_name: str, evidence_store: dict[str, Any]) -> GMCExtraction:
    field_names = sorted(FIELD_BY_NAME)
    targeted = build_evidence_context(
        evidence_store,
        field_names=field_names,
        top_k_per_field=6,
        document=document_name,
    )
    
    prompts: list[str] = []
    seen_evidence_keys: set[tuple[str, ...]] = set()
    for field_name in field_names:
        hits = targeted.get(field_name, [])
        deduped_hits = _dedupe_evidence_items(hits, seen_evidence_keys)
        if deduped_hits:
            prompts.append(_evidence_prompt_for_field(field_name, deduped_hits))

    evidence_context = "\n\n".join(prompts)
    user_prompt = build_extraction_prompt(evidence_context, document_name)
    client = LLMClient()
    model_response = client.extract_json(SYSTEM_PROMPT, user_prompt, document_name=document_name)
    # Reconcile provenance from the original evidence store before normalization
    try:
        _reconcile_evidence_provenance(model_response, evidence_store, document_name)
    except Exception:
        # keep conservative: on any failure, do not block extraction
        pass
    structured = _json_from_model(model_response, document_name)
    return structured


def _normalize_text_for_matching(text: str) -> str:
    import re
    if not text:
        return ""
    s = str(text).lower()
    s = s.replace("\n", " ").replace("\r", " ")
    s = re.sub(r"\s+", " ", s).strip()
    # remove most punctuation to improve conservative matches
    s = re.sub(r"[^0-9a-z ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _find_evidence_candidates(evidence_store: dict[str, Any], document_name: str) -> list[dict[str, Any]]:
    items = evidence_store.get("items") or []
    return [it for it in items if (it.get("document") or "") == document_name]


def _reconcile_evidence_provenance(data: Any, evidence_store: dict[str, Any], document_name: str) -> None:
    """Walk the LLM-produced extraction output and conservatively restore provenance
    from the authoritative evidence_store for evidence entries that belong to
    the current document. This mutates `data` in-place.
    """
    candidates = _find_evidence_candidates(evidence_store, document_name)
    if not candidates:
        return

    def _match_quote_to_original(quote: str, page: Any | None) -> list[dict[str, Any]]:
        if not quote:
            return []
        qnorm = _normalize_text_for_matching(quote)
        matches: list[dict[str, Any]] = []
        for orig in candidates:
            # apply page constraint when available
            if page is not None and orig.get("page") not in (None, "", page):
                # allow numeric comparision if types differ
                try:
                    if int(orig.get("page")) != int(page):
                        continue
                except Exception:
                    continue

            orig_text = orig.get("text") or orig.get("quote") or orig.get("raw_text") or ""
            onorm = _normalize_text_for_matching(orig_text)
            if not onorm:
                continue

            # preferred matching order
            if qnorm == onorm:
                matches.append(orig)
                continue
            if qnorm in onorm:
                matches.append(orig)
                continue
            if onorm in qnorm:
                matches.append(orig)
                continue

        return matches

    def _reconcile_in_obj(obj: Any) -> None:
        if isinstance(obj, dict):
            # if this dict contains evidence lists, process them
            for key in ("evidence", "evidence_references"):
                if key in obj and isinstance(obj[key], list):
                    new_list: list[Any] = []
                    for ev in obj[key]:
                        if not isinstance(ev, dict):
                            new_list.append(ev)
                            continue

                        # preserve existing valid provenance
                        if ev.get("source_type") and ev.get("source_id"):
                            new_list.append(ev)
                            continue

                        # only consider evidence that references current document
                        src_file = ev.get("source_file") or ev.get("document")
                        if src_file and src_file != document_name:
                            new_list.append(ev)
                            continue

                        quote = ev.get("quote") or ev.get("text") or ev.get("raw_text")
                        page = ev.get("page") if ev.get("page") not in (None, "") else None
                        matches = _match_quote_to_original(quote, page)
                        if len(matches) == 1:
                            orig = matches[0]
                            # restore conservative provenance fields
                            ev.setdefault("source_type", orig.get("source_type"))
                            ev.setdefault("source_id", orig.get("source_id"))
                            ev.setdefault("page", orig.get("page"))
                            ev.setdefault("source_file", orig.get("document"))
                        # preserve quote and other LLM-provided fields always
                        new_list.append(ev)
                    obj[key] = new_list

            # recurse into children
            for v in obj.values():
                _reconcile_in_obj(v)
        elif isinstance(obj, list):
            for item in obj:
                _reconcile_in_obj(item)

    _reconcile_in_obj(data)


def run_extraction_pipeline(document_name: str | None = None) -> dict[str, Any]:
    evidence_store = load_evidence_store()
    documents = sorted({item["document"] for item in evidence_store.get("items", []) if item.get("document")})
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if document_name is not None:
        requested = document_name.strip()
        if requested not in documents:
            raise ValueError(
                f"Requested document '{document_name}' was not found in evidence_store.json. "
                f"Available documents: {', '.join(documents)}"
            )
        documents = [requested]

    results: dict[str, Any] = {}
    for selected_document in documents:
        print(f"Processing document: {selected_document}")
        try:
            result = extract_document(selected_document, evidence_store)
            results[selected_document] = result.model_dump(mode="json")
        except Exception as exc:
            print(f"Failed document: {selected_document} ({type(exc).__name__}: {exc})")
            results[selected_document] = {
                "document": {
                    "source_file": selected_document,
                    "processing_status": "failed",
                    "error": {
                        "type": type(exc).__name__,
                        "message": str(exc),
                    },
                }
            }

    output_path = OUTPUT_DIR / "extraction_results.json"
    output_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return results


__all__ = ["extract_document", "run_extraction_pipeline"]
