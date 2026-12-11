from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.classification.document_classifier import classify_document
from src.extraction.evidence_context import load_evidence_store
from src.extraction.extractor import run_extraction_pipeline

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "data" / "output"
INVALID_WINDOWS_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*]')


def _safe_windows_filename(name: str) -> str:
    clean_name = name.strip()
    clean_name = INVALID_WINDOWS_FILENAME_CHARS.sub("_", clean_name)
    clean_name = clean_name.rstrip(" .")
    if not clean_name:
        clean_name = "document"
    return f"{clean_name}.json"


def run_llm_extraction(document_name: str | None = None) -> dict[str, Any]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if document_name is not None:
        evidence_store = load_evidence_store()
        documents = sorted({item["document"] for item in evidence_store.get("items", []) if item.get("document")})
        requested = document_name.strip()
        if requested not in documents:
            raise ValueError(
                f"Requested document '{document_name}' was not found in evidence_store.json. "
                f"Available documents: {', '.join(documents)}"
            )

        items = [item for item in evidence_store.get("items", []) if item.get("document") == requested]
        classification_text = "\n".join(str(item.get("text") or "") for item in items)
        document_type = classify_document(classification_text)
        if document_type != "gmc_health_policy":
            result = {
                "document": {
                    "source_file": requested,
                    "document_type": document_type,
                    "processing_status": "not_applicable",
                }
            }
            summary_path = OUTPUT_DIR / "extraction_results.json"
            summary_path.write_text(json.dumps({requested: result}, indent=2, ensure_ascii=False), encoding="utf-8")
            safe_path = OUTPUT_DIR / _safe_windows_filename(requested)
            safe_path.write_text(json.dumps({requested: result}, indent=2, ensure_ascii=False), encoding="utf-8")
            return {requested: result}

    results = run_extraction_pipeline(document_name=document_name)
    summary_path = OUTPUT_DIR / "extraction_results.json"
    summary_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    if document_name is not None:
        safe_path = OUTPUT_DIR / _safe_windows_filename(document_name)
        safe_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    return results


__all__ = ["run_llm_extraction"]
