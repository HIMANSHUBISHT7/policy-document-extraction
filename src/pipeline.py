from __future__ import annotations

import json
from pathlib import Path

from src.classification.document_classifier import classify_document, detect_insurer, detect_tpa
from src.llm.client import LLMClient
from src.llm.prompts import SYSTEM_PROMPT, make_extraction_prompt
from src.processing.normalize import normalize_amount, normalize_date, normalize_status
from src.processing.validate import sanity_checks, validate_output
from src.retrieval.evidence_finder import build_evidence_context


ROOT = Path(__file__).resolve().parents[1]
INTERMEDIATE = ROOT / "data" / "intermediate" / "pages.json"
OUTPUT = ROOT / "data" / "output"


def _load_pages() -> list[dict]:
    return json.loads(INTERMEDIATE.read_text(encoding="utf-8"))["pages"]


def _empty_for_document(file_name: str, pages: list[dict]) -> dict:
    text = "\n".join(
        p["text"] for p in pages if p["file_name"] == file_name
    )
    doc_type = classify_document(text)
    insurer = detect_insurer(text)
    tpa = detect_tpa(text)

    return {
        "document": {
            "file_name": file_name,
            "document_type": doc_type,
            "processing_status": "classified",
            "insurer": {
                "name": insurer,
                "status": "covered" if insurer else "not_stated",
                "confidence": 0.90 if insurer else 0.0,
            },
            "tpa": {
                "name": tpa,
                "status": "covered" if tpa else "not_stated",
                "confidence": 0.85 if tpa else 0.0,
            },
        }
    }


def run_llm_extraction() -> None:
    pages = _load_pages()
    files = sorted({p["file_name"] for p in pages})
    OUTPUT.mkdir(parents=True, exist_ok=True)

    if not files:
        raise RuntimeError("No extracted pages found.")

    client = LLMClient()
    results = []

    fields = [
        "policy_period", "premium", "family_structure", "sum_insured",
        "employees", "room_rent", "icu", "pre_hospitalization",
        "post_hospitalization", "maternity", "waiting", "day_care", "opd",
        "teleconsultation", "pharmacy", "domiciliary", "health_checkup",
        "modern_treatment", "bariatric", "psychiatric", "ayush", "lgbtq",
        "live_in", "organ_donor", "infertility", "surrogacy", "ambulance",
        "buffer", "capping",
    ]

    for file_name in files:
        base = _empty_for_document(file_name, pages)
        if base["document"]["document_type"] != "gmc_health_policy":
            base["document"]["processing_status"] = "not_applicable"
            results.append(base)
            continue

        doc_pages = [p for p in pages if p["file_name"] == file_name]
        evidence = build_evidence_context(doc_pages, fields, top_k=4)
        prompt = make_extraction_prompt(evidence, base)

        extracted = client.extract_json(SYSTEM_PROMPT, prompt)
        merged = {**base, **extracted}
        validated = validate_output(merged)
        issues = sanity_checks(validated)

        results.append({
            "file_name": file_name,
            "data": validated.model_dump(mode="json"),
            "validation_issues": issues,
        })

    (OUTPUT / "structured_output.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
