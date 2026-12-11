from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from .deduplication import deduplicate_pdfs, sha256_file
from .pdf_loader import extract_pdf

ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = ROOT / "data" / "input"
INTERMEDIATE_DIR = ROOT / "data" / "intermediate"


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def run_ingestion() -> None:
    load_dotenv()
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    INTERMEDIATE_DIR.mkdir(parents=True, exist_ok=True)

    pdfs = sorted(INPUT_DIR.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found in: {INPUT_DIR}")
        return

    unique_pdfs, duplicates = deduplicate_pdfs(pdfs)
    documents, pages = [], []

    for pdf_path in unique_pdfs:
        print(f"[INGEST] {pdf_path.name}")
        result = extract_pdf(pdf_path)
        documents.append({
            "file_name": pdf_path.name,
            "sha256": sha256_file(pdf_path),
            "page_count": result["page_count"],
            "processed_at": datetime.now(timezone.utc).isoformat(),
            "pages_flagged_for_ocr": [
                p["page_number"] for p in result["pages"]
                if p["quality"]["ocr_recommended"]
            ],
        })
        for page in result["pages"]:
            pages.append({"file_name": pdf_path.name, **page})

    write_json(INTERMEDIATE_DIR / "documents.json", {
        "unique_documents": documents,
        "duplicates": duplicates,
    })
    write_json(INTERMEDIATE_DIR / "pages.json", {"pages": pages})

    print("\nIngestion complete.")
    print(f"Unique PDFs: {len(unique_pdfs)}")
    print(f"Duplicates:  {len(duplicates)}")
    print(f"Pages:       {len(pages)}")
    print(f"Documents:   {INTERMEDIATE_DIR / 'documents.json'}")
    print(f"Pages:       {INTERMEDIATE_DIR / 'pages.json'}")
