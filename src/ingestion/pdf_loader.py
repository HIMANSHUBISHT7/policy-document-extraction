from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import pymupdf


def normalize_text(text: str) -> str:
    text = text.replace("\u00a0", " ").replace("\u00ad", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def text_quality(text: str, page: pymupdf.Page) -> dict[str, Any]:
    compact = re.sub(r"\s+", "", text)
    alnum = sum(ch.isalnum() for ch in compact)
    ratio = alnum / max(len(compact), 1)
    min_chars = int(os.getenv("OCR_MIN_CHARS", "80"))
    min_ratio = float(os.getenv("OCR_MIN_ALNUM_RATIO", "0.35"))
    return {
        "character_count": len(compact),
        "alphanumeric_ratio": round(ratio, 4),
        "image_count": len(page.get_images(full=True)),
        "drawing_count": len(page.get_drawings()),
        "ocr_recommended": len(compact) < min_chars or ratio < min_ratio,
        "reason": (
            "low_text" if len(compact) < min_chars
            else "low_alphanumeric_ratio" if ratio < min_ratio
            else "native_text_ok"
        ),
    }


def extract_blocks(page: pymupdf.Page) -> list[dict[str, Any]]:
    blocks = []
    for index, block in enumerate(page.get_text("blocks")):
        x0, y0, x1, y1, text, block_no, block_type = block[:7]
        clean = normalize_text(text)
        if not clean:
            continue
        blocks.append({
            "block_id": index,
            "bbox": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
            "text": clean,
            "block_type": "text" if block_type == 0 else "image",
        })
    return blocks


def extract_lines(page: pymupdf.Page) -> list[dict[str, Any]]:
    result = []
    page_dict = page.get_text("dict")
    line_id = 0
    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            text = normalize_text("".join(s.get("text", "") for s in spans))
            if not text:
                continue
            bbox = line.get("bbox", [0, 0, 0, 0])
            result.append({
                "line_id": line_id,
                "bbox": [round(v, 2) for v in bbox],
                "text": text,
                "spans": [
                    {
                        "text": s.get("text", ""),
                        "bbox": [round(v, 2) for v in s.get("bbox", [0, 0, 0, 0])],
                        "font_size": round(float(s.get("size", 0)), 2),
                        "font": s.get("font", ""),
                        "flags": s.get("flags", 0),
                    }
                    for s in spans
                ],
            })
            line_id += 1
    return result


def extract_tables(page: pymupdf.Page) -> list[dict[str, Any]]:
    tables = []
    try:
        finder = page.find_tables()
        for table_index, table in enumerate(finder.tables):
            rows = table.extract()
            tables.append({
                "table_id": table_index,
                "bbox": [round(v, 2) for v in table.bbox],
                "row_count": len(rows),
                "column_count": max((len(r) for r in rows), default=0),
                "rows": rows,
            })
    except Exception as exc:
        return [{"table_id": -1, "error": str(exc), "rows": []}]
    return tables


def extract_pdf(path: Path) -> dict[str, Any]:
    document = {
        "file_name": path.name,
        "file_path": str(path),
        "page_count": 0,
        "pages": [],
    }

    with pymupdf.open(path) as pdf:
        document["page_count"] = len(pdf)
        for page_number, page in enumerate(pdf, start=1):
            text = normalize_text(page.get_text("text"))
            document["pages"].append({
                "page_number": page_number,
                "width": round(page.rect.width, 2),
                "height": round(page.rect.height, 2),
                "text": text,
                "blocks": extract_blocks(page),
                "lines": extract_lines(page),
                "tables": extract_tables(page),
                "quality": text_quality(text, page),
            })
    return document
