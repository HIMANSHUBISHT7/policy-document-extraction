from __future__ import annotations

import json
from pathlib import Path

from src.evidence.store import build_evidence_store

ROOT = Path(__file__).resolve().parents[1]
PAGES = ROOT / "data" / "intermediate" / "pages.json"
OUTPUT = ROOT / "data" / "intermediate" / "evidence_store.json"


def main() -> None:
    if not PAGES.exists():
        raise FileNotFoundError("Run `python main.py --stage ingest` first.")

    pages = json.loads(PAGES.read_text(encoding="utf-8"))["pages"]
    store = build_evidence_store(pages)

    OUTPUT.write_text(
        json.dumps(store, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("Evidence store created.")
    print(f"Evidence items: {store['stats']['total_items']}")
    print(f"Text blocks:    {store['stats']['text_blocks']}")
    print(f"Text lines:     {store['stats']['text_lines']}")
    print(f"Table rows:     {store['stats']['table_rows']}")
    print(f"Output:         {OUTPUT}")


if __name__ == "__main__":
    main()
