from pathlib import Path

from src.ingestion.deduplication import deduplicate_pdfs


def test_duplicate_hash_detection(tmp_path: Path):
    first = tmp_path / "a.pdf"
    second = tmp_path / "b.pdf"

    first.write_bytes(b"same-content")
    second.write_bytes(b"same-content")

    unique, duplicates = deduplicate_pdfs([first, second])

    assert len(unique) == 1
    assert len(duplicates) == 1
    assert duplicates[0]["duplicate_of"] == "a.pdf"
