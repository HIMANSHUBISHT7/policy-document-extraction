from __future__ import annotations

import hashlib
from pathlib import Path


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def deduplicate_pdfs(paths: list[Path]) -> tuple[list[Path], list[dict]]:
    seen: dict[str, Path] = {}
    unique: list[Path] = []
    duplicates: list[dict] = []

    for path in sorted(paths):
        file_hash = sha256_file(path)
        if file_hash in seen:
            duplicates.append({
                "file_name": path.name,
                "duplicate_of": seen[file_hash].name,
                "sha256": file_hash,
            })
        else:
            seen[file_hash] = path
            unique.append(path)

    return unique, duplicates
