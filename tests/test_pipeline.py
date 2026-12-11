import shutil
import subprocess
import sys
from pathlib import Path

from src.classification.document_classifier import detect_insurer

ROOT = Path(__file__).resolve().parents[1]


def test_sample_policy_goes_through_ingestion_and_evidence(tmp_path):
    # runs in a copy so your own data folder and .env are never touched
    project = tmp_path / "project"
    skip = shutil.ignore_patterns("data", ".git", ".env", ".venv", "__pycache__")
    shutil.copytree(ROOT, project, ignore=skip)
    for stage in (["scripts/make_sample.py"], ["main.py", "--stage", "ingest"], ["main.py", "--stage", "evidence"]):
        subprocess.run([sys.executable, *stage], cwd=project, check=True)
    store = (project / "data" / "intermediate" / "evidence_store.json").read_text("utf8")
    assert "Sample Widgets" in store


def test_insurer_is_found_without_a_hard_coded_list():
    text = "Issued by Example Health Insurance Company Limited. Terms apply."
    assert detect_insurer(text) == "Example Health Insurance Company Limited"
    assert detect_insurer("A note about insurance in general.") is None
