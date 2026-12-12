import json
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


STAND_IN = """
import json
from src.extraction.llm_client import LLMClient
reply = {"document": {"insurer": {"value": "Example Health Insurance Company Limited",
                                  "status": "explicitly_identified"}}}
LLMClient.extract_json = lambda self, *args, **kwargs: reply
from src.extraction.pipeline import run_llm_extraction
print(json.dumps(run_llm_extraction()))
"""


def test_extraction_stage_runs_with_a_stand_in_model(tmp_path):
    project = tmp_path / "project"
    skip = shutil.ignore_patterns("data", ".git", ".env", ".venv", "__pycache__")
    shutil.copytree(ROOT, project, ignore=skip)
    (project / "stand_in.py").write_text(STAND_IN, encoding="utf8")
    for stage in (["scripts/make_sample.py"], ["main.py", "--stage", "ingest"], ["main.py", "--stage", "evidence"],
                  ["stand_in.py"]):
        subprocess.run([sys.executable, *stage], cwd=project, check=True)
    results = json.loads((project / "data" / "output" / "extraction_results.json").read_text("utf8"))
    document = results["sample_policy.pdf"]["document"]
    assert document.get("processing_status") != "failed", document
    assert document["insurer"]["value"] == "Example Health Insurance Company Limited"


def test_insurer_is_found_without_a_hard_coded_list():
    text = "Issued by Example Health Insurance Company Limited. Terms apply."
    assert detect_insurer(text) == "Example Health Insurance Company Limited"
    assert detect_insurer("A note about insurance in general.") is None
