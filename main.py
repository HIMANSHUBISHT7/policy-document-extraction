import argparse
from dotenv import load_dotenv

from src.ingestion.pipeline import run_ingestion


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=["ingest", "evidence", "extract"],
        default="ingest",
    )
    parser.add_argument(
        "--document",
        help="Optional document name to process during extract stage.",
        default=None,
    )
    args = parser.parse_args()

    if args.stage == "ingest":
        run_ingestion()
    elif args.stage == "evidence":
        from src.build_evidence_store import main as build_evidence
        build_evidence()
    else:
        from src.extraction.llm_client import LLMClient

        try:
            LLMClient()._validate_configuration()
        except RuntimeError as exc:
            raise RuntimeError(
                f"The extraction stage requires valid LLM configuration: {exc}"
            ) from exc

        from src.extraction.pipeline import run_llm_extraction
        run_llm_extraction(args.document)


if __name__ == "__main__":
    main()
