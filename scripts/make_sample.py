"""Writes a made-up policy PDF to data/input. Every name and number in it is fictional."""

from pathlib import Path

import fitz  # PyMuPDF

LINES = [
    "Group Medical Cover - Policy Schedule",
    "Insurer: Example Health Insurance Company Limited",
    "Policyholder: Sample Widgets Private Limited",
    "TPA: Example Claims Services",
    "Policy Period: 01-Jan-2030 to 31-Dec-2030",
    "Sum Insured: INR 300,000 per family",
    "Primary Insured Members: 40",
    "Dependents: 60",
    "Total Lives: 100",
    "Room Rent: up to 2% of Sum Insured per day",
    "Pre Hospitalisation Expenses: covered for 30 days",
    "Post Hospitalisation Expenses: covered for 60 days",
    "Maternity Benefit: covered up to INR 50,000",
]


def main() -> None:
    out = Path(__file__).resolve().parents[1] / "data" / "input" / "sample_policy.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    doc.new_page().insert_text((50, 60), "\n".join(LINES), fontsize=11)
    doc.save(out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
