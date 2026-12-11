# Policy Document Extraction

Reads insurance policy PDFs and turns them into structured JSON, keeping the source text behind each
value. This is a cut-down, runnable version: it contains no real documents or customer data.

## Pipeline
1. **Ingest:** extract text from each PDF (OCR for poor pages), skip duplicate files.
2. **Evidence:** split the text into traceable snippets (document and page).
3. **Extract:** an LLM fills a fixed schema from the retrieved snippets; the result is normalised and
   validated.

**Tech:** Python, PyMuPDF, Pydantic, Tesseract (optional), OpenAI-compatible or Gemini APIs.

## Run
```bash
pip install -r requirements.txt
python scripts/make_sample.py        # writes a fictional policy to data/input
python main.py --stage ingest
python main.py --stage evidence
```
The first three steps need no API key. For extraction, copy `.env.example` to `.env`, add your own
key, then run `python main.py --stage extract`.

## Test
```bash
pytest
```
The tests cover ingestion, evidence building and the LLM client. They do not call a real model.

## Known limitations
- Extraction quality has no automated test.
- Never commit real policy documents: `data/` is ignored by git.
