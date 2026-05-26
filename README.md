# Local Document Classification and Retrieval

## Overview

This project is a local Python application for document understanding and retrieval.

It reads `.pdf` and `.txt` files from a folder, extracts and cleans their text, classifies each document, extracts structured fields for supported document types, and provides a local semantic-style search workflow.

All processing runs locally.

## Features

- Read `.pdf` and `.txt` files from an input folder
- Extract and normalize document text
- Classify each document into `Invoice`, `Resume`, `Utility Bill`, `Other`, or `Unclassifiable`
- Extract structured fields for supported document types
- Build a reusable local retrieval index
- Search documents by meaning with local embeddings or the built-in offline fallback

## Project Structure

```text
.
|-- local_ai/
|-- src/
|   `-- local_ai/
|-- tests/
|-- README.md
|-- requirements.txt
|-- pyproject.toml
`-- output.json
```

## Requirements

- Python 3.11 or later

## Installation

Install dependencies:

```bash
pip install -r requirements.txt
pip install -e .
```

## Usage

Run the full pipeline on a dataset folder:

```bash
python -m local_ai run --input-dir path/to/dataset --output output.json --index-dir .cache/index
```

Run classification and extraction only:

```bash
python -m local_ai run --input-dir path/to/dataset --output output.json --skip-index
```

Run search:

```bash
python -m local_ai search --query "payments due in January" --input-dir path/to/dataset --index-dir .cache/index --top-k 5
```

If the index does not exist yet, the `search` command builds it automatically from the input folder.

## Supported Extraction

- `Invoice`: `invoice_number`, `date`, `company`, `total_amount`
- `Resume`: `name`, `email`, `phone`, `experience_years`
- `Utility Bill`: `account_number`, `date`, `usage_kwh`, `amount_due`

Documents classified as `Other` or `Unclassifiable` do not receive field extraction.

## How It Works

### Ingestion And Text Extraction

- `PyMuPDF` is used as the primary PDF text extractor
- `pypdf` is used as a fallback PDF extractor
- `.txt` files are read directly
- text is cleaned while preserving useful paragraph structure

### Classification

The classifier combines:

- rule-based pattern matching using keywords, labels, and layout markers
- semantic similarity against short class prototypes

### Structured Extraction

Field extraction uses regular expressions and lightweight heuristics.

### Retrieval

Documents are split into paragraph-aware chunks and indexed for local search.

Preferred retrieval mode:

- local `SentenceTransformers` model from `models/all-MiniLM-L6-v2`

Fallback retrieval mode:

- deterministic local hashing embedder when the transformer model folder is unavailable

The fallback keeps the project fully runnable offline, although search quality may be lower than with a full local transformer model.

## Libraries Used

- `PyMuPDF`
- `pypdf`
- `sentence-transformers`
- `torch`
- `numpy`
- optional `faiss-cpu` on supported platforms

## Local Model

If available, place a local SentenceTransformers model at:

```text
models/all-MiniLM-L6-v2
```

When that folder exists, the application uses the transformer model for embeddings.

When it does not exist, the application automatically falls back to the built-in deterministic embedder.

## Output Format

The generated `output.json` is keyed by file name.

Example:

```json
{
  "invoice_1.pdf": {
    "class": "Invoice",
    "invoice_number": "INV-1234",
    "date": "2025-01-01",
    "company": "ACME Ltd.",
    "total_amount": 350.5
  },
  "resume_1.pdf": {
    "class": "Resume",
    "name": "John Doe",
    "email": "john@example.com",
    "phone": "123-456-7890",
    "experience_years": 5
  }
}
```

## Testing

Run the automated tests with:

```bash
python -m unittest discover -s tests -v
```

Example manual checks:

```bash
python -m local_ai run --input-dir path/to/dataset --output output.json --index-dir .cache/index
python -m local_ai search --query "payments due in January" --input-dir path/to/dataset --index-dir .cache/index --top-k 5
```

## Notes

- All processing is local
- No hosted API is required
- On Windows, FAISS may be unavailable; the project automatically falls back to cosine similarity scoring
