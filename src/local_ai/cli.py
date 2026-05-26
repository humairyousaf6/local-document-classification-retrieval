"""Command-line interface for the local AI assessment project."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from .classify import classify_document
from .embeddings import DEFAULT_MODEL_PATH, DeterministicHashEmbedder, LocalSentenceTransformerEmbedder, SupportsEncode
from .extract import extract_fields
from .ingest import ingest_documents
from .retrieve import build_index, collect_searchable_documents, index_exists, search_index


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI parser."""

    parser = argparse.ArgumentParser(
        prog="local_ai",
        description="Offline local AI workflow for document ingestion, classification, extraction, and search.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Process a folder and produce output.json.")
    run_parser.add_argument("--input-dir", required=True, help="Folder containing PDF and TXT files.")
    run_parser.add_argument("--output", default="output.json", help="Path to write the structured JSON output.")
    run_parser.add_argument("--index-dir", default=".cache/index", help="Folder to store the retrieval index.")
    run_parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH), help="Local SentenceTransformers model path.")
    run_parser.add_argument("--skip-index", action="store_true", help="Skip retrieval index creation.")
    run_parser.set_defaults(handler=handle_run)

    search_parser = subparsers.add_parser("search", help="Run semantic search over the indexed documents.")
    search_parser.add_argument("--query", required=True, help="Meaning-based search query.")
    search_parser.add_argument("--input-dir", required=True, help="Folder containing the source documents.")
    search_parser.add_argument("--index-dir", default=".cache/index", help="Folder containing the retrieval index.")
    search_parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH), help="Local SentenceTransformers model path.")
    search_parser.add_argument("--top-k", type=int, default=5, help="Maximum number of results to show.")
    search_parser.set_defaults(handler=handle_search)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""

    parser = build_parser()
    try:
        args = parser.parse_args(argv)
        return int(args.handler(args))
    except (FileNotFoundError, NotADirectoryError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def handle_run(args: argparse.Namespace) -> int:
    """Process the dataset and write output JSON."""

    documents = ingest_documents(args.input_dir)
    embedder, using_fallback = maybe_create_embedder(args.model_path)
    if using_fallback:
        print(
            "Warning: local embedding model not found; using deterministic hashing fallback. "
            "Search quality will be lower than with a SentenceTransformers model.",
            file=sys.stderr,
        )

    payload: dict[str, Any] = {}
    for document in documents:
        classification = classify_document(document.clean_text, embedder=embedder)
        payload[document.file_name] = extract_fields(classification.label, document.clean_text)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if not args.skip_index:
        searchable = collect_searchable_documents(documents)
        build_index(searchable, embedder, args.index_dir)
        print(f"Wrote {len(payload)} document results to {output_path} and built retrieval index in {args.index_dir}")
    else:
        print(f"Wrote {len(payload)} document results to {output_path}")
    return 0


def handle_search(args: argparse.Namespace) -> int:
    """Search the local semantic index."""

    embedder, using_fallback = maybe_create_embedder(args.model_path)
    if using_fallback:
        print(
            "Warning: local embedding model not found; using deterministic hashing fallback. "
            "Search quality will be lower than with a SentenceTransformers model.",
            file=sys.stderr,
        )
    if not index_exists(args.index_dir):
        documents = ingest_documents(args.input_dir)
        searchable = collect_searchable_documents(documents)
        build_index(searchable, embedder, args.index_dir)

    hits = search_index(args.query, embedder, args.index_dir, top_k=args.top_k)
    if not hits:
        print("No search results found.")
        return 0

    for rank, hit in enumerate(hits, start=1):
        print(f"{rank}. {hit.file_name} | score={hit.score:.4f}")
        print(f"   {hit.snippet}")
    return 0


def maybe_create_embedder(model_path: str | Path) -> tuple[SupportsEncode, bool]:
    """Create the preferred local embedder or a deterministic fallback."""

    path = Path(model_path)
    if not path.exists():
        return DeterministicHashEmbedder(), True
    return LocalSentenceTransformerEmbedder(path), False
