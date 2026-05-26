"""Local semantic retrieval with optional FAISS acceleration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Iterable, Sequence

from .embeddings import SupportsEncode, cosine_similarity, ensure_vector_list
from .ingest import DocumentRecord, preview_text


@dataclass(slots=True)
class ChunkRecord:
    """A searchable chunk derived from an input document."""

    chunk_id: str
    file_name: str
    source_path: str
    text: str


@dataclass(slots=True)
class SearchHit:
    """Search result returned to the CLI."""

    file_name: str
    score: float
    snippet: str
    chunk_id: str


def chunk_text(text: str, chunk_chars: int = 700) -> list[str]:
    """Split text into paragraph-aware chunks."""

    paragraphs = [paragraph.strip() for paragraph in text.split("\n\n") if paragraph.strip()]
    if not paragraphs:
        compact = text.strip()
        return [compact[i : i + chunk_chars] for i in range(0, len(compact), chunk_chars)] if compact else []

    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        separator = "\n\n" if current else ""
        candidate = f"{current}{separator}{paragraph}" if current else paragraph
        if len(candidate) <= chunk_chars or not current:
            current = candidate
            continue
        chunks.append(current)
        current = paragraph
    if current:
        chunks.append(current)
    return chunks


def build_index(
    documents: Sequence[DocumentRecord],
    embedder: SupportsEncode,
    index_dir: str | Path,
) -> Path:
    """Build a retrieval index on disk."""

    target_dir = Path(index_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    chunk_records: list[ChunkRecord] = []
    for document in documents:
        chunks = chunk_text(document.clean_text)
        if not chunks and document.clean_text.strip():
            chunks = [document.clean_text.strip()]
        for index, chunk in enumerate(chunks):
            chunk_records.append(
                ChunkRecord(
                    chunk_id=f"{document.file_name}::chunk-{index}",
                    file_name=document.file_name,
                    source_path=str(document.path),
                    text=chunk,
                )
            )

    texts = [chunk.text for chunk in chunk_records]
    vectors = embedder.encode(texts) if texts else []
    save_index(target_dir, chunk_records, vectors)
    return target_dir


def save_index(index_dir: Path, chunks: Sequence[ChunkRecord], vectors: Sequence[Sequence[float]]) -> None:
    """Persist metadata, vectors, and an optional FAISS index."""

    metadata_path = index_dir / "chunks.json"
    vectors_path = index_dir / "vectors.json"
    manifest_path = index_dir / "manifest.json"

    metadata_path.write_text(
        json.dumps([asdict(chunk) for chunk in chunks], indent=2),
        encoding="utf-8",
    )
    vectors_path.write_text(
        json.dumps(ensure_vector_list(vectors), indent=2),
        encoding="utf-8",
    )

    manifest = {
        "chunk_count": len(chunks),
        "vector_count": len(vectors),
        "backend": "python",
        "faiss_index": None,
    }

    if vectors:
        try:
            import faiss
            import numpy as np

            matrix = np.asarray(vectors, dtype="float32")
            index = faiss.IndexFlatIP(matrix.shape[1])
            index.add(matrix)
            faiss_path = index_dir / "index.faiss"
            faiss.write_index(index, str(faiss_path))
            manifest["backend"] = "faiss"
            manifest["faiss_index"] = faiss_path.name
        except ImportError:
            pass

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def search_index(
    query: str,
    embedder: SupportsEncode,
    index_dir: str | Path,
    top_k: int = 5,
) -> list[SearchHit]:
    """Search a stored index with a semantic query."""

    target_dir = Path(index_dir)
    chunks = load_chunks(target_dir)
    vectors = load_vectors(target_dir)
    if not chunks or not vectors:
        return []

    query_vector = embedder.encode([query])[0]
    scores = score_vectors(query_vector, vectors, target_dir)
    ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)[:top_k]
    hits: list[SearchHit] = []
    for index, score in ranked:
        chunk = chunks[index]
        hits.append(
            SearchHit(
                file_name=chunk.file_name,
                score=round(float(score), 4),
                snippet=preview_text(chunk.text, limit=220),
                chunk_id=chunk.chunk_id,
            )
        )
    return hits


def score_vectors(query_vector: Sequence[float], vectors: Sequence[Sequence[float]], index_dir: Path) -> list[float]:
    """Score stored vectors using FAISS when available, otherwise pure Python cosine."""

    manifest = load_manifest(index_dir)
    faiss_name = manifest.get("faiss_index")
    if faiss_name:
        try:
            import faiss
            import numpy as np

            index = faiss.read_index(str(index_dir / faiss_name))
            query_matrix = np.asarray([query_vector], dtype="float32")
            scores, indices = index.search(query_matrix, len(vectors))
            ordered_scores = [float("-inf")] * len(vectors)
            for score, idx in zip(scores[0], indices[0]):
                if idx >= 0:
                    ordered_scores[int(idx)] = float(score)
            return ordered_scores
        except ImportError:
            pass

    return [cosine_similarity(query_vector, vector) for vector in vectors]


def load_manifest(index_dir: Path) -> dict:
    """Load the retrieval manifest."""

    manifest_path = index_dir / "manifest.json"
    if not manifest_path.exists():
        return {}
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def load_chunks(index_dir: Path) -> list[ChunkRecord]:
    """Load chunk metadata from disk."""

    payload = json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))
    return [ChunkRecord(**item) for item in payload]


def load_vectors(index_dir: Path) -> list[list[float]]:
    """Load stored vectors from disk."""

    payload = json.loads((index_dir / "vectors.json").read_text(encoding="utf-8"))
    return ensure_vector_list(payload)


def index_exists(index_dir: str | Path) -> bool:
    """Return whether a complete index is already available."""

    root = Path(index_dir)
    return (root / "chunks.json").exists() and (root / "vectors.json").exists() and (root / "manifest.json").exists()


def collect_searchable_documents(documents: Iterable[DocumentRecord]) -> list[DocumentRecord]:
    """Keep only readable documents for retrieval indexing."""

    return [document for document in documents if document.clean_text.strip()]
