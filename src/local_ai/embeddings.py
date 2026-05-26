"""Helpers for local embedding models and vector math."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import re
from typing import Iterable, Protocol, Sequence


DEFAULT_MODEL_PATH = Path("models/all-MiniLM-L6-v2")


class SupportsEncode(Protocol):
    """Protocol for embedders used by classification and retrieval."""

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode texts into normalized vector lists."""


class LocalSentenceTransformerEmbedder:
    """Lazy loader around a local SentenceTransformers model."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        self._model = None

    def _load_model(self):
        if self._model is not None:
            return self._model
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Embedding model directory not found: {self.model_path}. "
                "Place a local SentenceTransformers model in this path before running offline."
            )
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. Install the dependencies from requirements.txt."
            ) from exc
        self._model = SentenceTransformer(
            str(self.model_path),
            local_files_only=True,
        )
        return self._model

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode texts into normalized vector lists."""

        model = self._load_model()
        vectors = model.encode(
            list(texts),
            convert_to_numpy=False,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        output: list[list[float]] = []
        for vector in vectors:
            if hasattr(vector, "tolist"):
                output.append([float(value) for value in vector.tolist()])
            else:
                output.append([float(value) for value in vector])
        return output


class DeterministicHashEmbedder:
    """Offline fallback embedder that does not require external model files."""

    def __init__(self, dimensions: int = 384) -> None:
        self.dimensions = dimensions

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode texts with stable token and character n-gram hashing."""

        return [self._encode_single(text) for text in texts]

    def _encode_single(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        for token in tokens:
            self._add_feature(vector, token, 1.0)
            if len(token) >= 3:
                for index in range(len(token) - 2):
                    self._add_feature(vector, f"tri:{token[index:index + 3]}", 0.35)
        return normalize_vector(vector)

    def _add_feature(self, vector: list[float], feature: str, weight: float) -> None:
        digest = hashlib.sha256(feature.encode("utf-8")).digest()
        first = int.from_bytes(digest[0:4], "little") % self.dimensions
        second = int.from_bytes(digest[4:8], "little") % self.dimensions
        first_sign = 1.0 if digest[8] % 2 == 0 else -1.0
        second_sign = 1.0 if digest[9] % 2 == 0 else -1.0
        vector[first] += weight * first_sign
        vector[second] += (weight * 0.5) * second_sign


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    """Return cosine similarity between two vectors."""

    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    dot = sum(lv * rv for lv, rv in zip(left, right))
    return dot / (left_norm * right_norm)


def ensure_vector_list(vectors: Iterable[Sequence[float]]) -> list[list[float]]:
    """Convert any iterable of vectors into JSON-serializable float lists."""

    return [[float(value) for value in vector] for vector in vectors]


def normalize_vector(vector: Sequence[float]) -> list[float]:
    """L2-normalize a vector."""

    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return [float(value) for value in vector]
    return [float(value) / norm for value in vector]
