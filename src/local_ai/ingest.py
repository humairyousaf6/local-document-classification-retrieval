"""Document discovery and text extraction."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
from pathlib import Path
import re
from typing import Iterable


SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


@dataclass(slots=True)
class DocumentRecord:
    """Normalized representation of an input document."""

    path: Path
    raw_text: str
    clean_text: str
    extraction_method: str

    @property
    def file_name(self) -> str:
        return self.path.name

    @property
    def is_readable(self) -> bool:
        return text_quality_score(self.clean_text) >= 0.2


def discover_documents(input_dir: str | Path) -> list[Path]:
    """Return supported files from ``input_dir`` in stable order."""

    root = Path(input_dir)
    if not root.exists():
        raise FileNotFoundError(f"Input directory does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {root}")
    files = [path for path in root.iterdir() if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS]
    return sorted(files, key=lambda path: path.name.lower())


def ingest_documents(input_dir: str | Path) -> list[DocumentRecord]:
    """Read and normalize all supported documents from ``input_dir``."""

    paths = discover_documents(input_dir)
    ensure_runtime_support(paths)

    records: list[DocumentRecord] = []
    for path in paths:
        raw_text, method = extract_text(path)
        records.append(
            DocumentRecord(
                path=path,
                raw_text=raw_text,
                clean_text=clean_text(raw_text),
                extraction_method=method,
            )
        )
    return records


def extract_text(path: str | Path) -> tuple[str, str]:
    """Extract text from a PDF or text file."""

    target = Path(path)
    suffix = target.suffix.lower()
    if suffix == ".txt":
        return read_text_file(target), "text"
    if suffix == ".pdf":
        return read_pdf_file(target)
    raise ValueError(f"Unsupported file type: {target.suffix}")


def ensure_runtime_support(paths: Iterable[Path]) -> None:
    """Validate that the local runtime can process the discovered file types."""

    has_pdf = any(path.suffix.lower() == ".pdf" for path in paths)
    if has_pdf and not has_pdf_backend():
        raise RuntimeError(
            "PDF processing requires PyMuPDF or pypdf. Install the dependencies from requirements.txt before "
            "running the pipeline on PDF files."
        )


def has_pdf_backend() -> bool:
    """Return whether at least one supported PDF extraction backend is installed."""

    return importlib.util.find_spec("fitz") is not None or importlib.util.find_spec("pypdf") is not None


def read_text_file(path: Path) -> str:
    """Read a text file with a forgiving decoder."""

    return path.read_text(encoding="utf-8", errors="ignore")


def read_pdf_file(path: Path) -> tuple[str, str]:
    """Extract PDF text with PyMuPDF first and pypdf as a fallback."""

    primary_text = ""
    primary_method = "pdf-unavailable"

    try:
        import fitz

        with fitz.open(path) as document:
            primary_text = "\n".join(page.get_text("text") for page in document)
            primary_method = "pymupdf"
    except ImportError:
        primary_method = "pymupdf-missing"
    except Exception:
        primary_method = "pymupdf-error"

    if text_quality_score(primary_text) >= 0.3:
        return primary_text, primary_method

    fallback_text = ""
    fallback_method = "pypdf-unavailable"
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        fallback_text = "\n".join(page.extract_text() or "" for page in reader.pages)
        fallback_method = "pypdf"
    except ImportError:
        fallback_method = "pypdf-missing"
    except Exception:
        fallback_method = "pypdf-error"

    if text_quality_score(fallback_text) > text_quality_score(primary_text):
        return fallback_text, fallback_method
    return primary_text or fallback_text, primary_method if primary_text else fallback_method


def clean_text(text: str) -> str:
    """Normalize whitespace while preserving paragraph structure."""

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"[^\S\n\t]+", " ", normalized)
    lines = [line.strip() for line in normalized.split("\n")]
    compacted: list[str] = []
    blank_pending = False
    for line in lines:
        if not line:
            if compacted:
                blank_pending = True
            continue
        if blank_pending:
            compacted.append("")
            blank_pending = False
        compacted.append(line)
    return "\n".join(compacted).strip()


def text_quality_score(text: str) -> float:
    """Estimate how usable extracted text is on a 0..1 scale."""

    stripped = text.strip()
    if not stripped:
        return 0.0
    characters = len(stripped)
    alnum = sum(char.isalnum() for char in stripped)
    alpha = sum(char.isalpha() for char in stripped)
    lines = [line for line in stripped.splitlines() if line.strip()]
    density = min(characters / 300.0, 1.0)
    alnum_ratio = alnum / max(characters, 1)
    alpha_ratio = alpha / max(characters, 1)
    line_bonus = min(len(lines) / 8.0, 1.0)
    return max(0.0, min(1.0, (density * 0.45) + (alnum_ratio * 0.35) + (alpha_ratio * 0.1) + (line_bonus * 0.1)))


def preview_text(text: str, limit: int = 400) -> str:
    """Return a compact single-line preview for logs or search results."""

    collapsed = re.sub(r"\s+", " ", text).strip()
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 3].rstrip() + "..."


def iter_supported_paths(paths: Iterable[Path]) -> Iterable[Path]:
    """Yield only supported file paths from an iterable."""

    for path in paths:
        if path.suffix.lower() in SUPPORTED_EXTENSIONS:
            yield path
