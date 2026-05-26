"""Convenience wrapper so ``python -m local_ai`` works from the repo root."""

from __future__ import annotations

from pathlib import Path


_SRC_PACKAGE = Path(__file__).resolve().parent.parent / "src" / "local_ai"
if str(_SRC_PACKAGE) not in __path__:
    __path__.append(str(_SRC_PACKAGE))

from .cli import main

__all__ = ["main"]
