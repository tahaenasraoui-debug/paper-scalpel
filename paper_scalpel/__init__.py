"""Paper Scalpel 2.0 — Academic PDF/arXiv teardown and Manim video studio."""

from __future__ import annotations

__version__ = "2.0.0"

from paper_scalpel.models import (
    ExtractedEquation,
    ExtractedFigure,
    ExtractedTable,
    PaperChunk,
    ParsedPaper,
    VerificationItem,
    VerificationReport,
)

__all__ = [
    "__version__",
    "ExtractedEquation",
    "ExtractedFigure",
    "ExtractedTable",
    "PaperChunk",
    "ParsedPaper",
    "VerificationItem",
    "VerificationReport",
]
