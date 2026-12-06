"""Backwards-compatible root shim re-exporting `paper_scalpel.parser`."""

from __future__ import annotations

from paper_scalpel.models import (
    ExtractedEquation,
    ExtractedFigure,
    ExtractedTable,
    ParsedPaper,
)
from paper_scalpel.parser import (
    _ENCODER,
    CANONICAL_SECTIONS,
    AcademicPaperParser,
    estimate_tokens,
)

__all__ = [
    "_ENCODER",
    "CANONICAL_SECTIONS",
    "AcademicPaperParser",
    "ExtractedEquation",
    "ExtractedFigure",
    "ExtractedTable",
    "ParsedPaper",
    "estimate_tokens",
]
