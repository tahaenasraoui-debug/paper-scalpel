"""Backwards-compatible root shim re-exporting `paper_scalpel.analyzer`."""

from __future__ import annotations

from paper_scalpel.analyzer import (
    MODULE_PROMPTS,
    MODULE_TITLES,
    SECTION_ROUTING_MAP,
    AnalysisModule,
    PaperAnalyzer,
)

__all__ = [
    "MODULE_PROMPTS",
    "MODULE_TITLES",
    "SECTION_ROUTING_MAP",
    "AnalysisModule",
    "PaperAnalyzer",
]
