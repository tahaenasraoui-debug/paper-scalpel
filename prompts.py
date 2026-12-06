"""Backwards-compatible root shim re-exporting `paper_scalpel.prompts`."""

from __future__ import annotations

from paper_scalpel.prompts import (
    BASE_SYSTEM_PROMPT,
    PROMPT_BENCHMARKS_AND_ABLATIONS,
    PROMPT_BOTTLENECKS_AND_CRITIQUE,
    PROMPT_CHAT_SYSTEM,
    PROMPT_COMPARE_PAPERS,
    PROMPT_EXECUTIVE_SUMMARY,
    PROMPT_MAP_CHUNK,
    PROMPT_TOPICS_AND_MATH,
    build_module_user_prompt,
)

__all__ = [
    "BASE_SYSTEM_PROMPT",
    "PROMPT_BENCHMARKS_AND_ABLATIONS",
    "PROMPT_BOTTLENECKS_AND_CRITIQUE",
    "PROMPT_CHAT_SYSTEM",
    "PROMPT_COMPARE_PAPERS",
    "PROMPT_EXECUTIVE_SUMMARY",
    "PROMPT_MAP_CHUNK",
    "PROMPT_TOPICS_AND_MATH",
    "build_module_user_prompt",
]
