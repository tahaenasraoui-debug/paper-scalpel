"""Backwards-compatible root shim re-exporting `paper_scalpel.llm_engine`."""

from __future__ import annotations

from openai import OpenAI

from paper_scalpel.llm_engine import (
    PROVIDER_DEFAULTS,
    PROVIDER_MODEL_SUGGESTIONS,
    ExecutionStrategy,
    HybridLLMEngine,
    LLMConfig,
    ProviderMode,
    StreamChunk,
    TaskModelConfig,
)

__all__ = [
    "OpenAI",
    "PROVIDER_DEFAULTS",
    "PROVIDER_MODEL_SUGGESTIONS",
    "ExecutionStrategy",
    "HybridLLMEngine",
    "LLMConfig",
    "ProviderMode",
    "StreamChunk",
    "TaskModelConfig",
]
