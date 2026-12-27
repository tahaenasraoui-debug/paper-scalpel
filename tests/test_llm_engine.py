from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest

from paper_scalpel.llm_engine import (
    ExecutionStrategy,
    HybridLLMEngine,
    LLMConfig,
    ProviderMode,
    StreamChunk,
)


def _make_chunk(content: str | None = None, reasoning_content: str | None = None) -> SimpleNamespace:
    delta = SimpleNamespace(content=content, reasoning_content=reasoning_content)
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta)])


def test_llm_config_is_local_and_strategy_resolution() -> None:
    local_cfg = LLMConfig(
        provider_mode=ProviderMode.LOCAL_OLLAMA,
        base_url="http://localhost:11434/v1",
        model_name="qwen2.5:7b-instruct",
        num_ctx=16384,
    )
    assert local_cfg.is_local is True
    with patch("paper_scalpel.llm_engine.OpenAI"):
        engine = HybridLLMEngine(local_cfg)
    assert engine.resolve_execution_strategy(paper_tokens=2000) == ExecutionStrategy.SECTION_ROUTED

    cloud_cfg = LLMConfig(
        provider_mode=ProviderMode.CLOUD_OPENAI,
        base_url="https://api.openai.com/v1",
        model_name="gpt-4o",
        api_key="sk-test",
        num_ctx=128000,
    )
    assert cloud_cfg.is_local is False
    with patch("paper_scalpel.llm_engine.OpenAI"):
        cloud_engine = HybridLLMEngine(cloud_cfg)
    assert cloud_engine.resolve_execution_strategy(paper_tokens=15000) == ExecutionStrategy.FULL_CONTEXT
    assert cloud_engine.resolve_execution_strategy(paper_tokens=100000) == ExecutionStrategy.SECTION_ROUTED

    explicit_cfg = LLMConfig(
        provider_mode=ProviderMode.LOCAL_OLLAMA,
        base_url="http://localhost:11434/v1",
        model_name="qwen2.5:7b-instruct",
        execution_strategy=ExecutionStrategy.FULL_CONTEXT,
    )
    with patch("paper_scalpel.llm_engine.OpenAI"):
        explicit_engine = HybridLLMEngine(explicit_cfg)
    assert explicit_engine.resolve_execution_strategy(paper_tokens=50000) == ExecutionStrategy.FULL_CONTEXT


def _ollama_config(model: str = "qwen2.5:7b-instruct", num_ctx: int = 16384) -> LLMConfig:
    return LLMConfig(
        provider_mode=ProviderMode.LOCAL_OLLAMA,
        base_url="http://localhost:11434/v1",
        model_name=model,
        num_ctx=num_ctx,
        max_output_tokens=2048,
    )


def _fake_ollama(monkeypatch: pytest.MonkeyPatch, status: int, lines: list[dict]) -> list[dict]:
    """Answers `httpx.stream` like Ollama's /api/chat and records what was requested."""
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append({"url": str(request.url), **json.loads(request.content)})
        return httpx.Response(status, text="\n".join(json.dumps(ln) for ln in lines))

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("paper_scalpel.llm_engine.httpx.stream", client.stream)
    return seen


def test_ollama_uses_the_native_api_so_the_context_size_applies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _fake_ollama(
        monkeypatch,
        200,
        [
            {"message": {"thinking": "Inspect Eq. 3. "}},
            {"message": {"content": "Bandwidth limits "}},
            {"message": {"content": "decoding [Sec. 3.1]."}, "done": True},
        ],
    )
    engine = HybridLLMEngine(_ollama_config(num_ctx=8192))
    reasoning: list[str] = []
    out = "".join(engine.stream_completion("sys", "usr", reasoning_buffer=reasoning))

    assert out == "Bandwidth limits decoding [Sec. 3.1]."
    assert engine.last_reasoning_content == "".join(reasoning) == "Inspect Eq. 3. "
    assert seen[0]["url"] == "http://localhost:11434/api/chat"
    assert seen[0]["options"]["num_ctx"] == 8192
    assert seen[0]["options"]["num_predict"] == 2048


def test_ollama_images_are_sent_as_raw_base64(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _fake_ollama(monkeypatch, 200, [{"message": {"content": "ok"}, "done": True}])
    engine = HybridLLMEngine(_ollama_config("moondream"))
    assert engine.complete_with_images("sys", "look", ["data:image/png;base64,QUJD"]) == "ok"
    assert seen[0]["messages"][1] == {"role": "user", "content": "look", "images": ["QUJD"]}


def test_stream_completion_events_yields_tagged_channels_and_max_tokens_override() -> None:
    cfg = LLMConfig(
        provider_mode=ProviderMode.CLOUD_OPENAI,
        base_url="https://api.openai.com/v1",
        model_name="o3-mini",
        api_key="sk-test",
        max_output_tokens=4096,
    )
    mock_chunks = [
        _make_chunk(reasoning_content="step 1"),
        _make_chunk(content="Final answer"),
    ]

    with patch("paper_scalpel.llm_engine.OpenAI") as mock_openai:
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = iter(mock_chunks)
        mock_openai.return_value = mock_client

        engine = HybridLLMEngine(cfg)
        events = list(
            engine.stream_completion_events(
                system_prompt="sys",
                user_prompt="usr",
                max_tokens=1024,
            )
        )

        assert events == [
            StreamChunk(kind="reasoning", text="step 1"),
            StreamChunk(kind="content", text="Final answer"),
        ]
        call_kwargs = mock_client.chat.completions.create.call_args.kwargs
        assert "extra_body" not in call_kwargs
        assert call_kwargs["max_tokens"] == 1024


def test_stream_completion_resets_reasoning_between_calls() -> None:
    cfg = LLMConfig(
        provider_mode=ProviderMode.CLOUD_OPENAI,
        base_url="https://api.openai.com/v1",
        model_name="gpt-4o",
        api_key="sk-test",
    )

    with patch("paper_scalpel.llm_engine.OpenAI") as mock_openai:
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = [
            iter([_make_chunk(reasoning_content="old thought"), _make_chunk(content="first")]),
            iter([_make_chunk(content="second")]),
        ]
        mock_openai.return_value = mock_client

        engine = HybridLLMEngine(cfg)
        assert "".join(engine.stream_completion("s", "u1")) == "first"
        assert engine.last_reasoning_content == "old thought"

        assert "".join(engine.stream_completion("s", "u2")) == "second"
        assert engine.last_reasoning_content == ""


def test_stream_completion_wraps_errors_in_runtime_error() -> None:
    cfg = LLMConfig(
        provider_mode=ProviderMode.LOCAL_LLAMACPP,
        base_url="http://localhost:8080/v1",
        model_name="qwen2.5:7b-instruct",
    )
    with patch("paper_scalpel.llm_engine.OpenAI") as mock_openai:
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = ValueError("boom")
        mock_openai.return_value = mock_client

        engine = HybridLLMEngine(cfg)
        with pytest.raises(RuntimeError, match="LLM inference error: boom"):
            list(engine.stream_completion("sys", "usr"))


def test_check_endpoint_and_list_models() -> None:
    with patch("paper_scalpel.llm_engine.OpenAI") as mock_openai:
        mock_client = MagicMock()
        mock_client.models.list.return_value = SimpleNamespace(
            data=[SimpleNamespace(id="z-model"), SimpleNamespace(id="a-model")]
        )
        mock_openai.return_value = mock_client

        ok, models, msg = HybridLLMEngine.check_endpoint_and_list_models("http://localhost:11434/v1")
        assert ok is True
        assert models == ["a-model", "z-model"]
        assert "2 models" in msg

    with patch("paper_scalpel.llm_engine.OpenAI", side_effect=OSError("connection refused")):
        ok, models, msg = HybridLLMEngine.check_endpoint_and_list_models("http://localhost:11434/v1")
        assert ok is False
        assert models == []
        assert "Endpoint check failed" in msg


def test_ollama_404_error_suggests_available_models(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_ollama(monkeypatch, 404, [{"error": "model not found"}])
    with patch("paper_scalpel.llm_engine.OpenAI") as mock_openai:
        mock_openai.return_value.models.list.return_value = SimpleNamespace(
            data=[SimpleNamespace(id="qwen2.5:7b"), SimpleNamespace(id="llama3.2:1b")]
        )
        engine = HybridLLMEngine(_ollama_config())
        with pytest.raises(RuntimeError, match="Available models on this server: llama3.2:1b, qwen2.5:7b"):
            list(engine.stream_completion("sys", "usr"))
