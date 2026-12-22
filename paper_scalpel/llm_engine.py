"""
paper_scalpel/llm_engine.py
Unified LLM inference router supporting Local AI servers (Ollama, llama.cpp)
and Cloud OpenAI-compatible APIs (Moonshot/Kimi, OpenAI, Gemini, Anthropic,
DeepSeek, OpenRouter, Groq, xAI) with real-time token streaming, non-streaming
JSON/vision helpers, and per-task model routing.
"""

from __future__ import annotations

import json
import re
from collections.abc import Generator
from dataclasses import dataclass, field
from enum import Enum

import httpx
from openai import APIConnectionError, APIStatusError, OpenAI


class ProviderMode(str, Enum):
    LOCAL_OLLAMA = "Local AI — Ollama (http://localhost:11434/v1)"
    LOCAL_LLAMACPP = "Local AI — llama.cpp Server (http://localhost:8080/v1)"
    CLOUD_MOONSHOT = "Cloud API — Moonshot / Kimi (https://api.moonshot.ai/v1)"
    CLOUD_OPENAI = "Cloud API — OpenAI (https://api.openai.com/v1)"
    CLOUD_GEMINI = "Cloud API — Google Gemini (OpenAI Compatible)"
    CLOUD_ANTHROPIC = "Cloud API — Anthropic Claude (OpenAI Compatible)"
    CLOUD_DEEPSEEK = "Cloud API — DeepSeek (https://api.deepseek.com/v1)"
    CLOUD_OPENROUTER = "Cloud API — OpenRouter (https://openrouter.ai/api/v1)"
    CLOUD_GROQ = "Cloud API — Groq (https://api.groq.com/openai/v1)"
    CLOUD_XAI = "Cloud API — xAI Grok (https://api.x.ai/v1)"
    CUSTOM_ENDPOINT = "Custom OpenAI-Compatible Endpoint"


class ExecutionStrategy(str, Enum):
    AUTO = "Auto (Smart Context Routing)"
    FULL_CONTEXT = "Full-Context Pass (Single Whole-Paper Prompt)"
    SECTION_ROUTED = "Section-Routed Map-Reduce (VRAM-Safe Local Mode)"


PROVIDER_DEFAULTS: dict[ProviderMode, dict[str, object]] = {
    ProviderMode.LOCAL_OLLAMA: {
        "base_url": "http://localhost:11434/v1",
        "default_model": "qwen2.5:7b-instruct",
        "is_local": True,
        "default_ctx": 16384,
    },
    ProviderMode.LOCAL_LLAMACPP: {
        "base_url": "http://localhost:8080/v1",
        "default_model": "local-model",
        "is_local": True,
        "default_ctx": 16384,
    },
    ProviderMode.CLOUD_MOONSHOT: {
        "base_url": "https://api.moonshot.ai/v1",
        "default_model": "kimi-k2-0711-preview",
        "is_local": False,
        "default_ctx": 131072,
    },
    ProviderMode.CLOUD_OPENAI: {
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o",
        "is_local": False,
        "default_ctx": 128000,
    },
    ProviderMode.CLOUD_GEMINI: {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "default_model": "gemini-2.5-pro",
        "is_local": False,
        "default_ctx": 200000,
    },
    ProviderMode.CLOUD_ANTHROPIC: {
        "base_url": "https://api.anthropic.com/v1/",
        "default_model": "claude-3-7-sonnet-latest",
        "is_local": False,
        "default_ctx": 200000,
    },
    ProviderMode.CLOUD_DEEPSEEK: {
        "base_url": "https://api.deepseek.com/v1",
        "default_model": "deepseek-chat",
        "is_local": False,
        "default_ctx": 128000,
    },
    ProviderMode.CLOUD_OPENROUTER: {
        "base_url": "https://openrouter.ai/api/v1",
        "default_model": "anthropic/claude-sonnet-4",
        "is_local": False,
        "default_ctx": 128000,
    },
    ProviderMode.CLOUD_GROQ: {
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "llama-3.3-70b-versatile",
        "is_local": False,
        "default_ctx": 128000,
    },
    ProviderMode.CLOUD_XAI: {
        "base_url": "https://api.x.ai/v1",
        "default_model": "grok-3",
        "is_local": False,
        "default_ctx": 131072,
    },
    ProviderMode.CUSTOM_ENDPOINT: {
        "base_url": "http://localhost:11434/v1",
        "default_model": "qwen2.5:7b-instruct",
        "is_local": False,
        "default_ctx": 32768,
    },
}

PROVIDER_MODEL_SUGGESTIONS: dict[ProviderMode, list[str]] = {
    ProviderMode.LOCAL_OLLAMA: [
        "qwen2.5:7b-instruct",
        "qwen2.5-coder:14b",
        "deepseek-r1:8b",
        "llama3.1:8b",
    ],
    ProviderMode.LOCAL_LLAMACPP: ["local-model"],
    ProviderMode.CLOUD_MOONSHOT: ["kimi-k2-0711-preview", "moonshot-v1-128k"],
    ProviderMode.CLOUD_OPENAI: ["gpt-4o", "gpt-4.1", "o3", "o4-mini"],
    ProviderMode.CLOUD_GEMINI: ["gemini-2.5-pro", "gemini-2.5-flash"],
    ProviderMode.CLOUD_ANTHROPIC: ["claude-sonnet-4-20250514", "claude-3-7-sonnet-latest"],
    ProviderMode.CLOUD_DEEPSEEK: ["deepseek-chat", "deepseek-reasoner"],
    ProviderMode.CLOUD_OPENROUTER: [
        "anthropic/claude-sonnet-4",
        "google/gemini-2.5-pro",
        "deepseek/deepseek-r1",
    ],
    ProviderMode.CLOUD_GROQ: ["llama-3.3-70b-versatile", "qwen-qwq-32b"],
    ProviderMode.CLOUD_XAI: ["grok-3", "grok-3-mini"],
    ProviderMode.CUSTOM_ENDPOINT: ["qwen2.5:7b-instruct"],
}


@dataclass
class LLMConfig:
    provider_mode: ProviderMode
    base_url: str
    model_name: str
    api_key: str = "local-no-key-required"
    temperature: float = 0.15
    num_ctx: int = 16384
    max_output_tokens: int = 3072
    execution_strategy: ExecutionStrategy = ExecutionStrategy.AUTO
    strip_references: bool = True

    @property
    def is_local(self) -> bool:
        if self.provider_mode in (ProviderMode.LOCAL_OLLAMA, ProviderMode.LOCAL_LLAMACPP):
            return True
        lowered = self.base_url.lower()
        return "localhost" in lowered or "127.0.0.1" in lowered or "0.0.0.0" in lowered


@dataclass
class TaskModelConfig:
    """Allows separate BYO model routing per task (analysis vs video coder vs vision QA)."""

    analysis: LLMConfig
    video_coder: LLMConfig | None = None
    vision_qa: LLMConfig | None = None
    extra: dict[str, object] = field(default_factory=dict)

    def config_for(self, role: str) -> LLMConfig:
        if role == "video_coder" and self.video_coder is not None:
            return self.video_coder
        if role == "vision_qa" and self.vision_qa is not None:
            return self.vision_qa
        return self.analysis


@dataclass(frozen=True)
class StreamChunk:
    """Represents a single streamed token chunk tagged by output channel."""

    kind: str  # "content" or "reasoning"
    text: str


def _to_ollama_message(message: dict[str, object]) -> dict[str, object]:
    """Converts OpenAI-style text and image parts to Ollama's `content` plus `images`."""
    content = message["content"]
    if not isinstance(content, list):
        return message
    return {
        "role": message["role"],
        "content": "\n".join(p["text"] for p in content if p["type"] == "text"),
        "images": [p["image_url"]["url"].split(",", 1)[-1] for p in content if p["type"] == "image_url"],
    }


def _strip_json_fences(raw: str) -> str:
    text = (raw or "").strip()
    m = re.search(r"```(?:json)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    first_brace = min(
        (idx for idx in (text.find("{"), text.find("[")) if idx >= 0),
        default=-1,
    )
    if first_brace > 0:
        text = text[first_brace:]
    return text.strip()


class HybridLLMEngine:
    """
    Unified OpenAI-compatible client supporting Local AI and Cloud APIs
    with streaming, non-streaming JSON/vision calls, and context window enforcement.
    """

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self.last_reasoning_content: str = ""
        effective_key = (
            config.api_key.strip()
            if config.api_key and config.api_key.strip()
            else "local-no-key-required"
        )
        self.client = OpenAI(
            base_url=config.base_url.strip(),
            api_key=effective_key,
            timeout=httpx.Timeout(300.0, connect=15.0),
        )

    def resolve_execution_strategy(self, paper_tokens: int) -> ExecutionStrategy:
        """
        Determines whether to run Full-Context or Section-Routed Map-Reduce.
        """
        if self.config.execution_strategy != ExecutionStrategy.AUTO:
            return self.config.execution_strategy

        safe_input_budget = int(self.config.num_ctx * 0.65)
        if self.config.is_local and self.config.num_ctx <= 24576:
            return ExecutionStrategy.SECTION_ROUTED
        if paper_tokens > safe_input_budget:
            return ExecutionStrategy.SECTION_ROUTED
        return ExecutionStrategy.FULL_CONTEXT

    def _build_request_kwargs(
        self,
        messages: list[dict[str, object]],
        max_tokens: int | None,
        stream: bool,
        use_max_completion_tokens: bool = False,
        omit_temperature: bool = False,
    ) -> dict[str, object]:
        effective_max_tokens = (
            int(max_tokens) if max_tokens is not None else int(self.config.max_output_tokens)
        )
        request_kwargs: dict[str, object] = {
            "model": self.config.model_name.strip(),
            "messages": messages,
            "stream": stream,
        }
        if not omit_temperature:
            request_kwargs["temperature"] = float(self.config.temperature)
        if use_max_completion_tokens:
            request_kwargs["max_completion_tokens"] = effective_max_tokens
        else:
            request_kwargs["max_tokens"] = effective_max_tokens

        return request_kwargs

    @property
    def _is_ollama(self) -> bool:
        return (
            self.config.provider_mode == ProviderMode.LOCAL_OLLAMA
            or ":11434" in self.config.base_url
        )

    def _stream_ollama(
        self, messages: list[dict[str, object]], max_tokens: int | None
    ) -> Generator[StreamChunk, None, None]:
        """
        Streams from Ollama's own API. Its OpenAI-compatible endpoint ignores `num_ctx`
        and silently cuts long prompts to the server default (often 4096 tokens).
        """
        url = re.sub(r"/v1/?$", "", self.config.base_url.strip()).rstrip("/") + "/api/chat"
        payload = {
            "model": self.config.model_name.strip(),
            "messages": [_to_ollama_message(m) for m in messages],
            "stream": True,
            "options": {
                "num_ctx": int(self.config.num_ctx),
                "num_predict": int(max_tokens or self.config.max_output_tokens),
                "temperature": float(self.config.temperature),
            },
        }
        # Reading a long prompt on a small GPU can take many minutes before the first token.
        timeout = httpx.Timeout(1800.0, connect=15.0)
        try:
            with httpx.stream("POST", url, json=payload, timeout=timeout) as resp:
                if resp.status_code != 200:
                    resp.read()
                    raise RuntimeError(self._ollama_error(resp))
                for line in resp.iter_lines():
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    if data.get("error"):
                        raise RuntimeError(f"Ollama error: {data['error']}")
                    message = data.get("message") or {}
                    if message.get("thinking"):
                        yield StreamChunk(kind="reasoning", text=message["thinking"])
                    if message.get("content"):
                        yield StreamChunk(kind="content", text=message["content"])
        except httpx.ConnectError as exc:
            raise RuntimeError(
                f"Cannot connect to Ollama at `{url}`. Check that `ollama serve` is running. "
                f"Details: {exc}"
            ) from exc
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Ollama request failed: {exc}") from exc

    def _ollama_error(self, resp: httpx.Response) -> str:
        detail = f"LLM API returned HTTP {resp.status_code}: {resp.text[:300]}"
        return detail + self._available_models_hint() if resp.status_code == 404 else detail

    def _available_models_hint(self) -> str:
        ok, models, _ = self.check_endpoint_and_list_models(
            self.config.base_url, self.config.api_key
        )
        if not ok or not models:
            return ""
        return (
            f" | Available models on this server: {', '.join(models[:12])} "
            "— select one in Settings (Detect Models)."
        )

    def _create_with_reasoning_fallback(
        self,
        messages: list[dict[str, object]],
        max_tokens: int | None,
        stream: bool,
    ):
        """
        Submits chat completion; if an OpenAI reasoning model returns HTTP 400
        rejecting `max_tokens` or `temperature`, transparently retries with
        `max_completion_tokens` and omitted `temperature`.
        """
        kwargs = self._build_request_kwargs(messages, max_tokens=max_tokens, stream=stream)
        try:
            return self.client.chat.completions.create(**kwargs)
        except APIStatusError as exc:
            msg = (getattr(exc, "message", "") or str(exc)).lower()
            if exc.status_code == 400 and (
                "max_completion_tokens" in msg or "temperature" in msg
            ):
                retry_kwargs = self._build_request_kwargs(
                    messages,
                    max_tokens=max_tokens,
                    stream=stream,
                    use_max_completion_tokens=("max_completion_tokens" in msg),
                    omit_temperature=("temperature" in msg),
                )
                return self.client.chat.completions.create(**retry_kwargs)
            raise

    def stream_completion_events(
        self,
        system_prompt: str,
        user_prompt: str,
        conversation_history: list[dict[str, str]] | None = None,
        max_tokens: int | None = None,
    ) -> Generator[StreamChunk, None, None]:
        """Streams `StreamChunk` events (`reasoning` vs `content`)."""
        self.last_reasoning_content = ""
        reasoning_parts: list[str] = []

        messages: list[dict[str, object]] = [{"role": "system", "content": system_prompt}]
        if conversation_history:
            messages.extend(conversation_history)
        messages.append({"role": "user", "content": user_prompt})

        if self._is_ollama:
            for event in self._stream_ollama(messages, max_tokens):
                if event.kind == "reasoning":
                    self.last_reasoning_content += event.text
                yield event
            return

        try:
            response_stream = self._create_with_reasoning_fallback(
                messages=messages,
                max_tokens=max_tokens,
                stream=True,
            )
            for chunk in response_stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                reasoning_piece = getattr(delta, "reasoning_content", None)
                if isinstance(reasoning_piece, str) and reasoning_piece:
                    reasoning_parts.append(reasoning_piece)
                    self.last_reasoning_content = "".join(reasoning_parts)
                    yield StreamChunk(kind="reasoning", text=reasoning_piece)
                content_piece = getattr(delta, "content", None)
                if isinstance(content_piece, str) and content_piece:
                    yield StreamChunk(kind="content", text=content_piece)

        except APIConnectionError as exc:
            endpoint = self.config.base_url
            raise RuntimeError(
                f"Cannot connect to LLM endpoint at `{endpoint}`. "
                f"If using Local AI, verify Ollama (`ollama serve`) or llama-server is running. "
                f"Details: {exc}"
            ) from exc
        except APIStatusError as exc:
            detail = f"LLM API returned HTTP {exc.status_code}: {exc.message}"
            if exc.status_code == 404 and self.config.is_local:
                detail += self._available_models_hint()
            raise RuntimeError(detail) from exc
        except Exception as exc:
            raise RuntimeError(f"LLM inference error: {exc}") from exc

    def stream_completion(
        self,
        system_prompt: str,
        user_prompt: str,
        conversation_history: list[dict[str, str]] | None = None,
        max_tokens: int | None = None,
        reasoning_buffer: list[str] | None = None,
    ) -> Generator[str, None, None]:
        """Streams final assistant `content` tokens while separating reasoning."""
        for event in self.stream_completion_events(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            conversation_history=conversation_history,
            max_tokens=max_tokens,
        ):
            if event.kind == "reasoning":
                if reasoning_buffer is not None:
                    reasoning_buffer.append(event.text)
                continue
            yield event.text

    def complete_text(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
    ) -> str:
        """Runs a completion and returns the accumulated text string."""
        return "".join(
            self.stream_completion(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=max_tokens,
            )
        )

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
        retries: int = 1,
    ) -> dict | list:
        """Runs a completion and parses JSON output with fence stripping and retry repair."""
        raw = self.complete_text(system_prompt, user_prompt, max_tokens=max_tokens)
        last_err: Exception | None = None
        for attempt in range(retries + 1):
            cleaned = _strip_json_fences(raw)
            try:
                return json.loads(cleaned)
            except json.JSONDecodeError as exc:
                last_err = exc
                if attempt >= retries:
                    break
                raw = self.complete_text(
                    system_prompt="You repair malformed JSON. Output ONLY valid JSON with no markdown fences or commentary.",
                    user_prompt=f"Fix this malformed JSON (error: {exc}):\n\n{raw}",
                    max_tokens=max_tokens,
                )
        raise ValueError(f"Failed to parse valid JSON from LLM response: {last_err}")

    def complete_with_images(
        self,
        system_prompt: str,
        user_text: str,
        image_data_urls: list[str],
        max_tokens: int | None = 1024,
    ) -> str:
        """Sends an OpenAI-compatible multimodal vision request with base64 data URLs."""
        content_parts: list[dict[str, object]] = [{"type": "text", "text": user_text}]
        for url in image_data_urls:
            content_parts.append({"type": "image_url", "image_url": {"url": url}})

        messages: list[dict[str, object]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content_parts},
        ]
        if self._is_ollama:
            return "".join(
                ev.text for ev in self._stream_ollama(messages, max_tokens) if ev.kind == "content"
            )
        try:
            resp = self._create_with_reasoning_fallback(
                messages=messages,
                max_tokens=max_tokens,
                stream=False,
            )
            choices = getattr(resp, "choices", [])
            if not choices:
                return ""
            msg = getattr(choices[0], "message", None)
            return str(getattr(msg, "content", "") or "")
        except APIConnectionError as exc:
            raise RuntimeError(f"Cannot connect to Vision LLM endpoint: {exc}") from exc
        except APIStatusError as exc:
            raise RuntimeError(f"Vision LLM HTTP {exc.status_code}: {exc.message}") from exc
        except Exception as exc:
            raise RuntimeError(f"Vision LLM inference error: {exc}") from exc

    @staticmethod
    def check_endpoint_and_list_models(
        base_url: str, api_key: str = "local-no-key-required"
    ) -> tuple[bool, list[str], str]:
        """Tests connectivity to the configured endpoint and returns sorted model IDs."""
        effective_key = api_key.strip() if api_key and api_key.strip() else "local-no-key-required"
        try:
            client = OpenAI(
                base_url=base_url.strip(),
                api_key=effective_key,
                timeout=httpx.Timeout(8.0, connect=4.0),
            )
            models_resp = client.models.list()
            model_ids = sorted(
                [m.id for m in getattr(models_resp, "data", []) if getattr(m, "id", None)]
            )
            return True, model_ids, f"Connected ({len(model_ids)} models available)"
        except Exception as exc:
            return False, [], f"Endpoint check failed: {exc}"
