"""Thin, swappable LLM adapters for Jarvis Core (Gemini + any OpenAI-compatible provider)."""

from __future__ import annotations

import base64
from collections.abc import Callable, Iterable, Iterator, Sequence
import json
from typing import Any, Protocol
import urllib.error
import urllib.request

from google import genai
from google.genai import types
import httpx2

from app.brain.types import ChatMessage, ContextItem
from app.config import LlmConfig, MIN_GEMINI_TIMEOUT_SECONDS, load_config, load_secret

_GEMINI_THINKING_LEVELS: dict[str, types.ThinkingLevel] = {
    "none": types.ThinkingLevel.MINIMAL,
    "minimal": types.ThinkingLevel.MINIMAL,
    "low": types.ThinkingLevel.LOW,
    "medium": types.ThinkingLevel.MEDIUM,
    "high": types.ThinkingLevel.HIGH,
}

OPENAI_COMPATIBLE_DEFAULTS: dict[str, tuple[str, str]] = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
}


class LlmAdapter(Protocol):
    """Minimal streaming interface any LLM backend must implement."""

    provider: str
    model: str

    def stream_text(
        self,
        *,
        system_instruction: str,
        messages: Sequence[ChatMessage],
        attachments: Sequence[ContextItem] = (),
    ) -> Iterator[str]: ...


def build_gemini_contents(
    messages: Sequence[ChatMessage],
    attachments: Sequence[ContextItem] = (),
) -> list[types.Content]:
    """Convert provider-agnostic messages and optional attachments into Gemini Content objects."""
    if not messages:
        raise ValueError("messages must contain at least one user message.")

    contents: list[types.Content] = []
    last_index = len(messages) - 1
    for index, msg in enumerate(messages):
        gemini_role = "user" if msg.role == "user" else "model"
        parts: list[types.Part] = []

        if index == last_index and attachments:
            for item in attachments:
                if isinstance(item.content, bytes):
                    parts.append(
                        types.Part.from_bytes(data=item.content, mime_type=item.mime_type)
                    )
                else:
                    parts.append(types.Part.from_text(text=item.content))

        parts.append(types.Part.from_text(text=msg.text))
        contents.append(types.Content(role=gemini_role, parts=parts))

    return contents


def build_openai_messages(
    system_instruction: str,
    messages: Sequence[ChatMessage],
    attachments: Sequence[ContextItem] = (),
) -> list[dict[str, Any]]:
    """Convert provider-agnostic messages and optional attachments into OpenAI chat payloads."""
    if not messages:
        raise ValueError("messages must contain at least one user message.")

    payload: list[dict[str, Any]] = [{"role": "system", "content": system_instruction}]
    last_index = len(messages) - 1
    for index, msg in enumerate(messages):
        if index == last_index and attachments:
            parts: list[dict[str, Any]] = []
            for item in attachments:
                if isinstance(item.content, bytes):
                    b64 = base64.b64encode(item.content).decode("ascii")
                    parts.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{item.mime_type};base64,{b64}"},
                        }
                    )
                else:
                    parts.append({"type": "text", "text": item.content})
            parts.append({"type": "text", "text": msg.text})
            payload.append({"role": msg.role, "content": parts})
        else:
            payload.append({"role": msg.role, "content": msg.text})

    return payload


def iter_sse_deltas(raw_lines: Iterable[bytes | str]) -> Iterator[str]:
    """Parse OpenAI-compatible Server-Sent Events (SSE) lines into spoken text deltas."""
    for raw in raw_lines:
        line = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
        stripped = line.strip()
        if not stripped or not stripped.startswith("data:"):
            continue
        data = stripped[5:].strip()
        if data == "[DONE]":
            return
        chunk = json.loads(data)
        choices = chunk.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or {}
        content = delta.get("content")
        if isinstance(content, str) and content:
            yield content


class GeminiLlmAdapter:
    """Stateless streaming Gemini Developer API adapter with explicit timeout and zero hidden retries."""

    provider = "gemini"

    def __init__(
        self,
        model: str = "gemini-3.5-flash-lite",
        *,
        thinking_level: str = "minimal",
        timeout_seconds: float = 20.0,
        api_key_env: str = "GEMINI_API_KEY",
        client: Any | None = None,
    ) -> None:
        if not model.strip():
            raise ValueError("model must not be empty.")
        level = thinking_level.strip().lower()
        if level and level not in _GEMINI_THINKING_LEVELS:
            raise ValueError(
                f"Unsupported thinking_level {thinking_level!r}; "
                f"expected one of {sorted(['', *_GEMINI_THINKING_LEVELS])}."
            )
        if timeout_seconds < MIN_GEMINI_TIMEOUT_SECONDS:
            raise ValueError(
                f"timeout_seconds must be at least {MIN_GEMINI_TIMEOUT_SECONDS:.0f}s "
                f"for Gemini API, got {timeout_seconds}."
            )
        self.model = model
        self.thinking_level = level
        self.timeout_seconds = timeout_seconds
        self.api_key_env = api_key_env or "GEMINI_API_KEY"
        self._client = client

    def _ensure_client(self) -> Any:
        if self._client is None:
            api_key = load_secret(self.api_key_env)
            http_options = types.HttpOptions(
                timeout=int(self.timeout_seconds * 1000),
                retry_options=types.HttpRetryOptions(attempts=1),
            )
            self._client = genai.Client(api_key=api_key, http_options=http_options)
        return self._client

    def _build_config(self, system_instruction: str) -> types.GenerateContentConfig:
        thinking_cfg = (
            types.ThinkingConfig(thinking_level=_GEMINI_THINKING_LEVELS[self.thinking_level])
            if self.thinking_level
            else None
        )
        return types.GenerateContentConfig(
            system_instruction=system_instruction,
            thinking_config=thinking_cfg,
        )

    def stream_text(
        self,
        *,
        system_instruction: str,
        messages: Sequence[ChatMessage],
        attachments: Sequence[ContextItem] = (),
    ) -> Iterator[str]:
        """Stream spoken answer text deltas with loud timeout/network error reporting."""
        client = self._ensure_client()
        contents = build_gemini_contents(messages, attachments=attachments)
        config = self._build_config(system_instruction)

        try:
            stream = client.models.generate_content_stream(
                model=self.model,
                contents=contents,
                config=config,
            )
        except httpx2.TimeoutException as exc:
            raise TimeoutError(
                f"LLM request timed out after {self.timeout_seconds:.0f}s "
                f"(provider=gemini, model={self.model})."
            ) from exc
        except httpx2.HTTPError as exc:
            raise RuntimeError(f"LLM network error (provider=gemini, model={self.model}): {exc}") from exc

        try:
            for chunk in stream:
                text = getattr(chunk, "text", None)
                if text:
                    yield text
        except httpx2.TimeoutException as exc:
            raise TimeoutError(
                f"LLM stream timed out after {self.timeout_seconds:.0f}s "
                f"(provider=gemini, model={self.model})."
            ) from exc
        except httpx2.HTTPError as exc:
            raise RuntimeError(
                f"LLM network error while streaming (provider=gemini, model={self.model}): {exc}"
            ) from exc
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                close()


class OpenAICompatibleLlmAdapter:
    """Zero-dependency streaming adapter for Groq, OpenAI, OpenRouter, Ollama, and any compatible API."""

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        base_url: str,
        api_key_env: str = "",
        thinking_level: str = "",
        timeout_seconds: float = 20.0,
        opener: Callable[[urllib.request.Request, float], Any] | None = None,
    ) -> None:
        if not model.strip():
            raise ValueError("model must not be empty.")
        if not base_url.strip():
            raise ValueError("base_url must not be empty.")
        if timeout_seconds <= 0:
            raise ValueError(f"timeout_seconds must be positive, got {timeout_seconds}.")
        self.provider = provider
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env.strip()
        self.thinking_level = thinking_level.strip().lower()
        self.timeout_seconds = timeout_seconds
        self._opener = opener or (lambda req, timeout: urllib.request.urlopen(req, timeout=timeout))

    def stream_text(
        self,
        *,
        system_instruction: str,
        messages: Sequence[ChatMessage],
        attachments: Sequence[ContextItem] = (),
    ) -> Iterator[str]:
        """Stream SSE text deltas from /chat/completions with hard timeout and honest errors."""
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "jarvis/0.2",
        }
        if self.api_key_env:
            headers["Authorization"] = f"Bearer {load_secret(self.api_key_env)}"

        body_dict: dict[str, Any] = {
            "model": self.model,
            "stream": True,
            "messages": build_openai_messages(
                system_instruction,
                messages,
                attachments=attachments,
            ),
        }
        if self.thinking_level:
            body_dict["reasoning_effort"] = self.thinking_level

        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body_dict).encode("utf-8"),
            headers=headers,
            method="POST",
        )

        try:
            response = self._opener(request, self.timeout_seconds)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace").strip()[:300]
            raise RuntimeError(
                f"LLM HTTP {exc.code} error (provider={self.provider}, model={self.model}): {detail}"
            ) from exc
        except TimeoutError as exc:
            raise TimeoutError(
                f"LLM request timed out after {self.timeout_seconds:.0f}s "
                f"(provider={self.provider}, model={self.model})."
            ) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise TimeoutError(
                    f"LLM request timed out after {self.timeout_seconds:.0f}s "
                    f"(provider={self.provider}, model={self.model})."
                ) from exc
            raise RuntimeError(
                f"LLM connection error (provider={self.provider}, model={self.model}): {exc.reason}"
            ) from exc

        try:
            for delta in iter_sse_deltas(response):
                yield delta
        except TimeoutError as exc:
            raise TimeoutError(
                f"LLM stream timed out after {self.timeout_seconds:.0f}s "
                f"(provider={self.provider}, model={self.model})."
            ) from exc
        finally:
            close = getattr(response, "close", None)
            if callable(close):
                close()


def build_llm(llm_cfg: LlmConfig | None = None) -> LlmAdapter:
    """Construct an LlmAdapter from LlmConfig (supports Gemini, Groq, OpenAI, and custom endpoints)."""
    cfg = llm_cfg or load_config().llm
    if cfg.provider == "gemini":
        return GeminiLlmAdapter(
            model=cfg.model,
            thinking_level=cfg.thinking_level,
            timeout_seconds=cfg.timeout_seconds,
            api_key_env=cfg.api_key_env or "GEMINI_API_KEY",
        )
    if cfg.provider in OPENAI_COMPATIBLE_DEFAULTS:
        default_url, default_key_env = OPENAI_COMPATIBLE_DEFAULTS[cfg.provider]
        return OpenAICompatibleLlmAdapter(
            provider=cfg.provider,
            model=cfg.model,
            base_url=cfg.base_url or default_url,
            api_key_env=cfg.api_key_env or default_key_env,
            thinking_level=cfg.thinking_level,
            timeout_seconds=cfg.timeout_seconds,
        )
    if cfg.provider == "openai_compatible":
        return OpenAICompatibleLlmAdapter(
            provider=cfg.provider,
            model=cfg.model,
            base_url=cfg.base_url,
            api_key_env=cfg.api_key_env,
            thinking_level=cfg.thinking_level,
            timeout_seconds=cfg.timeout_seconds,
        )
    raise ValueError(f"Unsupported LLM provider: {cfg.provider!r}")
