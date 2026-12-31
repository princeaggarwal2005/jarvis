"""Thin, zero-dependency OpenAI-compatible streaming LLM adapter for Jarvis Core."""

from __future__ import annotations

import base64
from collections.abc import Callable, Iterable, Iterator, Sequence
import json
from typing import Any, Protocol
import urllib.error
import urllib.request

from app.brain.types import ChatMessage, ContextItem
from app.config import LlmConfig, load_config, load_secret

OPENAI_COMPATIBLE_DEFAULTS: dict[str, tuple[str, str]] = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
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


class OpenAICompatibleLlmAdapter:
    """Zero-dependency streaming adapter for Groq, OpenAI, Gemini, OpenRouter, Ollama, and custom APIs."""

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
    """Construct an OpenAI-compatible LlmAdapter from LlmConfig."""
    cfg = llm_cfg or load_config().llm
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
