"""Thin, swappable LLM adapter layer for Jarvis Core (Gemini Developer API)."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any, Protocol

from google import genai
from google.genai import types
import httpx2

from app.brain.types import ChatMessage, ContextItem
from app.config import LlmConfig, MIN_LLM_TIMEOUT_SECONDS, load_config, load_secret

_THINKING_LEVEL_MAP: dict[str, types.ThinkingLevel] = {
    "minimal": types.ThinkingLevel.MINIMAL,
    "low": types.ThinkingLevel.LOW,
    "medium": types.ThinkingLevel.MEDIUM,
    "high": types.ThinkingLevel.HIGH,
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


class GeminiLlmAdapter:
    """Stateless streaming Gemini Developer API adapter with explicit timeout and zero hidden retries."""

    provider = "gemini"

    def __init__(
        self,
        model: str = "gemini-3.5-flash-lite",
        *,
        thinking_level: str = "minimal",
        timeout_seconds: float = 20.0,
        client: Any | None = None,
    ) -> None:
        if not model.strip():
            raise ValueError("model must not be empty.")
        level = thinking_level.strip().lower()
        if level and level not in _THINKING_LEVEL_MAP:
            raise ValueError(
                f"Unsupported thinking_level {thinking_level!r}; "
                f"expected one of {sorted(['', *_THINKING_LEVEL_MAP])}."
            )
        if timeout_seconds < MIN_LLM_TIMEOUT_SECONDS:
            raise ValueError(
                f"timeout_seconds must be at least {MIN_LLM_TIMEOUT_SECONDS:.0f}s, "
                f"got {timeout_seconds}."
            )
        self.model = model
        self.thinking_level = level
        self.timeout_seconds = timeout_seconds
        self._client = client

    def _ensure_client(self) -> Any:
        if self._client is None:
            api_key = load_secret("GEMINI_API_KEY")
            http_options = types.HttpOptions(
                timeout=int(self.timeout_seconds * 1000),
                retry_options=types.HttpRetryOptions(attempts=1),
            )
            self._client = genai.Client(api_key=api_key, http_options=http_options)
        return self._client

    def _build_config(self, system_instruction: str) -> types.GenerateContentConfig:
        thinking_cfg = (
            types.ThinkingConfig(thinking_level=_THINKING_LEVEL_MAP[self.thinking_level])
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
                f"(model={self.model}). Change llm.model or llm.timeout_seconds in config.toml."
            ) from exc
        except httpx2.HTTPError as exc:
            raise RuntimeError(f"LLM network error (model={self.model}): {exc}") from exc

        try:
            for chunk in stream:
                text = getattr(chunk, "text", None)
                if text:
                    yield text
        except httpx2.TimeoutException as exc:
            raise TimeoutError(
                f"LLM stream timed out after {self.timeout_seconds:.0f}s "
                f"(model={self.model}). Change llm.model or llm.timeout_seconds in config.toml."
            ) from exc
        except httpx2.HTTPError as exc:
            raise RuntimeError(f"LLM network error while streaming (model={self.model}): {exc}") from exc
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                close()


def build_llm(llm_cfg: LlmConfig | None = None) -> LlmAdapter:
    """Construct an LlmAdapter from LlmConfig (or default config.toml)."""
    cfg = llm_cfg or load_config().llm
    if cfg.provider == "gemini":
        return GeminiLlmAdapter(
            model=cfg.model,
            thinking_level=cfg.thinking_level,
            timeout_seconds=cfg.timeout_seconds,
        )
    raise ValueError(f"Unsupported LLM provider: {cfg.provider!r}")
