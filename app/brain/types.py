"""Core data types shared between Jarvis Core and any Shell (voice, text, desktop panel)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Role = Literal["user", "assistant"]
ContextKind = Literal["screenshot", "text"]


@dataclass(frozen=True)
class ChatMessage:
    """Provider-agnostic conversational message passed to an LLM adapter."""

    role: Role
    text: str


@dataclass(frozen=True)
class ContextItem:
    """Structured non-transcript context attached to a turn (e.g., Step 4 screenshot)."""

    kind: ContextKind
    content: bytes | str
    mime_type: str = "text/plain"
    label: str = ""


@dataclass(frozen=True)
class TurnInput:
    """UI-agnostic input passed from any Shell into JarvisCore."""

    session_id: int
    text: str
    attachments: tuple[ContextItem, ...] = ()


@dataclass(frozen=True)
class TurnResult:
    """Structured outcome of a completed or cancelled Core turn."""

    user_text: str
    assistant_text: str
    ttft_seconds: float | None
    llm_seconds: float
    model: str
    cancelled: bool
