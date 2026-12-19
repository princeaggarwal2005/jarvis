"""Pure state machine for Jarvis hotkeys, Brain-Dump mode, and idle auto-sleep."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

Hotkey = Literal["alt+j", "alt+b"]
CueKind = Literal["wake", "send", "sleep"]

DEFAULT_DEBOUNCE_SECONDS = 0.30
DEFAULT_IDLE_TIMEOUT_SECONDS = 60.0


class Mode(StrEnum):
    """Lifecycle states for Jarvis voice turns."""

    SLEEPING = "SLEEPING"
    NORMAL = "NORMAL"
    BRAINDUMP_LISTENING = "BRAINDUMP_LISTENING"
    BRAINDUMP_REPLYING = "BRAINDUMP_REPLYING"


@dataclass(frozen=True)
class Transition:
    """Declarative outcome describing the state change and requested side effects."""

    prev_mode: Mode
    next_mode: Mode
    debounced: bool = False
    open_session: bool = False
    close_session: bool = False
    manual_vad: bool = False
    send_activity_start: bool = False
    send_activity_end: bool = False
    drain_speaker: bool = False
    mic_active: bool = False
    cue: CueKind | None = None
    reason: str = ""


class TurnController:
    """Manages mode transitions, hotkey debouncing, and idle auto-sleep."""

    def __init__(
        self,
        idle_timeout: float = DEFAULT_IDLE_TIMEOUT_SECONDS,
        debounce_seconds: float = DEFAULT_DEBOUNCE_SECONDS,
    ) -> None:
        if idle_timeout <= 0:
            raise ValueError("idle_timeout must be positive")
        if debounce_seconds < 0:
            raise ValueError("debounce_seconds must be non-negative")
        self.idle_timeout = idle_timeout
        self.debounce_seconds = debounce_seconds
        self.mode: Mode = Mode.SLEEPING
        self.last_activity_at: float = 0.0
        self.reply_in_progress: bool = False
        self._last_hotkey_at: dict[Hotkey, float] = {}

    def record_activity(self, now: float) -> None:
        """Reset the idle timer when user speech or model output occurs."""
        self.last_activity_at = now

    def mark_reply_active(self, active: bool, now: float) -> None:
        """Track whether the model is currently streaming a spoken reply."""
        self.reply_in_progress = active
        self.last_activity_at = now

    def handle_hotkey(self, hotkey: Hotkey, now: float) -> Transition:
        """Process a hotkey press and return the resulting state Transition."""
        last_time = self._last_hotkey_at.get(hotkey)
        if last_time is not None and (now - last_time) < self.debounce_seconds:
            return Transition(
                prev_mode=self.mode,
                next_mode=self.mode,
                debounced=True,
                mic_active=self.mode in (Mode.NORMAL, Mode.BRAINDUMP_LISTENING),
                reason=f"debounced {hotkey}",
            )
        self._last_hotkey_at[hotkey] = now

        if hotkey == "alt+j":
            return self._handle_alt_j(now)
        if hotkey == "alt+b":
            return self._handle_alt_b(now)
        raise ValueError(f"Unsupported hotkey: {hotkey}")

    def _handle_alt_j(self, now: float) -> Transition:
        if self.mode == Mode.SLEEPING:
            self.mode = Mode.NORMAL
            self.reply_in_progress = False
            self.last_activity_at = now
            return Transition(
                prev_mode=Mode.SLEEPING,
                next_mode=Mode.NORMAL,
                open_session=True,
                manual_vad=False,
                mic_active=True,
                cue="wake",
                reason="wake to NORMAL mode",
            )

        prev = self.mode
        self.mode = Mode.SLEEPING
        self.reply_in_progress = False
        return Transition(
            prev_mode=prev,
            next_mode=Mode.SLEEPING,
            close_session=True,
            drain_speaker=True,
            mic_active=False,
            cue="sleep",
            reason=f"sleep from {prev.value}",
        )

    def _handle_alt_b(self, now: float) -> Transition:
        if self.mode == Mode.SLEEPING:
            self.mode = Mode.BRAINDUMP_LISTENING
            self.reply_in_progress = False
            self.last_activity_at = now
            return Transition(
                prev_mode=Mode.SLEEPING,
                next_mode=Mode.BRAINDUMP_LISTENING,
                open_session=True,
                manual_vad=True,
                send_activity_start=True,
                mic_active=True,
                cue="wake",
                reason="wake to BRAINDUMP_LISTENING",
            )

        if self.mode == Mode.BRAINDUMP_LISTENING:
            self.mode = Mode.BRAINDUMP_REPLYING
            self.reply_in_progress = False
            self.last_activity_at = now
            return Transition(
                prev_mode=Mode.BRAINDUMP_LISTENING,
                next_mode=Mode.BRAINDUMP_REPLYING,
                send_activity_end=True,
                mic_active=False,
                cue="send",
                reason="end brain-dump input and wait for reply",
            )

        if self.mode == Mode.BRAINDUMP_REPLYING:
            self.mode = Mode.BRAINDUMP_LISTENING
            self.reply_in_progress = False
            self.last_activity_at = now
            return Transition(
                prev_mode=Mode.BRAINDUMP_REPLYING,
                next_mode=Mode.BRAINDUMP_LISTENING,
                drain_speaker=True,
                send_activity_start=True,
                mic_active=True,
                cue="wake",
                reason="interrupt reply and start next brain-dump turn",
            )

        return Transition(
            prev_mode=Mode.NORMAL,
            next_mode=Mode.NORMAL,
            mic_active=True,
            reason="ignored Alt+B in NORMAL mode (press Alt+J to sleep first)",
        )

    def check_idle_timeout(self, now: float) -> Transition | None:
        """Return a sleep transition if an eligible active mode has been idle long enough."""
        if self.mode not in (Mode.NORMAL, Mode.BRAINDUMP_REPLYING):
            return None
        if self.reply_in_progress:
            return None
        if (now - self.last_activity_at) < self.idle_timeout:
            return None

        prev = self.mode
        self.mode = Mode.SLEEPING
        self.reply_in_progress = False
        return Transition(
            prev_mode=prev,
            next_mode=Mode.SLEEPING,
            close_session=True,
            drain_speaker=True,
            mic_active=False,
            cue="sleep",
            reason=f"idle timeout ({self.idle_timeout:.0f}s) in {prev.value}",
        )
