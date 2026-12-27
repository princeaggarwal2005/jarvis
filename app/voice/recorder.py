"""Step 1A: Pause-safe push-to-finish audio recorder for Jarvis v0.2 (zero v0.1 Live imports)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
import queue
import tempfile
import threading
import time
from typing import Callable, Literal
import wave

import numpy as np
from pynput import keyboard
import sounddevice as sd

from app.config import load_config

DEFAULT_SAMPLE_RATE = 16_000
CHANNELS = 1
DTYPE = "int16"
SAMPLE_WIDTH_BYTES = 2
BLOCKSIZE = 512  # 512 frames at 16 kHz = 32 ms (1024 bytes) per chunk
DEFAULT_DEBOUNCE_SECONDS = 0.30

CHIME_SAMPLE_RATE = 24_000
CHIME_AMPLITUDE = 0.12

CueKind = Literal["start", "stop", "cancel"]
CUE_TONES: dict[CueKind, tuple[tuple[float, int], ...]] = {
    "start": ((523.25, 55), (659.25, 65)),   # Soft rising C5 -> E5
    "stop": ((587.33, 95),),                 # Soft D5 confirm
    "cancel": ((523.25, 55), (392.00, 65)),  # Soft falling C5 -> G4
}


class RecorderState(StrEnum):
    """Two-state lifecycle for push-to-finish voice capture."""

    IDLE = "IDLE"
    RECORDING = "RECORDING"


@dataclass(frozen=True)
class ToggleResult:
    """Declarative transition produced by RecorderController."""

    prev_state: RecorderState
    next_state: RecorderState
    action: Literal["none", "start", "stop", "cancel"]
    debounced: bool = False
    cue: CueKind | None = None
    reason: str = ""


@dataclass(frozen=True)
class RecordingResult:
    """Captured audio payload produced when a recording stops."""

    pcm_bytes: bytes
    sample_rate: int
    duration_seconds: float
    wav_path: Path | None
    status_warnings: int = 0


class RecorderController:
    """Pure, hardware-free state machine for pause-safe push-to-finish recording."""

    def __init__(self, debounce_seconds: float = DEFAULT_DEBOUNCE_SECONDS) -> None:
        if debounce_seconds < 0:
            raise ValueError("debounce_seconds must be non-negative.")
        self.debounce_seconds = debounce_seconds
        self.state: RecorderState = RecorderState.IDLE
        self._last_event_at: dict[str, float] = {}

    def _is_debounced(self, key: str, now: float) -> bool:
        last = self._last_event_at.get(key)
        if last is not None and (now - last) < self.debounce_seconds:
            return True
        self._last_event_at[key] = now
        return False

    def toggle(self, now: float) -> ToggleResult:
        """Toggle between IDLE and RECORDING (pauses never auto-stop recording)."""
        if self._is_debounced("toggle", now):
            return ToggleResult(
                prev_state=self.state,
                next_state=self.state,
                action="none",
                debounced=True,
                reason="debounced toggle",
            )

        if self.state == RecorderState.IDLE:
            self.state = RecorderState.RECORDING
            return ToggleResult(
                prev_state=RecorderState.IDLE,
                next_state=RecorderState.RECORDING,
                action="start",
                cue="start",
                reason="start recording",
            )

        self.state = RecorderState.IDLE
        return ToggleResult(
            prev_state=RecorderState.RECORDING,
            next_state=RecorderState.IDLE,
            action="stop",
            cue="stop",
            reason="stop recording",
        )

    def cancel(self, now: float) -> ToggleResult:
        """Abort an in-progress recording and discard audio without sending."""
        if self._is_debounced("cancel", now):
            return ToggleResult(
                prev_state=self.state,
                next_state=self.state,
                action="none",
                debounced=True,
                reason="debounced cancel",
            )

        if self.state == RecorderState.IDLE:
            return ToggleResult(
                prev_state=RecorderState.IDLE,
                next_state=RecorderState.IDLE,
                action="none",
                reason="cancel ignored while idle",
            )

        self.state = RecorderState.IDLE
        return ToggleResult(
            prev_state=RecorderState.RECORDING,
            next_state=RecorderState.IDLE,
            action="cancel",
            cue="cancel",
            reason="cancelled recording",
        )


def generate_chime(
    freq_hz: float,
    duration_ms: int = 90,
    amplitude: float = CHIME_AMPLITUDE,
    sample_rate: int = CHIME_SAMPLE_RATE,
) -> np.ndarray:
    """Generate a soft float32 sine tone with cosine fade-in/out to prevent speaker clicks."""
    num_samples = int(sample_rate * duration_ms / 1000)
    if num_samples <= 0:
        return np.zeros(0, dtype=np.float32)
    t = np.arange(num_samples, dtype=np.float64) / sample_rate
    sine = np.sin(2.0 * np.pi * freq_hz * t)
    fade_samples = min(int(sample_rate * 0.015), num_samples // 2)
    envelope = np.ones(num_samples, dtype=np.float64)
    if fade_samples > 0:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade_samples) / fade_samples))
        envelope[:fade_samples] = ramp
        envelope[-fade_samples:] = ramp[::-1]
    return (sine * envelope * amplitude).astype(np.float32)


def play_cue(cue: CueKind | None, output_device: int | None = None) -> None:
    """Play a soft non-blocking chime for recording state feedback."""
    if cue is None:
        return
    tones = [generate_chime(freq_hz, duration_ms) for freq_hz, duration_ms in CUE_TONES[cue]]
    waveform = np.concatenate(tones) if tones else np.zeros(0, dtype=np.float32)
    if waveform.size > 0:
        sd.play(waveform, samplerate=CHIME_SAMPLE_RATE, device=output_device, blocking=False)


def pcm_duration_seconds(
    pcm_bytes: bytes,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    channels: int = CHANNELS,
) -> float:
    """Compute exact duration in seconds for mono/multi-channel int16 PCM bytes."""
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive.")
    if channels <= 0:
        raise ValueError("channels must be positive.")
    bytes_per_frame = channels * SAMPLE_WIDTH_BYTES
    if len(pcm_bytes) % bytes_per_frame != 0:
        raise ValueError(
            f"PCM byte length ({len(pcm_bytes)}) is not aligned to {bytes_per_frame}-byte frames."
        )
    frames = len(pcm_bytes) // bytes_per_frame
    return frames / sample_rate


def write_pcm_wav(
    wav_path: Path,
    pcm_bytes: bytes,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    channels: int = CHANNELS,
) -> float:
    """Write int16 PCM bytes to a standard WAV file and return its duration in seconds."""
    duration = pcm_duration_seconds(pcm_bytes, sample_rate=sample_rate, channels=channels)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(SAMPLE_WIDTH_BYTES)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm_bytes)
    return duration


class PauseSafeRecorder:
    """Captures 16 kHz mono int16 PCM across unlimited pauses until stop() or cancel()."""

    def __init__(
        self,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        input_device: int | None = None,
        output_device: int | None = None,
        on_chunk: Callable[[bytes], None] | None = None,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive.")
        self.sample_rate = sample_rate
        self.input_device = input_device
        self.output_device = output_device
        self.on_chunk = on_chunk

        self._lock = threading.Lock()
        self._chunks: list[bytes] = []
        self._status_warnings = 0
        self._stream: sd.InputStream | None = None

    @property
    def is_recording(self) -> bool:
        return self._stream is not None

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: object,
        status: sd.CallbackFlags,
    ) -> None:
        # Runs on PortAudio's real-time audio thread: keep work strictly memory-only and fast.
        pcm = indata.tobytes()
        with self._lock:
            self._chunks.append(pcm)
            if status:
                self._status_warnings += 1
        if self.on_chunk is not None:
            self.on_chunk(pcm)

    def start(self) -> None:
        """Open the microphone InputStream and begin buffering audio chunks."""
        if self._stream is not None:
            raise RuntimeError("Recorder is already active.")
        with self._lock:
            self._chunks.clear()
            self._status_warnings = 0

        stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=CHANNELS,
            dtype=DTYPE,
            blocksize=BLOCKSIZE,
            device=self.input_device,
            callback=self._audio_callback,
        )
        stream.start()
        self._stream = stream

    def _close_stream(self) -> tuple[bytes, int]:
        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                stream.stop()
            finally:
                stream.close()
        with self._lock:
            pcm = b"".join(self._chunks)
            warnings = self._status_warnings
            self._chunks.clear()
            self._status_warnings = 0
        return pcm, warnings

    def stop(self, wav_path: Path | None = None) -> RecordingResult:
        """Stop capture, optionally save a WAV file, and return the recorded audio."""
        pcm, warnings = self._close_stream()
        duration = pcm_duration_seconds(pcm, sample_rate=self.sample_rate, channels=CHANNELS)
        saved_path: Path | None = None
        if wav_path is not None and pcm:
            write_pcm_wav(wav_path, pcm, sample_rate=self.sample_rate, channels=CHANNELS)
            saved_path = wav_path
        return RecordingResult(
            pcm_bytes=pcm,
            sample_rate=self.sample_rate,
            duration_seconds=duration,
            wav_path=saved_path,
            status_warnings=warnings,
        )

    def cancel(self) -> None:
        """Stop capture and discard all buffered audio."""
        self._close_stream()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Jarvis v0.2 Step 1A: pause-safe push-to-finish hotkey recorder."
    )
    parser.add_argument(
        "--input-device",
        type=int,
        default=None,
        help="Input device index (default: Windows system default).",
    )
    parser.add_argument(
        "--output-device",
        type=int,
        default=None,
        help="Output device index for soft chimes (default: Windows system default).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output WAV path (default: temp directory jarvis_recording.wav).",
    )
    return parser.parse_args(argv)


def run_cli(
    input_device: int | None = None,
    output_device: int | None = None,
    out_path: Path | None = None,
) -> None:
    """Interactive hotkey loop to test pause-safe recording end-to-end."""
    cfg = load_config()
    sample_rate = cfg.stt.sample_rate
    sd.check_input_settings(
        device=input_device,
        samplerate=sample_rate,
        channels=CHANNELS,
        dtype=DTYPE,
    )
    in_name = sd.query_devices(input_device, "input")["name"]
    target_wav = out_path or (Path(tempfile.gettempdir()) / "jarvis_recording.wav")

    controller = RecorderController()
    recorder = PauseSafeRecorder(
        sample_rate=sample_rate,
        input_device=input_device,
        output_device=output_device,
    )
    events: queue.Queue[Literal["toggle", "cancel"]] = queue.Queue()

    hotkeys = keyboard.GlobalHotKeys(
        {
            cfg.hotkeys.voice: lambda: events.put("toggle"),
            cfg.hotkeys.cancel: lambda: events.put("cancel"),
        }
    )

    print(f"Input  : [{input_device if input_device is not None else 'default'}] {in_name}")
    print(f"Format : {sample_rate} Hz, mono, {DTYPE}")
    print(f"Hotkeys: {cfg.hotkeys.voice} (start/stop) | {cfg.hotkeys.cancel} (cancel) | Ctrl+C to quit")
    print(f"Output : {target_wav}")

    hotkeys.start()
    try:
        while True:
            try:
                event = events.get(timeout=0.25)
            except queue.Empty:
                continue

            now = time.monotonic()
            transition = controller.toggle(now) if event == "toggle" else controller.cancel(now)
            if transition.debounced or transition.action == "none":
                continue

            if transition.action == "start":
                recorder.start()
                play_cue(transition.cue, output_device=output_device)
                print("[REC] Recording... (pauses will NOT cut you off; press hotkey again to finish)")
            elif transition.action == "stop":
                result = recorder.stop(wav_path=target_wav)
                play_cue(transition.cue, output_device=output_device)
                if result.wav_path is None:
                    print("[REC] Stopped (0.00s — no audio captured).")
                else:
                    warn_note = (
                        f" | warnings={result.status_warnings}" if result.status_warnings else ""
                    )
                    print(
                        f"[REC] Saved {result.duration_seconds:.2f}s "
                        f"({len(result.pcm_bytes):,} bytes) -> {result.wav_path}{warn_note}"
                    )
            elif transition.action == "cancel":
                recorder.cancel()
                play_cue(transition.cue, output_device=output_device)
                print("[REC] Cancelled and discarded audio.")
    finally:
        hotkeys.stop()
        if recorder.is_recording:
            recorder.cancel()


def main() -> None:
    args = parse_args()
    try:
        run_cli(
            input_device=args.input_device,
            output_device=args.output_device,
            out_path=args.out,
        )
    except KeyboardInterrupt:
        print("\nExiting recorder.")
    except (RuntimeError, ValueError, sd.PortAudioError) as exc:
        print(f"\nRecorder error: {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
