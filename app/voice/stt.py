"""Step 1B: Live incremental offline Speech-to-Text (Silero VAD + Parakeet TDT 0.6B on CPU)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import queue
import threading
import time
from typing import Any, Callable, Iterator, Literal, Protocol, cast

import numpy as np
from onnx_asr.vad import AudioChunk, AudioStream, iter_vad_frames, segment_chunks
from pynput import keyboard
import sounddevice as sd

from app.config import SttConfig, load_config
from app.voice.recorder import (
    CHANNELS,
    DTYPE,
    PauseSafeRecorder,
    RecorderController,
    play_cue,
)

CPU_PROVIDERS = ["CPUExecutionProvider"]
SUPPORTED_SAMPLE_RATES = (8_000, 16_000)


@dataclass(frozen=True)
class LiveVadOptions:
    """Silero VAD segmentation parameters tuned for pause-safe live clauses."""

    threshold: float = 0.5
    neg_threshold: float = 0.35
    min_speech_duration_ms: float = 150.0
    min_silence_duration_ms: float = 500.0
    speech_pad_ms: float = 100.0
    max_speech_duration_s: float = 20.0


@dataclass(frozen=True)
class TranscriptionResult:
    """Final transcript produced when a live recording session finishes."""

    text: str
    segments: tuple[str, ...]
    flush_latency_seconds: float
    backend: str
    model: str


class SttBackend(Protocol):
    """Minimal contract any live STT backend must implement."""

    name: str
    model: str

    def warmup(self) -> float: ...

    def start_stream(
        self,
        sample_rate: int = 16_000,
        on_segment: Callable[[str], None] | None = None,
    ) -> LiveTranscriptionSession: ...


def pcm_int16_to_float32(pcm_bytes: bytes) -> np.ndarray:
    """Convert little-endian int16 PCM bytes into normalized float32 samples in [-1.0, 1.0]."""
    if len(pcm_bytes) % 2 != 0:
        raise ValueError(f"PCM byte length ({len(pcm_bytes)}) must be a multiple of 2 bytes.")
    if not pcm_bytes:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0


def _load_onnx_parakeet(
    model_name: str,
    quantization: str | None,
    model_path: Path | None,
) -> tuple[Any, Any]:
    """Load Parakeet ONNX ASR and Silero VAD strictly on CPU (0 GPU VRAM)."""
    import onnx_asr

    asr = onnx_asr.load_model(
        model_name,
        path=model_path,
        quantization=quantization,
        providers=CPU_PROVIDERS,
    )
    vad_adapter = onnx_asr.load_vad("silero", providers=CPU_PROVIDERS)
    return asr, vad_adapter.vad


class LiveTranscriptionSession:
    """Streams 32 ms PCM chunks through Silero VAD + Parakeet on one background worker thread."""

    def __init__(
        self,
        *,
        asr: Any,
        vad: Any,
        asr_lock: threading.Lock,
        sample_rate: Literal[8_000, 16_000],
        backend_name: str,
        model_name: str,
        vad_options: LiveVadOptions | None = None,
        on_segment: Callable[[str], None] | None = None,
    ) -> None:
        if sample_rate not in SUPPORTED_SAMPLE_RATES:
            raise ValueError(
                f"Unsupported sample_rate {sample_rate}; expected one of {SUPPORTED_SAMPLE_RATES}."
            )
        self._asr = asr
        self._vad = vad
        self._asr_lock = asr_lock
        self._sample_rate = sample_rate
        self._backend_name = backend_name
        self._model_name = model_name
        self._vad_options = vad_options or LiveVadOptions()
        self._on_segment = on_segment

        self._queue: queue.Queue[bytes | None] = queue.Queue()
        self._cancelled = threading.Event()
        self._closed = False
        self._segments: list[str] = []
        self._error: BaseException | None = None

        self._worker = threading.Thread(
            target=self._run_worker,
            name="jarvis-stt-worker",
            daemon=True,
        )
        self._worker.start()

    def push_chunk(self, pcm_bytes: bytes) -> None:
        """Enqueue one raw int16 PCM chunk from PortAudio's real-time callback (non-blocking)."""
        if not pcm_bytes or self._closed or self._cancelled.is_set():
            return
        self._queue.put_nowait(pcm_bytes)

    def _run_worker(self) -> None:
        buffered_chunks: list[np.ndarray] = []
        buffered_start = 0

        def iter_chunks() -> Iterator[AudioChunk]:
            while not self._cancelled.is_set():
                pcm = self._queue.get()
                if pcm is None or self._cancelled.is_set():
                    return
                samples = pcm_int16_to_float32(pcm)
                if samples.size == 0:
                    continue
                buffered_chunks.append(samples)
                yield AudioChunk(
                    samples.reshape(1, -1),
                    np.array([samples.size], dtype=np.int64),
                )

        try:
            stream = AudioStream(iter_chunks(), batch_size=1)
            frames = iter_vad_frames(self._vad, stream, self._sample_rate)
            spans = segment_chunks(
                frames,
                self._sample_rate,
                batch_size=1,
                threshold=self._vad_options.threshold,
                neg_threshold=self._vad_options.neg_threshold,
                min_speech_duration_ms=self._vad_options.min_speech_duration_ms,
                min_silence_duration_ms=self._vad_options.min_silence_duration_ms,
                speech_pad_ms=self._vad_options.speech_pad_ms,
                max_speech_duration_s=self._vad_options.max_speech_duration_s,
            )

            for span in spans:
                if self._cancelled.is_set():
                    return
                if not buffered_chunks:
                    continue

                audio = (
                    buffered_chunks[0]
                    if len(buffered_chunks) == 1
                    else np.concatenate(buffered_chunks)
                )
                rel_start = max(0, span.start_sample - buffered_start)
                rel_end = min(audio.size, span.end_sample - buffered_start)

                # Drop already-emitted samples so RAM stays bounded on long recordings.
                tail = audio[rel_end:].copy()
                buffered_chunks[:] = [tail] if tail.size > 0 else []
                buffered_start += rel_end

                if rel_end <= rel_start:
                    continue

                segment_audio = audio[rel_start:rel_end]
                with self._asr_lock:
                    if self._cancelled.is_set():
                        return
                    raw_text = self._asr.recognize(segment_audio, sample_rate=self._sample_rate)

                if self._cancelled.is_set():
                    return

                cleaned = str(raw_text).strip()
                if cleaned:
                    self._segments.append(cleaned)
                    if self._on_segment is not None:
                        self._on_segment(cleaned)
        except BaseException as exc:
            if not self._cancelled.is_set():
                self._error = exc

    def finish(self) -> TranscriptionResult:
        """Close the audio stream, flush any remaining speech tail, and return the transcript."""
        t0 = time.perf_counter()
        if not self._closed:
            self._closed = True
            self._queue.put_nowait(None)
        self._worker.join()
        elapsed = time.perf_counter() - t0

        if self._cancelled.is_set():
            return TranscriptionResult(
                text="",
                segments=(),
                flush_latency_seconds=elapsed,
                backend=self._backend_name,
                model=self._model_name,
            )
        if self._error is not None:
            raise self._error

        segments = tuple(self._segments)
        return TranscriptionResult(
            text=" ".join(segments),
            segments=segments,
            flush_latency_seconds=elapsed,
            backend=self._backend_name,
            model=self._model_name,
        )

    def cancel(self) -> None:
        """Abort this session immediately, discarding queued audio and partial transcripts."""
        self._cancelled.set()
        self._closed = True
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._queue.put_nowait(None)


class ParakeetStt:
    """Offline CPU Parakeet TDT 0.6B + Silero VAD live streaming STT backend."""

    name = "parakeet"

    def __init__(
        self,
        model: str = "nemo-parakeet-tdt-0.6b-v2",
        quantization: str = "int8",
        model_path: str = "",
        vad_options: LiveVadOptions | None = None,
        loader: Callable[[str, str | None, Path | None], tuple[Any, Any]] | None = None,
    ) -> None:
        self.model = model
        self.quantization = quantization.strip() or None
        self.model_path = Path(model_path).expanduser() if model_path.strip() else None
        self.vad_options = vad_options or LiveVadOptions()
        self._loader = loader or _load_onnx_parakeet
        self._asr: Any | None = None
        self._vad: Any | None = None
        self._asr_lock = threading.Lock()

    def _ensure_loaded(self) -> tuple[Any, Any]:
        if self._asr is None or self._vad is None:
            if self.model_path is not None and not self.model_path.exists():
                raise FileNotFoundError(
                    f"Configured STT model_path does not exist: {self.model_path}"
                )
            self._asr, self._vad = self._loader(
                self.model,
                self.quantization,
                self.model_path,
            )
        return self._asr, self._vad

    def warmup(self) -> float:
        """Load ONNX weights into RAM once and return load duration in seconds."""
        t0 = time.perf_counter()
        self._ensure_loaded()
        return time.perf_counter() - t0

    def start_stream(
        self,
        sample_rate: int = 16_000,
        on_segment: Callable[[str], None] | None = None,
    ) -> LiveTranscriptionSession:
        """Start a new pause-safe live transcription session for one voice turn."""
        if sample_rate not in SUPPORTED_SAMPLE_RATES:
            raise ValueError(
                f"Unsupported sample_rate {sample_rate}; expected one of {SUPPORTED_SAMPLE_RATES}."
            )
        asr, vad = self._ensure_loaded()
        return LiveTranscriptionSession(
            asr=asr,
            vad=vad,
            asr_lock=self._asr_lock,
            sample_rate=cast(Literal[8_000, 16_000], sample_rate),
            backend_name=self.name,
            model_name=self.model,
            vad_options=self.vad_options,
            on_segment=on_segment,
        )


def build_stt(stt_cfg: SttConfig | None = None) -> SttBackend:
    """Create a live STT backend from SttConfig (or default config.toml)."""
    cfg = stt_cfg or load_config().stt
    if cfg.backend == "parakeet":
        return ParakeetStt(
            model=cfg.model,
            quantization=cfg.quantization,
            model_path=cfg.model_path,
        )
    if cfg.backend == "groq":
        raise NotImplementedError(
            "Groq Whisper STT backend is not implemented yet. "
            "Use stt.backend = 'parakeet' in config.toml."
        )
    raise ValueError(f"Unsupported STT backend: {cfg.backend!r}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Jarvis v0.2 Step 1B: live incremental offline Parakeet Speech-to-Text."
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
    return parser.parse_args(argv)


def run_live_stt(
    input_device: int | None = None,
    output_device: int | None = None,
) -> None:
    """End-to-end Step 1 check: Alt+B push-to-finish recording with live Silero+Parakeet STT."""
    cfg = load_config()
    sd.check_input_settings(
        device=input_device,
        samplerate=cfg.stt.sample_rate,
        channels=CHANNELS,
        dtype=DTYPE,
    )
    in_name = sd.query_devices(input_device, "input")["name"]

    print(
        f"Loading STT [{cfg.stt.backend}: {cfg.stt.model} ({cfg.stt.quantization or 'fp32'})] "
        "on CPU..."
    )
    print("(First run downloads ~650 MB into your Hugging Face cache; future runs are 100% offline.)")
    stt = build_stt(cfg.stt)
    load_sec = stt.warmup()
    print(f"STT ready in {load_sec:.2f}s.")

    controller = RecorderController()
    recorder = PauseSafeRecorder(
        sample_rate=cfg.stt.sample_rate,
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
    print(
        f"Hotkeys: {cfg.hotkeys.voice} (start/stop) | "
        f"{cfg.hotkeys.cancel} (cancel) | Ctrl+C to quit"
    )

    active_session: LiveTranscriptionSession | None = None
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
                session = stt.start_stream(
                    sample_rate=cfg.stt.sample_rate,
                    on_segment=lambda seg: print(f"[STT partial] {seg}", flush=True),
                )
                recorder.on_chunk = session.push_chunk
                try:
                    recorder.start()
                except Exception:
                    recorder.on_chunk = None
                    session.cancel()
                    raise
                active_session = session
                play_cue(transition.cue, output_device=output_device)
                print("\n[REC] Listening... (pauses never cut you off; press hotkey again when done)")
            elif transition.action == "stop":
                recording = recorder.stop()
                recorder.on_chunk = None
                session = active_session
                active_session = None
                play_cue(transition.cue, output_device=output_device)
                if session is None:
                    continue

                result = session.finish()
                print(
                    f"[STT] Recorded {recording.duration_seconds:.2f}s | "
                    f"segments={len(result.segments)} | "
                    f"tail_flush={result.flush_latency_seconds:.2f}s"
                )
                print(f">>> {result.text or '(no speech detected)'}")
            elif transition.action == "cancel":
                recorder.cancel()
                recorder.on_chunk = None
                if active_session is not None:
                    active_session.cancel()
                    active_session = None
                play_cue(transition.cue, output_device=output_device)
                print("[REC] Cancelled and discarded audio.")
    finally:
        hotkeys.stop()
        recorder.on_chunk = None
        if recorder.is_recording:
            recorder.cancel()
        if active_session is not None:
            active_session.cancel()


def main() -> None:
    args = parse_args()
    try:
        run_live_stt(
            input_device=args.input_device,
            output_device=args.output_device,
        )
    except KeyboardInterrupt:
        print("\nExiting STT.")
    except (FileNotFoundError, NotImplementedError, RuntimeError, ValueError, sd.PortAudioError) as exc:
        print(f"\nSTT error: {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
