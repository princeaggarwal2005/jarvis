"""Step 2: Interruptible ultra-fast offline Text-to-Speech (Piper ONNX on CPU with 50 ms cancel slices)."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
import json
from pathlib import Path
import queue
import threading
import time
from typing import Any, Protocol

import numpy as np
from pynput import keyboard
import sounddevice as sd

from app.config import TtsConfig, load_config

CPU_PROVIDERS = ["CPUExecutionProvider"]
DEFAULT_SAMPLE_RATE = 22_050
SLICE_DURATION_MS = 50
INTER_SENTENCE_PAUSE_SECONDS = 0.10
MAX_SENTENCE_CHARS = 350
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "jarvis" / "piper"

_SENTENCE_ENDINGS = frozenset(".?!")
_CLOSING_CHARS = frozenset("\"'”’)]}")
_CLAUSE_BREAKS = (", ", "; ", ": ")


@dataclass(frozen=True)
class SpeechResult:
    """Measured outcome of one spoken turn or streaming TTS call."""

    ttfa_seconds: float | None
    total_seconds: float
    sentences_spoken: int
    cancelled: bool
    backend: str
    voice: str


class TtsBackend(Protocol):
    """Minimal contract any TTS backend must implement."""

    name: str
    voice: str

    def warmup(self) -> float: ...

    def synthesize(self, text: str) -> tuple[np.ndarray, int]: ...


def _clean_spoken_chunk(text: str) -> str | None:
    """Normalize whitespace and drop fragments with no speakable alphanumeric characters."""
    cleaned = " ".join(text.split())
    if not cleaned or not any(ch.isalnum() for ch in cleaned):
        return None
    return cleaned


def _find_sentence_split(buffer: str, max_chars: int) -> int | None:
    """Return the split index for the first complete sentence or safe overflow break in buffer."""
    nl = buffer.find("\n")
    if nl != -1 and nl < max_chars:
        return nl + 1

    limit = min(len(buffer), max_chars)
    for i in range(limit):
        if buffer[i] in _SENTENCE_ENDINGS:
            end = i + 1
            while end < len(buffer) and buffer[end] in _CLOSING_CHARS:
                end += 1
            if end < len(buffer) and buffer[end].isspace():
                return end

    if len(buffer) >= max_chars:
        window = buffer[:max_chars]
        for sep in _CLAUSE_BREAKS:
            pos = window.rfind(sep)
            if pos > 0:
                return pos + len(sep)
        space = window.rfind(" ")
        if space > 0:
            return space + 1
        return max_chars

    return None


def iter_sentences(
    chunks: Iterable[str],
    max_chars: int = MAX_SENTENCE_CHARS,
) -> Iterator[str]:
    """Incrementally split any text/token stream into speakable sentences."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive.")

    buffer = ""
    for chunk in chunks:
        if not chunk:
            continue
        buffer += chunk
        while True:
            split_at = _find_sentence_split(buffer, max_chars)
            if split_at is None:
                break
            candidate = _clean_spoken_chunk(buffer[:split_at])
            buffer = buffer[split_at:].lstrip()
            if candidate is not None:
                yield candidate

    while buffer:
        if len(buffer) <= max_chars:
            candidate = _clean_spoken_chunk(buffer)
            if candidate is not None:
                yield candidate
            break
        split_at = _find_sentence_split(buffer, max_chars) or max_chars
        candidate = _clean_spoken_chunk(buffer[:split_at])
        buffer = buffer[split_at:].lstrip()
        if candidate is not None:
            yield candidate


def slice_audio(
    samples: np.ndarray,
    sample_rate: int,
    slice_ms: int = SLICE_DURATION_MS,
) -> Iterator[np.ndarray]:
    """Slice a mono float32 waveform into fixed-duration chunks for instant cancellation."""
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive.")
    if slice_ms <= 0:
        raise ValueError("slice_ms must be positive.")

    mono = np.asarray(samples, dtype=np.float32).reshape(-1)
    if mono.size == 0:
        return
    step = max(1, int(sample_rate * slice_ms / 1000))
    for start in range(0, mono.size, step):
        yield mono[start : start + step]


def _ensure_cached_piper_voice(voice: str, cache_dir: Path) -> Path:
    """Download a Piper voice .onnx + .onnx.json into local cache once if not already present."""
    model_file = cache_dir / f"{voice}.onnx"
    config_file = cache_dir / f"{voice}.onnx.json"
    if model_file.exists() and config_file.exists():
        return model_file

    from piper_tts.download_voices import download_voice

    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"[TTS] Downloading Piper voice {voice!r} to {cache_dir} (first run only)...", flush=True)
    resolved = download_voice(voice, cache_dir)
    return cache_dir / f"{resolved}.onnx"


def _load_onnx_piper(model_path: Path, threads: int) -> Any:
    """Load Piper VITS ONNX strictly on CPU with pinned thread count (avoids hybrid-CPU thrashing)."""
    import onnxruntime as rt
    from piper_tts import PiperConfig, PiperVoice

    config_path = Path(f"{model_path}.json")
    if not config_path.exists():
        raise FileNotFoundError(f"Missing Piper voice config JSON: {config_path}")

    config_dict = json.loads(config_path.read_text(encoding="utf-8"))
    sess_options = rt.SessionOptions()
    sess_options.intra_op_num_threads = threads
    sess_options.inter_op_num_threads = 1
    session = rt.InferenceSession(
        str(model_path),
        sess_options=sess_options,
        providers=CPU_PROVIDERS,
    )
    return PiperVoice(config=PiperConfig.from_dict(config_dict), session=session)


class PiperTts:
    """Ultra-fast offline CPU Piper TTS backend with pinned ONNX threads and local voice cache."""

    name = "piper"

    def __init__(
        self,
        voice: str = "en_US-lessac-medium",
        speed: float = 1.0,
        threads: int = 4,
        model_path: str = "",
        cache_dir: Path = DEFAULT_CACHE_DIR,
        loader: Callable[[Path, int], Any] | None = None,
    ) -> None:
        if not voice.strip():
            raise ValueError("voice must not be empty.")
        if not 0.5 <= speed <= 2.0:
            raise ValueError(f"speed must be between 0.5 and 2.0, got {speed}.")
        if threads < 0:
            raise ValueError(f"threads must be non-negative, got {threads}.")
        self.voice = voice
        self.speed = speed
        self.threads = threads
        self._explicit_model_path = Path(model_path).expanduser() if model_path.strip() else None
        self._cache_dir = cache_dir
        self._loader = loader or _load_onnx_piper
        self._engine: Any | None = None

    def _resolve_model_file(self) -> Path:
        if self._explicit_model_path is not None:
            if not self._explicit_model_path.exists():
                raise FileNotFoundError(
                    f"Configured TTS model_path does not exist: {self._explicit_model_path}"
                )
            return self._explicit_model_path
        return _ensure_cached_piper_voice(self.voice, self._cache_dir)

    def _ensure_loaded(self) -> Any:
        if self._engine is None:
            model_file = self._resolve_model_file()
            self._engine = self._loader(model_file, self.threads)
        return self._engine

    def warmup(self) -> float:
        """Load Piper ONNX weights and run a 1-word silent pass so Turn 1 has zero cold start."""
        t0 = time.perf_counter()
        self._ensure_loaded()
        self.synthesize("Ready.")
        return time.perf_counter() - t0

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        """Synthesize a single speakable sentence into (float32_mono_samples, sample_rate)."""
        cleaned = _clean_spoken_chunk(text)
        if cleaned is None:
            return np.zeros(0, dtype=np.float32), DEFAULT_SAMPLE_RATE

        from piper_tts import SynthesisConfig

        engine = self._ensure_loaded()
        syn_config = SynthesisConfig(length_scale=1.0 / self.speed)
        chunks = list(engine.synthesize(cleaned, syn_config=syn_config))
        if not chunks:
            return np.zeros(0, dtype=np.float32), DEFAULT_SAMPLE_RATE

        sample_rate = int(chunks[0].sample_rate)
        arrays = [np.asarray(chunk.audio_float_array, dtype=np.float32).reshape(-1) for chunk in chunks]
        audio = arrays[0] if len(arrays) == 1 else np.concatenate(arrays)
        return audio, sample_rate


def _default_output_stream_factory(sample_rate: int, output_device: int | None) -> sd.OutputStream:
    return sd.OutputStream(
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        device=output_device,
    )


class AudioPlayer:
    """Plays float32 audio streams in 50 ms slices so cancellation stops output immediately."""

    def __init__(
        self,
        output_device: int | None = None,
        slice_ms: int = SLICE_DURATION_MS,
        stream_factory: Callable[[int, int | None], Any] | None = None,
    ) -> None:
        if slice_ms <= 0:
            raise ValueError("slice_ms must be positive.")
        self.output_device = output_device
        self.slice_ms = slice_ms
        self._stream_factory = stream_factory or _default_output_stream_factory

    def play_stream(
        self,
        audio_chunks: Iterable[tuple[np.ndarray, int]],
        cancel_event: threading.Event,
        on_first_audio: Callable[[], None] | None = None,
    ) -> tuple[bool, int]:
        """Play incoming (samples, sample_rate) chunks until exhaustion or cancel_event."""
        stream: Any | None = None
        current_rate: int | None = None
        first_audio_sent = False
        chunks_played = 0

        def close_stream(*, abort: bool) -> None:
            nonlocal stream, current_rate
            if stream is None:
                return
            try:
                if abort:
                    stream.abort()
                else:
                    stream.stop()
            finally:
                stream.close()
                stream = None
                current_rate = None

        try:
            for samples, sample_rate in audio_chunks:
                if cancel_event.is_set():
                    close_stream(abort=True)
                    return True, chunks_played

                mono = np.asarray(samples, dtype=np.float32).reshape(-1)
                if mono.size == 0:
                    continue

                if stream is None or current_rate != sample_rate:
                    close_stream(abort=False)
                    stream = self._stream_factory(sample_rate, self.output_device)
                    stream.start()
                    current_rate = sample_rate

                for piece in slice_audio(mono, sample_rate, self.slice_ms):
                    if cancel_event.is_set():
                        close_stream(abort=True)
                        return True, chunks_played
                    if not first_audio_sent:
                        first_audio_sent = True
                        if on_first_audio is not None:
                            on_first_audio()
                    stream.write(piece.reshape(-1, 1))

                chunks_played += 1

            close_stream(abort=cancel_event.is_set())
            return cancel_event.is_set(), chunks_played
        except BaseException:
            close_stream(abort=True)
            raise


class Speaker:
    """Pipelined TTS coordinator: synthesizes sentence N+1 while AudioPlayer speaks sentence N."""

    def __init__(
        self,
        backend: TtsBackend,
        player: AudioPlayer | None = None,
        queue_size: int = 2,
    ) -> None:
        if queue_size <= 0:
            raise ValueError("queue_size must be positive.")
        self.backend = backend
        self.player = player or AudioPlayer()
        self.queue_size = queue_size

    def warmup(self) -> float:
        """Preload the active TTS backend once and return load duration in seconds."""
        return self.backend.warmup()

    def speak_stream(
        self,
        text_chunks: Iterable[str],
        cancel_event: threading.Event | None = None,
    ) -> SpeechResult:
        """Stream text/token chunks through sentence splitting, Piper synthesis, and playback."""
        cancel = cancel_event or threading.Event()
        started_at = time.perf_counter()
        ttfa: float | None = None
        audio_queue: queue.Queue[tuple[np.ndarray, int] | None] = queue.Queue(
            maxsize=self.queue_size
        )
        producer_error: list[BaseException] = []

        def enqueue(item: tuple[np.ndarray, int] | None) -> bool:
            while not cancel.is_set():
                try:
                    audio_queue.put(item, timeout=0.05)
                    return True
                except queue.Full:
                    continue
            return False

        def producer() -> None:
            emitted_any = False
            try:
                for sentence in iter_sentences(text_chunks):
                    if cancel.is_set():
                        return
                    samples, sample_rate = self.backend.synthesize(sentence)
                    if cancel.is_set():
                        return
                    if samples.size == 0:
                        continue
                    if emitted_any and INTER_SENTENCE_PAUSE_SECONDS > 0:
                        pause = np.zeros(
                            int(sample_rate * INTER_SENTENCE_PAUSE_SECONDS),
                            dtype=np.float32,
                        )
                        samples = np.concatenate((pause, samples))
                    if not enqueue((samples, sample_rate)):
                        return
                    emitted_any = True
            except BaseException as exc:
                if not cancel.is_set():
                    producer_error.append(exc)
            finally:
                if not cancel.is_set():
                    enqueue(None)

        def iter_audio() -> Iterator[tuple[np.ndarray, int]]:
            while not cancel.is_set():
                try:
                    item = audio_queue.get(timeout=0.05)
                except queue.Empty:
                    if not worker.is_alive():
                        break
                    continue
                if item is None:
                    break
                yield item

        def mark_first_audio() -> None:
            nonlocal ttfa
            if ttfa is None:
                ttfa = time.perf_counter() - started_at

        worker = threading.Thread(target=producer, name="jarvis-tts-producer", daemon=True)
        worker.start()
        try:
            cancelled, chunks_played = self.player.play_stream(
                iter_audio(),
                cancel_event=cancel,
                on_first_audio=mark_first_audio,
            )
        finally:
            while True:
                try:
                    audio_queue.get_nowait()
                except queue.Empty:
                    break
            worker.join(timeout=5.0)

        if producer_error and not cancelled:
            raise producer_error[0]

        return SpeechResult(
            ttfa_seconds=ttfa,
            total_seconds=time.perf_counter() - started_at,
            sentences_spoken=chunks_played,
            cancelled=cancelled,
            backend=self.backend.name,
            voice=self.backend.voice,
        )

    def speak(
        self,
        text: str,
        cancel_event: threading.Event | None = None,
    ) -> SpeechResult:
        """Speak a complete text string using the pipelined sentence engine."""
        return self.speak_stream([text], cancel_event=cancel_event)


def build_tts(tts_cfg: TtsConfig | None = None) -> TtsBackend:
    """Create a TTS backend from TtsConfig (or default config.toml)."""
    cfg = tts_cfg or load_config().tts
    if cfg.backend == "piper":
        return PiperTts(
            voice=cfg.voice,
            speed=cfg.speed,
            threads=cfg.threads,
            model_path=cfg.model_path,
        )
    raise ValueError(f"Unsupported TTS backend: {cfg.backend!r}")


VERIFICATION_SAMPLES: tuple[tuple[str, str], ...] = (
    (
        "Short reply",
        "Ready.",
    ),
    (
        "Intro sentence",
        "I am Jarvis, your voice assistant, here to help you get things done quickly.",
    ),
    (
        "Long paragraph (press Alt+X mid-sentence to test instant cancel!)",
        (
            "Pipelined speech synthesis splits long answers into individual sentences "
            "so you hear the first sentence right away instead of waiting for the entire paragraph. "
            "While you are listening to this sentence, Piper is already generating the next one "
            "in the background with zero GPU memory used. "
            "Try pressing Alt plus X right now to verify that audio stops within fifty milliseconds."
        ),
    ),
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Jarvis v0.2 Step 2: interruptible offline Piper TTS tester."
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Speak a single custom string instead of the verification samples.",
    )
    parser.add_argument(
        "--voice",
        type=str,
        default=None,
        help="Override configured Piper voice (e.g. en_US-lessac-medium, en_US-lessac-low).",
    )
    parser.add_argument(
        "--output-device",
        type=int,
        default=None,
        help="Output device index (default: Windows system default).",
    )
    return parser.parse_args(argv)


def run_cli(
    text: str | None = None,
    voice: str | None = None,
    output_device: int | None = None,
) -> None:
    """Speak test strings with live Alt+X mid-sentence cancellation."""
    cfg = load_config()
    tts_cfg = TtsConfig(
        backend=cfg.tts.backend,
        voice=voice or cfg.tts.voice,
        speed=cfg.tts.speed,
        threads=cfg.tts.threads,
        model_path=cfg.tts.model_path,
    )
    out_name = sd.query_devices(output_device, "output")["name"]

    print(
        f"Loading TTS [{tts_cfg.backend}: voice={tts_cfg.voice}, "
        f"speed={tts_cfg.speed}, threads={tts_cfg.threads}] on CPU..."
    )
    speaker = Speaker(
        backend=build_tts(tts_cfg),
        player=AudioPlayer(output_device=output_device),
    )
    load_sec = speaker.warmup()
    print(f"TTS ready in {load_sec:.2f}s.")
    print(f"Output : [{output_device if output_device is not None else 'default'}] {out_name}")
    print(f"Cancel : {cfg.hotkeys.cancel} (stops audio immediately mid-sentence) | Ctrl+C to quit")

    cancel_event = threading.Event()
    hotkeys = keyboard.GlobalHotKeys({cfg.hotkeys.cancel: cancel_event.set})
    samples = (("Custom text", text),) if text is not None else VERIFICATION_SAMPLES

    hotkeys.start()
    try:
        for index, (label, content) in enumerate(samples, start=1):
            cancel_event.clear()
            print(f"\n[{index}/{len(samples)}] {label}")
            print(f"    {content}")
            result = speaker.speak(content, cancel_event=cancel_event)
            ttfa_str = f"{result.ttfa_seconds:.2f}s" if result.ttfa_seconds is not None else "n/a"
            status = "CANCELLED" if result.cancelled else "DONE"
            print(
                f"[TTS] {status} | ttfa={ttfa_str} | total={result.total_seconds:.2f}s | "
                f"sentences={result.sentences_spoken}"
            )
    finally:
        hotkeys.stop()


def main() -> None:
    args = parse_args()
    try:
        run_cli(
            text=args.text,
            voice=args.voice,
            output_device=args.output_device,
        )
    except KeyboardInterrupt:
        print("\nExiting TTS.")
    except (FileNotFoundError, RuntimeError, ValueError, sd.PortAudioError) as exc:
        print(f"\nTTS error: {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
