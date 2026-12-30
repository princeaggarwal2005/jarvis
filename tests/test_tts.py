"""Offline unit tests for Step 2 interruptible Piper Text-to-Speech."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
import tempfile
import threading
import unittest

import numpy as np

from app.config import TtsConfig
from app.voice.tts import (
    DEFAULT_SAMPLE_RATE,
    AudioPlayer,
    PiperTts,
    Speaker,
    build_tts,
    iter_sentences,
    parse_args,
    slice_audio,
)


@dataclass
class _FakePiperChunk:
    sample_rate: int
    audio_float_array: np.ndarray


class _FakePiperVoice:
    def __init__(self, sample_rate: int = DEFAULT_SAMPLE_RATE) -> None:
        self.sample_rate = sample_rate
        self.calls: list[tuple[str, float | None]] = []

    def synthesize(self, text: str, syn_config: object | None = None) -> list[_FakePiperChunk]:
        length_scale = getattr(syn_config, "length_scale", None)
        self.calls.append((text, length_scale))
        samples = np.full(int(self.sample_rate * 0.15), 0.1, dtype=np.float32)
        return [_FakePiperChunk(self.sample_rate, samples)]


class _FakeBackend:
    name = "fake_tts"
    voice = "test_voice"

    def __init__(
        self,
        *,
        duration_ms: int = 150,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        error: Exception | None = None,
    ) -> None:
        self.duration_ms = duration_ms
        self.sample_rate = sample_rate
        self.error = error
        self.synthesized: list[str] = []

    def warmup(self) -> float:
        return 0.0

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        self.synthesized.append(text)
        if self.error is not None:
            raise self.error
        count = int(self.sample_rate * self.duration_ms / 1000)
        return np.full(count, 0.2, dtype=np.float32), self.sample_rate


class _FakeOutputStream:
    def __init__(
        self,
        sample_rate: int,
        output_device: int | None,
        *,
        on_write: object | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.output_device = output_device
        self.on_write = on_write
        self.started = False
        self.stopped = False
        self.aborted = False
        self.closed = False
        self.written_slices: list[np.ndarray] = []

    def start(self) -> None:
        self.started = True

    def write(self, data: np.ndarray) -> None:
        self.written_slices.append(data.copy())
        if callable(self.on_write):
            self.on_write(len(self.written_slices))

    def stop(self) -> None:
        self.stopped = True

    def abort(self) -> None:
        self.aborted = True

    def close(self) -> None:
        self.closed = True


class TtsUnitTests(unittest.TestCase):
    def test_iter_sentences_splits_streams_and_preserves_decimals_and_paths(self) -> None:
        streamed = list(
            iter_sentences(
                [
                    "Check app/voice/tts.py ",
                    "at v0.2 with pi 3.14! ",
                    "Is it fast? ",
                    "Yes.\nFinal line",
                ]
            )
        )
        self.assertEqual(
            streamed,
            [
                "Check app/voice/tts.py at v0.2 with pi 3.14!",
                "Is it fast?",
                "Yes.",
                "Final line",
            ],
        )

    def test_iter_sentences_yields_first_sentence_before_stream_ends(self) -> None:
        second_token_reached = False

        def token_gen() -> Iterator[str]:
            nonlocal second_token_reached
            yield "First sentence done. "
            second_token_reached = True
            yield "Second sentence."

        it = iter_sentences(token_gen())
        first = next(it)
        self.assertEqual(first, "First sentence done.")
        self.assertFalse(second_token_reached)
        self.assertEqual(next(it), "Second sentence.")
        self.assertTrue(second_token_reached)

    def test_iter_sentences_skips_punctuation_only_and_splits_overflow(self) -> None:
        self.assertEqual(list(iter_sentences(["...", "   \n ", "---", "```"])), [])

        long_clause = "alpha beta gamma, delta epsilon zeta, eta theta iota"
        pieces = list(iter_sentences([long_clause], max_chars=25))
        self.assertGreater(len(pieces), 1)
        for piece in pieces:
            self.assertLessEqual(len(piece), 25)
        self.assertEqual(" ".join(pieces), long_clause)

    def test_slice_audio_produces_50ms_slices_and_validates(self) -> None:
        waveform = np.ones(3_000, dtype=np.float32)
        slices = list(slice_audio(waveform, sample_rate=24_000, slice_ms=50))
        self.assertEqual([s.size for s in slices], [1_200, 1_200, 600])

        with self.assertRaises(ValueError):
            list(slice_audio(waveform, sample_rate=0))
        with self.assertRaises(ValueError):
            list(slice_audio(waveform, sample_rate=24_000, slice_ms=0))

    def test_piper_backend_lazy_loads_once_warms_up_and_validates_paths(self) -> None:
        engine = _FakePiperVoice()
        load_calls: list[tuple[Path, int]] = []

        def fake_loader(model_path: Path, threads: int) -> _FakePiperVoice:
            load_calls.append((model_path, threads))
            return engine

        with tempfile.TemporaryDirectory() as tmp_dir:
            model_file = Path(tmp_dir) / "en_US-lessac-medium.onnx"
            model_file.write_bytes(b"fake-onnx")

            tts = PiperTts(
                voice="en_US-lessac-medium",
                speed=1.25,
                threads=4,
                model_path=str(model_file),
                loader=fake_loader,
            )
            self.assertGreaterEqual(tts.warmup(), 0.0)
            audio, sr = tts.synthesize("Hello Jarvis.")
            self.assertEqual(sr, DEFAULT_SAMPLE_RATE)
            self.assertGreater(audio.size, 0)
            self.assertEqual(load_calls, [(model_file, 4)])
            # Warmup ran one silent pass ("Ready.") + our actual synthesis call.
            self.assertEqual(len(engine.calls), 2)
            self.assertEqual(engine.calls[1][0], "Hello Jarvis.")
            self.assertAlmostEqual(engine.calls[1][1] or 0.0, 0.8, places=5)

            empty_audio, _ = tts.synthesize("...")
            self.assertEqual(empty_audio.size, 0)
            self.assertEqual(len(engine.calls), 2)

            missing_tts = PiperTts(
                model_path=str(Path(tmp_dir) / "missing.onnx"),
                loader=fake_loader,
            )
            with self.assertRaises(FileNotFoundError):
                missing_tts.warmup()

    def test_speaker_streams_sentences_and_cancels_mid_sentence_immediately(self) -> None:
        backend = _FakeBackend(duration_ms=250)
        streams: list[_FakeOutputStream] = []
        cancel_event = threading.Event()

        def stream_factory(sr: int, dev: int | None) -> _FakeOutputStream:
            s = _FakeOutputStream(
                sr,
                dev,
                on_write=lambda count: cancel_event.set() if count == 2 else None,
            )
            streams.append(s)
            return s

        speaker = Speaker(
            backend=backend,
            player=AudioPlayer(slice_ms=50, stream_factory=stream_factory),
            queue_size=1,
        )
        result = speaker.speak(
            "Sentence one is playing. Sentence two should cancel. Sentence three never plays.",
            cancel_event=cancel_event,
        )

        self.assertTrue(result.cancelled)
        self.assertIsNotNone(result.ttfa_seconds)
        self.assertEqual(len(streams), 1)
        self.assertEqual(len(streams[0].written_slices), 2)
        self.assertTrue(streams[0].aborted)
        self.assertTrue(streams[0].closed)

    def test_speaker_empty_text_and_pre_cancel_never_open_audio_stream(self) -> None:
        backend = _FakeBackend()
        opened: list[_FakeOutputStream] = []
        player = AudioPlayer(
            stream_factory=lambda sr, dev: opened.append(_FakeOutputStream(sr, dev)) or opened[-1]
        )
        speaker = Speaker(backend=backend, player=player)

        empty_result = speaker.speak("   \n ...  ")
        self.assertFalse(empty_result.cancelled)
        self.assertIsNone(empty_result.ttfa_seconds)
        self.assertEqual(empty_result.sentences_spoken, 0)
        self.assertEqual(len(backend.synthesized), 0)
        self.assertEqual(len(opened), 0)

        pre_cancel = threading.Event()
        pre_cancel.set()
        cancelled_result = speaker.speak("Never spoken.", cancel_event=pre_cancel)
        self.assertTrue(cancelled_result.cancelled)
        self.assertEqual(len(opened), 0)

    def test_speaker_completes_multi_sentence_stream_and_propagates_errors(self) -> None:
        backend = _FakeBackend(duration_ms=100)
        streams: list[_FakeOutputStream] = []
        player = AudioPlayer(
            slice_ms=50,
            stream_factory=lambda sr, dev: streams.append(_FakeOutputStream(sr, dev)) or streams[-1],
        )
        speaker = Speaker(backend=backend, player=player)
        result = speaker.speak_stream(["Hello ", "there. ", "Second sentence!"])

        self.assertFalse(result.cancelled)
        self.assertEqual(result.sentences_spoken, 2)
        self.assertIsNotNone(result.ttfa_seconds)
        self.assertEqual(backend.synthesized, ["Hello there.", "Second sentence!"])
        self.assertTrue(streams[0].stopped)
        self.assertFalse(streams[0].aborted)
        self.assertTrue(streams[0].closed)

        failing_speaker = Speaker(
            backend=_FakeBackend(error=RuntimeError("simulated Piper failure")),
            player=player,
        )
        with self.assertRaisesRegex(RuntimeError, "simulated Piper failure"):
            failing_speaker.speak("Trigger failure.")

    def test_build_tts_and_parse_args(self) -> None:
        tts = build_tts(TtsConfig(backend="piper", voice="en_US-lessac-medium", speed=1.0))
        self.assertEqual(tts.name, "piper")
        self.assertEqual(tts.voice, "en_US-lessac-medium")

        with self.assertRaises(ValueError):
            build_tts(TtsConfig(backend="unknown_tts"))

        args = parse_args(["--text", "Hi", "--voice", "en_US-lessac-low", "--output-device", "3"])
        self.assertEqual(args.text, "Hi")
        self.assertEqual(args.voice, "en_US-lessac-low")
        self.assertEqual(args.output_device, 3)


if __name__ == "__main__":
    unittest.main()
