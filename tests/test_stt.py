"""Offline unit tests for Step 1B live incremental Speech-to-Text."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
import tempfile
import threading
import unittest

import numpy as np
from onnx_asr.vad import AudioStream, ProbabilityChunk

from app.config import SttConfig
from app.voice.stt import (
    ParakeetStt,
    build_stt,
    parse_args,
    pcm_int16_to_float32,
)

CHUNK_SAMPLES = 512  # 32 ms at 16 kHz


def _pcm_chunk(amplitude: int, samples: int = CHUNK_SAMPLES) -> bytes:
    """Create one synthetic int16 mono PCM chunk (amplitude 0 = silence, >1000 = speech)."""
    return np.full(samples, amplitude, dtype="<i2").tobytes()


class _FakeEnergyVad:
    """Deterministic streaming VAD driven by chunk amplitude (exercises real onnx_asr segmenter)."""

    supported_sample_rates = (16_000, 8_000)

    def iter_probabilities(
        self,
        stream: AudioStream,
        sample_rate: int,
    ) -> Iterator[ProbabilityChunk]:
        hop = sample_rate * 32 // 1000
        for start, frame in stream.windows(hop, hop):
            energy = float(np.mean(np.abs(frame)))
            prob = 0.95 if energy > 0.05 else 0.02
            yield ProbabilityChunk(start, hop, np.array([[prob]], dtype=np.float32))


class _FakeAsr:
    """Deterministic in-memory ASR mock that records received segments."""

    def __init__(
        self,
        responses: list[str] | None = None,
        error: Exception | None = None,
        gate: threading.Event | None = None,
    ) -> None:
        self.responses = list(responses or [])
        self.error = error
        self.gate = gate
        self.calls: list[tuple[np.ndarray, int]] = []
        self.started_call = threading.Event()

    def recognize(self, waveform: np.ndarray, *, sample_rate: int = 16_000) -> str:
        self.calls.append((waveform.copy(), sample_rate))
        self.started_call.set()
        if self.gate is not None:
            self.gate.wait(timeout=2.0)
        if self.error is not None:
            raise self.error
        if self.responses:
            return self.responses.pop(0)
        return f"seg-{len(self.calls)}"


class LiveSttUnitTests(unittest.TestCase):
    def test_pcm_int16_to_float32_normalizes_and_rejects_unaligned_bytes(self) -> None:
        arr = pcm_int16_to_float32(np.array([0, 16384, -32768], dtype="<i2").tobytes())
        self.assertEqual(arr.dtype, np.float32)
        self.assertAlmostEqual(float(arr[0]), 0.0, places=5)
        self.assertAlmostEqual(float(arr[1]), 0.5, places=5)
        self.assertAlmostEqual(float(arr[2]), -1.0, places=5)
        self.assertEqual(pcm_int16_to_float32(b"").size, 0)

        with self.assertRaises(ValueError):
            pcm_int16_to_float32(b"\x00\x01\x02")

    def test_live_stream_transcribes_completed_clause_during_pause_and_flushes_tail(self) -> None:
        fake_asr = _FakeAsr(responses=["First clause before pause.", "Second tail clause."])
        load_calls: list[tuple[str, str | None, Path | None]] = []

        def fake_loader(
            model_name: str,
            quantization: str | None,
            model_path: Path | None,
        ) -> tuple[_FakeAsr, _FakeEnergyVad]:
            load_calls.append((model_name, quantization, model_path))
            return fake_asr, _FakeEnergyVad()

        stt = ParakeetStt(loader=fake_loader)
        self.assertGreaterEqual(stt.warmup(), 0.0)
        self.assertEqual(len(load_calls), 1)

        partials: list[str] = []
        first_ready = threading.Event()

        def on_segment(text: str) -> None:
            partials.append(text)
            first_ready.set()

        session = stt.start_stream(sample_rate=16_000, on_segment=on_segment)

        # 1) Speak for ~320 ms (10 chunks), then pause for ~640 ms (20 silent chunks).
        for _ in range(10):
            session.push_chunk(_pcm_chunk(10_000))
        for _ in range(20):
            session.push_chunk(_pcm_chunk(0))

        # First clause must transcribe in the background BEFORE stop/finish is called.
        self.assertTrue(first_ready.wait(timeout=2.0))
        self.assertEqual(partials, ["First clause before pause."])

        # 2) Resume speaking for ~320 ms, then stop immediately with NO trailing silence.
        for _ in range(10):
            session.push_chunk(_pcm_chunk(10_000))

        result = session.finish()
        self.assertEqual(result.text, "First clause before pause. Second tail clause.")
        self.assertEqual(result.segments, ("First clause before pause.", "Second tail clause."))
        self.assertEqual(len(fake_asr.calls), 2)
        self.assertEqual(fake_asr.calls[0][1], 16_000)
        self.assertEqual(result.backend, "parakeet")
        self.assertGreaterEqual(result.flush_latency_seconds, 0.0)
        # Reusing the warmed backend across turns loads weights only once.
        second_session = stt.start_stream(sample_rate=16_000)
        second_result = second_session.finish()
        self.assertEqual(second_result.text, "")
        self.assertEqual(len(load_calls), 1)

    def test_silence_only_session_never_invokes_asr(self) -> None:
        fake_asr = _FakeAsr()
        stt = ParakeetStt(loader=lambda *_: (fake_asr, _FakeEnergyVad()))
        session = stt.start_stream(sample_rate=16_000)
        for _ in range(25):
            session.push_chunk(_pcm_chunk(0))
        result = session.finish()

        self.assertEqual(result.text, "")
        self.assertEqual(result.segments, ())
        self.assertEqual(len(fake_asr.calls), 0)

    def test_cancel_discards_partial_and_in_flight_speech(self) -> None:
        gate = threading.Event()
        fake_asr = _FakeAsr(responses=["Should be discarded"], gate=gate)
        stt = ParakeetStt(loader=lambda *_: (fake_asr, _FakeEnergyVad()))

        emitted: list[str] = []
        session = stt.start_stream(sample_rate=16_000, on_segment=emitted.append)

        # Trigger segment 1 so ASR enters recognize() and blocks on gate.
        for _ in range(10):
            session.push_chunk(_pcm_chunk(10_000))
        for _ in range(20):
            session.push_chunk(_pcm_chunk(0))
        self.assertTrue(fake_asr.started_call.wait(timeout=2.0))

        # Cancel while ASR is mid-inference, then release gate.
        session.cancel()
        gate.set()
        result = session.finish()

        self.assertEqual(result.text, "")
        self.assertEqual(result.segments, ())
        self.assertEqual(emitted, [])

    def test_worker_exception_propagates_loudly_on_finish(self) -> None:
        fake_asr = _FakeAsr(error=RuntimeError("simulated ONNX failure"))
        stt = ParakeetStt(loader=lambda *_: (fake_asr, _FakeEnergyVad()))
        session = stt.start_stream(sample_rate=16_000)
        for _ in range(10):
            session.push_chunk(_pcm_chunk(10_000))

        with self.assertRaisesRegex(RuntimeError, "simulated ONNX failure"):
            session.finish()

    def test_missing_model_path_and_invalid_sample_rate_fail_loudly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            bad_stt = ParakeetStt(
                model_path=str(Path(tmp_dir) / "no_such_model_dir"),
                loader=lambda *_: (_FakeAsr(), _FakeEnergyVad()),
            )
            with self.assertRaises(FileNotFoundError):
                bad_stt.warmup()

        stt = ParakeetStt(loader=lambda *_: (_FakeAsr(), _FakeEnergyVad()))
        with self.assertRaises(ValueError):
            stt.start_stream(sample_rate=44_100)

    def test_build_stt_routes_backends_and_rejects_unimplemented(self) -> None:
        stt = build_stt(SttConfig(backend="parakeet"))
        self.assertEqual(stt.name, "parakeet")

        with self.assertRaises(NotImplementedError):
            build_stt(SttConfig(backend="groq"))

        with self.assertRaises(ValueError):
            build_stt(SttConfig(backend="unknown_engine"))

    def test_parse_args_defaults_and_overrides(self) -> None:
        defaults = parse_args([])
        self.assertIsNone(defaults.input_device)
        self.assertIsNone(defaults.output_device)

        custom = parse_args(["--input-device", "2", "--output-device", "5"])
        self.assertEqual(custom.input_device, 2)
        self.assertEqual(custom.output_device, 5)


if __name__ == "__main__":
    unittest.main()
