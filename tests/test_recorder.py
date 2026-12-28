"""Offline unit tests for Step 1A pause-safe recorder."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np

from app.voice.recorder import (
    CHIME_AMPLITUDE,
    CHIME_SAMPLE_RATE,
    RecorderController,
    RecorderState,
    generate_chime,
    pcm_duration_seconds,
    write_pcm_wav,
)


class RecorderControllerTests(unittest.TestCase):
    def test_toggle_cycles_idle_and_recording_across_long_pauses(self) -> None:
        ctrl = RecorderController(debounce_seconds=0.30)
        self.assertEqual(ctrl.state, RecorderState.IDLE)

        start = ctrl.toggle(now=10.0)
        self.assertEqual(start.action, "start")
        self.assertEqual(start.next_state, RecorderState.RECORDING)
        self.assertEqual(start.cue, "start")

        # Even 45 seconds later, recording stays active until explicitly toggled off.
        stop = ctrl.toggle(now=55.0)
        self.assertEqual(stop.action, "stop")
        self.assertEqual(stop.next_state, RecorderState.IDLE)
        self.assertEqual(stop.cue, "stop")

    def test_debounce_ignores_rapid_double_press(self) -> None:
        ctrl = RecorderController(debounce_seconds=0.30)
        first = ctrl.toggle(now=1.00)
        self.assertEqual(first.action, "start")

        duplicate = ctrl.toggle(now=1.15)
        self.assertTrue(duplicate.debounced)
        self.assertEqual(duplicate.action, "none")
        self.assertEqual(ctrl.state, RecorderState.RECORDING)

    def test_cancel_aborts_recording_and_is_noop_when_idle(self) -> None:
        ctrl = RecorderController(debounce_seconds=0.30)
        idle_cancel = ctrl.cancel(now=1.0)
        self.assertEqual(idle_cancel.action, "none")
        self.assertEqual(ctrl.state, RecorderState.IDLE)

        ctrl.toggle(now=2.0)
        cancelled = ctrl.cancel(now=3.0)
        self.assertEqual(cancelled.action, "cancel")
        self.assertEqual(cancelled.next_state, RecorderState.IDLE)
        self.assertEqual(cancelled.cue, "cancel")

    def test_negative_debounce_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RecorderController(debounce_seconds=-0.1)


class WavAndChimeTests(unittest.TestCase):
    def test_write_pcm_wav_writes_valid_16khz_mono_int16_file(self) -> None:
        sample_rate = 16_000
        samples = np.zeros(sample_rate // 2, dtype=np.int16)  # 0.5 seconds
        pcm = samples.tobytes()

        with tempfile.TemporaryDirectory() as tmp_dir:
            wav_path = Path(tmp_dir) / "nested" / "clip.wav"
            duration = write_pcm_wav(wav_path, pcm, sample_rate=sample_rate)
            self.assertAlmostEqual(duration, 0.5, places=6)
            self.assertTrue(wav_path.exists())

            with wave.open(str(wav_path), "rb") as handle:
                self.assertEqual(handle.getnchannels(), 1)
                self.assertEqual(handle.getsampwidth(), 2)
                self.assertEqual(handle.getframerate(), sample_rate)
                self.assertEqual(handle.getnframes(), sample_rate // 2)

    def test_pcm_duration_rejects_unaligned_or_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            pcm_duration_seconds(b"\x00\x01\x02", sample_rate=16_000)  # odd byte count
        with self.assertRaises(ValueError):
            pcm_duration_seconds(b"\x00\x00", sample_rate=0)

    def test_generate_chime_respects_amplitude_and_fades_edges(self) -> None:
        wave_arr = generate_chime(523.25, duration_ms=100)
        self.assertEqual(len(wave_arr), int(CHIME_SAMPLE_RATE * 0.100))
        self.assertAlmostEqual(float(wave_arr[0]), 0.0, places=5)
        self.assertLess(abs(float(wave_arr[-1])), 0.01)
        self.assertLessEqual(float(np.max(np.abs(wave_arr))), CHIME_AMPLITUDE + 1e-4)


if __name__ == "__main__":
    unittest.main()
