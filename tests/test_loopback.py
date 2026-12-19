"""Unit tests for pure audio math, formatting, WAV IO, and CLI defaults in loopback.py."""

from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np

from app.voice.loopback import (
    CHANNELS,
    SAMPLE_RATE,
    compute_rms,
    format_rms_bar,
    is_clipping,
    parse_args,
    read_wav_int16,
    write_wav,
)


class LoopbackUnitTests(unittest.TestCase):
    def test_compute_rms_silence_and_oscillating_signal(self) -> None:
        silence = np.zeros(512, dtype=np.int16)
        self.assertEqual(compute_rms(silence), 0.0)

        wave_samples = np.array([2000, -2000] * 256, dtype=np.int16)
        self.assertAlmostEqual(compute_rms(wave_samples), 2000.0, places=6)

    def test_compute_rms_avoids_int16_overflow(self) -> None:
        self.assertEqual(compute_rms(np.array([], dtype=np.int16)), 0.0)

        loud = np.full(512, 30_000, dtype=np.int16)
        self.assertAlmostEqual(compute_rms(loud), 30_000.0, places=6)

        min_bound = np.full(512, -32_768, dtype=np.int16)
        self.assertAlmostEqual(compute_rms(min_bound), 32_768.0, places=6)

    def test_is_clipping_checks_positive_and_negative_bounds(self) -> None:
        self.assertFalse(is_clipping(np.array([-1000, 0, 1000], dtype=np.int16)))
        self.assertTrue(is_clipping(np.array([0, 32_767, 0], dtype=np.int16)))
        self.assertTrue(is_clipping(np.array([0, -32_768, 0], dtype=np.int16)))

    def test_format_rms_bar_scales_and_clamps(self) -> None:
        self.assertEqual(format_rms_bar(0.0), "░░░░░░░░░░")
        self.assertEqual(format_rms_bar(1250.0), "█████░░░░░")
        self.assertEqual(format_rms_bar(2500.0), "██████████")
        self.assertEqual(format_rms_bar(10_000.0), "██████████")

    def test_wav_write_and_read_round_trip(self) -> None:
        samples = np.arange(-256, 256, dtype=np.int16)
        with tempfile.TemporaryDirectory() as tmp_dir:
            wav_path = Path(tmp_dir) / "sample.wav"
            write_wav(wav_path, samples.tobytes())

            with wave.open(str(wav_path), "rb") as wf:
                self.assertEqual(wf.getnchannels(), CHANNELS)
                self.assertEqual(wf.getsampwidth(), 2)
                self.assertEqual(wf.getframerate(), SAMPLE_RATE)
                self.assertEqual(wf.getnframes(), 512)

            loaded, loaded_rate = read_wav_int16(wav_path)
            self.assertEqual(loaded_rate, SAMPLE_RATE)
            np.testing.assert_array_equal(loaded, samples)

    def test_parse_args_defaults_and_overrides(self) -> None:
        defaults = parse_args([])
        self.assertIsNone(defaults.input_device)
        self.assertIsNone(defaults.output_device)

        custom = parse_args(["--input-device", "2", "--output-device", "4"])
        self.assertEqual(custom.input_device, 2)
        self.assertEqual(custom.output_device, 4)


if __name__ == "__main__":
    unittest.main()
