"""Offline unit tests for env loading, WAV chunking, and CLI options in live_probe.py."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from app.voice.live_probe import (
    CHUNK_BYTES,
    INPUT_SAMPLE_RATE,
    load_api_key,
    load_pcm_chunks,
    parse_args,
)
from app.voice.loopback import write_wav


class LiveProbeUnitTests(unittest.TestCase):
    def test_load_api_key_fails_loudly_when_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            empty_env = Path(tmp_dir) / ".env"
            empty_env.write_text("", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(RuntimeError) as ctx:
                    load_api_key(dotenv_path=empty_env)
        self.assertIn("GEMINI_API_KEY", str(ctx.exception))

    def test_load_api_key_reads_from_dotenv_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            env_file = Path(tmp_dir) / ".env"
            env_file.write_text("GEMINI_API_KEY=test-key-value\n", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                self.assertEqual(load_api_key(dotenv_path=env_file), "test-key-value")

    def test_load_pcm_chunks_splits_16k_mono_wav_into_1024_byte_chunks(self) -> None:
        samples = np.arange(1024, dtype=np.int16)  # 2048 bytes -> 2 exact 1024-byte chunks
        with tempfile.TemporaryDirectory() as tmp_dir:
            wav_path = Path(tmp_dir) / "input.wav"
            write_wav(wav_path, samples.tobytes(), sample_rate=INPUT_SAMPLE_RATE, channels=1)
            chunks = load_pcm_chunks(wav_path)
        self.assertEqual(len(chunks), 2)
        self.assertTrue(all(len(c) == CHUNK_BYTES for c in chunks))
        self.assertEqual(b"".join(chunks), samples.tobytes())

    def test_load_pcm_chunks_rejects_wrong_sample_rate_and_stereo(self) -> None:
        samples = np.zeros(512, dtype=np.int16)
        with tempfile.TemporaryDirectory() as tmp_dir:
            wrong_rate = Path(tmp_dir) / "24k.wav"
            write_wav(wrong_rate, samples.tobytes(), sample_rate=24_000, channels=1)
            with self.assertRaises(ValueError):
                load_pcm_chunks(wrong_rate)

            stereo = Path(tmp_dir) / "stereo.wav"
            write_wav(stereo, samples.tobytes(), sample_rate=INPUT_SAMPLE_RATE, channels=2)
            with self.assertRaises(ValueError):
                load_pcm_chunks(stereo)

    def test_parse_args_modes_and_mutual_exclusion(self) -> None:
        defaults = parse_args([])
        self.assertIsNone(defaults.prompt)
        self.assertIsNone(defaults.wav)
        self.assertIsNone(defaults.output_device)

        wav_args = parse_args(["--wav", "loopback_test.wav", "--output-device", "4"])
        self.assertEqual(wav_args.wav, Path("loopback_test.wav"))
        self.assertEqual(wav_args.output_device, 4)

        with self.assertRaises(SystemExit):
            parse_args(["--prompt", "hi", "--wav", "loopback_test.wav"])


if __name__ == "__main__":
    unittest.main()
