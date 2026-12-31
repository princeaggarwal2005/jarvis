"""Offline unit tests for TOML configuration and environment secret loading."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import tomllib
import unittest
from unittest.mock import patch

from app.config import EXAMPLE_CONFIG_PATH, load_config, load_secret


class ConfigTests(unittest.TestCase):
    def test_example_config_loads_cleanly(self) -> None:
        cfg = load_config(EXAMPLE_CONFIG_PATH)
        self.assertEqual(cfg.hotkeys.voice, "<alt>+b")
        self.assertEqual(cfg.hotkeys.snapshot, "<alt>+s")
        self.assertEqual(cfg.stt.backend, "parakeet")
        self.assertEqual(cfg.stt.model, "nemo-parakeet-tdt-0.6b-v2")
        self.assertEqual(cfg.stt.quantization, "int8")
        self.assertEqual(cfg.stt.sample_rate, 16_000)
        self.assertEqual(cfg.tts.backend, "piper")
        self.assertEqual(cfg.tts.voice, "en_US-lessac-medium")
        self.assertAlmostEqual(cfg.tts.speed, 1.0)
        self.assertEqual(cfg.tts.threads, 4)
        self.assertEqual(cfg.llm.provider, "groq")
        self.assertEqual(cfg.llm.model, "qwen/qwen3.8-27b")
        self.assertEqual(cfg.llm.thinking_level, "none")
        self.assertAlmostEqual(cfg.llm.timeout_seconds, 20.0)
        self.assertEqual(cfg.llm.system_prompt_path, Path("prompts/system.md"))
        self.assertEqual(cfg.llm.max_steps, 6)
        self.assertEqual(cfg.memory.db_path, Path("memory/conversations.db"))
        self.assertEqual(cfg.memory.recent_turns, 20)

    def test_partial_toml_overrides_keep_other_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            custom_path = Path(tmp_dir) / "config.toml"
            custom_path.write_text(
                '[llm]\nmax_steps = 3\n\n[tts]\nvoice = "en_US-lessac-low"\n',
                encoding="utf-8",
            )
            cfg = load_config(custom_path)
            self.assertEqual(cfg.llm.max_steps, 3)
            self.assertEqual(cfg.tts.voice, "en_US-lessac-low")
            self.assertEqual(cfg.stt.backend, "parakeet")  # untouched default

    def test_missing_explicit_config_path_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            missing = Path(tmp_dir) / "does_not_exist.toml"
            with self.assertRaises(FileNotFoundError):
                load_config(missing)

    def test_invalid_values_and_malformed_toml_fail_loudly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            bad_backend = Path(tmp_dir) / "bad_backend.toml"
            bad_backend.write_text('[stt]\nbackend = "whisper_magic"\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(bad_backend)

            bad_steps = Path(tmp_dir) / "bad_steps.toml"
            bad_steps.write_text("[llm]\nmax_steps = 0\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(bad_steps)

            bad_speed = Path(tmp_dir) / "bad_speed.toml"
            bad_speed.write_text("[tts]\nspeed = 3.0\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(bad_speed)

            bad_timeout = Path(tmp_dir) / "bad_timeout.toml"
            bad_timeout.write_text('[llm]\nprovider = "gemini"\ntimeout_seconds = 5.0\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(bad_timeout)

            missing_base_url = Path(tmp_dir) / "missing_base_url.toml"
            missing_base_url.write_text('[llm]\nprovider = "openai_compatible"\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(missing_base_url)

            bad_thinking = Path(tmp_dir) / "bad_thinking.toml"
            bad_thinking.write_text('[llm]\nthinking_level = "turbo"\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(bad_thinking)

            broken_syntax = Path(tmp_dir) / "broken.toml"
            broken_syntax.write_text("[llm\nmax_steps = 2\n", encoding="utf-8")
            with self.assertRaises(tomllib.TOMLDecodeError):
                load_config(broken_syntax)

    def test_load_secret_reads_temp_dotenv_and_fails_when_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            env_file = Path(tmp_dir) / ".env"
            env_file.write_text("TEST_JARVIS_KEY=super-secret-value\n", encoding="utf-8")

            with patch.dict(os.environ, {}, clear=True):
                self.assertEqual(load_secret("TEST_JARVIS_KEY", dotenv_path=env_file), "super-secret-value")
                with self.assertRaises(RuntimeError):
                    load_secret("MISSING_JARVIS_KEY", dotenv_path=env_file)


if __name__ == "__main__":
    unittest.main()
