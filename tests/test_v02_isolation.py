"""AST-based architecture boundary tests for Jarvis v0.2."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest

CORE_FORBIDDEN_SHELL_MODULES = {
    "pynput",
    "sounddevice",
    "tkinter",
    "voice",
    "onnx_asr",
    "piper_tts",
}


def _imported_module_parts(file_path: Path) -> set[str]:
    tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    parts: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts.update(alias.name.split("."))
        elif isinstance(node, ast.ImportFrom) and node.module:
            parts.update(node.module.split("."))
    return parts


class V02IsolationTests(unittest.TestCase):
    def test_jarvis_core_and_memory_have_zero_shell_or_audio_imports(self) -> None:
        core_files = [
            *sorted(Path("app/brain").glob("*.py")),
            *sorted(Path("app/memory").glob("*.py")),
        ]
        self.assertGreater(len(core_files), 0)
        for file_path in core_files:
            overlap = _imported_module_parts(file_path) & CORE_FORBIDDEN_SHELL_MODULES
            self.assertEqual(
                overlap,
                set(),
                f"Core/Memory module {file_path} must stay UI/audio-agnostic, "
                f"but imported: {sorted(overlap)}",
            )


if __name__ == "__main__":
    unittest.main()
