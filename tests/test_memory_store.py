"""Offline unit tests for SQLite conversation history and profile.md persistence."""

from __future__ import annotations

from datetime import date
from pathlib import Path
import tempfile
import unittest

from app.memory.store import (
    append_profile_fact,
    append_turn,
    create_session,
    load_recent_turns,
    read_profile,
)


class MemoryStoreTests(unittest.TestCase):
    def test_sqlite_session_and_turns_persist_chronologically_and_skip_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "conversations.db"
            sid = create_session("voice_v02", db_path=db_path)
            self.assertEqual(sid, 1)

            self.assertFalse(append_turn(sid, "user", "   \n ", db_path=db_path))
            self.assertTrue(append_turn(sid, "user", "First question", db_path=db_path))
            self.assertTrue(append_turn(sid, "assistant", "First reply", db_path=db_path))
            self.assertTrue(append_turn(sid, "user", "Second question", db_path=db_path))

            with self.assertRaises(ValueError):
                append_turn(sid, "system", "Invalid", db_path=db_path)

            recent = load_recent_turns(limit=2, db_path=db_path)
            self.assertEqual(
                [(r, t) for _, r, t in recent],
                [
                    ("assistant", "First reply"),
                    ("user", "Second question"),
                ],
            )

    def test_profile_markdown_append_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            profile_path = Path(tmp_dir) / "profile.md"
            self.assertEqual(read_profile(profile_path), "")
            with self.assertRaises(ValueError):
                append_profile_fact("   ", profile_path=profile_path)

            entry = append_profile_fact(
                "Prefers\ndark roast   coffee",
                profile_path=profile_path,
                fact_date=date(2026, 12, 19),
            )
            self.assertEqual(entry, "- [2026-12-19] Prefers dark roast coffee")
            self.assertEqual(read_profile(profile_path), "- [2026-12-19] Prefers dark roast coffee")


if __name__ == "__main__":
    unittest.main()
