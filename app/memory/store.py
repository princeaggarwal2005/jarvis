"""Local SQLite conversation history and inspectable Markdown personal profile."""

from __future__ import annotations

import contextlib
from datetime import date, datetime, timezone
from pathlib import Path
import sqlite3

DEFAULT_MEMORY_DIR = Path("memory")
DEFAULT_DB_PATH = DEFAULT_MEMORY_DIR / "conversations.db"
DEFAULT_PROFILE_PATH = DEFAULT_MEMORY_DIR / "profile.md"
VALID_ROLES = {"user", "assistant"}


def _connect(db_path: Path) -> sqlite3.Connection:
    """Open SQLite connection and ensure schema tables exist."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=5.0)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            started_at TEXT NOT NULL,
            mode TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS turns (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL REFERENCES sessions(id),
            role TEXT NOT NULL,
            text TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def create_session(mode: str, db_path: Path = DEFAULT_DB_PATH) -> int:
    """Insert a new conversation session row and return its integer ID."""
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with contextlib.closing(_connect(db_path)) as conn:
        with conn:
            cursor = conn.execute(
                "INSERT INTO sessions (started_at, mode) VALUES (?, ?)",
                (started_at, mode),
            )
            assert cursor.lastrowid is not None
            return int(cursor.lastrowid)


def append_turn(
    session_id: int,
    role: str,
    text: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> bool:
    """Persist a non-empty conversation turn and return True if a row was written."""
    if role not in VALID_ROLES:
        raise ValueError(f"Unsupported role {role!r}; expected one of {sorted(VALID_ROLES)}")
    cleaned = text.strip()
    if not cleaned:
        return False
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with contextlib.closing(_connect(db_path)) as conn:
        with conn:
            conn.execute(
                "INSERT INTO turns (session_id, role, text, created_at) VALUES (?, ?, ?, ?)",
                (session_id, role, cleaned, created_at),
            )
    return True


def load_recent_turns(
    limit: int = 10,
    db_path: Path = DEFAULT_DB_PATH,
) -> list[tuple[str, str, str]]:
    """Return up to `limit` most recent turns in chronological (created_at, role, text) order."""
    if limit <= 0 or not db_path.exists():
        return []
    with contextlib.closing(_connect(db_path)) as conn:
        rows = conn.execute(
            "SELECT created_at, role, text FROM turns ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [(str(ts), str(role), str(text)) for ts, role, text in reversed(rows)]


def append_profile_fact(
    fact: str,
    profile_path: Path = DEFAULT_PROFILE_PATH,
    fact_date: date | None = None,
) -> str:
    """Validate a personal fact and append it as a dated bullet to profile.md."""
    cleaned = " ".join(fact.split()).strip()
    if not cleaned:
        raise ValueError("Fact must not be empty.")
    stamp = (fact_date or date.today()).isoformat()
    entry = f"- [{stamp}] {cleaned}"
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    with profile_path.open("a", encoding="utf-8") as handle:
        handle.write(f"{entry}\n")
    return entry


def read_profile(profile_path: Path = DEFAULT_PROFILE_PATH) -> str:
    """Return raw profile.md text if present, else an empty string."""
    if not profile_path.exists():
        return ""
    return profile_path.read_text(encoding="utf-8").strip()
