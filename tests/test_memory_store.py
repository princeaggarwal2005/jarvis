"""Offline unit tests for SQLite history, profile.md facts, tool calls, and soft chimes."""

from datetime import date
from pathlib import Path
import queue
import tempfile
import time
import unittest

from google.genai import types
import numpy as np

from app.memory.store import (
    append_profile_fact,
    append_turn,
    build_memory_context,
    create_session,
    load_recent_turns,
    read_profile,
)
from app.voice.jarvis_app import (
    CHIME_AMPLITUDE,
    build_live_config,
    generate_chime,
    handle_tool_call,
    play_cue,
    session_receiver,
)
from app.voice.live_probe import OUTPUT_SAMPLE_RATE
from app.voice.turn_controller import TurnController


class _FakeToolSession:
    """Scripted session delivering tool_call, cancellation, transcriptions, and turn_complete."""

    def __init__(self, turns: list[list[types.LiveServerMessage]]) -> None:
        self._turns = iter(turns)
        self.tool_responses: list[list[types.FunctionResponse]] = []

    async def receive(self):
        for msg in next(self._turns, []):
            yield msg

    async def send_tool_response(self, *, function_responses) -> None:
        self.tool_responses.append(list(function_responses))


class MemoryStoreTests(unittest.TestCase):
    def test_sqlite_session_and_turns_persist_chronologically_and_skip_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "conversations.db"
            sid = create_session("NORMAL", db_path=db_path)
            self.assertEqual(sid, 1)

            self.assertFalse(append_turn(sid, "user", "   \n ", db_path=db_path))
            self.assertTrue(append_turn(sid, "user", "First question", db_path=db_path))
            self.assertTrue(append_turn(sid, "assistant", "First reply", db_path=db_path))
            self.assertTrue(append_turn(sid, "user", "Second question", db_path=db_path))

            with self.assertRaises(ValueError):
                append_turn(sid, "system", "Invalid", db_path=db_path)

            recent = load_recent_turns(limit=2, db_path=db_path)
            self.assertEqual([(r, t) for _, r, t in recent], [
                ("assistant", "First reply"),
                ("user", "Second question"),
            ])

    def test_profile_markdown_append_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            profile_path = Path(tmp_dir) / "profile.md"
            with self.assertRaises(ValueError):
                append_profile_fact("   ", profile_path=profile_path)

            entry = append_profile_fact(
                "Prefers\ndark roast   coffee",
                profile_path=profile_path,
                fact_date=date(2026, 12, 19),
            )
            self.assertEqual(entry, "- [2026-12-19] Prefers dark roast coffee")
            self.assertEqual(read_profile(profile_path), "- [2026-12-19] Prefers dark roast coffee")

    def test_build_memory_context_wraps_profile_and_history_tags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "conversations.db"
            profile_path = Path(tmp_dir) / "profile.md"
            self.assertEqual(build_memory_context(db_path=db_path, profile_path=profile_path), "")

            append_profile_fact("Uses Windows 11", profile_path=profile_path, fact_date=date(2026, 12, 19))
            sid = create_session("NORMAL", db_path=db_path)
            append_turn(sid, "user", "Remember I use Windows 11", db_path=db_path)

            ctx = build_memory_context(max_turns=10, db_path=db_path, profile_path=profile_path)
            self.assertIn("passive reference data", ctx)
            self.assertIn("<user_profile>\n- [2026-12-19] Uses Windows 11\n</user_profile>", ctx)
            self.assertIn("<recent_history>", ctx)
            self.assertIn("user: Remember I use Windows 11", ctx)
            self.assertIn("</recent_history>", ctx)


class ToolAndChimeTests(unittest.TestCase):
    def test_handle_tool_call_saves_fact_and_rejects_unknown_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            profile_path = Path(tmp_dir) / "profile.md"
            tool_call = types.LiveServerToolCall(
                function_calls=[
                    types.FunctionCall(
                        id="call-1",
                        name="save_profile_fact",
                        args={"fact": "Testing headphones"},
                    ),
                    types.FunctionCall(
                        id="call-2",
                        name="delete_everything",
                        args={},
                    ),
                ]
            )
            responses, logs = handle_tool_call(tool_call, profile_path=profile_path)
            self.assertEqual(len(responses), 2)
            self.assertEqual(responses[0].id, "call-1")
            self.assertEqual(responses[0].response["status"], "saved")
            self.assertEqual(responses[1].id, "call-2")
            self.assertEqual(responses[1].response["status"], "error")
            self.assertIn("Testing headphones", read_profile(profile_path))
            self.assertTrue(any("[TOOL] save_profile_fact" in line for line in logs))

    def test_build_live_config_includes_tool_and_memory_context(self) -> None:
        empty_cfg = build_live_config(manual_vad=False, memory_context="")
        assert isinstance(empty_cfg.system_instruction, types.Content)
        self.assertIsNone(empty_cfg.system_instruction.role)
        empty_text = empty_cfg.system_instruction.parts[0].text
        self.assertIn("No saved profile facts or prior conversation turns exist yet", empty_text)

        cfg = build_live_config(manual_vad=False, memory_context="<user_profile>\n- fact\n</user_profile>")
        assert isinstance(cfg.system_instruction, types.Content)
        self.assertIsNone(cfg.system_instruction.role)
        text = cfg.system_instruction.parts[0].text
        self.assertIn("You DO have persistent memory", text)
        self.assertIn("do not claim you have no memory across sessions", text)
        self.assertIn("<user_profile>", text)
        self.assertIsNotNone(cfg.tools)
        assert cfg.tools is not None
        self.assertEqual(cfg.tools[0].function_declarations[0].name, "save_profile_fact")

    def test_generate_chime_low_amplitude_and_fade_envelope(self) -> None:
        pcm_bytes = generate_chime(523.25, duration_ms=100)
        samples = np.frombuffer(pcm_bytes, dtype=np.int16)
        self.assertEqual(len(samples), int(OUTPUT_SAMPLE_RATE * 0.100))
        self.assertEqual(int(samples[0]), 0)
        self.assertLess(abs(int(samples[-1])), 50)
        self.assertLessEqual(int(np.max(np.abs(samples))), int(CHIME_AMPLITUDE * 32_767) + 2)

        q: queue.Queue[bytes | None] = queue.Queue()
        play_cue("wake", q)
        self.assertFalse(q.empty())


class SessionPersistenceTests(unittest.IsolatedAsyncioTestCase):
    async def test_session_receiver_handles_tool_call_cancellation_and_saves_turns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "conversations.db"
            profile_path = Path(tmp_dir) / "profile.md"
            sid = create_session("NORMAL", db_path=db_path)

            messages = [
                [
                    types.LiveServerMessage(
                        server_content=types.LiveServerContent(
                            input_transcription=types.Transcription(text="Remember my ")
                        )
                    ),
                    types.LiveServerMessage(
                        server_content=types.LiveServerContent(
                            input_transcription=types.Transcription(text="name is Alex.", finished=True)
                        )
                    ),
                    types.LiveServerMessage(
                        tool_call=types.LiveServerToolCall(
                            function_calls=[
                                types.FunctionCall(
                                    id="fc-1",
                                    name="save_profile_fact",
                                    args={"fact": "Name is Alex"},
                                )
                            ]
                        )
                    ),
                    types.LiveServerMessage(
                        tool_call_cancellation=types.LiveServerToolCallCancellation(ids=["fc-99"])
                    ),
                    types.LiveServerMessage(
                        server_content=types.LiveServerContent(
                            output_transcription=types.Transcription(text="Got it, Alex.", finished=True),
                            turn_complete=True,
                        )
                    ),
                ],
                [],
            ]
            session = _FakeToolSession(messages)
            speaker_queue: queue.Queue[bytes | None] = queue.Queue()
            controller = TurnController()

            await session_receiver(
                session=session,
                speaker_queue=speaker_queue,
                controller=controller,
                start_time=time.monotonic(),
                session_id=sid,
                db_path=db_path,
                profile_path=profile_path,
            )

            self.assertEqual(len(session.tool_responses), 1)
            self.assertEqual(session.tool_responses[0][0].id, "fc-1")
            self.assertIn("Name is Alex", read_profile(profile_path))
            turns = load_recent_turns(limit=10, db_path=db_path)
            self.assertEqual([(r, t) for _, r, t in turns], [
                ("user", "Remember my name is Alex."),
                ("assistant", "Got it, Alex."),
            ])


if __name__ == "__main__":
    unittest.main()
