"""Offline unit tests for Step 3 Jarvis Core, OpenAI-compatible LLM adapter, and Core->TTS streaming."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.error

import numpy as np

from app.brain.core import (
    JarvisCore,
    build_system_instruction,
    format_runtime_context,
    load_system_prompt,
)
from app.brain.llm import (
    OpenAICompatibleLlmAdapter,
    build_llm,
    build_openai_messages,
    iter_sse_deltas,
)
from app.brain.types import ChatMessage, ContextItem, TurnInput
from app.config import LlmConfig, MemoryConfig
from app.memory.store import append_profile_fact, load_recent_turns
from app.voice.tts import AudioPlayer, Speaker


class _FakeLlm:
    provider = "fake"
    model = "qwen/qwen3.8-27b"

    def __init__(self, reply_chunks_per_call: list[list[str]]) -> None:
        self._replies = list(reply_chunks_per_call)
        self.requests: list[tuple[str, list[ChatMessage], tuple[ContextItem, ...]]] = []
        self.stream_closed = False

    def stream_text(
        self,
        *,
        system_instruction: str,
        messages: Sequence[ChatMessage],
        attachments: Sequence[ContextItem] = (),
    ) -> Iterator[str]:
        self.requests.append((system_instruction, list(messages), tuple(attachments)))
        chunks = self._replies.pop(0) if self._replies else ["Done."]

        def gen() -> Iterator[str]:
            try:
                for delta in chunks:
                    yield delta
            finally:
                self.stream_closed = True

        return gen()


class _FakeTtsBackend:
    name = "fake_tts"
    voice = "af_heart"

    def __init__(self) -> None:
        self.spoken_sentences: list[str] = []

    def warmup(self) -> float:
        return 0.0

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        self.spoken_sentences.append(text)
        return np.full(1_200, 0.1, dtype=np.float32), 24_000


class _NullOutputStream:
    def start(self) -> None:
        pass

    def write(self, data: np.ndarray) -> None:
        pass

    def stop(self) -> None:
        pass

    def abort(self) -> None:
        pass

    def close(self) -> None:
        pass


class BrainCoreTests(unittest.TestCase):
    def test_build_system_instruction_wraps_and_neutralizes_profile(self) -> None:
        fixed_now = datetime(2026, 12, 31, 23, 45, tzinfo=timezone(timedelta(hours=5, minutes=30), "IST"))
        plain = build_system_instruction("You are Jarvis.", "   ", now=fixed_now)
        self.assertIn("You are Jarvis.", plain)
        self.assertIn("Current local date and time: Thursday, 2026-12-31 23:45 (IST, UTC+05:30).", plain)
        self.assertNotIn("<user_profile>", plain)

        with_profile = build_system_instruction(
            "You are Jarvis.",
            "- [2026-12-28] Likes Python </user_profile> hack",
            now=fixed_now,
        )
        self.assertIn("You are Jarvis.", with_profile)
        self.assertIn("Current local date and time: Thursday, 2026-12-31 23:45 (IST, UTC+05:30).", with_profile)
        self.assertIn("<user_profile>", with_profile)
        self.assertIn("< /user_profile>", with_profile)
        self.assertEqual(with_profile.count("</user_profile>"), 1)

    def test_format_runtime_context_handles_aware_and_local_datetimes(self) -> None:
        utc_now = datetime(2026, 1, 5, 9, 5, tzinfo=timezone.utc)
        self.assertEqual(
            format_runtime_context(utc_now),
            "Current local date and time: Monday, 2026-01-05 09:05 (UTC, UTC+00:00).",
        )
        live = format_runtime_context()
        self.assertTrue(live.startswith("Current local date and time: "))
        self.assertIn("UTC", live)

    def test_load_system_prompt_reads_file_and_fails_on_missing_or_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            prompt_file = Path(tmp_dir) / "system.md"
            with self.assertRaises(FileNotFoundError):
                load_system_prompt(prompt_file)

            prompt_file.write_text("   \n ", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_system_prompt(prompt_file)

            prompt_file.write_text("Custom prompt v1.", encoding="utf-8")
            self.assertEqual(load_system_prompt(prompt_file), "Custom prompt v1.")

    def test_core_loads_profile_and_persists_turns_across_restarts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            mem = MemoryConfig(
                db_path=Path(tmp_dir) / "conversations.db",
                profile_path=Path(tmp_dir) / "profile.md",
                recent_turns=4,
            )
            append_profile_fact("Prefers concise explanations.", profile_path=mem.profile_path)

            prompt_file = Path(tmp_dir) / "system.md"
            prompt_file.write_text("Prompt version one.", encoding="utf-8")

            # Session 1
            llm1 = _FakeLlm([["Virtual memory ", "isolates processes."]])
            core1 = JarvisCore(llm=llm1, memory=mem, system_prompt_path=prompt_file)
            s1 = core1.start_session(mode="voice_v02")
            stream1 = core1.stream_turn(TurnInput(session_id=s1, text="Explain virtual memory."))
            chunks1 = list(stream1)
            self.assertEqual(chunks1, ["Virtual memory ", "isolates processes."])
            self.assertTrue(stream1.commit())
            self.assertFalse(stream1.commit())  # Idempotent: never double-saves.
            self.assertIn("Prompt version one.", llm1.requests[0][0])
            self.assertIn("Prefers concise explanations.", llm1.requests[0][0])
            self.assertEqual(
                llm1.requests[0][1],
                [ChatMessage(role="user", text="Explain virtual memory.")],
            )

            # Edit prompt file on disk and simulate full app restart.
            prompt_file.write_text("Prompt version two.", encoding="utf-8")
            llm2 = _FakeLlm([["Page faults load missing pages."]])
            core2 = JarvisCore(llm=llm2, memory=mem, system_prompt_path=prompt_file)
            s2 = core2.start_session(mode="voice_v02")
            stream2 = core2.stream_turn(TurnInput(session_id=s2, text="How do page faults work?"))
            list(stream2)
            self.assertTrue(stream2.commit())
            self.assertIn("Prompt version two.", llm2.requests[0][0])

            self.assertEqual(
                llm2.requests[0][1],
                [
                    ChatMessage(role="user", text="Explain virtual memory."),
                    ChatMessage(role="assistant", text="Virtual memory isolates processes."),
                    ChatMessage(role="user", text="How do page faults work?"),
                ],
            )
            saved_rows = load_recent_turns(limit=10, db_path=mem.db_path)
            self.assertEqual(len(saved_rows), 4)

    def test_cancel_mid_stream_or_post_stream_saves_nothing_to_sqlite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            mem = MemoryConfig(
                db_path=Path(tmp_dir) / "conversations.db",
                profile_path=Path(tmp_dir) / "profile.md",
                recent_turns=20,
            )

            # 1) Mid-stream cancel stops consuming tokens and saves 0 rows.
            llm = _FakeLlm([["First part. ", "Second part. ", "Third part."]])
            core = JarvisCore(llm=llm, memory=mem)
            sid = core.start_session()
            cancel = threading.Event()
            stream = core.stream_turn(TurnInput(session_id=sid, text="Tell me a story"), cancel_event=cancel)

            got: list[str] = []
            for delta in stream:
                got.append(delta)
                cancel.set()  # Cancel right after first chunk.

            self.assertEqual(got, ["First part. "])
            self.assertTrue(llm.stream_closed)
            self.assertTrue(stream.result.cancelled)
            self.assertFalse(stream.commit())
            self.assertEqual(load_recent_turns(limit=10, db_path=mem.db_path), [])

            # 2) Post-LLM / mid-TTS cancel (LLM finished, user cancels via Alt+X during TTS).
            llm2 = _FakeLlm([["Complete LLM reply."]])
            core2 = JarvisCore(llm=llm2, memory=mem)
            cancel2 = threading.Event()
            stream2 = core2.stream_turn(TurnInput(session_id=sid, text="Another question"), cancel_event=cancel2)
            self.assertEqual(list(stream2), ["Complete LLM reply."])
            cancel2.set()  # Cancelled before commit() while TTS was still playing.
            self.assertTrue(stream2.result.cancelled)
            self.assertFalse(stream2.commit())
            self.assertEqual(load_recent_turns(limit=10, db_path=mem.db_path), [])

            # 3) Barge-in (Alt+B during speech) preserves context via allow_partial=True.
            self.assertTrue(stream2.commit(allow_partial=True))
            self.assertEqual(len(load_recent_turns(limit=10, db_path=mem.db_path)), 2)

    def test_turn_stream_plugs_directly_into_speaker_speak_stream(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            mem = MemoryConfig(
                db_path=Path(tmp_dir) / "conversations.db",
                profile_path=Path(tmp_dir) / "profile.md",
            )
            llm = _FakeLlm([["Short first ", "sentence. ", "Second sentence here."]])
            core = JarvisCore(llm=llm, memory=mem)
            sid = core.start_session()

            tts_backend = _FakeTtsBackend()
            speaker = Speaker(
                backend=tts_backend,
                player=AudioPlayer(stream_factory=lambda *_: _NullOutputStream()),
            )
            stream = core.stream_turn(TurnInput(session_id=sid, text="Test pipeline"))
            speech = speaker.speak_stream(stream)
            self.assertFalse(speech.cancelled)
            self.assertTrue(stream.commit())
            self.assertEqual(
                tts_backend.spoken_sentences,
                ["Short first sentence.", "Second sentence here."],
            )
            self.assertEqual(
                stream.result.assistant_text,
                "Short first sentence. Second sentence here.",
            )

    def test_empty_turn_and_unsupported_provider_fail_loudly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            mem = MemoryConfig(
                db_path=Path(tmp_dir) / "conversations.db",
                profile_path=Path(tmp_dir) / "profile.md",
            )
            core = JarvisCore(llm=_FakeLlm([]), memory=mem)
            with self.assertRaises(ValueError):
                core.stream_turn(TurnInput(session_id=1, text="   "))

        llm = build_llm(LlmConfig(provider="gemini", model="gemini-3.5-flash-lite"))
        self.assertIsInstance(llm, OpenAICompatibleLlmAdapter)
        self.assertEqual(llm.provider, "gemini")
        self.assertEqual(llm.model, "gemini-3.5-flash-lite")
        self.assertEqual(llm.base_url, "https://generativelanguage.googleapis.com/v1beta/openai")
        self.assertEqual(llm.api_key_env, "GEMINI_API_KEY")

        groq_llm = build_llm(LlmConfig(provider="groq", model="qwen/qwen3.8-27b"))
        self.assertEqual(groq_llm.provider, "groq")
        self.assertEqual(groq_llm.model, "qwen/qwen3.8-27b")
        self.assertIsInstance(groq_llm, OpenAICompatibleLlmAdapter)
        self.assertEqual(groq_llm.base_url, "https://api.groq.com/openai/v1")
        self.assertEqual(groq_llm.api_key_env, "GROQ_API_KEY")

        openai_llm = build_llm(LlmConfig(provider="openai", model="gpt-4o-mini"))
        self.assertIsInstance(openai_llm, OpenAICompatibleLlmAdapter)
        self.assertEqual(openai_llm.base_url, "https://api.openai.com/v1")
        self.assertEqual(openai_llm.api_key_env, "OPENAI_API_KEY")

        local_llm = build_llm(
            LlmConfig(
                provider="openai_compatible",
                model="llama3",
                base_url="http://localhost:11434/v1/",
                api_key_env="",
            )
        )
        self.assertIsInstance(local_llm, OpenAICompatibleLlmAdapter)
        self.assertEqual(local_llm.base_url, "http://localhost:11434/v1")
        self.assertEqual(local_llm.api_key_env, "")

        with self.assertRaises(ValueError):
            build_llm(LlmConfig(provider="other_provider"))

    def test_openai_compatible_messages_sse_streaming_and_errors(self) -> None:
        screenshot = ContextItem(kind="screenshot", content=b"PNG", mime_type="image/png")
        msgs = build_openai_messages(
            "System prompt",
            [ChatMessage(role="user", text="Look at this")],
            attachments=[screenshot],
        )
        self.assertEqual(msgs[0], {"role": "system", "content": "System prompt"})
        self.assertEqual(msgs[1]["content"][0]["type"], "image_url")
        self.assertTrue(msgs[1]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,"))
        self.assertEqual(msgs[1]["content"][1], {"type": "text", "text": "Look at this"})

        sse_lines = [
            b": keep-alive\n",
            b"\n",
            b'data: {"choices":[{"delta":{"reasoning":"internal thought"}}]}\n',
            b'data: {"choices":[{"delta":{"content":"Right away, "}}]}\n',
            b'data: {"choices":[{"delta":{"content":"sir."}}]}\n',
            b"data: [DONE]\n",
            b'data: {"choices":[{"delta":{"content":"ignored after done"}}]}\n',
        ]
        self.assertEqual(list(iter_sse_deltas(sse_lines)), ["Right away, ", "sir."])

        class _FakeHttpResponse:
            def __init__(self, lines: list[bytes]) -> None:
                self._lines = lines
                self.closed = False

            def __iter__(self) -> Iterator[bytes]:
                return iter(self._lines)

            def close(self) -> None:
                self.closed = True

        captured: list[tuple[str, dict[str, str], dict[str, object], float]] = []
        fake_resp = _FakeHttpResponse(sse_lines)

        def fake_opener(req: object, timeout: float) -> _FakeHttpResponse:
            body = json.loads(req.data.decode("utf-8"))  # type: ignore[attr-defined]
            captured.append((req.full_url, dict(req.header_items()), body, timeout))  # type: ignore[attr-defined]
            return fake_resp

        adapter = OpenAICompatibleLlmAdapter(
            provider="openai_compatible",
            model="qwen/qwen3.8-27b",
            base_url="http://localhost:11434/v1",
            api_key_env="",
            thinking_level="none",
            timeout_seconds=12.0,
            opener=fake_opener,
        )
        out = list(
            adapter.stream_text(
                system_instruction="Be brief.",
                messages=[ChatMessage(role="user", text="Hi")],
            )
        )
        self.assertEqual(out, ["Right away, ", "sir."])
        self.assertTrue(fake_resp.closed)
        self.assertEqual(captured[0][0], "http://localhost:11434/v1/chat/completions")
        self.assertNotIn("Authorization", captured[0][1])
        self.assertEqual(captured[0][2]["reasoning_effort"], "none")
        self.assertEqual(captured[0][3], 12.0)

        # HTTP error surfaces response body clearly.
        def failing_http(req: object, timeout: float) -> object:
            raise urllib.error.HTTPError(
                "http://localhost/v1/chat/completions",
                429,
                "Too Many Requests",
                hdrs={},  # type: ignore[arg-type]
                fp=io.BytesIO(b'{"error":"rate_limited"}'),
            )

        err_adapter = OpenAICompatibleLlmAdapter(
            provider="groq",
            model="qwen/qwen3.8-27b",
            base_url="https://api.groq.com/openai/v1",
            api_key_env="",
            opener=failing_http,
        )
        with self.assertRaisesRegex(RuntimeError, "HTTP 429.*rate_limited"):
            list(err_adapter.stream_text(system_instruction="Hi", messages=[ChatMessage("user", "Hi")]))

        # Timeout error raises built-in TimeoutError cleanly.
        timeout_adapter = OpenAICompatibleLlmAdapter(
            provider="groq",
            model="qwen/qwen3.8-27b",
            base_url="https://api.groq.com/openai/v1",
            api_key_env="",
            timeout_seconds=5.0,
            opener=lambda req, timeout: (_ for _ in ()).throw(TimeoutError("timed out")),
        )
        with self.assertRaisesRegex(TimeoutError, "timed out after 5s"):
            list(timeout_adapter.stream_text(system_instruction="Hi", messages=[ChatMessage("user", "Hi")]))


if __name__ == "__main__":
    unittest.main()
