"""Offline unit tests for queues, audio slicing, barge-in, and CLI flags in live_chat.py."""

import asyncio
import queue
import time
import unittest

from google.genai import types

from app.voice.live_chat import (
    SPEAKER_SLICE_BYTES,
    drain_queue,
    enqueue_mic_chunk,
    live_receiver,
    parse_args,
    slice_pcm_chunks,
)


class _FakeLiveSession:
    """Scripted multi-turn stand-in for genai.live.AsyncSession."""

    def __init__(self, turns: list[list[types.LiveServerMessage]]) -> None:
        self._turns = iter(turns)

    async def receive(self):
        for msg in next(self._turns, []):
            yield msg


class LiveChatUnitTests(unittest.TestCase):
    def test_enqueue_mic_chunk_keeps_latest_when_full(self) -> None:
        async def run() -> list[bytes]:
            mic_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=2)
            self.assertFalse(enqueue_mic_chunk(mic_queue, b"c1"))
            self.assertFalse(enqueue_mic_chunk(mic_queue, b"c2"))
            self.assertTrue(enqueue_mic_chunk(mic_queue, b"c3"))
            self.assertTrue(enqueue_mic_chunk(mic_queue, b"c4"))
            return [await mic_queue.get(), await mic_queue.get()]

        self.assertEqual(asyncio.run(run()), [b"c3", b"c4"])

    def test_drain_queue_clears_all_items(self) -> None:
        speaker_queue: queue.Queue[bytes | None] = queue.Queue()
        self.assertEqual(drain_queue(speaker_queue), 0)

        for chunk in (b"a", b"b", b"c"):
            speaker_queue.put(chunk)

        self.assertEqual(drain_queue(speaker_queue), 3)
        self.assertTrue(speaker_queue.empty())

    def test_slice_pcm_chunks_splits_audio_into_50ms_slices(self) -> None:
        self.assertEqual(slice_pcm_chunks(b""), [])
        with self.assertRaises(ValueError):
            slice_pcm_chunks(b"abcd", slice_bytes=0)

        payload = b"x" * (SPEAKER_SLICE_BYTES * 2 + 200)
        slices = slice_pcm_chunks(payload)
        self.assertEqual([len(s) for s in slices], [SPEAKER_SLICE_BYTES, SPEAKER_SLICE_BYTES, 200])
        self.assertEqual(b"".join(slices), payload)

    def test_parse_args_defaults_and_overrides(self) -> None:
        defaults = parse_args([])
        self.assertIsNone(defaults.input_device)
        self.assertIsNone(defaults.output_device)

        custom = parse_args(["--input-device", "2", "--output-device", "4"])
        self.assertEqual(custom.input_device, 2)
        self.assertEqual(custom.output_device, 4)


class LiveReceiverBargeInTests(unittest.IsolatedAsyncioTestCase):
    async def test_barge_in_drains_queued_audio_and_continues_next_turn(self) -> None:
        turn1_audio = types.LiveServerMessage(
            server_content=types.LiveServerContent(
                model_turn=types.Content(
                    parts=[types.Part(inline_data=types.Blob(data=b"A" * (SPEAKER_SLICE_BYTES * 2)))]
                )
            )
        )
        turn1_interrupted = types.LiveServerMessage(
            server_content=types.LiveServerContent(interrupted=True, turn_complete=True)
        )
        turn2_audio = types.LiveServerMessage(
            server_content=types.LiveServerContent(
                model_turn=types.Content(
                    parts=[types.Part(inline_data=types.Blob(data=b"B" * SPEAKER_SLICE_BYTES))]
                ),
                turn_complete=True,
            )
        )
        session = _FakeLiveSession([[turn1_audio, turn1_interrupted], [turn2_audio], []])
        speaker_queue: queue.Queue[bytes | None] = queue.Queue()

        await live_receiver(session, speaker_queue, time.monotonic())

        remaining: list[bytes | None] = []
        while not speaker_queue.empty():
            remaining.append(speaker_queue.get_nowait())
        self.assertEqual(remaining, [b"B" * SPEAKER_SLICE_BYTES])


if __name__ == "__main__":
    unittest.main()
