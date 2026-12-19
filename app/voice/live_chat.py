"""Step 3A: live two-way voice chat with Gemini Live API, streaming playback, and barge-in."""

from __future__ import annotations

import argparse
import asyncio
import queue
import threading
import time

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
import numpy as np
import sounddevice as sd

from app.voice.live_probe import (
    API_VERSION,
    INPUT_SAMPLE_RATE,
    MODEL_ID,
    OUTPUT_SAMPLE_RATE,
    load_api_key,
    log_event,
)
from app.voice.loopback import BLOCKSIZE, CHANNELS, DTYPE

MIC_QUEUE_MAXSIZE = 32  # ~1.0 s of 32 ms chunks; prevents unbounded latency backlog
SPEAKER_SLICE_BYTES = 2400  # 1200 mono int16 frames at 24 kHz = 50 ms per playback slice
SYSTEM_INSTRUCTION = (
    "You are Jarvis, a concise, helpful spoken voice assistant. "
    "Keep replies natural, direct, and brief unless asked for detail."
)


def enqueue_mic_chunk(mic_queue: asyncio.Queue[bytes], chunk: bytes) -> bool:
    """Insert a mic PCM chunk into a bounded queue, dropping the oldest chunk if full.

    Returns True when an older chunk had to be evicted.
    """
    dropped = False
    if mic_queue.full():
        try:
            mic_queue.get_nowait()
            dropped = True
        except asyncio.QueueEmpty:
            pass
    mic_queue.put_nowait(chunk)
    return dropped


def drain_queue(q: queue.Queue[bytes | None]) -> int:
    """Remove all currently queued items without blocking and return how many were cleared."""
    cleared = 0
    while True:
        try:
            q.get_nowait()
            cleared += 1
        except queue.Empty:
            return cleared


def slice_pcm_chunks(pcm_bytes: bytes, slice_bytes: int = SPEAKER_SLICE_BYTES) -> list[bytes]:
    """Split a 24 kHz PCM payload into small slices so barge-in stops playback promptly."""
    if slice_bytes <= 0:
        raise ValueError("slice_bytes must be positive")
    if not pcm_bytes:
        return []
    return [pcm_bytes[i : i + slice_bytes] for i in range(0, len(pcm_bytes), slice_bytes)]


def speaker_worker(
    speaker_queue: queue.Queue[bytes | None],
    output_device: int | None,
    errors: list[BaseException],
) -> None:
    """Play queued 24 kHz mono int16 PCM chunks sequentially until None sentinel arrives."""
    try:
        with sd.RawOutputStream(
            samplerate=OUTPUT_SAMPLE_RATE,
            channels=CHANNELS,
            dtype=DTYPE,
            device=output_device,
        ) as stream:
            while True:
                chunk = speaker_queue.get()
                if chunk is None:
                    break
                stream.write(chunk)
    except sd.PortAudioError as exc:
        errors.append(exc)


async def mic_sender(
    session: genai.live.AsyncSession,
    mic_queue: asyncio.Queue[bytes],
) -> None:
    """Forward live 16 kHz mono int16 PCM chunks from mic_queue to the Live API session."""
    while True:
        chunk = await mic_queue.get()
        await session.send_realtime_input(
            audio=types.Blob(data=chunk, mime_type=f"audio/pcm;rate={INPUT_SAMPLE_RATE}")
        )


async def live_receiver(
    session: genai.live.AsyncSession,
    speaker_queue: queue.Queue[bytes | None],
    start_time: float,
) -> None:
    """Receive multi-turn Gemini Live events, enqueue 50 ms audio slices, and handle barge-in."""
    while True:
        got_message = False
        async for message in session.receive():
            got_message = True
            if message.setup_complete is not None:
                log_event(start_time, "setup_complete (speak now, Ctrl+C to quit)")

            sc = message.server_content
            if not sc:
                continue

            for label, tr in (
                ("input_transcription", sc.input_transcription),
                ("output_transcription", sc.output_transcription),
            ):
                if tr and tr.text:
                    suffix = " (finished)" if tr.finished else ""
                    log_event(start_time, f"{label}: {tr.text!r}{suffix}")

            if sc.interrupted:
                cleared = drain_queue(speaker_queue)
                log_event(start_time, f"[BARGE-IN] cleared {cleared} queued audio slices")

            if sc.model_turn and sc.model_turn.parts:
                for part in sc.model_turn.parts:
                    if part.inline_data and part.inline_data.data:
                        for pcm_slice in slice_pcm_chunks(part.inline_data.data):
                            speaker_queue.put(pcm_slice)
                    elif part.text:
                        log_event(start_time, f"text: {part.text!r}")

            if sc.turn_complete:
                log_event(start_time, "turn_complete=True")
            elif sc.interaction_status == types.InteractionStatus.IDLE:
                log_event(start_time, "interaction_status=IDLE")

        if not got_message:
            log_event(start_time, "session closed by server")
            break


async def run_chat(input_device: int | None, output_device: int | None) -> None:
    """Open audio streams, connect to Gemini Live API, and run bidirectional voice chat."""
    api_key = load_api_key()
    sd.check_input_settings(
        device=input_device,
        samplerate=INPUT_SAMPLE_RATE,
        channels=CHANNELS,
        dtype=DTYPE,
    )
    sd.check_output_settings(
        device=output_device,
        samplerate=OUTPUT_SAMPLE_RATE,
        channels=CHANNELS,
        dtype=DTYPE,
    )
    in_name = sd.query_devices(input_device, "input")["name"]
    out_name = sd.query_devices(output_device, "output")["name"]

    client = genai.Client(api_key=api_key, http_options={"api_version": API_VERSION})
    config = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=SYSTEM_INSTRUCTION,
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
    )

    loop = asyncio.get_running_loop()
    mic_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=MIC_QUEUE_MAXSIZE)
    speaker_queue: queue.Queue[bytes | None] = queue.Queue()
    speaker_errors: list[BaseException] = []
    start_time = time.monotonic()
    dropped_chunks = 0

    def enqueue_from_loop(pcm_bytes: bytes) -> None:
        nonlocal dropped_chunks
        if enqueue_mic_chunk(mic_queue, pcm_bytes):
            dropped_chunks += 1
            if dropped_chunks == 1 or dropped_chunks % 25 == 0:
                log_event(start_time, f"[mic_queue full] dropped oldest chunk (total={dropped_chunks})")

    def mic_callback(
        indata: np.ndarray,
        frames: int,
        time_info: object,
        status: sd.CallbackFlags,
    ) -> None:
        # Runs on PortAudio's real-time thread: copy to bytes and bridge safely to asyncio.
        pcm_bytes = indata.tobytes()
        if not loop.is_closed():
            try:
                loop.call_soon_threadsafe(enqueue_from_loop, pcm_bytes)
                if status:
                    loop.call_soon_threadsafe(log_event, start_time, f"[mic status] {status}")
            except RuntimeError:
                pass  # Event loop closed during shutdown.

    print(f"Input : [{input_device if input_device is not None else 'default'}] {in_name}")
    print(f"Output: [{output_device if output_device is not None else 'default'}] {out_name}")
    log_event(start_time, f"connecting to {MODEL_ID} ({API_VERSION})...")

    player_thread = threading.Thread(
        target=speaker_worker,
        args=(speaker_queue, output_device, speaker_errors),
        daemon=True,
    )
    player_thread.start()

    try:
        async with client.aio.live.connect(model=MODEL_ID, config=config) as session:
            log_event(start_time, "connected")
            with sd.InputStream(
                samplerate=INPUT_SAMPLE_RATE,
                channels=CHANNELS,
                dtype=DTYPE,
                blocksize=BLOCKSIZE,
                device=input_device,
                callback=mic_callback,
            ):
                async with asyncio.TaskGroup() as tg:
                    tg.create_task(mic_sender(session, mic_queue))
                    tg.create_task(live_receiver(session, speaker_queue, start_time))
    finally:
        drain_queue(speaker_queue)
        speaker_queue.put(None)
        player_thread.join(timeout=2.0)

    if speaker_errors:
        raise speaker_errors[0]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse optional microphone and speaker device overrides."""
    parser = argparse.ArgumentParser(description="Live two-way voice chat with Gemini Live API.")
    parser.add_argument(
        "--input-device",
        type=int,
        default=None,
        help="Input device index from probe_devices.py (default: Windows system default).",
    )
    parser.add_argument(
        "--output-device",
        type=int,
        default=None,
        help="Output device index from probe_devices.py (default: Windows system default).",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    try:
        asyncio.run(run_chat(args.input_device, args.output_device))
    except KeyboardInterrupt:
        print("\nExiting live chat.")
    except (RuntimeError, ValueError, genai_errors.APIError, sd.PortAudioError) as exc:
        print(f"\nLive chat error: {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
