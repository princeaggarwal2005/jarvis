"""Step 2 probe: connect to Gemini Live API, log streaming events, save 24 kHz WAV reply, and play back."""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path
import time

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
import sounddevice as sd

from app.voice.loopback import play_wav, read_wav_int16, write_wav

MODEL_ID = "gemini-4-live"
API_VERSION = "v1beta"
INPUT_SAMPLE_RATE = 16_000
OUTPUT_SAMPLE_RATE = 24_000
CHUNK_BYTES = 1024  # 512 mono int16 frames * 2 bytes = 32 ms
CHUNK_INTERVAL_SECONDS = 512 / INPUT_SAMPLE_RATE
DEFAULT_PROMPT = "Say hello in one short sentence and confirm you can hear me."
DEFAULT_REPLY_WAV = Path("gemini_reply.wav")


def load_api_key(dotenv_path: Path | None = None) -> str:
    """Load GEMINI_API_KEY from .env or environment; fail loudly if missing."""
    load_dotenv(dotenv_path=dotenv_path)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "Missing GEMINI_API_KEY. Set GEMINI_API_KEY in .env or environment variables."
        )
    return api_key


def load_pcm_chunks(wav_path: Path, chunk_bytes: int = CHUNK_BYTES) -> list[bytes]:
    """Read a 16 kHz mono int16 WAV file and split raw PCM bytes into fixed-size chunks."""
    if chunk_bytes <= 0:
        raise ValueError("chunk_bytes must be positive")
    audio, sample_rate = read_wav_int16(wav_path)
    if sample_rate != INPUT_SAMPLE_RATE:
        raise ValueError(f"Expected {INPUT_SAMPLE_RATE} Hz WAV, got {sample_rate} Hz")
    if audio.ndim != 1:
        raise ValueError(f"Expected mono (1 channel) WAV, got {audio.shape[1]} channels")
    raw_pcm = audio.tobytes()
    if not raw_pcm:
        raise ValueError(f"WAV file has no audio frames: {wav_path}")
    return [raw_pcm[i : i + chunk_bytes] for i in range(0, len(raw_pcm), chunk_bytes)]


def log_event(start_time: float, message: str) -> None:
    """Print an event line prefixed with elapsed seconds since session start."""
    elapsed = time.monotonic() - start_time
    print(f"[t+{elapsed:5.2f}s] {message}")


def _log_transcription(start_time: float, label: str, transcription: types.Transcription | None) -> None:
    if transcription and transcription.text:
        suffix = " (finished)" if transcription.finished else ""
        log_event(start_time, f"{label}: {transcription.text!r}{suffix}")


async def send_turn(
    session: genai.live.AsyncSession,
    prompt: str | None,
    wav_path: Path | None,
    start_time: float,
) -> None:
    """Send either a single text turn or a paced 16 kHz PCM WAV stream."""
    if wav_path is not None:
        chunks = load_pcm_chunks(wav_path)
        log_event(start_time, f"streaming {len(chunks)} chunks from {wav_path} ({INPUT_SAMPLE_RATE} Hz mono)...")
        for chunk in chunks:
            await session.send_realtime_input(
                audio=types.Blob(data=chunk, mime_type=f"audio/pcm;rate={INPUT_SAMPLE_RATE}")
            )
            await asyncio.sleep(CHUNK_INTERVAL_SECONDS)
        await session.send_realtime_input(audio_stream_end=True)
        log_event(start_time, "sent audio_stream_end=True")
        return

    text = prompt or DEFAULT_PROMPT
    log_event(start_time, f"sending text prompt: {text!r}")
    await session.send_client_content(
        turns={"role": "user", "parts": [{"text": text}]},
        turn_complete=True,
    )


async def receive_turn(session: genai.live.AsyncSession, start_time: float) -> bytes:
    """Listen to server events for one response turn and return 24 kHz PCM bytes."""
    audio_parts: list[bytes] = []
    async for message in session.receive():
        if message.setup_complete is not None:
            log_event(start_time, "setup_complete")

        sc = message.server_content
        if not sc:
            continue

        _log_transcription(start_time, "input_transcription", sc.input_transcription)
        _log_transcription(start_time, "output_transcription", sc.output_transcription)

        if sc.model_turn and sc.model_turn.parts:
            for part in sc.model_turn.parts:
                if part.inline_data and part.inline_data.data:
                    chunk = part.inline_data.data
                    audio_parts.append(chunk)
                    log_event(start_time, f"audio_chunk: {len(chunk)} B")
                elif part.text:
                    log_event(start_time, f"text: {part.text!r}")

        if sc.interrupted:
            log_event(start_time, "interrupted=True")
        if sc.turn_complete:
            log_event(start_time, "turn_complete=True")
        elif sc.interaction_status == types.InteractionStatus.IDLE:
            log_event(start_time, "interaction_status=IDLE")

    return b"".join(audio_parts)


async def run_probe(prompt: str | None, wav_path: Path | None) -> bytes:
    """Connect to Gemini Live API over v1beta WebSocket, run one turn, and return 24 kHz audio."""
    api_key = load_api_key()
    client = genai.Client(api_key=api_key, http_options={"api_version": API_VERSION})
    config = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
    )

    start_time = time.monotonic()
    log_event(start_time, f"connecting to {MODEL_ID} ({API_VERSION})...")
    async with client.aio.live.connect(model=MODEL_ID, config=config) as session:
        log_event(start_time, "connected")
        async with asyncio.TaskGroup() as tg:
            tg.create_task(send_turn(session, prompt, wav_path, start_time))
            recv_task = tg.create_task(receive_turn(session, start_time))
        return recv_task.result()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for text prompt vs WAV streaming and playback device."""
    parser = argparse.ArgumentParser(description="Test one Gemini Live API turn over WebSocket.")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--prompt", type=str, default=None, help="Text prompt to send.")
    mode_group.add_argument("--wav", type=Path, default=None, help="16 kHz mono int16 WAV file to stream.")
    parser.add_argument(
        "--output-device",
        type=int,
        default=None,
        help="Output device index for playback (default: Windows system default).",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    try:
        reply_pcm = asyncio.run(run_probe(args.prompt, args.wav))
        if not reply_pcm:
            raise RuntimeError("Gemini Live API returned 0 audio bytes for this turn.")
        write_wav(DEFAULT_REPLY_WAV, reply_pcm, sample_rate=OUTPUT_SAMPLE_RATE, channels=1)
        duration = len(reply_pcm) / (OUTPUT_SAMPLE_RATE * 2)
        print(f"\nSaved {len(reply_pcm)} PCM bytes (~{duration:.2f}s at {OUTPUT_SAMPLE_RATE} Hz) to {DEFAULT_REPLY_WAV}.")
        print("Playing reply...")
        play_wav(DEFAULT_REPLY_WAV, args.output_device)
        print("Playback complete.")
    except (RuntimeError, ValueError, FileNotFoundError, genai_errors.APIError, sd.PortAudioError) as exc:
        print(f"\nLive probe error: {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
