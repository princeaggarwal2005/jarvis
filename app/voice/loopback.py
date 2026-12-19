"""Step 1 audio loopback: capture mic chunks via callback, log RMS, save WAV, play back."""

from __future__ import annotations

import argparse
from pathlib import Path
import queue
import wave

import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16_000
CHANNELS = 1
DTYPE = "int16"
SAMPLE_WIDTH_BYTES = 2
BLOCKSIZE = 512  # 512 / 16000 = 32 ms -> 1024 bytes per mono int16 chunk
DURATION_SECONDS = 5.0
TOTAL_CHUNKS = int((SAMPLE_RATE * DURATION_SECONDS + BLOCKSIZE - 1) // BLOCKSIZE)  # 157 chunks (~5.024 s)
DEFAULT_WAV_PATH = Path("loopback_test.wav")
BAR_FULL_SCALE_RMS = 2500.0


def compute_rms(samples: np.ndarray) -> float:
    """Compute Root Mean Square loudness of int16 samples without 16-bit overflow."""
    if samples.size == 0:
        return 0.0
    float_samples = samples.astype(np.float64)
    return float(np.sqrt(np.mean(float_samples * float_samples)))


def is_clipping(samples: np.ndarray) -> bool:
    """Return True if any int16 sample hits full-scale bounds (-32768 or +32767)."""
    if samples.size == 0:
        return False
    return int(np.max(np.abs(samples.astype(np.int32)))) >= 32_767


def format_rms_bar(rms: float, width: int = 10, full_scale: float = BAR_FULL_SCALE_RMS) -> str:
    """Render a fixed-width ASCII loudness meter scaled from 0 to full_scale RMS."""
    if width <= 0 or full_scale <= 0:
        return ""
    ratio = min(max(rms / full_scale, 0.0), 1.0)
    filled = round(ratio * width)
    return "█" * filled + "░" * (width - filled)


def write_wav(
    path: Path,
    pcm_bytes: bytes,
    sample_rate: int = SAMPLE_RATE,
    channels: int = CHANNELS,
) -> None:
    """Write raw int16 PCM bytes into a standard WAV file."""
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(SAMPLE_WIDTH_BYTES)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)


def read_wav_int16(path: Path) -> tuple[np.ndarray, int]:
    """Read a 16-bit PCM WAV file back as an int16 NumPy array and sample rate."""
    with wave.open(str(path), "rb") as wf:
        if wf.getsampwidth() != SAMPLE_WIDTH_BYTES:
            raise ValueError(f"Expected 16-bit WAV, got {wf.getsampwidth() * 8}-bit")
        sample_rate = wf.getframerate()
        channels = wf.getnchannels()
        frames = wf.readframes(wf.getnframes())
    audio = np.frombuffer(frames, dtype=np.int16)
    if channels > 1:
        audio = audio.reshape(-1, channels)
    return audio, sample_rate


def record_chunks(
    input_device: int | None,
    total_chunks: int = TOTAL_CHUNKS,
) -> bytes:
    """Capture mono int16 PCM chunks via a PortAudio callback and print live chunk metrics."""
    chunk_queue: queue.Queue[tuple[np.ndarray, str]] = queue.Queue()

    def audio_callback(
        indata: np.ndarray,
        frames: int,
        time_info: object,
        status: sd.CallbackFlags,
    ) -> None:
        # Runs on PortAudio's real-time thread: copy buffer immediately and never print or block.
        chunk_queue.put((indata.copy(), str(status) if status else ""))

    pcm_parts: list[bytes] = []
    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype=DTYPE,
        blocksize=BLOCKSIZE,
        device=input_device,
        callback=audio_callback,
    ):
        for idx in range(1, total_chunks + 1):
            try:
                chunk, status_text = chunk_queue.get(timeout=2.0)
            except queue.Empty as exc:
                raise RuntimeError("Timed out waiting for microphone audio chunks.") from exc

            backlog = chunk_queue.qsize()
            pcm = chunk.tobytes()
            pcm_parts.append(pcm)

            rms = compute_rms(chunk)
            bar = format_rms_bar(rms)
            clip_tag = " CLIP!" if is_clipping(chunk) else ""
            status_tag = f" [{status_text}]" if status_text else ""
            print(
                f"chunk {idx:03d}/{total_chunks} | q={backlog} | {len(pcm)} B | "
                f"rms={round(rms):>5} | {bar}{clip_tag}{status_tag}"
            )

    return b"".join(pcm_parts)


def play_wav(path: Path, output_device: int | None) -> None:
    """Play back a saved 16-bit WAV file on the selected output device."""
    audio, sample_rate = read_wav_int16(path)
    sd.play(audio, samplerate=sample_rate, device=output_device)
    sd.wait()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse optional audio device overrides."""
    parser = argparse.ArgumentParser(description="Capture 5s mic audio, log RMS, save WAV, and play back.")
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
        in_name = sd.query_devices(args.input_device, "input")["name"]
        out_name = sd.query_devices(args.output_device, "output")["name"]
        print(f"Input : [{args.input_device if args.input_device is not None else 'default'}] {in_name}")
        print(f"Output: [{args.output_device if args.output_device is not None else 'default'}] {out_name}")
        print(f"Recording {TOTAL_CHUNKS} chunks (~{TOTAL_CHUNKS * BLOCKSIZE / SAMPLE_RATE:.2f}s) at {SAMPLE_RATE} Hz mono int16...\n")

        pcm_bytes = record_chunks(args.input_device)
        write_wav(DEFAULT_WAV_PATH, pcm_bytes)
        print(f"\nSaved {len(pcm_bytes)} PCM bytes to {DEFAULT_WAV_PATH}. Playing back...")

        play_wav(DEFAULT_WAV_PATH, args.output_device)
        print("Playback complete.")
    except (sd.PortAudioError, ValueError, RuntimeError) as exc:
        print(f"\nAudio error: {exc}")
        print("Hint: Run `.\\.venv\\Scripts\\python.exe app\\voice\\probe_devices.py` to check valid device indices.")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
