"""Step 3B: background voice assistant with global hotkeys, Brain-Dump mode, and idle auto-sleep."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass, field
import queue
import threading
import time
from typing import Literal
import winsound

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
import numpy as np
from pynput import keyboard
import sounddevice as sd

from app.voice.live_chat import (
    MIC_QUEUE_MAXSIZE,
    SYSTEM_INSTRUCTION,
    drain_queue,
    slice_pcm_chunks,
    speaker_worker,
)
from app.voice.live_probe import (
    API_VERSION,
    INPUT_SAMPLE_RATE,
    MODEL_ID,
    OUTPUT_SAMPLE_RATE,
    load_api_key,
    log_event,
)
from app.voice.loopback import BLOCKSIZE, CHANNELS, DTYPE
from app.voice.turn_controller import (
    DEFAULT_IDLE_TIMEOUT_SECONDS,
    CueKind,
    Hotkey,
    Mode,
    Transition,
    TurnController,
)

NORMAL_HOTKEY = "<alt>+j"
BRAINDUMP_HOTKEY = "<alt>+b"

CUE_TONES: dict[CueKind, tuple[int, int]] = {
    "wake": (880, 70),
    "send": (660, 70),
    "sleep": (440, 80),
}

ControlSignal = Literal["START_ACTIVITY", "END_ACTIVITY"]
OutboundItem = bytes | ControlSignal
START_ACTIVITY: ControlSignal = "START_ACTIVITY"
END_ACTIVITY: ControlSignal = "END_ACTIVITY"


@dataclass
class ActiveSessionState:
    """Mutable state scoped to a single awake WebSocket + microphone session."""

    outbound_queue: asyncio.Queue[OutboundItem] = field(default_factory=asyncio.Queue)
    mic_enabled: bool = False
    pending_controls: int = 0
    task: asyncio.Task[None] | None = None


def play_cue(cue: CueKind | None) -> None:
    """Play a short non-blocking Windows beep cue in a daemon thread."""
    if cue is None:
        return
    freq_hz, duration_ms = CUE_TONES[cue]

    def _beep() -> None:
        try:
            winsound.Beep(freq_hz, duration_ms)
        except RuntimeError:
            pass  # Windows beep driver unavailable or busy.

    threading.Thread(target=_beep, daemon=True).start()


def build_live_config(manual_vad: bool) -> types.LiveConnectConfig:
    """Create Gemini Live configuration for automatic VAD (normal) or manual VAD (brain-dump)."""
    realtime_config = (
        types.RealtimeInputConfig(
            automatic_activity_detection=types.AutomaticActivityDetection(disabled=True)
        )
        if manual_vad
        else None
    )
    return types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=SYSTEM_INSTRUCTION,
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        realtime_input_config=realtime_config,
    )


def enqueue_outbound_audio(
    state: ActiveSessionState,
    pcm_bytes: bytes,
    max_audio: int = MIC_QUEUE_MAXSIZE,
) -> bool:
    """Queue a mic PCM chunk on the event loop, dropping the oldest audio chunk if backed up."""
    if not state.mic_enabled:
        return False
    dropped = False
    if state.pending_controls == 0 and state.outbound_queue.qsize() >= max_audio:
        try:
            state.outbound_queue.get_nowait()
            dropped = True
        except asyncio.QueueEmpty:
            pass
    state.outbound_queue.put_nowait(pcm_bytes)
    return dropped


def enqueue_control_signal(state: ActiveSessionState, signal: ControlSignal) -> None:
    """Queue an ActivityStart or ActivityEnd signal in strict FIFO order with audio chunks."""
    state.pending_controls += 1
    state.outbound_queue.put_nowait(signal)


async def outbound_sender(
    session: genai.live.AsyncSession,
    state: ActiveSessionState,
) -> None:
    """Forward queued PCM chunks and Brain-Dump activity signals in strict FIFO order."""
    while True:
        item = await state.outbound_queue.get()
        if item == START_ACTIVITY:
            state.pending_controls = max(0, state.pending_controls - 1)
            await session.send_realtime_input(activity_start=types.ActivityStart())
        elif item == END_ACTIVITY:
            state.pending_controls = max(0, state.pending_controls - 1)
            await session.send_realtime_input(activity_end=types.ActivityEnd())
        else:
            await session.send_realtime_input(
                audio=types.Blob(data=item, mime_type=f"audio/pcm;rate={INPUT_SAMPLE_RATE}")
            )


async def session_receiver(
    session: genai.live.AsyncSession,
    speaker_queue: queue.Queue[bytes | None],
    controller: TurnController,
    start_time: float,
) -> None:
    """Receive multi-turn Gemini Live events, route audio slices, and update idle tracking."""
    while True:
        got_message = False
        async for message in session.receive():
            got_message = True
            now = time.monotonic()
            if message.setup_complete is not None:
                log_event(start_time, f"setup_complete [{controller.mode.value}]")

            sc = message.server_content
            if not sc:
                continue

            for label, tr in (
                ("input_transcription", sc.input_transcription),
                ("output_transcription", sc.output_transcription),
            ):
                if tr and tr.text:
                    controller.record_activity(now)
                    suffix = " (finished)" if tr.finished else ""
                    log_event(start_time, f"{label}: {tr.text!r}{suffix}")

            if sc.interrupted:
                cleared = drain_queue(speaker_queue)
                controller.mark_reply_active(False, now)
                log_event(start_time, f"[BARGE-IN] cleared {cleared} queued audio slices")

            if sc.model_turn and sc.model_turn.parts:
                controller.mark_reply_active(True, now)
                for part in sc.model_turn.parts:
                    if part.inline_data and part.inline_data.data:
                        for pcm_slice in slice_pcm_chunks(part.inline_data.data):
                            speaker_queue.put(pcm_slice)
                    elif part.text:
                        log_event(start_time, f"text: {part.text!r}")

            if sc.turn_complete:
                controller.mark_reply_active(False, now)
                log_event(start_time, "turn_complete=True")
            elif sc.interaction_status == types.InteractionStatus.IDLE:
                controller.mark_reply_active(False, now)
                log_event(start_time, "interaction_status=IDLE")

        if not got_message:
            log_event(start_time, "session closed by server")
            break


async def run_active_session(
    client: genai.Client,
    config: types.LiveConnectConfig,
    input_device: int | None,
    speaker_queue: queue.Queue[bytes | None],
    controller: TurnController,
    state: ActiveSessionState,
    start_time: float,
    send_initial_activity_start: bool,
) -> None:
    """Own one live WebSocket connection and microphone InputStream until cancelled or closed."""
    loop = asyncio.get_running_loop()
    dropped_chunks = 0

    def enqueue_on_loop(pcm_bytes: bytes) -> None:
        nonlocal dropped_chunks
        if enqueue_outbound_audio(state, pcm_bytes):
            dropped_chunks += 1
            if dropped_chunks == 1 or dropped_chunks % 25 == 0:
                log_event(start_time, f"[mic_queue full] dropped oldest chunk (total={dropped_chunks})")

    def mic_callback(
        indata: np.ndarray,
        frames: int,
        time_info: object,
        status: sd.CallbackFlags,
    ) -> None:
        if not state.mic_enabled:
            return
        pcm_bytes = indata.tobytes()
        if not loop.is_closed():
            try:
                loop.call_soon_threadsafe(enqueue_on_loop, pcm_bytes)
                if status:
                    loop.call_soon_threadsafe(log_event, start_time, f"[mic status] {status}")
            except RuntimeError:
                pass  # Event loop closed during shutdown.

    log_event(start_time, f"connecting to {MODEL_ID} ({API_VERSION})...")
    async with client.aio.live.connect(model=MODEL_ID, config=config) as session:
        log_event(start_time, "connected")
        if send_initial_activity_start:
            # Send ActivityStart before opening/forwarding mic chunks so the first word isn't dropped.
            await session.send_realtime_input(activity_start=types.ActivityStart())
            log_event(start_time, "sent ActivityStart()")

        # Start mic capture only after ActivityStart() has been sent; do not override if user muted mid-connect.
        with sd.InputStream(
            samplerate=INPUT_SAMPLE_RATE,
            channels=CHANNELS,
            dtype=DTYPE,
            blocksize=BLOCKSIZE,
            device=input_device,
            callback=mic_callback,
        ):
            async with asyncio.TaskGroup() as tg:
                tg.create_task(outbound_sender(session, state))
                tg.create_task(session_receiver(session, speaker_queue, controller, start_time))


def _dispatch_hotkey(
    loop: asyncio.AbstractEventLoop,
    hotkey_queue: asyncio.Queue[Hotkey],
    hotkey: Hotkey,
) -> None:
    if not loop.is_closed():
        try:
            loop.call_soon_threadsafe(hotkey_queue.put_nowait, hotkey)
        except RuntimeError:
            pass  # Event loop closed during shutdown.


async def run_app(
    input_device: int | None,
    output_device: int | None,
    idle_timeout: float,
) -> None:
    """Run the background hotkey daemon, active voice sessions, and idle watchdog."""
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
    controller = TurnController(idle_timeout=idle_timeout)
    loop = asyncio.get_running_loop()
    hotkey_queue: asyncio.Queue[Hotkey] = asyncio.Queue()
    speaker_queue: queue.Queue[bytes | None] = queue.Queue()
    speaker_errors: list[BaseException] = []
    start_time = time.monotonic()
    active_state: ActiveSessionState | None = None

    print(f"Input : [{input_device if input_device is not None else 'default'}] {in_name}")
    print(f"Output: [{output_device if output_device is not None else 'default'}] {out_name}")
    print(
        f"Hotkeys: {NORMAL_HOTKEY} (Normal toggle / Hang up) | "
        f"{BRAINDUMP_HOTKEY} (Brain-Dump cycle) | idle={idle_timeout:.0f}s | Ctrl+C to quit"
    )
    log_event(start_time, f"state={controller.mode.value} (waiting for hotkey)")

    player_thread = threading.Thread(
        target=speaker_worker,
        args=(speaker_queue, output_device, speaker_errors),
        daemon=True,
    )
    player_thread.start()

    hotkeys = keyboard.GlobalHotKeys(
        {
            NORMAL_HOTKEY: lambda: _dispatch_hotkey(loop, hotkey_queue, "alt+j"),
            BRAINDUMP_HOTKEY: lambda: _dispatch_hotkey(loop, hotkey_queue, "alt+b"),
        }
    )
    hotkeys.start()

    async def stop_active_session() -> None:
        nonlocal active_state
        if active_state is None:
            return
        active_state.mic_enabled = False
        task = active_state.task
        active_state = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    def on_session_done(done_task: asyncio.Task[None]) -> None:
        nonlocal active_state
        if done_task.cancelled():
            return
        exc = done_task.exception()
        active_state = None
        if controller.mode != Mode.SLEEPING:
            controller.mode = Mode.SLEEPING
            controller.reply_in_progress = False
            drain_queue(speaker_queue)
            play_cue("sleep")
            if exc is not None:
                log_event(start_time, f"session error: {exc} -> {Mode.SLEEPING.value}")
            else:
                log_event(start_time, f"session ended -> {Mode.SLEEPING.value}")

    async def apply_transition(tr: Transition) -> None:
        nonlocal active_state
        if tr.debounced:
            return
        if tr.prev_mode == tr.next_mode:
            log_event(start_time, tr.reason)
            return

        log_event(start_time, f"{tr.prev_mode.value} -> {tr.next_mode.value} ({tr.reason})")
        if tr.drain_speaker:
            cleared = drain_queue(speaker_queue)
            if cleared:
                log_event(start_time, f"drained {cleared} queued audio slices")

        if tr.close_session:
            await stop_active_session()
            play_cue(tr.cue)
            return

        if tr.open_session:
            await stop_active_session()
            state = ActiveSessionState(mic_enabled=tr.mic_active)
            config = build_live_config(manual_vad=tr.manual_vad)
            state.task = asyncio.create_task(
                run_active_session(
                    client=client,
                    config=config,
                    input_device=input_device,
                    speaker_queue=speaker_queue,
                    controller=controller,
                    state=state,
                    start_time=start_time,
                    send_initial_activity_start=tr.send_activity_start,
                )
            )
            state.task.add_done_callback(on_session_done)
            active_state = state
            play_cue(tr.cue)
            return

        if active_state is not None:
            if tr.send_activity_end:
                # Stop new mic chunks first, then enqueue END_ACTIVITY behind remaining buffered chunks.
                active_state.mic_enabled = False
                enqueue_control_signal(active_state, END_ACTIVITY)
                log_event(start_time, "flushing tail mic chunks -> ActivityEnd()")
            elif tr.send_activity_start:
                enqueue_control_signal(active_state, START_ACTIVITY)
                active_state.mic_enabled = True
                log_event(start_time, "queued ActivityStart() -> mic active")
        play_cue(tr.cue)

    try:
        while True:
            if speaker_errors:
                raise speaker_errors[0]
            try:
                hotkey = await asyncio.wait_for(hotkey_queue.get(), timeout=1.0)
                await apply_transition(controller.handle_hotkey(hotkey, time.monotonic()))
            except asyncio.TimeoutError:
                timeout_tr = controller.check_idle_timeout(time.monotonic())
                if timeout_tr is not None:
                    await apply_transition(timeout_tr)
    finally:
        hotkeys.stop()
        await stop_active_session()
        drain_queue(speaker_queue)
        speaker_queue.put(None)
        player_thread.join(timeout=2.0)

    if speaker_errors:
        raise speaker_errors[0]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for audio devices and idle auto-sleep timeout."""
    parser = argparse.ArgumentParser(
        description="Background Jarvis voice app with global hotkeys, Brain-Dump mode, and auto-sleep."
    )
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
    parser.add_argument(
        "--idle-timeout",
        type=float,
        default=DEFAULT_IDLE_TIMEOUT_SECONDS,
        help=f"Seconds of inactivity before auto-sleeping (default: {DEFAULT_IDLE_TIMEOUT_SECONDS:.0f}).",
    )
    args = parser.parse_args(argv)
    if args.idle_timeout <= 0:
        parser.error("--idle-timeout must be positive")
    return args


def main() -> None:
    args = parse_args()
    try:
        asyncio.run(run_app(args.input_device, args.output_device, args.idle_timeout))
    except KeyboardInterrupt:
        print("\nExiting Jarvis.")
    except (RuntimeError, ValueError, genai_errors.APIError, sd.PortAudioError) as exc:
        print(f"\nJarvis error: {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
