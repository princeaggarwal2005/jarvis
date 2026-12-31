"""Jarvis v0.2 voice shell: Pause-Safe Live STT -> JarvisCore (Gemini) -> Streaming Kokoro TTS."""

from __future__ import annotations

import argparse
import queue
import threading
import time
from typing import Literal

from google.genai import errors as genai_errors
from pynput import keyboard
import sounddevice as sd

from app.brain.core import JarvisCore, load_system_prompt
from app.brain.llm import build_llm
from app.brain.types import TurnInput
from app.config import DEFAULT_CONFIG_PATH, EXAMPLE_CONFIG_PATH, load_config
from app.voice.recorder import (
    CHANNELS,
    DTYPE,
    PauseSafeRecorder,
    RecorderController,
    play_cue,
)
from app.voice.stt import LiveTranscriptionSession, build_stt
from app.voice.tts import AudioPlayer, Speaker, build_tts


def _active_config_label() -> str:
    if DEFAULT_CONFIG_PATH.exists():
        return str(DEFAULT_CONFIG_PATH)
    if EXAMPLE_CONFIG_PATH.exists():
        return f"{EXAMPLE_CONFIG_PATH} (copy to {DEFAULT_CONFIG_PATH} to customize)"
    return "built-in defaults"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Jarvis v0.2: cascaded offline STT -> Gemini Core -> offline TTS voice shell."
    )
    parser.add_argument(
        "--input-device",
        type=int,
        default=None,
        help="Input microphone device index (default: Windows system default).",
    )
    parser.add_argument(
        "--output-device",
        type=int,
        default=None,
        help="Output speaker device index (default: Windows system default).",
    )
    parser.add_argument(
        "--text",
        action="store_true",
        help="Run a terminal text REPL against JarvisCore (skips mic/STT/TTS).",
    )
    return parser.parse_args(argv)


def run_text_shell() -> None:
    """Minimal terminal REPL calling the exact same JarvisCore (useful for quick memory/latency checks)."""
    cfg = load_config()
    load_system_prompt(cfg.llm.system_prompt_path)  # Fail loudly at startup if prompt file is missing.
    core = JarvisCore(
        llm=build_llm(cfg.llm),
        memory=cfg.memory,
        system_prompt_path=cfg.llm.system_prompt_path,
    )
    session_id = core.start_session(mode="text_v02")
    print(
        f"Jarvis v0.2 [text] | provider={cfg.llm.provider} model={cfg.llm.model} "
        f"(thinking={cfg.llm.thinking_level or 'default'}, "
        f"timeout={cfg.llm.timeout_seconds:.0f}s) | session={session_id}"
    )
    print(f"Config : {_active_config_label()}")
    print(f"Prompt : {cfg.llm.system_prompt_path} (edit anytime; reloads every turn)")
    print("Type your message and press Enter (Ctrl+C or 'exit' to quit).")

    while True:
        user_text = input("\nYou> ").strip()
        if not user_text:
            continue
        if user_text.lower() in {"exit", "quit"}:
            break

        t0 = time.perf_counter()
        print(f"[LLM] Calling {cfg.llm.model}...", flush=True)
        print("Jarvis> ", end="", flush=True)
        try:
            stream = core.stream_turn(TurnInput(session_id=session_id, text=user_text))
            for delta in stream:
                print(delta, end="", flush=True)
            print()
            saved = stream.commit()
            res = stream.result
            ttft = f"{res.ttft_seconds:.2f}s" if res.ttft_seconds is not None else "n/a"
            print(f"[TIMERS] llm_ttft={ttft} | llm_total={res.llm_seconds:.2f}s | saved={saved}")
        except (TimeoutError, genai_errors.APIError, FileNotFoundError, RuntimeError, ValueError) as exc:
            elapsed = time.perf_counter() - t0
            print(f"\n[ERR] Failed after {elapsed:.2f}s (nothing saved): {exc}")


def run_voice_shell(
    input_device: int | None = None,
    output_device: int | None = None,
) -> None:
    """Full v0.2 voice loop: Alt+B start/stop recording, Alt+X cancel recording or speech."""
    cfg = load_config()
    load_system_prompt(cfg.llm.system_prompt_path)  # Validate prompt file exists before warming models.
    sd.check_input_settings(
        device=input_device,
        samplerate=cfg.stt.sample_rate,
        channels=CHANNELS,
        dtype=DTYPE,
    )
    in_name = sd.query_devices(input_device, "input")["name"]
    out_name = sd.query_devices(output_device, "output")["name"]

    print(f"Warming up STT [{cfg.stt.backend}: {cfg.stt.model}] on CPU...")
    stt = build_stt(cfg.stt)
    stt_load = stt.warmup()
    print(f"STT ready in {stt_load:.2f}s.")

    print(f"Warming up TTS [{cfg.tts.backend}: {cfg.tts.voice}] on CPU...")
    speaker = Speaker(
        backend=build_tts(cfg.tts),
        player=AudioPlayer(output_device=output_device),
    )
    tts_load = speaker.warmup()
    print(f"TTS ready in {tts_load:.2f}s.")

    core = JarvisCore(
        llm=build_llm(cfg.llm),
        memory=cfg.memory,
        system_prompt_path=cfg.llm.system_prompt_path,
    )
    session_id = core.start_session(mode="voice_v02")

    controller = RecorderController()
    recorder = PauseSafeRecorder(
        sample_rate=cfg.stt.sample_rate,
        input_device=input_device,
        output_device=output_device,
    )

    events: queue.Queue[Literal["toggle", "cancel"]] = queue.Queue()
    is_responding = threading.Event()
    reply_cancel = threading.Event()
    barge_in = threading.Event()

    def on_voice_hotkey() -> None:
        if is_responding.is_set():
            if not barge_in.is_set():
                barge_in.set()
                reply_cancel.set()
        else:
            events.put("toggle")

    def on_cancel_hotkey() -> None:
        if is_responding.is_set():
            reply_cancel.set()
        else:
            events.put("cancel")

    hotkeys = keyboard.GlobalHotKeys(
        {
            cfg.hotkeys.voice: on_voice_hotkey,
            cfg.hotkeys.cancel: on_cancel_hotkey,
        }
    )

    print(
        f"\nJarvis v0.2 ready | provider={cfg.llm.provider} model={cfg.llm.model} "
        f"(thinking={cfg.llm.thinking_level or 'default'}, timeout={cfg.llm.timeout_seconds:.0f}s) | "
        f"session={session_id}"
    )
    print(f"Config : {_active_config_label()}")
    print(f"Prompt : {cfg.llm.system_prompt_path} (edit anytime; reloads every turn)")
    print(f"Input  : [{input_device if input_device is not None else 'default'}] {in_name}")
    print(f"Output : [{output_device if output_device is not None else 'default'}] {out_name}")
    print(
        f"Hotkeys: {cfg.hotkeys.voice} (start/stop/barge-in) | "
        f"{cfg.hotkeys.cancel} (cancel rec/speech) | Ctrl+C to quit"
    )

    active_stt: LiveTranscriptionSession | None = None
    hotkeys.start()
    try:
        while True:
            try:
                event = events.get(timeout=0.25)
            except queue.Empty:
                continue

            now = time.monotonic()
            transition = controller.toggle(now) if event == "toggle" else controller.cancel(now)
            if transition.debounced or transition.action == "none":
                continue

            if transition.action == "start":
                stt_session = stt.start_stream(
                    sample_rate=cfg.stt.sample_rate,
                    on_segment=lambda seg: print(f"[STT partial] {seg}", flush=True),
                )
                recorder.on_chunk = stt_session.push_chunk
                try:
                    recorder.start()
                except Exception:
                    recorder.on_chunk = None
                    stt_session.cancel()
                    raise
                active_stt = stt_session
                play_cue(transition.cue, output_device=output_device)
                print("\n[REC] Listening... (pauses never cut you off; press hotkey again to send)")

            elif transition.action == "cancel":
                recorder.cancel()
                recorder.on_chunk = None
                if active_stt is not None:
                    active_stt.cancel()
                    active_stt = None
                play_cue(transition.cue, output_device=output_device)
                print("[REC] Cancelled and discarded audio.")

            elif transition.action == "stop":
                turn_started = time.perf_counter()
                recording = recorder.stop()
                recorder.on_chunk = None
                stt_session = active_stt
                active_stt = None
                play_cue(transition.cue, output_device=output_device)
                if stt_session is None:
                    continue

                stt_result = stt_session.finish()
                user_text = stt_result.text.strip()
                print(
                    f"[TIMER] 1. STT tail flush : {stt_result.flush_latency_seconds:.2f}s "
                    f"(recorded={recording.duration_seconds:.2f}s, segments={len(stt_result.segments)})",
                    flush=True,
                )
                if not user_text:
                    print("[STT] No speech detected.")
                    continue

                print(f"You> {user_text}", flush=True)
                print(
                    f"[TIMER] 2. Calling LLM    : {cfg.llm.provider}/{cfg.llm.model} "
                    f"(thinking={cfg.llm.thinking_level or 'default'}, timeout={cfg.llm.timeout_seconds:.0f}s)...",
                    flush=True,
                )
                print("Jarvis> ", end="", flush=True)

                reply_started = time.perf_counter()
                reply_cancel.clear()
                barge_in.clear()
                is_responding.set()
                try:
                    turn_stream = core.stream_turn(
                        TurnInput(session_id=session_id, text=user_text),
                        cancel_event=reply_cancel,
                        on_chunk=lambda delta: print(delta, end="", flush=True),
                    )
                    speech = speaker.speak_stream(turn_stream, cancel_event=reply_cancel)
                    print()

                    turn_res = turn_stream.result
                    if barge_in.is_set():
                        saved = turn_stream.commit(allow_partial=True)
                        print(f"[JARVIS] Interrupted (barge-in, saved={saved}) — opening mic...")
                        events.put("toggle")
                    elif speech.cancelled or turn_res.cancelled:
                        play_cue("cancel", output_device=output_device)
                        print(
                            f"[JARVIS] Cancelled after {time.perf_counter() - turn_started:.2f}s "
                            "(nothing saved to memory)."
                        )
                    else:
                        saved = turn_stream.commit()
                        ttft = turn_res.ttft_seconds
                        ttfa = speech.ttfa_seconds
                        ttft_str = f"{ttft:.2f}s" if ttft is not None else "n/a"
                        ttfa_str = f"{ttfa:.2f}s" if ttfa is not None else "n/a"
                        tts_synth_str = (
                            f"{max(0.0, ttfa - ttft):.2f}s"
                            if (ttfa is not None and ttft is not None)
                            else "n/a"
                        )
                        print(
                            f"[TIMERS] stt_flush={stt_result.flush_latency_seconds:.2f}s | "
                            f"llm_ttft={ttft_str} | llm_total={turn_res.llm_seconds:.2f}s | "
                            f"tts_first_audio={ttfa_str} (tts_synth_wait={tts_synth_str}) | "
                            f"turn_total={time.perf_counter() - turn_started:.2f}s | saved={saved}"
                        )
                except (
                    TimeoutError,
                    genai_errors.APIError,
                    FileNotFoundError,
                    RuntimeError,
                    ValueError,
                    OSError,
                    sd.PortAudioError,
                ) as exc:
                    print(
                        f"\n[ERR] Turn failed after {time.perf_counter() - reply_started:.2f}s "
                        f"(nothing saved): {exc}"
                    )
                finally:
                    is_responding.clear()
                    reply_cancel.clear()
                    barge_in.clear()
    finally:
        hotkeys.stop()
        recorder.on_chunk = None
        if recorder.is_recording:
            recorder.cancel()
        if active_stt is not None:
            active_stt.cancel()


def main() -> None:
    args = parse_args()
    try:
        if args.text:
            run_text_shell()
        else:
            run_voice_shell(
                input_device=args.input_device,
                output_device=args.output_device,
            )
    except KeyboardInterrupt:
        print("\nExiting Jarvis v0.2.")
    except (FileNotFoundError, NotImplementedError, RuntimeError, ValueError, sd.PortAudioError) as exc:
        print(f"\nJarvis error: {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
