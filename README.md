# Jarvis (v0.1)

A local, voice-first conversational assistant for Windows 11 built on Python, `sounddevice`, and the Gemini Live API (`gemini-4-live`, `v1beta`).

## Features
- **Live two-way voice + barge-in:** Streams `16,000 Hz` mono `int16` mic audio upstream and plays `24,000 Hz` mono `int16` audio continuously in `50 ms` (`2,400 B`) slices so interruptions stop playback quickly.
- **Global hotkeys (`pynput`):**
  - `Alt+J`: Wake to `NORMAL` mode (automatic VAD) or hang up cleanly from any active mode.
  - `Alt+B`: Cycle **Brain-Dump Mode** (manual VAD — pauses never cut you off):
    - `SLEEPING` → `BRAINDUMP_LISTENING` (`ActivityStart()`)
    - `BRAINDUMP_LISTENING` → `BRAINDUMP_REPLYING` (flushes tail audio, then `ActivityEnd()`)
    - `BRAINDUMP_REPLYING` → `BRAINDUMP_LISTENING` (drains playback, starts next turn)
- **Idle auto-sleep:** Closes the mic and WebSocket after `--idle-timeout` seconds (default `60`) in `NORMAL` or idle `BRAINDUMP_REPLYING` mode. `BRAINDUMP_LISTENING` never auto-sleeps during pauses.
- **Soft audio cues:** Low-volume `24 kHz` NumPy sine chimes with smooth fade-in/out routed through the active output stream (`wake`, `send`, `sleep`).
- **Inspectable persistent memory:**
  - `memory/conversations.db` (SQLite): stores `sessions` and `turns` across restarts.
  - `memory/profile.md` (Markdown): stores explicit personal facts as dated bullets (`- [YYYY-MM-DD] ...`).
  - `save_profile_fact(fact)` tool: called only when you explicitly ask Jarvis to remember or save a fact/preference.
  - Recent turns and profile facts are injected on wake inside `<user_profile>` and `<recent_history>` passive-data tags.

## Architecture Overview

```text
Thread 4 (pynput GlobalHotKeys) ──call_soon_threadsafe──▶ hotkey_queue ──┐
Thread 2 (PortAudio InputStream) ─call_soon_threadsafe──▶ outbound_queue ┼─▶ Thread 1 (asyncio loop + TurnController)
                                                                         │        │  ▲
Thread 3 (speaker_worker RawOutputStream, 24 kHz) ◀── speaker_queue ◀────┴────────┘  │
   ▲ (speech slices + soft chimes)                                       │           ▼
                                                                  Gemini Live WS   memory/
                                                                  (gemini-4-live)  ├─ conversations.db
                                                                                   └─ profile.md
```

**Modules:**
- `app/voice/probe_devices.py` — Checks MME vs. WASAPI support for `16,000 Hz` mono `int16`.
- `app/voice/loopback.py` — Local 5-second mic capture, RMS meter, WAV save, and playback check.
- `app/voice/live_probe.py` — Single-turn Gemini Live API test (`--prompt` or `--wav`).
- `app/voice/live_chat.py` — Continuous two-way voice chat with barge-in (no hotkeys or memory).
- `app/voice/turn_controller.py` — Pure, hardware-free state machine (modes, 300 ms debounce, idle timeout).
- `app/voice/jarvis_app.py` — Main v0.1 background voice app (hotkeys, Brain-Dump, memory, tool, chimes).
- `app/memory/store.py` — SQLite history and Markdown profile persistence.

## Windows Setup (PowerShell)

1. Create and activate a virtual environment (Python 3.13+):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install pinned dependencies:
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
3. Configure your API key:
   ```powershell
   Copy-Item .env.example .env
   ```
   Edit `.env` and replace `your_api_key_here` with your Gemini API key.

## Usage

**Start Jarvis v0.1:**
```powershell
.\.venv\Scripts\python.exe -m app.voice.jarvis_app
```

**Useful flags:**
- `--debug-memory`: Prints a preview and character count of the injected `system_instruction` memory block on wake.
- `--idle-timeout 30`: Changes inactivity auto-sleep timeout in seconds (default `60`).
- `--input-device <idx> --output-device <idx>`: Overrides Windows default audio devices.
  - *Bluetooth headset tip:* Run `.\.venv\Scripts\python.exe app\voice\probe_devices.py` first. If using a Bluetooth headset degrades playback into Hands-Free mode, pass your laptop's built-in MME mic index for `--input-device` and your Bluetooth headphones' MME output index for `--output-device`.

**Diagnostic & step scripts:**
```powershell
.\.venv\Scripts\python.exe app\voice\probe_devices.py
.\.venv\Scripts\python.exe app\voice\loopback.py
.\.venv\Scripts\python.exe -m app.voice.live_probe --prompt "Say hello briefly."
.\.venv\Scripts\python.exe -m app.voice.live_chat
```

**Run unit tests (offline, no mic/API key required):**
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Privacy & Local Data
- `.env` (API keys) and `/memory/` (`conversations.db`, `profile.md`) are gitignored via [.gitignore](.gitignore) and stay strictly on your local machine.
- Use `.env.example` as the committed template—never commit real keys, recordings (`*.wav`), or personal memory files.
- To inspect or edit remembered facts anytime, open `memory/profile.md` in any text editor.
