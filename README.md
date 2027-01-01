# Jarvis

> **Status: Active Development (`v0.2`)** — Building a local-first, ambient personal AI engineering copilot from first principles in Python.

Jarvis runs on a **cascaded voice pipeline** with strict Core/Shell separation (`~1.0–1.4 s` end-to-end voice latency, `0 MB` GPU VRAM):

`Pause-Safe Live STT (Silero VAD + Parakeet CPU) → Jarvis Core (Universal OpenAI-Compatible LLM + SQLite/Markdown Memory) → Pipelined Offline TTS (Piper CPU)`

*(The original Gemini Live WebSocket baseline is preserved under git tag [`v0.1`](../../releases/tag/v0.1).)*

---

## What Works Today (`v0.2`)
- **Pause-safe live offline STT (`0 MB` VRAM):** Streams `16 kHz` / `32 ms` audio through Silero VAD + int8 Parakeet TDT 0.6B on CPU (`0.00–0.52 s` stop-to-transcript flush even on 72-second recordings).
- **Zero-dependency universal LLM layer:** Single `OpenAICompatibleLlmAdapter` (`urllib.request`) supporting Groq, OpenAI, Gemini's OpenAI endpoint, OpenRouter, Ollama, and LM Studio via `config.toml`.
- **Interruptible offline CPU TTS (`0 MB` VRAM):** Pipelined Piper VITS ONNX (`threads=4`, `0.25–0.59 s` synth wait, `≤ 50 ms` cancel/barge-in slices), supporting British Jarvis voices (`en_GB-alan-medium`) and live-reloaded `prompts/system.md`.
- **Hotkeys & local memory:** `Alt+B` (record / send / barge-in), `Alt+X` (cancel saving nothing), SQLite turn history, inspectable `memory/profile.md`, and dynamic local date/time injection.
- **Verified architecture:** `40/40` offline unit tests (`< 1 s`) including AST tests enforcing zero UI/audio imports in `app/brain/`.

---

## Grand Vision (In Progress)
Where Jarvis is headed next — see [plan.md](plan.md) for the full step-by-step engineering roadmap:

- **Native Tools & MCP:** Live web search, GitHub-aware URL/repo reader, clipboard reader, scoped local file inspection, and `stdio` MCP plugins (starting with local codebase Q&A).
- **Smart Inspectable Memory:** Named topic sessions (switchable by click or voice), SQLite `FTS5` past-chat search, and zero-latency background profile updates.
- **"Eyes" & Context Staging Tray:** Drag-crop any region on screen (`Alt+S`), stage clipboard snippets or files as chips, and ship them together with a pause-safe voice prompt.
- **Ambient Liquid Glass Desktop UI:** A whisper-thin translucent frosted-glass sidebar docked on the right edge of the screen (hover/hotkey to expand, live chat + session switcher + voice/text input).
- **Fluid Dual-Mode Voice & Multi-Device Ecosystem:** Pair pause-safe Brain-Dump mode with a Smart Turn v3 Conversation Mode, expand cleanly to **Ubuntu Linux**, and connect **Android / Tablet** thin clients to one shared local Jarvis Core & memory.

---

## Quick Start (Windows / Python 3.13+)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env                 # Add GROQ_API_KEY (or provider key)
Copy-Item config.example.toml config.toml   # Optional local settings override
```

Run voice mode, text REPL, or offline unit tests:
```powershell
.\.venv\Scripts\python.exe -m app.main                              # Voice shell (Alt+B / Alt+X)
.\.venv\Scripts\python.exe -m app.main --text                       # Terminal text REPL
.\.venv\Scripts\python.exe -m unittest discover -s tests -v         # Offline test suite
```

---

## Project Docs
- [plan.md](plan.md) — Active roadmap, architecture decisions, and upcoming phases.
- [ENGINEERING_JOURNAL.md](ENGINEERING_JOURNAL.md) — Real locally measured latency benchmarks and engineering impact log.
- [AGENTS.md](AGENTS.md) — Engineering principles and first-principles development workflow.
