# Jarvis (v0.2)

A local-first, low-latency voice assistant for Windows 11 built on a **cascaded voice pipeline** with strict Core/Shell separation:

`Pause-Safe Live STT (Parakeet + Silero VAD) → Jarvis Core (Swappable LLM + SQLite/Markdown Memory) → Pipelined Offline TTS (Piper)`

*(The original Gemini Live WebSocket baseline is preserved in git history under tag [`v0.1`](../../releases/tag/v0.1).)*

## Features
- **Pause-safe live incremental STT (`0 MB` GPU VRAM):** Streams `16 kHz` mono `int16` audio in `32 ms` blocks through Silero VAD + int8 `nemo-parakeet-tdt-0.6b-v2` on CPU. Completed clauses transcribe in the background while you pause to think—pressing `Alt+B` flushes only the final tail (`0.00–0.52 s` even on 72-second recordings).
- **Universal streaming LLM layer (`~1.0 s` end-to-end on Groq):** Supports **Groq**, **Gemini**, **OpenAI**, and any **OpenAI-compatible** endpoint (OpenRouter, Cerebras, DeepSeek, local Ollama/LM Studio) purely via `config.toml`, with hard HTTP timeouts and zero hidden retries.
- **Ultra-fast interruptible offline TTS (`0 MB` GPU VRAM):** Pipelined `piper-tts` (`en_US-lessac-medium`, pinned `4` CPU threads) starts speaking Sentence 1 while Sentence 2 is still generating/synthesizing (`0.25–0.59 s` synth wait), with `≤ 50 ms` mid-sentence abort slices.
- **Global hotkeys (`pynput`):**
  - `Alt+B`: Start recording, finish recording & send, or **barge in** while Jarvis is speaking (aborts playback within `≤ 50 ms`, saves spoken context, and opens the mic immediately).
  - `Alt+X`: Cancel recording or abort mid-reply speech (**saves nothing** to SQLite).
- **Editable prompts & inspectable memory:**
  - `prompts/system.md`: Plain Markdown system prompt—edit anytime and it reloads live on your very next turn.
  - `memory/conversations.db`: SQLite conversation history (last `20` turns passed as native `user`/`assistant` messages).
  - `memory/profile.md`: Human-editable durable personal facts injected as passive reference data.
- **Engineering journal:** Real locally measured benchmarks and architectural trade-offs live in [ENGINEERING_JOURNAL.md](ENGINEERING_JOURNAL.md).

## Architecture

```text
[ Shell: app/main.py ]
  ├─ PauseSafeRecorder (32 ms PCM, on-demand mic)
  ├─ ParakeetStt + Silero VAD (live background worker, CPU)
  ├─ Speaker + AudioPlayer (Piper ONNX, 50 ms abortable slices, CPU)
  └─ GlobalHotKeys (Alt+B toggle/barge-in, Alt+X cancel)
           │ TurnInput                      ▲ TurnStream (Iterator[str])
           ▼                                │
[ Core: app/brain/ ]  (ZERO UI/audio imports — enforced by AST test)
  ├─ core.py  (JarvisCore + TurnStream + live prompts/system.md reload)
  ├─ llm.py   (OpenAICompatibleLlmAdapter — zero SDK deps)
  └─ types.py (ChatMessage, ContextItem, TurnInput, TurnResult)
           │
           ▼
[ Memory: app/memory/store.py ]
  ├─ memory/conversations.db (SQLite)
  └─ memory/profile.md       (Markdown)
```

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
3. Configure API key(s) in `.env` (gitignored):
   ```powershell
   Copy-Item .env.example .env
   ```
   Set `GROQ_API_KEY` (default fast provider) and/or `GEMINI_API_KEY`.
4. *(Optional)* Customize settings locally in `config.toml` (gitignored):
   ```powershell
   Copy-Item config.example.toml config.toml
   ```
   Edit `prompts/system.md` anytime to tune Jarvis's voice persona (reloads live on every turn).

## Usage

**Start Jarvis v0.2 (voice shell):**
```powershell
.\.venv\Scripts\python.exe -m app.main
```

**Terminal text REPL (same Core, no mic/TTS):**
```powershell
.\.venv\Scripts\python.exe -m app.main --text
```

**Standalone module checks:**
```powershell
.\.venv\Scripts\python.exe -m app.voice.recorder
.\.venv\Scripts\python.exe -m app.voice.stt
.\.venv\Scripts\python.exe -m app.voice.tts
```

**Run offline unit tests (no mic, speakers, or API key required):**
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Privacy & Local Data
- `.env`, `config.toml`, `plan.md`, `*.wav`, `*.db`, and `/memory/` are gitignored via [.gitignore](.gitignore).
- The microphone is opened **only while recording** (`Alt+B`) and released immediately on stop or cancel.
