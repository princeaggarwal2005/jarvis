# PLAN.md — Jarvis Engineering Roadmap & Architecture Vision

> **Living Roadmap:** Every major step is discussed, researched from first principles, and approved before implementation (see [AGENTS.md](AGENTS.md)). Real locally measured benchmarks are tracked in [ENGINEERING_JOURNAL.md](ENGINEERING_JOURNAL.md).

---

## 1. Goal, Positioning & Core Architecture Principles

- **Product Positioning:** An **ambient personal engineering copilot** — ultra-fast local voice (`~1 s`), instant multi-modal context staging (cropped screen regions, clipboard snippets, files), real native tools + MCP, and inspectable cross-device memory. Distinct from fragile GUI mouse-clickers and dictation-only utilities.
- **Cascaded Pipeline (`v0.2`):**
  `Pause-Safe Live STT (Silero VAD + Parakeet CPU) → Jarvis Core (Universal OpenAI-Compatible LLM + Tools + SQLite/Markdown Memory) → Pipelined Offline TTS (Piper CPU)`
- **3-Layer OS- & Device-Agnostic Separation:**
  ```text
  [ Shell / Surface ]        ──►  [ Jarvis Core ]         ──►  [ Capability Layer ]
   v0.2: Hotkeys + Terminal        app/brain/                   app/tools/
   v0.3: Liquid Glass Panel        app/memory/                  (web search, GitHub-aware
         (Win 11 & Ubuntu)         (sessions, FTS5,              fetch, clipboard, local
   v0.4: Android / Tablet           LLM loop, policies)          files + stdio MCP)
  ```
  - **Jarvis Core (`app/brain/`, `app/memory/`)** must NEVER import `pynput`, `sounddevice`, `tkinter`, or OS/UI modules (enforced by AST tests in `tests/test_v02_isolation.py`).
  - Core communicates strictly via plain dataclasses (`TurnInput(session_id, text, attachments: tuple[ContextItem, ...])` → `TurnStream` / `TurnResult`).
- **Universal Zero-Dependency LLM Layer:** Single `OpenAICompatibleLlmAdapter` using Python stdlib `urllib.request` (supports **Groq, OpenAI, Gemini's OpenAI endpoint, OpenRouter, DeepSeek, Ollama, LM Studio** via `config.toml` — zero vendor SDKs).
- **Hardware & Latency Discipline (Windows 11 / RTX 2050 4 GB VRAM):**
  - Keep STT and TTS strictly on CPU (`0 MB` GPU VRAM).
  - Non-tool turns stream straight into Piper TTS with `0 ms` extra harness latency (`1.01–1.38 s` measured end-to-end TTFA on Groq `qwen/qwen3.8-27b`).
  - Local date/time/timezone is injected directly into the dynamic system prompt (`0 ms`, zero extra tool call).
- **Memory & Permission Philosophy:**
  - **Conversation history ≠ long-term memory.** Start with two inspectable local layers: curated `memory/profile.md` + SQLite `sessions`/`turns` with `FTS5` lexical search. Add vector embeddings (`sqlite-vec`) *only* if real queries measurably fail on `FTS5`.
  - **Permissions belong in code (Rule 14):** Read/search tools remain unrestricted on user-selected screenshots during v0.2 for zero-friction utility; future **mutating/destructive tools** (file writes, shell execution, outbound messaging) require explicit code-enforced confirmation gates.

---

## 2. Completed Dev History (Measured Baseline: `v0.1` → `eb8d064`)

- [x] **`v0.1` Sealed Baseline (`ad3e6d6`, cleaned off `main` at `854a6fb`):** Original Gemini Live WebSocket voice assistant + `app/memory/store.py` (preserved in git history under tag `v0.1`).
- [x] **Step 0 — Config & 3-Layer Scaffolding (`854d003`):** Separated non-secret `config.toml` (`tomllib`) from `.env` secrets (`python-dotenv`), scaffolded `app/voice/`, `app/brain/`, and `app/tools/`.
- [x] **Step 1 — Pause-Safe Recording + Live Incremental Offline STT (`bcfbff5`):** On-demand `16 kHz` / `32 ms` mic capture (`Alt+B` / `Alt+X`) + single-worker Silero VAD (`0.32 ms`/frame) + int8 `nemo-parakeet-tdt-0.6b-v2` on CPU (`0.00–0.52 s` stop-to-transcript flush even on 72-second clips, `0 MB` VRAM, `0 B` disk I/O).
- [x] **Step 2 & 3B — Interruptible Pipelined CPU TTS (`2bd3f07`, `0e303eb`):** Streaming sentence splitter + `50 ms` abortable playback slices; upgraded Kokoro FP32 → Piper VITS ONNX with pinned `intra_op_num_threads=4` (`0.25–0.59 s` synth wait, `~3×` faster live, `0 MB` VRAM).
- [x] **Step 3, 3C & 3D — Core/Shell Loop, Universal Adapter & Persona (`4880ad1`, `2632f09`, `7c14264`, `eb8d064`):**
  - Enforced Core/Shell isolation via AST unit tests.
  - Replaced `google-genai` SDK with zero-dependency `OpenAICompatibleLlmAdapter` (`1.01–1.38 s` E2E TTFA on Groq `qwen/qwen3.8-27b`, including Gemini's official OpenAI-compatible endpoint).
  - Added single-key `Alt+B` barge-in (commits partial context) vs. `Alt+X` cancel (saves nothing).
  - Added MCU J.A.R.V.I.S. persona (`prompts/system.md`, live-reloaded every turn) + dynamic local OS date/time/timezone injection (`40/40` offline unit tests in `< 1 s`).

---

## 3. Target Repository Layout

```text
jarvis/
├── AGENTS.md                  # Engineering & teaching rules
├── README.md                  # Overview, status, grand vision, quick start
├── plan.md                    # Living architecture & step-by-step roadmap (this file)
├── ENGINEERING_JOURNAL.md     # Measured benchmarks & Google XYZ impact log
├── requirements.txt           # Pinned Python dependencies
├── config.example.toml        # Committed non-secret config template
├── config.toml                # Gitignored local config overrides
├── .env.example               # Committed secret key template
├── .env                       # Gitignored API keys (GROQ_API_KEY, etc.)
├── prompts/
│   └── system.md              # Live-reloaded Jarvis voice persona prompt
├── memory/                    # Gitignored runtime data (conversations.db, profile.md)
├── app/
│   ├── __init__.py
│   ├── config.py              # stdlib tomllib + .env loader
│   ├── main.py                # v0.2 hotkey voice & text shell entrypoint
│   ├── server.py              # (Phase 3) Thin local HTTP+SSE bridge for Glass UI / mobile
│   ├── voice/                 # recorder.py, stt.py, tts.py, (Phase 2) screen_crop.py
│   ├── brain/                 # types.py, llm.py, core.py (100% UI/OS-agnostic)
│   ├── memory/                # store.py (SQLite sessions/turns/FTS5 + profile.md)
│   └── tools/                 # (Phase 1+) registry.py, starter tools, mcp_client.py
└── tests/                     # Fast offline unit tests + AST isolation checks
```

---

## 4. Active Roadmap (Discuss & Deep-Ideate Before Every Step)

### Phase 1 — Brain, Native Tools & Smarter Memory *(100% OS-Independent Python Core)*

#### Step 4 — Native Tool-Calling Harness & Starter Tools
- **Goal:** Upgrade `OpenAICompatibleLlmAdapter` + `JarvisCore` to support streaming native OpenAI-compatible tool calling (`while tool_calls:` loop) with `0 ms` latency penalty on normal non-tool replies.
- **Core Design:**
  - Parse streaming SSE `delta.content` vs. `delta.tool_calls` cleanly in `app/brain/llm.py`.
  - Add `app/tools/registry.py` with **Pydantic v2** schema generation & runtime argument validation, `max_steps` cap from `config.toml`, structured error payloads (`{"status": "error", "reason": ...}`), and a Core `on_tool_start` callback so the Shell can play subtle non-blocking cues during multi-second lookups.
- **Starter Tools (`app/tools/`):**
  - `web_search`: Clean JSON search API (e.g., Tavily free tier via stdlib `urllib.request`, 0 extra deps).
  - `fetch_url`: Fetches docs/webpages cleanly, with automatic **GitHub raw & REST API handling** (`raw.githubusercontent.com` + `api.github.com`, optional `GITHUB_TOKEN`) so GitHub files/repos/issues work reliably.
  - `read_clipboard`: Reads copied text from the OS clipboard so *"explain what I just copied"* works instantly.
  - `read_file_snippet`: Bounded read-only local file inspection (line limits so large files never blow up context).
- **Verification:** Offline unit tests covering multi-step loops, Pydantic validation recovery, `max_steps` cutoff, GitHub URL rewriting, and live voice checks with zero TTFA regression on non-tool turns.

#### Step 5 — Named Sessions, SQLite FTS5 & ChatGPT-Style Auto-Memory
- **Goal:** Eliminate cross-topic context bleed and upgrade memory from manual notes to an inspectable, searchable personal system.
- **Increments:**
  1. **Named Sessions:** Add `title` to SQLite `sessions`, scope `load_recent_turns(session_id=...)` per active session, and expose `manage_session` (create / switch / list sessions via voice or UI).
  2. **Searchable Archive (`SQLite FTS5`):** Add an `FTS5` virtual index over `turns` + `search_past_chats(query)` tool for instant exact/BM25 historical recall (no vector DB needed yet).
  3. **Zero-Latency Background Auto-Memory:** Post-turn background extractor reads the completed exchange + current `memory/profile.md` and returns `ADD`, `REPLACE <old line>`, or `NOOP` — automatically keeping durable preferences up to date like ChatGPT with `0 ms` voice latency tax and transparent `[MEMORY]` terminal logs.

---

### Phase 2 — "Eyes" & Context Staging

#### Step 6 — Interactive Region Crop (`Alt+S`) & Context Staging Flow
- **Goal:** Feed cropped visual context + clipboard snippets smoothly into Jarvis alongside voice prompts.
- **Workflow:**
  - Press `Alt+S` → DPI-aware fullscreen drag-to-crop overlay (`app/voice/screen_crop.py`, `Esc` cancels) captures a region as PNG bytes into a staged `ContextItem(kind="screenshot")`.
  - Optional quick hotkey stages clipboard text as a `ContextItem(kind="text")`.
  - Press `Alt+B`, speak normally with pauses, press `Alt+B` to send → all staged `ContextItem` attachments + transcript ship together in `TurnInput` to `qwen/qwen3.8-27b` (native vision + tools).
- **Verification:** Test on Windows DPI scaling (`100% / 125% / 150%`), verify cropped code/diagram Q&A + tool follow-ups, plus offline unit tests.

---

### Phase 3 — MCP & Ambient Liquid Glass Desktop UI

#### Step 7 — First Real MCP Plugin (`stdio` Client + Glowfin Local Code Q&A)
- **Goal:** Implement a minimal `stdio` JSON-RPC 2.0 MCP client (`app/tools/mcp_client.py`) that discovers external MCP server tools (`tools/list`, `tools/call`) and registers them seamlessly alongside built-in tools in `ToolRegistry`.
- **First Integration:** Wire `glowfin-dev/Glowfin` on a local repo for disk-verified `file:line` codebase Q&A.

#### Step 8 (v0.3) — Local Core HTTP/SSE Bridge & Apple Liquid Glass Right-Edge Sidebar
- **Goal:** *"Ambient, not demanding"* — an always-available translucent desktop interface that never steals focus or clutters your screen.
- **Architecture:**
  1. Wrap `JarvisCore` in a thin local HTTP+SSE server (`app/server.py`) so any UI surface (Windows, Ubuntu, Android, Tablet) talks to one Core & one SQLite/Markdown memory store.
  2. Build the **Translucent Frosted-Glass Right-Edge Panel** (decide **Tauri v2** [HTML/CSS + native Win11 Acrylic / Wayland blur + official global hotkeys] vs. **PySide6/Qt6** before implementation):
     - **Collapsed:** Whisper-thin translucent edge handle on the far right (hover or hotkey glides open).
     - **Expanded:** Frosted glass overlay showing Session Switcher (`Jarvis Dev ▾`, `+`), live chat bubbles + subtle inline tool chips, **Context Staging Tray** (cropped image thumbnails, clipboard chips, drag-and-drop files/PDFs/URLs), and unified voice + text input.

---

### Phase 4 — Research Lab & Multi-Device Ecosystem *(v0.4+ — Parked Until Phase 3 Is Solid)*

- **Middle-Ground Voice Mode (Cascaded Control + Realtime Fluidity):** Dual-mode voice input keeping `Alt+B` **Brain-Dump Mode** (unlimited pauses) alongside an opt-in **Conversation Mode** — a 6–8 s post-reply listen window powered by **Pipecat Smart Turn v3** (`~8M` Whisper-Tiny ONNX semantic/prosody endpointing on CPU in `12–65 ms`, headphone/AEC-safe).
- **Ubuntu Linux Dual-Boot Shell Adapter:** Native Wayland-safe shell using OS global shortcuts / XDG GlobalShortcuts portal and `xdg-desktop-portal` (`org.freedesktop.portal.Screenshot`) / PipeWire while reusing 100% of Python Core.
- **Multi-Device Personal Ecosystem (Laptop + Tablet + Android):** Thin mobile/tablet clients connecting privately to your `JarvisCore` server over **Tailscale** for shared sessions & memory (plus exploring native Android low-power DSP wake word later).
- **Optional Extensions:** Wispr-style clean dictation mode on existing Parakeet STT, confirmation-gated desktop automation, background `SubAgent` delegation for 5+ step research tasks, and `sqlite-vec` hybrid retrieval *only* if real FTS5 queries measurably fall short.

---

## 5. Known Risks, Pre-Step Checks & Documentation Maintenance

- **Windows DPI scaling (Step 6):** Verify physical vs. logical coordinates at `100% / 125% / 150%` scaling so drag-crop boxes match the captured pixels exactly.
- **Ubuntu Wayland security boundaries (Phase 4):** Wayland deliberately blocks `pynput` global sniffing and `mss` raw screen grabs — keep all OS hooks strictly in the Shell layer, never in `app/brain/`. (Also back up Windows BitLocker key and use NVIDIA drivers for RTX 2050 when dual-booting.)
- **Bluetooth HFP vs. A2DP audio cliff:** Opening a Bluetooth headset mic forces mono `16 kHz` HFP mode; pin input to the built-in/wired mic (`--input-device`) whenever stereo playback quality matters.
- **Pre-step dependency checks:** Pin `pydantic` in `requirements.txt` before Step 4; verify `mcp` / `glowfin` on Python 3.13 before Step 7; finalize Tauri v2 vs. PySide6 before Step 8.
- **Docs hygiene (`AGENTS.md` Rule 15):** Keep [README.md](README.md), [plan.md](plan.md), and [ENGINEERING_JOURNAL.md](ENGINEERING_JOURNAL.md) aligned with real shipped code and measured numbers.
