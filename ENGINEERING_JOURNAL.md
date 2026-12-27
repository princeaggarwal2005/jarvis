# Jarvis Engineering Journal & Impact Log

> A living record of the architectural decisions, performance optimizations, and measurable improvements made while building **Jarvis** from first principles. Structured for **engineering review, technical interviews, and resume bullet writing** using the **Google XYZ formula**: *"Accomplished [X] as measured by [Y], by doing [Z]."*

**Measurement policy:** Every quantitative metric in this document is measured directly on the development machine (Windows 11, Python 3.13, CPU-only ONNX Runtime preserving a 4 GB RTX 2050 VRAM budget) with the exact method noted. No estimated or fabricated numbers.

---

## Resume-Ready Highlights (XYZ Format)

- **Live Incremental Offline STT:** Reduced post-speech transcription wait time by **75% (1.70 s → 0.43 s for a 3 s tail, and < 0.01 s after a ≥ 500 ms pause)** with **0 MB GPU VRAM** and **0 disk I/O**, by streaming `32 ms` PortAudio PCM frames into a single-worker Silero VAD (`0.32 ms`/frame) + int8 Parakeet TDT 0.6B ONNX pipeline with rolling buffer reclamation.
- **Pause-Safe Real-Time Audio Architecture:** Eliminated mid-thought voice cutoffs and audio callback dropouts across unlimited thinking pauses, by decoupling acoustic clause detection (Silero VAD with hysteresis + `500 ms` silence hold) from explicit push-to-finish turn boundaries (`Alt+B` / `Alt+X`) across a lock-free `queue.Queue` boundary.
- **Clean Architecture & Automated Isolation:** Prevented legacy coupling during the v0.1 → v0.2 cascaded voice pipeline rewrite with **53/53 passing offline unit tests (1.8 s runtime)**, by sealing v0.1 behind a git tag and enforcing zero legacy imports via AST-based static unit tests.
- **Barge-In Voice Playback & Local-First Memory (v0.1):** Enabled sub-`50 ms` speech interruption and inspectable cross-session memory across restarts, by slicing `24 kHz` PCM playback into `50 ms` (`2,400 B`) interruptible chunks and persisting conversation history in SQLite alongside user-editable Markdown facts (`memory/profile.md`).

---

## Chronological Dev Journey

### 1. v0.1 Baseline — Real-Time Gemini Live Voice Assistant (`de1612e` → `ad3e6d6`)
**What we built:**
- Hardware diagnostics (`probe_devices.py`, `loopback.py`) to handle Windows MME vs. WASAPI and Bluetooth Hands-Free profile quirks.
- Continuous two-way voice chat over the Gemini Live WebSocket API (`16 kHz` mono `int16` mic upload, `24 kHz` playback sliced into `50 ms` / `2,400 B` chunks for instant barge-in).
- Pure, hardware-free state machine (`turn_controller.py`) managing global hotkeys (`Alt+J` wake/hangup, `Alt+B` Brain-Dump manual VAD), `300 ms` debounce, and idle auto-sleep.
- Local-first persistent memory (`app/memory/store.py`): SQLite for chronological `sessions`/`turns` and dated Markdown bullets in `memory/profile.md` written only via an explicit `save_profile_fact` tool.

**What we learned (why we pivoted to v0.2):**
- End-to-end voice WebSockets tightly couple audio transport, VAD turn detection, model selection, and tool execution into one stateful connection.
- A **3-step cascaded architecture** (`Push-to-Finish Audio → Offline STT → Stateless LLM + Native Tools → Offline TTS`) gives full control over pause safety, swappable models, zero-tool vision quarantine, and deterministic testing.

---

### 2. v0.2 Step 0 — Sealed Baseline & Clean Configuration (`854d003`)
**What changed:**
- Tagged v0.1 cleanly at `ad3e6d6` and kept its files untouched as a sealed reference.
- Separated non-secret configuration (`config.toml` loaded via stdlib `tomllib`) from secrets (`.env` via `python-dotenv`, failing loudly if missing).
- Scaffolded the 3-layer separation (`app/voice/` shell, `app/brain/` core, `app/tools/` capabilities).

---

### 3. v0.2 Step 1 — Pause-Safe Recording + Live Incremental Offline STT
**Problem:**
Stop-time batch transcription leaves the CPU idle while the user speaks and pauses for 20–30 seconds, then forces the user to wait for the entire recording to be written to disk and transcribed from scratch after pressing `Alt+B`. Conversely, naive auto-VAD voice assistants cut users off whenever they pause to think.

**Solution:**
1. **Pause-safe capture (`app/voice/recorder.py`):** Captures `16 kHz` mono `int16` PCM in `512`-sample (`32 ms`) blocks matching Silero VAD's native hop size, with explicit `Alt+B` start/stop, `Alt+X` cancel, `300 ms` debounce, and soft cosine-faded chimes.
2. **Decoupled live incremental STT (`app/voice/stt.py`):**
   - PortAudio's real-time callback pushes raw `32 ms` PCM bytes via non-blocking `queue.put_nowait()` (zero math or I/O on the audio thread).
   - One background worker thread converts `int16` → `float32`, runs `SileroVad` (`0.32 ms`/frame) + `onnx_asr.vad.segment_chunks` (hysteresis `0.50`/`0.35`, `500 ms` silence hold, `100 ms` padding, `150 ms` min speech, `20 s` best-pause split), and transcribes each completed clause in memory with int8 **Parakeet TDT 0.6B** on CPU.
   - Pressing `Alt+B` stops PortAudio first (guaranteeing all frames are enqueued), then sends a `None` sentinel so the worker flushes only the unclosed tail.
   - Pressing `Alt+X` sets a cancellation event, drains queued chunks, and discards any in-flight/partial text immediately.
   - Removed the unused batch WAV transcription API and redundant wrapper class so every line in `stt.py` serves the live architecture.

#### Measured Improvement: Batch Stop-Time STT vs. Live Incremental VAD + Parakeet

*Benchmark method: Measured locally on CPU (`CPUExecutionProvider`, `nemo-parakeet-tdt-0.6b-v2` int8 + Silero VAD via `onnx-asr==0.13.0`, warm model after `3.25 s` one-time load).*

| Metric | Before (Batch Stop-Time WAV) | After (Live Incremental VAD + Parakeet) | Improvement |
| --- | --- | --- | --- |
| **Stop-to-transcript wait (30 s clip, 3 s tail)** | `1.70 s` | `0.43 s` | **75% faster (4.0× speedup)** |
| **Stop-to-transcript wait (20 s clip, 3 s tail)** | `1.31 s` | `0.43 s` | **67% faster (3.0× speedup)** |
| **Stop-to-transcript wait (stopped after ≥500 ms pause)** | `1.31 s – 1.70 s` | `< 0.01 s` (tail already empty) | **>99% wait eliminated** |
| **Silero VAD overhead per `32 ms` frame** | N/A (ran after stop) | `0.32 ms` / frame | **~1% CPU budget (100× real-time)** |
| **Disk I/O per voice turn** | Write + read temp `.wav` | **0 bytes** (in-memory NumPy) | **100% disk I/O eliminated** |
| **In-flight audio RAM** | Linear in recording duration | Bounded ≤ `20 s` (~`1.28 MB`) | **O(1) bounded memory** |
| **GPU VRAM footprint** | `0 MB` | `0 MB` (CPU-only ONNX) | Preserves full 4 GB RTX 2050 VRAM |
| **Automated offline test suite** | 50 tests | **53 tests (`1.81 s`, 100% offline)** | Covers real segmenter, tail flush, cancel, errors |

#### Interview Deep-Dive Talking Points
- **Why 1 worker thread (VAD + Parakeet sequential) instead of 2?** Both compete for the same CPU anyway; Silero VAD costs only `0.32 ms`/chunk (`~1%` CPU), and `queue.Queue` buffers ~`32 KB/s` of PCM while Parakeet runs (~`0.4 s`), letting VAD catch up in ~`4 ms` afterward—eliminating a second queue, second thread, and dual-sentinel shutdown races.
- **Why must `recorder.stop()` run strictly before `session.finish()`?** `stream.stop()` blocks until PortAudio guarantees no further `_audio_callback` invocations can occur. Only then is it race-free to enqueue the `None` end-of-stream sentinel without dropping the final `32 ms` audio frames.
- **How do you avoid mid-word cuts without cutting off thinking pauses?** Separate acoustic clause segmentation (`500 ms` silence + `0.50`/`0.35` hysteresis + `100 ms` edge padding) from turn completion (explicit `Alt+B` hotkey).
- **How do you unit-test a multi-threaded audio + VAD + ASR pipeline offline?** Inject a tiny deterministic energy-based VAD mock implementing `iter_probabilities(...)` and a gated ASR mock into the **real** `onnx_asr.vad.AudioStream` + `segment_chunks` + worker thread, proving pause-time partial emission, tail flush, mid-inference cancellation, and worker exception propagation in <`2 s` without a mic or model weights.

---

## Upcoming Milestones (To Be Logged With Real Measurements)

- [ ] **Step 2 — Interruptible Offline TTS (`Kokoro-82M`):** Measure time-to-first-audio (TTFA), real-time factor on CPU, 0 VRAM usage, and mid-sentence cancel latency.
- [ ] **Step 3 — Core/Shell Brain Loop (`Gemini` + Existing Memory):** Measure end-to-end voice-to-voice latency breakdown (STT tail + LLM TTFT + TTS TTFA).
- [ ] **Step 4 — "Eyes" Mode (Region Crop + Quarantined Read-Only Vision):** Document prompt-injection quarantine invariant & DPI-accurate crop verification.
- [ ] **Step 5 — Native Tool-Calling Harness:** Document Pydantic schema validation, `max_steps` cap, and honest error contracts.
- [ ] **Step 6 — First MCP Plugin (`Glowfin`):** Document stdio JSON-RPC lifecycle and disk-verified `file:line` grounding.
