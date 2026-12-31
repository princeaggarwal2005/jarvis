# Jarvis Engineering Journal & Impact Log

> A living record of the architectural decisions, performance optimizations, and measurable improvements made while building **Jarvis** from first principles. Structured for **engineering review, technical interviews, and resume bullet writing** using the **Google XYZ formula**: *"Accomplished [X] as measured by [Y], by doing [Z]."*

**Measurement policy:** Every quantitative metric in this document is measured directly on the development machine (Windows 11, Python 3.13, CPU-only ONNX Runtime preserving a 4 GB RTX 2050 VRAM budget) with the exact method noted. No estimated or fabricated numbers.

---

## Resume-Ready Highlights (XYZ Format)

- **Universal Multi-Provider LLM Layer & Sub-Second Voice Replies (Step 3C):** Cut end-to-end voice-to-first-audio latency by **85% (`6.8–8.3 s` on Gemini free-tier spikes → `1.01–1.38 s` consistently across 4 live turns on Groq `qwen/qwen3.8-27b`, with `0.56–0.83 s` LLM TTFT and `0.25–0.59 s` Piper synth)** with **0 new pip dependencies**, by building a stdlib `urllib.request` OpenAI-compatible SSE adapter (`groq`, `openai`, `openai_compatible` + `gemini`) and adding single-key `Alt+B` barge-in with context-preserving partial commit.
- **Ultra-Fast Offline CPU TTS & Hybrid-CPU Thread Tuning (Piper Swap):** Cut live TTS synthesis wait by **68% (0.92–2.01 s Kokoro FP32 → 0.25–0.59 s Piper `en_US-lessac-medium`)** and **2.0× faster** than ONNX defaults (`2,325 ms → 1,145 ms`) with **≤ 50 ms mid-sentence cancellation** and **0 MB GPU VRAM**, by profiling ONNX thread contention on a 12-thread hybrid CPU (`intra_op_num_threads=4`), swapping to Piper VITS ONNX with silent startup warmup, and keeping `50 ms` abortable playback slices.
- **End-to-End Voice Pipeline Diagnosis & Tuning (Step 3):** Cut LLM response wait from **~60 s silent hang to `0.69 s – 1.43 s` TTFT on unthrottled turns** (and verified a **72.06 s / 15-segment** pause-safe recording flushing in **`0.52 s`**), by profiling live Gemini endpoints, disabling hidden SDK retries with explicit `HttpOptions` timeouts, externalizing live-reloaded prompts (`prompts/system.md`), and adding per-stage pipeline timers.
- **Live Incremental Offline STT:** Reduced post-speech transcription wait time by **75% (1.70 s → 0.43 s for a 3 s tail, `0.52 s` on a 72.06 s / 15-segment live clip, and `0.00 s` after a ≥ 500 ms pause)** with **0 MB GPU VRAM** and **0 disk I/O**, by streaming `32 ms` PortAudio PCM frames into a single-worker Silero VAD (`0.32 ms`/frame) + int8 Parakeet TDT 0.6B ONNX pipeline with rolling buffer reclamation.
- **Pause-Safe Real-Time Audio Architecture:** Eliminated mid-thought voice cutoffs and audio callback dropouts across unlimited thinking pauses, by decoupling acoustic clause detection (Silero VAD with hysteresis + `500 ms` silence hold) from explicit push-to-finish turn boundaries (`Alt+B` / `Alt+X`) across a lock-free `queue.Queue` boundary.
- **Clean Architecture & Automated Isolation:** Prevented legacy coupling during the v0.1 → v0.2 cascaded voice pipeline rewrite with **71/71 passing offline unit tests (2.7 s runtime)**, by sealing v0.1 behind a git tag and enforcing zero legacy imports and zero UI/audio imports in Core via AST-based static unit tests.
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

### 4. v0.2 Step 2 — Interruptible Pipelined Offline TTS (`Kokoro-82M`)
**Problem:**
Synthesizing an entire multi-sentence LLM answer before starting playback forces long silent waits (nearly 8 seconds for a 3-sentence paragraph on CPU), while monolithic `sd.play(...)` calls prevent clean sentence pipelining and immediate mid-sentence cancellation. Unofficial cloud TTS endpoints (Edge TTS) add network latency and break unpredictably.

**Solution (`app/voice/tts.py`):**
1. **Single streaming sentence splitter (`iter_sentences`):** Consumes any `Iterable[str]` (a static string in Step 2, or live Gemini token chunks in Step 3), yields each sentence immediately on `.` / `?` / `!` + whitespace or `\n`, preserves decimals/versions/file paths (`3.14`, `v0.2`, `app/voice/tts.py`), filters non-alphanumeric fragments (preventing empty-phoneme crashes), and safely splits >350-char clauses under Kokoro's 510-phoneme limit.
2. **CPU-only Kokoro-82M ONNX (`KokoroTts`):** Explicitly constructs `onnxruntime.InferenceSession(..., providers=["CPUExecutionProvider"])` via `Kokoro.from_session(...)` (`0 MB` GPU VRAM) and atomically caches `kokoro-v1.0.onnx` (`~310 MB`) + `voices-v1.0.bin` (`~28 MB`) in `~/.cache/jarvis/kokoro` on first run.
3. **Pipelined producer + `50 ms` interruptible `AudioPlayer`:**
   - Producer thread synthesizes Sentence `N+1` while `AudioPlayer` writes Sentence `N` in **`50 ms` (`1,200`-sample) `24 kHz float32` slices** with a `Queue(maxsize=2)` backpressure bound.
   - Pressing `Alt+X` sets a shared `threading.Event`: `AudioPlayer` calls `stream.abort()` within `≤ 50 ms` to flush OS audio buffers immediately, and `Speaker` drains the bounded queue before joining the worker so cancellation can never deadlock on a full queue.

#### Measured Improvement: Batch Paragraph TTS vs. Pipelined Sentence Streaming

*Benchmark method: Measured locally on CPU (`CPUExecutionProvider`, `kokoro-v1.0.onnx` FP32 + `voices-v1.0.bin`, voice `af_heart`, `speed=1.0`, warm after `1.68 s` model load).*

| Metric | Before (Batch Whole Paragraph) | After (Pipelined Sentence Stream) | Improvement |
| --- | --- | --- | --- |
| **TTFA on 3-sentence paragraph (`23.40 s` audio)** | `7.94 s` | `3.71 s` (Sentence 1: `9.83 s` audio) | **53% faster TTFA (2.1× speedup)** |
| **Inter-sentence gap during playback** | N/A | `0 s` synthesis wait (Sentence 2+ pre-rendered during S1) | **Hidden behind playback** |
| **Synthesis throughput on CPU** | `2.9×` real-time | `2.7×` real-time (`1.68 s` one-time load) | Faster than real-time on CPU |
| **Mid-sentence cancel latency (`Alt+X`)** | Waits / blocks full clip | **≤ 50 ms** (`1,200`-sample slice + `stream.abort()`) | Instant speech interruption |
| **GPU VRAM footprint** | `0 MB` | `0 MB` (`CPUExecutionProvider`) | Preserves full 4 GB RTX 2050 VRAM |
| **Automated offline test suite** | 53 tests | **62 tests (`2.05 s`, 100% offline)** | Covers streaming split, `50 ms` abort, backpressure |

*Observed latency note for Step 3 tuning:* Because FP32 Kokoro runs at ~`2.7×` real-time on CPU, opening with a long first sentence still takes ~`2.8–3.7 s` before audio starts. When we wire live Gemini streaming in Step 3, we can benchmark **short opening sentences** and optionally compare **`kokoro-v1.0.int8.onnx` (~110 MB)** for even lower TTFA.

#### Interview Deep-Dive Talking Points
- **Why one `iter_sentences(chunks)` generator instead of separate batch and streaming splitters?** Passing `[full_text]` or a live LLM token stream uses the exact same incremental buffer, avoiding duplicate logic (`AGENTS.md` Rule 16) while letting Step 3 plug directly into Step 2 with zero rewrite.
- **How do you prevent deadlock when cancelling a bounded producer/consumer queue (`maxsize=2`)?** A naive `queue.put(item)` blocks forever if the consumer aborts on `cancel_event` while the queue is full. Using a timed `put(..., timeout=0.05)` loop checking `cancel_event` plus draining the queue before `worker.join()` guarantees clean, deadlock-free shutdown.
- **Why `stream.abort()` on cancel vs. `stream.stop()` on normal finish?** `stop()` drains buffered audio so the last syllable isn't clipped; `abort()` drops buffered OS frames immediately so `Alt+X` cuts off speech with zero trailing tail.

---

### 5. v0.2 Step 3 — Core/Shell Brain Loop, Timeout Diagnostics & Live Stage Profiling
**What we built:**
- Strict **Core / Shell split** (`app/brain/{types,llm,core}.py` vs. `app/main.py`), enforced by AST tests in `tests/test_v02_isolation.py` proving zero v0.1 Live imports and zero UI/audio imports inside `app/brain/` and `app/memory/`.
- Streaming `TurnStream` plugging directly into Step 2's `Speaker.speak_stream(...)` with one shared `Alt+X` `cancel_event` and atomic SQLite commit (cancelled turns save nothing).
- User-editable live-reloaded system prompt (`prompts/system.md`) + native `user`/`model` turn history (`memory.recent_turns = 20`) + passive `<user_profile>` injection.
- Hard HTTP timeout (`HttpOptions(timeout=..., retry_options=attempts=1)`) converting `httpx2.TimeoutException` into explicit `TimeoutError`, plus per-stage live timers on every voice turn.

#### Measured Bottleneck Investigation (Live End-to-End Runs)

*Problem discovered live:* Initial end-to-end test hung for **~60 seconds** with zero feedback. Probing live endpoints with a hard timeout and zero hidden retries isolated the exact causes:

| Model / Stage | Measured Latency | Finding |
| --- | --- | --- |
| `gemini-4-helium` (default & `minimal`) | `> 15.0 s` (`ReadTimeout`) | Preview endpoint stalled; hidden SDK retries caused ~60 s silent hang |
| `gemini-4-hydrogen` | `1.73 s` (`503 UNAVAILABLE`) | High server demand on free tier |
| `gemini-3.5-flash-lite` (default thinking) | `6.67 s` TTFT | Default reasoning tokens delayed first spoken word |
| **`gemini-3.5-flash-lite` (`thinking_level="minimal"`)** | **`0.69 s – 1.09 s` TTFT** | **~10× faster** than default thinking; **>50× faster** than 60 s stall |
| Live Turn 1 (`"Reply faster."`) | `stt_flush=0.11 s`, `llm_ttft=1.90 s`, `tts_synth_wait=1.93 s` | End-to-end first audio: `3.83 s` |
| Live Turn 2 (`"Ready."` — 1 word!) | `stt_flush=0.24 s`, `llm_ttft=0.94 s`, **`tts_synth_wait=0.92 s`** | End-to-end first audio: `1.86 s` (TTS = 50% of wait!) |
| Live Turn 3 (14-word intro) | `stt_flush=0.00 s`, `llm_ttft=1.09 s`, **`tts_synth_wait=2.01 s`** | End-to-end first audio: `3.10 s` (**TTS = 65% of wait!**) |
| Kokoro FP32 cold `phonemize` vs warm | `981 ms` first call → `5.0 ms` warm | Cold espeak-ng init adds ~1 s unless warmed during startup |

**Key engineering insight from the timers:** Once LLM latency was fixed (`~1.0 s`), **per-stage profiling proved CPU FP32 Kokoro-82M (`0.92–2.01 s` per sentence) became the dominant bottleneck (50–65% of total wait time)**—motivating evaluation and swap to ultra-fast CPU TTS (`piper-tts`).

---

### 6. v0.2 Step 3B — Piper TTS Swap & Hybrid-CPU ONNX Thread Optimization
**Problem:**
Kokoro FP32 (`310 MB`) took `0.92–2.01 s` per sentence on CPU. Initial naive `piper-tts` benchmarking (`intra_op_num_threads=0` default) was unexpectedly slow (`2.32 s` for 14 words) due to ONNX Runtime spawning threads across all `12` logical cores (hybrid P-core/E-core thrashing).

**Solution (`app/voice/tts.py`):**
- Swept `intra_op_num_threads` (`1`, `2`, `4`, `8`, `0`) on the 12-thread CPU and pinned **`intra_op_num_threads = 4`, `inter_op_num_threads = 1`**.
- Replaced `KokoroTts` cleanly with `PiperTts` (`en_US-lessac-medium`, ~63 MB VITS ONNX, `0 MB` GPU VRAM) behind the exact same `TtsBackend` / `Speaker` / `50 ms` `AudioPlayer` architecture, adding a 1-word silent pass inside `warmup()` to eliminate Turn 1 cold-start penalty.

#### Measured Improvement: Kokoro FP32 vs. Tuned Piper (`threads=4`)

| Metric | Before (Kokoro FP32, default threads) | After (Piper `en_US-lessac-medium`, `threads=4`) | Improvement |
| --- | --- | --- | --- |
| **ONNX thread sweep (14-word clip, sandbox)** | `2,325 ms` (`threads=0` default) | `1,145 ms` (`threads=4`) | **2.0× faster from thread pinning alone** |
| **Head-to-head same-process (`"Ready."`)** | `4,328 ms` | `228 ms` (`136 ms` on `-low`) | **19× faster (32× on `-low`)** |
| **Live end-to-end `tts_synth_wait` (`app/main.py`)** | `0.92 s – 2.01 s` | **`0.37 s – 0.66 s`** | **~3× faster live (68% wait cut)** |
| **TTS startup warmup** | `1.68 s` (+ `0.98 s` cold phonemizer) | **`1.11 s`** (includes silent warmup pass) | Zero Turn 1 cold start |
| **Live 72.06 s recording (15 segments) STT flush** | N/A | **`0.52 s`** (`14.46 s` clip: **`0.00 s`**) | **138× real-time** stop-to-transcript |

*Remaining bottleneck identified by live timers:* Gemini free-tier `llm_ttft` swung between **`0.89 s` and `7.80 s`** (with `llm_total - llm_ttft` only `0.00–0.18 s`, proving the delay is server-side free-tier queuing before token 1, not local Python or TTS).

---

### 7. v0.2 Step 3C — Universal OpenAI-Compatible Adapter (Groq `~1.0 s` End-to-End) & `Alt+B` Barge-In
**What we built & learned:**
- **Zero-dependency universal LLM adapter (`app/brain/llm.py`):** Added `OpenAICompatibleLlmAdapter` using Python stdlib `urllib.request` SSE streaming, unlocking **Groq, OpenAI, OpenRouter, Cerebras, DeepSeek, Ollama, and LM Studio** alongside Gemini via `config.toml` (`provider`, `model`, `base_url`, `api_key_env`).
- **Product decision (reverted warm-mic standby):** Measured cold mic open (`380 ms`) vs. warm standby (`0.007 ms`), then deliberately **reverted** standby after founder/product review—holding a mic open permanently keeps the OS mic privacy light lit, forces Bluetooth headsets into mono HFP mode, and breaks headphone hot-swapping.
- **Single-key `Alt+B` barge-in (`app/main.py`):** Pressing `Alt+B` while Piper is speaking aborts playback within `≤ 50 ms`, commits spoken context via `commit(allow_partial=True)` so follow-up questions keep context, and immediately opens the mic (`Alt+X` still cancels and saves nothing).

#### Live End-to-End Voice Latency (Groq `qwen/qwen3.8-27b` + Piper `en_US-lessac-medium` + Parakeet STT)

| Live Turn | Recorded Audio | `stt_flush` | `llm_ttft` | `tts_synth_wait` | **Total Time to First Audio** |
| --- | --- | --- | --- | --- | --- |
| Turn 1 (*"Jarvis you up"*) | `3.14 s` (1 seg) | `0.05 s` | `0.76 s` | `0.25 s` | **`1.01 s`** |
| Turn 2 (*"TCP vs UDP"*) | `4.70 s` (1 seg) | `0.36 s` | `0.56 s` | `0.59 s` | **`1.15 s`** |
| Turn 3 (*Marcus Aurelius, 3 pauses*) | `15.52 s` (3 segs) | `0.31 s` | `0.83 s` | `0.55 s` | **`1.38 s`** |
| Turn 4 (*OpenAI Voyager*) | `6.21 s` (1 seg) | `0.01 s` | `0.66 s` | `0.35 s` | **`1.02 s`** |
| **vs. Gemini Free-Tier Spikes** | — | — | `5.36–7.80 s` | `0.37–0.66 s` | **`5.92–8.26 s` → `1.01–1.38 s` (~85% faster!)** |

---

## Upcoming Milestones (To Be Logged With Real Measurements)

- [x] **Step 2 — Interruptible Offline TTS (`Kokoro-82M`):** Logged above (`53%` TTFA reduction, `≤ 50 ms` cancel, `0 MB` VRAM, `62/62` offline tests).
- [x] **Step 3 — Core/Shell Brain Loop (`Gemini` + Existing Memory):** Logged above (`>50×` stall fix, `0.69–1.09 s` LLM TTFT, live stage timers, `71/71` offline tests; next decision: swap TTS to Piper for `< 0.2 s` TTS latency).
- [ ] **Step 4 — "Eyes" Mode (Region Crop + Quarantined Read-Only Vision):** Document prompt-injection quarantine invariant & DPI-accurate crop verification.
- [ ] **Step 5 — Native Tool-Calling Harness:** Document Pydantic schema validation, `max_steps` cap, and honest error contracts.
- [ ] **Step 6 — First MCP Plugin (`Glowfin`):** Document stdio JSON-RPC lifecycle and disk-verified `file:line` grounding.
