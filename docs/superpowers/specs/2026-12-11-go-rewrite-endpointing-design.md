# Go rewrite: endpointing, semantic turn detection, and LLM relay — design

Date: 2026-12-11
Status: **approved by partner 2026-12-11.** Acceptance gate = v1 (parity Go
service + VAD endpointing + LLM relay). Phase 2 (semantic layer) follows
behind the `semantic.enabled` config flag, starting with a Smart Turn ONNX
export spike; if the export fails, the LLM completeness check becomes the
semantic judge. Builder-check rulings settled inline (marked "my call").
Supersedes for the audio-server service: the Python implementation at
`src/audio_server` (master @ `052afa3`, 231 passing tests + 3 hardware tests),
which becomes the **behavioral oracle** for this rewrite, not deleted code to
be guessed at.

## Intent and why

The current pipeline captures a **fixed 3.0-second window** after the wakeword
(`post_capture_seconds: 3.0`, `src/audio_server/services/post_wakeword_capture.py:31`)
and transcribes whatever fits — longer speech is truncated, shorter speech
wastes the tail. The owner wants the system to **keep listening until the
speaker seems done**:

- v1: close the utterance after ~2 s of trailing silence (device-level).
- v2: semantic readiness — a small model and/or end-words like "over"/"loppu"
  (Finnish) let the system finalize faster.
- STT "as streaming" — resolved by recon: the remote box does **not** stream
  (see Constraints), so endpointing must live in the audio server; partial
  transcripts are an optional later add-on.
- Optional relay so clients can send transcript text to the owner's local LLM.

Simultaneously, the owner wants the service **rewritten in Go** ("I really do
not like rust's heaviness"; Go won on compile times, Delve, race detector, and
iteration speed). The rewrite and the endpointing feature are one project:
endpointing is designed natively in Go, and the tested Python app + its fixture
corpus (`test_assets/audio`) become the acceptance oracle.

## Goals

1. A Go service that replaces the Python audio server with **API parity**
   (`/api/health`, `/api/devices`, `/api/enroll`, WebSocket events, same JSON
   shapes, same ports: API `127.0.0.1:8080`, UDP `0.0.0.0:5005`).
2. **Utterance endpointing**: after the wakeword, capture is VAD-gated —
   trailing-silence close (default 2.0 s, configurable), minimum-speech guard
   (250 ms), hard utterance cap, pre-roll retained — instead of a fixed window.
3. **Semantic turn layer** (designed here, may land in stages): Smart-Turn-style
   audio judge at VAD pauses, end-keyword accelerator, and an optional LLM
   completeness backstop against the local LM Studio.
4. **LLM relay endpoint**: transcript text → OpenAI-compatible
   `/v1/chat/completions` on the owner's LM Studio, with streamed responses.
5. Behavioral parity proven by replaying the Python fixture corpus and porting
   the test categories; hardware tests keep the `RUN_HARDWARE_TESTS=1` strict
   opt-in pattern.

## Non-goals

- True streaming ASR (partial transcripts during speech) — not in this project;
  the remote box is batch-only. Can be added later via a side service.
- Per-speaker gating of the silence timer ("same speaker" is interpreted as
  device-level: any voice keeps the utterance alive). Told to and unobjected
  by the owner.
- Replacing openwakeword's model or the remote whisper.cpp engine.
- Windows/macOS support (target is this NixOS Linux box; portability is a
  side effect, not a requirement).

## Anti-goals

- No silent failure modes: the Python mic adapter swallows start failures
  (server looks healthy with no mic). The Go version must surface mic/VAD/model
  failures in status endpoints and logs.
- No load-testing of `127.0.0.1` services (3 LM Studio slots; whisper box
  is production for the owner).
- No new cloud dependencies; everything runs on the LAN box or locally.

## Constraints (verified facts)

- **Whisper box** `http://127.0.0.1:9899`: whisper.cpp HTTP server.
  `GET /health` → `{"status":"ok"}`; `POST /v1/audio/transcriptions` exists
  (empty body → 400 "Invalid request"); `/inference`, `/v1/models`,
  `/openapi.json` → 404. **Batch multipart only — no streaming, no SSE.**
- **LM Studio** `http://127.0.0.1:1234/v1`: OpenAI-compatible, 3 inference
  slots — never load-test.
- **VAD standard**: Silero VAD v6.3 (MIT, ~2 MB, <1 ms per 30 ms chunk on CPU,
  16 kHz, 512-sample windows). Production trailing-silence norms are 200–800 ms
  for duplex agents; 2.0 s is the right shape for non-interrupting dictation
  capture (owner's spec). `min_speech_duration_ms=250` is Silero's own default
  (prevents cough/noise triggers). webrtcvad: unmaintained, noise-fragile —
  optional pre-filter only, never the endpointing authority.
- **Smart Turn v3.2** (Pipecat): BSD-2, ~8 MB int8, Whisper-Tiny backbone +
  linear head, 10–65 ms CPU inference, audio-native (16 kHz mono PCM, ≤8 s
  turns), **supports Finnish**. HF `pipecat-ai/smart-turn-v3`. ONNX export
  needed for Go (feasibility risk — see Open risks).
- **Wakeword**: openwakeword `hey_jarvis_v0.1.onnx` ships inside the Python
  package; standard ONNX — runs unchanged under ONNX Runtime. The Go side must
  port the melspectrogram frontend (~100–150 lines: STFT + mel filterbank,
  parameters taken from openwakeword's Python source) and bundle the ONNX file.
- **Go dependencies (maintenance verified 2026-12-11)**:
  `gordonklaus/portaudio` (845★, pushed 2026-11), `yalue/onnxruntime_go`
  (742★, pushed 2026-10), nhooyr/coder websocket or chi for HTTP.
- **Audio format everywhere**: PCM16LE mono 16 kHz; blocks ~32 ms (512 samples);
  nothing in the pipeline resamples (keep this invariant — frames are stamped
  16 kHz/1 ch).
- **Owner directive**: remote STT preferred — "whisper does not need to live in
  this app". The in-process faster-whisper fallback of the Python app is
  therefore **not** reproduced in Go (see Deliberate deviations).

## Approaches considered

**Language**: Python (fastest to ship v2 via RealtimeSTT/whisper_streaming/
Pipecat packages) vs Rust (best FFI safety, rejected: owner finds it heavy) vs
Zig (ruled out: pre-1.0, no audio/WS/ML ecosystem) vs **Go (chosen)** —
compile speed, Delve, race detector for own code, maintained cgo bindings for
exactly the needed libraries, trivial static binaries. Audio cgo risk is
avoided by using **blocking `Pa_ReadStream` in a goroutine** (Go→C only, no
C→Go callbacks) or the binding's callback mode; either way the cgo surface is
one small package behind an interface.

**Endpointing architecture**:
- **VAD-gated capture + batch decode (chosen)** — keep buffering after the
  wakeword, close on trailing silence, decode the whole utterance once against
  the existing `/v1/audio/transcriptions`. Works with the batch-only box, one
  decode per utterance, preserves full-utterance quality, no new services.
- Streaming ASR (whisper_streaming/RealtimeSTT/WhisperLiveKit side services) —
  rejected for v1: the box doesn't stream, adopting a Python framework
  contradicts the Go decision, and it adds a service to operate for a problem
  VAD-gating already solves.
- LLM-in-the-loop as the primary gate — rejected: the field distills to small
  models for exactly this reason; the LLM check is a **backstop**, not the gate.

**Semantic layer**: Smart Turn at pauses (audio-native, cheap, Finnish) +
end-keyword string matching + optional LLM completeness check (Pipecat
●/◐/○ pattern: only "complete" finalizes). LiveKit/TEN detectors rejected —
no Finnish.

## Architecture

Repo layout (my call): Go at repo root — `go.mod`, `cmd/audio-server/`,
`internal/{audio,vad,wakeword,endpoint,orchestrator,stt,voiceid,llmrelay,api,config,state,events}/`.
Python source stays until parity is proven, then is removed in a later commit.
The Python app and the Go app cannot run simultaneously (same ports); cutover
is a stop/start.

Data flow (parity with Python, plus the new endpointing stage):

```
UDP :5005 ─┐
           ├→ AudioInput/Ingestion → AudioFrame{pcm16, device_id, source_kind}
mic (portaudio, blocking ReadStream goroutine) ─┘        │
                                                         ▼
                                          Orchestrator (per-frame, single goroutine per device)
                                            1. wakeword scoring (openwakeword ONNX, thr 0.5, cooldown 2 s)
                                            2. endpoint state machine (below)
                                            3. on utterance close → worker pool (bounded, ≥1):
                                                 voice-ID (if enrolled) → STT client → publish speech_detected
                                                         │
API :8080 (health/devices/enroll/llm-relay) + WS events ←─┘
```

### Endpointing state machine (per device) — the core of v1

States: `Idle` → (wakeword) → `Capturing` → (close conditions) → `Decoding` → `Idle`.

While `Capturing`, every 30 ms chunk goes to Silero VAD:

- **Pre-roll**: a rolling 1.0 s buffer (parity with `pre_capture_seconds`) so
  the first syllable after the wakeword is never clipped.
- **Speech-start guard**: require `min_speech_ms` (250 ms) of sustained speech
  before the utterance counts as started.
- **Close on trailing silence**: once speech has started, close the utterance
  after `silence_threshold_seconds` (default **2.0**) of continuous VAD silence.
- **Hard caps**: `max_utterance_seconds` (default 30, Whisper's design window)
  force-closes a rambling utterance; `max_wait_for_speech_seconds` (default 10)
  cancels a capture where no speech ever started (no empty decodes).
- **No resampling, no channel changes** — frames stay 16 kHz mono PCM16.

All thresholds are config keys with the defaults above; the endpointing policy
is a pure, unit-testable state machine fed synthetic VAD timelines (no audio
hardware needed for tests).

### Semantic layer (v2, designed now, staged delivery)

Partner decision 2026-12-11: this layer is **not** part of the v1 acceptance
gate. It lands behind `semantic.enabled` (off by default) as the stage after
v1, beginning with the Smart Turn ONNX export spike; if the spike fails, the
LLM completeness check (item 3) is the semantic judge.

Runs at **VAD pause events** (silence begins), before the silence threshold
finalizes:

1. **Smart Turn judge** (if `semantic.enabled`): the accumulated utterance
   audio (≤8 s window, front zero-padded) → completeness probability; ≥
   `smart_turn_threshold` → close early (sub-2 s finalization). Runs only
   during pauses — its intended usage — so it never competes with the audio path.
2. **End-keyword accelerator** (if enabled): end-words (`over`, `loppu`,
   configurable list) matched against transcript text at pause-decode or on the
   final transcript; a hit drops the remaining silence threshold to
   `keyword_silence_seconds` (~0.3) or finalizes immediately. With batch-only
   STT this means one decode per pause *when the semantic layer is on* —
   acceptable on the owner's hardware; the layer is off by default.
3. **LLM completeness backstop** (if `semantic.llm_check_enabled`): after the
   final decode, the transcript goes to the local LLM with the Pipecat-style
   protocol (begin response with ● complete / ◐ incomplete-short / ○
   incomplete-long); only ● publishes `speech_detected` as final; ◐/○ keep the
   capture open (bounded by `max_utterance_seconds`) when audio budget remains.
   Backstop only — never the primary gate. Call budget (my call, protecting
   the 3-slot LM Studio): at most 2 completeness checks per capture, always
   sequential; if the budget or the hard cap is exhausted while the judge
   still says incomplete, the transcript publishes unconditionally with
   `finalized_by: "llm_budget_exhausted"` / `"cap"` in the event metadata.

### STT client

- Modes (parity): `service_strict`, `service_with_fallback`, `mock`
  (test infra). `service_with_fallback` probes `GET /health` (2 s timeout) at
  startup and per utterance; unreachable → status `degraded` + warning log.
- Transcription: `POST {base}/v1/audio/transcriptions`, multipart WAV
  (PCM16 → WAV wrapper), response `text` field (parity with Python client).
- **Deliberate deviation**: no in-process faster-whisper fallback. Owner
  directive says whisper need not live in this app; Go has no equivalent
  ecosystem. Fallback behavior when the service is unreachable: publish
  `speech_detected` with `[transcription unavailable]` (parity with the Python
  degraded-transcript label) and surface `stt_service_available: false` in
  health. Optional `stt.local_binary` (exec a whisper.cpp CLI) is a builder
  convenience, off by default.

### Voice ID

- Enrollment stays in-memory via `POST /api/enroll` (parity). The resemblyzer
  (torch) embedder is replaced by an **ONNX speaker-embedding model** run
  through `onnxruntime_go` (candidates: WeSpeaker/SpeechBrain ECAPA ONNX
  exports; cosine similarity, `accept_threshold` 0.80 parity). With zero
  enrollments, `speaker_id` is null and no model loads (parity short-circuit).
- Model choice + where weights come from: builder's call, constrained by
  "runs on CPU via ONNX Runtime, permissively licensed, no torch".

### LLM relay endpoint

- `POST /api/llm/chat` `{text, system?, history?}` → proxies to
  `{llm.base_url}/chat/completions` (default `http://127.0.0.1:1234/v1`),
  `stream: true`, SSE relayed to the HTTP caller chunk-by-chunk (or buffered
  when `stream: false`). Disabled unless `llm.enabled: true`.
- No API-key passthrough; the LM Studio box needs none. Never retries beyond
  one attempt (slot hygiene: 3 slots, owner says no load).
- WS clients may also receive final transcripts and, if enabled, the relayed
  LLM reply as events (shape decided by builder, mirroring existing event JSON).

### Mic/audio input

- `gordonklaus/portaudio`, blocking-read goroutine preferred (no C→Go callback
  boundary). `AudioInput` interface: `Start(ctx) error`, `Frames() <-chan
  Frame`, `Close() error` + fake implementation for tests.
- **No swallowed failures** (anti-goal): stream errors, missing devices, and
  invalid `device_index` set explicit state in `/api/devices` and log loudly;
  optional bounded auto-restart (`audio.restart_backoff`) — builder tunes.
- Lazy model loading parity: ONNX sessions load on first use, not at boot.

### Config (parity + new keys)

YAML deep-merged over built-in defaults (`config/config.yaml`),
`AUDIO_SERVER_CONFIG` env fallback, CLI flags `--config`, `--microphone`,
`--no-monitor` (parity). New keys:

```yaml
endpointing:
  vad_model_path: ""            # bundled silero_vad.onnx path
  vad_threshold: 0.5
  min_speech_ms: 250
  silence_threshold_seconds: 2.0
  max_utterance_seconds: 30
  max_wait_for_speech_seconds: 10
  pre_roll_seconds: 1.0
semantic:
  enabled: false
  smart_turn_model_path: ""
  smart_turn_threshold: 0.5
  end_keywords: ["over", "loppu"]
  keyword_silence_seconds: 0.3
  llm_check_enabled: false
llm:
  enabled: false
  base_url: "http://127.0.0.1:1234/v1"
  model: ""
```

`capture.post_capture_seconds` is **removed** (superseded); `pre_capture_seconds`
moves under `endpointing.pre_roll_seconds`. Legacy configs with the old key
warn and ignore.

### Build & run

Static binary via `go build`; cgo needs a C toolchain — the Nix flake devShell
grows `portaudio` (have) + `onnxruntime` (add) + the Go toolchain, and
exports both lib paths (have the pattern). Run contract (parity with flake
echo): `PYTHONPATH`-free: `audio-server --config config/config.yaml
--microphone`. Packaging (my call): `nix build` produces the `audio-server`
binary; day-to-day runs stay manual in the devShell, mirroring how the Python
app is run today — no systemd unit is part of this project. Cutover
procedure: stop the Python process, start the Go binary, confirm
`/api/health` + `/api/devices`.

## Testing & acceptance

1. **Unit**: endpointing state machine over synthetic VAD timelines (all close
   conditions, caps, restart); config merge/defaults; keyword matcher; STT
   client against an in-process mock server (parity with the Python mock);
   relay proxy against a mock SSE upstream.
2. **Parity suite**: port the Python test categories (unit/integration/
   contract/e2e) — same scenarios, same expected event shapes. The Python
   suite (231 tests) is the checklist source.
3. **Corpus replay**: the current longest fixture is 8.19 s of padded
   sentence — none proves the truncation fix by itself. Extend
   `test_assets/audio` with a derived long-utterance fixture: concatenate
   existing utterances with natural silence gaps into a ~10 s
   continuous-speech sample (originals stay untouched — corpus extension is
   my call). UDP sender → assert one transcript event with the whole
   sentence, not a 3 s truncation. The endpointing state machine itself is
   tested on synthetic VAD timelines, independent of real audio.
4. **Hardware & smoke**: `RUN_HARDWARE_TESTS=1` strict opt-in (parity):
   device enumeration, real stream, real mic frames arriving. The builder
   runs these on the owner's NixOS box (both input devices verified working
   this week). The human-voice smoke — wakeword, then a long sentence, then
   the LLM relay round-trip — is executed by the owner from a written
   runbook while the builder verifies `/api/health`, `/api/devices`, and
   transcript content over the API.
5. **Race detector**: `go test -race` inside `nix develop`, wired through a
   repo test script. No CI pipeline is built — none exists today and the
   owner runs the service manually on this box (my call).

## Open risks (builder may escalate)

- **Smart Turn ONNX export for Go** is unproven: HF transformers model → ONNX
  export path exists in principle (optimum), but the linear-head wrapper needs
  hand-checking. Fallback if export fails: LLM-completeness check as the sole
  semantic judge (owner already runs LM Studio), or ship the semantic layer
  Python-side later. Design keeps the judge behind an interface so the
  implementation can swap.
- **openwakeword frontend parity**: mel/STFT parameters must match the Python
  implementation exactly or scores drift; validate by replaying fixture audio
  through both implementations and comparing scores.
- **ONNX speaker model choice** affects parity of `speaker_id` results
  (thresholds won't match resemblyzer exactly); parity target is behavior
  (enroll→identify→match/no-match), not identical embeddings.

## Deliberate deviations from Python behavior (recorded for the owner)

1. No in-process faster-whisper fallback (owner directive; see STT client).
2. Mic failures are surfaced, not swallowed (anti-goal; changes log/status
   behavior, improves it).
3. `capture.post_capture_seconds` removed — utterances end on silence, not on
   a timer.