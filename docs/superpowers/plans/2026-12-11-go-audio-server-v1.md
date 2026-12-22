# Go Audio Server v1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the Python audio server with a Go service that reaches API/behavior parity AND fixes utterance truncation: after the wakeword, capture is VAD-gated (closes after 2 s of trailing silence) instead of a fixed 3 s window, plus an LLM relay endpoint to the local LM Studio.

**Architecture:** Single Go binary (`cmd/audio-server`), packages under `internal/`. UDP + microphone ingestion feed a per-device orchestrator goroutine chain: wakeword scoring (openwakeword ONNX port) → endpointing state machine (Silero VAD ONNX) → single detection worker → voice-ID → remote STT (whisper.cpp box) → events published to an in-process bus consumed by the HTTP API (`/api/*` + `/ws/events`) and terminal monitor. The Python app at `src/audio_server/` is the behavioral oracle — every parity detail below cites it.

**Tech Stack:** Go 1.26 (nixpkgs), `gopkg.in/yaml.v3`, `github.com/gordonklaus/portaudio`, `github.com/yalue/onnxruntime_go`, `github.com/coder/websocket`, stdlib `net/http`. ONNX models: hey_jarvis_v0.1 (copied from the Python venv), silero_vad_16k_op15 (from the official silero-vad 6.3 PyPI wheel), speaker-embedding export (stretch).

**Spec:** `docs/superpowers/specs/2026-12-11-go-rewrite-endpointing-design.md` (approved 2026-12-11; v1 gate = parity + VAD endpointing + LLM relay; Phase 2 semantic layer is OUT of this plan — its config keys are parsed but unused).

## Global Constraints

- **Oracle untouched:** never modify `src/audio_server/`, `tests/`, `pytest.ini`, `conftest.py`, or existing `test_assets/audio/` files. Never touch the user's dirty files (`opencode.json`, `.claude/`, `.opencode/`, `hud-capture.sh`, `watch-status.sh`).
- **Ports fixed:** API `127.0.0.1:8080` (`api.host`/`api.port`), UDP `0.0.0.0:5005` (`udp.host`/`udp.port`). Both apps cannot run at once.
- **Audio invariant:** PCM16LE mono 16000 Hz everywhere; no resampling; wake-word scoring window 1280 samples = 2560 bytes; VAD chunk 512 samples; mic blocksize 512 frames.
- **Ingestion constants (Python parity):** `MIN_PLAUSIBLE_EPOCH = 1_500_000_000.0`, `MAX_FUTURE_SKEW_SECONDS = 300.0`, `STALE_CLAMP_SECONDS = 10.0`; per-device ring buffer `max_packets = 50`; `SO_RCVBUF` request 4 MiB best-effort; `recvfrom(65535)`; 0.5 s recv timeout; UDP device id `udp:<ip>:<port>` per peer; mic device id `microphone`, source_kind `microphone`.
- **Wakeword:** phrase `"Hey Jarvis"`, model `hey_jarvis_v0.1.onnx` (openwakeword 0.4.0), threshold `0.5` validated `(0,1]`, cooldown `2.0`s validated `>=0`, at most one trigger per `Process` call, per-device model instances + buffers, lazy load, `reset()` clears buffers/scores but NOT cooldown.
- **Voice ID:** `speaker_id.accept_threshold = 0.80` validated `(0,1]`; cosine in float32, zero-norm → 0.0; best match via strict `>`; zero enrollments → `(nil, 0.0)` WITHOUT calling the embedder; unknown speaker → `(nil, max(score, 0.0))`.
- **STT:** modes `service_strict | service_with_fallback | mock` (code-level alias: `"local"` → fallback + warning); probe `GET {base}/health` timeout `2.0s`, available = `200 <= status < 400`; request timeout `30.0s`; multipart field name `file`, filename `audio.wav`, part Content-Type `audio/wav`, boundary = 32 hex chars; response text field `"text"`; `FALLBACK_TRANSCRIPT = "[transcription unavailable]"`; normalize = lowercase → drop runes that are not letter/digit/`_`/whitespace (Unicode-aware) → collapse whitespace runs → trim.
- **Endpointing defaults:** pre-roll `1.0s` (32000 B), min speech `250ms`, silence threshold `2.0s`, max utterance `30s`, max wait for speech `10s`, vad threshold `0.5`.
- **Enroll API:** check order 503 → 400 base64 → 400 empty → 409 duplicate → samples → 500 rollback; exact error strings: `"speaker enrollment unavailable"`, `"sample is not valid base64"`, `"sample decodes to empty audio"`, `"speaker '<speaker_id>' already enrolled"` (single quotes!), `"enrollment failed; profile rolled back"`; success `{"success": true, "speaker_id": ..., "sample_count": ...}`.
- **Events:** exactly 12 JSON keys `event_type, timestamp, device_id, wakeword_phrase, wakeword_scores, speaker_id, speaker_confidence, transcription, position_share, location, error, metadata`; timestamps = local ISO-8601 WITHOUT offset, microseconds omitted when zero (Python `datetime.isoformat()`); WS `/ws/events`: text `"ping"` → raw text `"pong"`, broadcast envelope `{"type": "event", "data": {...}}`; detection error string `"detection processing failed for {device_id}: {exc}"`.
- **State:** `recent_events_max = 50`, `recent_errors_max = 20`; `last_detection` pinned only for `wakeword_detected`/`speech_detected`.
- **Network hygiene:** whisper box `http://127.0.0.1:9899` and LM Studio `http://127.0.0.1:1234/v1` (3 slots) — NEVER load-test; relay makes exactly one upstream attempt, no retries; tests never touch the LAN services (in-process mocks only).
- **Go:** module name `audioserver`; `go 1.26`; tests colocated (`foo_test.go`); every task verified with `go test -race ./...` inside `nix develop`; hardware tests gated `RUN_HARDWARE_TESTS=1` (strict-fail when set, skip when unset).
- **Approved deviations from Python behavior:** (1) mic failures are surfaced: after 3 restart attempts (backoff 1s/2s/4s) the store holds `DeviceStatus{device_id:"microphone", ingress_ok:false}` + ERROR log — server keeps running; (2) `audio_level_dbfs` is computed (RMS → `20*log10(rms/32768)`, null when no audio) instead of always null; (3) no in-process whisper fallback engine; (4) 422/404 bodies are simplified `{"error": "..."}` (status parity, not FastAPI `detail` arrays); (5) stt mode `"local"` accepted as fallback alias with warning.
- **Commit trailer:** every commit ends with `Co-Authored-By: Claude Code <noreply@anthropic.com>`. Conventional-commit messages (`feat:`, `test:`, `fix:`, `docs:`, `chore:`).

## Review Focus

Input classes the spec implies that no single task's happy-path tests cover — each is pinned by the named test in the owning task:

1. **Garbage UDP datagrams between good ones** (first 8 bytes decode to an implausible float, odd-length PCM payload, empty datagram) → per the oracle, only empty/prefix-only datagrams are dropped; odd-length and implausible-float datagrams are delivered as raw PCM with `ts=now` (sniff-failure raw path). The receiver loop never crashes or loses subsequent good frames. Pinned in T4 `TestUDP_GarbageDatagrams_DoNotBreakStream`.
2. **Microphone enabled but device missing/errors** → server starts, survives, `/api/devices` shows `microphone` with `ingress_ok:false`, health endpoint unaffected. Pinned in T5 `TestMic_FailureSurfacesNotSwallows` and T15 `TestStartServer_MicFailureKeepsServerUp`.
3. **STT unreachable mid-utterance** → `speech_detected` still published with `"[transcription unavailable]"`, `stt` component status reflects mode (degraded in fallback / error in strict), other devices keep processing. Pinned in T12 `TestOrchestrator_STTUnreachable_DegradesNotBlocks`.
4. **Wakeword false positive with no speech following** → capture cancels at `max_wait_for_speech_seconds`, STT receives ZERO requests. Pinned in T8 `TestMachine_NoSpeech_CancelsWithoutDecode` and T16 `TestReplay_FalsePositive_NoSTTCalls`.
5. **Enroll racing identify** on the same speaker store → no data race, no deadlock under `-race`. Pinned in T10 `TestService_ConcurrentEnrollIdentify_NoRace`.

---

### Task 1: Flake + Go Skeleton + Config

**Files:**
- Modify: `flake.nix` (devShell packages += `pkgs.go`, `pkgs.onnxruntime`; `runtimeLibPath` += `pkgs.lib.getLib pkgs.onnxruntime`; usage echo updated)
- Modify: `.gitignore` (add `models/`, `/result`)
- Create: `go.mod`, `cmd/audio-server/main.go`, `internal/config/config.go`
- Test: `internal/config/config_test.go`

**Interfaces:**
- Consumes: nothing (first task).
- Produces: `config.Config` struct + `config.Load(path string) (*Config, error)` + `config.Defaults() *Config` + `(*Config).Validate() error`. Sub-sections: `WakewordConfig{Backend string; Threshold, CooldownSeconds float64}`, `UDPConfig{Host string; Port int}`, `MicrophoneConfig{Enabled bool; DeviceIndex *int; SampleRate int}`, `SpeakerIDConfig{AcceptThreshold float64}`, `STTConfig{Mode, LocalModel, LocalModelPath *string, ServiceBaseURL string, ProbeTimeoutSeconds float64}`, `APIConfig{Host string; Port int}`, `StateConfig{RecentEventsMax, RecentErrorsMax int}`, `EndpointingConfig{VadModelPath string; VadThreshold float64; MinSpeechMS int; SilenceThresholdSeconds, MaxUtteranceSeconds, MaxWaitForSpeechSeconds, PreRollSeconds float64}`, `SemanticConfig{Enabled bool; SmartTurnModelPath string; SmartTurnThreshold float64; EndKeywords []string; KeywordSilenceSeconds float64; LLMCheckEnabled bool}`, `LLMConfig{Enabled bool; BaseURL, Model string}`. Field names are YAML snake_case via struct tags.

- [ ] **Step 1: Write the failing tests** — table-driven, exact values from Global Constraints: `TestDefaults_MatchPythonOracle` (every default: wake_phrase "Hey Jarvis", wakeword 0.5/2.0, udp 0.0.0.0:5005, mic disabled/nil/16000, accept 0.80, stt mode "service_with_fallback" + base "http://127.0.0.1:9899" + probe 2.0, api 127.0.0.1:8080, state 50/20, endpointing 1.0/0.5/250/2.0/30/10, semantic off, llm off + "http://127.0.0.1:1234/v1"); `TestLoad_DeepMerge` (partial YAML override keeps untouched defaults; non-dict override replaces whole subtree — mirror `_merge_configs` semantics from `src/audio_server/config.py`); `TestLoad_ExplicitMissingPath_Errors` (arg AND `AUDIO_SERVER_CONFIG` env → error); `TestLoad_MissingDefaultPath_UsesDefaults`; `TestValidate_Ranges` (threshold/accept in (0,1], cooldown >= 0, probe > 0, stt mode in {local, service_strict, service_with_fallback, mock}, port ranges, negative durations rejected); `TestLoad_LegacyCapturePostWindow_WarnsAndIgnores` (YAML with `capture: {post_capture_seconds: 5}` loads fine, warning logged).

- [ ] **Step 2: Implement** — edit `flake.nix`; create `go.mod` (`module audioserver`, `go 1.26`); `go get gopkg.in/yaml.v3`; implement `internal/config`: defaults as Go literals, YAML → `map[string]any`, recursive deep-merge (recurse only when both sides are maps), `yaml.Unmarshal` into `Config`, then `Validate()`. Load order: explicit `path` arg → else env `AUDIO_SERVER_CONFIG` → else `"config/config.yaml"`; explicit + missing → error `"config file not found: <path>"`; implicit + missing → defaults. `--microphone` override is applied by main (Task 15), not here. (The RED check for this task is the compile failure before Step 2 — no module exists yet; run `nix develop -c go test ./internal/config/` once after `go.mod` creation and before implementation to watch it fail.)

- [ ] **Step 3: Run tests, verify GREEN** — `nix develop -c go test -race ./internal/config/ -v`. Verify the flake too: `nix develop -c go version` prints go1.26.x and `nix develop -c bash -c 'echo $LD_LIBRARY_PATH'` contains the onnxruntime lib dir.

- [ ] **Step 4: Commit** — `git add flake.nix .gitignore go.mod go.sum cmd internal && git commit -m "feat: Go skeleton, nix devShell with go+onnxruntime, config loader with parity defaults"` + trailer.

---

### Task 2: Domain Types, Events, Bus, Store

**Files:**
- Create: `internal/audio/audio.go`, `internal/events/events.go`, `internal/events/bus.go`, `internal/events/store.go`, `internal/events/iso.go`
- Test: `internal/events/events_test.go`, `internal/events/bus_test.go`, `internal/events/store_test.go`, `internal/audio/audio_test.go`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `audio.Frame{DeviceID string; Timestamp time.Time; PCM16 []byte; SampleRate int; Channels int; SourceKind string}` (field order/names mirror `domain/models.py::AudioFrame`).
  - `events.FormatISO(t time.Time) string` — local time, `"2006-01-02T15:04:05"` + `".%06d"` microseconds ONLY when non-zero, no offset (Python `datetime.isoformat()` parity).
  - `events.Event` struct with the 12 exact JSON keys; pointers for nullable fields (`WakewordPhrase *string`, `SpeakerID *string`, `SpeakerConfidence *float64`, `Transcription *string`, `PositionShare *float64`, `Location *[3]float64`, `Error *string`); `WakewordScores []float64` (nil marshals as `[]`), `Metadata map[string]any` (nil → `{}`); custom `MarshalJSON` using `FormatISO` for `timestamp`.
  - `events.Bus`: `Subscribe(Handler)`, `Unsubscribe(Handler)`, `Publish(Event)`; `type Handler func(Event)`. Semantics: synchronous in subscription order on publishing goroutine; subscriber snapshot at publish start (mid-publish unsubscribe doesn't skip in-flight); subscriber panic/error recovered+logged, never propagates; Subscribe idempotent (dedupe identical handler func).
  - `events.Store` (mutex-protected), constructor `events.NewStore(eventsMax, errorsMax int, startedAt time.Time) *Store`: `StartedAt time.Time`, `UpdateDeviceStatus(DeviceStatus)`, `DeviceStatus{DeviceID, SourceKind string; LastSeen time.Time; AudioLevelDBFS *float64; IngressOK bool; BufferDepthPackets int}`, `AddEvent(Event)`, `AddError(string)`, `SetComponentStatus(name, value string)`, `UpdateWakewordScore(phrase string, score float64)`, `RecentEventsNewestFirst(limit int) []Event` (mirror Python `list(deque)[-limit:]` then reversed — including negative-limit semantics: `limit<0` drops the first `|limit|` entries), `ComponentStatus() map[string]string`, `Devices() []DeviceStatus`, `LastDetection() *Event`, `WakewordScoreboard() map[string]float64`, `RecentErrors() []string`. Bounds: events 50, errors 20 (config-driven via constructor). `AddEvent` pins `LastDetection` only for `wakeword_detected`/`speech_detected`. Snapshot methods return copies.

- [ ] **Step 1: Write the failing tests** — mirror `tests/unit/test_domain_models.py`, `test_event_bus.py`, `test_state_store.py`: exact JSON key set and order-insensitive equality for a fully-populated Event (`json.Unmarshal` into `map[string]any`, compare key sets); `FormatISO` exact strings (`time.Date(2026,12,11,15,20,0,123456000, loc)` → `"2026-12-11T15:20:00.123456"`; zero-micro → no fraction; local offset never appears); bus: order, snapshot semantics (unsub mid-publish via another handler), failing handler contained, idempotent subscribe; store: pinning rule, bounds (newest error last), copies (mutating returned slices doesn't corrupt), `RecentEventsNewestFirst` for limit 0 / 5 / negative / non-int is impossible (typed int — negative only), all-default Event fields (nil pointers, empty scores).

- [ ] **Step 2: Run, verify RED** — `nix develop -c go test ./internal/events/ ./internal/audio/ -v`.

- [ ] **Step 3: Implement** — as specified. For `MarshalJSON`: alias-type trick (`type eventJSON Event`) to avoid recursion, set timestamp as pre-formatted string field then merge.

- [ ] **Step 4: Run, verify GREEN** — `nix develop -c go test -race ./internal/events/ ./internal/audio/`.

- [ ] **Step 5: Commit** — `feat: domain events with ISO timestamp parity, bus, and snapshot store`.

---

### Task 3: Ingestion — Packet Parsing, Ring Buffer, Service

**Files:**
- Create: `internal/ingest/parse.go`, `internal/ingest/buffer.go`, `internal/ingest/service.go`
- Test: `internal/ingest/parse_test.go`, `internal/ingest/buffer_test.go`, `internal/ingest/service_test.go`

**Interfaces:**
- Consumes: `audio.Frame`.
- Produces:
  - `ingest.ParseAudioPacket(data []byte, now time.Time) (devicePayload []byte, ts time.Time, ok bool)` — empty → false; `len>=8`: `math.Float64frombits(binary.LittleEndian.Uint64(data[:8]))`; accept only if `!math.IsInf && !math.IsNaN && ts >= 1_500_000_000.0 && ts <= now+300s`; accepted → strip 8 bytes, empty remainder → false, older than 10s → clamp ts to `now`; sniff failure → whole datagram raw with `ts = now`. Timestamp constructed via `time.Unix(int64(ts), nanos)` in LOCAL time (Python `datetime.fromtimestamp` parity).
  - `ingest.NewAudioBuffer(maxPackets int) *AudioBuffer` — `Add(pcm []byte, ts time.Time)`, `Len() int`, `Recent(n int) [][]byte`, `Clear()`; trims oldest beyond maxPackets; `maxPackets < 1` → error `"max_packets must be >= 1"`.
  - `ingest.Service`: `New(defaultDeviceID string, sampleRate, channels int, maxBufferDepth int) *Service`, `OnFrame(func(audio.Frame))`, `ProcessPacket(data []byte, source, deviceID string)` — resolves `deviceID or default`, parses, appends to per-device buffer (lazy), builds `audio.Frame{SampleRate: 16000, Channels: 1}`, invokes handlers sequentially, each handler panic recovered+logged (`"frame handler failed for device_id=%s"`), ingestion errors logged (`"ingestion failed for device_id=%s"`); `GetBufferDepth(deviceID string) int`.

- [ ] **Step 1: Write the failing tests** — port all 14 assertions from `tests/unit/test_ingestion.py`: raw PCM byte-for-byte; `<d` prefix stripped and used as ts when plausible (build prefix with `binary.LittleEndian.PutUint64` of `math.Float64bits(1700000000.0)`); `1e300` → whole datagram raw (no corruption); stale (>10s) → clamped to now; future beyond now+300 → raw; prefix-only → rejected; empty → rejected; ring bounded/trim/order/clear/recent; per-device isolation (depths 3/2 independent); unknown device depth 0; handler receives normalized Frame; failing handler logged, others still receive.

- [ ] **Step 2: Run, verify RED.**

- [ ] **Step 3: Implement** as specified. Reference oracle: `src/audio_server/services/ingestion.py`.

- [ ] **Step 4: Run, verify GREEN** — `nix develop -c go test -race ./internal/ingest/`.

- [ ] **Step 5: Commit** — `feat: audio packet parsing with float64-epoch sniff, ring buffer, ingestion service`.

---

### Task 4: UDP Adapter

**Files:**
- Create: `internal/ingest/udp.go`
- Test: `internal/ingest/udp_test.go`

**Interfaces:**
- Consumes: `ingest.Service.ProcessPacket`.
- Produces: `ingest.NewUDPServer(host string, port int, svc *Service, deviceID string) *UDPServer` (empty `deviceID` → per-peer `udp:<ip>:<port>`); `(*UDPServer).Start() error` (bind failure → error; double start → error `"adapter already started"`; requests `SO_RCVBUF` 4 MiB best-effort via `syscall` `SetsockoptInt` on the `net UDPConn`'s raw conn, debug-log on failure); `(*UDPServer).BoundPort() int`; `(*UDPServer).Stop() error` (idempotent, closes socket, joins <= 2s). Receive loop: `SetReadDeadline(now+0.5s)`, `ReadFromUDP(make([]byte, 65535))`, timeout → continue, other error → log `"udp receive failed on port %d"` + exit loop (unless stopping). Frames delivered as `source="udp"`.

- [ ] **Step 1: Write the failing tests** — port `tests/integration/test_udp_ingress.py` (5 tests, real sockets on 127.0.0.1, port 0 → ephemeral): byte-identical PCM + `source_kind "udp"` + `device_id` prefix `"udp:127.0.0.1:"` + buffer depth 1; timestamp-prefixed datagram survives the wire (payload intact, ts within 10s); two peers → two device ids, isolated buffers; **burst regression**: handler stalls 1.0s on first frame, sender pushes 120 × 2560 B every 10 ms → all 120 arrive within 10 s (this pins SO_RCVBUF enlargement); `Stop()` idempotent, no frames after stop. Plus Review-Focus test `TestUDP_GarbageDatagrams_DoNotBreakStream`: send empty datagram, odd-length garbage, implausible-float-prefixed garbage, then a good packet → good packet still delivered, server alive.

- [ ] **Step 2: Run, verify RED.**

- [ ] **Step 3: Implement** as specified. Oracle: `src/audio_server/adapters/udp_input.py`.

- [ ] **Step 4: Run, verify GREEN** — burst test included.

- [ ] **Step 5: Commit** — `feat: UDP adapter with 4MiB rcvbuf and burst-survival parity`.

---

### Task 5: Microphone Adapter (Interface + Fake + PortAudio)

**Files:**
- Create: `internal/audio/input.go` (interface + validation), `internal/audio/mic_portaudio.go` (cgo), `internal/audio/mic_fake.go` (test double), `internal/ingest/pump.go` (pump — lives HERE because `audio` must not import `ingest`; `ingest` already imports `audio` for Frame)
- Test: `internal/audio/mic_test.go` (fake-based; portaudio path exercised in T17 hardware)

**Interfaces:**
- Consumes: `audio.Frame`, `ingest.Service`.
- Produces:
  - `audio.Input` interface: `Start(ctx context.Context) error`, `Frames() <-chan Frame`, `Close() error`.
  - `audio.NewFakeMic() *FakeMic` — `InjectFrame(pcm []byte)`, `InjectError(err error)`, records started/stopped; channel buffered 1024.
  - `audio.NewPortAudioMic(deviceIndex *int, sampleRate int) (Input, error)` — blocking `portaudio.ReadStream` in a goroutine, 512-frame blocks, `DeviceID:"microphone"`, `SourceKind:"microphone"`, `Timestamp: time.Now()`; invalid `device_index` (outside `[0, DeviceCount())`) → error (NOT swallowed — approved deviation); `nil` index → default input device. cgo guarded by build: package compiles only when portaudio is present (devShell guarantees it).
  - `ingest.Pump(ctx context.Context, in audio.Input, svc *Service, deviceID string)` — reads channel → `svc.ProcessPacket(pcm, "microphone", deviceID)`.
  - `audio.RestartableMic` wrapper: on stream error, up to 3 restarts with backoff 1s/2s/4s; after exhaustion calls `onGiveUp func()` (wired in T15 to record `ingress_ok:false` device status + ERROR log).

- [ ] **Step 1: Write the failing tests** (fake-based, no hardware): `TestMic_FailureSurfacesNotSwallows` — frame pump delivers normalized frames to service; `InjectError` → RestartableMic retries 3× (fake records restart count via injected sleep hook — make backoff injectable `sleep func(time.Duration)`), then calls `onGiveUp`; `TestValidateDeviceIndex` — pure validation function `validateDeviceIndex(idx int, count int) error` (`-1` → error, `count` → error, `0..count-1` → nil); `Frames()` channel non-nil before Start.

- [ ] **Step 2: Run, verify RED.**

- [ ] **Step 3: Implement.** PortAudio specifics: `portaudio.Initialize()` once, `pa.SampleFormat_SIGNED_16`, `Interleave` true; goroutine loop `portaudio.ReadStream(stream, block)` until stop/close; errors → channel of fatal error or direct restart logic. Keep cgo surface in this ONE file.

- [ ] **Step 4: Run, verify GREEN** — `nix develop -c go test -race ./internal/audio/`.

- [ ] **Step 5: Commit** — `feat: microphone input with blocking portaudio reads and surfaced restart policy`.

---

### Task 6: Model Fetching + Silero VAD Wrapper

**Files:**
- Create: `scripts/fetch_models.sh`, `internal/vad/vad.go`, `internal/vad/silero.go`
- Test: `internal/vad/silero_test.go`

**Interfaces:**
- Consumes: nothing (model files on disk).
- Produces:
  - `scripts/fetch_models.sh` — idempotent; creates `models/`; (a) copies `hey_jarvis_v0.1.onnx` from `.venv/lib/python*/site-packages/openwakeword/resources/models/` (expected size 1271370 B) → `models/wakeword/hey_jarvis_v0.1.onnx`; (b) downloads silero-vad 6.3 wheel (`https://files.pythonhosted.org/packages/45/e4/5b8e7edbd7dd64c56a5f2b6794cef3479a9cf6953cd369386a94e5a45f21/silero_vad-6.3-py3-none-any.whl` — or resolve fresh via `https://pypi.org/pypi/silero-vad/json`), extracts `silero_vad/data/silero_vad_16k_op15.onnx` (1250932 B) → `models/vad/silero_vad.onnx` via python3 `zipfile`; (c) verifies both files exist with expected sizes, prints summary, non-zero exit on any failure.
  - `vad.VAD` interface: `Reset()`, `Process(chunk []int16) (float32, error)` (exactly 512 samples; stateful — carries hidden state; `Reset` clears it), `Close() error`.
  - `vad.NewSilero(modelPath string) (VAD, error)` — `onnxruntime_go` session; on first use inspect input names/shapes and wire accordingly (expected: audio `[1,512]` float32 scaled `/32768`, state `[2,1,64]` float32, optional `sr` int; outputs: probability + new state). Model missing → error naming the path + `"run scripts/fetch_models.sh"`. `endpointing.vad_model_path` config value `""` resolves to `"models/vad/silero_vad.onnx"` at the call site (T15).

- [ ] **Step 1: Write the failing tests** — `TestSilero_SpeechFixtureHighProbability`: skip with clear message if `models/vad/silero_vad.onnx` missing; feed `test_assets/audio/wakeword/speaker_a_positive_01.wav` PCM (strip 44-byte canonical WAV header — fixtures are canonical per `test_audio_fixture_format.py`) in 512-sample chunks: mean probability over middle 2 s > 0.5; `TestSilero_SilenceLowProbability`: 2 s of zero samples → max prob < 0.1; `TestSilero_ResetClearsState`: process speech chunk, Reset, reprocess → probability pattern repeats; `TestNewSilero_MissingModel_Errors`.

- [ ] **Step 2: Run script first** — `bash scripts/fetch_models.sh` (downloads wheel; verify sizes printed), then `nix develop -c go test ./internal/vad/ -v` → RED (not implemented).

- [ ] **Step 3: Implement** VAD wrapper. If the 16k_op15 export's signature differs from expected, adapt wiring in `silero.go` (keep interface stable) — the smoke tests are the contract.

- [ ] **Step 4: Run, verify GREEN.**

- [ ] **Step 5: Commit** — `feat: Silero VAD wrapper with model fetch script`.

---

### Task 7: Wakeword Port (Mel Frontend + ONNX Scorer + Parity Harness)

**Files:**
- Create: `internal/wakeword/features.go`, `internal/wakeword/wakeword.go`, `scripts/dump_wakeword_scores.py`
- Test: `internal/wakeword/wakeword_test.go`, `internal/wakeword/parity_test.go`

**Interfaces:**
- Consumes: `models/wakeword/hey_jarvis_v0.1.onnx` (T6 script).
- Produces:
  - `wakeword.Result{Phrase string; Score float64; Triggered bool}`.
  - `wakeword.New(modelPath, phrase string, threshold, cooldownSeconds float64, clock func() time.Time) (*Scorer, error)` — lazy model load per device on first scored chunk; `(*Scorer).Process(pcm []byte, deviceID string) (Result, error)` — buffers bytes per device, consumes full 2560-byte windows, `Score = max(prediction)` of latest window (0.0 if none full), `Triggered = Score >= threshold && cooldown elapsed` (at most one trigger per call; per-device cooldown map); `(*Scorer).Reset(deviceID string)` (buffers+scores cleared, cooldown kept); `(*Scorer).CurrentScore(deviceID string) float64` (0.0 unknown); model-load failure → returned error (caller maps to component status — T15).
  - `wakeword/features.go`: mel frontend ported EXACTLY from `.venv/lib/python*/site-packages/openwakeword/features.py` (read it — do not guess: n_fft, hop, win, n_mels, log-mel scaling, normalization, and the model's expected input layout from `openwakeword/model.py`: per-sample feature extraction into the ONNX input shape).
  - `scripts/dump_wakeword_scores.py` — runs the real openwakeword `Model` over each fixture in 2560-B windows, writes `internal/wakeword/testdata/parity_scores.json`: `{"fixtures": {"<name>": {"chunks": [{"score": f}, ...], "max_score": f}}, "threshold": 0.5}`. Run it once and COMMIT the JSON (small).

- [ ] **Step 1: Write the failing tests** — port `tests/unit/test_wakeword.py` logic with a FAKE scorer seam where ML isn't the subject: windowing (1000 B + 1560 B buffered, no score until 2560 B; sub-chunk retention), per-device isolation (device b triggers on its audio, device a silence never triggers), cooldown (second trigger suppressed within cooldown even after Reset; fires after cooldown; per-device independence), threshold/cooldown validation `(0,1]` / `>=0`, missing model → error, result Score in [0,1]. PLUS parity test (skipped if JSON or model missing): for each fixture, replay identical chunks through the Go scorer, assert `|goScore - pyScore| <= 0.02` per window and identical trigger behavior at threshold 0.5 (positives trigger, `speaker_b_negative_01` never).

- [ ] **Step 2: Run `python3 scripts/dump_wakeword_scores.py`** (uses `.venv/bin/python` with openwakeword installed) → JSON committed. Then `nix develop -c go test ./internal/wakeword/ -v` → RED.

- [ ] **Step 3: Implement.** This is the riskiest port (spec open-risk: frontend parity). If tolerance 0.02 is unreachable, investigate: mel filter normalization (`librosa`-style slaney vs htk), frame stacking, int16→float scaling, ONNX input dim order. **Escalate to the controller if unresolvable after honest effort — do not paper over with a loose tolerance.**

- [ ] **Step 4: Run, verify GREEN.**

- [ ] **Step 5: Commit** — `feat: openwakeword mel frontend + scorer port with score-parity harness`.

---

### Task 8: Endpointing State Machine (the core fix)

**Files:**
- Create: `internal/endpoint/endpoint.go`
- Test: `internal/endpoint/endpoint_test.go`

**Interfaces:**
- Consumes: nothing (pure logic; VAD probabilities fed in).
- Produces:
  - `endpoint.Config{PreRollSeconds float64; MinSpeechMS int; SilenceThresholdSeconds float64; MaxUtteranceSeconds float64; MaxWaitForSpeechSeconds float64; VadThreshold float32; SampleRate int}`.
  - `endpoint.Utterance{DeviceID string; TriggeredAt time.Time; WakewordScore float64; PreAudio []byte; PostAudio []byte; FinalizedBy string}` (`FinalizedBy`: `"silence"` | `"cap"`).
  - `endpoint.Outcome{Closed *Utterance; Cancelled bool}` (zero value = nothing).
  - `endpoint.New(cfg Config) *Machine`; `(*Machine).Trigger(deviceID string, score float64, ts time.Time)`; `(*Machine).Add(deviceID string, pcm []byte, ts time.Time, speechProb float32) Outcome` — one call per 512-sample chunk (1024 B); when idle, `pcm` rotates the per-device pre-roll ring (kept newest `PreRollSeconds*SampleRate*2` bytes); on Trigger, pre-roll snapshot freezes and capture starts (post-trigger audio accumulates, including pre-speech-start audio — parity with Python's post window semantics); when capturing, VAD timing: `speechActive = speechProb >= VadThreshold`; `speechStarted` once a continuous speech run >= MinSpeechMS; close when `speechStarted && continuous silence run >= SilenceThresholdSeconds` → Outcome{Closed, FinalizedBy "silence"} with `PostAudio` = all post-trigger bytes, `PreAudio` = frozen pre-roll; Cancelled (no decode) when no `speechStarted` and capture age >= MaxWaitForSpeechSeconds; force-close `FinalizedBy "cap"` at utterance audio >= MaxUtteranceSeconds; a second Trigger during capture restarts accumulation (clears post buffer, updates TriggeredAt/Score, keeps frozen pre-roll — Python parity); devices fully isolated; after close/cancel, frames flow back to pre-roll rotation.
  - VAD-error semantics: `Add` with a NaN prob or an error-flagged chunk → buffer the audio, skip timing update (cap still bounds). Represent via `speechProb = math.NaN()` sentinel.

- [ ] **Step 1: Write the failing tests** — synthetic timelines (helper builds chunk sequences with explicit `time.Time` + probs):
  1. `TestMachine_CloseAfterTrailingSilence` — speech 1s + silence 2.0s → Closed at the chunk where silence run crosses 2.0s; PostAudio contains all post-trigger bytes; PreAudio == exactly the frozen ring (feed 1.5s idle audio first → PreAudio == last 1.0s = 32000 B).
  2. `TestMachine_ShortBlipDoesNotStartTimer` — 200ms speech blip (< 250ms) then silence → NO close (speechStarted never true); capture eventually cancels.
  3. `TestMachine_NoSpeech_CancelsWithoutDecode` — Review-Focus #4: 10s of silence after trigger → Cancelled, `Closed == nil`, zero bytes emitted to STT.
  4. `TestMachine_MaxUtteranceForceClose` — 30s continuous speech → Closed with FinalizedBy `"cap"`.
  5. `TestMachine_RetriggerRestarts` — trigger, 1s speech, re-trigger, 1s speech + 2.0s silence → single Close with TriggeredAt == second trigger time, PostAudio == post-second-trigger only, PreAudio == original frozen ring.
  6. `TestMachine_DeviceIsolation` — device b activity never closes/cancels device a.
  7. `TestMachine_NaNProbSkipsTiming` — NaN chunks buffered, silence timer not advanced by them, close still happens on real silence run.
  8. `TestMachine_LongUtteranceNotTruncated` — THE BUG FIX: speech chunks spanning 8s + 2.1s silence → Closed PostAudio length ≈ 10.1s × 32000 B (≥ 320000), NOT 96000.

- [ ] **Step 2: Run, verify RED** — `nix develop -c go test ./internal/endpoint/ -v`.

- [ ] **Step 3: Implement** as a pure state machine (no I/O, no ONNX): per-device state struct, byte-accurate ring for pre-roll, run-length counters for speech/silence.

- [ ] **Step 4: Run, verify GREEN.**

- [ ] **Step 5: Commit** — `feat: VAD-gated endpointing state machine replacing fixed 3s window`.

---

### Task 9: STT Client

**Files:**
- Create: `internal/stt/stt.go`, `internal/stt/wav.go`, `internal/stt/normalize.go`, `internal/stt/mock_test_server.go` (test-only mock in a `testing`-friendly file or `internal/stt/mockserver/` package)
- Test: `internal/stt/stt_test.go`, `internal/stt/wav_test.go`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `stt.Mode` constants `ModeStrict = "service_strict"`, `ModeFallback = "service_with_fallback"`, `ModeMock = "mock"`; `"local"` normalized to fallback by config layer (T1) or here with warning.
  - `stt.ServiceStatus{Available bool; Mode string; LastCheck time.Time; Error string}`.
  - `stt.New(mode string, baseURL string, probeTimeout, requestTimeout time.Duration) (*Service, error)` — unknown mode → error; `"local"` → warn `"stt mode 'local' is not supported; using service_with_fallback"` and treat as fallback (the ONLY place the alias resolves — config just validates membership).
  - `(*Service).CheckAvailable() (stt.ServiceStatus, error)` — `GET {baseURL}/health` with probeTimeout; `Available = 200 <= code < 400`; transport error → `Available false` + Error string (never panics).
  - `(*Service).Transcribe(pcm []byte) (string, error)` — strict/mock: probe first, unreachable → error `"stt service unreachable at <base>"`; fallback: unreachable OR request failure → `(FallbackTranscript, nil)`; success path: `PCM16ToWAV` → multipart POST `/v1/audio/transcriptions` (30s timeout) → parse JSON `"text"` → `NormalizeText`; missing `"text"` → error log + FallbackTranscript (parity); transport/JSON failure in fallback → FallbackTranscript, in strict → error.
  - `stt.FallbackTranscript = "[transcription unavailable]"`.
  - `stt.PCM16ToWAV(pcm []byte, sampleRate, channels int) []byte` — canonical 44-byte RIFF/WAVE header, format tag 1, 16-bit (Python `wave` module byte-parity).
  - `stt.NormalizeText(s string) string` — Unicode-aware per Global Constraints.
  - `stt.NewMockServer(defaultText string) *httptest-like` — mirrors Python `MockSTTServer`: `/health` → 200 `{"status":"ok","model":"mock-whisper"}`; `POST /v1/audio/transcriptions` → 200 `{"text": <by filename, default defaultText>, "task":"transcribe"}`; records `RequestCount`, `LastContentType`, `LastWAVBytes`. Expose as a real `httptest.Server` wrapper for reuse by T12/T16.

- [ ] **Step 1: Write the failing tests** — port `tests/unit/test_whisper_service.py` (11) + `tests/integration/test_mock_stt_service.py` (5) + `test_stt_service_discovery.py` probe-timeout parts (no LAN!): WAV header bytes (RIFF....WAVEfmt tag 1, channels, 16000, byteRate 32000, blockAlign 2, bits 16, data size == len(pcm), PCM tail identical); multipart: server-decoded file part starts `b"RIFF"` and ends with raw PCM; `Content-Type` starts `multipart/form-data; boundary=`; boundary is 32 hex chars; normalize (`"Hi, there! It's me..."` → `"hi there its me"`, whitespace collapse, Unicode punctuation); mode dispatch: strict unreachable → error containing `"stt service unreachable at"`; fallback unreachable → FallbackTranscript; fallback request-500 → FallbackTranscript; mock routes through same HTTP path; probe timeout bounded (silent listener: returns within 2× probeTimeout); `CheckAvailable` true against mock.

- [ ] **Step 2: Run, verify RED.**

- [ ] **Step 3: Implement.** Multipart via `mime/multipart` writer (boundary: `hex.EncodeToString(crypto/rand 16 bytes)`); file part headers `FormName:"file"`, `FileName:"audio.wav"`, `Header(contentType)=audio/wav`.

- [ ] **Step 4: Run, verify GREEN** — `nix develop -c go test -race ./internal/stt/`.

- [ ] **Step 5: Commit** — `feat: whisper.cpp STT client with health probe, mock server, and fallback label`.

---

### Task 10: Voice ID

**Files:**
- Create: `internal/voiceid/voiceid.go`, `scripts/export_speaker_model.py` (stretch step below), `internal/voiceid/onnx_embedder.go` (stretch)
- Test: `internal/voiceid/voiceid_test.go`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `voiceid.Embedder func(pcm []byte) ([]float32, error)` — nil embedder = "not wired" (API returns 503 path).
  - `voiceid.Profile{ID string; Name *string; CreatedAt time.Time; Embeddings [][]float32}`.
  - `voiceid.New(embedder Embedder, acceptThreshold float64) *Service` (mutex-guarded); `Enroll(id string, name *string) bool` (false if exists); `AddSample(id string, pcm []byte) (bool, error)` (false unknown; error on empty pcm `"cannot embed an empty audio sample"` or embedder failure); `Identify(pcm []byte, thresholdOverride *float64) (id *string, score float64, err error)` — zero enrollments → `(nil, 0.0, nil)` WITHOUT calling embedder; cosine float32 (zero-norm → 0.0); best via strict `>`; `score >= threshold` → (id, score); else `(nil, max(score, 0.0), nil)`; `List() []SpeakerInfo{ID string; Name *string; SampleCount int; CreatedAt time.Time}`; `Remove(id string) bool`.
  - `voiceid.CosineSimilarity(a, b []float32) float64` (exported for tests).

- [ ] **Step 1: Write the failing tests** — mirror `tests/unit/test_voice_id.py` (10) with the deterministic injected-embedder pattern: byte-keyed `TABLE map[string][][]float32` with pinned 3-D "voices" (a1/a2 near-identical, b orthogonal, unknown orthogonal): multi-sample enrollment mean embedding; duplicate → false; unknown sample → false; remove idempotent-false; match ≥ 0.80; unknown → (nil, < 0.80, negative floored to 0); no speakers → (nil, 0.0) with embedder-call counter == 0; threshold override honored; 0.99999 rejects; List JSON-serializable with required keys; empty pcm → error. PLUS Review-Focus #5: `TestService_ConcurrentEnrollIdentify_NoRace` — 8 goroutines enrolling/removing while 8 identify, run under `-race`.

- [ ] **Step 2: Run, verify RED.**

- [ ] **Step 3: Implement.**

- [ ] **Step 4 (STRETCH — optional, escalate on failure): ONNX embedder.** `scripts/export_speaker_model.py`: uses `.venv` (torch already present via resemblyzer deps — verify; if torch missing, `uv pip install torch --index-url https://download.pytorch.org/whl/cpu`), loads `resemblyzer.VoiceEncoder`, exports `embed_utterance` path to ONNX (`models/speaker/resemblyzer.onnx`, input `[1, N]` float32 waveform/32768 — pad/truncate N to 8s = 128000 samples, output embedding). Go: `onnx_embedder.go` implements `Embedder` (CPU session, lazy). Parity smoke test (skip if model missing): enroll speaker_a fixtures → holdout matches ≥ 0.80 OR recalibrate threshold within (0.5, 0.95] and document; behavior parity is the target, not identical scores (spec). **If export fails: ship with nil embedder (503 path), record the escalation — do NOT block the plan.**

- [ ] **Step 5: Run tests + commit** — `feat: voice-id service with injected embedder seam` (+ `feat: ONNX speaker embedder export` if stretch landed).

---

### Task 11: LLM Relay

**Files:**
- Create: `internal/llmrelay/relay.go`
- Test: `internal/llmrelay/relay_test.go`

**Interfaces:**
- Consumes: `config.LLMConfig`.
- Produces: `llmrelay.Handler(cfg config.LLMConfig, client *http.Client) http.HandlerFunc` — mounted at `POST /api/llm/chat` (T13); `cfg.Enabled == false` → 503 `{"error": "llm relay disabled"}`. Request JSON: `{"text": string (required), "system"?: string, "history"?: [{"role": string, "content": string}], "stream"?: bool (default true)}`; invalid JSON / missing text → 400 `{"error": "..."}`. Upstream: `POST {BaseURL}/chat/completions` with `{"model": cfg.Model (omit if empty), "messages": [...], "stream": bool}`; EXACTLY ONE attempt, no retries, 120s timeout. Stream mode: relay upstream bytes chunk-by-chunk with `http.Flusher` per read (SSE passthrough, status passthrough). Non-stream: passthrough status+body. Upstream error: 502 `{"error": "llm upstream error: <status or err>"}`.

- [ ] **Step 1: Write the failing tests** — httptest upstream: (a) disabled → 503 + exact body; (b) streaming relay: upstream emits 3 SSE chunks with flushes → client receives all 3 in order as they arrive (assert via channel timing, not just final body); (c) non-stream passthrough body/status; (d) upstream 500 → 502 + error body, upstream hit EXACTLY once (counter); (e) malformed request → 400; (f) history/system forwarded into messages array (upstream-decoded assertion).

- [ ] **Step 2: Run, verify RED.**

- [ ] **Step 3: Implement.**

- [ ] **Step 4: Run, verify GREEN** — `nix develop -c go test -race ./internal/llmrelay/`.

- [ ] **Step 5: Commit** — `feat: LLM relay endpoint proxying to local LM Studio with SSE streaming`.

---

### Task 12: Orchestrator

**Files:**
- Create: `internal/orchestrator/orchestrator.go`
- Test: `internal/orchestrator/orchestrator_test.go`

**Interfaces:**
- Consumes: `audio.Frame`, `events.Store/Bus/Event`, `wakeword.Scorer`, `vad.VAD` (factory seam), `endpoint.Machine`, `stt.Service` (interface seam), `voiceid.Service` (interface seam).
- Produces:
  - `orchestrator.Config{Phrase string; WakewordThreshold float64; Cooldown time.Duration; Endpoint endpoint.Config; SpeakerThreshold float64}`.
  - Seams (interfaces so tests inject fakes): `type WakeWordProcessor interface { Process(pcm []byte, deviceID string) (wakeword.Result, error) }`, `type VADFactory func() (vad.VAD, error)`, `type Transcriber interface { Transcribe(pcm []byte) (string, error) }`, `type Identifier interface { Identify(pcm []byte, threshold *float64) (*string, float64, error) }` (structural match with `voiceid.Service`; nil = not wired → speaker fields null).
  - `orchestrator.New(cfg Config, store *events.Store, bus *events.Bus, ww WakeWordProcessor, vadFactory VADFactory, tr Transcriber, vid Identifier, depthFn func(deviceID string) int) *Orchestrator` — `cfg.Endpoint` IS the endpoint config (no separate parameter); `vid == nil` → speaker fields null; `(*Orchestrator).OnFrame(f audio.Frame)` — registered as the ingestion handler; per-device goroutine with buffered frame channel (1024); channel overflow → drop + counter + ERROR log (surfacing, never blocks the UDP receiver); `(*Orchestrator).Shutdown()` (drains, closes VADs, worker join).
  - Per-frame pipeline (Python order parity): 1) `store.UpdateDeviceStatus` (LastSeen = frame.Timestamp, BufferDepth from `depthFn`), 2) wakeword Process → error: `store.SetComponentStatus("wakeword", "error")` + log, 3) `store.UpdateWakewordScore(phrase, score)`, 4) endpoint Add (VAD per device created lazily at capture start via factory; 512-sample rechunking with carry-over), 5) Trigger → `capture`-equivalent machine state + publish `wakeword_detected` (Timestamp = FRAME ts, scores `[score]`), 6) Outcome.Closed → submit to SINGLE detection worker goroutine: identify (if vid non-nil) → transcribe → publish `speech_detected` (Timestamp = now, metadata `{"pre_audio_bytes": len(Pre), "post_audio_bytes": len(Post), "triggered_at": FormatISO(TriggeredAt)}`); worker error → `detection_error` event + `store.AddError("detection processing failed for <device>: <err>")`. Transcribe error in fallback mode never errors (returns label) — strict-mode error → detection_error path.

- [ ] **Step 1: Write the failing tests** — mirror `tests/integration/test_orchestrator_flow.py` (4) with fakes: fake WakeWordProcessor (scripted results), fake VADFactory (synthetic prob timeline generator), recording Transcriber/Identifier:
  1. Positive flow: scripted wakeword trigger on fixture-like audio → `wakeword_detected` then `speech_detected` (order asserted); call order identify BEFORE transcribe (recording slice); final event fields (device, phrase, scores, metadata keys/types).
  2. Negative: no trigger → zero events, device still recorded in store.
  3. Identifier raising → `detection_error` with device_id + message, store.RecentErrors contains exact string, wakeword event still published.
  4. Review-Focus #3 `TestOrchestrator_STTUnreachable_DegradesNotBlocks`: strict-mode Transcriber erroring → detection_error; fallback Transcriber returning label → speech_detected WITH `"[transcription unavailable]"`; device B events still flow while device A errors.
  5. `TestOrchestrator_ChannelOverflow_CountsDrops`: fill channel (slow worker), push beyond 1024 → drops counted + logged, receiver never blocked (assert push returns promptly).

- [ ] **Step 2: Run, verify RED.**

- [ ] **Step 3: Implement.** Rechunking helper: accumulate frame PCM, emit whole 1024-byte chunks to VAD+machine, carry remainder (shared helper with wakeword windowing pattern — keep separate, they use different sizes: 2560 vs 1024).

- [ ] **Step 4: Run, verify GREEN** — `nix develop -c go test -race ./internal/orchestrator/`.

- [ ] **Step 5: Commit** — `feat: orchestrator wiring wakeword, endpointing, and detection pipeline`.

---

### Task 13: API Server + WebSocket

**Files:**
- Create: `internal/api/server.go`, `internal/api/handlers.go`, `internal/api/ws.go`
- Test: `internal/api/api_test.go`, `internal/api/ws_test.go`

**Interfaces:**
- Consumes: `events.Store/Bus/Event/FormatISO`, `voiceid.Service`, `stt.ServiceStatus` provider, `llmrelay.Handler`.
- Produces: `api.Deps{Store *events.Store; Bus *events.Bus; VoiceID *voiceid.Service; STTMode string; STTAvailable func() bool; LLM http.Handler; LLMDeps wired}`; `api.NewRouter(deps Deps) http.Handler` (stdlib `http.ServeMux`). Routes + exact behavior (all from the contract extraction):
  - `GET /api/health` → 200 `{"status":..., "started_at": FormatISO, "components": {"udp","wakeword","stt"} (unreported default "ok"), "stt_mode": deps.STTMode or "local" if stt nil, "stt_service_available": bool}`; status aggregation: any "error" → "error", else any "degraded" → "degraded", else "ok".
  - `GET /api/devices` → `{"devices": [...]}` with the 6 fields (`last_seen` FormatISO, `audio_level_dbfs` float|null, defaults: null/true/0).
  - `GET /api/speakers` → `{"speakers": [{speaker_id, name, sample_count, created_at}]}`; nil VoiceID → `{"speakers": []}`.
  - `POST /api/enroll` → check order 503 (nil VoiceID, `"speaker enrollment unavailable"`) → decode body (invalid JSON → 422 `{"error": "invalid JSON body"}` — approved deviation) → missing/empty speaker_id → 422 `{"error": "speaker_id is required"}` → strict base64 decode each sample (`base64.StdEncoding` with padding validation; failure → 400 `"sample is not valid base64"`) → any decoded sample empty → 400 `"sample decodes to empty audio"` (NO profile created) → duplicate → 409 `"speaker '<id>' already enrolled"` → Enroll + AddSample each (mid-failure → Remove rollback + 500 `"enrollment failed; profile rolled back"`) → 200 `{"success": true, "speaker_id": ..., "sample_count": len(samples)}`.
  - `GET /api/events/history?limit=N` → default 50; non-int → 422; `{"events": [...]}` newest-first with Python negative-limit semantics (T2 Store method).
  - `WS /ws/events` (`github.com/coder/websocket`): accept; per-conn send channel (buffered 256, overflow → drop + log, never block bus); text exactly `"ping"` → write raw text `"pong"`; other text ignored; events broadcast as `{"type": "event", "data": <Event>}` JSON text frames; unsubscribe on disconnect (publish after disconnect = silent no-op).
  - `POST /api/llm/chat` → `deps.LLM` when non-nil, else route absent (404).
  - Unknown paths → 404 `{"error": "not found"}`.
  - All JSON via `events.Event.MarshalJSON` (timestamp parity).

- [ ] **Step 1: Write the failing tests** — mirror `tests/contracts/test_api_contracts.py` (19) + `tests/integration/test_websocket_events.py` (4), adapted to `httptest.Server` + `coder/websocket` dialer: every enroll status/string/order case (incl. empty-sample → 400 AND no profile created, mid-enroll failure → rollback asserted via recording fake VoiceID); health aggregation table (ok/degraded/error combos, stt nil defaults); devices shape + defaults; history ordering + limit 0 + negative + non-int 422; speakers with nil VoiceID; WS ping/pong raw text (NOT JSON), envelope exact 12 keys, order preserved, disconnect → subsequent publish no-op (no panic, no goroutine leak — goroutine count before/after).

- [ ] **Step 2: Run, verify RED.**

- [ ] **Step 3: Implement.**

- [ ] **Step 4: Run, verify GREEN** — `nix develop -c go test -race ./internal/api/`.

- [ ] **Step 5: Commit** — `feat: HTTP API and WebSocket event stream with contract parity`.

---

### Task 14: Terminal Monitor

**Files:**
- Create: `internal/monitor/monitor.go`
- Test: `internal/monitor/monitor_test.go`

**Interfaces:**
- Consumes: `events.Store/Bus`, `io.Writer`.
- Produces: `monitor.New(store *events.Store, bus *events.Bus, sttMode string, sttAvailable func() bool, w io.Writer, renderInterval time.Duration) *Monitor`; `Start()` (goroutine: `for { select stop → return; wait interval → write(RenderSnapshot()+"\n") }` — first render at +interval, Python parity); `Stop()` (join ≤ 2s); `LogEvent(e events.Event)` (bus subscriber: `"EVENT <event_line>\n"`; render format per the extraction: width-60 `=` rules, header `"AUDIO MONITORING BENCHMARK - STATUS"`, `Started:`, component markers `OK/!!/XX/??"`, `STT Backend: mode=... service=available|unavailable|unknown`, device lines `{id} ({source}) ingress={ok|DOWN} audio={%.1f dBFS|n/a} buffered={n} last_seen={15:04:05}`, Latest Detection block (Type/Time/Device/Wake phrase/Speaker/Transcript>80→[:77]+"..."/Error, only-when-set fields), Wakeword Scores `{phrase}: {%.2f} [{#*clamp(int(score*20),0,20)}]`, Recent Events last-5 oldest→newest `{- HH:MM:SS} {type} device={id} speaker={id|" -"} transcript={t|" -"}[ error={e}]`, Recent Errors last-5); ALL rendering panics recovered (never breaks the server); `LogEvent` never raises on arbitrary payloads.

- [ ] **Step 1: Write the failing tests** — mirror `tests/unit/test_terminal_monitor.py` (15) + `tests/integration/test_monitor_outputs.py` (2) with `bytes.Buffer` writer: snapshot contains every signal (mode, "degraded", device id, "-9.5" dBFS formatting, score "0.91", speaker, transcript, "unavailable", event type, error text); header/rules/width; transcript truncation at 80; scoreboard bar clamping (score 1.5 → 20 '#', -0.2 → 0); empty-state lines ("(none reported)", "(no devices)", "(none)"); periodic refresh without TTY, Stop halts (no further writes — count writes, wait, count again); LogEvent writes EVENT line; LogEvent on garbage payload never panics; subscriber exceptions contained (bus-level already tested — here: writer that panics on Write → server survives). Use Go layout strings in assertions: times render as `15:04:05` (`t.Format("15:04:05")`), component markers are exactly `OK`, `!!`, `XX`, `??`.

- [ ] **Step 2: Run, verify RED.**

- [ ] **Step 3: Implement.**

- [ ] **Step 4: Run, verify GREEN** — `nix develop -c go test -race ./internal/monitor/`.

- [ ] **Step 5: Commit** — `feat: terminal monitor with snapshot and event-line parity`.

---

### Task 15: Server Assembly + main

**Files:**
- Create: `cmd/audio-server/main.go` (complete), `internal/server/server.go`
- Test: `internal/server/server_test.go`

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `server.Server{Cfg *config.Config; Store *events.Store; Bus *events.Bus; Ingestion *ingest.Service; UDP *ingest.UDPServer; Mic audio.Input; MicEnabled bool; Orch *orchestrator.Orchestrator; Mon *monitor.Monitor; HTTP *http.Server}`.
  - `server.Build(cfg *config.Config) (*Server, error)` — NO sockets, NO model loads (lazy parity): store/bus/ingestion/orchestrator (real wakeword scorer + silero VAD factory + stt service + voiceid per config; VoiceID nil unless T10 stretch landed with model present), api router, monitor (interval 1s).
  - `server.Start(monitorEnabled bool) error` — Python order: 1) STT probe once → component `"stt"` = `"ok"` | `"degraded"` (fallback mode only) | `"error"`; 2) `SetComponentStatus("wakeword", "ok")`; 3) UDP `Start()` — bind error → fatal `"failed to bind UDP <host>:<port>"`; 4) mic if enabled: `NewPortAudioMic` + RestartableMic(3 attempts, 1/2/4s) + giveUp → `store.UpdateDeviceStatus(DeviceStatus{device_id:"microphone", source_kind:"microphone", ingress_ok:false, LastSeen: now})` + ERROR log (approved deviation); mic start failure NEVER kills the server; 5) `ingest.Pump(ctx, mic, ingestion, "microphone")`; 6) monitor Start if enabled.
  - `server.Serve()` — `http.Server{Addr: api.host:api.port}` ListenAndServe; bind error fatal.
  - `server.Shutdown()` — Python order: mic stop → udp stop → monitor stop → orchestrator shutdown → http graceful.
  - `main`: flags `--config`, `--no-monitor`, `--microphone` (forces `MicEnabled` + config `microphone.enabled=true` AFTER load); `logging` → `log/slog` text handler format `2026/12/11 15:20:05 LEVEL name: message`-equivalent (Go default slog is fine — document the mapping, exact Python format not required); SIGINT/SIGTERM → graceful Shutdown; `--help` exits 0.
  - `scripts/test.sh` — `#!/usr/bin/env bash; set -e; cd repo root; go test -race ./...` (+ prints reminder that hardware tests need `RUN_HARDWARE_TESTS=1 nix develop -c go test -tags=hardware ./...` — actual gating in T17).

- [ ] **Step 1: Write the failing tests** — mirror `tests/unit/test_main_entrypoint.py` (11): `Build` with mock-stt config → health shows `stt_service_available:false` before probe, `stt_mode` matches; component statuses per mode after simulated probe (fake probe func seam: strict+fail → "error", fallback+fail → "degraded", fallback+ok → "ok"); `--microphone` flag override test (config disabled + flag → MicEnabled true); missing explicit config → non-zero exit + message; `Build` never dials network/models (assert: build with unreachable base URL succeeds); shutdown order recorded (fake components recording calls: mic→udp→monitor→orch); Review-Focus #2 `TestStartServer_MicFailureKeepsServerUp` (fake mic whose Start always errors: StartServer succeeds, store holds `DeviceStatus{device_id:"microphone", ingress_ok:false}`, `/api/health` unaffected, restart attempts == 3).

- [ ] **Step 2: Run, verify RED.**

- [ ] **Step 3: Implement.**

- [ ] **Step 4: Run, verify GREEN** — full suite: `nix develop -c bash scripts/test.sh`.

- [ ] **Step 5: Commit** — `feat: server assembly, startup/shutdown order, and main entrypoint`.

---

### Task 16: Parity Harness — Long-Utterance Fixture + Replay E2E

**Files:**
- Create: `scripts/make_long_fixture.py`, `test_assets/endpointing/speaker_a_long_01.wav` (GENERATED — outside the Python manifest dir so the oracle suite stays green), `internal/e2e/replay_test.go`, `docs/PARITY.md`
- Test: `internal/e2e/replay_test.go`

**Interfaces:**
- Consumes: full server stack (T15), mock STT (T9), real wakeword+VAD+endpoint (T6/T7), fixtures.
- Produces: the acceptance proof + parity checklist doc.

- [ ] **Step 1: Generate the long fixture** — `scripts/make_long_fixture.py` (stdlib `wave` only): concatenate `test_assets/audio/wakeword/speaker_a_positive_01.wav` (4.282 s, contains "Hey Jarvis...") + ≤0.3 s synthesized silence + `test_assets/audio/speakers/enrollment/speaker_a_enroll_01.wav` trimmed/padded so the GAP between speech segments is < 2.0 s (VAD must bridge it) — inspect actual end-padding of the positive clip first and choose the join so total continuous-speech-within-2s-gaps span is ≥ 8 s; write canonical 16 kHz mono PCM16 WAV to `test_assets/endpointing/speaker_a_long_01.wav`; print duration. DO NOT touch `test_assets/audio/manifest.yaml` (Python oracle pins 15 fixtures).

- [ ] **Step 2: Write the failing replay tests** — `internal/e2e/replay_test.go`, build the REAL server (Build + Start with stt pointed at `stt.NewMockServer("mock transcript")`, mic disabled, monitor off):
  1. `TestReplay_LongUtterance_NotTruncated` — THE ACCEPTANCE TEST: send the long fixture via UDP (sender binds its own port → device id `udp:127.0.0.1:<port>`) in 2560-B chunks every 10 ms; await `speech_detected` (≤ 30 s); assert: `wakeword_detected` strictly precedes it; `metadata.post_audio_bytes >= 8*32000` (≥ 256000 — the old fixed window capped at 96000); `metadata.pre_audio_bytes == 32000`; `transcription == "mock transcript"`; `speaker_id == nil` (nobody enrolled); store device recorded with source_kind "udp", ingress_ok true; total events == 2.
  2. `TestReplay_FalsePositive_NoSTTCalls` — Review-Focus #4, orchestrator-level (T12 seams, real endpoint machine): scripted WakeWordProcessor that triggers on the first frame of device `"udp:1.2.3.4:5"`, VADFactory returning an all-zero-probability silent VAD, real `endpoint.Machine` with `MaxWaitForSpeechSeconds: 2`, recording Transcriber → feed ~3 s of zero PCM → assert: `wakeword_detected` published, machine Cancelled (no `speech_detected` event), `Transcriber.Calls == 0`.
  3. `TestReplay_BurstParity` — the T4 burst scenario through the FULL stack (120 × 2560 B @ 10 ms with a 1 s stall injected at the detection worker) → all frames processed, zero drops counted.

- [ ] **Step 3: Run, verify RED then GREEN** — `nix develop -c go test -race ./internal/e2e/ -v -timeout 120s`. (Runtime ~15-30 s; that's expected — it loads real ONNX models.)

- [ ] **Step 4: Write `docs/PARITY.md`** — table mapping every Python test category/file (~234 tests, from `tests/`) to its Go counterpart with status (ported / adapted / deliberately-not-ported + reason, e.g. local-whisper fallback tests → deviation #3). This is the parity proof artifact.

- [ ] **Step 5: Commit** — `test: long-utterance fixture, full-stack replay acceptance, parity checklist`.

---

### Task 17: Hardware Tests + Packaging + Cutover Runbook

**Files:**
- Create: `internal/audio/mic_hardware_test.go` (`//go:build hardware`), `docs/RUNBOOK-cutover.md`
- Modify: `flake.nix` (packages.default)
- Test: hardware-gated Go tests (device enumeration done inside the test file via portaudio directly — no production file)

**Interfaces:**
- Consumes: full stack.
- Produces: `RUN_HARDWARE_TESTS=1` parity + `nix build` binary + runbook.

- [ ] **Step 1: Hardware tests** — build tag `hardware` + env gate (mirror Python: skip unless `RUN_HARDWARE_TESTS == "1"`; when set, STRICT-fail): `TestHardware_InputDevicesEnumerated` (≥1 input device, each with index+name); `TestHardware_MicFramesArrive` (real `NewPortAudioMic(nil, 16000)` → Start → ≥1 frame with len>0 within 5 s → Close → running false); `TestHardware_MicStreamRunningState` (start → running true; double-stop idempotent). Run: `RUN_HARDWARE_TESTS=1 nix develop -c go test -tags=hardware ./internal/audio/ -v` → PASS on this box (both mics verified present: ALC245 + acp-pdm-mach).

- [ ] **Step 2: Packaging** — `flake.nix`: add `packages.default = pkgs.buildGoModule { pname = "audio-server"; src = self clean source; version = "0.1.0"; vendorHash = lib.fakeHash (fill from first build error); nativeBuildInputs = [pkgs.go]; buildInputs = [pkgs.portaudio pkgs.onnxruntime]; CGO_CFLAGS/CGO_LDFLAGS via setupHook or preBuild pkg-config; checkPhase = go test ./... (non-hardware); postInstall copies models note }`. Verify: `nix build` → `./result/bin/audio-server --help` exits 0 and prints the three flags. (If buildGoModule cgo friction is excessive: fall back to a `derivation` running `go build` with explicit CGO env — document which was used.)

- [ ] **Step 3: Cutover runbook** — `docs/RUNBOOK-cutover.md`: 1) `nix develop`; 2) `bash scripts/fetch_models.sh`; 3) stop Python server (find PID, SIGINT); 4) `nix build && ./result/bin/audio-server --config config/config.yaml --microphone`; 5) verify `curl 127.0.0.1:8080/api/health` (status ok, stt_service_available true) + `/api/devices` (microphone ingress_ok true after first frame); 6) OWNER VOICE SMOKE SCRIPT with pass criteria: say "Hey Jarvis" then a ≥8-second sentence, pause → expect `wakeword_detected` immediately, `speech_detected` ~2 s after you stop, transcript contains the full sentence (not truncated); 7) optional: enable `llm.enabled` → `curl -X POST 127.0.0.1:8080/api/llm/chat -d '{"text":"hello"}'`; 8) rollback = restart the Python app (oracle untouched).

- [ ] **Step 4: Full-suite final verification** — `nix develop -c bash scripts/test.sh` (all green) AND `RUN_HARDWARE_TESTS=1 nix develop -c go test -tags=hardware ./internal/audio/` (3 pass) AND `nix build` (binary runs).

- [ ] **Step 5: Commit** — `feat: hardware test parity, nix packaging, cutover runbook` + trailer.

---

## Post-Plan Notes (for the controller, not tasks)

- After T17 green: run `superpowers:finishing-a-development-branch` — but this work happens on `master` directly per session convention (no feature branch was created); the finishing skill's menu still applies for any branch strategy decision.
- Python removal (`src/audio_server`, `tests/`, `pytest.ini`) is a SEPARATE later commit, only after the owner confirms the Go service live — per spec ("Python source stays until parity is proven").
- Phase 2 (semantic layer: Smart Turn spike → keyword accelerator → LLM backstop) is the follow-up project gated on v1 acceptance; config keys already parsed (T1).