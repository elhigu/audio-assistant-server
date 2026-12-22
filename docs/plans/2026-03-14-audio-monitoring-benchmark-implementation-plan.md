# Audio Monitoring Benchmark Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a local-first audio monitoring app from scratch that satisfies the benchmark design, runs through `flake.nix`, and passes unit, contract, integration, end-to-end, and optional hardware tests.

**Architecture:** Use a UI-agnostic core centered on typed audio frames, event publication, and snapshot state. Keep adapters thin. Implement the first-phase monitor as a consumer of core state instead of embedding presentation concerns into the pipeline.

**Tech Stack:** Python 3.11, `uv`, FastAPI, `pytest`, `httpx`, `numpy`, `sounddevice`, `openwakeword`, `faster-whisper` (model `tiny`) as the default in-process STT backend, optional real or mock Whisper-compatible STT test service. For speaker identification, prefer a pretrained speaker-embedding model (for example `resemblyzer`'s `VoiceEncoder`) with cosine similarity; a simpler MFCC-mean feature is acceptable if it passes the fixture tests.

---

## Required Superpowers Skills During Implementation

Use the following skills while executing this plan. This is mandatory process guidance, not optional advice.

- `superpowers/executing-plans`: Primary driver for implementing this document task-by-task in a separate execution session.
- `superpowers/test-driven-development`: Use at the start of each task before writing implementation code; keep strict red-green-refactor flow.
- `superpowers/systematic-debugging`: Use whenever a test fails unexpectedly, behavior regresses, or root cause is unclear.
- `superpowers/verification-before-completion`: Use before marking any task done, before each task commit, and before final completion claims.
- `superpowers/requesting-code-review`: Use after major milestones (recommended after Tasks 5, 11, and 15) or before merge.
- `superpowers/receiving-code-review`: Use when review feedback is received; validate suggestions technically before applying changes.
- `superpowers/subagent-driven-development`: Use only if implementation is executed in this session with task-level subagent delegation.
- `superpowers/dispatching-parallel-agents`: Use only for independent, non-conflicting tasks that can run in parallel safely.
- `superpowers/finishing-a-development-branch`: Use after all required tests pass to choose integration path (merge/PR/cleanup).
- `superpowers/using-git-worktrees`: Use when splitting implementation into isolated sessions/worktrees.

Scope note:
- `superpowers/brainstorming` and `superpowers/writing-plans` are already completed for this project phase; re-run only if requirements materially change.

## Ground Rules

- Use TDD for every feature.
- Keep the package name `audio_server`.
- Prefer small files with single responsibilities.
- Do not build a rich TUI in phase one.
- Make all benchmark-required tests pass before touching optional advanced work.
- Create a small commit after each completed task. Do not batch multiple plan tasks into one commit.
- Tuning wakeword and speaker thresholds against the fixture set is allowed and expected. Keep final values in `config/config.yaml`, never hardcoded in service logic.
- Always load fixture paths and expected text through `test_assets/audio/manifest.yaml` (via the helper built in Task 6). Never hardcode fixture paths in tests written after Task 6.

## Planned Repository Structure

```text
config/
  config.yaml
scripts/
  start_local_whisper_service.sh
src/audio_server/
  __init__.py
  __main__.py
  config.py
  domain/
    __init__.py
    events.py
    interfaces.py
    models.py
  application/
    __init__.py
    orchestrator.py
    state_store.py
    event_bus.py
  services/
    __init__.py
    ingestion.py
    wakeword.py
    voice_id.py
    transcription.py
    post_wakeword_capture.py
    whisper_service.py
  adapters/
    __init__.py
    api.py
    udp_input.py
    microphone_input.py
    terminal_monitor.py
tests/
  helpers/
  unit/
  contracts/
  integration/
  e2e/
  hardware/
```

### Task 1: Create project skeleton and config loader

**Files:**
- Create: `src/audio_server/__init__.py`
- Create: `src/audio_server/__main__.py`
- Create: `src/audio_server/config.py`
- Create: `src/audio_server/domain/__init__.py`
- Create: `src/audio_server/application/__init__.py`
- Create: `src/audio_server/services/__init__.py`
- Create: `src/audio_server/adapters/__init__.py`
- Create: `tests/unit/test_config.py`
- Create: `config/config.yaml`
- Create: `pytest.ini`

**Step 1: Write the failing test**

Add `tests/unit/test_config.py` with tests for:

- loading `config/config.yaml`
- default wake phrase is `Hey Jarvis`
- default wakeword backend is `openwakeword`
- microphone mode defaults to disabled
- default STT mode is `local`

**Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_config.py -v`
Expected: FAIL because config loader module does not exist yet.

**Step 3: Write minimal implementation**

Create:

- `load_config(path: str) -> dict`
- `DEFAULT_CONFIG_PATH = "config/config.yaml"`

Create `config/config.yaml` with exactly this starter content (values may be tuned later, keys must exist):

```yaml
wake_phrase: "Hey Jarvis"
wakeword:
  backend: "openwakeword"
  threshold: 0.5
  cooldown_seconds: 2.0
udp:
  host: "0.0.0.0"
  port: 5005
microphone:
  enabled: false
speaker_id:
  accept_threshold: 0.80
stt:
  mode: "local"            # local | service_strict | service_with_fallback | mock
  local_model: "tiny"
  local_model_path: null   # optional pre-downloaded model directory
  service_base_url: "http://127.0.0.1:9000"
  probe_timeout_seconds: 2.0
api:
  host: "127.0.0.1"
  port: 8080
```

Create `pytest.ini` registering the hardware marker:

```ini
[pytest]
markers =
    hardware: tests that require real audio hardware
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_config.py -v`
Expected: PASS.

**Step 5: Commit**

```bash
git add src/audio_server/__init__.py src/audio_server/__main__.py src/audio_server/config.py config/config.yaml pytest.ini tests/unit/test_config.py
git commit -m "feat: add benchmark project skeleton and config loader"
```

### Task 2: Add domain models and interfaces

**Files:**
- Create: `src/audio_server/domain/models.py`
- Create: `src/audio_server/domain/events.py`
- Create: `src/audio_server/domain/interfaces.py`
- Create: `tests/unit/test_domain_models.py`

**Step 1: Write the failing test**

Add tests that instantiate:

- `AudioFrame`
- `DetectionEvent`
- `DeviceStatus`
- `SystemSnapshot`

Also add tests that verify `EventPublisher`, `SnapshotStore`, and `Monitor` interfaces expose the expected methods.

**Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_domain_models.py -v`
Expected: FAIL because the domain files are empty or missing.

**Step 3: Write minimal implementation**

Use `dataclasses` and `typing.Protocol`. Keep fields exactly aligned with the design doc. `DetectionEvent.position_share` and `DetectionEvent.location` must exist but default to `None`; phase one never populates them.

**Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_domain_models.py -v`
Expected: PASS.

**Step 5: Commit**

```bash
git add src/audio_server/domain tests/unit/test_domain_models.py
git commit -m "feat: add benchmark domain models and interfaces"
```

### Task 3: Implement state store and event bus

**Files:**
- Create: `src/audio_server/application/state_store.py`
- Create: `src/audio_server/application/event_bus.py`
- Create: `tests/unit/test_state_store.py`
- Create: `tests/unit/test_event_bus.py`

**Step 1: Write the failing tests**

Add tests for:

- updating device ingress state
- storing latest wakeword scores
- pinning latest detection
- bounding recent event history
- publishing events to multiple subscribers

**Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_state_store.py tests/unit/test_event_bus.py -v`
Expected: FAIL because implementations do not exist.

**Step 3: Write minimal implementation**

Implement:

- in-memory `SnapshotStore`
- simple synchronous/async-safe event bus
- bounded recent-event and recent-error buffers

**Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_state_store.py tests/unit/test_event_bus.py -v`
Expected: PASS.

**Step 5: Commit**

```bash
git add src/audio_server/application tests/unit/test_state_store.py tests/unit/test_event_bus.py
git commit -m "feat: add in-memory state store and event bus"
```

### Task 4: Implement UDP ingestion and audio buffer management

**Files:**
- Create: `src/audio_server/services/ingestion.py`
- Create: `src/audio_server/adapters/udp_input.py`
- Create: `tests/unit/test_ingestion.py`
- Create: `tests/integration/test_udp_ingress.py`

**Step 1: Write the failing tests**

Add tests for:

- raw PCM packet parsing
- timestamp-prefixed packet parsing
- per-device buffering
- trimming old packets
- callback invocation on ingress
- real UDP delivery into the service in integration tests

**Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_ingestion.py tests/integration/test_udp_ingress.py -v`
Expected: FAIL because ingestion services do not exist.

**Step 3: Write minimal implementation**

Implement:

- `AudioPacket`
- `AudioBuffer`
- `AudioIngestionService`
- async UDP datagram adapter that converts packets into `AudioFrame`-like values

**Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_ingestion.py tests/integration/test_udp_ingress.py -v`
Expected: PASS.

**Step 5: Commit**

```bash
git add src/audio_server/services/ingestion.py src/audio_server/adapters/udp_input.py tests/unit/test_ingestion.py tests/integration/test_udp_ingress.py
git commit -m "feat: add udp ingestion and buffering"
```

### Task 5: Implement microphone input adapter

**Files:**
- Create: `src/audio_server/adapters/microphone_input.py`
- Create: `tests/unit/test_microphone_input.py`
- Create: `tests/hardware/test_microphone_ingress.py`

**Step 1: Write the failing tests**

Add tests for:

- adapter construction without importing `sounddevice` at module import time
- callback delivery into the core when fed fake stream data
- optional hardware ingress visibility when microphone tests are enabled

Mark every test in `tests/hardware/` with `@pytest.mark.hardware` so the required suite (`pytest -m "not hardware"`) never picks them up.

**Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_microphone_input.py -v`
Expected: FAIL because microphone adapter does not exist.

**Step 3: Write minimal implementation**

Implement a `sounddevice`-based adapter that:

- opens the input stream lazily
- tags frames with a device id
- updates state through the same core path as UDP ingress

**Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_microphone_input.py -v`
Expected: PASS.

**Step 5: Commit**

```bash
git add src/audio_server/adapters/microphone_input.py tests/unit/test_microphone_input.py tests/hardware/test_microphone_ingress.py
git commit -m "feat: add microphone input adapter"
```

### Task 6: Add fixture manifest loader and benchmark helpers

This task comes before any fixture-driven e2e work so that every later test loads fixtures through the manifest helper instead of hardcoding paths.

**Files:**
- Create: `tests/helpers/audio_fixtures.py`
- Create: `tests/unit/test_audio_fixtures.py`
- Create: `tests/unit/test_audio_fixture_format.py`
- Reuse: `test_assets/audio/manifest.yaml`

**Step 1: Write the failing test**

Add tests for:

- parsing fixture metadata
- verifying all required fixture paths are declared
- normalizing manifest access for e2e tests (lookup by `type` and `speaker_id`)
- validating fixture audio headers (`wav`, PCM 16-bit, 16000 Hz, mono)

**Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_audio_fixtures.py tests/unit/test_audio_fixture_format.py -v`
Expected: FAIL because fixture helper does not exist.

**Step 3: Write minimal implementation**

Implement a helper that loads `test_assets/audio/manifest.yaml`, validates required entries, and returns fixture objects to tests.

**Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_audio_fixtures.py tests/unit/test_audio_fixture_format.py -v`
Expected: PASS.

**Step 5: Commit**

```bash
git add tests/helpers/audio_fixtures.py tests/unit/test_audio_fixtures.py tests/unit/test_audio_fixture_format.py test_assets/audio/manifest.yaml
git commit -m "test: add audio fixture manifest helpers"
```

### Task 7: Implement wakeword service with `openwakeword`

**Files:**
- Create: `src/audio_server/services/wakeword.py`
- Create: `tests/unit/test_wakeword.py`
- Create: `tests/e2e/test_wakeword_fixtures.py`

**Step 1: Write the failing tests**

Add tests for:

- backend initialization behavior
- score extraction shape
- trigger cooldown behavior
- both wakeword-positive fixtures triggering
- the non-confusable negative fixture (`wakeword_negative` for `speaker_b`) not triggering — this is a required gate
- the confusable negative fixture (`wakeword_negative` for `speaker_a`) reporting its score as a robustness signal; the test must record the score but must not fail solely because this clip triggers

Load all fixtures through the Task 6 manifest helper.

**Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_wakeword.py tests/e2e/test_wakeword_fixtures.py -v`
Expected: FAIL because wakeword service is missing.

**Step 3: Write minimal implementation**

Implement a wrapper around `openwakeword` with:

- the pretrained `hey_jarvis` model
- threshold and patience settings read from configuration (start at threshold `0.5`)
- score reporting for monitor/API use
- cooldown

Threshold tuning against the fixtures is allowed; store the final value in `config/config.yaml`.

**Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_wakeword.py tests/e2e/test_wakeword_fixtures.py -v`
Expected: PASS with the criteria from Step 1.

**Step 5: Commit**

```bash
git add src/audio_server/services/wakeword.py tests/unit/test_wakeword.py tests/e2e/test_wakeword_fixtures.py
git commit -m "feat: add openwakeword integration"
```

### Task 8: Implement speaker enrollment and identification

**Files:**
- Create: `src/audio_server/services/voice_id.py`
- Create: `tests/unit/test_voice_id.py`
- Create: `tests/e2e/test_voice_id_fixtures.py`

**Step 1: Write the failing tests**

Add tests for:

- enrollment stores multiple samples per speaker
- both enrolled holdout clips match their enrolled speaker
- both unknown holdout clips do not produce a confident enrolled match
- API-friendly serialization of speaker inventory

Load all fixtures through the Task 6 manifest helper.

**Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_voice_id.py tests/e2e/test_voice_id_fixtures.py -v`
Expected: FAIL because voice service is missing.

**Step 3: Write minimal implementation**

Suggested approach: compute one embedding per clip with a pretrained speaker-embedding model (for example `resemblyzer.VoiceEncoder`), average the enrollment embeddings per speaker, and match holdout clips by cosine similarity against each speaker's mean embedding. Accept a match when similarity is at or above `speaker_id.accept_threshold` (start at `0.80`, tune until the Step 1 criteria pass). A simpler MFCC-mean feature is acceptable if it passes the same tests.

Keep persistence simple for phase one. A small SQLite store is acceptable but not required if in-memory storage is enough for tests.

**Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_voice_id.py tests/e2e/test_voice_id_fixtures.py -v`
Expected: PASS.

**Step 5: Commit**

```bash
git add src/audio_server/services/voice_id.py tests/unit/test_voice_id.py tests/e2e/test_voice_id_fixtures.py
git commit -m "feat: add speaker enrollment and identification"
```

### Task 9: Implement transcription service and transcript normalization

**Files:**
- Create: `src/audio_server/services/transcription.py`
- Create: `tests/unit/test_transcription.py`
- Create: `tests/e2e/test_transcription_fixture.py`

**Step 1: Write the failing tests**

Add tests for:

- local transcription initialization
- normalization helper (lowercase, strip punctuation, collapse whitespace)
- handling missing backend cleanly
- transcription of the reference fixture producing a readable normalized transcript — this is the required non-mock STT check and must run in the non-hardware suite
- configuration support for swapping between in-process `faster-whisper` and a Whisper-compatible HTTP service without code changes

Service availability probing is covered in Task 10, not here.

**Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_transcription.py tests/e2e/test_transcription_fixture.py -v`
Expected: FAIL because transcription service is missing.

**Step 3: Write minimal implementation**

Implement:

- in-process backend using `faster-whisper` with model `tiny`; honor `stt.local_model_path` when set so a pre-downloaded model directory can be used
- a transport/config boundary that can call a Whisper-compatible HTTP service at `stt.service_base_url`
- transcript normalization function
- graceful fallback text for unavailable models

Compare transcripts after normalization, not with exact punctuation match. Because `tiny` is imperfect, assert on word overlap with the reference text (for example, at least 80% of reference words present after normalization) rather than exact equality.

**Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_transcription.py tests/e2e/test_transcription_fixture.py -v`
Expected: PASS.

**Step 5: Commit**

```bash
git add src/audio_server/services/transcription.py tests/unit/test_transcription.py tests/e2e/test_transcription_fixture.py
git commit -m "feat: add local transcription service"
```

### Task 10: Implement optional real or mock Whisper-compatible STT service support

**Files:**
- Create: `src/audio_server/services/whisper_service.py`
- Create: `tests/unit/test_whisper_service.py`
- Create: `scripts/start_local_whisper_service.sh`
- Create: `tests/integration/test_mock_stt_service.py`
- Create: `tests/integration/test_stt_service_discovery.py`

**Step 1: Write the failing test**

Add tests for:

- generating launch command/config for a local test service
- cleanly reporting unavailable service mode when local launcher is disabled
- a mock Whisper-compatible server returning fixture-expected text through the same client path used for the real service
- detecting local service availability via probe (reachable, unreachable, timeout) and switching behavior according to config mode:
- strict service mode fails fast when service is unavailable
- fallback mode drops to local in-process transcription when service is unavailable
- probe results being visible in component status

**Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_whisper_service.py tests/integration/test_mock_stt_service.py tests/integration/test_stt_service_discovery.py -v`
Expected: FAIL because the launcher helper is missing.

**Step 3: Write minimal implementation**

Implement:

- a helper that can start or describe a real local Whisper-compatible service used for testing or optional local acceleration
- a simple mock Whisper-compatible server for tests that returns the expected transcript from the request context or fixture mapping
- a single reusable service probe (`check_service_available`) — this is the only probe implementation; the startup/first-use path and status reporting must call it rather than reimplementing probing
- mode handling exactly as configured: `stt_mode: local | service_strict | service_with_fallback | mock`

Keep in-process `faster-whisper` as the default required path, but make the HTTP service path switchable entirely through configuration.
Do not let the mock mode replace all required STT checks; the Task 9 non-mock transcription test stays in the required suite.

**Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_whisper_service.py tests/integration/test_mock_stt_service.py tests/integration/test_stt_service_discovery.py -v`
Expected: PASS.

**Step 5: Commit**

```bash
git add src/audio_server/services/whisper_service.py scripts/start_local_whisper_service.sh tests/unit/test_whisper_service.py tests/integration/test_mock_stt_service.py tests/integration/test_stt_service_discovery.py
git commit -m "feat: add whisper-compatible service discovery and support modes"
```

### Task 11: Implement post-wakeword capture and orchestrator

**Files:**
- Create: `src/audio_server/services/post_wakeword_capture.py`
- Create: `src/audio_server/application/orchestrator.py`
- Create: `tests/unit/test_post_wakeword_capture.py`
- Create: `tests/integration/test_orchestrator_flow.py`

**Step 1: Write the failing tests**

Add tests for:

- buffering enough audio after wakeword
- invoking speaker ID and transcription in the right order
- producing a complete detection event
- updating snapshot state during the flow

**Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_post_wakeword_capture.py tests/integration/test_orchestrator_flow.py -v`
Expected: FAIL because orchestrator and post-wakeword capture do not exist.

**Step 3: Write minimal implementation**

Implement an application service that:

- accepts normalized ingress callbacks
- updates device state and wakeword scores
- triggers capture when wakeword fires
- runs downstream services
- publishes a `DetectionEvent`

**Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_post_wakeword_capture.py tests/integration/test_orchestrator_flow.py -v`
Expected: PASS.

**Step 5: Commit**

```bash
git add src/audio_server/application/orchestrator.py src/audio_server/services/post_wakeword_capture.py tests/unit/test_post_wakeword_capture.py tests/integration/test_orchestrator_flow.py
git commit -m "feat: add detection orchestrator"
```

### Task 12: Implement REST API and WebSocket adapter

**Files:**
- Create: `src/audio_server/adapters/api.py`
- Create: `tests/contracts/test_api_contracts.py`
- Create: `tests/integration/test_websocket_events.py`

**Step 1: Write the failing tests**

Add tests for:

- `/api/health`
- `/api/devices`
- `/api/speakers`
- `/api/enroll`
- `/api/events/history`
- `/ws/events`
- ping/pong handling
- event broadcast payload shape

`/api/health` must return at least:

```json
{
  "status": "ok",
  "started_at": "<iso8601>",
  "components": {"udp": "ok", "wakeword": "ok", "stt": "ok"},
  "stt_mode": "local",
  "stt_service_available": false
}
```

Component values may be `ok`, `degraded`, or `error`. WebSocket event payloads must serialize the `DetectionEvent` fields from the design doc as JSON.

**Step 2: Run test to verify it fails**

Run: `pytest tests/contracts/test_api_contracts.py tests/integration/test_websocket_events.py -v`
Expected: FAIL because the API adapter does not exist.

**Step 3: Write minimal implementation**

Use FastAPI and keep the adapter thin. It should read from the state store and subscribe to the event bus rather than reimplementing pipeline logic.

**Step 4: Run test to verify it passes**

Run: `pytest tests/contracts/test_api_contracts.py tests/integration/test_websocket_events.py -v`
Expected: PASS.

**Step 5: Commit**

```bash
git add src/audio_server/adapters/api.py tests/contracts/test_api_contracts.py tests/integration/test_websocket_events.py
git commit -m "feat: add api and websocket adapters"
```

### Task 13: Implement first-phase monitors

**Files:**
- Create: `src/audio_server/adapters/terminal_monitor.py`
- Create: `tests/unit/test_terminal_monitor.py`
- Create: `tests/integration/test_monitor_outputs.py`

**Step 1: Write the failing tests**

Add tests for:

- rendering a stable text snapshot from snapshot data
- showing device ingress and latest detection fields
- exposing recent errors and recent events
- showing STT backend mode and service availability state
- not requiring a real TTY to render testable snapshots

**Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_terminal_monitor.py tests/integration/test_monitor_outputs.py -v`
Expected: FAIL because monitor adapter does not exist.

**Step 3: Write minimal implementation**

Implement:

- structured logging helper
- snapshot renderer
- optional periodic console refresh

Keep all presentation logic outside the orchestrator.

**Step 4: Run test to verify it passes**

Run: `pytest tests/unit/test_terminal_monitor.py tests/integration/test_monitor_outputs.py -v`
Expected: PASS.

**Step 5: Commit**

```bash
git add src/audio_server/adapters/terminal_monitor.py tests/unit/test_terminal_monitor.py tests/integration/test_monitor_outputs.py
git commit -m "feat: add first-phase monitor outputs"
```

### Task 14: Add full benchmark e2e and hardware profiles

**Files:**
- Create: `tests/e2e/test_benchmark_pipeline.py`
- Create: `tests/hardware/test_microphone_visibility.py`
- Modify: `pytest.ini`

**Step 1: Write the failing tests**

Add e2e tests that:

- send wakeword-positive fixture audio through UDP
- assert event publication and device ingress
- verify known-speaker and unknown-speaker paths
- verify transcription path
- gate on the non-confusable wakeword-negative clip never triggering; record the confusable clip's score as a robustness metric without failing on it

Add hardware tests that:

- confirm microphone frames arrive when hardware is present
- skip or fail based on environment flags
- carry the `@pytest.mark.hardware` marker

**Step 2: Run test to verify it fails**

Run: `pytest tests/e2e/test_benchmark_pipeline.py -v`
Expected: FAIL because the full pipeline is not complete yet.

**Step 3: Write minimal implementation**

Fill remaining orchestration or adapter gaps discovered by the e2e tests. Keep changes minimal and routed through existing abstractions.

**Step 4: Run test to verify it passes**

Run:

```bash
pytest -m "not hardware" -v
RUN_HARDWARE_TESTS=1 pytest tests/hardware/test_microphone_visibility.py -v
```

Expected: non-hardware suite passes; hardware suite passes only when hardware is available.

**Step 5: Commit**

```bash
git add tests/e2e/test_benchmark_pipeline.py tests/hardware/test_microphone_visibility.py pytest.ini
git commit -m "test: add full benchmark e2e and hardware profiles"
```

### Task 15: Final packaging, docs, and verification

**Files:**
- Modify: `README.md`
- Modify: `flake.nix`
- Create: `requirements.txt`
- Create: `docs/IMPLEMENTATION_NOTES.md`

**Step 1: Write the failing verification checklist**

Create a checklist covering:

- `nix develop`
- local app startup
- API health check
- non-hardware tests
- fixture-driven e2e tests
- optional hardware tests

**Step 2: Run commands to verify current gaps**

Run:

```bash
nix develop -c python --version
pytest -m "not hardware" -v
```

Expected: any remaining failures are documented before final cleanup.

**Step 3: Write minimal implementation**

Polish docs and dependency files only after the app and tests are already stable.

**Step 4: Run full verification**

Run:

```bash
nix develop -c pytest -m "not hardware" -v
RUN_HARDWARE_TESTS=1 nix develop -c pytest tests/hardware/test_microphone_visibility.py -v
```

Expected: required suite passes; optional hardware behavior matches environment settings.

**Step 5: Commit**

```bash
git add README.md flake.nix requirements.txt docs/IMPLEMENTATION_NOTES.md
git commit -m "docs: finalize benchmark implementation setup"
```

## Fixture Inventory Required Before E2E Work

- `test_assets/audio/transcription/speaker_a_reference_01.wav`
- `test_assets/audio/wakeword/speaker_a_positive_01.wav`
- `test_assets/audio/wakeword/speaker_b_positive_01.wav`
- `test_assets/audio/wakeword/speaker_a_negative_01.wav`
- `test_assets/audio/wakeword/speaker_b_negative_01.wav`
- `test_assets/audio/speakers/enrollment/speaker_a_enroll_01.wav`
- `test_assets/audio/speakers/enrollment/speaker_a_enroll_02.wav`
- `test_assets/audio/speakers/enrollment/speaker_a_enroll_03.wav`
- `test_assets/audio/speakers/enrollment/speaker_b_enroll_01.wav`
- `test_assets/audio/speakers/enrollment/speaker_b_enroll_02.wav`
- `test_assets/audio/speakers/enrollment/speaker_b_enroll_03.wav`
- `test_assets/audio/speakers/holdout/speaker_a_holdout_01.wav`
- `test_assets/audio/speakers/holdout/speaker_b_holdout_01.wav`
- `test_assets/audio/speakers/holdout/unknown_a_holdout_01.wav`
- `test_assets/audio/speakers/holdout/unknown_b_holdout_01.wav`

Use `test_assets/audio/manifest.yaml` as the canonical mapping for fixture types, speaker ids, and expected text. Do not hardcode assumptions about nested directory layout beyond the manifest entries.

## Final Verification Checklist

- `nix develop` opens successfully.
- The implementation installs dependencies with `uv`.
- `pytest -m "not hardware"` passes.
- Contract and integration tests pass.
- Fixture-driven e2e tests pass.
- Fixture format validation (`wav`, PCM16, 16000 Hz, mono) passes.
- The required non-mock STT test path (in-process `faster-whisper` `tiny`) passes.
- STT service discovery behavior is verified for reachable and unreachable local service cases.
- Hardware tests are optional unless explicitly requested.
- The console monitor, API, and WebSocket all expose enough state to understand what the system is doing.
