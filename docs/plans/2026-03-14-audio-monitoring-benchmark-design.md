# Audio Monitoring Benchmark Design

## Goal

Define a local-first benchmark application that another coding model can implement from scratch. The benchmark should measure whether the model can follow clear architecture guidance, produce working core functionality, and deliver reliable unit, integration, end-to-end, and optional hardware tests.

## Product Summary

The target app is a Python service that:

- ingests PCM audio from UDP and an optional local microphone
- detects the wake phrase `Hey Jarvis` using `openWakeWord`
- identifies known speakers from enrolled voice samples
- transcribes post-wakeword speech locally
- exposes status and events over REST and WebSocket
- emits useful first-phase monitor output
- allows a richer TUI to be added later without changing core pipeline logic

## Primary Benchmark Intent

This repository is not the implementation. It is the benchmark contract.

The benchmark should test:

- whether an implementation model can build the app from a design
- whether it can follow a very explicit implementation plan
- whether it can create and maintain a clean architecture with a UI-agnostic core
- whether it can satisfy audio-driven tests with recorded fixtures and optional real hardware

## Scope

### Required features

- local UDP audio ingestion
- optional microphone ingestion
- wakeword detection via `openWakeWord`
- speaker enrollment and identification
- local transcription of captured speech
- optional use of a mock Whisper-compatible STT server in tests
- automatic detection of local Whisper-compatible STT service availability for testing
- REST health and management endpoints
- WebSocket event broadcast
- state tracking for device ingress, scores, detections, and recent errors
- first-phase human-readable monitor output
- `flake.nix` as the primary development environment

### Optional advanced feature

- TDOA localization

TDOA is allowed in the architecture and implementation plan, but it is not required for the initial passing benchmark because the fixture set and hardware assumptions are intentionally modest.

## Non-Goals

- cloud-only dependencies
- production authentication
- production-grade persistence design
- perfect speech recognition
- perfect wakeword recall across varied environments
- perfect localization
- a sophisticated terminal UI in phase one

## Users

- benchmark author maintaining the repository
- implementation model building the app from these documents
- evaluator running tests locally
- developer using the HTTP, WebSocket, and terminal outputs to understand behavior

## Core Design Principles

- local-first by default
- deterministic tests where practical
- UI-agnostic core
- simple typed boundaries between ingestion, processing, state, and outputs
- first build the pipeline and tests, then improve presentation
- keep the first-phase monitor useful but thin
- require small task-scoped commits during implementation rather than batching multiple tasks together

## Architecture

The implementation should be split into a core application layer and adapters.

### Core

The core owns:

- normalized audio frame handling
- buffering and post-wakeword capture
- wakeword scoring and triggering
- speaker matching
- transcription invocation
- event creation
- current-state storage
- error/degradation tracking

### Adapters

Adapters sit around the core:

- UDP input adapter
- microphone input adapter
- REST API adapter
- WebSocket adapter
- terminal monitor adapter
- optional local Whisper-compatible service launcher
- optional mock Whisper-compatible STT server used only by tests

### Key rule

The core must not depend on a specific TUI implementation. The first terminal monitor and any later richer TUI must consume the same state snapshots and event stream.

## Core Interfaces

The implementation should define a small set of stable contracts.

### `AudioFrame`

Fields:

- `device_id`
- `timestamp`
- `pcm16_bytes`
- `sample_rate`
- `channels`
- `source_kind`

### `DetectionEvent`

Fields:

- `event_type`
- `timestamp`
- `device_id`
- `wakeword_phrase`
- `wakeword_scores`
- `speaker_id`
- `speaker_confidence`
- `transcription`
- `position_share`
- `location`
- `error`
- `metadata`

`position_share` and `location` are reserved for the optional TDOA localization feature. Phase-one implementations must include both fields on the event but may always set them to `null`.

### `DeviceStatus`

Fields:

- `device_id`
- `source_kind`
- `last_seen_ts`
- `last_audio_level_dbfs`
- `ingress_ok`
- `buffer_depth_packets`

### `SystemSnapshot`

Fields:

- `started_at`
- `component_status`
- `devices`
- `last_detection`
- `recent_events`
- `recent_errors`
- `wakeword_scoreboard`

### `AudioSource`

Produces normalized `AudioFrame` values.

### `EventPublisher`

Publishes one or more events to subscribers such as API broadcasters, loggers, and monitors.

### `SnapshotStore`

Stores and returns current state for API and monitor consumers.

### `Monitor`

Consumes events and/or snapshots. This is the hook point for a simple first-phase monitor and a better phase-two TUI.

## First-Phase Output Monitors

The initial implementation must include a defined set of output monitors:

- structured logger
- console status monitor
- REST health/status surface
- WebSocket event stream
- test harness visibility into current state and emitted events

These outputs must indicate at minimum:

- startup mode and active configuration
- active device ingress
- latest wakeword score or trigger
- latest matched speaker and confidence
- latest transcript
- STT backend mode and local Whisper-compatible service availability
- recent detections
- degraded component state and recent errors

## Audio Fixtures

The benchmark uses recorded audio fixtures supplied by the repository maintainer.

### Required fixtures

- `2` enrolled speakers
- `3` enrollment clips per enrolled speaker
- `1` holdout clip per enrolled speaker
- `2` unknown holdout clips from non-enrolled speakers
- `1` wakeword-positive clip per enrolled speaker
- `1` wakeword-negative clip per enrolled speaker
- `1` transcription reference clip

The manifest uses flat file names inside each fixture group rather than deeper per-speaker subdirectories. Tests should treat `test_assets/audio/manifest.yaml` as the canonical source of fixture paths instead of reconstructing paths from naming conventions.

### Audio requirements

- `wav`
- PCM 16-bit
- `16000 Hz`
- mono

### Reference transcript

`This is the audio monitoring benchmark. The system should detect speech and return a readable transcript.`

### Wake phrase

`Hey Jarvis`

### Wakeword backend

`openWakeWord`

### STT test mode

For benchmark testing, it is acceptable to use a mock STT server that exposes the same HTTP contract as the intended Whisper-compatible service. The mock server may ignore audio content and return the expected transcript from the test case or fixture metadata.

This mock path is allowed only to simplify deterministic STT-focused tests. The implementation configuration must still allow the system to run against a real Whisper-compatible service without code changes, for example by switching the configured base URL, backend mode, or launcher target.

When running in service-backed modes, the system should probe whether a configured local Whisper-compatible service is reachable at startup or before first use. Probe results should be reflected in component status and monitor output.

If the service is unavailable, behavior should be explicit and configurable:

- fail fast in strict service mode
- or fall back to local in-process transcription when fallback mode is enabled

The required non-hardware suite must include at least one transcription check that uses a non-mock backend. The default non-mock backend is in-process `faster-whisper` with the `tiny` model. The first run may download model weights over the network; configuration must also allow pointing at a pre-downloaded model directory. A real local Whisper-compatible service is an acceptable alternative for this check.

## Testing Strategy

### Unit tests

Cover:

- config loading
- packet parsing
- frame normalization
- buffer management
- wakeword wrapper behavior
- speaker similarity scoring
- transcript normalization
- state store updates
- event assembly

### Contract tests

Cover:

- HTTP response shapes
- validation errors
- WebSocket message format

### Integration tests

Cover:

- orchestrator flow using real internal wiring and fakes where needed
- event publication and snapshot updates
- monitor-facing state visibility
- STT service availability probing (reachable, unreachable, timeout) and expected fallback/fail-fast behavior

### End-to-end tests

Cover:

- sending fixture audio through UDP
- wakeword-positive path
- wakeword-negative path
- known-speaker identification
- unknown-speaker rejection
- transcription reference path

For the transcription reference path, the benchmark may use either:

- in-process local Whisper
- a real local Whisper-compatible service
- a mock Whisper-compatible test server that returns fixture-expected text

The configuration boundary must be the same in all three modes.

For wakeword negatives, the pass criterion is explicit:

- the non-confusable negative clip (`speaker_b_negative_01.wav`) must never trigger the wakeword — this is a required gate
- the confusable negative clip (`speaker_a_negative_01.wav`, which begins "Hey Jar, ...") is a robustness signal only: the test must record and report its score, but the benchmark must not fail solely because this clip triggers

### Hardware tests

Optional but supported:

- verify microphone ingress is visible
- fail only when strict hardware mode is requested

## Development Environment

`flake.nix` is the canonical development entrypoint.

The shell should provide:

- Python
- `uv`
- PortAudio
- FFmpeg
- SoX
- SQLite
- basic build/runtime libraries needed by audio packages

Plain `.venv` setup may be documented as fallback, but the benchmark should treat `nix develop` as the primary path.

## Thresholds and Tuning

Tuning detection thresholds against the fixture set is allowed and expected; the fixture set is small by design. Suggested starting points:

- wakeword trigger threshold: `0.5`
- speaker match acceptance: cosine similarity `0.80`, adjusted until both enrolled holdout clips match and both unknown holdout clips are rejected

Final threshold values must live in configuration, not be hardcoded inside service logic.

## Delivery Phases

### Phase 1

- core services
- app state and event bus
- REST and WebSocket outputs
- simple console monitor
- complete unit, contract, integration, and e2e tests

### Phase 2

- better TUI implementation on top of stable monitor/state interfaces

### Phase 3

- stronger localization support
- stronger hardware validation
- optional local Whisper-compatible service orchestration improvements

## Expected Repository Shape After Implementation

```text
.
├── docs/plans/
├── config/
├── scripts/
├── flake.nix
├── flake.lock
├── requirements.txt
├── src/audio_server/
├── tests/
├── test_assets/audio/
└── README.md
```

## Acceptance Summary

An implementation passes the benchmark when it:

- follows this architecture closely enough to keep the core UI-agnostic
- runs locally through the Nix development environment
- passes the required non-hardware test suite
- passes fixture-driven e2e checks
- includes at least one non-mock STT verification in the required suite
- reports local Whisper-compatible service availability correctly in status outputs
- exposes understandable first-phase monitor outputs
