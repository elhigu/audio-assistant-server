# Parity checklist: Python oracle → Go rewrite

Every test file in the Python oracle (`tests/`, 28 files, 234 `def test_`
functions) mapped to its Go counterpart (16 packages, 249 `func Test`
functions + `TestMain`; Go counts top-level functions — subtests add
further granularity on the Go side only).

Statuses:

- **ported** — same behaviour pinned, in a Go package that owns that concern.
- **adapted** — behaviour pinned, but consolidated, split, or reshaped by an
  approved deviation or a Go-architecture decision (noted).
- **not ported (deliberate)** — reason given; nothing silently dropped.

Counts were taken with `grep -c "def test_"` (Python) and
`grep -c "^func Test|^func Benchmark|^func Fuzz"` (Go) on 2026-12-11.

## contracts

| Oracle file (tests) | Go counterpart | Status |
|---|---|---|
| `tests/contracts/test_api_contracts.py` (19) | `internal/api/api_test.go`, `internal/api/ws_test.go` (37) | ported + extended. Error bodies are simplified `{"error": "..."}` per deviation #4 (status parity, not FastAPI `detail` arrays). LLM-relay endpoints have no oracle counterpart (Go addition). |

## e2e

| Oracle file (tests) | Go counterpart | Status |
|---|---|---|
| `tests/e2e/test_benchmark_pipeline.py` (4) | `internal/e2e/replay_test.go` (`TestReplay_LongUtterance_NotTruncated`, `TestReplay_BurstParity`), `internal/server/server_test.go` | adapted. The Go replay stamps synthetic audio-time epochs in the wire format's float64 prefix (chunk N = start + N·80 ms): at the oracle's 10 ms-per-2560 B pacing the replay runs 8× realtime, and receive-time stamps would compress the endpoint machine's 2.0 s silence threshold 8-fold. Same chunk size (2560 B), same pacing, same loopback-only hygiene. |
| `tests/e2e/test_transcription_fixture.py` (1) | — | not ported (deliberate). Requires the real in-process faster-whisper `tiny` engine and a Hugging Face download; deviation #3 removes the in-process whisper engine entirely. Real-STT accuracy is a deployment-level check, not a unit-test contract. |
| `tests/e2e/test_voice_id_fixtures.py` (4) | `internal/voiceid/voiceid_test.go`, `internal/voiceid/onnx_embedder_test.go` | ported. Fixture-based embedding/identification parity, ONNX tests skip cleanly when `models/speaker/resemblyzer.onnx` is absent. |
| `tests/e2e/test_wakeword_fixtures.py` (3) | `internal/wakeword/parity_test.go` | ported. Pin oracle wake scores on the committed fixtures (±0.02 tolerance per the plan). |

## hardware

| Oracle file (tests) | Go counterpart | Status |
|---|---|---|
| `tests/hardware/test_microphone_ingress.py` (1) | — (Task 17) | not ported yet (deliberate). Hardware-tagged Go microphone tests are owned by Task 17 (opt-in `RUN_HARDWARE_TESTS`-style gate + nix flake fix, per the plan ledger). |
| `tests/hardware/test_microphone_visibility.py` (2) | `internal/audio/mic_test.go` (seams only) | adapted. The hardware-free seams (device-index validation, restart bookkeeping) are tested now; the opt-in hardware enumeration tests move to Task 17 with hardware tags. |

## integration

| Oracle file (tests) | Go counterpart | Status |
|---|---|---|
| `tests/integration/test_mock_stt_service.py` (5) | `internal/stt/stt_test.go` + `internal/stt/mockserver` | ported. `mockserver.New(text)` serves `/health` + `/v1/audio/transcriptions` like the oracle's mock. |
| `tests/integration/test_monitor_outputs.py` (2) | `internal/monitor/monitor_test.go` (22) | ported + extended. Rendered-output signals (device ingress, scores, transcript, STT mode, degraded components) pinned without a TTY. |
| `tests/integration/test_orchestrator_flow.py` (4) | `internal/orchestrator/orchestrator_test.go` (10), `internal/endpoint/endpoint_test.go` (8) | ported. The post-wakeword capture machine is a separate Go package (`internal/endpoint`) fed through Task 12 seams. |
| `tests/integration/test_stt_service_discovery.py` (8) | `internal/stt/stt_test.go` | ported. Single reusable probe, strict vs fallback dispatch, unreachable-service behaviour. |
| `tests/integration/test_udp_ingress.py` (5) | `internal/ingest/udp_test.go`, `service_test.go`, `parse_test.go`, `buffer_test.go`, `pump_test.go` (36 total) | ported + extended. Per-peer device identity (`udp:<ip>:<port>`), buffer caps, timestamp-prefix sniffing. |
| `tests/integration/test_websocket_events.py` (4) | `internal/api/ws_test.go` | ported. |

## unit

| Oracle file (tests) | Go counterpart | Status |
|---|---|---|
| `tests/unit/test_audio_fixture_format.py` (7) | `scripts/make_long_fixture.py` (generation-time validation) | not ported (deliberate). The format validator (`tests/helpers/audio_fixtures.py`) is Python test-harness infrastructure; Go consumes the same committed fixtures directly (44-byte header strip is the repo-wide convention), and the fixture generator validates the 16 kHz/mono/PCM16 contract at generation time. |
| `tests/unit/test_audio_fixtures.py` (11) | `internal/wakeword/parity_test.go`, `internal/vad/silero_test.go`, `internal/voiceid` tests | adapted. Fixture loading/decoding lives inside the ML parity tests that consume them. |
| `tests/unit/test_config.py` (19) | `internal/config/config_test.go` (10) | adapted. Consolidated; YAML load, defaults, and validation ranges pinned. Deviation #5 (`stt.mode: "local"` accepted as fallback alias with a warning) is pinned here. |
| `tests/unit/test_domain_models.py` (16) | `internal/events/events_test.go`, `internal/events/store_test.go` | ported. The twelve-key `Event` JSON contract is pinned; `audio_level_dbfs` is *computed* per deviation #2 (oracle: always null). |
| `tests/unit/test_event_bus.py` (6) | `internal/events/bus_test.go` | ported. Synchronous delivery, subscription order, snapshot-at-publish, panic recovery, code-pointer dedupe. |
| `tests/unit/test_ingestion.py` (14) | `internal/ingest/*_test.go` (36) | ported + extended. |
| `tests/unit/test_main_entrypoint.py` (11) | `internal/server/server_test.go` (13), `cmd/audio-server/main_test.go` (3) | adapted. The oracle's `build_server`/`start_server` wiring tests became `internal/server` tests (Build/Start/Shutdown order, startup sequence, oracle-parity shutdown order); `cmd` tests pin flag parsing and the entrypoint glue. |
| `tests/unit/test_microphone_input.py` (8) | `internal/audio/mic_test.go` (8) | ported (seam level). Deviation #1: mic failures surface as `ingress_ok:false` + ERROR log and the server survives (3 restart attempts, 1 s/2 s/4 s backoff) instead of the oracle's silent swallow. |
| `tests/unit/test_post_wakeword_capture.py` (8) | `internal/endpoint/endpoint_test.go` (8) | ported. Pre-roll ring, trigger, silence-close, max-wait cancel, utterance cap — the oracle's capture logic as a standalone package. The truncation defect is NOT ported. |
| `tests/unit/test_state_store.py` (9) | `internal/events/store_test.go` | ported. Shallow-copy semantics, recent-events/errors caps, scoreboard. |
| `tests/unit/test_terminal_monitor.py` (15) | `internal/monitor/monitor_test.go` (22) | ported + extended. Snapshot render + `EVENT` log-line parity, no TTY required. |
| `tests/unit/test_transcription.py` (13) | `internal/stt/stt_test.go`, `internal/stt/wav_test.go` | ported. Mode dispatch (`local`/`service_strict`/`service_with_fallback`/`mock`), probe-then-transcribe, fallback label; WAV encoding pinned. Deviations #3/#5 reshape the `local` mode semantics. |
| `tests/unit/test_voice_id.py` (10) | `internal/voiceid/voiceid_test.go` (22) | ported + extended. Enrollment, threshold override, no-speakers → `(nil, 0.0, nil)` without touching the embedder. |
| `tests/unit/test_wakeword.py` (14) | `internal/wakeword/wakeword_test.go` | ported. Window scoring, warmup zeroing, cooldown/trigger semantics. |
| `tests/unit/test_whisper_service.py` (11) | `internal/stt/stt_test.go` | adapted. Mode dispatch + probe ported; launcher-command generation and the in-process whisper engine deliberately not ported (deviation #3 — no in-process whisper fallback; `local` is a fallback alias per deviation #5). |

## Go-only additions (no oracle counterpart)

| Go package | Tests | Note |
|---|---|---|
| `internal/llmrelay` | 11 | The Go rewrite adds an optional LLM relay (disabled config answers 503 "llm relay disabled"). The oracle has NO LLM relay — this is a Go addition, not a parity gap. |
| `internal/e2e` | 3 | Task 16 acceptance replay suite (this task). |
| `internal/server` | 13 | Assembly/startup/shutdown order (mapped above from `test_main_entrypoint.py`, listed here because the package itself is a Go-architecture extraction). |

## Approved deviations that reshape test expectations

From `.superpowers/sdd/2026-12-11-go-audio-server-v1/global-constraints.md`:

1. Mic failures surface (`ingress_ok:false` + ERROR log; server survives 3
   restart attempts) — oracle swallowed them.
2. `audio_level_dbfs` is computed (RMS → `20*log10(rms/32768)`, null when no
   audio) — oracle always null.
3. No in-process whisper fallback engine — oracle's `local` mode ran
   faster-whisper in-process.
4. 422/404 bodies are simplified `{"error": "..."}` — status parity, not
   FastAPI `detail` arrays.
5. `stt.mode: "local"` accepted as a `service_with_fallback` alias with a
   warning.

## Known tolerances

- Wakeword parity tolerance ±0.02 (plan-allowed for ONNX backend drift).
- Silero ONNX signature adapted (plan-allowed).
- Hardware-tagged Go tests (microphone ingress/visibility) land in Task 17.