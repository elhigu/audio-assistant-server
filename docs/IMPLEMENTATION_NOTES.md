# Implementation Notes

Phase-1 implementation record for the audio monitoring benchmark. Read this
alongside `docs/plans/2026-03-14-audio-monitoring-benchmark-design.md` and
the implementation plan it was built from.

## Final verification checklist

| Check | Command | Status |
|---|---|---|
| `nix develop` opens | `nix develop -c python --version` | passes (creates + activates `.venv`, installs deps on first entry) |
| Dependencies install with uv | `uv venv && uv pip install -r requirements.txt` | passes (see environment notes below for the two build-time wrinkles) |
| Non-hardware suite | `pytest -m "not hardware"` | 231 passed, 3 deselected |
| Contract tests | `pytest tests/contracts -m "not hardware"` | passes — pinned HTTP shapes, validation errors, WS payload format |
| Fixture-driven e2e | `pytest tests/e2e -m "not hardware"` | passes — UDP-driven positive/known/unknown paths, negative gate, format validation |
| Fixture format validation | `pytest tests/unit/test_audio_fixture_format.py` | passes — wav/PCM16/16000 Hz/mono enforced for all 15 fixtures |
| Non-mock STT check | `pytest tests/e2e/test_transcription_fixture.py` | passes — real faster-whisper `tiny`, ≥80% word overlap on the reference fixture |
| STT service discovery | `pytest tests/integration/test_stt_service_discovery.py tests/integration/test_mock_stt_service.py` | passes — reachable and unreachable cases against the built-in mock server |
| Hardware tests optional | `pytest -m "not hardware"` excludes them; `RUN_HARDWARE_TESTS=1 pytest tests/hardware -v` opts in | passes — skipped without the flag; strict-fails with the flag on hardware-less hosts (by design) |
| Observability | API + WebSocket + terminal monitor | passes — health shape per plan, full event serialization, monitor shows mode/config, ingress, scores, speakers, transcripts, STT state, recent events/errors |

## Environment notes (reproducing the install)

- **Python 3.12** with a uv-managed venv is the verified environment. The
  Nix shell provides 3.11 for fresh shells; all dependencies support it.
- **`resemblyzer` needs a C compiler**: its `webrtcvad` dependency ships no
  wheels for 3.12 and builds from source (`flake.nix` declares `gcc`).
- **`setuptools<81` is pinned**: `webrtcvad` imports `pkg_resources`, which
  setuptools removed in 81.
- **PortAudio is optional at import time**: `sounddevice` is imported lazily
  inside the microphone adapter, so the server runs on hosts without it
  (the mic stream just won't start — logged, not fatal). The Nix shell
  provides PortAudio for hosts that want mic input.
- **openwakeword 0.4.0 API**: `Model(wakeword_model_paths=[...])`; the
  bundled `hey_jarvis_v0.1.onnx` ships inside the package and is resolved
  automatically. onnxruntime's CUDA-provider UserWarning is suppressed at
  load (CPU box noise).
- **faster-whisper `tiny`** downloads from Hugging Face on first use unless
  `stt.local_model_path` points at a pre-downloaded model directory.
- **`PYTHONPATH=src`** is required for `python -m audio_server` — phase 1
  ships no packaging metadata. The root `conftest.py` handles the same
  need for bare `pytest` runs.

## Architectural decisions

- **Injectable seams everywhere**: wakeword clock, voice-ID embedder, and
  transcription backend are constructor seams, so unit tests exercise the
  real matching/normalization logic deterministically without torch or
  whisper; the real backends are covered by gated fixture e2e tests.
- **Single-worker detection executor**: the orchestrator scores wakeword
  frames synchronously on the ingress thread but runs speaker ID +
  transcription on a one-worker `ThreadPoolExecutor`, so multi-second STT
  never blocks UDP ingestion.
- **Event contract**: `wakeword_detected` on trigger, `speech_detected` on
  capture completion (full fields), `detection_error` on downstream
  exceptions. Transcription *backend* failures degrade to
  `[transcription unavailable]` with `is_available=False` (Task 9 contract)
  and surface via `/api/health`'s `stt_service_available`, not as
  detection errors.
- **Store + bus unified**: `_publish` records to the snapshot store *and*
  broadcasts, so API history and WebSocket consumers see the same trail.
- **WebSocket threading**: the bus delivers on arbitrary worker threads;
  the WS handler marshals sends onto the socket's event loop with
  `call_soon_threadsafe` and unsubscribes on disconnect.
- **UDP receive buffer**: benchmark senders push audio ~8x faster than
  real time while the first frame blocks ~1s on wakeword model load. The
  default ~212KB kernel `rcvbuf` dropped datagrams (the post-wakeword
  capture window then never filled). The adapter requests 4MB
  `SO_RCVBUF` (best effort, capped by `net.core.rmem_max`) and a
  stall+burst regression test guards it. Hosts with a smaller `rmem_max`
  should pace senders at or below real time.
- **Production capture windows (1.0s pre / 3.0s post)**: measured
  resemblyzer margins make shorter windows nonviable — post-trigger 3s
  identifies speaker_a at ~0.83–0.85, while 0.5s windows land at
  0.74–0.78, under the 0.80 accept threshold. speaker_b stays ~0.53.

## Measured fixture margins (untuned thresholds)

- Wakeword (threshold 0.5): positives 0.82 / 0.999; non-confusable
  negative 0.0000 (hard gate — must never trigger); confusable negative
  0.4329 (record-only robustness signal, logged by the e2e suite).
- Voice ID (threshold 0.80): holdouts 0.906 / 0.889 against their own
  speaker, ≤0.548 against the other, ≤0.637 for unknowns.
- Remote whisper.cpp (127.0.0.1:9899): 1.00 word overlap on the
  reference fixture (verified once manually, 2026-12-10; the required
  suite uses in-process `tiny` so it never depends on the LAN box).

## STT deployment directive

Per the user directive (2026-12-10), whisper does not need to live in this
app: the shipped `config/config.yaml` uses `service_with_fallback` against
the remote whisper.cpp API at `http://127.0.0.1:9899`. In-process
faster-whisper `tiny` remains the safety net and the non-mock suite check.
`scripts/start_local_whisper_service.sh` launches a local whisper-server
(or the built-in mock) when the remote is unwanted.

## Known limitations (phase 1)

- No packaging metadata — `PYTHONPATH=src` required for `python -m`.
- Speaker profiles are in-memory; restart clears enrollments.
- `position_share` / `location` fields exist in the event contract but no
  localization backend feeds them yet (single-mic topology).
- The terminal monitor refreshes on a fixed interval; no ANSI cursor
  control (renders append-only, TTY-free by design).
- Hardware tests strict-fail when `RUN_HARDWARE_TESTS=1` on hosts without
  a working microphone — intentional, so CI never silently skips them.