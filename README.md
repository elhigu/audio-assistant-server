# Audio Monitoring Benchmark

A local-first benchmark application for measuring coding model capabilities in building audio processing systems.

## Overview

This repository contains a Go service (`cmd/audio-server`, `internal/`) that:

- Ingests PCM audio from UDP and an optional local microphone
- Detects the wake phrase "Hey Jarvis" using an openWakeWord-compatible ONNX pipeline
- Identifies known speakers from enrolled voice samples (ONNX embedder + cosine similarity)
- Transcribes post-wakeword speech via a Whisper-compatible HTTP service — monologues longer than the utterance cap continue automatically while the speaker is still talking, transcribed in consecutive segments instead of dropping the remainder (built-in cap default 30 s; the shipped deployment config pins 120 s with up to 6 auto-continuation segments)
- Exposes status and events over REST and WebSocket
- Emits useful first-phase monitor output

> **Historical note:** this service is a Go rewrite of an original Python
> oracle (`src/audio_server` + a pytest suite). The oracle was declared
> deprecated and **removed** on 2026-12-12 (commit `7fbda6b`, on top of
> pre-removal commit `cd059d8`). The oracle→Go parity record survives in
> [`docs/PARITY.md`](docs/PARITY.md); historical implementation records are
> in `docs/IMPLEMENTATION_NOTES.md`, `docs/plans/`, and `docs/superpowers/`.

## Architecture

The Go module follows the same UI-agnostic core design the oracle established:

**Core (`internal/`):**
- Audio frame/buffer handling and UDP ingestion (`internal/ingest/`)
- Wakeword scoring reproducing the openWakeWord 0.4.0 frontend in Go (`internal/wakeword/`)
- Silero VAD endpointing (`internal/vad/`, `internal/endpoint/`)
- Speaker matching via an ONNX resemblyzer embedder (`internal/voiceid/`)
- STT client for Whisper-compatible HTTP services (`internal/stt/`)
- LLM chat relay (`internal/llmrelay/`)
- Event bus, store, and detection events (`internal/events/`)
- Orchestrator wiring the pipeline (`internal/orchestrator/`)

**Adapters:**
- UDP input (`internal/ingest/udp.go`)
- Microphone input via PortAudio, behind the `portaudio` build tag (`internal/audio/mic_portaudio.go`; the untagged default is a stub that degrades loudly)
- REST/WebSocket API (FastAPI-parity shapes) (`internal/api/`)
- Terminal monitor (`internal/monitor/`)
- TUI dashboard (`internal/tui/`, Bubble Tea) — replaces the monitor on a real terminal

## Development Environment

Use `nix develop` as the primary development environment:

```bash
nix develop
bash scripts/test.sh        # full Go gate: gofmt + race-enabled tests
```

The dev shell exports `GOFLAGS=-tags=portaudio`, so plain `go run` gets the
real PortAudio microphone. It also creates a `.venv` (via `uv`) that is
**tooling-only**: it exists for `scripts/export_speaker_model.py` (regenerates
the gitignored speaker model), `scripts/dump_wakeword_scores.py` (parity
goldens), and `scripts/fetch_models.sh` (stages the ONNX model files from the
openwakeword package). The Go server itself needs no Python at runtime.

## Running Tests

Full gate (tag-agnostic, race-enabled, gofmt-checked):

```bash
nix develop -c bash scripts/test.sh
```

Hardware tests (require a real microphone; both build tags required):

```bash
RUN_HARDWARE_TESTS=1 nix develop -c go test -tags "hardware portaudio" ./internal/audio/ -v
```

### Test Categories

- **Unit tests**: per-package `*_test.go` (config, ingest, endpoint, voiceid, wakeword, …)
- **Parity tests**: `internal/wakeword/parity_test.go` against committed oracle scores (`internal/wakeword/testdata/parity_scores.json`)
- **E2E tests**: `internal/e2e/replay_test.go` — full-pipeline replay over fixture audio (`test_assets/`)
- **Hardware tests**: `internal/audio/mic_hardware_test.go`, gated behind `RUN_HARDWARE_TESTS=1`

## Configuration

Configuration is loaded from `config/config.yaml` (override the path with
`--config` or `$AUDIO_SERVER_CONFIG`). Shipped defaults:

```yaml
wake_phrase: "Hey Jarvis"
wakeword:
  backend: "openwakeword"
  threshold: 0.5            # single-window score >= threshold triggers
  cooldown_seconds: 2.0     # minimum gap between triggers per phrase
endpointing:
  # Shipped deployment value (owner directive 2026-12-13): a 2-minute
  # utterance is force-closed at the cap and AUTO-CONTINUED while the
  # speaker is still talking (up to endpointing.max_auto_continuations
  # segments, default 6); the built-in default when the key is absent
  # is 30 s.
  max_utterance_seconds: 120
udp:
  host: "0.0.0.0"           # raw PCM16LE datagrams (80ms/2560B chunks recommended)
  port: 5005
microphone:
  enabled: false            # or pass --microphone on the command line
speaker_id:
  accept_threshold: 0.80    # cosine similarity floor for a speaker match
stt:
  mode: "service_with_fallback"  # service_strict | service_with_fallback | mock | local
  local_model: "tiny"
  local_model_path: null    # optional pre-downloaded model dir
  service_base_url: "http://127.0.0.1:9899"  # whisper.cpp-compatible API
  probe_timeout_seconds: 2.0
  wyoming_url: "tcp://127.0.0.1:10300"  # wyoming streaming STT; empty disables it
  wyoming_language: ""      # empty = auto-detect (owner directive: never pin a language)
  wyoming_timeout_seconds: 10 # bound on waiting for the final transcript
api:
  host: "127.0.0.1"
  port: 8080
llm:
  enabled: true              # LLM chat relay (Go addition): POST /api/llm/chat
  auto_send: true            # auto-send each transcript to the LLM with conversation history (one in-flight request; default false)
  stream_pieces: true        # deliver LOCKED words to Hermes as they are confirmed (see below)
  send_mode: steer           # batch | steer | cumulative — the streaming strategy
  hermes:
    base_url: "http://127.0.0.1:8642/v1"  # or the Mac's mDNS name http://<mac>.local:8642/v1
    model: "hermes-agent"
    session_id: "audio-server-voice"
    timeout_seconds: 300
    env_file: "~/hermes.env" # API_SERVER_KEY lives here — never in this file
  base_url: "http://127.0.0.1:1234/v1"
  model: ""                  # empty = whatever model the server has loaded
tts:
  enabled: false             # speak-back: [SAY]…[/SAY] fences are spoken (opt-in)
  base_url: ""               # OpenAI-compatible /audio/speech (required when enabled)
  model: "supertonic-3"      # required when enabled (the server's loaded model; "" is rejected)
  voice: "F1"                # Supertonic 3 voice; Kokoro-FastAPI used "af_heart"
  language: "fi"             # per-request "lang" hint; empty omits the field
  timeout_seconds: 120
# telegram:                  # opt-in mirror: one message per utterance (needs tts.enabled)
#   enabled: false
#   bot_token_env: "TELEGRAM_BOT_TOKEN"  # token read from env at call time — never here
#   chat_id: "123456789"
#   base_url: "https://api.telegram.org"
# devices:                   # optional device metadata (labels in the TUI + spoken events)
#   mic-local: { name: "Kitchen sat", location: "kitchen" }
```

STT modes: `service_with_fallback` (shipped) prefers the remote
whisper.cpp API and degrades cleanly when unreachable; `service_strict`
requires the HTTP service; `mock` is a strict-like fail-fast used with the
built-in test server. `local` (the oracle's in-process faster-whisper mode)
is accepted only as a legacy alias and resolves to the fallback mode with a
warning — the Go rewrite ships no in-process whisper engine.

With `wyoming_url` set (and a service mode active), utterance audio is
streamed to the wyoming STT server while the speaker talks, and the final
transcript comes from that stream; the HTTP service above stays as the
fallback whenever the stream fails. An empty `wyoming_url` keeps the
feature off.

## Running the server

Model files must be staged first (see step 2 of
[`docs/RUNBOOK-cutover.md`](docs/RUNBOOK-cutover.md) for the full procedure):

```bash
bash scripts/fetch_models.sh
.venv/bin/python scripts/export_speaker_model.py   # speaker model (tooling venv)
```

Build and run with Nix (the packaged binary needs no dev shell — its
wrapper carries the locked runtime libraries):

```bash
nix build
./result/bin/audio-server --config config/config.yaml --microphone
# or run in one shot:
nix run .#
```

Inside `nix develop`, a plain `go run ./cmd/audio-server --config
config/config.yaml --microphone` works — the shell exports
`GOFLAGS=-tags=portaudio`. Outside the dev shell you must pass
`-tags portaudio` explicitly, or the server builds with the untagged mic stub
and serves without a microphone (it logs an ERROR and `/api/devices` shows
the microphone `ingress_ok:false`). The server must run **from the repo
root**: the model paths are CWD-relative hardcoded vars in
`internal/server/server.go`. See `docs/RUNBOOK-cutover.md` for the full
build/run/cutover procedure and the rollback procedure.

UDP senders should push 16 kHz mono PCM16 little-endian chunks (2560-byte
datagrams = one 80 ms window is ideal). The ingest pump enlarges the kernel
receive buffer (4 MB request, capped by `net.core.rmem_max`); benchmark
senders that push audio faster than real time depend on it.

### Dashboard (TUI) mode

When the server's monitoring is enabled **and** stdout is a real terminal
**and** `TERM` is not `dumb`, the periodic line monitor is replaced by a
full-screen Bubble Tea dashboard (`internal/tui/`). It shows a header
(uptime, STT mode/availability, wyoming on/off, LLM auto-send state),
per-device ingress with a dBFS level bar, the wakeword scoreboard, the
newest events (color-coded by type, each carrying a compact STT-path badge
— `[wyoming]` / `[fallback]` / `[buffered]` — when the event records which
transcription path produced its text), the last LLM reply or error, and key
hints — polled every 500 ms with instant redraws on bus events. While a
streaming STT utterance is in flight, a heading-less STREAM line between
WAKE and EVENTS shows the latest partial live (see
[Real-time streaming STT](#real-time-streaming-stt) below); the final
transcript lands in EVENTS + DETAIL as usual. It renders down to small
terminals without overflowing.

Keys: `↑`/`↓` (or `k`/`j`) move the selection through the event list,
`PgUp`/`PgDn` page, `Home`/`End` jump to the oldest/newest event, `f`
re-enables follow mode (the list otherwise pauses on new events and shows
a `+N new (f to follow)` counter), `c` clears the LLM conversation
history, and `m` cycles the Hermes streaming send-mode (batch → steer →
cumulative; a no-op when streaming is off). The selected event's full, untruncated details — complete
transcript, timestamp, device, speaker + confidence, wakeword phrase +
scores, error text — render in a DETAIL section between EVENTS and LLM.
When the auto-send history remembers the reply to the selected
transcription, the DETAIL section shows that paired LLM reply in full
right below the transcript (word-wrapped, never truncated). `q` or
`Ctrl+C` leaves the dashboard (the alternate screen is always restored)
and triggers the same graceful shutdown as SIGINT/SIGTERM.

The LLM panel also shows `history: N` — the number of conversation turns
the auto-sender keeps. With `llm.auto_send` enabled, each transcript is
sent to the LLM together with the history of prior exchanges (the last up
to 20 completed turns, oldest evicted first), so the LLM remembers the
discussion between messages instead of starting blank. The history is
kept until cleared: `c` empties it (the last reply stays visible), and it
is in-memory only — a server restart clears it. Failed turns never enter
the history.

Fallbacks to the line monitor:

- run with `--no-monitor` (no terminal UI at all), or
- run with stdout not a terminal (piped output, CI) or `TERM=dumb` — the
  classic line monitor runs unchanged.

### Real-time streaming STT

Live partial transcripts require a wyoming server built from
[OHF-Voice/wyoming-faster-whisper](https://github.com/OHF-Voice/wyoming-faster-whisper)
dated 2026-11-17 or later (current release: v3.12.0). Check that the
Qwen3 ASR backend is present with:

```bash
wyoming-faster-whisper --help | grep qwen3
```

Launch it with the Qwen3 streaming backend:

```bash
wyoming-faster-whisper --stt-library qwen3-asr --qwen3-asr-streaming
```

Optional flags: `--vad-clip qwen3-asr` so the final pass starts as soon as
the speaker stops (VAD clipping on the Qwen3 front end), and
`--language fi` to pin the language (omit it to let the server
auto-detect). The shipped config leaves `stt.wyoming_language` empty — the
session omits the language key and the server auto-detects (owner directive:
never pin a language).

The model is `rhasspy/qwen3-asr-0.6b-onnx-int4-merged` (revision-pinned
upstream); it downloads automatically on first use, so the first utterance
after a fresh install is slower. Finnish is supported by qwen3-asr — the
sherpa streaming backend supports de/en/es/fr ONLY, so do not use it for
Finnish.

The client already streams `audio-chunk` events while the speaker talks (set
`stt.wyoming_url` in the config; see the Configuration section). With the
dashboard running, the STREAM section shows partials live as they arrive —
they are a TUI-only side channel and never appear as events on the bus —
and the final transcript lands in EVENTS (with its `[wyoming]` STT-path
badge; `[fallback]` or `[buffered]` when the stream failed or was absent)
+ DETAIL as usual.

### Hermes voice streaming delivery

With `llm.enabled && llm.auto_send && llm.stream_pieces` and a resolvable
Hermes API key + `llm.hermes.base_url`, confirmed speech is delivered to the
Hermes home-automation agent as it is spoken. Only **locked words** are ever
sent — a word a later STT snapshot could still revise never leaves the
process (two-snapshot confirmation plus a 3-word speculative margin).
`llm.send_mode` picks the strategy:

- **batch** — nothing is sent while the utterance grows; on the final
  transcript the streamer starts ONE Hermes run on the configured session
  (transcript folded into the batch framing preamble) and acts on its
  polled terminal reply.
- **steer** (default) — the first locked words start a Hermes run
  (framing preamble folded in; `session_id` keeps continuity across
  exchanges); each later release is
  steered into the running run as a delta, rollback corrections go in as
  `[correction]` steers, and a wake-word interruption stops the run. If the
  run finished between a steer and its delivery (HTTP 409), the pending
  steer is replayed into a new run with the same session.
- **cumulative** — each throttled release starts a Hermes **run** carrying
  all locked words so far on ONE session for the whole utterance (the
  session-opening run folds in the framing preamble; each run is polled to
  its terminal state before the next send), closed by an authoritative
  `[FINAL]` run that may revise earlier fragments.

Every folded preamble (cumulative/steer session-opening, batch close) carries the
speak-back contract: mid-utterance messages drive IMMEDIATE actions (lights etc.),
spoken replies are reserved for the authoritative final delivery wrapped in
`[SAY]...[/SAY]` blocks (`internal/sayfence`) — all other reply text is logged only.

Terminal agent replies are published as `agent_reply` events on the bus
(never the events Store). The TUI cycles the mode with **`m`** (batch →
steer → cumulative → batch) and shows it as `send: <mode>` in the LLM panel.

**Key fallback:** the Hermes API key is read once at startup, from
`API_SERVER_KEY` in `llm.hermes.env_file` (default `~/hermes.env`; the
`HERMES_API_KEY` process env var takes precedence). If the key is missing
or `hermes.base_url` is empty, the server logs one warning
(`Hermes streaming disabled; falling back to AutoSender path`) and keeps the
classic LM Studio AutoSender behavior — the top-level `llm.base_url`/`model`
(LM Studio) are unchanged and remain the relay/fallback target.

> **Streaming-STT dependency:** steer and cumulative modes only receive live
> partials when wyoming streaming STT is configured (`stt.wyoming_url` set).
> Without it, delivery degrades to final-transcript-only — `speech_detected`
> still delivers in all three modes, just never mid-utterance.

`GET /api/telemetry` reports the streaming recorder's snapshot: recent
per-exchange records (newest first, ring of 200 — timings, run/steer/correction
counts, outcome) plus per-mode aggregates (count, mean latencies, mean
steers, mean input chars). The route is absent (404) when streaming is off.

### Speak-back (TTS)

With `tts.enabled`, terminal agent replies are spoken on the local output
device — but only what the agent fences for speech: an agent reply
containing at least one non-empty `[SAY]…[/SAY]` block is parsed, the wake
phrase is stripped, the blocks are synthesized via the OpenAI-compatible
`/audio/speech` endpoint (`tts.base_url`) and played back. A reply without
a well-formed block is NEVER spoken. One response plays per device: a new
reply supersedes an un-started one (half-duplex — a reply spoken while
speech is being captured pauses the gate).

Outcomes are observable as `tts_spoken` / `tts_skipped` events (skip
reasons: `no-say-block`, `empty-after-wake-strip`, `synth-error`,
`superseded`, `play-error`), counted in the telemetry speak counters, and
shown in the TUI (`speak: on|off`, colored event rows).

With `telegram.enabled` (and `tts.enabled`), the same spoken text is
mirrored as ONE Bot API `sendMessage` per utterance — sent when the next
wakeword closes the exchange (or at shutdown). A send failure publishes
`tts_skipped{reason:telegram-error}` and never affects playback. The bot
token is read from the `telegram.bot_token_env` environment variable at
call time; it is never stored in config, logs or events.

Design + plan: `docs/superpowers/specs/2026-12-15-speakback-tts-design.md`,
`docs/superpowers/plans/2026-12-15-speakback-tts.md`.

## API Endpoints

- `GET /api/health` - Status, started_at, component values (ok/degraded/error), stt_mode, stt_service_available
- `GET /api/devices` - Per-device ingress state (last_seen, audio level, buffer depth)
- `GET /api/speakers` - Enrolled speaker inventory
- `POST /api/enroll` - Enroll a speaker: `{"speaker_id": str, "name"?: str, "samples"?: [base64 of raw PCM16LE mono 16kHz — no WAV header]}` → 200/400/409/422/503
- `GET /api/events/history?limit=50` - Recent detection events, newest first, full field serialization
- `POST /api/llm/chat` - LLM relay (Go addition): proxies to the configured OpenAI-compatible server; 503 when the relay is disabled
- `GET /api/telemetry` - Hermes streaming telemetry: recent per-exchange records (newest first) + per-mode aggregates; the route is absent (404) when streaming delivery is off
- `WS /ws/events` - Broadcasts `{"type": "event", "data": {…DetectionEvent fields…}}`; send text `ping`, receive `pong`

## Test Fixtures

Audio fixtures are defined in `test_assets/audio/manifest.yaml`. The wav files
themselves are NOT shipped (they are personal voice recordings, gitignored);
collect or synthesize them locally per the manifest. Every fixture-dependent
test skips itself when a fixture or model is absent, so the default suite stays
green on a fresh clone. Required fixtures:

- Wakeword positive samples (per enrolled speaker)
- Wakeword negative samples (per enrolled speaker)
- Enrollment samples (3 per speaker, 2 speakers = 6 total)
- Holdout samples (known and unknown speakers)
- Transcription reference sample
- Long-utterance fixture for the e2e replay test (`test_assets/endpointing/speaker_a_long_01.wav`, regenerated by `scripts/make_long_fixture.py`)

## Benchmark Intent

This repository serves as a benchmark contract for testing whether a coding model can:

1. Follow clear architecture guidance from design documents
2. Produce working core functionality with proper abstractions
3. Deliver reliable unit, integration, E2E, and hardware tests
4. Maintain a clean UI-agnostic architecture where adapters consume the core
5. Support HTTP-based STT backends with clean degradation

## Repository Structure

```text
cmd/audio-server/     # main package (flags: --config, --microphone, --no-monitor)
internal/
├── api/              # REST/WebSocket adapters (parity with the oracle's shapes)
├── audio/            # microphone input (PortAudio behind build tag; hardware tests)
├── config/           # config loading, defaults, deep-merge semantics
├── e2e/              # full-pipeline replay tests over fixtures
├── endpoint/         # endpointing machine (silence threshold, max utterance)
├── events/           # event bus, store, ISO serialization
├── hermes/           # Hermes agent client (chat completions + runs/steer) + API key resolver
├── ingest/           # UDP input, ring buffer, byte parsing
├── llmrelay/         # LLM chat relay (OpenAI-compatible proxy)
├── monitor/          # terminal monitor
├── orchestrator/     # pipeline wiring
├── ortenv/           # onnxruntime environment bootstrap
├── server/           # server assembly, mic stub/tagged variants
├── telemetry/        # per-exchange streaming telemetry recorder
├── stt/              # Whisper-compatible HTTP STT client + mock server
├── tui/              # Bubble Tea dashboard (TTY mode)
├── vad/              # Silero VAD
├── voiceid/          # speaker embedder (ONNX resemblyzer)
└── wakeword/         # openWakeWord-compatible scorer + parity tests

config/config.yaml    # runtime configuration
test_assets/          # fixture manifest (the gitignored wav recordings are local-only)
scripts/              # tooling: fetch_models.sh, export_speaker_model.py,
                      #   dump_wakeword_scores.py, make_long_fixture.py, test.sh
docs/                 # PARITY.md (oracle→Go record), RUNBOOK-cutover.md, plans
flake.nix             # Nix dev shell + packaged binary
```

## Acceptance Criteria

An implementation passes the benchmark when it:

- Follows this architecture closely enough to keep the core UI-agnostic
- Runs locally through the Nix development environment
- Passes the required non-hardware test suite
- Passes fixture-driven E2E checks
- Reports STT service availability correctly

## License

MIT License