# Speak-back (TTS) design

Date: 2026-12-15 · Status: implemented (2026-12-15) · Supersedes nothing; extends
`2026-12-13-hermes-voice-streaming-design.md`.

## Intent and why

The system currently only listens. Owner directives (2026-12-15):

1. The agent should **sometimes talk back** — the LLM must clearly state which
   parts of a response are to be **said out loud** by the client.
2. It must **not start speaking while the owner is still talking** (voice
   listening still transcribing).
3. It must **never say the wake word** out loud.
4. All Hermes messages stay on **one session** for now (session-clearing is a
   possible future refinement so the bot sees only the latest context).
5. Audio backends: **Kokoro-82M locally**, **Chatterbox** when deployed to the
   home server — engine choice must be a config swap.
6. Playback must support **multiple output devices**, routed by **which mic
   input the utterance came from**, with a default.
7. Telegram: Hermes keeps answering Telegram conversations in its own
   session; **additionally** (owner update 2026-12-15) this app mirrors the
   spoken `[SAY]` answer of a voice utterance back to Telegram — **exactly
   ONE Telegram response per utterance, even when the input arrives in
   multiple chunks** (steer deltas / cumulative prefixes). The playback
   router stays the seam for future routing options.
8. **Every microphone carries metadata** (name, room/location, etc.) so the
   system knows *where* a voice came from — used for playback routing, TUI
   display, and events. Metadata should ultimately come from Home Assistant's
   device registry when the mic is registered there (HA already stores name +
   area); local config is the override/fallback. (Owner idea 2026-12-15; HA
   integration is a future seam, config-only for this build.)

## Goals

- G1. A spoken-text contract: only explicitly fenced text is synthesized.
- G2. Half-duplex playback: mic ingestion and wakeword paused while audio plays.
- G3. Device-routed playback (source device → output device, default fallback).
- G4. Engine-agnostic TTS client (OpenAI-compatible `/v1/audio/speech`).
- G5. Observable: TUI events + telemetry for spoken vs logged text.
- G6. (Fold-in) **batch mode also delivers on the Hermes session** — every mode
  (steer/cumulative/batch) now targets one session; batch keeps its
  one-request-per-utterance shape, moved from Path A chat to a Path B run on
  the configured `session_id`.

## Non-goals / anti-goals

- No barge-in / echo cancellation (half-duplex only; AEC is a future project).
- ~~No Telegram mirroring from this app.~~ (Superseded by goal 7 / §4b,
  owner update 2026-12-15: mirroring IS in scope.)
- No session clearing/rotation yet (future).
- Anti-goal: never guess what to speak — no valid `[SAY]` block (and no
  unambiguous single-unclosed-fence lenient case) means silence.
- Anti-goal: never synthesize or play the wake-word phrase.

## Constraints

- nix-only toolchain; full gate `scripts/test.sh` green before merge.
- Hermetic tests only (httptest fakes); no LAN traffic from tests.
- `streamer_lock_test.go` frozen; 2-arg `NewPieceStreamer` stays compiling.
- API-key secrecy rules unchanged (nothing new reads `~/hermes.env`).
- One active run per client; never blind-retry run-creating POSTs.

## Approaches considered

- **Marker contract**: (a) `[SAY]…[/SAY]` fence — chosen by owner; (b) speak
  whole reply; (c) JSON envelope. Fence is regex-parseable, tolerant of model
  slips, and strips cleanly.
- **Duplex**: (a) half-duplex pause — chosen by owner; (b) barge-in + AEC
  (rejected: complexity, no current value).
- **Playback**: (a) device-routed local playback — chosen by owner (multi
  device, routed by source mic); (b) HTTP stream to a client (rejected for now).
- **Engine**: single OpenAI-compatible client chosen over per-engine adapters;
  Kokoro-FastAPI and Chatterbox both expose `/v1/audio/speech`.

## Design

### 0. Device metadata (`devices:` config section)

- New top-level config map `devices: {<device-id>: {name, location, speaker?}}`:
  - `name` — human label ("Kitchen sat", "Desk mic"); `location` — room/area
    ("kitchen", "office"); `speaker?` — optional per-device output-device
    override (see §3 routing precedence).
  - Device ids: the local microphone gets a stable id (e.g. `mic-local`,
    configurable via `microphone.device_id`); UDP sources register under their
    source id. Unknown ids fall back to defaults everywhere (no crash).
- Consumers: TUI DEVICES rows show `name · location`; `tts_spoken`/
  `tts_skipped` events carry the device label. Playback in v1 goes to the
  local default output device; the future router resolves
  `devices[id].speaker` → `tts.devices[id|"*"]` → default (deferred, §3).
- **Home Assistant seam (future, not built):** when a mic is registered in HA
  (Wyoming satellite / HA voice device), HA's device registry **already holds
  the metadata** — name and area/location. The planned integration resolves a
  device's label from HA first, with the local `devices:` map as override and
  fallback for devices HA doesn't know. Id/room naming follows HA's
  area/satellite vocabulary so the mapping needs no schema change. Until then
  (this build): metadata is config-only.

### 1. `internal/sayfence` — the speech contract

- `Parse(reply string) (spoken []string, ok bool)`: extracts every
  `[SAY]…[/SAY]` block, in order. `ok=false` when no well-formed block exists
  (empty content) → caller speaks nothing.
- Lenient fallback (owner decision 2026-12-16, after a live reply opened
  `[SAY]` but never closed it): when the strict scan finds nothing and the
  reply carries EXACTLY ONE opener and NO closer anywhere, the text after the
  opener is spoken (trimmed; empty → silence). Multiple openers with no
  closers stay ambiguous → silence. Preambles additionally instruct the agent
  to ALWAYS close every block.
- Deterministic multi-block rule: blocks are concatenated with a single space
  separator; nested/duplicated markers inside a block are literal text.
- `StripWakePhrase(spoken, wakePhrase string) string`: case-insensitive removal
  of the configured wake phrase ("Hey Jarvis") from spoken text (whole-phrase
  matches only, punctuation-aware), applied before synthesis. If the result is
  empty → nothing to play.
- Marker text itself never reaches the synthesizer or the speaker.

### 2. `internal/tts` — engine client

- `Client.Synthesize(ctx, text) ([]byte PCM16LE, sampleRate int, err error)`
  against `{base_url}/audio/speech` with `{model, voice, input,
  response_format:"pcm"}`; timeout ≥ 120 s; one request at a time per client
  (serialized by the playback queue).
- Config-driven: `tts.base_url`, `tts.model`, `tts.voice`. Local default
  points at the Kokoro-82M service; home-server Chatterbox = config swap.
- Hermetic httptest tests: request shape, PCM decode, error/timeout mapping.

### 3. Playback router + half-duplex gate

- `internal/playback`: a queue + `Speaker` interface.
  - **v1 scope (owner decision 2026-12-15): local laptop playback** — audio
  plays on this host's default output device via the same audio backend the
  capture path uses. The multi-output-device router (`tts.devices` map,
  `devices[id].speaker`) is deferred; the `Speaker` seam keeps device
  resolution parameterized so routing is a config/impl addition later.
  - Serial playback: one utterance at a time; **a newly enqueued spoken text
    supersedes queued-but-not-yet-started older texts** for the same session
    exchange (stale replies are dropped with an event, never played late).
- **Half-duplex gate**: while any playback is active, the orchestrator pauses
  (a) STT/wyoming ingestion for that device and (b) wakeword scoring. The gate
  is refcounted per device and resumes when the queue drains. A
  `playback_paused`/`playback_resumed` pair of events makes it visible in the TUI.
- Speak-before-talk rule: an agent reply is enqueued only when the utterance is
  fully closed (transcription stopped) — this already holds because replies
  arrive after close in all three modes; the queue enforces serialization
  regardless.

### 4. Wiring and observability

- New `internal/speakback` orchestrates: `agent_reply` event → sayfence.Parse →
  StripWakePhrase → tts.Synthesize → playback enqueue (device = the utterance's
  deviceID). Disabled (`tts.enabled: false`) = pure logging, zero behavior change.
- Events: `tts_spoken` (text, device, bytes) and `tts_skipped` (reason:
  no-say-block | empty-after-wake-strip | superseded) — newest-first in the TUI.
  `playback_started` (device, first_audio_ms, queue_ms, item_id) marks the
  moment the utterance's first audio is handed to the output device;
  first_audio_ms is measured from the agent_reply event's publish timestamp
  (worker backlog included), queue_ms from the first chunk's enqueue.
- Telemetry: counters `spoken`, `skipped_no_block`, `skipped_superseded`,
  mean synth latency.
- TUI LLM panel: `speak: on|off` line next to `send:`/`llm:`.

### 4b. Telegram mirror — one response per utterance

- Config: `telegram: {enabled: false, bot_token_env: "TELEGRAM_BOT_TOKEN",
  chat_id: "", base_url: "https://api.telegram.org"}`. Token read from the
  named env var at call time — never in config files, never logged, never
  echoed in errors (same secrecy rules as API_SERVER_KEY).
- `internal/speakback` sends the **combined spoken text** of an exchange via
  Bot API `sendMessage` **once per exchange** (keyed by exchange/device id):
  chunked inputs (steer deltas, cumulative prefixes) produce ONE message
  carrying the final combined `[SAY]` text, not one per chunk.
- Timing: sent when the exchange's spoken text is finalized (after the last
  piece/close), independent of playback success — a TTS failure does not
  suppress the Telegram mirror and vice versa.
- Supersede interaction: if a newer reply supersedes an unplayed queued one,
  the mirror carries the superseding text only (still exactly one message).
- Failure handling: HTTP error/timeout → `tts_skipped{reason:telegram-error}`
  event + log; never blocks playback; never retried blind beyond one attempt
  (Telegram sendMessage is idempotent-ish but we keep one attempt per
  exchange to honor the "exactly one" rule).
- Hermetic tests: httptest fake Telegram — one-message-per-exchange pin with
  a 3-chunk steer exchange; disabled config → zero calls; token never appears
  in events/logs.

### 5. Batch-mode session fold-in (G6)

- `deliverBatch` switches from `up.Chat` to `StartRun(session, transcript)` +
  the existing bounded terminal-poll machinery; reply surfaced via
  `publishAgentReply` + `MarkOutput`; 409 handled by the same
  `ErrRunConflict` conventions; telemetry `runs` counted. Preamble: batch sends
  the bare transcript (session history carries context).

### Left to the builder

- Exact PCM resampling strategy if the device rate differs from the engine rate
  (linear resample is fine; no new deps).
- Internal event/metadata shapes for the two new event kinds.
- Where the half-duplex gate hooks precisely (orchestrator `Process` entry vs
  ingestion service) — must cover both mic and UDP device paths.
- Kokoro service deployment details (user runs it; config only points at it).

## Review focus (most-likely-to-bite)

1. Model emits no `[SAY]` block (and no single-unclosed lenient case) →
   nothing spoken, `tts_skipped` logged; single unclosed fence → spoken.
2. Model embeds "Hey Jarvis" inside a `[SAY]` block → stripped; empty result → silence.
3. Two replies arrive close together → first plays (or is superseded cleanly); never interleaved audio.
4. Utterance still transcribing when reply lands → playback waits for close (queue serialization).
5. During playback, owner speaks → mic/wakeword paused (no self-echo, no accidental self-wakeword); resumes after drain.
6. Source device unknown/unmapped, or `devices:` entry missing/partial →
   default device used, never a crash; TUI shows the raw id.
7. TTS service down → `tts_skipped` (synth error), audio server keeps running.
8. Batch mode on session → one run per utterance, one session, bounded poll, honest outcome.
9. Multi-chunk utterance (steer/cumulative) → exactly ONE Telegram message
   carrying the combined text; Telegram failure never blocks or duplicates;
   bot token never appears in config, events, or logs.
## Addendum (2026-12-16): engine switch Kokoro → Supertonic 3

Kokoro-FastAPI could not synthesize Finnish at acceptable quality/speed
(RTF ~1 on CPU; whole-text blocking synthesis dominated the ~7 s
reply→speech latency). Research (3-track workflow + ROCm agent) concluded:

- **Engine: Supertonic 3** (`pip install 'supertonic[serve]==1.3.1'`,
  repo archived — pinned). Finnish (`lang: "fi"`) supported; 99M-param
  ONNX model (~400 MB, auto-downloads to `~/.cache/supertonic3/`);
  serves native `POST /v1/tts` + OpenAI-compatible `/v1/audio/speech`
  alias; output 44.1 kHz mono 16-bit WAV (no PCM). All 10 voices are
  multilingual; no separate Finnish voice.
- **Piper rejected** for this slot: only one Finnish voice
  (`fi_FI-harri-medium`, no high tier), engine now GPL-3.0
  (OHF-Voice/piper1-gpl), HTTP server not OpenAI-shaped. Kept as the
  fallback and as the wyoming-piper/HA path.
- **ROCm: no and moot.** Supertonic is CPU-only ONNX (`--use-gpu` raises
  `NotImplementedError`); the pinned onnxruntime 1.23 dropped the ROCm
  EP. CPU already runs ~70× realtime on the M4-Pro-class benchmark; on
  this 24-core Ryzen AI 9 HX 375, measured steps sweep (2.8 s sentence):
  steps=8 → 3.55 s, 4 → 1.86 s, **2 → 1.16 s**, 1 → 0.85 s. The alias
  hard-codes steps=8; the client therefore targets the **native
  `/v1/tts`** endpoint with a configurable `steps` (default 2).
- **Chunked sentence-level synthesis: deferred.** The trace showed the
  dominant term was whole-text synthesis on a ~RTF-1 engine; at steps=2
  a whole reply synthesizes in ~1–2 s, so chunking (split + generation
  counter + `Speaking()` gate widening per the trace sketch) buys little.
  Revisit only if telemetry shows first-audio latency still hurts.
- **Go-side**: `internal/tts` strips the RIFF header and propagates the
  actual sample rate; `internal/speakback` resamples to the speaker's
  24 kHz via the existing `ResamplePCM16`; non-RIFF bodies still fall
  back to raw PCM16LE @ 24 kHz. `tts.model` must be non-empty when
  enabled (Supertonic rejects `model: ""` on the alias; Validate now
  catches it at load). Deploy: venv at `~/.local/share/supertonic/venv`,
  server on 127.0.0.1:7788 (needs `LD_LIBRARY_PATH` to nix gcc lib for
  `libstdc++.so.6` on this host).

## Addendum (2026-12-16): play Supertonic's 44.1 kHz natively

The Go-side note above ("resamples to the speaker's 24 kHz") is stale and
was the cause of horrible audio: `ResamplePCM16` is plain linear
interpolation with no anti-alias filter, so decimating Supertonic's native
44.1 kHz WAV to `SpeakerRate = 24000` aliased everything above 12 kHz into
the audible band (metallic speech). `playback.SpeakerRate` is now 44100 —
Supertonic's native rate, decoupled from `tts.DefaultSampleRate` — so the
enqueue resample and the PortAudio stream open are both identity on the
primary path. The raw-PCM fallback's 24 kHz body still resamples, but
upsampling, where linear interpolation images rather than aliases and is
artifact-tolerant.

## Addendum (2026-12-16): GPU engine switch (audio.cpp Supertonic on Vulkan)

The earlier addendum's engine verdict ("ROCm: no and moot" — Supertonic is
CPU-only ONNX, no GPU path) is superseded; the owner was right. The default
TTS engine is now **audio.cpp v0.9.8 `audiocpp_server` running Supertonic 3
GGUF (`supertonic-3-orig.gguf`, `--family supertonic`) on the Vulkan
backend** (RADV, Radeon 890M iGPU, UMA) at 127.0.0.1:7799, speaking the
OpenAI-compatible `/v1/audio/speech` endpoint. Measured on the 24-core
Ryzen AI 9 HX 375 with a ~7 s Finnish sentence: Python CPU engine 2.39 s
vs audio.cpp Vulkan **0.32 s at steps=8** (0.18 s at steps=4) — ~7x
faster. That removes the first-chunk latency argument for low steps, so
`steps`/`steps_rest` are both 8 now (the StepsRest mechanism stays for
slower engines). Output remains 44.1 kHz mono PCM16 WAV — playback is
unchanged. The Go client gained an `api: native|openai` dialect switch
(`internal/tts`: native `/v1/tts` with `lang`/`steps` vs openai
`/v1/audio/speech` with required `model`, `input`, `language`,
`num_inference_steps`; `speed` is intentionally not sent — the server
default 1.05 matches the Python engine's). The Python CPU server (port
7788) remains the "native" fallback.
