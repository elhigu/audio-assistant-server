# Speak-back (TTS) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the voice server speak agent replies aloud — only `[SAY]`-fenced text, only when the mic side is idle, on the local laptop's default output device — and move batch mode onto the single Hermes session.

**Architecture:** New `internal/sayfence` (pure parser), `internal/tts` (OpenAI-compatible client), `internal/playback` (portaudio output + serial queue with supersede), `internal/speakback` (orchestrates agent_reply → fence → strip → synthesize → play; publishes `tts_spoken`/`tts_skipped`). Half-duplex gate pauses ingestion/wakeword per device while playing. Config-only device metadata (`name`, `location`) for TUI/events; multi-device routing deferred.

**Tech Stack:** Go, portaudio (already a dependency; output streams), gopkg.in/yaml.v3, httptest for hermetic tests.

**Spec:** `docs/superpowers/specs/2026-12-15-speakback-tts-design.md` (approved 2026-12-15, local-laptop-playback scope).

## Global Constraints

- nix-only toolchain; gate: `nix develop -c bash scripts/test.sh > /tmp/<name>.log 2>&1; echo "GATE_EXIT=$?"` (never pipe).
- Hermetic tests only: httptest fakes; NO traffic to 127.0.0.1 / 127.0.0.1; no real TTS calls in tests.
- `internal/llmrelay/streamer_lock_test.go` FROZEN; 2-arg `NewPieceStreamer` keeps compiling.
- Never `git reset --hard`, no bare stash; dirty files (opencode.json, .claude/, .opencode/, hud-capture.sh, watch-status.sh) untouched; never push.
- Commit trailer: `Co-Authored-By: Claude Code <noreply@anthropic.com>`.
- Secrets: nothing new reads `~/hermes.env`; TTS config holds no secrets.
- TTS timeouts ≥ 120 s; one synthesis request at a time (queue-serialized).

## Review Focus

1. No valid `[SAY]` block → silence + `tts_skipped{reason:no-say-block}` — never guess.
2. Wake phrase inside a `[SAY]` block → stripped; empty after strip → silence.
3. Two replies close together → never interleaved audio; older queued text superseded with an event.
4. Reply lands while an utterance is still transcribing → playback waits for close/queue drain.
5. During playback → mic ingestion + wakeword paused for that device; resume after drain; both mic and UDP paths covered.
6. Unknown/partial `devices:` metadata → defaults, never a crash; TUI shows raw id.
7. TTS service down/timeout → `tts_skipped{reason:synth-error}`, server keeps running.
8. Batch mode → one run per utterance on the configured session, bounded poll, honest outcome.
9. Multi-chunk utterance → exactly ONE Telegram message with combined text; Telegram failure never blocks/duplicates; token never in config/events/logs.

---

### Task 1: `internal/sayfence` — speech-contract parser

**Files:**
- Create: `internal/sayfence/sayfence.go`
- Test: `internal/sayfence/sayfence_test.go`

**Interfaces:**
- Produces: `Parse(reply string) (spoken []string, ok bool)` — ordered `[SAY]…[/SAY]` blocks; `ok=false` when none well-formed (unclosed/empty). `StripWakePhrase(spoken []string, wakePhrase string) []string` — case-insensitive whole-phrase removal, punctuation-aware, empties dropped.

- [ ] **Step 1: Write failing tests** — happy path (one block), multi-block order, no block → `ok=false`, unclosed fence → `ok=false`, empty block → `ok=false`, markers not in output, wake strip ("Hey Jarvis, hello" → "hello"; "hey jarvis" case-insensitive; phrase-only → empty → dropped), nested literal markers inside block kept verbatim.
- [ ] **Step 2: Run → FAIL.** `nix develop -c go test ./internal/sayfence/ -count=1`
- [ ] **Step 3: Implement** `sayfence.go` (regex/scan based; no new deps).
- [ ] **Step 4: Run → PASS.**
- [ ] **Step 5: Commit** `feat(sayfence): [SAY] block parser + wake-phrase stripping`

### Task 2: `internal/tts` client + `tts:` config section

**Files:**
- Create: `internal/tts/client.go`, `internal/tts/client_test.go`
- Modify: `internal/config/config.go` (TTSConfig), `config/config.yaml`

**Interfaces:**
- Produces: `tts.Config{BaseURL, Model, Voice string; TimeoutSeconds int}`; `Client.Synthesize(ctx, text string) ([]byte, int, error)` → PCM16LE + sampleRate; config `TTS TTSConfig \`yaml:"tts"\`` with `enabled, base_url, model, voice, timeout_seconds (default 120)`.
- Consumes: Task 1 names.

- [ ] **Step 1: Failing tests** — httptest fake returns WAV-free PCM (`response_format:"pcm"`): request shape (`/audio/speech`, JSON body `{model, voice, input, response_format}`), PCM bytes returned, non-200 → typed error, ctx timeout → error. Config: defaults merge (`timeout_seconds=120`), `enabled:false` default.
- [ ] **Step 2: Run → FAIL.**
- [ ] **Step 3: Implement** client + config section (+ YAML comments in config.yaml; keep `tts.enabled: false` default in the shipped config so behavior is opt-in).
- [ ] **Step 4: Run → PASS.**
- [ ] **Step 5: Commit** `feat(tts): OpenAI-compatible speech client + config section`

### Task 3: `internal/playback` — local portaudio output + serial queue with supersede

**Files:**
- Create: `internal/playback/playback.go`, `internal/playback/playback_test.go`
- Modify: (wire-in Task 5 only)

**Interfaces:**
- Produces: `Speaker` interface `Play(ctx, pcm []byte, sampleRate int) error` + `Open() error`/`Close()`; `LocalSpeaker` (portaudio default output, PCM16LE mono); `Queue` — `Enqueue(item Item)`, serial worker, `Item{ID string; DeviceID string; Text string; PCM []byte; Rate int}`; **supersede**: a new Enqueue for the same `SupersedeKey` (exchange id) drops queued-not-started older items (drain callback reports dropped IDs); `Active() bool` (refcount for gate); `Stop(ctx) error`.
- Consumes: nothing from Tasks 1-2 (PCM in).

- [ ] **Step 1: Failing tests** — with a FAKE Speaker (no portaudio in tests): serial order; supersede drops older queued item and reports it; `Active()` true while playing, false after drain; Play error → item reported failed, queue continues; Stop drains and cancels. `LocalSpeaker` construction guarded by build-tag-free seam (fake in tests; portaudio only in production wiring).
- [ ] **Step 2: Run → FAIL.**
- [ ] **Step 3: Implement** (portaudio `Initialize`/`OpenDefaultStream`/`WriteStream` mirroring `internal/audio/mic_portaudio.go` patterns).
- [ ] **Step 4: Run → PASS.**
- [ ] **Step 5: Commit** `feat(playback): local portaudio speaker + serial supersede queue`

### Task 4: Half-duplex gate — pause ingestion + wakeword during playback

**Files:**
- Modify: `internal/orchestrator/orchestrator.go` (gate check in `Process` + per-device pause), `internal/server/server.go` (wire gate to playback `Active()`)
- Test: `internal/orchestrator/orchestrator_gate_test.go`

**Interfaces:**
- Consumes: Task 3 `Queue.Active()`.
- Produces: `Gate` semantics: while `Active()` for device D (or globally in v1), orchestrator drops/pauses frames for D WITHOUT counting as drops-in-error, skips wakeword scoring for D, and emits `playback_paused`/`playback_resumed` events (kind in existing event taxonomy) on transitions.

- [ ] **Step 1: Failing tests** — fake active gate: frames during active produce no wakeword calls and no transcript progress; after inactive, normal processing resumes; transition events emitted exactly once each.
- [ ] **Step 2: Run → FAIL.**
- [ ] **Step 3: Implement** gate in orchestrator + server wiring (poll or callback from queue drain).
- [ ] **Step 4: Run → PASS.**
- [ ] **Step 5: Commit** `feat(orchestrator): half-duplex playback gate`

### Task 5: `internal/speakback` — orchestration, events, TUI, wiring

**Files:**
- Create: `internal/speakback/speakback.go`, `internal/speakback/speakback_test.go`
- Modify: `internal/server/server.go` (wire on agent_reply), `internal/tui/view.go`/`model.go` (`tts_spoken`/`tts_skipped` rows + `speak: on|off` line), `internal/telemetry/recorder.go` (counters), `config/config.yaml` (enable in local config? default stays false)

**Interfaces:**
- Consumes: Tasks 1-4.
- Produces: `Service.OnAgentReply(ev)` flow: parse → strip → (empty ⇒ `tts_skipped`) → synthesize (error ⇒ `tts_skipped{reason:synth-error}`) → enqueue; events via orchestrator's publish path (record-then-publish, nil-safe like `publishLLMSend`); telemetry counters `spoken`, `skipped_no_block`, `skipped_superseded`, `skipped_synth_error`, mean synth latency.

- [ ] **Step 1: Failing tests** — full hermetic chain with fake TTS + fake speaker: no-block → skipped event only; happy path → spoken event with text+device label (from `devices:` metadata when present, raw id otherwise); supersede → `tts_skipped{reason:superseded}`; synth error → skipped event; disabled config → zero side effects.
- [ ] **Step 2: Run → FAIL.**
- [ ] **Step 3: Implement** service + wiring + TUI rows (`speak:` line next to `send:`/`llm:`; new event kinds styled consistently).
- [ ] **Step 4: Run → PASS; full gate green.**
- [ ] **Step 5: Commit** `feat(speakback): agent replies spoken via [SAY] fence, half-duplex, events+telemetry`

### Task 6: Batch mode onto the Hermes session

**Files:**
- Modify: `internal/llmrelay/streamer.go` (`deliverBatch`), `internal/llmrelay/streamer_modes_test.go` (batch pins), README (batch description)
- Test: existing batch tests updated; frozen lock test untouched.

**Interfaces:**
- Consumes: `StartRun`, `finalizeRunOutcome`, `ErrRunConflict` (already on master after a9fb0de).

- [ ] **Step 1: Failing test** — batch exchange: fake gateway records ONE run POST on the configured session (no `/chat/completions` — tripwire), terminal polled with bounded budget, reply published as `agent_reply`, telemetry runs=1.
- [ ] **Step 2: Run → FAIL.**
- [ ] **Step 3: Implement** batch → run on session (bare transcript input; 409 → single replacement per existing conventions; ambiguous start → suppression).
- [ ] **Step 4: Run → PASS.**
- [ ] **Step 5: Commit** `feat(llmrelay): batch mode delivers a run on the Hermes session`

### Task 7: Telegram mirror — one response per utterance

**Files:**
- Create: `internal/speakback/telegram.go`, `internal/speakback/telegram_test.go`
- Modify: `internal/config/config.go` (TelegramConfig), `config/config.yaml` (commented section, default disabled)

**Interfaces:**
- Produces: `telegram.Sender.Send(ctx, text string) error` via Bot API `POST {base_url}/bot{token}/sendMessage` (`chat_id`, `text`); config `Telegram TelegramConfig \`yaml:"telegram"\`` with `enabled, bot_token_env (default TELEGRAM_BOT_TOKEN), chat_id, base_url (default https://api.telegram.org)`. Token read from env at call time; NEVER logged/echoed.
- Consumes: Task 5 speakback exchange finalization.

- [ ] **Step 1: Failing tests** — httptest fake Telegram: 3-chunk steer exchange → exactly ONE sendMessage with combined text; supersede → one message with superseding text; send failure → `tts_skipped{reason:telegram-error}` event, playback unaffected; disabled → zero calls; token absent from event/log output (grep assertion).
- [ ] **Step 2: Run → FAIL.**
- [ ] **Step 3: Implement** sender + wiring into speakback finalization (once per exchange key).
- [ ] **Step 4: Run → PASS.**
- [ ] **Step 5: Commit** `feat(speakback): Telegram mirror — one response per utterance`

### Task 8: Docs + device metadata display

**Files:**
- Modify: `README.md` (speak-back section, config sample), `config/config.yaml` (comments), `docs/superpowers/specs/2026-12-15-speakback-tts-design.md` (Status: implemented), `internal/tui/view.go` (DEVICES rows show `name · location` from `devices:` map)

- [ ] **Step 1: Failing test** — TUI device row with metadata renders `name · location`; unknown id renders raw id.
- [ ] **Step 2: Implement** docs + row rendering.
- [ ] **Step 3: Full gate green. Commit** `docs: speak-back rollout — README, config, design status, device labels`

---

## Execution order

Tasks 1→2→3→4 strictly sequential (interfaces build on each other); 5 after 1-4; 6 independent (can run before/parallel with 5 by a separate worker, must merge before 8); 7 after 5; 8 last. Single implementer recommended (tight coupling); reviewer after; integrator merges with full gate.