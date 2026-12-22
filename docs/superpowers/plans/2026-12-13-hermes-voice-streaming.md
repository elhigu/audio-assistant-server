# Hermes Voice Streaming Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver locked STT words to the Hermes home-automation agent in three selectable send-modes (batch / steer / cumulative) with session continuity, mid-run steering, per-mode telemetry, and a TUI mode switch.

**Architecture:** A new `internal/hermes` client package wraps both Hermes API paths (chat completions + runs/steer) with Bearer auth and a secrets-safe key resolver. The committed locked-words state machine in `PieceStreamer` (`internal/llmrelay/streamer.go`, 71ff0b6) is kept verbatim; its delivery layer is retargeted from LM Studio to the Hermes client behind an `upstream` interface, with mode-specific send strategies. Telemetry is a small recorder package shared by `llmrelay` and the API. Server wiring selects streaming vs AutoSender fallback based on key availability.

**Tech Stack:** Go (nix devShell, `GOFLAGS=-tags=portaudio`), `net/http` + `httptest` (tests are hermetic — never contact the LAN), `log/slog`, Bubble Tea (TUI).

**Spec:** `docs/superpowers/specs/2026-12-13-hermes-voice-streaming-design.md` (approved 2026-12-13, all six adjudications confirmed). API source of truth: `voice-client-integration.md (owner-local copy)` (read it before Task 2 and Task 5).

## Global Constraints

- Toolchain: `nix develop -c` only. Gate command (never pipe its output):
  `nix develop -c bash scripts/test.sh > /tmp/hermes-gate.log 2>&1; echo "GATE_EXIT=$?"` — must print `GATE_EXIT=0`. gofmt clean required.
- **Hermetic tests only.** NEVER make network calls to `127.0.0.1` or `127.0.0.1`. All HTTP tests use `httptest`.
- **Secrets:** the Hermes API key is read ONLY from `API_SERVER_KEY` in the env file (default `~/hermes.env`) or the `HERMES_API_KEY` process env var (takes precedence). Never log, echo, embed in errors, write to config, or commit any key value. The env file holds many other secrets — parse ONLY that one key, never read or surface anything else from it.
- **Hermes rules (doc §6, binding):** never blind-retry a run-creating POST after a timeout; one active run per client; client timeouts ≥ 300 s; ignore any `reasoning_content` field; steer on a non-running run returns `409 run_not_accepting_steer` → start a new run with the same `session_id`.
- `events.Event` has exactly twelve JSON keys with pinned `MarshalJSON` — do not touch the contract. `agent_reply` events reuse it (bus only, never the events Store).
- Wyoming partials NEVER touch the events bus (documented invariant).
- The locked-words state machine (constants `streamMarginWords=3`, `streamMinPieceWords=3`, `commonWordPrefixLen`, `wordsIsPrefix`, `endsSentencePunct`, the `OnPartial` rule) is KEPT unchanged; `streamer_lock_test.go` stays green.
- Do not touch the dirty files (`opencode.json`, `.claude/`, `.opencode/`, `hud-capture.sh`, `watch-status.sh`) or `internal/e2e/replay_test.go`.
- Commit trailer: `Co-Authored-By: Claude Code <noreply@anthropic.com>`. Commit often; never `git reset --hard`, never bare `git stash`.
- The existing LM Studio relay (`/api/llm/chat` handler, `AutoSender`) is unchanged and remains the fallback.

## Review Focus

The five input classes most likely to bite, each pinned to a task's tests:

1. **Hostile env file** (CRLF line endings, quoted values, comments, whitespace padding around `API_SERVER_KEY`, file with `=` in values) — the resolver must trim correctly and errors must never contain file content. Pinned: Task 1 tests.
2. **Steer 409 racing run completion** — a steer that lands as the run finishes must not lose the text: `pending_steer` from the terminal payload is replayed into the next run; a 409 starts a new run with the same `session_id`. Pinned: Task 2 (client maps 409) + Task 5 (streamer replays).
3. **Mode switch mid-exchange** (`m` pressed while an exchange is open or a run is active) — the next send uses the new mode; no panic, no orphaned run state; `-race` clean. Pinned: Task 5 + Task 9 tests.
4. **Hermes unreachable / key absent at startup** — clean single-log fallback to the AutoSender path; no retry storm, no crash. Pinned: Task 7 tests.
5. **Empty or fallback transcripts in steer mode** — no run is started for them and no empty `agent_reply` event is published. Pinned: Task 5 + Task 6 tests.

---

### Task 1: Hermes key resolver

**Files:**
- Create: `internal/hermes/key.go`
- Test: `internal/hermes/key_test.go`

**Interfaces:**
- Produces: `package hermes` with `func ResolveAPIKey(envFile string) (string, error)` — returns the `API_SERVER_KEY` value. Precedence: the `HERMES_API_KEY` process env var (via `os.Getenv`) wins when non-empty; otherwise read `envFile`, expanding a leading `~/`, and extract ONLY the `API_SERVER_KEY=` line. Error cases: env file missing/unreadable → error; key absent/empty → error. Error strings must never contain file content or the key value (only the path and the reason).

Parsing rule (pin in tests): skip blank lines and lines whose first non-space char is `#`; accept `KEY=VALUE` and `KEY="VALUE"` and `KEY='VALUE'` (strip one matching quote pair); trim trailing `\r` and surrounding whitespace; a value containing `=` is fine (split on the FIRST `=` only); keys are compared exactly (case-sensitive). Nothing else in the file is ever read into memory beyond the single matching line.

- [ ] **Step 1: Write failing tests** — table-driven: plain value; quoted (double + single); CRLF; `# comment` line before the key; key absent; file missing; `~/` expansion (use `t.TempDir()` + `HOME` override or inject via a package var — prefer a small seam: `var userHomeDir = os.UserHomeDir`); `HERMES_API_KEY` env override wins (use `t.Setenv`); value containing `=`; error messages contain no secret material (assert with a canary value like `CANARY-SECRET-123` that the error string does NOT contain it).
- [ ] **Step 2: Run tests to verify they fail** — `nix develop -c go test ./internal/hermes/ -run TestResolveAPIKey -v` → build failure (package missing).
- [ ] **Step 3: Implement `internal/hermes/key.go`** — stdlib only (`os`, `strings`, `bufio`, `errors`, `fmt`, `path/filepath`). Line-by-line `bufio.Scanner` so the rest of the file is never buffered into a string; `strings.Cut(line, "=")`; stop at first match.
- [ ] **Step 4: Run tests → PASS**; gofmt: `nix develop -c gofmt -l internal/hermes` → empty.
- [ ] **Step 5: Commit** — `feat(hermes): API key resolver — API_SERVER_KEY from env file with HERMES_API_KEY override`

### Task 2: Hermes client (Path A + Path B)

**Files:**
- Create: `internal/hermes/client.go`
- Test: `internal/hermes/client_test.go` (httptest only)

**Interfaces:**
- Consumes: nothing from Task 1 (key arrives as a plain string in `Config`).
- Produces (Task 5 codes against exactly these):

```go
type Config struct {
    BaseURL   string        // e.g. http://host:8642/v1
    Model     string
    SessionID string
    APIKey    string
    Timeout   time.Duration // per-request; caller clamps to >= 300s for runs
}

type Message struct {
    Role    string `json:"role"`
    Content string `json:"content"`
}

type RunStatus struct {
    Status       string  // queued | running | completed | failed | cancelled
    Output       string  // final text when terminal
    Error        string  // when failed
    SessionID    string
    PendingSteer string  // steer preserved as the run finished (doc §4.2)
    Partial      bool
}

type Client struct{ ... }
func New(cfg Config) *Client

// Path A — stateless chat completion. Returns choices[0].message.content
// ("" when choices empty). Ignores reasoning_content (unknown JSON fields
// are dropped by encoding/json anyway). Single attempt, never retried.
func (c *Client) Chat(ctx context.Context, messages []Message) (string, error)

// Path B — POST {BaseURL}/runs {"input": input, "session_id": SessionID}.
// Expects 202; returns run_id. NEVER blind-retried (doc §6): exactly one
// attempt per call, no retry logic anywhere in the client.
func (c *Client) StartRun(ctx context.Context, input string) (string, error)

// POST {BaseURL}/runs/{runID}/steer {"text": text}. 200 → (true, nil).
// 409 → (false, ErrNotAccepting). Other non-2xx → error.
func (c *Client) Steer(ctx context.Context, runID, text string) (bool, error)

// POST {BaseURL}/runs/{runID}/stop. Best-effort; error only for transport/non-2xx.
func (c *Client) Stop(ctx context.Context, runID string) error

// GET {BaseURL}/runs/{runID} → decoded RunStatus.
func (c *Client) GetRun(ctx context.Context, runID string) (RunStatus, error)

var ErrNotAccepting = errors.New("hermes: run not accepting steer")
```

All requests set `Authorization: Bearer <APIKey>` and `Content-Type: application/json`; the client's own `http.Client` gets `Timeout: cfg.Timeout`. URLs are built as `strings.TrimRight(BaseURL, "/") + path`. Non-2xx responses return `fmt.Errorf("hermes: <operation> status %d", code)` — the response body may be included for non-run-creating operations but NEVER the request (it may contain the key indirectly — it never does, but keep errors body-free for StartRun per doc §7 "never echo it in errors").

- [ ] **Step 1: Write failing tests** — httptest server asserting per operation: method, path, `Authorization: Bearer test-key` header, and decoded request body shape (`/runs` body has `input` + `session_id`; `/steer` body has `text`; chat body has `model` + `messages` + `stream:false`); Chat returns content and ignores a `reasoning_content` field; StartRun on 202 returns run_id, on 500 returns error; Steer 200 → true; Steer 409 → `(false, ErrNotAccepting)` (use `errors.Is`); Stop and GetRun decode `{status, output, error, session_id, pending_steer, partial}`; timeout context propagates; error strings never contain `test-key`.
- [ ] **Step 2: Run → FAIL** (package/type missing).
- [ ] **Step 3: Implement `internal/hermes/client.go`.**
- [ ] **Step 4: Run → PASS**; gofmt clean.
- [ ] **Step 5: Commit** — `feat(hermes): client for chat completions and runs/steer/stop/status`

### Task 3: Config — send_mode + hermes block

**Files:**
- Modify: `internal/config/config.go` (`LLMConfig` at :115, `defaultMap()` at ~:160)
- Test: `internal/config/config_test.go` (append; keep existing tests green)

**Interfaces:**
- Produces (Tasks 5, 7, 9 read exactly these):

```go
type HermesConfig struct {
    BaseURL        string `yaml:"base_url"`
    Model          string `yaml:"model"`
    SessionID      string `yaml:"session_id"`
    TimeoutSeconds int    `yaml:"timeout_seconds"`
    EnvFile        string `yaml:"env_file"`
}

type LLMConfig struct {
    // ... existing fields unchanged ...
    SendMode string        `yaml:"send_mode"`   // batch | steer | cumulative
    Hermes   HermesConfig  `yaml:"hermes"`
}

func ValidSendModes() []string // {"batch", "steer", "cumulative"}
```

Defaults in `defaultMap()` under `"llm"`: `"send_mode": "steer"`, and a `"hermes"` map with `"session_id": "audio-server-voice"`, `"timeout_seconds": 300`, `"env_file": "~/hermes.env"`. `base_url` and `model` default to empty (the shipped `config/config.yaml` supplies them; empty base_url with streaming on is the "not configured" state handled in Task 7).

Validation in the existing `Load` validation path: `send_mode`, when non-empty, must be one of the three (case-sensitive); invalid → error listing the valid values, same style as the existing STT-mode validation error. Empty `send_mode` is legal here and resolves to `"steer"` downstream (Task 7), NOT here — keep `Load` semantics unchanged for absent keys. Timeout clamping (≥ 300 s) happens in Task 7 wiring, NOT in config.

- [ ] **Step 1: Write failing tests** — `TestLoad_SendMode` (explicit `send_mode: cumulative` parses; invalid `send_mode: turbo` errors mentioning batch/steer/cumulative; absent → default "steer"); `TestLoad_HermesDefaults` (absent hermes block → session_id "audio-server-voice", timeout_seconds 300, env_file "~/hermes.env", base_url "", model ""); `TestLoad_HermesBlock` (explicit values parse). Pin that existing `TestLoad_StreamPieces`-style default tests still pass.
- [ ] **Step 2: Run → FAIL.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run full config package → PASS** (`nix develop -c go test ./internal/config/ -v`); gofmt clean.
- [ ] **Step 5: Commit** — `feat(config): llm.send_mode + llm.hermes block with defaults and validation`

### Task 4: Telemetry package — per-exchange recorder

**Files:**
- Create: `internal/telemetry/recorder.go`
- Test: `internal/telemetry/recorder_test.go`

**Interfaces:**
- Produces (Tasks 5, 6, 8 use exactly these):

```go
type Record struct {
    Mode             string    `json:"mode"`
    Device           string    `json:"device"`
    StartedAt        time.Time `json:"started_at"`
    FirstLockedMS    int64     `json:"first_locked_ms"`    // first locked word − started_at
    FirstSendMS      int64     `json:"first_send_ms"`     // first upstream send − started_at
    FirstOutputMS    int64     `json:"first_output_ms"`   // first terminal agent reply − started_at; -1 when never
    TotalLatencyMS   int64     `json:"total_latency_ms"`  // finalized (speech_detected) → terminal reply; -1 when never
    Runs             int       `json:"runs"`
    Steers           int       `json:"steers"`
    Corrections      int       `json:"corrections"`       // rollback count
    Sends            int       `json:"sends"`             // requests issued
    ApproxInputChars int       `json:"approx_input_chars"`
    Drops            int       `json:"drops"`
    Outcome          string    `json:"outcome"`           // "" in-flight | "completed" | "failed" | "abandoned"
}

type ModeAggregate struct {
    Count                 int     `json:"count"`
    MeanTotalLatencyMS    float64 `json:"mean_total_latency_ms"`
    MeanFirstOutputMS     float64 `json:"mean_first_output_ms"`     // over records with FirstOutputMS >= 0
    MeanSteers            float64 `json:"mean_steers"`
    MeanApproxInputChars  float64 `json:"mean_approx_input_chars"`
}

type Snapshot struct {
    Records    []Record            `json:"records"`    // newest first, at most cap
    Aggregates map[string]ModeAggregate `json:"aggregates"` // keyed by mode; only modes seen
}

const RecordCap = 200

type Recorder struct{ ... }
func NewRecorder() *Recorder

// Begin opens the in-flight record for one exchange.
func (r *Recorder) Begin(mode, device string, startedAt time.Time) *Record // nil-safe: no-op when r == nil

// Mark* methods are nil-safe (a nil *Recorder is valid = telemetry disabled).
func (r *Recorder) MarkFirstLocked(rec *Record, at time.Time)
func (r *Recorder) MarkFirstSend(rec *Record, at time.Time, chars int)
func (r *Recorder) MarkOutput(rec *Record, at time.Time)
func (r *Recorder) MarkFinalized(rec *Record, at time.Time) // stamps TotalLatencyMS base if not set
func (r *Recorder) Incr(rec *Record, field string)          // "runs" | "steers" | "corrections" | "sends" | "drops"
func (r *Recorder) Finish(rec *Record, outcome string)     // appends to the ring, newest-last; idempotent

func (r *Recorder) Snapshot() Snapshot // copy, newest first
```

The ring holds at most `RecordCap` finished records (oldest evicted). Aggregates are computed from the RING contents at Snapshot time (no separate accumulation — simpler, consistent). `Incr` with an unknown field is a no-op. All methods safe for concurrent use (mutex); the streamer calls them from the worker goroutine while the API reads.

- [ ] **Step 1: Write failing tests** — nil-receiver safety for every method; timing math (FirstLockedMS/FirstSendMS/FirstOutputMS/TotalLatencyMS from injected timestamps); ring cap eviction at 200+ records; aggregate math per mode (hand-computed means; FirstOutputMS=-1 excluded from MeanFirstOutputMS); Snapshot returns copies (mutating a returned Record does not affect the recorder); `Finish` idempotent (second call is a no-op); concurrency smoke test under `-race` (goroutines marking + snapshotting).
- [ ] **Step 2: Run → FAIL.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run → PASS**; `nix develop -c go test -race ./internal/telemetry/ -v`; gofmt clean.
- [ ] **Step 5: Commit** — `feat(telemetry): per-exchange recorder with per-mode aggregates`

### Task 5: Retarget PieceStreamer — upstream interface + three send-modes

**Files:**
- Modify: `internal/llmrelay/streamer.go` (delivery layer only — `OnPartial` state machine, constants, helpers stay byte-identical in behavior)
- Test: `internal/llmrelay/streamer_modes_test.go` (new), and REPURPOSE the untracked `internal/llmrelay/streamer_test.go` (review it; keep the lifecycle/wiring tests that still apply against the new seam, delete what tested LM Studio wire shape or action fences; commit it in this task)

**Interfaces:**
- Consumes: Task 2 (`hermes.Message`, `hermes.RunStatus`, `hermes.ErrNotAccepting`), Task 3 (`cfg.SendMode`, `cfg.Hermes`), Task 4 (`*telemetry.Recorder`).
- Produces:

```go
// upstream is the delivery seam — *hermes.Client satisfies it; tests use a fake.
type upstream interface {
    Chat(ctx context.Context, messages []hermes.Message) (string, error)
    StartRun(ctx context.Context, input string) (string, error)
    Steer(ctx context.Context, runID, text string) (bool, error)
    Stop(ctx context.Context, runID string) error
    GetRun(ctx context.Context, runID string) (hermes.RunStatus, error)
}

// New signature (server wiring in Task 7 uses exactly this):
func NewPieceStreamer(cfg config.LLMConfig, bus *events.Bus, up upstream, rec *telemetry.Recorder) *PieceStreamer

// Runtime mode switch (Task 9 TUI key):
func (s *PieceStreamer) Mode() SendMode
func (s *PieceStreamer) SetMode(m SendMode) // atomic; only the three valid values; next send uses it

type SendMode string
const (
    ModeBatch      SendMode = "batch"
    ModeSteer      SendMode = "steer"
    ModeCumulative SendMode = "cumulative"
)

// Bus event for agent replies (Task 6 publishes; shape pinned):
const eventTypeAgentReply = "agent_reply"
```

**Mode semantics (the worker, single goroutine, concurrency 1):**

- **batch**: piece signals are still consumed (dirty flag cleared) but send NOTHING. On `finalJob`: `up.Chat(ctx, [{user: transcript}])` — one request, no preamble. Terminal reply → publish `agent_reply` (Task 6) and `MarkOutput`.
- **cumulative**: on each throttled piece release: `up.Chat(ctx, [{system: cumulativePreamble}, {user: strings.Join(committed, " ")}])`. On `finalJob`: `up.Chat(ctx, [{system: cumulativePreamble}, {user: "[FINAL] " + transcript}])` (keep `streamFinalPrefix`).
- **steer**: on the FIRST throttled release of an exchange: `StartRun(ctx, joined-committed)` → remember `runID`, `runActive=true`. On each LATER release: `Steer(ctx, runID, deltaText)` where `deltaText` = words committed since the last SENT prefix (track `sentPrefixLen` per exchange). On rollback (the Warn path in `OnPartial`): the worker steers `"[correction] " + joined current committed` and increments the corrections counter. On `Stop` from wakeword (see below): `Stop(ctx, runID)`, `runActive=false`. On Steer 409: `GetRun`; if terminal → publish output, `runActive=false`, then retry the steer as a NEW `StartRun` with the same session (doc rule: 409 → new run); if replay of a prior terminal's `pending_steer` is needed, do it here. On `finalJob` in steer mode: if a run is active AND the exchange had a rollback → `Steer(ctx, runID, "[correction] authoritative final transcript: "+transcript)`; if a run is active and no rollback → send NOTHING (the deltas already carried the utterance); if no run is active and the transcript passes the empty/fallback filter → `StartRun(ctx, transcript)` so no utterance is lost.
- **All modes**: terminal outputs (chat content, run `output`) publish `agent_reply` with `Transcription=&reply` when reply != ""; `reasoning_content` is ignored (client already drops it). Errors log via `slog.Error` with device, never the key.
- **Wakeword stop (steer mode)**: `onEvent`'s wakeword branch, after swapping the exchange, does a non-blocking send of the active `runID` into a new `stopCh chan string` (depth 4; drop + Warn when full — stopping a run is best-effort). The worker handles stop jobs: `Stop(ctx, runID)` then `runActive=false`. This keeps `onEvent` non-blocking (bus contract).
- **Telemetry hooks**: `rec.Begin(mode, device, startedAt)` at exchange open (first `OnPartial` implicit-begin or wakeword); `MarkFirstLocked` on the first `MarkFirstLocked`-eligible lock (first non-empty `confirmed`); `MarkFirstSend` before the first upstream call of the exchange (chars = request payload length); `Incr("runs"/"steers"/"sends"/"corrections")` at each action; `MarkFinalized` on `finalJob`; `MarkOutput` + `Finish(rec, "completed")` on terminal reply; `Finish(rec, "failed")` on terminal error status; `Finish(rec, "abandoned")` when a wakeword discards an exchange that never finalized (steer mode: also stops the run first via stopCh). `Status()` keeps its existing counters; add `Replies int` to `StreamStatus` (published agent_reply count) — `StreamStatus.Actions` is REMOVED with the fence code.

**`cumulativePreamble`** (replaces `streamPreamble`; exact string pinned by a test):

```
This is a live transcription stream. You will receive a series of user messages, each containing the confirmed (locked) words of the utterance so far — words a later correction might still change are never sent. Intermediate messages may be skipped or merged and are CUMULATIVE, not additive. The final message is marked [FINAL] and is the authoritative full transcript; it may revise earlier fragments. Act on the request as soon as the confirmed words make it unambiguous; otherwise wait for [FINAL]. Do not answer piecemeal.
```

Removed: `actionFence`, `streamPreamble`, `scanAndPublishActions`, `extractActionBodies`, `publishAction`, `eventTypeLLMAction`, and the fence instructions from the preamble. (`eventTypeLLMAction` deletion also requires deleting/repurposing its tests in the repurposed `streamer_test.go`.)

- [ ] **Step 1: Repurpose `internal/llmrelay/streamer_test.go`** — read it; delete LM-Studio-wire and fence tests; convert lifecycle tests (exchange open/close, merging, drop path, shutdown) to the fake `upstream`; commit nothing yet.
- [ ] **Step 2: Write failing mode tests** in `streamer_modes_test.go` with a recording fake upstream: batch sends exactly one Chat at FINAL with the raw transcript; cumulative sends a Chat per throttle release with the cumulative text + `[FINAL] ` close, each carrying the system preamble; steer does StartRun on first release, Steer with the delta on later releases, `[correction]` steer on rollback, Stop+new-run on 409, nothing on finalize when a clean run is active, StartRun on finalize when no run is active; wakeword during an active steer run delivers a stop job; `SetMode` mid-exchange changes the next send; empty/fallback transcripts start no run and publish no `agent_reply`; every terminal reply publishes one `agent_reply` event with `Transcription` set and `Metadata` `{}`; telemetry marks land (assert via a fake recorder or by reading a real `telemetry.Recorder`).
- [ ] **Step 3: Run → FAIL** (compile errors on the new seam).
- [ ] **Step 4: Implement the retarget** in `streamer.go` per the semantics above; keep `OnPartial` logic byte-identical except adding the telemetry hook calls; keep `streamer_lock_test.go` green WITHOUT modification.
- [ ] **Step 5: Run** `nix develop -c go test -race ./internal/llmrelay/ -v` → all PASS (old + lock + modes + repurposed tests); gofmt clean.
- [ ] **Step 6: Commit** — `feat(llmrelay): retarget PieceStreamer to Hermes — batch/steer/cumulative send-modes`

### Task 6: Streamer hardening — pending_steer replay, shutdown, counters

**Files:**
- Modify: `internal/llmrelay/streamer.go`, `internal/llmrelay/streamer_modes_test.go`

**Interfaces:**
- Consumes: Task 5's seam.
- Produces: pinned behaviors (no new exported API except `StreamStatus.Replies` already added in Task 5):
  - When `GetRun` after a 409 returns a terminal payload carrying `pending_steer != ""`, the worker replays it: next `StartRun` input = `pending_steer` (doc §4.2), counted as a run.
  - `Stop()` cancels any in-flight upstream call via `stopCtx` (already true) AND, when a run is active, best-effort `Stop(ctx, runID)` with a short bounded context (2 s) before returning — do not hang shutdown on the agent.
  - Never blind-retry `StartRun`: exactly one attempt per call site; on transport error the exchange logs and continues (no re-send loop).

- [ ] **Step 1: Write failing tests** — 409→GetRun(completed, pending_steer="X") → the next StartRun input is "X"; terminal `partial:true` still publishes `agent_reply` and marks outcome; Stop() with an active run issues exactly one Stop call and returns; StartRun transport error does not retry (fake counts calls == 1).
- [ ] **Step 2: Run → FAIL.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run → PASS** (`-race`), gofmt clean.
- [ ] **Step 5: Commit** — `feat(llmrelay): steer hardening — pending_steer replay, bounded shutdown stop, no blind retry`

### Task 7: Server wiring — selection, fallback, sink, suppression

**Files:**
- Modify: `internal/server/server.go` (LLM block ~:363-369, wyoming factory ~:290-310), `internal/llmrelay/autosend.go` (already-modified dirty file: keep `NewAutoSenderSuppressed` as-is — commit it here), `internal/server/server_test.go` (or the existing server test file)
- Test: `internal/server/server_streaming_test.go`

**Interfaces:**
- Consumes: Tasks 1-6.
- Produces (selection logic, exact):

```go
// In NewServer (or the existing construction path), replacing the current
// auto-send block:
//
//   streaming := cfg.LLM.Enabled && cfg.LLM.AutoSend && cfg.LLM.StreamPieces
//   if streaming {
//       mode := cfg.LLM.SendMode; if mode == "" { mode = "steer" }  // validate against the three
//       timeout := max(cfg.LLM.Hermes.TimeoutSeconds, 300) * time.Second  // clamp per doc
//       key, err := hermes.ResolveAPIKey(cfg.LLM.Hermes.EnvFile)
//       switch {
//       case err != nil || cfg.LLM.Hermes.BaseURL == "":
//           slog.Warn("Hermes streaming disabled; falling back to AutoSender path", "reason", ...)
//           // reason strings: "api key not found", "hermes.base_url not configured".
//           // NEVER include file contents or key material.
//           streaming = false
//       default:
//           client := hermes.New(hermes.Config{BaseURL: ..., Model: ..., SessionID: ..., APIKey: key, Timeout: timeout})
//           rec := telemetry.NewRecorder()
//           streamer := llmrelay.NewPieceStreamer(cfg.LLM, bus, client, rec)
//           s.streamer = streamer; s.recorder = rec   // new Server fields
//       }
//   }
//   // AutoSender: suppressed when streaming, plain otherwise (existing behavior when off):
//   if cfg.LLM.Enabled && cfg.LLM.AutoSend {
//       if streaming { s.autoSend = llmrelay.NewAutoSenderSuppressed(cfg.LLM, s.Bus) } else { s.autoSend = llmrelay.NewAutoSender(cfg.LLM, s.Bus) }
//       s.autoSend.Start()
//   }
//   if streaming { s.streamer.Start() }
```

Sink composition: when streaming is on, the wyoming factory sink becomes a combined function that calls BOTH `s.sttStream.Set(text)` and `s.streamer.OnPartial(text)` (order: display first, streamer second; partials still never touch the bus). When off, the sink stays `s.sttStream.Set` exactly as today. Shutdown: `s.streamer.Stop()` next to `s.autoSend.Stop()`.

Also expose for Task 8/9: `Server.Telemetry() *telemetry.Recorder` (nil when streaming off) and the streamer's `Mode()/SetMode()` reachable from the Server struct field `s.streamer` (Task 9 uses it).

- [ ] **Step 1: Write failing tests** — server construction table: streaming off → plain AutoSender subscribed and sending (existing behavior); streaming on + key resolvable (temp env file) + base_url set → suppressed AutoSender + started streamer (assert via bus: publishing speech_detected produces NO auto-send queue activity but the streamer receives it via OnPartial path); streaming on + key missing → warn logged once, plain AutoSender (fallback); streaming on + empty base_url → same fallback; timeout clamp: `timeout_seconds: 10` → client sees ≥ 300 s (assert through the fake/hermes Config or by exposing the resolved timeout — prefer a small seam `var buildHermesClient = func(cfg hermes.Config) *hermes.Client` a test can swap).
- [ ] **Step 2: Run → FAIL.**
- [ ] **Step 3: Implement** (including committing the existing dirty `internal/llmrelay/autosend.go` suppression change — `git add` exactly that file).
- [ ] **Step 4: Run → PASS** (`-race`), gofmt clean.
- [ ] **Step 5: Commit** — `feat(server): wire Hermes streaming sender with key fallback and AutoSender suppression`

### Task 8: API — GET /api/telemetry

**Files:**
- Modify: `internal/api/server.go` (Deps + route), `internal/api/handlers.go` (handler), `internal/api/api_test.go` (append)

**Interfaces:**
- Consumes: Task 4 (`telemetry.Snapshot`).
- Produces: `api.Deps.Telemetry func() telemetry.Snapshot` — nil means the route is absent (same pattern as `LLM nil`). Route: `mux.HandleFunc("GET /api/telemetry", telemetryHandler(deps))`. Response: the `telemetry.Snapshot` JSON, `Content-Type: application/json`, HTTP 200, matching the field names in Task 4's struct tags exactly. No auth (matches the existing read-only endpoints on the LAN-bound API).

- [ ] **Step 1: Write failing tests** — nil Telemetry → 404 (route absent, same as today's LLM-nil behavior); non-nil → 200 with the exact JSON shape (records newest-first, aggregates keyed by mode); empty recorder → `{"records":[],"aggregates":{}}` (records/aggregates marshal as `[]`/`{}`, never null — mirror the events contract's null discipline).
- [ ] **Step 2: Run → FAIL.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run → PASS**; gofmt clean.
- [ ] **Step 5: Commit** — `feat(api): GET /api/telemetry — recent records + per-mode aggregates`

### Task 9: TUI — `m` cycles send-mode, mode shown in the LLM panel

**Files:**
- Modify: `internal/tui/model.go` (Options ~:40-85, Update ~:239, View/LLM panel render), `internal/server/server.go` (where `defaultTUI` builds Options), TUI tests in `internal/tui/`

**Interfaces:**
- Consumes: Task 7's `s.streamer` (Mode/SetMode).
- Produces:

```go
// Options additions:
SendMode      func() string // nil → no mode line rendered (streaming off)
CycleSendMode func()         // nil → 'm' is a no-op (mirrors ClearAutoSend's nil discipline)
```

- Update: `case "m":` → `if m.opts.CycleSendMode != nil { m.opts.CycleSendMode(); m.refresh() }`.
- View: in the LLM panel header/rows, when `SendMode != nil`, render `send: <mode>` (lowercase mode string). Cycle order pinned: batch → steer → cumulative → batch.
- Server wiring: when `s.streamer != nil`, `SendMode: func() string { return string(s.streamer.Mode()) }`, `CycleSendMode: func() { s.streamer.SetMode(nextMode(s.streamer.Mode())) }`; both nil otherwise. `nextMode` is a tiny pure helper in the tui package returning `llmrelay.SendMode` (the tui already imports llmrelay for `AutoSendStatus`; also unit-tested directly): `nextMode(batch)=steer, nextMode(steer)=cumulative, nextMode(cumulative)=batch`.

- [ ] **Step 1: Write failing tests** — `next` helper table; Update with key "m" calls CycleSendMode and refreshes (nil seam → no panic, no call); render includes `send: steer` when the seam is set and omits it when nil; `m` does not disturb selection or follow state (parity with the `c` key tests).
- [ ] **Step 2: Run → FAIL.**
- [ ] **Step 3: Implement** (model.go + server Options wiring).
- [ ] **Step 4: Run → PASS** (`nix develop -c go test -race ./internal/tui/ ./internal/server/ -v`); gofmt clean.
- [ ] **Step 5: Commit** — `feat(tui): m cycles the Hermes send-mode; LLM panel shows the active mode`

### Task 10: Docs + shipped config + full gate

**Files:**
- Modify: `config/config.yaml` (llm block: add `send_mode: steer` + the `hermes:` block with the design's values and comments; update the `stream_pieces` comment — no more ```action fence/llm_action mention; state the three modes and that the key comes from `~/hermes.env`), `README.md` (streaming section: replace fence/llm_action text with send-modes, telemetry endpoint, `m` key), any runbook under `docs/` that mentions llm_action/stream pieces (grep first)

**Interfaces:** none (docs only).

- [ ] **Step 1: Update `config/config.yaml`** — hermes block exactly:
  ```yaml
  send_mode: steer   # batch | steer | cumulative
  hermes:
    base_url: "http://127.0.0.1:8642/v1"   # or the Mac's mDNS name http://<mac>.local:8642/v1
    model: "hermes-agent"
    session_id: "audio-server-voice"
    timeout_seconds: 300
    env_file: "~/hermes.env"   # API_SERVER_KEY lives here (owner-local, perms 600) — never in this file
  ```
  Note: this file is read by the owner's running server; do NOT change `base_url` of the top-level llm block (LM Studio stays for the relay/fallback).
- [ ] **Step 2: Update README/runbook text**; grep for `llm_action`, ```` ```action ````, `stream_pieces` and fix every stale mention.
- [ ] **Step 3: Run the full gate** — `nix develop -c bash scripts/test.sh > /tmp/hermes-gate-final.log 2>&1; echo "GATE_EXIT=$?"` → `GATE_EXIT=0`; confirm the e2e anchor test is untouched (`git diff HEAD -- internal/e2e/replay_test.go` empty).
- [ ] **Step 4: Commit** — `docs: Hermes streaming send-modes in config, README, and runbook`

---

## Execution waves (four workflows, per the owner's directive)

- **Wave 1** — Tasks 1-4 (foundation: hermes key+client, config, telemetry package). Independent packages; sequential implementers, per-task review.
- **Wave 2** — Tasks 5-6 (streamer retarget + hardening; folds in the untracked `streamer_test.go` and keeps `streamer_lock_test.go` green unmodified).
- **Wave 3** — Tasks 7-9 (server wiring incl. the dirty `autosend.go`, API endpoint, TUI).
- **Wave 4** — Task 10 (docs + config.yaml), full gate, whole-branch review + single fix wave, then the finishing-a-development-branch menu.