# Hermes voice streaming — selectable send-modes, steering, and telemetry — design

Date: 2026-12-13
Status: **APPROVED by the owner 2026-12-13** (all six adjudications confirmed). Plan:
`docs/superpowers/plans/2026-12-13-hermes-voice-streaming.md`. This supersedes the delivery layer of the
committed `PieceStreamer` (`71ff0b6`, LM Studio chat-completions + ```action fence
parsing). The locked-words state machine in that commit is KEPT and reused; only the
target, the send strategies, and the action-handling change. Source of truth for the
agent API: `voice-client-integration.md (owner-local copy)` (verified 2026-12-13).

## Intent and why

The owner's home-automation brain is a **Hermes AI agent** on their Mac, exposed as an
OpenAI-compatible API at `http://127.0.0.1:8642/v1` (model `hermes-agent`, Bearer
auth). Unlike the raw LM Studio model the relay talks to today, Hermes **executes tools
itself** — so "do this home-automation task" no longer needs the server to parse command
fences out of a completion; the agent just acts.

The owner wants the voice client to drive Hermes the way the integration doc recommends
for voice: **keep one session alive across messages** (so the agent's context is not
re-prefilled every turn), **steer the agent mid-run** as the speaker keeps talking, and
**start a fresh run when the agent is ready**. They also want the send strategy to be
**selectable** (config + a TUI keybinding) and **comparable** — so they can benchmark how
well each strategy performs on their real hardware before committing to one.

The locked-words guarantee from the previous directive still governs *what* may be sent:
only words a later cumulative STT snapshot could no longer revise. That invariant is
backend-agnostic and is reused verbatim; the doc's own rule #1 ("send finalized transcript
only, never raw word-level partials") is the same idea.

## Goals

1. A streaming sender that delivers locked words to the **Hermes agent** in one of three
   selectable **send-modes**: `batch`, `steer`, `cumulative`.
2. **Session continuity**: a stable `session_id` so Hermes keeps conversation context
   across runs instead of re-receiving the whole history each request.
3. **Steering strategy** (the doc's state machine): steer locked deltas while a run is
   active; start a new run when the agent is idle / completed / 409; stop-and-replace on a
   clear thought restart.
4. **Mode selection in config and at runtime** via a TUI keybinding; the active mode is
   visible in the UI.
5. **Per-mode telemetry**: metrics that let the owner compare how each mode performs,
   exposed through the API and logs.
6. Reuse the committed locked-words state machine unchanged as the "what is safe to send"
   core.

## Non-goals

- **TTS / spoken replies.** The stack has no TTS; the agent's text reply is surfaced, not
  spoken. (A future wave.)
- **Direct Home-Assautomation calls from the Go server.** Hermes executes actions via its
  own tools. The server never calls HA directly. (This resolves the earlier (a)/(b)/(c)
  question: the execution boundary is "hand the transcript to Hermes; it acts".)
- **Automated A/B replay harness.** The owner chose *telemetry* (compare from real use),
  not a recorded-utterance replay tool. A replay harness is a possible later wave.
- **ESP32 device discovery / IP-mic firmware.** Separate project, separate repo.
- Changing the existing **LM Studio relay** (`AutoSender`, non-streaming) — it stays as a
  fallback (see Approach).

## Constraints

- **Hermes API** (from the integration doc): base `http://127.0.0.1:8642/v1`,
  `Authorization: Bearer <key>`, model `hermes-agent`. Path A `POST /v1/chat/completions`
  (stateless, resend full history); Path B `POST /v1/runs` (+ `/steer`, `/stop`,
  `GET /v1/runs/{id}`, SSE `/events`). Steer on a non-running run → `409`. Runs take
  **~2 s to several minutes** → client timeouts **≥ 300 s**. Replies are chat text that may
  contain markdown; ignore any `reasoning_content` field.
- **API key is a secret**: grants full agent execution on the host Mac. The owner keeps it
  as `API_SERVER_KEY` in `~/hermes.env` (perms 600, outside the repo). That file holds MANY
  other secrets (Google/Helen/Verkkokauppa passwords, Telegram token, …), so the server
  must extract **only** `API_SERVER_KEY`, never parse/log/echo the rest, never commit it,
  and never write it into config, errors, or telemetry. (Doc §2, §7.)
- **IP stability**: `127.0.0.1` is DHCP; prefer a router reservation or the Mac's mDNS
  name (`http://<mac-name>.local:8642/v1`). Base URL is configurable either way.
- **No server→LAN probe traffic from me**: tests use `httptest` only; live verification
  against `.69` is run by the owner. (Mirrors the existing `127.0.0.1` rule.)
- **One active run per client** (doc rule #5); concurrency to the agent stays 1.
- Repo: nix-only toolchain (`nix develop -c`), gate `scripts/test.sh`, gofmt clean, commit
  trailer, never touch the dirty files or `internal/e2e/replay_test.go`.

## Approaches considered

**How to deliver locked words to the agent.**

- **A — Mixed paths (CHOSEN).** `steer` uses Path B (Runs + steering) for true
  mid-run incremental delivery with session continuity; `batch` and `cumulative` use
  Path A (chat completions) since neither needs steering. Matches the doc's own
  recommendation ("Path B for voice, Path A as a fallback") and gives three genuinely
  different load profiles to benchmark. Trade-off: two upstream code paths to maintain.
- **B — Everything on Path A (chat completions).** Simplest, one code path, but no
  mid-run steering — the agent cannot "act now" while the speaker is still talking, which
  defeats the owner's core ask. Rejected.
- **C — Everything on Path B (Runs).** Uniform, but `batch`/`cumulative` gain nothing from
  runs/steering and inherit run-lifecycle complexity they don't use. Rejected.

**Where the modes point.** All three modes target **Hermes** (the agent that acts). The
existing **LM Studio `AutoSender` stays** as the non-streaming fallback (additive,
non-destructive — preserves the working path). *My call, flagged for confirmation.*

## Design

### Send-modes (`llm.send_mode`: `batch` | `steer` | `cumulative`)

All three share the locked-words state machine to decide *what* is safe to send; they
differ in *how often* and *via which Hermes path* it goes out.

| mode | trigger | Hermes path | payload per send | context profile |
|---|---|---|---|---|
| `batch` | utterance finalized (`speech_detected`) | Path A chat completions (one request) | full finalized transcript, once | minimal — one request, no growth |
| `steer` | first locked clause; then each locked delta | Path B: `POST /v1/runs` once, then `POST /steer` per delta | **delta** since last steer (doc rule #2) | lowest mid-run — deltas, session keeps context |
| `cumulative` | each throttle point during the utterance | Path A chat completions | **cumulative** locked snapshot | heaviest — full prefix resent each time |

- `cumulative` is the retarget of the previously-committed design (growing snapshot per
  request), now against Hermes chat completions. It is the benchmark baseline that should
  show context bloat vs `steer`.
- `batch` sends nothing until the utterance closes, then one request — the "wait for
  enough data" path from the owner's original ask.
- `steer` is the "act now" path: the run starts on the first locked clause and receives
  deltas as the speaker continues.
- **Preambles carry the [SAY] contract** (owner directive 2026-12-15): the folded
  session-opening preambles (cumulative, steer) and the batch close framing tell the agent
  that mid-utterance messages drive IMMEDIATE actions (lights etc.) — executed as soon as
  unambiguous — while SPOKEN replies are reserved for the authoritative final delivery,
  wrapped in `[SAY]...[/SAY]` blocks (`internal/sayfence`); all other reply text is logged
  only. Deltas and corrections carry no preamble (the session history carries it).

### Steering strategy (Path B state machine, doc §5)

```
IDLE ──(first locked clause of an utterance)──► RUNNING (POST /v1/runs, session_id)
RUNNING ──(new locked delta)──► POST /steer {text: delta}
RUNNING ──(STT revises locked text)──► POST /steer {text: "[correction] …"}   (doc #4)
RUNNING ──(409 / completed / failed / cancelled)──► read output, surface, ──► IDLE
RUNNING ──(wakeword retrigger = thought restart)──► POST /stop ──► IDLE
```

- **One active run per client.** Track the `run_id`; on 409 or terminal status, clean up
  before the next run. Reuse `session_id` so context carries over.
- **Never blind-retry a run-creating POST after a timeout** (doc §6) — a retry could start
  the agent twice. On ambiguous timeout, treat the run as possibly-started and reconcile
  via `GET /v1/runs/{id}` / status before creating a new one.
- **`pending_steer`**: if a steer lands as the run finishes, the terminal payload carries it;
  replay it in the next run (doc §4.2).
- **Approvals off**: the owner runs Hermes with tool approvals disabled so runs never stall
  (doc §4.6). The server does not implement the approval endpoint.

### Locked-words core (reused from `71ff0b6`)

`OnPartial` keeps its exact rule: a word is locked when it appears identically in two
consecutive cumulative snapshots AND sits ≥ `streamMarginWords` (3) back from the snapshot
tail; revision rolls `committed` back with a Warn; the throttle holds deltas < 3 words
unless a sentence terminator releases early. What changes is the **sink** that consumes
`committed`:

- `batch` mode: the state machine still runs, but the sender waits for `speech_detected`
  and sends the **authoritative final transcript** once (the locked-words prefix is
  subsumed by the final). Telemetry still records lock timing.
- `steer` mode: on each throttle release, send `committed` **minus** what was last sent (the
  delta) as a steer; the first throttle release starts the run.
- `cumulative` mode: on each throttle release, send the **full** `committed` as a chat
  request (the current behaviour).

### Action handling (replaces ```action fence parsing)

Hermes executes actions via its own tools, so `scanAndPublishActions` / `extractActionBodies`
/ the ```action preamble instruction are **removed**. In their place, the **run/completion
output is surfaced**: each terminal Hermes reply (run `output`, or chat-completion content)
is published as a bus event of the standard 12-key `events.Event` shape —
`EventType "agent_reply"`, `Transcription` = the reply text (markdown left intact for the
API/TUI; a future TTS wave strips formatting). `reasoning_content` is ignored. This keeps a
visible record of what the agent did/said without the server interpreting commands.

### Telemetry (per-mode)

A `telemetry` recorder emits one structured record per exchange, tagged with the mode:

- `mode`, `device`, `started_at`
- `time_to_first_locked_word` (ms) — how fast the first safe word locks
- `first_send_at` / `first_agent_output_at` (ms) — **time-to-first-action proxy**
- `total_latency_ms` (finalized → terminal agent reply)
- `runs`, `steers`, `corrections` (rollback count), `sends` (requests issued)
- `approx_input_chars` (context-size proxy; cumulative will show the bloat)
- `drops`, `partial`/`failed` outcome

Exposed via: (1) `slog` structured logs; (2) a read-only **`GET /api/telemetry`** returning
recent records + per-mode aggregates (count, mean latency, mean first-output, mean steers).
TUI shows the active mode; a telemetry view is optional this wave (aggregates in the API
are the comparison surface the owner asked for). *Telemetry endpoint shape is my call.*

### Configuration

```yaml
llm:
  # ... existing enabled / base_url / model / auto_send ...
  stream_pieces: true          # master switch for the streaming sender (kept)
  send_mode: steer             # batch | steer | cumulative  (default: steer)
  hermes:
    base_url: "http://127.0.0.1:8642/v1"   # or mDNS http://<mac>.local:8642/v1
    model: "hermes-agent"
    session_id: "audio-server-voice"           # stable → context continuity
    timeout_seconds: 300                          # ≥ 300 per the doc
    env_file: "~/hermes.env"                      # where API_SERVER_KEY lives (owner-local)
    # the key is NEVER in config — only the PATH to the file that holds it
```

- `send_mode` validated against the three values; default `steer`.
- **API key**: read `API_SERVER_KEY` from the `env_file` (default `~/hermes.env`) at
  construction; an `HERMES_API_KEY` process env var, if set, takes precedence (test/CI
  convenience). The file is parsed for that ONE key and nothing else — no other value is
  read, logged, or surfaced. If the key is absent/unreadable, the streaming sender logs a
  clear "Hermes API_SERVER_KEY not found in ~/hermes.env — streaming disabled" and falls
  back to the LM Studio `AutoSender` path. The key is never written to config, never
  logged, never echoed, never in telemetry. *File-over-config with env override is my
  call (secrets hygiene); flagged.*
- `stream_pieces` stays the master switch; `send_mode` chooses the strategy within it.

### TUI

- A keybinding (**`m`**, cycles `batch → steer → cumulative`) switches the active mode at
  runtime; the dashboard shows the current mode. *Key choice is my call; flagged.*
- Runtime mode change is in-process (no restart); the next exchange uses the new mode.

### LM Studio fallback

The existing `AutoSender` (non-streaming, single finalized transcript → LM Studio chat
completion) is **unchanged** and remains the fallback when `stream_pieces` is off or the
Hermes key is absent. The new mode-based `PieceStreamer` is retargeted to Hermes and
replaces the committed streamer's delivery layer; its state machine and tests are kept.

## Open adjudications (my calls — confirm or correct)

1. **All three modes target Hermes**; LM Studio `AutoSender` stays as the non-streaming
   fallback (additive, not replaced).
2. **`cumulative` maps to Hermes Path A** (chat completions, full prefix resent) as the
   bloat baseline; `batch` also Path A (one request); `steer` is Path B.
3. **```action fence parsing removed**; agent replies surfaced as `agent_reply` events.
4. **API key read from `API_SERVER_KEY` in `~/hermes.env`** (configurable `env_file`;
   `HERMES_API_KEY` env var overrides), extracted as the only value from that secrets file;
   never in config/git/logs/telemetry; absent key → fall back to LM Studio path with a
   warning.
5. **TUI keybinding `m`** cycles modes; telemetry exposed via `GET /api/telemetry` + logs.
6. **Base URL configurable** (IP or mDNS `.local`); owner reserves the IP or supplies the
   mDNS name.

## Phasing (this wave)

1. Hermes client (Path A + Path B, Bearer auth, session_id, ≥300 s timeouts, 409/timeout
   handling, no blind retry) + httptest suite.
2. Retarget `PieceStreamer` delivery to Hermes; add the three send-modes; remove fence
   parsing; add `agent_reply` surfacing.
3. Telemetry recorder + `GET /api/telemetry` + per-mode aggregates.
4. Config (`send_mode`, `hermes` block, env key) + validation + defaults.
5. TUI mode keybinding + active-mode display.
6. Docs (README, runbook) + full gate green + e2e anchor untouched.

## Addendum (2026-12-16): the steer-mode close carries [FINAL]

The steer preambles reserve SPOKEN replies for the [FINAL] message, but no steer-mode branch
ever delivered a message containing the marker: the clean finalize polled without sending, the
rollback/owed finalize steered a `[correction]`-prefixed transcript, and the no-run finalize
started the BARE transcript. The agent therefore held its spoken reply ("no [FINAL] marker yet")
and speak-back skipped every steer exchange (`tts_skipped{no-say-block}`) — the 2026-12-15
cumulative failure mode (243cb40) recurring in steer.

Fix: every `deliverSteerFinal` branch delivers `"[FINAL] " + transcript` (llm_send kind
`final`, including the terminal 409 replacement): a live run — clean or owing text — takes a
`[FINAL]`-marked STEER of the full transcript (the run is then polled; a 409 takes the
single-replacement convention, which carries the `[FINAL]` text or the server's
`pending_steer` through the race); with no run active the close starts a fresh run folded into
`steerStartPreamble + "\n\n[FINAL] …"` (framing is WIRE-only — accounting stays RAW, mirroring
the cumulative session-opening convention). The `finalCorrectionPrefix` marker and the
`rolledBack` routing flag are removed (the close no longer keys on them). No-blind-retry and
single-replacement conventions are unchanged; filtered closes keep the silent `closeFiltered`
route (a discarded transcript deserves no spoken reply — cumulative diverges deliberately).

Each phase is a separate commit; the locked-words state machine tests stay green throughout.
## Addendum (2026-12-16, second): the [FINAL] close carries the [SAY] contract on the wire, and a terminal steer failure falls back to one fresh run

The 2026-12-16 live steer exchange still failed: the agent answered the fragments with a log
line (`[LOG] Fragmentti: …`) and the `[FINAL]` close — a bare `"[FINAL] <transcript>"` steer
relying on session-history recall — surfaced no spoken reply, so speak-back skipped
(`tts_skipped{no-say-block}`). Two defects were ours:

1. **The contract was missing from the message that must trigger speech.** Only the
   session-opening runs fold the preambles; the live-run close and the cumulative close sent
   the bare marker. The `[FINAL]` wire text is now `FinalInput(transcript)` — the marker, the
   transcript, and an on-message reminder (`finalSaySuffix`) that the spoken reply belongs
   inside the SAY blocks the framing defines. The suffix deliberately contains NO literal
   `[SAY]`/`[/SAY]` markers (a reply echoing it can never produce a sayfence block), and the
   `sayRulePreamble` wording no longer invites log-line output ("all other text is logged
   only" read by a small model as an instruction to EMIT log lines; it now forbids them
   explicitly). `handleSteer409`'s terminal replacement ALWAYS inherits the suffixed close
   text (the authoritative transcript subsumes any preserved delta — a raw-delta terminal
   replacement would start the new run with no `[FINAL]`); the server's own `pending_steer`
   replay is left alone for PIECE-level 409s, where the preserved delta IS the content.
2. **A terminal steer close could be dropped entirely.** A steer ERROR (or a 409 whose
   GetRun also failed) on a terminal close finished the record `"failed"` with the
   authoritative text delivered nowhere — and the exchange is already closed, so nothing
   re-delivers (the "the close recovers anything owed" comment was false for the close).
   `doSteer` now returns a three-way outcome; a terminal `steerFailed` (and the 409+GetRun-
   error path) falls back to `startFinalRun`: ONE fresh run on the session carrying
   `steerStartPreamble + "\n\n" + FinalInput(transcript)` — the no-run branch's code,
   factored out. The ambiguous-start suppression applies to the fallback (never a blind
   retry), and the 409 path's accepted replacement (`replRunID`) short-circuits it.

Observability: `tts_skipped{no-say-block}` now carries a bounded one-line `preview` of the
skipped reply (event metadata — the body-free error rule is untouched), so the TUI row
answers "what did the agent actually say".

Note for the owner: the gateway session (`audio-server-voice`) is permanent and never
cleared, so earlier `[LOG] …` replies remain in its history as few-shot examples — if the
loop persists after this fix, resetting the Hermes session is the remaining lever.
