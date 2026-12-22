package llmrelay

// Streaming LLM pieces to the Hermes agent (llm.stream_pieces): each
// utterance segment is delivered in pieces of LOCKED words only, in one of
// three selectable send-modes (llm.send_mode):
//
//   - batch: piece signals send NOTHING; speech_detected sends ONE run
//     carrying the authoritative transcript folded into the batchPreamble
//     framing (original AND 409 replacement — identical inputs).
//   - cumulative: each throttled piece release STARTS A RUN carrying the
//     FULL locked prefix (the session-opening run folds in the cumulative
//     preamble); the worker polls each run to a terminal state BEFORE the
//     next send, so the gateway never sees concurrent runs and the whole
//     utterance stays ONE Hermes session; speech_detected closes with a
//     "[FINAL] <transcript>" run on the same session.
//   - steer: the first throttled release starts a Hermes run with the
//     joined locked words folded into the steerStartPreamble framing;
//     later releases steer the DELTA (words committed
//     since the last sent prefix); a rollback correction steers the full
//     corrected committed text; speech_detected steers the authoritative
//     final transcript as a correction when the exchange had a rollback,
//     polls a clean run (one that already carried the deltas) to its
//     terminal state and surfaces its output as the agent reply, or
//     starts a fresh run with the transcript when no run is active.
//
// THE core rule (user directive 2026-12-13, #3): the agent must NEVER
// receive a word that a later cumulative STT snapshot could still revise.
// The locked-words algorithm implements the two-snapshot + margin rule:
//
//   - committed []string — words already sent to the agent (word-level,
//     split on whitespace).
//   - prev []string — words of the most recent raw cumulative snapshot.
//   - On each partial snapshot S: the longest common word-level prefix of
//     prev and S is truncated by streamMarginWords (3) — the trailing
//     words are held back as speculative (decoding has not settled
//     there). A word enters committed only when it appears identically in
//     TWO consecutive snapshots AND is at least streamMarginWords words
//     back from the snapshot tail.
//   - ONLY a revision of a LOCKED word itself (committed is no longer a
//     word-level prefix of the new snapshot — whisper rescoring can still
//     bite) rolls committed back, to the longest word-prefix of confirmed
//     that committed also has, with a Warn. A speculative-tail revision
//     (confirmed merely collapsing under the margin) leaves the unchanged
//     locked words alone. The authoritative close is self-healing — in
//     steer mode the finalize close re-delivers the FULL [FINAL]-marked
//     transcript whatever the rollback did to committed.
//   - Throttle: a piece is signalled only when the newly-locked delta since
//     the last signalled piece is at least streamMinPieceWords (3) words OR
//     the last newly-locked word ends with ".", "!" or "?". Otherwise the
//     words wait — committed is NOT advanced, and the next cumulative
//     snapshot recovers the held-back delta (nothing is lost).
//
// Exchange lifecycle: one exchange = one utterance segment. wakeword_detected
// abandons any open exchange that never received a FINAL (its audio was
// cancelled by the retrigger — send nothing), best-effort stops its active
// run (non-blocking stop-queue send), and begins a fresh one carrying the
// event's device. A partial arriving with NO exchange open begins an implicit
// exchange (device "unknown") — the cap-continuation case, where a new
// segment's session emits partials with no preceding wakeword_detected.
// Partials tagged with a segment id (OnPartialSegment) that DIFFER from the
// open exchange's seal that one instead: the old exchange is sealed for its
// own close, the new segment's words start a fresh exchange, and straggler
// partials of retired segments are ignored — two utterances never merge into
// one state.
// speech_detected closes an exchange with ONE authoritative delivery. The
// pairing is by SEGMENT IDENTITY: the close pops the sealed exchange
// carrying its id, or closes the open exchange whose own segment (or
// absence of one) matches. A close whose segment was RETIRED (an abandoned
// retrigger — the delivery consumes the retirement), or a seg-less close
// against a TAGGED open exchange (whose own segment-stamped close is still
// coming), is delivered as its OWN fresh exchange on the event's device —
// the transcript is a real command, and dropping it silenced it. Only a
// close for a STRANGER segment (a DIFFERENTLY-tagged open exchange is KEPT
// for its own close) is DROPPED: a stray close must never deliver onto the
// wrong utterance's exchange. A tagged close with NO open exchange at all
// falls through to the implicit pairing (ex = nil), as before segment
// identity existed — it can only ever open a fresh exchange. An empty or
// fallback-label transcript skips the CONTENT delivery (parity with
// AutoSender's filter) but still closes. CUMULATIVE
// and STEER still deliver the bare "[FINAL] <transcript>" marker — their
// preambles reserve spoken replies for [FINAL], so the close must reach
// the gateway even with no authoritative content (the 2026-12-15 live
// failure: a filtered close left the agent holding its spoken reply
// forever; the 2026-12-16 field bundle reproduced the wait in steer) —
// and the record finishes "filtered". BATCH stops the active run and
// finishes "filtered" without delivering. Each exchange receives at most
// one close, and every exchange open gets a telemetry record.
//
// Delivery seam: the `upstream` interface — *hermes.Client satisfies it
// (Chat/StartRun/Steer/Stop/GetRun, Bearer auth, single attempt, never
// blind-retried — API doc §6). Requests are bounded by the client's own
// per-request Timeout (>= 300 s per the API doc — runs may take minutes)
// and the worker's stop context; the old LM Studio 120 s UpstreamTimeout
// does not apply here. The API key lives only inside the client and is
// never logged, echoed in errors, or written anywhere by this package.
//
// Hermes rules honoured (API doc §4-§7): one active run per client — the
// worker delivers only to the OPEN exchange's run, and an exchange sealed
// by a segment boundary keeps its OWN runID until its close arrives (a
// sealed-overflow abandon, a filtered close, a retrigger or the shutdown
// sweep stops it, so the backlog never outlives the process); cumulative
// mode serializes by polling each prefix run to a terminal state within the
// delivery itself, so a run-creating POST never overlaps another run; steer
// on a non-running run returns 409 → GetRun, surface a terminal output,
// replay pending_steer into the NEW run (doc §4.2), then retry the steered
// text ONCE as a new run with the same session_id; a cumulative run-creating
// POST answered 409 (definite rejection — no run created) gets the same
// single-replacement convention: best-effort clean up the tracked run, then
// EXACTLY one replacement carrying the same full-prefix input; never
// blind-retry a run-creating POST (exactly one StartRun per call site);
// reasoning_content is ignored (the client drops unknown fields).
//
// Agent replies: every non-empty chat content and run output is published as
// ONE bus event of the standard 12-key events.Event shape — EventType
// "agent_reply", Transcription = the reply text (markdown intact for the
// API/TUI; a future TTS wave strips formatting), Metadata marshals as {}.
// The old ```action fence parsing is REMOVED: Hermes executes actions via
// its own tools, so the server never interprets commands. (The
// extractActionBodies helper remains only because streamer_lock_test.go —
// which must stay green unmodified — pins it.) Bus ONLY, never the events
// Store: the orchestrator owns store writes for detection events.
//
// LLM sends: EVERY real delivery of text to the LLM publishes ONE bus event
// of the same 12-key shape — EventType "llm_send", Transcription = the
// EXACT text handed upstream (markdown intact), Metadata = {"kind", "mode"}
// (kinds: "start"/"steer"/"correction" in steer mode, "cumulative" per
// throttled prefix run, "final" for the authoritative closing delivery;
// recorded via the same evrec seam as agent_reply). Paths that send nothing
// (suppressed/ambiguous refusals, steerSendNone) publish nothing —
// visibility is for real sends only. The events Store is bounded
// (eventsMax): a chatty steer session simply rotates older events out.
//
// Serial in-flight discipline + merging (the agent runs at concurrency 1):
// ONE worker goroutine. Piece notifications only mark the exchange dirty
// and signal a bounded queue (depth streamQueueDepth, non-blocking sends
// with drop+Warn on full); the worker reads the LATEST cumulative locked
// text when it is free, so piece notifications that arrived while a request
// was in flight MERGE into one delivery. The authoritative close gets its
// own dedicated queue and a blocking-with-stopCtx send: close loss is a
// defect, so it is never merged away or dropped (except at shutdown, where
// stopCtx wins).
//
// Concurrency: OnPartial runs on the wyoming reader goroutine; bus handlers
// run on publisher goroutines; the worker does the delivery. All exchange
// state is behind one mutex, never held across an upstream call or a
// blocking channel send. The send mode is atomic (SetMode from the TUI
// switches the NEXT send; a mid-exchange switch is safe — the steer run
// state is per-exchange and inert outside steer mode). Stop() unsubscribes,
// cancels any in-flight call, joins the worker, drains any run-stop jobs
// queued AFTER the worker exited (a late bus event during the orchestrator
// join would otherwise orphan the run), and best-effort stops a
// still-active run on a short bounded context (2 s — shutdown never hangs
// on the agent); it is idempotent and safe when Start never ran.
//
// Status seam: Status() hands out a copy of the counts (pieces, finals,
// replies, drops, suppressed) — same style as AutoSendStatus. Each exchange
// also records telemetry (telemetry.Recorder, nil-safe): Begin at exchange
// open, MarkFirstLocked on the first non-empty confirmed set, MarkFirstSend
// before the first upstream call, Incr runs/steers/sends/corrections at
// each action, MarkFinalized on the close job, MarkOutput when a terminal
// reply is surfaced, and ONE Finish with the SIX-outcome vocabulary:
//
//   - "completed" — the exchange's delivery finished: a terminal reply was
//     delivered, OR delivery ended without a surfaced reply via a
//     finalizeRunOutcome give-up path (the poll budget expired with the
//     run's last status non-terminal, or the poll was cancelled by
//     shutdown — by convention the delivery completed and the run may
//     still be active on the gateway).
//   - "failed" — a terminal upstream error, a delivery suppressed to
//     avoid blind-retrying a possibly-started run, a finalize poll
//     that gave up with GetRun errors still unresolved (the run's fate —
//     and the reply — are unknown: polling retries transient errors, but
//     unresolved errors are recorded honestly, not silently "completed"),
//     or a close parked behind a conflicting run that EXPIRED undelivered
//     (it outlived llm.parked_final_max_age_seconds: the utterance is
//     stale and must never ride after a newer one).
//   - "abandoned" — a wakeword discarded the exchange before its close, a
//     sealed-backlog overflow retired it, or a polled run reported
//     cancelled/interrupted.
//   - "filtered" — an empty/fallback transcript closed it (cumulative and
//     steer modes still delivered the bare [FINAL] marker; the outcome
//     describes the close's cause, whatever the marker's outcome).
//   - "superseded" — a close parked behind a conflicting run was dropped
//     because a NEWER close for the same device arrived before it was
//     delivered: the stale command never rides after the newer one.
//   - "shutdown" — the Stop sweep finished a still-open exchange (the
//     parked-close sweep finishes those records the same way).

import (
	"context"
	"errors"
	"log/slog"
	"net"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"audioserver/internal/config"
	"audioserver/internal/events"
	"audioserver/internal/hermes"
	"audioserver/internal/stt"
	"audioserver/internal/telemetry"
)

const (
	// streamMarginWords is the speculative tail held back on every
	// snapshot: a word is locked only when it appears identically in two
	// consecutive snapshots AND sits at least this many words back from
	// the snapshot tail. This is the "locked" guarantee directive 3
	// (2026-12-13) demands.
	streamMarginWords = 3

	// streamMinPieceWords is the throttle floor: a piece is signalled only
	// when the newly-locked delta since the last signalled piece reaches
	// this many words — unless the last newly-locked word ends a sentence
	// (".", "!", "?"), which releases early. Held-back deltas accumulate;
	// the next cumulative snapshot recovers them.
	streamMinPieceWords = 3

	// defaultStreamQueueDepth is the pinned depth of the piece-signal
	// queue between the STT reader and the single worker.
	defaultStreamQueueDepth = 16

	// streamFinalQueueDepth is the dedicated close-queue depth. Generous
	// because close sends block (with stopCtx) when full rather than
	// dropping — close loss is a defect.
	streamFinalQueueDepth = 8

	// defaultStopQueueDepth is the pinned depth of the run-stop queue
	// between the bus handlers and the worker. Stopping a run is
	// best-effort, so a full queue drops the job with a Warn.
	defaultStopQueueDepth = 4

	// streamSealedCap bounds the sealed-exchange FIFO: exchanges sealed by a
	// segment boundary (a cap-continuation session's partials arriving
	// before the old utterance's speech_detected) wait there for their own
	// close. Overflow abandons the oldest (Finish "abandoned" + run stop) —
	// one utterance per segment, so a deeper backlog is already pathological.
	streamSealedCap = 8

	// streamRetiredSegsCap bounds the retired-segment ids remembered after a
	// seal: a late partial from a retired segment is a stale straggler and is
	// ignored. Beyond the cap the oldest ids are forgotten (the stale window
	// is bounded; the sealed FIFO is the primary guard).
	streamRetiredSegsCap = 16
)

// streamQueueDepth is the injectable knob (a package var like
// maxRelayBodyBytes) so tests shrink the queue to exercise the drop path
// instantly. The constructors read it at construction.
var streamQueueDepth = defaultStreamQueueDepth

// streamFinalDepth is the injectable close-queue depth (same pattern as
// streamQueueDepth) so tests can fill it and pin the blocking-with-stopCtx
// send.
var streamFinalDepth = streamFinalQueueDepth

// stopQueueDepth is the injectable run-stop queue depth (same pattern) so
// tests can fill it and pin the drop+Warn path.
var stopQueueDepth = defaultStopQueueDepth

// streamSpecDepth is the injectable speculative-queue depth (same pattern):
// the soft close's enqueue is NON-BLOCKING — a full queue drops the spec and
// the authoritative close falls back to today's path.
var streamSpecDepth = defaultStreamSpecDepth

// defaultStreamSpecDepth is the pinned depth of the speculative-delivery
// queue (one soft close per segment; a deeper backlog is pathological).
const defaultStreamSpecDepth = 8

// streamShutdownStopTimeout bounds the best-effort run stop issued by Stop
// at shutdown (the plan pins 2 s): the process must not hang on the agent.
// Injectable so tests shrink it without waiting real seconds.
var streamShutdownStopTimeout = 2 * time.Second

// streamFinalPollTimeout bounds the finalize run-output poll (the run-
// terminal branches of deliverSteerFinal): the worker waits for the run to
// reach a terminal state so its output can be surfaced. Generous — a run
// may take minutes — but truly bounded: the loop deadline AND a per-call
// cap (streamFinalPollCallCap) keep the serial worker from ever wedging on
// one hung GetRun, and every call rides s.stopCtx (shutdown cancels the
// poll). Injectable so tests shrink it.
var streamFinalPollTimeout = 2 * time.Minute

// streamFinalPollInterval is the delay between finalize polls. Injectable.
var streamFinalPollInterval = 250 * time.Millisecond

// streamFinalPollCallCap bounds a SINGLE GetRun inside the finalize poll:
// the total budget (streamFinalPollTimeout) is enforced ACROSS polls AND
// each call rides its own deadline — min(remaining budget, this cap) — so
// one hung GetRun can never wedge the serial worker for the hermes
// client's full per-request timeout (>= 300 s). Injectable so tests shrink
// it.
var streamFinalPollCallCap = 15 * time.Second

// streamParkedRetryInterval is how often the worker re-checks the parked
// final queue while it sits idle (a close parked behind a conflicting run
// retries delivery on this cadence, and expires once it outlives
// parkedMaxAge). Injectable so tests shrink it.
var streamParkedRetryInterval = 5 * time.Second

// defaultParkedFinalMaxAge is the fallback when cfg.ParkedFinalMaxAgeSeconds
// is zero: a close parked this long undelivered is stale — failed honestly,
// never delivered (the reviewer's repro: a kitchen command running minutes
// after a newer utterance replaced it).
const defaultParkedFinalMaxAge = 30 * time.Second

// streamFinalMaxPollErrs caps CONSECUTIVE transient errors (5xx /
// transport answers, any poll failure that is not a permanent 4xx) inside
// ONE finalize poll: after that many back-to-back failures the poll gives
// up (outcomeUnknown — the record fails honestly) instead of pinning the
// serial worker for the rest of the budget, which a persistent gateway
// outage would otherwise impose on every later utterance. A successful
// poll resets the count.
const streamFinalMaxPollErrs = 5

// streamSpecStopTimeout bounds the DIRECT speculative-cancel Stop (the
// resume path's fire-and-forget goroutine — C2: never the stop queue while
// the worker polls the spec run). Fresh bounded context per stop, the same
// discipline as the shutdown sweep. Injectable for tests.
var streamSpecStopTimeout = 2 * time.Second

// actionFence is the literal marker a device-action fenced block opens
// with. RETAINED solely because streamer_lock_test.go (which must stay green
// unmodified) pins it together with extractActionBodies. The Hermes delivery
// path never parses action fences: Hermes executes actions via its own tools
// and replies surface as agent_reply events.
const actionFence = "```action"

// sayRulePreamble is the SHARED speak-back contract sentence folded into
// every delivery preamble (internal/sayfence: only [SAY]...[/SAY] fenced
// text is spoken by the voice client; all other text is ignored). The old
// "all other text is logged only" tail read by a small model as an
// invitation to EMIT log lines ("[LOG] Fragmentti: …" — the 2026-12-16
// live failure); the wording now forbids them explicitly.
// Pinned byte-for-byte by tests — do not reflow.
const sayRulePreamble = "Wrap any text that should be spoken aloud by the voice client in [SAY]...[/SAY] blocks — ALWAYS close every block with [/SAY]. Text outside a block is never spoken: never emit log lines, status markers, fragments or commentary (no \"[LOG] …\" lines) — the voice client ignores everything outside a block. Keep spoken [SAY] text to one or two short sentences."

// cumulativePreamble is the EXACT framing preamble folded into the
// session-OPENING run's input (the runs path has no system-message slot;
// the session's own history carries it for later sends of the utterance).
// Pinned byte-for-byte by tests — do not reflow.
const cumulativePreamble = "This is a live transcription stream. You will receive a series of user messages, each containing the confirmed (locked) words of the utterance so far — words a later correction might still change are never sent. Intermediate messages may be skipped or merged and are CUMULATIVE, not additive. The final message is marked [FINAL] and is the authoritative full transcript; it may revise earlier fragments. Act on the request as soon as the confirmed words make it unambiguous; otherwise wait for [FINAL]. Do not answer piecemeal. Messages sent mid-utterance exist for IMMEDIATE actions (switching lights etc.) — execute an unambiguous request as soon as it arrives, without waiting for [FINAL]. SPOKEN replies are reserved for the [FINAL] message. " + earlierRuleFraming + sayRulePreamble

// steerStartPreamble is the short framing folded into the steer-mode
// session-OPENING run's WIRE input (the first throttled release) AND the
// no-run finalize close's WIRE input: live transcription is starting,
// mid-utterance messages drive IMMEDIATE actions (owner directive
// 2026-12-15), the spoken reply is reserved for the [FINAL] message.
// Deltas ([correction]/plain steers) and the steer 409 replacement stay
// RAW — the session history carries the framing. Pinned byte-for-byte by
// tests — do not reflow.
const steerStartPreamble = "This is a live transcription stream: the message carries the confirmed (locked) words of the utterance so far, and more messages will follow as the speaker continues. Messages sent mid-utterance exist for IMMEDIATE actions (switching lights etc.) — execute an unambiguous request as soon as it arrives. SPOKEN replies are reserved for the [FINAL] message. " + earlierRuleFraming + sayRulePreamble

// batchPreamble is the framing folded into the batch-mode closing run's
// WIRE input (original AND its 409 replacement): the transcript IS the
// authoritative close — no [FINAL] reservation is needed, so the framing
// is just "execute the request" plus the shared [SAY] contract. Pinned
// byte-for-byte by tests — do not reflow.
const batchPreamble = "This is the authoritative final transcript of the user's utterance. Execute the request in it. " + earlierRuleFraming + sayRulePreamble

// SteerStartInput builds the steer session-opening run's WIRE input: the
// framing preamble folded over the raw locked words. Exported so the
// server wiring tests pin the exact wire text without duplicating the
// preamble (the streamer's own accounting stays on the RAW words).
func SteerStartInput(words string) string { return steerStartPreamble + "\n\n" + words }

// streamFinalPrefix marks the authoritative closing message.
const streamFinalPrefix = "[FINAL] "

// streamEarlierPrefix marks an UNMATCHED close: a freshClose exchange — a
// retired segment's late close or a seg-less close against a tagged open
// exchange — carries a request the user spoke BEFORE the most recent one
// and interrupted. The marker is UNCONDITIONAL (immediate delivery AND
// after parking): pieces of the newer utterance may already have reached
// the LLM, so "earlier" is true in every case. earlierRuleFraming (folded
// into all three session-opening preambles) explains it to the agent.
const streamEarlierPrefix = "[EARLIER] "

// earlierRuleFraming explains the [EARLIER] marker in every session-
// opening preamble (batch, steer start, cumulative): the request was
// spoken BEFORE the most recent one and interrupted; the agent decides
// whether it still applies, and a conflict resolves in favour of the
// newer request. A spoken reply to an interrupted request stays optional
// and short — deliberately NO finalSaySuffix-style "answer now" mandate.
const earlierRuleFraming = "A message marked [EARLIER] is a request the user spoke BEFORE the most recent one and interrupted: act on it only if it still makes sense; if it conflicts with a newer request, the newer one wins and the [EARLIER] request must not undo it. A spoken reply to it stays optional and short. "

// finalSaySuffix restates the spoken-reply contract ON the [FINAL] message
// itself: the close is the one delivery whose reply is spoken, and a small
// agent must not have to recall the session-opening preamble to obey it
// (the 2026-12-16 steer failure: the bare "[FINAL] …" steer relied on
// session-history recall and the agent answered with a log line instead).
// Deliberately FREE of literal [SAY]/[/SAY] markers: the suffix rides the
// wire next to the transcript, and a literal pair echoed back into a reply
// would be parsed as a (spoken) block by sayfence — the words "SAY blocks"
// cannot. Separated from the transcript by a blank line so an unpunctuated
// transcript's last sentence cannot run into the instruction.
const finalSaySuffix = "\n\nAnswer this [FINAL] transcript now: the spoken reply belongs inside the SAY blocks the framing defines — open and close every block; text outside a block is never spoken."

// FinalInput builds the authoritative [FINAL] wire text: the marker, the
// transcript, and the on-message SAY-contract reminder (finalSaySuffix).
// Exported (like SteerStartInput) so the server wiring tests pin the exact
// close text without duplicating it.
func FinalInput(transcript string) string {
	return streamFinalPrefix + transcript + finalSaySuffix
}

// EarlierInput builds the [EARLIER] wire text for an UNMATCHED close: the
// marker and the transcript. No finalSaySuffix — a spoken reply to an
// interrupted request stays optional and short (earlierRuleFraming, folded
// into the session-opening preambles, says so). Exported (like
// FinalInput) so the server wiring tests can pin the exact wire text.
func EarlierInput(transcript string) string {
	return streamEarlierPrefix + transcript
}

// correctionPrefix marks a mid-exchange rollback-correction steer (doc
// rule #4). Pinned by tests.
const correctionPrefix = "[correction] "

// streamUnknownDevice is the device id of an implicitly begun exchange
// (cap-continuation partials carry no wakeword_detected).
const streamUnknownDevice = "unknown"

// eventTypeWakewordDetected is the bus event opening an exchange.
const eventTypeWakewordDetected = "wakeword_detected"

// eventTypeAgentReply is the bus event carrying one agent reply:
// Transcription = the reply text, Metadata marshals as {} (12-key contract).
const eventTypeAgentReply = "agent_reply"

// eventTypeLLMSend is the bus event carrying ONE delivery of text to the
// LLM: Transcription = the EXACT text handed upstream (markdown intact,
// like agent_reply), DeviceID = the device, Metadata = {"kind": <kind>,
// "mode": <mode>} (string values, kept small — the 12-key contract).
// Published at every real delivery in all three send modes; never on a
// path that sends nothing (suppressed/ambiguous refusals, steerSendNone).
const eventTypeLLMSend = "llm_send"

// The llm_send Metadata["kind"] vocabulary:
//   - "start"      — steer mode: the session-opening run-creating text (the
//     first throttle release).
//   - "steer"      — steer mode: a delta steer into the live run (or a
//     piece-level 409 replacement replaying a delta).
//   - "correction" — steer mode: a mid-exchange rollback [correction] steer.
//   - "cumulative" — cumulative mode: one throttled prefix RUN-creating send
//     (the session-opening run folds in the preamble).
//   - "final"      — the authoritative closing delivery in ANY mode: batch
//     mode's ONE chat completion, cumulative mode's "[FINAL] …" closing RUN,
//     or steer mode's "[FINAL] …" close — a steer into the live run, a
//     fresh run folded into the steer preamble, or a terminal 409
//     replacement carrying it (or the server's pending_steer).
const (
	llmSendKindStart       = "start"
	llmSendKindSteer       = "steer"
	llmSendKindCorrection  = "correction"
	llmSendKindCumulative  = "cumulative"
	llmSendKindFinal       = "final"
	llmSendKindSpeculative = "speculative"
)

// eventTypeSpeechSoftClosed / eventTypeSpeechResumed are the bus events the
// orchestrator publishes from the endpoint machine's Provisional/Resumed
// outcomes (Metadata["seg"] names the segment): the soft close dispatches
// the speculative [FINAL], the resume cancels it.
const (
	eventTypeSpeechSoftClosed = "speech_soft_closed"
	eventTypeSpeechResumed    = "speech_resumed"
)

// speculativeMinWords is the floor on the raw snapshot's word count for a
// speculative [FINAL]: a shorter snapshot ("um.") is not worth a run — the
// authoritative close delivers the real text anyway.
const speculativeMinWords = 4

// SendMode selects how locked words are delivered to the Hermes agent.
type SendMode string

const (
	ModeBatch      SendMode = "batch"
	ModeSteer      SendMode = "steer"
	ModeCumulative SendMode = "cumulative"
)

// upstream is the delivery seam — *hermes.Client satisfies it; tests use a
// recording fake.
type upstream interface {
	Chat(ctx context.Context, messages []hermes.Message) (string, error)
	StartRun(ctx context.Context, input string) (string, error)
	Steer(ctx context.Context, runID, text string) (bool, error)
	Stop(ctx context.Context, runID string) error
	GetRun(ctx context.Context, runID string) (hermes.RunStatus, error)
}

// EventRecorder is the recording seam for agent_reply events: the events
// Store satisfies it (AddEvent(events.Event)). Wiring it (server.go) makes
// every agent_reply visible in the TUI's event list, which renders the
// store; a nil recorder leaves bus-only publishing (the pre-wiring
// behavior). Set once at construction, before Start.
type EventRecorder interface {
	AddEvent(e events.Event)
}

// Compile-time pin: the production client satisfies the delivery seam.
var _ upstream = (*hermes.Client)(nil)

// finalJob is one queued authoritative close of an exchange. ex is the
// exchange the speech_detected closed (nil when none was open) — the worker
// reads its LIVE steer state when the job is processed, so a run started or
// a rollback that happened while the job was queued is honoured.
// filtered marks a close whose transcript was empty/fallback: cumulative
// and steer modes STILL deliver the bare "[FINAL] <transcript>" marker
// (their preambles reserve spoken replies for [FINAL], so the close must
// reach the gateway even with no authoritative content — the 2026-12-15
// live failure; batch keeps the silent close), and the record finishes
// "filtered" whatever the marker delivery's outcome.
type finalJob struct {
	deviceID   string
	transcript string
	ex         *streamExchange
	filtered   bool

	// spec is the speculative delivery to consult at close (nil = none);
	// correction marks a close that must carry [correction] framing.
	spec       *speculativeRecord
	correction bool

	// parkedAt is the FIRST time this close was parked behind a conflicting
	// run (zero = never parked). A drain re-entry carries it so a repeated
	// 409 cannot extend the close's life past the max age.
	parkedAt time.Time
}

// parkedFinal is one close queued behind the gateway's single run slot:
// its fresh run-creating POST was definitively rejected (409) while
// another utterance's run held the slot. Guarded by PieceStreamer.mu.
// The age expiry measures job.parkedAt (the FIRST park).
type parkedFinal struct {
	job finalJob
	rec *telemetry.Record
}

// speculativeRecord tracks ONE speculative early-[FINAL] delivery (the last
// raw partial snapshot sent while the capture is still open). cancelled is
// written by the bus goroutine (speech_resumed) and read by the worker under
// s.mu; dispatched/runID/published/failed are worker-only.
type speculativeRecord struct {
	seg      string
	deviceID string
	text     string // the raw snapshot words, space-joined
	ex       *streamExchange

	cancelled  bool
	dispatched bool
	runID      string
	published  bool
	failed     bool
}

// streamExchange is one open streaming session: the locked words already
// delivered, the most recent raw snapshot, the piece-pending flag, and the
// delivery-layer state. All fields are guarded by PieceStreamer.mu.
type streamExchange struct {
	deviceID  string
	seg       string   // the wyoming session (segment) this exchange tracks; "" = untagged
	prev      []string // words of the most recent raw cumulative snapshot
	committed []string // words already delivered to the agent (locked only)
	dirty     bool     // newly-locked words awaiting a piece delivery

	// freshClose marks an exchange born from a MISMATCHED close (a retired
	// segment's late close, a seg-less close against a tagged open). It
	// tracks no run of its own, so a DEFINITE 409 on its fresh start parks
	// the close behind the slot holder instead of replacing into it.
	freshClose bool

	// Delivery-layer state. The locked-words machine above is unchanged;
	// these fields only steer HOW the words are delivered.
	rec               *telemetry.Record // telemetry record (nil when the recorder is disabled)
	runID             string            // live run (steer-mode run, or cumulative mode's in-flight prefix/close run)
	runActive         bool              // a run is live for this exchange
	correctionPending bool              // the next steer delivery owes a [correction] steer
	sentPrefixLen     int               // committed words covered by a successful delivery (steer deltas)

	// runOutputPublished marks the tracked run's terminal output as already
	// surfaced (the speculative publish paths set it; every run-adoption
	// site clears it). A 409 cleanup must not repeat a published output —
	// the same reply would be spoken twice.
	runOutputPublished bool

	// cumOpened marks the cumulative session-opening run done: the preamble
	// was folded into a run input of this exchange, so later sends (and the
	// [FINAL] close) carry the bare text — the session history carries the
	// framing. Set only after a run was ACCEPTED (a failed start leaves the
	// session unopened, so the preamble rides the next run-creating send).
	cumOpened bool

	// startUncertain marks a possibly-started run: an ambiguous StartRun
	// failure (sentinel-marked server-side failure, or deadline/cancellation —
	// the response was lost after the request left) leaves a run that may be
	// live on the gateway. No further run-creating POST follows for this
	// exchange until it closes (doc §6: never blind-retry).
	startUncertain bool

	// suppressedWarned throttles the piece path's ambiguous-suppression Warn
	// to once per exchange (the Suppressed counter carries the rest).
	suppressedWarned bool
}

// startRunAmbiguous reports whether a StartRun failure leaves the run's fate
// unknown (the run must be treated as POSSIBLY-STARTED and never blind-
// retried, doc §6). AMBIGUOUS: the gateway demonstrably processed the
// run-creating POST (ErrRunPossiblyStarted); the context deadline hit / the
// context was cancelled (the response was lost after the request left); and
// — CONSERVATIVELY — every other failure that is not a clean pre-connect
// refusal (see isPreConnectFailure): a connection reset, an unexpected EOF,
// an i/o timeout mid-request or any unclassified error may have occurred
// AFTER bytes were sent, so the gateway may have accepted the run.
// CLEAR (only): a failure that demonstrably happened before any byte left —
// connection refused / unreachable host or network (the TCP connect never
// succeeded) or a DNS resolution failure (the connect was never attempted).
// For those, a later throttle release may deliver the words again without
// risking a double-started run.
func startRunAmbiguous(err error) bool {
	if errors.Is(err, hermes.ErrRunPossiblyStarted) ||
		errors.Is(err, context.DeadlineExceeded) ||
		errors.Is(err, context.Canceled) {
		return true
	}
	return !isPreConnectFailure(err)
}

// isPreConnectFailure reports a failure that demonstrably happened BEFORE
// any byte of the request reached the gateway: a refused/unreachable
// connection (the TCP connect failed) or a DNS resolution failure (the
// connect was never attempted). The hermes client leaves transport errors
// unwrapped beyond its own %w chain, so errors.Is/As reach the underlying
// syscall error and *net.DNSError.
func isPreConnectFailure(err error) bool {
	if errors.Is(err, syscall.ECONNREFUSED) ||
		errors.Is(err, syscall.EHOSTUNREACH) ||
		errors.Is(err, syscall.ENETUNREACH) {
		return true
	}
	var dnsErr *net.DNSError
	return errors.As(err, &dnsErr)
}

// markStartUncertain flags the exchange "possibly started": an ambiguous
// StartRun failure leaves a run that may be live on the gateway, so no
// further run-creating POST follows for this exchange (doc §6: a retry could
// start the agent twice).
func (s *PieceStreamer) markStartUncertain(ex *streamExchange) {
	s.mu.Lock()
	ex.startUncertain = true
	s.mu.Unlock()
}

// startOutcome is the TYPED classification of one run-creating POST, the
// gateway's one-active-run convention made explicit:
//   - startStarted: the gateway created the run; runID is valid.
//   - startConflict: a DEFINITE 409 rejection — the gateway answered and
//     created NO run for this POST (its single slot is held by another
//     run). Never a possibly-started start.
//   - startPossiblyStarted: ambiguous (startRunAmbiguous) — bytes left and
//     the response was lost; a run may exist. Never blind-retry.
//   - startNotStarted: a clean pre-connect failure — no byte of the
//     request reached the gateway; no run can exist.
type startOutcome int

const (
	startStarted startOutcome = iota
	startConflict
	startPossiblyStarted
	startNotStarted
)

// startResult carries one startRun attempt's typed outcome: runID (valid
// only for startStarted) and err (nil only for startStarted).
type startResult struct {
	outcome startOutcome
	runID   string
	err     error
}

// startRun is the ONE run-creating POST: every delivery site goes through
// it and receives the typed classification, so no site hand-rolls the
// conflict / possibly-started / not-started distinction (the class of bug
// where a site skips the conflict check and suppresses a definite
// rejection). Conflict is checked FIRST: ErrRunConflict would otherwise
// classify as possibly-started.
func (s *PieceStreamer) startRun(input string) startResult {
	id, err := s.up.StartRun(s.stopCtx, input)
	switch {
	case err == nil:
		return startResult{outcome: startStarted, runID: id}
	case errors.Is(err, hermes.ErrRunConflict):
		return startResult{outcome: startConflict, err: err}
	case startRunAmbiguous(err):
		return startResult{outcome: startPossiblyStarted, err: err}
	default:
		return startResult{outcome: startNotStarted, err: err}
	}
}

// StreamStatus is the race-safe snapshot of the PieceStreamer's counters,
// handed out by Status() (same style as AutoSendStatus). PiecesSent and
// FinalsSent pin ATTEMPTS (incremented before each upstream call),
// mirroring AutoSender's SentCount semantics; Replies counts published
// agent_reply events.
type StreamStatus struct {
	PiecesSent int
	FinalsSent int
	Replies    int
	Drops      int
	// Suppressed counts piece deliveries the ambiguous-start rule refused
	// (startUncertain set, no live run: a run for the utterance may already
	// exist on the gateway, so no blind retry follows — doc §6).
	Suppressed int
}

// PieceStreamer delivers each utterance segment to the Hermes agent in
// pieces of locked words only, under one of three send-modes.
type PieceStreamer struct {
	cfg config.LLMConfig
	bus *events.Bus
	up  upstream // delivery seam (nil → state machine only; see NewPieceStreamer)
	rec *telemetry.Recorder
	// evrec records agent_reply events into the events store (nil →
	// bus-only publishing; SetEventRecorder wires the production store).
	evrec EventRecorder
	mode  atomic.Value // SendMode — the active send mode (set at construction; SetMode switches)

	mu sync.Mutex
	ex *streamExchange // nil when no exchange is open

	// sealed holds exchanges sealed by a segment boundary (append order):
	// their close is still coming and must act on THEIR live state, never
	// be polluted by the new segment's partials. A close pairs with its
	// entry by SEGMENT IDENTITY (the closing event's Metadata["seg"]), not
	// by arrival order — a failed detection's close never arrives, and FIFO
	// order would mispair the next close onto the wrong exchange.
	// retiredSegs remembers sealed exchanges' segment ids so their stale
	// straggler partials are ignored instead of landing on the current
	// exchange.
	sealed      []*streamExchange
	retiredSegs []string

	// parkedFinals holds closes whose fresh run-creating POST was
	// DEFINITIVELY rejected (409): the gateway's single run slot is held
	// by another utterance's run and the closing exchange tracks none of
	// it. Each parked job delivers through startFinalRun once the slot
	// frees — never failed for the conflict, never merged into or steered
	// into the holder's run. A close that outlives parkedMaxAge expires
	// UNDELIVERED (record "failed", one WARN): the utterance is stale and
	// must never ride minutes after a newer one.
	// drainingFinals serializes the drain against itself (a wake during
	// a drain is picked up by the running loop). Guarded by mu.
	parkedFinals   []parkedFinal
	drainingFinals bool
	// parkedMaxAge is the expiry bound for parked closes (resolved from
	// cfg.ParkedFinalMaxAgeSeconds at construction; 0/negative → 30 s).
	parkedMaxAge time.Duration
	// reparkedFinal is set by parkFinalJob when a DRAIN attempt re-parks
	// its job: the drain loop then stops instead of hot-looping the
	// gateway while the slot stays held — the job waits for the next
	// release or the parked-wake retry. Guarded by mu.
	reparkedFinal bool
	// justParkedFinal is set when the close a FINAL JOB carried parked
	// itself (409): the slot is provably held, so run() skips the
	// post-job drain — retrying the just-parked close immediately would
	// only re-409. The job rides the parked-wake instead. Guarded by mu.
	justParkedFinal bool

	pieceCh chan struct{}           // bounded piece-signal queue (merge via dirty flag)
	finalCh chan finalJob           // dedicated close queue (never merged, never dropped)
	stopCh  chan string             // bounded run-stop queue (best-effort; drop+Warn on full)
	specCh  chan *speculativeRecord // bounded speculative-delivery queue (drop on full: the close falls back)
	specs   []*speculativeRecord    // live speculative records by segment (resume lookup; FIFO, capped)

	stopCtx   context.Context
	cancel    context.CancelFunc
	wg        sync.WaitGroup
	drops     atomic.Int64 // piece-signal drops (queue full)
	notices   atomic.Int64 // piece notifications that passed the throttle
	startOnce sync.Once
	stopOnce  sync.Once

	statusMu sync.Mutex
	status   StreamStatus
}

// NewPieceStreamer returns a PieceStreamer for cfg on bus with NO delivery
// seam: the locked-words state machine runs, but nothing is ever sent
// upstream. It exists so the state-machine lock tests — which must stay
// green unmodified — keep their two-argument form. Production wiring
// (server.go) uses NewPieceStreamerUpstream. It does not subscribe or spawn
// anything — Start does.
func NewPieceStreamer(cfg config.LLMConfig, bus *events.Bus) *PieceStreamer {
	return NewPieceStreamerUpstream(cfg, bus, nil, nil)
}

// NewPieceStreamerUpstream returns the production PieceStreamer: locked
// words are delivered to up under the send mode resolved from cfg.SendMode
// ("" or an unknown value resolves to steer), and each exchange's telemetry
// is recorded on rec (a nil Recorder disables it — every Recorder method is
// nil-safe). It does not subscribe or spawn anything — Start does.
func NewPieceStreamerUpstream(cfg config.LLMConfig, bus *events.Bus, up upstream, rec *telemetry.Recorder) *PieceStreamer {
	ctx, cancel := context.WithCancel(context.Background())
	s := &PieceStreamer{
		cfg:     cfg,
		bus:     bus,
		up:      up,
		rec:     rec,
		pieceCh: make(chan struct{}, streamQueueDepth),
		finalCh: make(chan finalJob, streamFinalDepth),
		stopCh:  make(chan string, stopQueueDepth),
		specCh:  make(chan *speculativeRecord, streamSpecDepth),
		stopCtx: ctx,
		cancel:  cancel,
	}
	s.mode.Store(resolveSendMode(cfg.SendMode))
	// The parked-close max age: zero/negative falls back to the default
	// (a negative only reaches here through programmatic construction —
	// config.Load rejects it).
	s.parkedMaxAge = time.Duration(cfg.ParkedFinalMaxAgeSeconds * float64(time.Second))
	if s.parkedMaxAge <= 0 {
		s.parkedMaxAge = defaultParkedFinalMaxAge
	}
	return s
}

// SetEventRecorder wires the events-store recorder that publishAgentReply
// uses (record, then publish). Call at construction, before Start: the
// field is read by the worker without synchronization. A nil recorder
// restores bus-only publishing.
func (s *PieceStreamer) SetEventRecorder(r EventRecorder) { s.evrec = r }

// Mode returns the active send mode. Atomic — safe to call from the TUI
// goroutine while the worker delivers.
func (s *PieceStreamer) Mode() SendMode { return s.mode.Load().(SendMode) }

// SetMode switches the send mode; only the three valid values are accepted
// (anything else is ignored with a Warn). The mode is read at each delivery
// decision, so the NEXT send uses the new mode — a switch mid-exchange is
// safe: the steer run state is per-exchange and inert outside steer mode.
func (s *PieceStreamer) SetMode(m SendMode) {
	switch m {
	case ModeBatch, ModeSteer, ModeCumulative:
		s.mode.Store(m)
	default:
		slog.Warn("llm stream: ignoring invalid send mode", "mode", string(m))
	}
}

// resolveSendMode maps the configured send_mode to a valid SendMode. An
// empty value resolves to steer (the plan pins steer as the downstream
// default); config.Load already rejects unknown values, and anything
// unexpected also falls back to steer.
func resolveSendMode(s string) SendMode {
	switch SendMode(s) {
	case ModeBatch, ModeCumulative, ModeSteer:
		return SendMode(s)
	default:
		return ModeSteer
	}
}

// Start subscribes to the bus and spawns the single worker goroutine.
// Idempotent.
func (s *PieceStreamer) Start() {
	s.startOnce.Do(func() {
		s.bus.Subscribe(s.onEvent)
		s.wg.Add(1)
		go s.run()
	})
}

// BeginStop starts the stop phase WITHOUT joining: it cancels stopCtx, the
// context every upstream call and the blocking-with-stopCtx finalCh send
// select on, then SYNCHRONOUSLY drains the run-stop queue (best-effort, on
// a fresh bounded context per job): a stop job queued before the stop phase
// must still be attempted even though the worker is about to exit and the
// cancelled stopCtx would fail it instantly. Server.Shutdown calls it
// BEFORE joining the orchestrator — the detection worker publishes
// speech_detected synchronously on its own goroutine, and onEvent's
// blocking close send only unblocks when stopCtx is cancelled, so a full
// close queue behind a slow agent would otherwise hang that join (Ctrl+C
// stuck whenever an agent run is slow). The subsequent Stop() still
// unsubscribes, joins the worker and issues the bounded best-effort run
// stop. Idempotent (CancelFunc is) and safe when Start never ran.
func (s *PieceStreamer) BeginStop() {
	s.cancel()
	s.drainStopJobs()
}

// Stop unsubscribes, cancels any in-flight upstream call, joins the worker,
// drains any run-stop jobs still queued AFTER the worker exited, and
// — when a run is still active — issues exactly ONE best-effort Stop for
// it on a short bounded context (streamShutdownStopTimeout, 2 s pinned):
// shutdown must not hang on the agent. The drain covers the late-queue
// window: onEvent stays subscribed across the orchestrator join, so a
// wakeword (or a sealed-overflow abandon) landing after the worker exited
// has no consumer — its run would otherwise be orphaned. Idempotent and
// safe when Start never ran. Queued CLOSES are abandoned (a close still
// queued when Stop is called is dropped — the process is shutting down);
// closes already PARKED are swept by stopActiveRunAtShutdown: their records
// finish "shutdown" and the queue clears. Safe to call after BeginStop
// (the cancel is then a no-op re-cancel).
func (s *PieceStreamer) Stop() {
	s.stopOnce.Do(func() {
		s.bus.Unsubscribe(s.onEvent)
		s.cancel()
		s.wg.Wait()
		s.drainStopJobs()
		s.stopActiveRunAtShutdown()
	})
}

// stopActiveRunAtShutdown best-effort cleans up AFTER the worker has
// joined: it sweeps the PARKED-close queue first (each parked record
// finishes "shutdown", the queue clears), then walks the open exchange AND
// the sealed backlog (a sealed exchange can hold a live run of its own —
// its close never arrived), stops every still-active run and finishes every
// open telemetry record with the distinct outcome "shutdown" (Finish is
// idempotent, so a record already finished — e.g. a sealed-overflow
// abandon — is untouched). The
// bounded context is deliberately FRESH per stop: stopCtx is already
// cancelled, so the in-flight calls are dead, but the shutdown Stop still
// needs a deadline of its own — the agent may be slow and the process must
// return. Best-effort throughout: an error is logged (Warn) and never
// retried, and the run flag clears either way.
func (s *PieceStreamer) stopActiveRunAtShutdown() {
	// PARKED CLOSES FIRST (before the up==nil guard — the worker is
	// joined, so nothing else will ever drain them): every parked close's
	// record finishes "shutdown" and the queue clears — no telemetry is
	// left open by the shutdown.
	s.mu.Lock()
	parked := s.parkedFinals
	s.parkedFinals = nil
	s.mu.Unlock()
	for _, p := range parked {
		s.rec.Finish(p.rec, "shutdown")
	}
	if s.up == nil {
		return
	}
	s.mu.Lock()
	targets := make([]*streamExchange, 0, len(s.sealed)+1)
	if s.ex != nil {
		targets = append(targets, s.ex)
	}
	targets = append(targets, s.sealed...)
	s.sealed = nil
	s.mu.Unlock()
	for _, ex := range targets {
		s.mu.Lock()
		runID := ""
		if ex.runActive {
			runID = ex.runID
			ex.runActive = false
		}
		s.mu.Unlock()
		if runID != "" {
			ctx, cancel := context.WithTimeout(context.Background(), streamShutdownStopTimeout)
			if err := s.up.Stop(ctx, runID); err != nil {
				slog.Warn("llm stream: shutdown run stop failed", "run", runID, "error", err)
			}
			cancel()
		}
		s.rec.Finish(ex.rec, "shutdown")
	}
}

// freshCloseExchangeLocked begins the telemetry record for a close that
// pairs with NO exchange: a RETIRED segment's late close, or a seg-less
// (buffered STT) close against a TAGGED open exchange whose own
// segment-stamped close is still coming. The transcript is delivered as
// its OWN exchange on the event's device — the user spoke a real command,
// and dropping it silenced it — while the open exchange, if any, is left
// untouched for its own close.
func (s *PieceStreamer) freshCloseExchangeLocked(deviceID string) *streamExchange {
	return &streamExchange{
		deviceID:   deviceID,
		rec:        s.rec.Begin(string(s.Mode()), deviceID, time.Now()),
		freshClose: true,
	}
}

// onEvent is the bus subscriber: it runs on the PUBLISHING goroutine
// (bus.Publish is synchronous) and must never block. The wakeword branch
// swaps the exchange state outright and fires the run-stop job with a
// NON-BLOCKING send; the speech branch hands the close to a dedicated queue
// with a blocking-with-stopCtx send (close loss is a defect; only shutdown
// may abandon one).
func (s *PieceStreamer) onEvent(e events.Event) {
	switch e.EventType {
	case eventTypeWakewordDetected:
		// A retrigger cancels the previous capture's audio: abandon any open
		// exchange that never received a close (send nothing for it), finish
		// its telemetry as abandoned, best-effort stop its active run, and
		// begin a fresh exchange carrying this event's device. The stop job
		// is a non-blocking send — the bus contract forbids blocking here —
		// and dropping it is safe (stopping a run is best-effort).
		s.mu.Lock()
		prev := s.ex
		stopRun, runID := false, ""
		if prev != nil {
			stopRun, runID = prev.runActive, prev.runID
			prev.runActive = false
			if prev.seg != "" {
				// Retire the abandoned segment: its straggler partials must
				// not land on the new exchange.
				s.retiredSegs = append(s.retiredSegs, prev.seg)
				if len(s.retiredSegs) > streamRetiredSegsCap {
					s.retiredSegs = s.retiredSegs[1:]
				}
			}
		}
		s.ex = &streamExchange{
			deviceID: e.DeviceID,
			rec:      s.rec.Begin(string(s.Mode()), e.DeviceID, time.Now()),
		}
		s.mu.Unlock()
		if stopRun {
			select {
			case s.stopCh <- runID:
			default:
				slog.Warn("llm stream: stop queue full; run stop dropped", "run", runID)
			}
		}
		if prev != nil {
			s.rec.Finish(prev.rec, "abandoned")
		}
	case eventTypeSpeechDetected:
		transcript := ""
		if e.Transcription != nil {
			transcript = strings.TrimSpace(*e.Transcription)
		}
		// The orchestrator stamps the closing utterance's wyoming segment
		// id into Metadata["seg"] whenever a streaming session existed —
		// close pairing keys on that IDENTITY, never on arrival order: a
		// failed detection publishes detection_error INSTEAD of this event,
		// so a sealed entry's close may never arrive and the next close
		// would mispair onto the wrong exchange under FIFO order.
		seg := ""
		if v, ok := e.Metadata["seg"].(string); ok {
			seg = strings.TrimSpace(v)
		}
		s.mu.Lock()
		var ex *streamExchange
		dropClose := false
		if seg != "" {
			if i := slices.IndexFunc(s.sealed, func(x *streamExchange) bool { return x.seg == seg }); i >= 0 {
				// This close IS the sealed exchange's: pop it by identity
				// (not necessarily the oldest) and close it with its OWN
				// live state.
				ex = s.sealed[i]
				s.sealed = slices.Delete(s.sealed, i, i+1)
			} else if slices.Contains(s.retiredSegs, seg) {
				// A close for a segment whose exchange was ABANDONED (a
				// wake retrigger retired it: record finished, run stop
				// queued). Pairing it with the OPEN exchange — the NEXT
				// utterance's — would steer the cancelled utterance's
				// transcript as [FINAL] into the new run. The transcript
				// is still a real command: deliver it as its OWN fresh
				// exchange. The delivery CONSUMES the retirement (the
				// segment no longer awaits a close), so a second close
				// for the same segment falls through to the stranger
				// drop below.
				i := slices.Index(s.retiredSegs, seg)
				s.retiredSegs = slices.Delete(s.retiredSegs, i, i+1)
				ex = s.freshCloseExchangeLocked(e.DeviceID)
			} else if s.ex != nil && s.ex.seg != "" && s.ex.seg != seg {
				// A stranger segment (no sealed entry, not retired): the
				// open exchange's own close is still coming — closing it
				// here mispairs BOTH closes. Drop this one and keep the
				// open exchange for its own.
				slog.Warn("llm stream: close segment matches no exchange; open exchange kept",
					"seg", seg, "open_seg", s.ex.seg)
				dropClose = true
			} else {
				// The open exchange (tagged with this segment or untagged,
				// no sealed backlog entry): the honest pairing.
				ex = s.ex
				s.ex = nil
			}
		} else {
			if s.ex != nil && s.ex.seg != "" {
				// A seg-less close (the buffered STT path) against a TAGGED
				// open exchange: a streaming session existed for that
				// exchange, so its own segment-stamped close is still
				// coming — this mismatched close must not steal its
				// pairing. Deliver it as its OWN fresh exchange instead of
				// dropping: the tagged exchange got its tag from a
				// continuation session's adopted partial, and this
				// buffered utterance's transcript is real — a drop lost
				// the command with only a Warn.
				ex = s.freshCloseExchangeLocked(e.DeviceID)
			} else {
				// No segment identity on the close (the buffered STT path,
				// no streaming session): sealed exchanges are ALWAYS tagged
				// (a seal requires a segment id), so a seg-less close can
				// never be theirs — the open (untagged) exchange is the
				// honest pairing. A non-empty backlog then means a close is
				// missing for it (its detection likely failed); it waits
				// for the overflow/shutdown cleanup.
				if len(s.sealed) > 0 {
					slog.Warn("llm stream: close carries no segment id; sealed backlog retained",
						"sealed", len(s.sealed))
				}
				ex = s.ex
				s.ex = nil // close the exchange: at most one close per exchange
			}
		}
		s.mu.Unlock()
		if dropClose {
			return
		}
		if transcript == "" || transcript == stt.FallbackTranscript {
			// Parity with AutoSender's filter: the utterance's CONTENT is
			// filtered — no authoritative transcript is delivered and the
			// record lands with the distinct "filtered" outcome.
			//
			// CUMULATIVE and STEER still deliver the CLOSE: their preambles
			// reserve spoken replies for [FINAL] ("otherwise wait for
			// [FINAL]"), so a silently dropped close leaves the agent
			// holding its spoken reply forever — the 2026-12-15 live
			// failure ("no [FINAL] marker yet, so I'm holding any spoken
			// reply per protocol", then no second llm_send ever), which the
			// 2026-12-16 field bundle reproduced in STEER mode (the close
			// was silently dropped, the agent waited forever). The worker
			// delivers the bare "[FINAL] <transcript>" marker (the
			// transcript is empty or the STT's own fallback label) through
			// each mode's normal terminal machinery — cumulative's marker
			// RUN (one-active-run serialization, 409 single replacement,
			// bounded poll), steer's steer-into-the-live-run / framed fresh
			// run / 409 replacement — and the record finishes "filtered"
			// whatever the marker's outcome. BATCH keeps the silent close
			// (an active run is stopped through the stop queue).
			if mode := s.Mode(); mode == ModeCumulative || mode == ModeSteer {
				device := streamUnknownDevice
				if ex != nil {
					device = ex.deviceID
				}
				select {
				case s.finalCh <- finalJob{deviceID: device, transcript: transcript, ex: ex, filtered: true}:
				case <-s.stopCtx.Done():
					slog.Warn("llm stream: shutdown abandoned a queued close")
				}
				return
			}
			s.closeFiltered(ex)
			return
		}
		device := streamUnknownDevice
		if ex != nil {
			device = ex.deviceID
		}
		select {
		case s.finalCh <- finalJob{deviceID: device, transcript: transcript, ex: ex, spec: s.lookupSpec(seg)}:
		case <-s.stopCtx.Done():
			slog.Warn("llm stream: shutdown abandoned a queued close")
		}
	case eventTypeSpeechSoftClosed:
		s.handleSoftClosed(e)
	case eventTypeSpeechResumed:
		s.handleSpeechResumed(e)
	}
}

// ---------------------------------------------------------------------------
// Speculative early [FINAL] with cancel-on-continuation.
//
// The endpoint machine fires a PROVISIONAL outcome at
// endpointing.speculative_close_seconds of silence (while the run is still
// open) and a RESUMED outcome when speech continues after a sub-threshold
// blip; the orchestrator publishes them as speech_soft_closed /
// speech_resumed with Metadata["seg"]. The soft close queues ONE
// speculative delivery (the last RAW partial snapshot as the [FINAL] text)
// on a bounded, non-blocking queue; the resume cancels it. The
// authoritative close consults the record: SKIP (word-equal + published),
// CORRECTION framing (differs, or cancelled), or today's path (never
// dispatched / failed). Batch is out of scope (G7). Telemetry discipline
// (C1/G1): speculative deliveries NEVER touch the shared record.
// ---------------------------------------------------------------------------

// lookupSpec returns the live speculative record for seg (newest first), or
// nil. Called on the publishing goroutine (close pairing in onEvent); the
// record's seg is immutable, and consultSpeculative reads the rest under
// s.mu on the worker.
func (s *PieceStreamer) lookupSpec(seg string) *speculativeRecord {
	if seg == "" {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	for i := len(s.specs) - 1; i >= 0; i-- {
		if s.specs[i].seg == seg {
			return s.specs[i]
		}
	}
	return nil
}

// handleSoftClosed records ONE speculative delivery request: the closing
// segment's last raw partial snapshot becomes the speculative [FINAL] text,
// delivered while the silence run is still open. Batch dispatches nothing
// (G7: the batch close is a fresh run — a speculative batch run would
// duplicate it unsafely). The snapshot floor is speculativeMinWords: a
// 1-3-word snapshot is not a meaningful utterance to deliver early. The
// enqueue is NON-BLOCKING with drop (G2): a full queue drops the spec and
// the close falls back to today's path — no delivery is ever lost.
func (s *PieceStreamer) handleSoftClosed(e events.Event) {
	if s.up == nil || s.Mode() == ModeBatch {
		return
	}
	seg := ""
	if v, ok := e.Metadata["seg"].(string); ok {
		seg = strings.TrimSpace(v)
	}
	if seg == "" {
		return
	}
	s.mu.Lock()
	var ex *streamExchange
	if s.ex != nil && s.ex.seg == seg {
		ex = s.ex
	} else {
		for _, x := range s.sealed {
			if x.seg == seg {
				ex = x
				break
			}
		}
	}
	if ex == nil || len(ex.prev) < speculativeMinWords {
		s.mu.Unlock()
		return
	}
	rec := &speculativeRecord{seg: seg, deviceID: ex.deviceID, text: strings.Join(ex.prev, " "), ex: ex}
	s.specs = append(s.specs, rec)
	if len(s.specs) > defaultStreamSpecDepth {
		s.specs = s.specs[1:]
	}
	s.mu.Unlock()
	select {
	case s.specCh <- rec:
	default:
		slog.Warn("llm stream: speculative queue full; soft close dropped (close falls back)", "seg", seg)
	}
}

// handleSpeechResumed cancels the segment's speculative delivery (R1: the
// exchange SURVIVES — resumed speech keeps receiving mid-utterance deltas
// and the authoritative close takes over). rec.cancelled is written under
// s.mu (the worker reads it under s.mu in deliverSpeculative and in the
// poll's cancelled-guard). The run stops ride DIRECT fire-and-forget
// goroutines on fresh bounded contexts (C2: stopCh has no consumer while
// the worker polls the spec run — routing the stop through the queue
// would never land). Prefix stop (R5): in cumulative mode
// llm.speculative_stop_prefix ALSO stops the exchange's in-flight prefix
// run when it differs from the spec run's — the resumed deltas start fresh.
func (s *PieceStreamer) handleSpeechResumed(e events.Event) {
	if s.up == nil {
		return
	}
	seg := ""
	if v, ok := e.Metadata["seg"].(string); ok {
		seg = strings.TrimSpace(v)
	}
	if seg == "" {
		return
	}
	s.mu.Lock()
	var rec *speculativeRecord
	for i := len(s.specs) - 1; i >= 0; i-- {
		if s.specs[i].seg == seg {
			rec = s.specs[i]
			break
		}
	}
	stops := []string{}
	if rec != nil {
		rec.cancelled = true
		if rec.runID != "" {
			stops = append(stops, rec.runID)
		}
		if rec.ex != nil && rec.ex.runActive && rec.ex.runID == rec.runID {
			// The spec run IS the exchange's live run and it is being
			// stopped: resumed deltas must start a fresh run, not steer
			// into a cancelled one.
			rec.ex.runActive = false
		}
		if s.cfg.SpeculativeStopPrefix && s.Mode() == ModeCumulative &&
			rec.ex != nil && rec.ex.runActive && rec.ex.runID != rec.runID {
			stops = append(stops, rec.ex.runID)
		}
	}
	s.mu.Unlock()
	if rec == nil {
		return
	}
	for _, runID := range stops {
		s.stopSpecRun(runID)
	}
}

// stopSpecRun issues ONE direct, fire-and-forget run stop on a fresh
// bounded context (C2 — see handleSpeechResumed).
func (s *PieceStreamer) stopSpecRun(runID string) {
	go func() {
		ctx, cancel := context.WithTimeout(context.Background(), streamSpecStopTimeout)
		defer cancel()
		if err := s.up.Stop(ctx, runID); err != nil {
			slog.Warn("llm stream: speculative run stop failed", "run", runID, "error", err)
		}
	}()
}

// deliverSpeculative sends ONE soft-closed snapshot as the speculative
// early [FINAL] (worker-side; serial — never concurrent with the close's
// own delivery). Telemetry discipline (C1/G1): the delivery never touches
// the shared record — no markFirstSend, no counters, no MarkFinalized/
// Finish — and its llm_send carries the "speculative" kind; nothing is
// published for a cancelled spec. CUMULATIVE: ONE run carries the snapshot
// (the session-opening preamble folded while cumOpened is false) and is
// adopted onto the still-open exchange, so the close's 409/cleanup and
// skip/correction consultation act on the live run. STEER: a live run
// takes a direct Steer (NO staleness guard — the run is the exchange's
// own and its output is a legitimate mid-utterance reply, R1); with no
// live run ONE framed fresh run starts (the ambiguous-start suppression
// applies: a run for this utterance may already exist).
func (s *PieceStreamer) deliverSpeculative(rec *speculativeRecord) {
	if s.up == nil {
		return
	}
	s.mu.Lock()
	rec.dispatched = true
	cancelled := rec.cancelled
	ex := rec.ex
	mode := s.mode.Load().(SendMode)
	cumOpened := ex != nil && ex.cumOpened
	runID, runActive := "", false
	if ex != nil {
		runID, runActive = ex.runID, ex.runActive
	}
	s.mu.Unlock()
	if cancelled {
		// Resumed before the worker picked the record up: publish nothing.
		slog.Debug("llm stream: speculative delivery cancelled before dispatch; nothing sent", "seg", rec.seg)
		return
	}
	text := FinalInput(rec.text)
	switch mode {
	case ModeCumulative:
		s.deliverSpeculativeCumulative(rec, ex, !cumOpened, text)
	case ModeSteer:
		if runActive && !s.runTerminalAtClose(runID) {
			s.deliverSpeculativeSteerIntoRun(rec, runID, text)
			return
		}
		s.deliverSpeculativeFreshRun(rec, ex, steerStartPreamble+"\n\n"+text)
	}
	// Batch: never enqueued (handleSoftClosed gates); a mid-flight mode
	// switch simply delivers nothing.
}

// deliverSpeculativeCumulative sends the snapshot as ONE cumulative run:
// the preamble folds in while the session is unopened (cumOpened false at
// dispatch), the accepted run is adopted onto the exchange, then polled
// with the cancelled-guard (a resume mid-poll surfaces NOTHING — C1).
// A failed start leaves the close to deliver the authoritative text
// (consultSpeculative: failed → today's path/correction). A DEFINITE 409
// created NO run and must NOT set startUncertain (R3/G5: the flag would
// suppress the close's authoritative delivery) — like every other
// run-creating site, ErrRunConflict is checked FIRST.
func (s *PieceStreamer) deliverSpeculativeCumulative(rec *speculativeRecord, ex *streamExchange, first bool, text string) {
	input := cumulativeRunInput(first, text)
	s.publishLLMSend(ex.deviceID, ModeCumulative, llmSendKindSpeculative, input)
	res := s.startRun(input)
	if res.outcome != startStarted {
		s.markSpecFailed(rec)
		switch res.outcome {
		case startConflict:
			// Definite rejection — no run was created; the exchange stays
			// unpoisoned and the close proceeds exactly as today (its own
			// 409 replacement machinery handles a held slot).
			slog.Warn("llm stream: speculative run start rejected with 409; the close delivers the authoritative text",
				"device", ex.deviceID, "error", res.err)
		case startPossiblyStarted:
			s.markStartUncertain(ex)
			slog.Warn("llm stream: speculative run start failed; the close delivers the authoritative text",
				"device", ex.deviceID, "error", res.err)
		default: // startNotStarted — the input never reached the gateway.
			slog.Warn("llm stream: speculative run start failed; the close delivers the authoritative text",
				"device", ex.deviceID, "error", res.err)
		}
		return
	}
	id := res.runID
	adopted, cancelledNow := s.adoptSpecRun(rec, ex, id, true)
	if cancelledNow {
		// C2 post-start recheck: the resume landed mid-StartRun — the bus
		// handler may have read an empty runID and stopped nothing.
		s.stopSpecRun(id)
		return
	}
	if !adopted {
		slog.Warn("llm stream: speculative run started for a sealed exchange; stopping it", "device", ex.deviceID, "run", id)
		s.stopSpecRun(id)
		return
	}
	outcome := s.finalizeAndReleaseRun(ex, id, ex.deviceID, nil, s.specCancelledGuard(rec))
	if outcome == outcomeCompleted {
		s.mu.Lock()
		rec.published = true
		ex.runOutputPublished = true // the reply surfaced — a 409 cleanup must not repeat it
		s.mu.Unlock()
	}
}

// deliverSpeculativeSteerIntoRun steers the snapshot into the exchange's
// LIVE run (R1: the exchange survives a resume, so no staleness/cancelled
// guard — the run's terminal output is a legitimate mid-utterance reply).
// published marks the spec text as delivered so a word-equal close skips.
// A DEFINITE completion clears the run and flags its output published: the
// resumed speech's next steer must take the fresh-run path, not 409 into
// the dead run and re-publish the same reply.
func (s *PieceStreamer) deliverSpeculativeSteerIntoRun(rec *speculativeRecord, runID, text string) {
	s.publishLLMSend(rec.ex.deviceID, ModeSteer, llmSendKindSpeculative, text)
	ok, err := s.up.Steer(s.stopCtx, runID, text)
	if err != nil || !ok {
		s.markSpecFailed(rec)
		slog.Warn("llm stream: speculative steer failed; the close delivers the authoritative text",
			"device", rec.ex.deviceID, "run", runID, "error", err)
		return
	}
	outcome := s.finalizeAndReleaseRun(rec.ex, runID, rec.ex.deviceID, nil)
	if outcome == outcomeCompleted {
		s.mu.Lock()
		rec.published = true
		if rec.ex != nil {
			rec.ex.runOutputPublished = true // the reply surfaced — a 409 cleanup must not repeat it
		}
		s.mu.Unlock()
	}
}

// deliverSpeculativeFreshRun starts ONE framed fresh run for a steer
// exchange with no live run (a session may never have been opened): the
// ambiguous-start suppression applies exactly as on the close's fresh-run
// path (a run for this utterance may already exist — doc §6), and the
// accepted run is adopted + polled with the cancelled-guard. A DEFINITE 409
// created NO run and must NOT set startUncertain (R3/G5 — the flag would
// suppress the close's authoritative delivery), so ErrRunConflict is
// checked FIRST, as on every other run-creating site.
func (s *PieceStreamer) deliverSpeculativeFreshRun(rec *speculativeRecord, ex *streamExchange, input string) {
	device := streamUnknownDevice
	if ex != nil {
		device = ex.deviceID
		s.mu.Lock()
		uncertain := ex.startUncertain
		s.mu.Unlock()
		if uncertain {
			s.markSpecFailed(rec)
			slog.Warn("llm stream: speculative fresh run suppressed — a run for this utterance may already be active (no blind retry)",
				"device", device)
			return
		}
	}
	s.publishLLMSend(device, ModeSteer, llmSendKindSpeculative, input)
	res := s.startRun(input)
	if res.outcome != startStarted {
		s.markSpecFailed(rec)
		switch res.outcome {
		case startConflict:
			// Definite rejection — no run was created; the exchange stays
			// unpoisoned and the close proceeds exactly as today.
			slog.Warn("llm stream: speculative fresh run start rejected with 409; the close delivers the authoritative text",
				"device", device, "error", res.err)
		default:
			if res.outcome == startPossiblyStarted && ex != nil {
				s.markStartUncertain(ex)
			}
			slog.Warn("llm stream: speculative fresh run start failed; the close delivers the authoritative text",
				"device", device, "error", res.err)
		}
		return
	}
	id := res.runID
	adopted, cancelledNow := s.adoptSpecRun(rec, ex, id, false)
	if cancelledNow {
		s.stopSpecRun(id)
		return
	}
	if !adopted {
		slog.Warn("llm stream: speculative run started for a sealed exchange; stopping it", "device", device, "run", id)
		s.stopSpecRun(id)
		return
	}
	outcome := s.finalizeAndReleaseRun(ex, id, device, nil, s.specCancelledGuard(rec))
	if outcome == outcomeCompleted {
		s.mu.Lock()
		rec.published = true
		if ex != nil {
			ex.runOutputPublished = true // the reply surfaced — a 409 cleanup must not repeat it
		}
		s.mu.Unlock()
	}
}

// adoptSpecRun records an ACCEPTED speculative run: rec.runID (the resume
// cancel's target) and — while the exchange is still the open one —
// adoption onto it (the run becomes the exchange's live run: resumed
// deltas continue on it and the close's cleanup machinery acts on it).
// cumulative marks the session open (the preamble rode the spec input).
// Returns (adopted, cancelledNow): cancelledNow is the C2 post-start
// recheck — the resume may have landed mid-StartRun, after the bus
// handler read an empty rec.runID; the caller fires the direct stop.
func (s *PieceStreamer) adoptSpecRun(rec *speculativeRecord, ex *streamExchange, id string, cumulative bool) (adopted, cancelledNow bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	rec.runID = id
	cancelledNow = rec.cancelled
	adopted = ex != nil && s.ex == ex
	if adopted {
		ex.runID, ex.runActive = id, true
		ex.runOutputPublished = false // a NEW run's output has not surfaced
		if cumulative {
			ex.cumOpened = true
		}
	}
	return adopted, cancelledNow
}

func (s *PieceStreamer) markSpecFailed(rec *speculativeRecord) {
	s.mu.Lock()
	rec.failed = true
	s.mu.Unlock()
}

// specCancelledGuard is the cancelled-spec staleness guard for a spec run's
// finalize poll: once speech resumes, the rec's run's terminal output must
// NOT be published (C1: a cancelled spec publishes nothing) — the guard
// fires on the terminal status and the poll returns the stale sentinel.
func (s *PieceStreamer) specCancelledGuard(rec *speculativeRecord) func(hermes.RunStatus) bool {
	return func(hermes.RunStatus) bool {
		s.mu.Lock()
		defer s.mu.Unlock()
		return rec.cancelled
	}
}

// consultSpeculative decides what the authoritative close does about the
// segment's speculative delivery (the record attached to the close job).
// Returns true when the close's delivery is SKIPPED — the spec run
// published a terminal reply AND its text WORD-EQUALS the final transcript
// (R2: the close delivers nothing more; the record finishes "completed").
// Otherwise it sets job.correction when the close must carry
// [correction] framing: the spec was CANCELLED (R2: correction EVEN on
// word-equality — the agent's context holds a cancelled speculative turn)
// or the final text DIFFERS (the authoritative transcript corrects the
// speculative one). No spec / never dispatched / failed / unpublished:
// today's path, no framing. The outcome is logged for diagnosis (the
// shared record is untouched by speculative deliveries either way).
func (s *PieceStreamer) consultSpeculative(job *finalJob) bool {
	spec := job.spec
	// The record's mutable flags are written under s.mu (handleSpeechResumed
	// cancels; the worker dispatches/fails/publishes) — snapshot them under
	// the lock like every other reader of the record (seg/text are immutable
	// after handleSoftClosed); an unlocked read races the cancel write.
	s.mu.Lock()
	cancelled, dispatched, failed, published := spec.cancelled, spec.dispatched, spec.failed, spec.published
	s.mu.Unlock()
	specWords, finalWords := strings.Fields(spec.text), strings.Fields(job.transcript)
	outcome, skip := "differs", false
	switch {
	case cancelled:
		outcome = "cancelled"
		job.correction = true
	case !dispatched:
		outcome = "not-dispatched"
	case failed:
		outcome = "failed"
	case published && slices.Equal(specWords, finalWords):
		outcome = "equal"
		skip = true
	default:
		job.correction = true
	}
	slog.Debug("llm stream: speculative close consultation",
		"outcome", outcome, "device", job.deviceID,
		"spec_words", len(specWords), "final_words", len(finalWords),
		"common_prefix_words", commonWordPrefixLen(specWords, finalWords))
	return skip
}

// OnPartial applies one cumulative STT snapshot (the wyoming reader's
// PartialSink) to the locked-words state machine, without segment identity
// (a single implicit exchange). It runs on the wyoming reader goroutine.
// See OnPartialSegment for the segment-aware path.
func (s *PieceStreamer) OnPartial(text string) {
	s.OnPartialSegment("", text)
}

// OnPartialSegment applies one cumulative STT snapshot tagged with its
// wyoming SESSION's segment id (the PartialSink first argument). Everything
// OnPartial does, plus segment-boundary handling: a partial from a NEW
// session while a DIFFERENT segment's exchange is still open (the old
// utterance's speech_detected has not arrived yet — the cap-continuation
// race) seals the old exchange instead of polluting it: the old exchange
// keeps its own locked state and is closed later by its own speech_detected
// (which pairs with it by SEGMENT IDENTITY, never by arrival order), the
// new segment's words start their own exchange and their own run. Partials
// from a RETIRED segment are stale stragglers of a sealed exchange and are
// ignored. An empty seg (""), as the untagged OnPartial path passes,
// disables all boundary logic: the snapshot applies to the current exchange
// exactly as before.
func (s *PieceStreamer) OnPartialSegment(seg, text string) {
	S := strings.Fields(text)
	if len(S) == 0 {
		return
	}
	s.mu.Lock()
	if seg != "" {
		if slices.Contains(s.retiredSegs, seg) {
			// A stale straggler of a retired segment: its exchange is sealed
			// and awaiting its own close — never merge it into the current one.
			s.mu.Unlock()
			return
		}
		if s.ex != nil && s.ex.seg != "" && s.ex.seg != seg {
			// Segment boundary: seal the old exchange (its close is coming)
			// and start a fresh one for the new session's words.
			s.sealLocked(s.ex)
		}
	}
	if s.ex == nil {
		// Implicit begin: a continuation segment's session emits partials
		// with no preceding wakeword_detected. Same delivery, no re-announce;
		// the device is unknown until a wakeword names one.
		s.ex = &streamExchange{
			deviceID: streamUnknownDevice,
			seg:      seg,
			rec:      s.rec.Begin(string(s.Mode()), streamUnknownDevice, time.Now()),
		}
	} else if s.ex.seg == "" {
		// Adopt the segment id into a wakeword-created (or untagged) exchange.
		s.ex.seg = seg
	}
	ex := s.ex

	// Two-snapshot + margin lock: the confirmed words are the common prefix
	// of the previous and current snapshots minus the speculative tail.
	n := commonWordPrefixLen(ex.prev, S)
	margin := n - streamMarginWords
	if margin < 0 {
		margin = 0
	}
	confirmed := S[:margin]

	// Telemetry hook: the first non-empty confirmed set stamps the first
	// locked word (idempotent per record).
	if len(confirmed) > 0 {
		s.rec.MarkFirstLocked(ex.rec, time.Now())
	}

	// Revision handling: roll back ONLY when a LOCKED word itself was
	// revised — committed is no longer a word-level prefix of the new
	// SNAPSHOT. A snapshot whose speculative tail merely changed
	// ("lights"→"light") collapses the confirmed region (the margin
	// truncates it) WITHOUT touching committed: comparing against
	// confirmed read that collapse as a locked-prefix revision, rolling
	// back words that did not change and steering a bogus [correction].
	// When whisper rescoring bites anyway, committed rolls back to the
	// longest word-prefix of confirmed that committed also has — the
	// authoritative close is self-healing.
	if !wordsIsPrefix(ex.committed, S) {
		kept := commonWordPrefixLen(ex.committed, confirmed)
		slog.Warn("llm stream: partial revised a locked prefix; rolled back",
			"device", ex.deviceID, "from_words", len(ex.committed), "to_words", kept)
		ex.committed = slices.Clone(ex.committed[:kept])
		// Delivery-layer hooks (the locked-words behaviour above is
		// unchanged): the next steer delivery owes a [correction] steer,
		// and the corrections counter (the rollback count, per the
		// telemetry Record) advances. The finalize close is unaffected:
		// it re-delivers the FULL [FINAL]-marked transcript whatever the
		// run's state.
		ex.correctionPending = true
		s.rec.Incr(ex.rec, "corrections")
	}

	wake := false
	if len(confirmed) > len(ex.committed) {
		delta := len(confirmed) - len(ex.committed)
		if delta >= streamMinPieceWords || endsSentencePunct(confirmed[len(confirmed)-1]) {
			// New locked words and the throttle passes: mark the exchange and
			// advance committed. (When the throttle does NOT pass, committed
			// is deliberately left alone — the words wait for the next
			// snapshot, and the cumulative send recovers them.)
			ex.committed = slices.Clone(confirmed)
			ex.dirty = true
			wake = true
		}
	}
	ex.prev = slices.Clone(S)
	s.mu.Unlock()

	if wake {
		s.notices.Add(1)
		select {
		case s.pieceCh <- struct{}{}:
		default:
			// A dropped signal is safe: the exchange stays dirty, and any
			// signal already queued makes the worker re-check.
			slog.Warn("llm stream: piece queue full; signal dropped",
				"drops", s.drops.Add(1))
		}
	}
}

// sealLocked retires one open exchange and parks it on the sealed FIFO for
// its own (still-arriving) close. It retires the exchange's segment id so
// straggler partials of that session are ignored, and trims both bounded
// structures — an overflow abandons the OLDEST sealed exchange outright
// (its run stop is queued best-effort). Caller holds s.mu.
func (s *PieceStreamer) sealLocked(ex *streamExchange) {
	if ex.seg != "" {
		s.retiredSegs = append(s.retiredSegs, ex.seg)
		if len(s.retiredSegs) > streamRetiredSegsCap {
			s.retiredSegs = s.retiredSegs[1:]
		}
	}
	s.sealed = append(s.sealed, ex)
	s.ex = nil
	for len(s.sealed) > streamSealedCap {
		old := s.sealed[0]
		s.sealed = s.sealed[1:]
		if old.runActive {
			old.runActive = false
			slog.Warn("llm stream: sealed backlog overflow; abandoning oldest sealed exchange", "run", old.runID)
			select {
			case s.stopCh <- old.runID:
			default:
				slog.Warn("llm stream: stop queue full; sealed-overflow run stop dropped")
			}
		}
		s.rec.Finish(old.rec, "abandoned")
	}
}

// run is the single worker: strictly serial — concurrency 1 to the agent,
// never parallel. Piece signals merge (the latest cumulative locked text is
// read when the worker is free); closes are processed from their own queue
// and never merged or dropped; run-stop jobs cancel best-effort. After
// every processed job the worker drains the parked-close queue WHATEVER the
// job's outcome was (a give-up poll releases no run, yet the parked close
// may still ride the freed slot — the drain no longer waits for a definite
// finalize), and while closes sit parked an idle wake retries delivery on
// the streamParkedRetryInterval cadence (expiry drops stale ones).
func (s *PieceStreamer) run() {
	defer s.wg.Done()
	for {
		var parkedWake <-chan time.Time
		s.mu.Lock()
		if len(s.parkedFinals) > 0 {
			parkedWake = time.After(streamParkedRetryInterval)
		}
		s.mu.Unlock()
		select {
		case <-s.pieceCh:
			s.sendPendingPiece()
		case job := <-s.finalCh:
			s.mu.Lock()
			s.justParkedFinal = false
			s.mu.Unlock()
			s.sendFinal(job)
			s.mu.Lock()
			parked := s.justParkedFinal
			s.mu.Unlock()
			if !parked {
				// Whatever the job's outcome (definite release OR give-up),
				// the slot may have freed: drain the parked queue. A job
				// that parked its OWN close is exempt — the slot is
				// provably held; the job rides the parked-wake.
				s.drainParkedFinals()
			}
		case rec := <-s.specCh:
			s.deliverSpeculative(rec)
		case runID := <-s.stopCh:
			s.handleStopJob(runID)
			s.drainParkedFinals()
		case <-parkedWake:
			s.drainParkedFinals()
		case <-s.stopCtx.Done():
			// The stop phase began while jobs may still be queued (the
			// select above races Done against stopCh): attempt whatever
			// remains before exiting so no run is orphaned by the window.
			s.drainStopJobs()
			return
		}
	}
}

// drainStopJobs attempts every run-stop job still queued, best-effort, on
// a FRESH bounded context per job (streamShutdownStopTimeout): stopCtx is
// cancelled by the time this runs, so the jobs' original context would fail
// them instantly — the shutdown stop still needs a deadline of its own.
// Called from BeginStop (jobs queued before the stop phase are attempted
// synchronously), from the worker's exit path (jobs queued in the
// [BeginStop, worker-exit) window are still attempted) and from Stop AFTER
// the worker join (jobs queued after the exit — a late bus event during
// the orchestrator join — have no other consumer). Never blocks: the queue
// receives are non-blocking.
func (s *PieceStreamer) drainStopJobs() {
	if s.up == nil {
		return
	}
	for {
		select {
		case runID := <-s.stopCh:
			ctx, cancel := context.WithTimeout(context.Background(), streamShutdownStopTimeout)
			if err := s.up.Stop(ctx, runID); err != nil {
				slog.Warn("llm stream: shutdown run stop failed", "run", runID, "error", err)
			}
			cancel()
		default:
			return
		}
	}
}

// sendPendingPiece delivers the exchange's latest cumulative locked text
// under the ACTIVE send mode (read at delivery time — a mode switch
// mid-exchange changes the next send). The signal is always consumed (dirty
// cleared); batch mode sends nothing.
func (s *PieceStreamer) sendPendingPiece() {
	if s.up == nil {
		return // state-machine-only construction: nothing is ever sent
	}
	s.mu.Lock()
	if s.ex == nil || !s.ex.dirty {
		s.mu.Unlock()
		return
	}
	ex := s.ex
	ex.dirty = false
	mode := s.mode.Load().(SendMode)
	s.mu.Unlock()

	switch mode {
	case ModeBatch:
		// batch: the locked words are subsumed by the authoritative close —
		// the signal is consumed, nothing is sent.
	case ModeCumulative:
		s.deliverCumulativePiece(ex)
	case ModeSteer:
		s.deliverSteerPiece(ex)
	}
}

// deliverCumulativePiece starts ONE run carrying the FULL cumulative locked
// prefix on the configured session (the hermes client sends session_id with
// every StartRun, so every send of this exchange appends to the SAME Hermes
// conversation). The ambiguous-start suppression applies like every other
// run-creating path: once a start's outcome was unknown, no further
// run-creating POST follows for the exchange (a live run does not suppress —
// the 409 replacement convention covers it).
func (s *PieceStreamer) deliverCumulativePiece(ex *streamExchange) {
	s.mu.Lock()
	if ex.startUncertain && !ex.runActive {
		s.mu.Unlock()
		s.recordSuppression(ex.deviceID, ex)
		return
	}
	text := strings.Join(ex.committed, " ")
	device, rec, first := ex.deviceID, ex.rec, !ex.cumOpened
	s.mu.Unlock()

	s.deliverCumulativeRun(ex, first, text, device, rec, false, llmSendKindCumulative, false)
}

// terminalOutcome maps a terminal (close) delivery's outcome for the record:
// a FILTERED close (empty/fallback transcript) always lands "filtered" — the
// exchange closed on a discarded transcript whatever the bare-[FINAL]
// marker delivery's outcome — and otherwise the computed outcome stands.
func terminalOutcome(outcome runOutcome, filtered bool) string {
	if filtered {
		return "filtered"
	}
	return outcome.recordOutcome()
}

// deliverCumulativeFinal closes a cumulative exchange: the "[FINAL]
// <transcript>" run (carrying the on-message SAY reminder, FinalInput) is
// the LAST message on the session (the authoritative close of the
// utterance). A FILTERED close (job.filtered — empty/fallback transcript)
// still delivers the "[FINAL] <transcript>" marker: the
// preambles reserve spoken replies for [FINAL], so the close must reach
// the gateway even with no authoritative content, and the record finishes
// "filtered" whatever the marker's outcome. A suppressed exchange (ambiguous
// start, no live run) mirrors the steer finalize suppression: the close is
// not started — a run for the utterance may already exist — and the record
// fails honestly ("filtered" when the close was filtered).
func (s *PieceStreamer) deliverCumulativeFinal(job finalJob, rec *telemetry.Record) {
	text := FinalInput(job.transcript)
	if s.isFreshClose(job) {
		// An unmatched close is an EARLIER, interrupted utterance.
		text = EarlierInput(job.transcript)
	}
	if job.correction {
		// A speculative delivery already reached the agent (differing text,
		// or a cancelled run): the close corrects it — the agent must treat
		// the authoritative transcript as superseding the speculative one.
		text = correctionPrefix + text
	}
	device, first, suppress := job.deviceID, true, false
	if job.ex != nil {
		s.mu.Lock()
		first, suppress = !job.ex.cumOpened, job.ex.startUncertain && !job.ex.runActive
		s.mu.Unlock()
	}
	if suppress {
		slog.Warn("llm stream: cumulative close suppressed — a run for this utterance may already be active (no blind retry)",
			"device", device)
		s.rec.Finish(rec, terminalOutcome(outcomeFailed, job.filtered))
		return
	}
	s.deliverCumulativeRun(job.ex, first, text, device, rec, true, llmSendKindFinal, job.filtered)
}

// cumulativeRunInput builds ONE cumulative run-creating input. first marks
// the session-opening run: the pinned preamble is folded into its input
// (the runs path has no system-message slot — the session history carries
// the framing for later sends). Later sends carry the bare text; the
// [FINAL] close carries FinalInput (marker + transcript + SAY reminder).
func cumulativeRunInput(first bool, text string) string {
	if first {
		return cumulativePreamble + "\n\n" + text
	}
	return text
}

// deliverCumulativeRun is ONE cumulative run-creating delivery: StartRun on
// the configured session (ONE Hermes conversation for the whole utterance),
// then — WITHIN this same serial delivery — the run is polled to a terminal
// state (finalizeRunOutcome: per-call cap + total budget + stopCtx) before
// returning, so the gateway never sees concurrent runs. The run's terminal
// output is surfaced as ONE agent_reply (MarkOutput stamps the exchange's
// FIRST output; later runs publish without re-stamping). terminal marks the
// authoritative [FINAL] close: its record finishes with the polled outcome;
// piece deliveries leave the record open. evKind is the llm_send kind
// ("cumulative" per prefix, "final" for the close). filtered marks a
// FILTERED close (empty/fallback transcript): the terminal record finishes
// "filtered" whatever the outcome (terminalOutcome).
func (s *PieceStreamer) deliverCumulativeRun(ex *streamExchange, first bool, text, device string, rec *telemetry.Record, terminal bool, evKind string, filtered bool) {
	input := cumulativeRunInput(first, text)
	s.markFirstSend(rec, input)
	s.rec.Incr(rec, "sends")
	if terminal {
		s.recordFinalAttempt()
	} else {
		s.recordPieceAttempt()
	}
	s.publishLLMSend(device, ModeCumulative, evKind, input)
	res := s.startRun(input)
	if res.outcome == startConflict {
		s.replaceCumulative409(ex, input, device, rec, terminal, evKind, filtered)
		return
	}
	if res.outcome != startStarted {
		s.classifyCumulativeStartErr(ex, res, false, device, rec, terminal, filtered)
		return
	}
	s.beginCumulativeRun(ex, res.runID, device, rec, terminal, filtered)
}

// beginCumulativeRun takes an ACCEPTED cumulative run and polls it to a
// terminal state within this delivery. The TERMINAL ([FINAL] close) run
// lands on the ALREADY-CLOSED exchange (speech_detected nils s.ex before
// the job is processed): there is nothing to adopt and no orphan to stop —
// the run IS the authoritative final delivery, so it is polled directly
// (its terminal output is the reply) and the record finishes with its
// outcome (the steer 409 path's replRunID convention). A PIECE run is
// adopted under the mutex only while its exchange is still the open one; a
// piece run whose exchange was sealed mid-flight is an orphan and is
// stopped. After a DEFINITE terminal poll the piece run's flag is cleared;
// after a give-up poll (budget exhausted, shutdown) the flag
// SURVIVES — the run may still be active on the gateway, and a later 409's
// cleanup (or the shutdown sweep) needs the handle to stop it.
func (s *PieceStreamer) beginCumulativeRun(ex *streamExchange, id, device string, rec *telemetry.Record, terminal, filtered bool) {
	s.rec.Incr(rec, "runs")
	if terminal {
		outcome := s.finalizeAndReleaseRun(ex, id, device, rec)
		s.rec.Finish(rec, terminalOutcome(outcome, filtered))
		return
	}
	s.mu.Lock()
	adopt := s.ex == ex
	if adopt {
		ex.runID, ex.runActive = id, true
		ex.runOutputPublished = false // a NEW run's output has not surfaced
		ex.cumOpened = true
	}
	s.mu.Unlock()
	if !adopt {
		slog.Warn("llm stream: cumulative piece run started for a sealed exchange; stopping it", "device", device, "run", id)
		if err := s.up.Stop(s.stopCtx, id); err != nil {
			slog.Warn("llm stream: orphan cumulative run stop failed", "device", device, "run", id, "error", err)
		}
		return
	}
	// Piece deliveries leave the record open; the run's output already
	// surfaced inside the poll, and a DEFINITE terminal release clears the
	// exchange's handle inside the same call.
	s.finalizeAndReleaseRun(ex, id, device, rec)
}

// classifyCumulativeStartErr handles a FAILED cumulative run-creating POST
// by its typed classification. replaced marks the 409 single-replacement's
// own failure: a second rejection gets no further replacement ("single") —
// the gateway still holds the client's run slot, so the exchange is
// suppressed. A POSSIBLY-STARTED outcome suppresses like every other
// run-creating path (doc §6: never blind-retry). A CLEAR pre-connect
// failure leaves the exchange recoverable: the next send/close retries with
// the full prefix (the input never reached the gateway, so no double-started
// run is possible).
func (s *PieceStreamer) classifyCumulativeStartErr(ex *streamExchange, res startResult, replaced bool, device string, rec *telemetry.Record, terminal, filtered bool) {
	switch res.outcome {
	case startPossiblyStarted:
		if ex != nil {
			s.markStartUncertain(ex)
		}
		what := "cumulative start run outcome unknown"
		if replaced {
			what = "cumulative replacement after 409 outcome unknown"
		}
		slog.Warn("llm stream: "+what+"; treated as possibly started — no blind retry", "device", device, "error", res.err)
		if terminal {
			s.rec.Finish(rec, terminalOutcome(outcomeFailed, filtered))
		}
	default: // startNotStarted — the input never reached the gateway.
		what := "cumulative start run failed"
		if replaced {
			what = "replacement start run after 409 failed"
		}
		slog.Error("llm stream: "+what, "device", device, "error", res.err)
		if terminal {
			s.rec.Finish(rec, terminalOutcome(outcomeFailed, filtered))
		}
	}
}

// replaceCumulative409 implements the cumulative 409 convention. A 409 on a
// cumulative run-creating POST is a DEFINITE rejection — the gateway answered
// and created no run for it (hermes.ErrRunConflict) — because the client's
// single active run slot is held (doc §5); in practice that is the previous
// prefix's run whose poll gave up (its flag survives a give-up poll for
// exactly this). Convention, following the steer path: best-effort clean up
// the tracked run (GetRun; surface a terminal output; Stop a non-terminal
// one), then start EXACTLY ONE replacement carrying the SAME input. The
// replacement is trivially safe: cumulative re-sends the FULL prefix every
// time, so the replacement input IS the whole owed text — no
// sentPrefixLen-style owed-word accounting is needed (the steer path's
// pending_steer replay exists because a steer carries only a delta; a
// cumulative send carries everything). A replacement rejected again gets no
// further replacement: the exchange is suppressed (a terminal send finishes
// the record "failed").
func (s *PieceStreamer) replaceCumulative409(ex *streamExchange, input, device string, rec *telemetry.Record, terminal bool, evKind string, filtered bool) {
	slog.Warn("llm stream: cumulative run-creating POST rejected with 409; single replacement with the full prefix",
		"device", device)

	// Clean up the conflicting run the exchange still tracks (a give-up poll
	// kept the flag). GetRun decides: a terminal output is surfaced, a
	// non-terminal run gets the best-effort Stop so the replacement can
	// start. A run with no tracking handle cannot be cleaned up here — the
	// replacement is still started once (doc §6 allows exactly one).
	s.mu.Lock()
	conflict := ""
	if ex != nil && ex.runActive {
		conflict = ex.runID
	}
	s.mu.Unlock()
	if conflict != "" {
		st, err := s.up.GetRun(s.stopCtx, conflict)
		if err != nil {
			slog.Warn("llm stream: cumulative 409; conflicting run status unknown", "device", device, "run", conflict, "error", err)
		} else {
			switch st.Status {
			case "completed":
				// A speculative delivery may ALREADY have surfaced this
				// run's output — never speak the same reply twice.
				if st.Output != "" && !s.runOutputPublished(ex, conflict) {
					s.publishAgentReply(device, st.Output)
					s.rec.MarkOutput(rec, time.Now())
				}
			case "failed":
				slog.Error("llm stream: cumulative conflicting run failed", "device", device, "run", conflict, "error", st.Error)
			case "cancelled", "interrupted":
				// Already terminal — nothing to surface or stop.
			default:
				if err := s.up.Stop(s.stopCtx, conflict); err != nil {
					slog.Warn("llm stream: stop after cumulative 409 failed", "device", device, "run", conflict, "error", err)
				}
			}
		}
		s.clearRun(ex, conflict)
	}

	// EXACTLY ONE replacement, carrying the SAME full-prefix input: the
	// counters and llm_send mirror the delivery it replaces (keyed like it,
	// like the steer 409 path).
	s.markFirstSend(rec, input)
	s.rec.Incr(rec, "sends")
	if terminal {
		s.recordFinalAttempt()
	} else {
		s.recordPieceAttempt()
	}
	s.publishLLMSend(device, ModeCumulative, evKind, input)
	res := s.startRun(input)
	if res.outcome == startConflict {
		// The replacement was rejected too — "single" means exactly one:
		// the gateway still holds the run slot, so no further
		// run-creating POST follows for this exchange.
		if ex != nil {
			s.markStartUncertain(ex)
		}
		slog.Warn("llm stream: cumulative replacement after 409 rejected again; exchange suppressed (no blind retry)", "device", device)
		if terminal {
			s.rec.Finish(rec, terminalOutcome(outcomeFailed, filtered))
		}
		return
	}
	if res.outcome != startStarted {
		s.classifyCumulativeStartErr(ex, res, true, device, rec, terminal, filtered)
		return
	}
	s.beginCumulativeRun(ex, res.runID, device, rec, terminal, filtered)
}

// deliverBatchFinal delivers the ONE batch-mode request: the authoritative
// transcript folded into the batchPreamble framing (no system-message slot;
// the preamble IS the framing) as a RUN on the configured Hermes session,
// polled to a terminal state within the bounded finalize budget, its output
// published as the agent reply. ACCOUNTING: the wire input and the llm_send
// "final" event carry the FOLDED input; the telemetry (markFirstSend chars)
// stays on the RAW transcript. Error conventions follow the cumulative
// path: a 409 is a DEFINITE rejection — batch exchanges never track a run
// (pieces send nothing), so there is no tracked conflict to clean up and
// exactly ONE replacement starts with the SAME folded input; a replacement
// rejected again (or an ambiguous start) suppresses the exchange ("failed",
// no blind retry — doc §6).
func (s *PieceStreamer) deliverBatchFinal(job finalJob, rec *telemetry.Record) {
	closeText := job.transcript
	if s.isFreshClose(job) {
		// An unmatched close is an EARLIER, interrupted utterance.
		closeText = EarlierInput(job.transcript)
	}
	input := batchPreamble + "\n\n" + closeText
	s.markFirstSend(rec, job.transcript)
	s.rec.Incr(rec, "sends")
	s.recordFinalAttempt()
	s.publishLLMSend(job.deviceID, ModeBatch, llmSendKindFinal, input)
	res := s.startRun(input)
	if res.outcome == startConflict {
		slog.Warn("llm stream: batch run-creating POST rejected with 409; single replacement with the full transcript",
			"device", job.deviceID)
		repl := s.startRun(input)
		if repl.outcome != startStarted {
			if job.ex != nil {
				s.markStartUncertain(job.ex)
			}
			slog.Warn("llm stream: batch replacement after 409 rejected again; exchange suppressed (no blind retry)",
				"device", job.deviceID, "error", repl.err)
			s.rec.Finish(rec, "failed")
			return
		}
		res = repl
	} else if res.outcome == startPossiblyStarted {
		if job.ex != nil {
			s.markStartUncertain(job.ex)
		}
		slog.Warn("llm stream: batch start run outcome unknown; treated as possibly started — no blind retry",
			"device", job.deviceID, "error", res.err)
		s.rec.Finish(rec, "failed")
		return
	} else if res.outcome != startStarted {
		slog.Error("llm stream: batch start run failed", "device", job.deviceID, "error", res.err)
		s.rec.Finish(rec, "failed")
		return
	}
	s.rec.Incr(rec, "runs")
	// Batch exchanges never track a run — the release is a no-op; the
	// wrapper keeps the finalize discipline in one place.
	outcome := s.finalizeAndReleaseRun(nil, res.runID, job.deviceID, rec)
	s.rec.Finish(rec, outcome.recordOutcome())
}

// sendFinal delivers one closed exchange's authoritative close under the
// active mode. Never merged, never retried.
func (s *PieceStreamer) sendFinal(job finalJob) {
	if s.up == nil {
		return
	}
	var rec *telemetry.Record
	if job.ex != nil {
		s.mu.Lock()
		rec = job.ex.rec
		s.mu.Unlock()
	}
	// ORDERING: a NEWER non-holder close for the device supersedes any
	// older parked close — the parked one must never be delivered AFTER
	// this one (the reviewer's repro: a stale kitchen command running
	// behind a newer utterance). The slot HOLDER's own close (live run)
	// keeps the queue: its definite release drains the parked closes
	// right behind it (the accepted normal case). Filtered markers
	// never supersede a real parked command.
	if !job.filtered && !s.jobTracksRun(job) {
		s.supersedeParkedFinals(job.deviceID)
	}
	if job.spec != nil && !job.filtered && s.consultSpeculative(&job) {
		// The speculative delivery already carried this exact transcript and
		// surfaced the reply: the close delivers NOTHING more (R2 skip).
		s.rec.MarkFinalized(rec, time.Now())
		s.rec.Finish(rec, "completed")
		return
	}
	s.rec.MarkFinalized(rec, time.Now())
	switch s.Mode() {
	case ModeBatch:
		if job.filtered {
			// A FILTERED job switched to batch between queueing and
			// processing: batch delivers NO placeholder — deliverBatchFinal
			// is the one content path that ignores job.filtered, so without
			// this guard the bare marker would ride as REAL content (and a
			// cumulative→batch switch would expose the same hazard). Take
			// the silent close (the discipline onEvent's batch path
			// applies).
			s.closeFiltered(job.ex)
			return
		}
		s.deliverBatchFinal(job, rec)
	case ModeCumulative:
		s.deliverCumulativeFinal(job, rec)
	case ModeSteer:
		s.deliverSteerFinal(job, rec)
	}
}

// isFreshClose reports whether job's exchange was born from a MISMATCHED
// close: its transcript is an EARLIER, interrupted utterance and rides the
// [EARLIER] marker whether delivered immediately or after parking — pieces
// of the newer utterance may already have reached the LLM, so "earlier" is
// true in every case. A MATCHED close is unchanged (byte-for-byte): no
// marker on any matched close.
func (s *PieceStreamer) isFreshClose(job finalJob) bool {
	if job.ex == nil {
		return false
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return job.ex.freshClose
}

// jobTracksRun reports whether the closing exchange holds the gateway's
// run slot (a live tracked run): its own close must NOT supersede the
// parked queue — the definite release drains the parked closes behind it.
func (s *PieceStreamer) jobTracksRun(job finalJob) bool {
	if job.ex == nil {
		return false
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return job.ex.runActive
}

// supersedeParkedFinals drops every parked close from deviceID and
// finishes their records "superseded": the queue is FIFO by arrival, so
// all of them are older than the arriving close — delivering one behind
// it would speak a stale command after a newer utterance already had its
// turn. Closes from OTHER devices are untouched.
func (s *PieceStreamer) supersedeParkedFinals(deviceID string) {
	s.mu.Lock()
	if len(s.parkedFinals) == 0 {
		s.mu.Unlock()
		return
	}
	kept := make([]parkedFinal, 0, len(s.parkedFinals))
	dropped := make([]*telemetry.Record, 0, 1)
	for _, p := range s.parkedFinals {
		if p.job.deviceID == deviceID {
			dropped = append(dropped, p.rec)
		} else {
			kept = append(kept, p)
		}
	}
	s.parkedFinals = kept
	s.mu.Unlock()
	for _, rec := range dropped {
		s.rec.Finish(rec, "superseded")
	}
}

// deliverSteerFinal closes a steer exchange (doc §5 state machine). EVERY
// branch delivers the authoritative close as a message carrying the literal
// "[FINAL] " marker: the session-opening preambles reserve SPOKEN replies
// for the [FINAL] message, so a close without the marker leaves the agent
// holding its spoken reply forever (the 2026-12-15 cumulative failure mode
// — see the onEvent filter's comment — fixed for steer here). A LIVE run
// (clean or owing text — a rollback truncated its committed text, or
// counted words are undelivered) takes a [FINAL]-marked STEER of the FULL
// transcript, then the run is polled to a terminal state and its output
// surfaced; a steer that 409s (the run terminated mid-close) takes the
// single-replacement convention — handleSteer409 surfaces the dead run's
// payload and starts ONE replacement carrying the close text itself
// (the server's pending_steer replay is piece-level only) through the
// race. With no run active the framed
// close ([FINAL] transcript folded into the steer preamble — a session may
// never have been opened in this exchange) starts a fresh run so no
// utterance is lost, polled the same way (a FILTERED close's marker job
// lands here too — see below).
// FRESHNESS (field 2026-12-16 14:53, steer mode): the reply the close
// surfaces must be generated FROM the close, never from the pre-close
// run. Two stale shapes are covered: (1) the tracked run is ALREADY
// terminal at close time — a bounded GetRun detects it and the close rides
// startFinalRun instead of steering into a dead run (the accepted steer
// would only ever be polled back into the run's old terminal output, the
// field failure); (2) the steer was ACCEPTED but landed as the run
// finished — the gateway preserved it (pending_steer) and the terminal
// output predates the close: the finalize poll's staleGuard refuses to
// publish that output and the close rides ONE fresh run (not a blind
// retry — no run-creating POST for the close has been made yet, and
// startFinalRun keeps the ambiguous-start suppression).
// FILTERED closes (job.filtered — empty/fallback transcript) reach here
// too (the 2026-12-16 parity fix, after cumulative's marker rescue): every
// branch above carries the bare FinalInput marker through the SAME
// machinery, and each Finish wraps its outcome through terminalOutcome so
// the record lands "filtered" whatever the marker's outcome — the session
// promised a [FINAL] signal and a discarded transcript still owes it. The
// placeholder never rides a content path: batch keeps the silent close
// (sendFinal's guard) and spec consultation stays off filtered jobs.
func (s *PieceStreamer) deliverSteerFinal(job finalJob, rec *telemetry.Record) {
	runID := ""
	runActive := false
	if job.ex != nil {
		s.mu.Lock()
		runID, runActive = job.ex.runID, job.ex.runActive
		s.mu.Unlock()
	}
	// CORRECTION framing: a speculative delivery already reached the agent
	// (differing text, or a cancelled run) — the close's [FINAL] text
	// supersedes it and carries the [correction] marker in every branch
	// (steer into the live run, and the fresh-run fallback).
	closeText := FinalInput(job.transcript)
	if job.correction {
		closeText = correctionPrefix + closeText
	}
	switch {
	case runActive:
		// FRESHNESS: runActive survives a self-terminated run (nothing
		// clears it when the gateway finishes a run on its own), so the
		// tracked run may already be TERMINAL at close time. Steer
		// accepted into a terminal run is polled back into its OLD output
		// (the field failure: the stale mid-utterance meta reply surfaced
		// as the close's reply) — detect it with one bounded GetRun and
		// ride the fresh-run path instead. Unknown (poll error) → steer
		// as before: the 409/error paths recover the close either way.
		if s.runTerminalAtClose(runID) {
			s.startFinalRun(job, rec)
			return
		}
		// The run is live: steer the [FINAL]-marked FULL authoritative
		// transcript into it (the marker the preamble reserves spoken
		// replies for) — covering BOTH the clean run (the deltas carried
		// the utterance, but the [FINAL] signal itself has not arrived)
		// and one that still OWES text (a rollback or a failed delivery:
		// the full transcript rides the close so nothing counted is
		// dropped). words=0: sentPrefixLen already accounts every counted
		// word. Then the run is polled and its terminal output surfaced
		// (otherwise FirstOutputMS/TotalLatencyMS stay -1 and the final
		// reply is never published). A 409 finishes the record itself
		// (handleSteer409); a steer ERROR on a terminal close must never
		// drop the authoritative text (the 2026-12-16 failure): the
		// exchange is already closed, so ONE fresh run carries it.
		switch s.doSteer(job.ex, job, runID, closeText, 0, job.deviceID, rec, true, llmSendKindFinal) {
		case steerAccepted:
			// FRESHNESS: the accepted steer may have landed as the run
			// finished — the gateway preserved it (pending_steer) and the
			// terminal output predates the close. The guard refuses to
			// surface that stale output; ONE fresh run carries the close
			// (the close's run-creating POST has not been made, so this
			// is not a blind retry — startFinalRun still suppresses an
			// ambiguous start).
			// A stale outcome is DEFINITE: the tracked terminal run is
			// released too, so a later 409's cleanup cannot probe and
			// re-publish the stale output the guard just refused.
			outcome := s.finalizeAndReleaseRun(job.ex, runID, job.deviceID, rec, closeSteerPreserved)
			if outcome == outcomeStale {
				s.startFinalRun(job, rec)
				return
			}
			// A filtered marker's outcome never lands: the close's cause
			// (a discarded transcript) is the record's outcome.
			s.rec.Finish(rec, terminalOutcome(outcome, job.filtered))
		case steerFailed:
			s.startFinalRun(job, rec)
		case steerHandled:
			// handleSteer409 finished the terminal record itself.
		}
	default:
		s.startFinalRun(job, rec)
	}
}

// closeSteerPreserved reports that a run's terminal state shows the
// close steer was PRESERVED, not incorporated (doc §4.2: a steer that
// landed right as the run finished is replayed into the next run) — the
// output therefore predates the close and must not be surfaced as the
// close's reply.
func closeSteerPreserved(st hermes.RunStatus) bool { return st.PendingSteer != "" }

// runTerminalAtClose reports whether the exchange's tracked run has
// ALREADY reached a terminal state (anything the gateway counts as over:
// completed/failed/cancelled/interrupted). One bounded GetRun (the
// per-call cap) — a poll error or a malformed status is NOT terminal
// (steer as before; the 409/error paths recover the close).
func (s *PieceStreamer) runTerminalAtClose(runID string) bool {
	callCtx, cancel := context.WithTimeout(s.stopCtx, streamFinalPollCallCap)
	defer cancel()
	st, err := s.up.GetRun(callCtx, runID)
	if err != nil {
		return false
	}
	switch st.Status {
	case "", "queued", "running":
		return false
	default:
		return true
	}
}

// startFinalRun delivers a steer close as ONE FRESH run on the configured
// session: the no-run branch of the finalize close AND the fresh-run
// fallback for a terminal close whose steer failed or 409'd with an unknown
// run status (the authoritative text has not been delivered anywhere — a
// dropped close leaves the agent holding its spoken reply, the 2026-12-16
// failure). The ambiguous-start suppression applies exactly as on the
// no-run branch: a run for this transcript may already exist on the gateway
// (doc §6: no blind retry), so the record fails honestly instead.
func (s *PieceStreamer) startFinalRun(job finalJob, rec *telemetry.Record) {
	if job.ex != nil {
		s.mu.Lock()
		uncertain := job.ex.startUncertain
		s.mu.Unlock()
		if uncertain {
			// The piece path flagged an ambiguous StartRun: a run for
			// this same transcript may already exist on the gateway.
			// Starting it again is a blind retry (doc §6) — suppress;
			// the record fails honestly.
			slog.Warn("llm stream: finalize suppressed — a run for this utterance may already be active (no blind retry)",
				"device", job.deviceID)
			s.rec.Finish(rec, terminalOutcome(outcomeFailed, job.filtered))
			return
		}
	}
	// ACCOUNTING: markFirstSend/telemetry stay on the RAW transcript;
	// only the WIRE input (and the llm_send "final" event, which
	// mirrors the exact upstream input like cumulative does) folds in
	// the session-opening framing over the [FINAL] marker.
	s.markFirstSend(rec, job.transcript)
	s.rec.Incr(rec, "sends")
	s.recordFinalAttempt()
	closeText := FinalInput(job.transcript)
	if s.isFreshClose(job) {
		// An unmatched close is an EARLIER, interrupted utterance.
		closeText = EarlierInput(job.transcript)
	}
	input := steerStartPreamble + "\n\n" + closeText
	if job.correction {
		input = steerStartPreamble + "\n\n" + correctionPrefix + closeText
	}
	s.publishLLMSend(job.deviceID, ModeSteer, llmSendKindFinal, input)
	res := s.startRun(input)
	if res.outcome == startConflict {
		// The fresh run-creating POST was DEFINITIVELY rejected — the
		// client's single run slot is held. WHOSE exchange matters:
		s.mu.Lock()
		tracked := job.ex != nil && job.ex.runActive
		fresh := job.ex != nil && job.ex.freshClose
		s.mu.Unlock()
		if fresh && !tracked {
			// An unmatched close's exchange tracks no run — the slot is
			// held by ANOTHER utterance's run. Failing the record here
			// would drop the authoritative text, and cleaning up the
			// holder would kill that utterance's delivery: park it until
			// the slot frees.
			s.parkFinalJob(job, rec)
			return
		}
		// The exchange's OWN tracked run survived a give-up poll (or the
		// open exchange's own close met a held slot): the cumulative
		// convention applies (see replaceFinalRun409); a bare
		// Finish("failed") here would DROP the authoritative text.
		s.replaceFinalRun409(job, rec, input)
		return
	}
	if res.outcome == startPossiblyStarted {
		if job.ex != nil {
			s.markStartUncertain(job.ex)
		}
		slog.Warn("llm stream: final start run outcome unknown; treated as possibly started — no blind retry",
			"device", job.deviceID, "error", res.err)
		s.rec.Finish(rec, terminalOutcome(outcomeFailed, job.filtered))
		return
	}
	if res.outcome != startStarted {
		slog.Error("llm stream: final start run failed", "device", job.deviceID, "error", res.err)
		s.rec.Finish(rec, terminalOutcome(outcomeFailed, job.filtered))
		return
	}
	s.rec.Incr(rec, "runs")
	// The just-started run's terminal output is the agent reply: poll
	// it within the same bounded poll and finish with its outcome —
	// claiming "completed" blind would leave FirstOutputMS/
	// TotalLatencyMS at -1 and never publish the reply.
	outcome := s.finalizeAndReleaseRun(job.ex, res.runID, job.deviceID, rec)
	s.rec.Finish(rec, terminalOutcome(outcome, job.filtered))
}

// replaceFinalRun409 implements R3 (G5): the steer close's FRESH run-creating
// POST was rejected with 409 — a DEFINITE rejection because the client's
// single run slot is held (doc §5; in practice the exchange's tracked run
// survived a give-up poll). The cumulative convention applies: best-effort
// clean up the tracked conflict (GetRun; surface a terminal output; Stop a
// non-terminal one), then start EXACTLY ONE replacement carrying the SAME
// [FINAL]-framed input. A replacement rejected again — or any ambiguous
// failure — suppresses: the record fails honestly, never a blind retry
// (doc §6).
func (s *PieceStreamer) replaceFinalRun409(job finalJob, rec *telemetry.Record, input string) {
	slog.Warn("llm stream: steer close rejected with 409; single replacement with the full [FINAL] text",
		"device", job.deviceID)
	s.mu.Lock()
	conflict := ""
	if job.ex != nil && job.ex.runActive {
		conflict = job.ex.runID
	}
	s.mu.Unlock()
	if conflict != "" {
		st, err := s.up.GetRun(s.stopCtx, conflict)
		if err != nil {
			slog.Warn("llm stream: steer close 409; conflicting run status unknown", "device", job.deviceID, "run", conflict, "error", err)
		} else {
			switch st.Status {
			case "completed":
				// A speculative delivery may ALREADY have surfaced this
				// run's output — never speak the same reply twice.
				if st.Output != "" && !s.runOutputPublished(job.ex, conflict) {
					s.publishAgentReply(job.deviceID, st.Output)
					s.rec.MarkOutput(rec, time.Now())
				}
			case "failed":
				slog.Error("llm stream: steer close conflicting run failed", "device", job.deviceID, "run", conflict, "error", st.Error)
			case "cancelled", "interrupted":
				// Already terminal — nothing to surface or stop.
			default:
				if err := s.up.Stop(s.stopCtx, conflict); err != nil {
					slog.Warn("llm stream: stop after steer close 409 failed", "device", job.deviceID, "run", conflict, "error", err)
				}
			}
		}
		s.clearRun(job.ex, conflict)
	}
	// Counters and llm_send mirror the delivery the replacement re-creates
	// (the cumulative 409 path's convention).
	s.markFirstSend(rec, job.transcript)
	s.rec.Incr(rec, "sends")
	s.recordFinalAttempt()
	s.publishLLMSend(job.deviceID, ModeSteer, llmSendKindFinal, input)
	res := s.startRun(input)
	if res.outcome != startStarted {
		if job.ex != nil {
			s.markStartUncertain(job.ex)
		}
		slog.Warn("llm stream: steer close replacement after 409 rejected or ambiguous; exchange suppressed (no blind retry)",
			"device", job.deviceID, "error", res.err)
		s.rec.Finish(rec, terminalOutcome(outcomeFailed, job.filtered))
		return
	}
	s.rec.Incr(rec, "runs")
	// The replacement run is the exchange's authoritative final delivery;
	// the wrapper's release is an identity-guarded no-op here (never
	// adopted), keeping the finalize discipline in one place.
	outcome := s.finalizeAndReleaseRun(job.ex, res.runID, job.deviceID, rec)
	s.rec.Finish(rec, terminalOutcome(outcome, job.filtered))
}

// parkFinalJob queues one close whose fresh run-creating POST was
// DEFINITIVELY rejected (409): the gateway's single run slot is held by
// another utterance's run and the closing exchange tracks none of it.
// The text is neither failed for the conflict nor merged into the holder
// — it waits for the worker's drain (run(): after every final/stop job
// and on the idle parked-wake) to deliver it once the slot frees, and
// expires undelivered once it outlives parkedMaxAge. Only the FIRST park
// warns; a re-park preserves the original age silently.
func (s *PieceStreamer) parkFinalJob(job finalJob, rec *telemetry.Record) {
	s.mu.Lock()
	first := job.parkedAt.IsZero()
	if first {
		job.parkedAt = time.Now()
		s.justParkedFinal = true
	} else {
		// A drain re-park: the ORIGINAL park time rides along (the max
		// age is measured from the first park), and the caller must stop
		// the drain loop instead of hot-looping a held slot.
		s.reparkedFinal = true
	}
	s.parkedFinals = append(s.parkedFinals, parkedFinal{job: job, rec: rec})
	s.mu.Unlock()
	if first {
		slog.Warn("llm stream: close rejected with 409; parked until the run slot frees",
			"device", job.deviceID)
	}
}

// drainParkedFinals delivers the queued closes once the gateway's single
// run slot may have freed. The worker calls it after EVERY final and stop
// job (whatever the job's outcome — a give-up poll releases no run, yet
// the slot may have freed gateway-side) and on the idle parked-wake, so a
// parked close never waits for an unrelated later utterance. Each job
// re-enters startFinalRun with its parked state: the input, counters and
// llm_send event are recomputed exactly as a fresh close's would be. A
// close older than parkedMaxAge EXPIRES UNDELIVERED (record "failed",
// one WARN) — a stale command must never ride after a newer utterance.
// A definite 409 AGAIN re-parks the job with its ORIGINAL park time and
// STOPS this drain (reparkedFinal): the job waits for the next release or
// wake instead of hot-looping a held slot. An ambiguous start fails the
// record honestly (no blind retry, doc §6). The drainingFinals flag
// serializes the drain against itself: a wake firing mid-drain is picked
// up by the running loop instead of a nested one.
func (s *PieceStreamer) drainParkedFinals() {
	if s.up == nil {
		return
	}
	for {
		s.mu.Lock()
		if s.drainingFinals || len(s.parkedFinals) == 0 {
			s.mu.Unlock()
			return
		}
		s.drainingFinals = true
		p := s.parkedFinals[0]
		s.parkedFinals = s.parkedFinals[1:]
		age := time.Since(p.job.parkedAt)
		s.mu.Unlock()
		if age > s.parkedMaxAge {
			slog.Warn("llm stream: parked close expired undelivered",
				"device", p.job.deviceID, "age_seconds", int(age.Seconds()))
			s.rec.Finish(p.rec, "failed")
			continue
		}
		s.mu.Lock()
		s.reparkedFinal = false
		s.mu.Unlock()
		s.startFinalRun(p.job, p.rec)
		s.mu.Lock()
		re := s.reparkedFinal
		s.reparkedFinal = false
		s.drainingFinals = false
		s.mu.Unlock()
		if re {
			// The slot was re-held: the job waits for the next release
			// or the parked-wake retry (drainParkedFinals' contract).
			return
		}
	}
}

// runOutcome is the TYPED result of polling a run to its terminal state.
// The definite values mean the gateway resolved the run's fate; the two
// give-up values mean the poll stopped while the run may still be active,
// so callers keep any tracking handle for cleanup:
//   - outcomeCompletedUnsurfaced: the poll was cancelled by shutdown or the
//     budget expired with the run's last status non-terminal — the delivery
//     is complete by convention and the record finishes "completed", even
//     though no reply surfaced and the run may continue on the gateway.
//   - outcomeUnknown: the poll gave up with GetRun errors still unresolved
//     — the run's fate AND the reply are unknown; the record fails
//     honestly rather than silently claiming "completed".
type runOutcome int

const (
	outcomeCompleted           runOutcome = iota // the run completed; its output was published
	outcomeFailed                                // the run failed on the gateway
	outcomeAbandoned                             // the run was cancelled or interrupted
	outcomeStale                                 // the terminal output predates the close (staleGuard); nothing published
	outcomeCompletedUnsurfaced                   // give-up by convention: delivery complete, reply not surfaced, run may continue
	outcomeUnknown                               // give-up with the polls erroring: the run's fate is unresolved
)

// definite reports whether the gateway resolved the run's terminal state
// (every value except the two give-up paths).
func (o runOutcome) definite() bool {
	return o != outcomeCompletedUnsurfaced && o != outcomeUnknown
}

// recordOutcome is the telemetry string for this outcome.
func (o runOutcome) recordOutcome() string {
	switch o {
	case outcomeCompleted, outcomeCompletedUnsurfaced:
		return "completed"
	case outcomeAbandoned:
		return "abandoned"
	default: // outcomeFailed, outcomeStale (never finished), outcomeUnknown
		return "failed"
	}
}

// finalizeRunOutcome polls the exchange's active run to a terminal state —
// the budget is TRULY enforced: streamFinalPollTimeout bounds the whole
// loop, AND every GetRun rides its own context.WithTimeout(stopCtx,
// min(remaining budget, streamFinalPollCallCap)) so one hung call can
// never hold the serial worker for the hermes client's full per-request
// timeout (>= 300 s); stopCtx cancels every call and the inter-poll wait.
// A terminal "completed" output is published as ONE agent_reply
// (MarkOutput stamps FirstOutputMS/TotalLatencyMS). A TRANSIENT poll error
// (connection reset, per-call cap) does NOT abandon the reply: the poll
// RETRIES within the budget — with a capped exponential back-off so a
// struggling gateway is not hammered at a fixed interval — so one bad
// round-trip no longer drops a finished run's output. An UNRECOVERABLE
// gateway answer (4xx) ends the poll AT ONCE (outcomeUnknown): retrying
// cannot recover it, and the serial worker must be released for the next
// utterance. A give-up is logged ONCE with the final error count —
// individual retries are not logged. A give-up path (budget exhausted,
// shutdown cancel) returns a not-definite outcome
// (outcomeCompletedUnsurfaced or outcomeUnknown) — the run may still be
// active, so callers keep any run-tracking handle for cleanup. staleGuard (optional, the
// FRESHNESS guard) inspects a terminal status BEFORE it is published: a hit
// returns outcomeStale (publishes nothing) so the caller can ride a fresh
// run with the authoritative text instead of surfacing an output that
// predates the close.
func (s *PieceStreamer) finalizeRunOutcome(runID, device string, rec *telemetry.Record, staleGuard ...func(hermes.RunStatus) bool) runOutcome {
	deadline := time.Now().Add(streamFinalPollTimeout)
	// pollErrs counts GetRun errors since the last successful poll: it
	// makes the retry count visible and the give-up path's log honest.
	pollErrs := 0
	// backoff grows with consecutive TRANSIENT errors, capped at 16× the
	// poll interval, and resets after every successful poll.
	maxBackoff := 16 * streamFinalPollInterval
	backoff := streamFinalPollInterval
	for {
		remaining := time.Until(deadline)
		if remaining <= 0 {
			break
		}
		callCtx, cancel := context.WithTimeout(s.stopCtx, min(remaining, streamFinalPollCallCap))
		st, err := s.up.GetRun(callCtx, runID)
		cancel()
		if err != nil {
			if s.stopCtx.Err() != nil {
				// The shutdown cancelled the call: the delivery is complete
				// by convention — the give-up reports
				// outcomeCompletedUnsurfaced (the record finishes
				// "completed"; the run may still be active on the gateway).
				slog.Warn("llm stream: finalize run poll cancelled by shutdown", "run", runID)
				return outcomeCompletedUnsurfaced
			}
			pollErrs++
			var statusErr *hermes.StatusError
			if errors.As(err, &statusErr) && statusErr.Unrecoverable() {
				// The gateway itself refused the run (4xx: an id it no
				// longer knows, a rejected credential): give up at once and
				// log the single give-up line with the error count.
				slog.Warn("llm stream: finalize run poll: gateway refused the run; giving up",
					"device", device, "run", runID, "error", err, "errors", pollErrs)
				return outcomeUnknown
			}
			if pollErrs >= streamFinalMaxPollErrs {
				// CONSECUTIVE transient errors: give up honestly — the
				// worker is released for the next utterance instead of
				// being held for the rest of the budget by a persistent
				// outage.
				slog.Warn("llm stream: finalize run poll: gave up after consecutive transient errors",
					"device", device, "run", runID, "errors", pollErrs, "error", err)
				return outcomeUnknown
			}
			backoff = min(backoff*2, maxBackoff)
		} else {
			pollErrs = 0
			backoff = streamFinalPollInterval
			switch st.Status {
			case "completed":
				if len(staleGuard) > 0 && staleGuard[0] != nil && staleGuard[0](st) {
					// FRESHNESS: the terminal output predates the close (the
					// close steer was preserved, not incorporated) — do NOT
					// surface it as the close's reply; let the caller ride a
					// fresh run carrying the authoritative text.
					slog.Warn("llm stream: finalize poll: terminal output predates the close (steer preserved as pending); not surfaced",
						"device", device, "run", runID)
					return outcomeStale
				}
				if st.Output != "" {
					s.publishAgentReply(device, st.Output)
					s.rec.MarkOutput(rec, time.Now())
				} else {
					// A terminal run with NO output published nothing and is
					// undiagnosable — log it.
					slog.Warn("llm stream: run completed with empty output; no reply published",
						"device", device, "run", runID)
				}
				return outcomeCompleted
			case "failed":
				slog.Error("llm stream: run failed at finalize", "device", device, "run", runID, "error", st.Error)
				return outcomeFailed
			case "cancelled", "interrupted":
				return outcomeAbandoned
			}
			// Non-terminal (queued/running): fall through to the wait.
		}
		// A transient error or a non-terminal status: poll again within the
		// budget — one bad round-trip must not abandon the reply.
		next := time.Now().Add(backoff)
		if !next.Before(deadline) {
			break
		}
		select {
		case <-time.After(time.Until(next)):
		case <-s.stopCtx.Done():
			slog.Warn("llm stream: finalize run poll cancelled by shutdown", "run", runID)
			return outcomeCompletedUnsurfaced
		}
	}
	if pollErrs > 0 {
		// The budget expired with the polls STILL erroring: the run's fate
		// — and its output — are unknown. Record the failure honestly
		// rather than claiming completion for a reply that may never have
		// surfaced.
		slog.Warn("llm stream: finalize run poll budget exhausted after repeated errors; run fate unknown",
			"device", device, "run", runID, "errors", pollErrs)
		return outcomeUnknown
	}
	slog.Warn("llm stream: finalize run poll budget exhausted; output not surfaced",
		"device", device, "run", runID)
	return outcomeCompletedUnsurfaced
}

// finalizeAndReleaseRun is the ONE function that publishes a run's terminal
// output AND releases it from the exchange: the finalize poll (which
// publishes the terminal output as ONE agent_reply), followed — when the
// gateway resolved the run (outcome.definite()) — by dropping the
// exchange's run-tracking flag. Coupling the two in one call makes the
// publish-without-release bug class impossible to write: no caller can
// surface a run's output and leave the exchange tracking it, so a later
// 409's cleanup cannot probe-and-re-publish the same reply. clearRun is
// identity-guarded (a no-op unless the exchange still tracks THIS run) and
// nil-ex-safe, so every finalize site routes through this wrapper — sites
// whose run was never adopted onto the exchange (batch, terminal-only
// paths) simply get the release as a no-op. Give-up outcomes do NOT
// release: the run may still be active on the gateway, and a later 409's
// cleanup or the shutdown sweep needs the handle to stop it. Closes
// parked behind the single run slot are drained by the worker after the
// enclosing final job returns (run()) — never from inside this poll.
func (s *PieceStreamer) finalizeAndReleaseRun(ex *streamExchange, runID, device string, rec *telemetry.Record, staleGuard ...func(hermes.RunStatus) bool) runOutcome {
	outcome := s.finalizeRunOutcome(runID, device, rec, staleGuard...)
	if outcome.definite() {
		s.clearRun(ex, runID)
	}
	// Parked closes are NOT drained here: the worker drains after the
	// enclosing final job returns (run()). A drain nested inside the
	// finalize poll would delay rec.Finish behind the delivery attempt
	// and would never fire for give-up outcomes.
	return outcome
}

// steerKind classifies one decided steer-mode piece delivery.
type steerKind int

const (
	steerSendNone  steerKind = iota // nothing to deliver
	steerSendStart                  // start a run with the undelivered words
	steerSendSteer                  // steer the live run (delta or correction)
)

// deliverSteerPiece delivers one throttled release: the FIRST release starts
// a run with the undelivered committed words (all of them for a fresh
// exchange); later releases steer the DELTA (words committed since the last
// sent prefix — never a full repeat, doc §5); a pending rollback correction
// steers the FULL corrected committed text once (doc rule #4).
func (s *PieceStreamer) deliverSteerPiece(ex *streamExchange) {
	var d struct {
		kind     steerKind
		evKind   string // llm_send Metadata["kind"] for this delivery
		text     string
		words    int // committed words the delivery covers (sentPrefixLen advances on success)
		runID    string
		device   string
		rec      *telemetry.Record
		suppress bool // an ambiguous start blocks the release (counted + throttled Warn)
	}
	s.mu.Lock()
	// A rollback may have shrunk committed below sentPrefixLen — clamp so the
	// delta slice can never run out of words.
	if ex.sentPrefixLen > len(ex.committed) {
		ex.sentPrefixLen = len(ex.committed)
	}
	undelivered := len(ex.committed) - ex.sentPrefixLen
	d.device, d.rec, d.runID = ex.deviceID, ex.rec, ex.runID
	switch {
	case ex.runActive && ex.correctionPending:
		// Rollback correction: steer the FULL corrected committed text. The
		// flag is consumed here; if the steer fails, the finalize close
		// still delivers the authoritative [FINAL]-marked text
		// unconditionally.
		ex.correctionPending = false
		d.kind, d.words = steerSendSteer, len(ex.committed)
		d.evKind = llmSendKindCorrection
		d.text = correctionPrefix + strings.Join(ex.committed, " ")
		// The correction re-delivers the ENTIRE corrected committed text, so
		// the sent-prefix base resets to 0: doSteer's success path then
		// advances sentPrefixLen EXACTLY ONCE (by d.words = len(committed)),
		// like the delta and start cases. Pre-advancing it here as well
		// would leave it at ~2x the true prefix, and the next delta would
		// under-report the undelivered words — locked words would never
		// reach the run mid-exchange.
		ex.sentPrefixLen = 0
	case ex.runActive && undelivered > 0:
		d.kind, d.words = steerSendSteer, undelivered
		d.evKind = llmSendKindSteer
		d.text = strings.Join(ex.committed[ex.sentPrefixLen:], " ")
	case undelivered > 0 && !ex.startUncertain:
		// First release (or the run died): start a run with the undelivered
		// committed words — for a fresh exchange that is ALL of them. An
		// ambiguous earlier failure suppresses this: a run for the same task
		// may already exist on the gateway (doc §6: no blind retry).
		d.kind, d.words = steerSendStart, undelivered
		d.evKind = llmSendKindStart
		d.text = strings.Join(ex.committed[ex.sentPrefixLen:], " ")
	case undelivered > 0 && ex.startUncertain && !ex.runActive:
		// The ambiguous-start suppression: words are owed but no run-creating
		// POST may follow. Count it (Status().Suppressed) and Warn ONCE per
		// exchange — the suppression was previously invisible.
		d.suppress = true
	}
	s.mu.Unlock()

	if d.suppress {
		s.recordSuppression(d.device, ex)
	}

	switch d.kind {
	case steerSendStart:
		// ACCOUNTING: d.text stays RAW for sentPrefixLen/markFirstSend/
		// telemetry — only the WIRE input (and the llm_send "start" event,
		// which mirrors the exact upstream input like cumulative does)
		// folds in the session-opening framing. The POST goes first and the
		// event/counters follow ONLY an outcome where the text reached the
		// gateway: a DEFINITE rejection created no run, so counting it would
		// inflate the telemetry of every release made while the slot is held.
		input := SteerStartInput(d.text)
		res := s.startRun(input)
		switch res.outcome {
		case startStarted:
		case startConflict:
			// DEFINITE rejection — the gateway answered and created NO run
			// for this POST (its single slot is held by a run this exchange
			// does not track). Nothing is published or counted for a run that
			// never existed. The words stay owed (sentPrefixLen unchanged):
			// the next throttle release is a new delivery, and the
			// authoritative close's own 409 machinery recovers anything
			// still owed.
			slog.Warn("llm stream: start run rejected with 409; words left for the next release (no run created)",
				"device", d.device, "error", res.err)
			return
		case startNotStarted:
			// A CLEAN pre-connect failure: the input never reached the
			// gateway — no delivery, so nothing is published or counted.
			// runActive stays false and sentPrefixLen is unchanged: the
			// undelivered words remain for the next release, and the
			// authoritative close recovers anything still owed. Not a blind
			// retry — a later throttle release is a new delivery.
			slog.Error("llm stream: start run failed", "device", d.device, "error", res.err)
			return
		case startPossiblyStarted:
			// The POST may have been processed (the text WAS handed to the
			// gateway) — the event and counters below are honest for an
			// ambiguous start; then mark the exchange and let no further
			// run-creating POST follow (doc §6: a retry could start the
			// agent twice). The close fails the record honestly.
		}
		s.markFirstSend(d.rec, d.text)
		s.rec.Incr(d.rec, "sends")
		s.recordPieceAttempt()
		s.publishLLMSend(d.device, ModeSteer, llmSendKindStart, input)
		if res.outcome == startPossiblyStarted {
			s.markStartUncertain(ex)
			slog.Warn("llm stream: start run outcome unknown; run treated as possibly started — no blind retry",
				"device", d.device, "error", res.err)
			return
		}
		id := res.runID
		s.rec.Incr(d.rec, "runs")
		s.mu.Lock()
		if s.ex == ex {
			// Adopt the run only while this exchange is still current; an
			// exchange abandoned mid-call must not leave an orphan run
			// behind (one active run per client, doc §5).
			ex.runID, ex.runActive = id, true
			ex.runOutputPublished = false // a NEW run's output has not surfaced
			ex.sentPrefixLen += d.words
			s.mu.Unlock()
		} else {
			s.mu.Unlock()
			slog.Warn("llm stream: run started for an abandoned exchange; stopping it", "device", d.device, "run", id)
			if err := s.up.Stop(s.stopCtx, id); err != nil {
				slog.Warn("llm stream: orphan run stop failed", "device", d.device, "run", id, "error", err)
			}
		}
	case steerSendSteer:
		// A piece delivery is never terminal: the job carries the exchange
		// identity only (the terminal fresh-run fallback never runs here).
		s.doSteer(ex, finalJob{deviceID: d.device, ex: ex}, d.runID, d.text, d.words, d.device, d.rec, false, d.evKind)
	}
}

// steerOutcome reports how one doSteer call ended for its caller.
type steerOutcome int

const (
	steerAccepted steerOutcome = iota // the steer landed
	steerHandled                      // the 409 rule ran (a terminal record is finished)
	steerFailed                       // the steer errored or was refused undelivered
)

// doSteer issues one Steer into the exchange's live run and owns the 409
// rule (doc §4.2/§6). terminal marks a finalize delivery; evKind is the
// llm_send kind for this delivery ("steer" for a delta, "correction" for a
// rollback correction, "final" for the [FINAL]-marked close); job carries
// the close's authoritative text for the terminal fallback (a piece call
// passes the exchange's own identity — terminal is false there, so the
// fallback never runs for a piece).
//
// The returned steerOutcome tells the caller what happened:
//   - steerAccepted — the steer landed; a terminal close's caller then
//     polls the run and finishes the record with the polled outcome (the
//     run's terminal output is the agent reply).
//   - steerHandled — the 409 rule ran (handleSteer409 finishes a terminal
//     record itself, including its fresh-run fallback).
//   - steerFailed — the steer errored (or was refused with no error) and
//     the text is undelivered. A PIECE close keeps the words owed (the
//     next release re-deltas them); a TERMINAL close's caller must fall
//     back to one fresh run (startFinalRun) — the exchange is closed and
//     nothing will re-deliver, so a bare Finish("failed") would DROP the
//     authoritative [FINAL] text (the 2026-12-16 failure).
func (s *PieceStreamer) doSteer(ex *streamExchange, job finalJob, runID, text string, words int, device string, rec *telemetry.Record, terminal bool, evKind string) steerOutcome {
	s.markFirstSend(rec, text)
	s.rec.Incr(rec, "sends")
	if terminal {
		s.recordFinalAttempt()
	} else {
		s.recordPieceAttempt()
	}
	s.publishLLMSend(device, ModeSteer, evKind, text)
	ok, err := s.up.Steer(s.stopCtx, runID, text)
	switch {
	case err != nil && errors.Is(err, hermes.ErrNotAccepting):
		s.handleSteer409(ex, job, runID, text, words, device, rec, terminal)
		return steerHandled
	case err != nil:
		slog.Error("llm stream: steer failed", "device", device, "run", runID, "error", err)
		// The steered words stay undelivered (sentPrefixLen unchanged):
		// the next release re-deltas them and the close recovers anything
		// owed — except on a TERMINAL close, where the caller's fresh-run
		// fallback is the recovery.
		return steerFailed
	case ok:
		s.rec.Incr(rec, "steers")
		s.mu.Lock()
		ex.sentPrefixLen += words
		s.mu.Unlock()
		// A terminal correction is NOT finished here: its caller polls the
		// run and finishes with the polled outcome (output surfaced first).
		return steerAccepted
	default:
		// The real client never answers (false, nil), but stay defensive.
		slog.Warn("llm stream: steer not accepted", "device", device, "run", runID)
		return steerFailed
	}
}

// handleSteer409 implements the doc's 409 rule (doc §4.2/§6): the run
// stopped accepting steers. GetRun it; a terminal payload is surfaced (output
// → agent_reply) and a non-terminal one gets the best-effort Stop, then the
// dead run's flag clears (plan: runActive=false). The run-creating POST is
// never blind-retried: the replacement run is started exactly once, with the
// terminal payload's pending_steer when present — a steer that landed right
// as the run finished is preserved there and MUST be replayed (doc §4.2) —
// otherwise the text that just got 409'd. A TERMINAL delivery (the finalize
// close) starts its replacement on the ALREADY-CLOSED exchange: that
// run is the authoritative final delivery, so it is adopted nowhere and
// stopped nowhere — it is POLLED like every other finalize run
// (finalizeRunOutcome) and its terminal output surfaced, and the record
// finishes with the POLLED outcome. Only a TERMINAL delivery
// finishes the telemetry record; a PIECE-level 409 keeps the exchange open
// and the record open with it (the eventual close finishes it once). A
// TERMINAL replacement whose StartRun fails AMBIGUOUSLY finishes the
// record "failed" (the suppression path's honest convention — the
// authoritative delivery's fate is unknown and is never blind-retried).
//
// Accounting: sentPrefixLen advances ONLY when the replacement's input is
// the 409'd steered text itself. When the server replaced the input with
// the terminal payload's pending_steer, the 409'd words never reached the
// new run — they stay undelivered and the next release re-deltas them, so
// no counted word is dropped and none is sent twice.
//
// A TERMINAL close whose GetRun ERRORS takes the fresh-run fallback
// (startFinalRun): the 409'd run is dead or unknown and the authoritative
// [FINAL] text has not been delivered anywhere — a bare Finish("failed")
// would drop it (the 2026-12-16 failure). The ambiguous-start suppression
// inside startFinalRun keeps this from ever being a blind retry.
func (s *PieceStreamer) handleSteer409(ex *streamExchange, job finalJob, runID, steeredText string, words int, device string, rec *telemetry.Record, terminal bool) {
	st, err := s.up.GetRun(s.stopCtx, runID)
	if err != nil {
		// Status unknown: stop steering this run. The next release starts
		// fresh and the finalize close recovers any undelivered text —
		// for a PIECE. A TERMINAL close has no next release: ONE fresh
		// run carries the authoritative text.
		slog.Warn("llm stream: steer 409; run status unknown", "device", device, "run", runID, "error", err)
		s.clearRun(ex, runID)
		if terminal {
			s.startFinalRun(job, rec)
		}
		return
	}

	// Surface a terminal payload; a between-turns run (queued/running but
	// not accepting) gets the best-effort Stop instead. havePayload marks
	// a terminal payload status (the record's outcome when no accepted
	// replacement run follows).
	outcome, havePayload := outcomeCompleted, false
	switch st.Status {
	case "completed":
		// A speculative delivery may ALREADY have surfaced this run's
		// output (the resumed-steer double-publish) — never speak the
		// same reply twice.
		if st.Output != "" && !s.runOutputPublished(ex, runID) {
			s.publishAgentReply(device, st.Output)
			s.rec.MarkOutput(rec, time.Now())
		}
		outcome, havePayload = outcomeCompleted, true
	case "failed":
		slog.Error("llm stream: run failed", "device", device, "run", runID, "error", st.Error)
		outcome, havePayload = outcomeFailed, true
	case "cancelled", "interrupted":
		outcome, havePayload = outcomeAbandoned, true
	default:
		if err := s.up.Stop(s.stopCtx, runID); err != nil {
			slog.Warn("llm stream: stop after 409 failed", "device", device, "run", runID, "error", err)
		}
	}

	// The 409'd run is dead or stopped: drop the run flag BEFORE starting the
	// replacement (plan: runActive=false). If the replacement StartRun fails,
	// the exchange tracks no live run, so the next release takes the fresh
	// StartRun path instead of steering the dead run into yet another 409.
	s.clearRun(ex, runID)

	// Doc §6: 409 → a NEW run with the same session_id, started exactly once.
	// Deltas and corrections carry NO preamble (the session history carries
	// the framing from the session-opening start), so the replacement input
	// is exactly the wire text of the delivery it replaces — the 409'd
	// steered text itself, or (PIECE-level only) the server's pending_steer
	// replay. A TERMINAL replacement ALWAYS carries the authoritative close
	// text: it subsumes the preserved delta's words, and replaying a raw
	// delta instead would start the replacement run with no [FINAL] — the
	// agent keeps waiting for a close that was already delivered (field
	// failure 2026-12-16T18:00Z).
	input := steeredText
	if !terminal && st.PendingSteer != "" {
		input = st.PendingSteer
	}
	replRunID := "" // the accepted TERMINAL replacement's run (polled below)
	s.markFirstSend(rec, input)
	s.rec.Incr(rec, "sends")
	if terminal {
		s.recordFinalAttempt()
	} else {
		s.recordPieceAttempt()
	}
	// The replacement re-delivers text to the LLM (the 409'd steer itself,
	// or the server's pending_steer replay): one llm_send for it, keyed
	// like the delivery it replaces (a terminal [FINAL] close stays
	// "final", a delta steer stays "steer").
	replKind := llmSendKindSteer
	if terminal {
		replKind = llmSendKindFinal
	}
	s.publishLLMSend(device, ModeSteer, replKind, input)
	res := s.startRun(input)
	if res.outcome != startStarted {
		switch res.outcome {
		case startConflict, startPossiblyStarted:
			// The replacement landed nowhere the exchange can confirm: mark
			// it so the piece path and finalize stop issuing run-creating
			// POSTs for it (doc §6). A 409 here means the gateway's single
			// run slot is STILL held by the conflicting run — the exchange
			// stays suppressed exactly as for an ambiguous start.
			s.markStartUncertain(ex)
			slog.Warn("llm stream: replacement start run outcome unknown; treated as possibly started — no blind retry",
				"device", device, "error", res.err)
			if terminal {
				// The exchange is closed and the authoritative delivery's
				// fate is unknown: finish honestly with the suppression
				// path's convention ("failed") — NOT "completed" for a run
				// that may never have been created. A filtered marker's
				// close cause still wins ("filtered").
				s.rec.Finish(rec, terminalOutcome(outcomeFailed, job.filtered))
				return
			}
		default: // startNotStarted — the input never reached the gateway.
			slog.Error("llm stream: new run after 409 failed", "device", device, "error", res.err)
			// runActive stays false (cleared above); the input stays undelivered —
			// the next release / close recovers. No retry (doc §6).
		}
	} else {
		id := res.runID
		s.rec.Incr(rec, "runs")
		if terminal {
			// The finalize steer lands on the ALREADY-CLOSED exchange
			// (speech_detected nils s.ex before the job is processed), so
			// there is nothing to adopt and no orphan to stop: this run IS
			// the authoritative final delivery — the Finish block below
			// POLLS it (finalizeRunOutcome) so its terminal output is
			// surfaced, exactly like every other final run. Stopping it
			// here would lose the authoritative transcript in the
			// steer-lands-as-the-run-finishes race.
			replRunID = id
		} else {
			s.mu.Lock()
			if s.ex == ex {
				ex.runID, ex.runActive = id, true
				ex.runOutputPublished = false // a NEW run's output has not surfaced
				if input == steeredText {
					// The replacement carries the 409'd text itself: the
					// counted words ARE delivered — advance.
					ex.sentPrefixLen += words
				}
				// The server REPLACED the input (pending_steer replay,
				// doc §4.2): the 409'd words are not in the new run's
				// input, so sentPrefixLen must NOT count them — they stay
				// undelivered and the next release re-deltas them. Counting
				// replaced input would silently drop the words while the
				// accounting claimed they were sent.
				s.mu.Unlock()
			} else {
				// The exchange was abandoned mid-flight: clean up the new run so
				// no orphan lingers (its stop job, if queued, covers the old one).
				s.mu.Unlock()
				slog.Warn("llm stream: new run after 409 for an abandoned exchange; stopping it", "device", device, "run", id)
				if err := s.up.Stop(s.stopCtx, id); err != nil {
					slog.Warn("llm stream: orphan run stop failed", "device", device, "run", id, "error", err)
				}
			}
		}
	}

	// Finish ONLY at a terminal point of a CLOSED exchange (the plan's hook
	// list): a TERMINAL delivery (the finalize close) finishes the
	// record — by polling an ACCEPTED replacement run and taking its
	// POLLED outcome (its terminal output is the authoritative reply), the
	// dead run's surfaced outcome when its payload was terminal, or
	// "completed" when the authoritative text was re-delivered as the
	// replacement's input but no run followed (the exchange is closed
	// either way). A PIECE-level 409 does NOT finish:
	// its replacement run keeps the exchange OPEN, so the record must stay
	// open and keep being marked — telemetry.Finish appends a value copy and
	// is idempotent, so an early Finish would seal the record with truncated
	// counters and make the eventual close's Finish a no-op.
	if terminal {
		// Every branch wraps through terminalOutcome: a filtered marker's
		// close cause ("filtered") wins whatever the marker delivery's
		// outcome, exactly as cumulative does.
		switch {
		case replRunID != "":
			// The accepted replacement IS the authoritative final delivery:
			// poll it like the clean path (same bounded per-poll budget
			// machinery) and surface its terminal output. Give-up paths
			// keep the honest outcome convention of finalizeRunOutcome.
			// The replacement was never adopted onto the exchange, so the
			// wrapper's release is an identity-guarded no-op.
			polled := s.finalizeAndReleaseRun(ex, replRunID, device, rec)
			s.rec.Finish(rec, terminalOutcome(polled, job.filtered))
		case havePayload:
			s.rec.Finish(rec, terminalOutcome(outcome, job.filtered))
		default:
			s.rec.Finish(rec, terminalOutcome(outcomeCompleted, job.filtered))
		}
	}
}

// clearRun drops the run flag when the exchange still tracks the given run.
// A nil exchange (a sealed/terminal path with nothing to release) is a
// no-op.
func (s *PieceStreamer) clearRun(ex *streamExchange, runID string) {
	if ex == nil {
		return
	}
	s.mu.Lock()
	if ex.runID == runID {
		ex.runActive = false
	}
	s.mu.Unlock()
}

// runOutputPublished reports whether the exchange already surfaced runID's
// terminal output (a speculative delivery published it): a 409 cleanup must
// NOT repeat that publish — the same reply would be spoken twice. clearRun
// keeps runID, so the identity check still matches after the flag was
// cleared.
func (s *PieceStreamer) runOutputPublished(ex *streamExchange, runID string) bool {
	if ex == nil {
		return false
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return ex.runOutputPublished && ex.runID == runID
}

// closeFiltered handles a FILTERED close (empty/fallback transcript) in the
// mode that delivers NOTHING on one (batch — cumulative and steer route
// filtered closes to the bare-[FINAL] marker job instead, and sendFinal's
// batch guard lands a marker job switched to batch here): the exchange
// closes without delivery — an active run is stopped through the existing
// stop queue (best-effort: drop+Warn when full, the same discipline as the
// wakeword branch) and the record finishes with the distinct outcome
// "filtered". ex may be nil (no exchange was open): there is nothing to
// close.
func (s *PieceStreamer) closeFiltered(ex *streamExchange) {
	if ex == nil {
		return
	}
	stopRun, runID := false, ""
	s.mu.Lock()
	if ex.runActive {
		stopRun, runID = ex.runActive, ex.runID
		ex.runActive = false
	}
	s.mu.Unlock()
	if stopRun {
		select {
		case s.stopCh <- runID:
		default:
			slog.Warn("llm stream: stop queue full; filtered-close run stop dropped", "run", runID)
		}
	}
	s.rec.Finish(ex.rec, "filtered")
}

// handleStopJob cancels one run (best-effort) and clears the run flag on the
// exchange that recorded it. Stop jobs come from the wakeword branch (a
// retrigger restarts the thought — doc §4.5); the queue is bounded and its
// sends non-blocking, so a dropped job is safe. A stopped run frees the
// gateway's single slot, so the job also drains closes parked behind it.
func (s *PieceStreamer) handleStopJob(runID string) {
	if s.up != nil {
		if err := s.up.Stop(s.stopCtx, runID); err != nil {
			slog.Warn("llm stream: run stop failed", "run", runID, "error", err)
		}
	}
	s.mu.Lock()
	if s.ex != nil && s.ex.runID == runID {
		s.ex.runActive = false
	}
	s.mu.Unlock()
	// The worker drains the parked-close queue after this job returns
	// (run()) — the stop may have freed the single slot.
}

// markFirstSend stamps the exchange's first-send telemetry before an
// upstream content send (idempotent per record; chars = the delivered text's
// length — the request payload size the plan pins).
func (s *PieceStreamer) markFirstSend(rec *telemetry.Record, text string) {
	s.rec.MarkFirstSend(rec, time.Now(), len(text))
}

// surfChatReply publishes a non-empty chat reply as one agent_reply bus
// event and stamps the first output. terminal marks an authoritative close:
// the exchange's record then finishes as completed.
func (s *PieceStreamer) surfChatReply(deviceID string, rec *telemetry.Record, reply string, terminal bool) {
	if reply != "" {
		s.publishAgentReply(deviceID, reply)
		s.rec.MarkOutput(rec, time.Now())
	}
	if terminal {
		s.rec.Finish(rec, "completed")
	}
}

// publishAgentReply publishes one agent_reply bus event: Transcription
// carries the reply text (markdown intact for the API/TUI — a future TTS
// wave strips formatting), Metadata stays nil so it marshals as {} (the
// 12-key contract). When an EventRecorder is wired, the event is recorded
// into the events Store FIRST — a synchronous bus handler therefore already
// sees it there — then published. A nil recorder keeps bus-only behavior.
func (s *PieceStreamer) publishAgentReply(deviceID, reply string) {
	s.statusMu.Lock()
	s.status.Replies++
	s.statusMu.Unlock()
	slog.Debug("llm stream: agent reply published", "device", deviceID)
	e := events.Event{
		EventType:     eventTypeAgentReply,
		Timestamp:     time.Now(),
		DeviceID:      deviceID,
		Transcription: &reply,
		Metadata:      nil,
	}
	if s.evrec != nil {
		s.evrec.AddEvent(e)
	}
	s.bus.Publish(e)
}

// publishLLMSend publishes ONE llm_send event for a real delivery of text
// to the LLM: Transcription = the EXACT text handed upstream (markdown
// intact, like agent_reply), Metadata = {"kind": kind, "mode": mode}
// (string values, kept small). Record-then-publish through the same evrec
// seam as publishAgentReply (a nil recorder keeps bus-only publishing).
// Called on the worker goroutine at each delivery point — bus.Publish is
// synchronous and must never block. The events Store is bounded
// (eventsMax): a chatty steer session simply rotates older events out,
// so no rate limiting or coalescing happens here.
func (s *PieceStreamer) publishLLMSend(device string, mode SendMode, kind, text string) {
	e := events.Event{
		EventType:     eventTypeLLMSend,
		Timestamp:     time.Now(),
		DeviceID:      device,
		Transcription: &text,
		Metadata:      map[string]any{"kind": kind, "mode": string(mode)},
	}
	if s.evrec != nil {
		s.evrec.AddEvent(e)
	}
	s.bus.Publish(e)
}

// extractActionBodies returns the trimmed bodies of every fenced block
// opening with the literal ```action marker, in order. RETAINED solely for
// streamer_lock_test.go (which must stay green unmodified) — the Hermes
// delivery path never calls it. The body runs to the next fence (```); an
// unterminated block yields the remainder of the text.
func extractActionBodies(text string) []string {
	var bodies []string
	rest := text
	for {
		i := strings.Index(rest, actionFence)
		if i < 0 {
			return bodies
		}
		rest = rest[i+len(actionFence):]
		if j := strings.Index(rest, "```"); j >= 0 {
			bodies = append(bodies, strings.TrimSpace(rest[:j]))
			rest = rest[j+len("```"):]
		} else {
			// Unterminated: take the remainder and stop.
			bodies = append(bodies, strings.TrimSpace(rest))
			return bodies
		}
	}
}

// Status returns a copy of the counter record under the mutex — safe to call
// concurrently with the worker (the suite runs -race).
func (s *PieceStreamer) Status() StreamStatus {
	s.statusMu.Lock()
	defer s.statusMu.Unlock()
	snap := s.status
	snap.Drops = int(s.drops.Load())
	return snap
}

// recordPieceAttempt advances the piece counter before the upstream call (an
// attempt happened regardless of its outcome).
func (s *PieceStreamer) recordPieceAttempt() {
	s.statusMu.Lock()
	s.status.PiecesSent++
	s.statusMu.Unlock()
}

// recordFinalAttempt advances the close counter before the upstream call.
func (s *PieceStreamer) recordFinalAttempt() {
	s.statusMu.Lock()
	s.status.FinalsSent++
	s.statusMu.Unlock()
}

// recordSuppression counts one ambiguous-start-suppressed piece delivery
// (Status().Suppressed) and Warns ONCE per exchange — the counter carries
// the full picture, the log stays cheap (no per-piece spam). The two mutexes
// are taken sequentially, never nested.
func (s *PieceStreamer) recordSuppression(device string, ex *streamExchange) {
	s.statusMu.Lock()
	s.status.Suppressed++
	count := s.status.Suppressed
	s.statusMu.Unlock()
	s.mu.Lock()
	first := !ex.suppressedWarned
	ex.suppressedWarned = true
	s.mu.Unlock()
	if first {
		slog.Warn("llm stream: piece delivery suppressed — a run for this utterance may already be active (no blind retry)",
			"device", device, "suppressed", count)
	}
}

// commonWordPrefixLen returns the length of the longest common word-level
// prefix of a and b.
func commonWordPrefixLen(a, b []string) int {
	n := min(len(a), len(b))
	i := 0
	for i < n && a[i] == b[i] {
		i++
	}
	return i
}

// wordsIsPrefix reports whether prefix is a word-level prefix of full. The
// empty prefix is a prefix of everything.
func wordsIsPrefix(prefix, full []string) bool {
	return commonWordPrefixLen(prefix, full) == len(prefix) && len(prefix) <= len(full)
}

// endsSentencePunct reports whether the word ends with a sentence terminator
// (".", "!", "?") — the throttle's early-release condition.
func endsSentencePunct(word string) bool {
	return strings.HasSuffix(word, ".") || strings.HasSuffix(word, "!") || strings.HasSuffix(word, "?")
}
