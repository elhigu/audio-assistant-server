package llmrelay

// Auto-send: when a transcription is published on the event bus
// (speech_detected), the AutoSender queues the transcript and POSTs it to
// the configured OpenAI-compatible server (LM Studio) with the SAME wire
// shape as the relay — encodeUpstreamRequest + postUpstream are shared with
// Handler so the two cannot drift — and logs the reply.
//
// Design (mirroring the api.wsHub subscriber pattern):
//   - The bus subscriber runs SYNCHRONOUSLY inside bus.Publish, so it MUST
//     never block: the callback only does a non-blocking send into the
//     buffered queue. A full queue drops the transcript, bumps a drop
//     counter, and logs a Warn — the pipeline is never stalled.
//   - ONE worker goroutine consumes the queue serially: concurrency 1 to
//     LM Studio (3 inference slots — never load it), exactly one attempt
//     per transcript, bounded by UpstreamTimeout via the stop context.
//   - Success logs the reply text (truncated to ~500 chars); errors log
//     via slog.Error. Never retried.
//
// Lifecycle: NewAutoSender builds (and does nothing else), Start()
// subscribes and spawns the worker, Stop() unsubscribes, cancels any
// in-flight request, and joins the worker. Stop is idempotent and safe
// even when Start never ran.
//
// Status seam (additive — the queue/drop/gate/shutdown behavior above is
// untouched): every attempt also records into a mutex-guarded
// AutoSendStatus that Status() hands out as a copy, so the TUI can display
// the last transcript, reply, and error without touching the worker.
// SentCount pins ATTEMPTS (incremented before each POST, so a failed
// attempt still counts); LastReply is CLEARED on any error path — a stale
// reply must never display next to an error (RULING); a 2xx JSON reply
// whose content field (or choices array) is missing is a SUCCESS with an
// empty reply, while an undecodable body is recorded as an error.
// LastReply/LastTranscript are capped at 4 KiB in the stored copy (cut at
// a rune boundary, valid UTF-8); the wire copies are never capped.
//
// Conversation history: the worker keeps a bounded ring (autoSendHistoryLimit
// = 20 exchanges, oldest evicted first, strings capped like the status
// record) of completed (user, assistant) exchanges and sends each attempt
// as the full conversation — ring pairs + the current user message. Only
// SUCCESSES with an extracted reply append; failed attempts leave the ring
// untouched. ClearHistory empties the ring (in-memory only: a restart
// clears it); Status() hands out a snapshot copy oldest → newest. The HTTP
// relay endpoint is NOT affected — it keeps sending the request's own
// messages only.

import (
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"net/http"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode/utf8"

	"audioserver/internal/config"
	"audioserver/internal/events"
	"audioserver/internal/stt"
)

// defaultAutoSendQueueDepth is the pinned depth of the internal buffered
// queue between the bus subscriber and the single worker.
const defaultAutoSendQueueDepth = 16

// autoSendQueueDepth is the injectable knob (a package var like
// maxRelayBodyBytes) so tests shrink the queue to exercise the drop path
// instantly. NewAutoSender reads it at construction.
var autoSendQueueDepth = defaultAutoSendQueueDepth

// autoSendReplyLogChars truncates the logged reply text (~500 chars) so a
// verbose completion cannot flood the log line.
const autoSendReplyLogChars = 500

// autoSendStatusCapBytes caps the STORED copies of LastReply,
// LastTranscript and the history ring's strings at 4 KiB (the wire copies
// sent upstream are never capped).
const autoSendStatusCapBytes = 4 * 1024

// autoSendHistoryLimit pins the conversation-history ring capacity: at
// most this many completed (user, assistant) exchanges are kept and sent
// as conversation context; the oldest is evicted first.
const autoSendHistoryLimit = 20

// Exchange is one completed conversation turn in the AutoSender's
// in-memory history ring: the user transcript that was sent and the
// assistant reply that came back. Only SUCCESSES with an extracted reply
// append (a failed attempt must never corrupt history). Timestamps are
// local, matching the app's event style. The stored strings are capped
// copies (capUTF8 at autoSendStatusCapBytes); the ring is IN-MEMORY — a
// server restart clears it.
type Exchange struct {
	At         time.Time
	Transcript string
	Reply      string
}

// AutoSendStatus is the race-safe snapshot of the auto-send worker's
// latest activity, handed out by Status() for the TUI to display.
type AutoSendStatus struct {
	// SentCount pins ATTEMPTS made, not successes: it is incremented
	// before each POST, so a failed attempt still counts.
	SentCount int
	// LastAt is when the latest attempt started (zero when never sent).
	LastAt time.Time
	// LastModel is the configured model of the latest attempt ("" when
	// unpinned — what encodeUpstreamRequest actually sent).
	LastModel string
	// LastReply is the reply TEXT of the latest attempt (choices[0].
	// message.content, capped at autoSendStatusCapBytes). CLEARED on any
	// error path so a stale reply never displays next to an error.
	LastReply string
	// LastError describes the latest attempt's failure (transport error,
	// non-2xx status, undecodable body); empty on success.
	LastError string
	// LastTranscript is the transcript that produced the latest attempt
	// (capped at autoSendStatusCapBytes).
	LastTranscript string
	// History is a snapshot copy (oldest → newest) of the completed
	// exchanges the worker keeps as conversation context — nil when empty.
	// It is a COPY: mutating it never affects the worker's ring.
	History []Exchange
}

// eventTypeSpeechDetected is the bus event carrying a transcription
// (published by the orchestrator's processDetection).
const eventTypeSpeechDetected = "speech_detected"

// chatCompletion is the subset of the OpenAI chat-completions response the
// worker reads: the assistant message of each choice.
type chatCompletion struct {
	Choices []struct {
		Message message `json:"message"`
	} `json:"choices"`
}

// AutoSender subscribes to transcription events and forwards them to the
// LLM, one in-flight request at a time.
type AutoSender struct {
	cfg    config.LLMConfig
	bus    *events.Bus
	client *http.Client // nil → http.DefaultClient (mirrors Handler)

	// suppressed is set by NewAutoSenderSuppressed when the server runs in
	// llm.stream_pieces mode: the PieceStreamer owns the LLM sends then, so
	// onEvent returns early and nothing is ever queued. The worker, status
	// seam, and history wiring stay in place (the TUI keeps showing the
	// AutoSend status); only the speech_detected handling is inert.
	suppressed bool

	queue     chan string
	stopCtx   context.Context
	cancel    context.CancelFunc
	wg        sync.WaitGroup
	drops     atomic.Int64
	startOnce sync.Once
	stopOnce  sync.Once

	statusMu sync.Mutex // guards status + history (Status seam for the TUI)
	status   AutoSendStatus
	// history is the bounded ring of completed (user, assistant) exchanges
	// (oldest → newest, at most autoSendHistoryLimit entries), guarded by
	// statusMu. Only successful attempts with an extracted reply append;
	// ClearHistory empties it. IN-MEMORY: a restart clears it.
	history []Exchange
}

// NewAutoSender returns an auto-send worker for cfg on bus. It does not
// subscribe or spawn anything — Start does. The queue is allocated at the
// current autoSendQueueDepth.
func NewAutoSender(cfg config.LLMConfig, bus *events.Bus) *AutoSender {
	ctx, cancel := context.WithCancel(context.Background())
	return &AutoSender{
		cfg:     cfg,
		bus:     bus,
		queue:   make(chan string, autoSendQueueDepth),
		stopCtx: ctx,
		cancel:  cancel,
	}
}

// NewAutoSenderSuppressed returns an auto-send worker that ignores every
// speech_detected event (onEvent returns early): in llm.stream_pieces mode
// the PieceStreamer owns the LLM sends, and a second sender would double
// every transcript. The worker, status seam, and history wiring are
// unchanged — only the bus handling is inert.
func NewAutoSenderSuppressed(cfg config.LLMConfig, bus *events.Bus) *AutoSender {
	s := NewAutoSender(cfg, bus)
	s.suppressed = true
	return s
}

// Start subscribes to the bus and spawns the single worker goroutine.
// Idempotent.
func (s *AutoSender) Start() {
	s.startOnce.Do(func() {
		s.bus.Subscribe(s.onEvent)
		s.wg.Add(1)
		go s.run()
	})
}

// Stop unsubscribes, cancels any in-flight upstream request, and joins the
// worker. Idempotent and safe when Start never ran; queued transcripts that
// were never processed are dropped (aborted, never retried).
func (s *AutoSender) Stop() {
	s.stopOnce.Do(func() {
		s.bus.Unsubscribe(s.onEvent)
		s.cancel()
		s.wg.Wait()
	})
}

// onEvent is the bus subscriber: it runs on the PUBLISHING goroutine
// (bus.Publish is synchronous) and must never block — the transcript is
// only queued via a non-blocking send; a full queue drops it with a warn
// and a bump of the drop counter.
func (s *AutoSender) onEvent(e events.Event) {
	if s.suppressed {
		return // streaming mode: the PieceStreamer owns the LLM sends
	}
	if e.EventType != eventTypeSpeechDetected || e.Transcription == nil {
		return
	}
	transcript := strings.TrimSpace(*e.Transcription)
	if transcript == "" || transcript == stt.FallbackTranscript {
		return
	}
	select {
	case s.queue <- transcript:
	default:
		slog.Warn("llm auto-send queue full; dropping transcript",
			"drops", s.drops.Add(1))
	}
}

// run is the single worker: strictly serial consumption — concurrency 1 to
// LM Studio, never parallel.
func (s *AutoSender) run() {
	defer s.wg.Done()
	for {
		select {
		case transcript := <-s.queue:
			s.send(transcript)
		case <-s.stopCtx.Done():
			return
		}
	}
}

// send performs the single-attempt upstream completion for one transcript
// and logs the reply (truncated) or the error. Never retried. Each attempt
// also records into the status seam (see the package comment). The attempt
// carries the CONVERSATION: the history ring's completed exchanges as
// (user, assistant) pairs followed by the current transcript. (The HTTP
// relay endpoint is unaffected — it keeps sending just the request's own
// messages.)
func (s *AutoSender) send(transcript string) {
	client := s.client
	if client == nil {
		client = http.DefaultClient
	}
	body, err := encodeUpstreamRequest(s.cfg, s.conversationMessages(transcript), false)
	if err != nil {
		// Local encode failure: no POST is made, so it is NOT an attempt —
		// the status record is left untouched and only slog reports it.
		slog.Error("llm auto-send request encode failed", "error", err)
		return
	}

	// The attempt is recorded BEFORE the POST: SentCount pins attempts, not
	// successes, and clearing the previous reply/error means the status
	// never mixes the in-flight attempt with a stale result. The recorded
	// attempt time doubles as the exchange timestamp when the attempt
	// succeeds (local time, matching the app's event style).
	at := s.recordAttempt(transcript)

	// Bounded by UpstreamTimeout via the worker's stop context — Stop()
	// cancels an in-flight request instead of hanging Shutdown.
	ctx, cancel := context.WithTimeout(s.stopCtx, UpstreamTimeout)
	defer cancel()

	resp, err := postUpstream(ctx, client, s.cfg, body)
	if err != nil {
		s.recordFailure(err.Error())
		slog.Error("llm auto-send upstream error", "error", err)
		return
	}
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode > 299 {
		s.recordFailure(fmt.Sprintf("upstream status %d", resp.StatusCode))
		slog.Error("llm auto-send upstream error", "status", resp.StatusCode)
		return
	}

	var completion chatCompletion
	if err := json.NewDecoder(resp.Body).Decode(&completion); err != nil {
		// A 2xx with an undecodable body is an upstream fault: recorded as
		// an error so no stale reply can display.
		s.recordFailure("reply decode failed: " + err.Error())
		slog.Error("llm auto-send reply decode failed", "error", err)
		return
	}
	if len(completion.Choices) == 0 {
		// Success: the completion happened, there is simply no text — no
		// reply was extracted, so nothing joins the history ring.
		s.recordSuccess(transcript, "", at)
		slog.Warn("llm auto-send reply carried no choices")
		return
	}
	s.recordSuccess(transcript, completion.Choices[0].Message.Content, at)
	slog.Info("llm auto-send reply",
		"reply", truncateForLog(completion.Choices[0].Message.Content, autoSendReplyLogChars))
}

// conversationMessages builds the messages array for one attempt: the
// history ring's completed exchanges as (user: transcript, assistant:
// reply) pairs — oldest first — followed by the current attempt's user
// message. The ring's strings are the stored (capped) copies; the current
// transcript goes to the wire uncapped, as before. The HTTP relay handler
// does NOT use this: it keeps sending just the request's own messages.
func (s *AutoSender) conversationMessages(transcript string) []message {
	s.statusMu.Lock()
	messages := make([]message, 0, 2*len(s.history)+1)
	for _, ex := range s.history {
		messages = append(messages,
			message{Role: "user", Content: ex.Transcript},
			message{Role: "assistant", Content: ex.Reply})
	}
	s.statusMu.Unlock()
	return append(messages, message{Role: "user", Content: transcript})
}

// Status returns a copy of the auto-send status record under the mutex —
// safe to call concurrently with the worker (the suite runs -race). The
// History field is assembled as a snapshot copy (oldest → newest), so
// callers can never alias the worker's ring.
func (s *AutoSender) Status() AutoSendStatus {
	s.statusMu.Lock()
	defer s.statusMu.Unlock()
	snap := s.status
	if len(s.history) > 0 {
		snap.History = slices.Clone(s.history)
	} else {
		snap.History = nil
	}
	return snap
}

// ClearHistory empties the conversation history ring ONLY (mutex-guarded,
// safe from the TUI's event loop): SentCount/LastReply/LastTranscript keep
// their semantics — LastReply stays visible as "the last reply that
// happened". A subsequent attempt sends only the current message. The ring
// is IN-MEMORY: a server restart clears it anyway.
func (s *AutoSender) ClearHistory() {
	s.statusMu.Lock()
	defer s.statusMu.Unlock()
	s.history = nil
}

// recordAttempt opens a new upstream attempt: the counter advances (an
// attempt happened regardless of its outcome), LastAt/LastModel/
// LastTranscript describe the attempt now starting, and any previous
// result (reply or error) is cleared. It returns the recorded attempt
// time — the timestamp of the exchange if the attempt succeeds.
func (s *AutoSender) recordAttempt(transcript string) time.Time {
	s.statusMu.Lock()
	defer s.statusMu.Unlock()
	now := time.Now()
	s.status.SentCount++
	s.status.LastAt = now
	s.status.LastModel = s.cfg.Model
	s.status.LastTranscript = capUTF8(transcript, autoSendStatusCapBytes)
	s.status.LastReply = ""
	s.status.LastError = ""
	return now
}

// recordFailure records why an attempt failed and clears the reply — a
// stale reply must never display next to an error (RULING).
func (s *AutoSender) recordFailure(errMsg string) {
	s.statusMu.Lock()
	defer s.statusMu.Unlock()
	s.status.LastError = errMsg
	s.status.LastReply = ""
}

// recordSuccess stores the reply TEXT of a completed attempt (capped) and
// clears the error. When — and only when — the attempt produced reply text,
// the completed (user, assistant) exchange joins the history ring as capped
// copies; a success without an extracted reply (choices-less / content-less
// 2xx) leaves the ring untouched, as does every failure path.
func (s *AutoSender) recordSuccess(transcript, reply string, at time.Time) {
	s.statusMu.Lock()
	defer s.statusMu.Unlock()
	s.status.LastReply = capUTF8(reply, autoSendStatusCapBytes)
	s.status.LastError = ""
	if reply != "" {
		s.appendHistoryLocked(Exchange{
			At:         at,
			Transcript: capUTF8(transcript, autoSendStatusCapBytes),
			Reply:      capUTF8(reply, autoSendStatusCapBytes),
		})
	}
}

// appendHistoryLocked appends one exchange to the ring, evicting the
// oldest entries beyond autoSendHistoryLimit. The eviction copies into a
// fresh slice so the ring never aliases its own backing array. statusMu
// must be held.
func (s *AutoSender) appendHistoryLocked(ex Exchange) {
	s.history = append(s.history, ex)
	if len(s.history) > autoSendHistoryLimit {
		s.history = slices.Clone(s.history[len(s.history)-autoSendHistoryLimit:])
	}
}

// capUTF8 truncates s to at most maxBytes bytes, cutting at a rune
// boundary so the stored copy stays valid UTF-8 (no ellipsis: the TUI
// renders the raw stored copy).
func capUTF8(s string, maxBytes int) string {
	if len(s) <= maxBytes {
		return s
	}
	cut := maxBytes
	for cut > 0 && !utf8.RuneStart(s[cut]) {
		cut--
	}
	return s[:cut]
}

// truncateForLog caps a log value at max runes (code points, so a multibyte
// character is never split), marking the cut with an ellipsis.
func truncateForLog(s string, max int) string {
	r := []rune(s)
	if len(r) <= max {
		return s
	}
	return string(r[:max]) + "…"
}
