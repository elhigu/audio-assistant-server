package llmrelay

// Mode-semantics tests for the Hermes-retargeted PieceStreamer (Task 5):
// a recording fake upstream stands in for *hermes.Client, so every test is
// hermetic — the LAN gateway is never contacted. The locked-words state
// machine itself is pinned by streamer_lock_test.go (unmodified).

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"slices"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"audioserver/internal/config"
	"audioserver/internal/events"
	"audioserver/internal/hermes"
	"audioserver/internal/stt"
	"audioserver/internal/telemetry"
)

// ------------------------------------------------------------------- fake

// fakeCall is one recorded upstream interaction. The meaning of text depends
// on kind: chat → the last user message content; start → the run input;
// steer → the steered text; stop/get → the run id.
type fakeCall struct {
	kind string // "chat" | "start" | "steer" | "stop" | "get"
	text string
	run  string
	msgs []hermes.Message // chat only (cloned)
	at   time.Time        // when the call was recorded (gap assertions)
}

// fakeUpstream is a recording fake implementing the upstream seam. Every
// call is recorded in order; answers come from the script fields. Script
// fields are written by the test BEFORE Start (the worker goroutine creation
// is the happens-before edge) — except startErr and steer409, which
// setStartErr/setSteer409 may flip while the streamer runs (f.mu guards
// both); gate, once closed, releases every blocked call, and a cancelled
// context surfaces as an error — mirroring the real client.
type fakeUpstream struct {
	mu    sync.Mutex
	calls []fakeCall

	chatReply string // reply for every Chat ("" when unset)
	chatErr   error
	startID   string // run_id returned by StartRun (default "run-1")
	startErr  error  // read under mu (setStartErr may flip it mid-run)
	steer409  bool   // Steer answers (false, wrapped ErrNotAccepting)
	steerErr  error
	// startErrSeq scripts a SEQUENCE of StartRun failures (popped in
	// order, the last one sticks once exhausted) — for the batch
	// 409-replacement tests. Guarded by mu like the other script fields.
	startErrSeq []error
	status      hermes.RunStatus // GetRun answer
	statusErr   error
	// statusSeq scripts a SEQUENCE of GetRun answers (popped in order,
	// the last one sticks) — for the finalize-poll state-machine tests.
	// Guarded by mu (mutated only before Start, read under mu).
	statusSeq []hermes.RunStatus
	// getErrSeq scripts a SEQUENCE of GetRun ERRORS (each popped in
	// order; once exhausted, GetRun falls back to status/statusErr) — for
	// the 409-with-unknown-status tests that need only the FIRST poll to
	// fail. Guarded by mu.
	getErrSeq []error
	gate      chan struct{} // non-nil: calls block until closed or ctx done

	// blockStop + stopGate: Stop blocks until stopGate closes or ctx is
	// done (set before Start, like the other script fields) — pins the
	// bounded shutdown stop without a timing race.
	blockStop bool
	stopGate  chan struct{}

	// singleSlot opts the fake into the gateway's one-active-run
	// discipline (doc §5): while a started run is non-terminal, StartRun
	// answers 409 (ErrRunConflict, the real client's wrapping). The slot
	// frees when GetRun returns a terminal status for it or a Stop lands.
	// Set before Start, like the other script fields.
	singleSlot bool
	slotActive bool // a started, non-terminal run holds the slot (guarded by mu)

	ctxCancelled atomic.Int64 // calls released by a cancelled context
}

var _ upstream = (*fakeUpstream)(nil)

func newFakeUpstream() *fakeUpstream {
	return &fakeUpstream{startID: "run-1", status: hermes.RunStatus{Status: "completed"}}
}

func (f *fakeUpstream) record(c fakeCall) {
	f.mu.Lock()
	if c.at.IsZero() {
		c.at = time.Now()
	}
	f.calls = append(f.calls, c)
	f.mu.Unlock()
}

// hold blocks while the gate is open, until it closes or ctx is done.
func (f *fakeUpstream) hold(ctx context.Context) {
	if f.gate == nil {
		return
	}
	select {
	case <-f.gate:
	case <-ctx.Done():
		f.ctxCancelled.Add(1)
	}
}

func (f *fakeUpstream) Chat(ctx context.Context, messages []hermes.Message) (string, error) {
	user := ""
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role == "user" {
			user = messages[i].Content
		}
	}
	f.record(fakeCall{kind: "chat", text: user, msgs: slices.Clone(messages)})
	f.hold(ctx)
	if err := ctx.Err(); err != nil {
		return "", err
	}
	if f.chatErr != nil {
		return "", f.chatErr
	}
	return f.chatReply, nil
}

// setStartErr flips the StartRun failure script while the streamer is
// running. f.mu guards the field (StartRun reads it under the same mutex),
// so the flip is race-free once earlier deliveries have settled: the
// streamer's own mutex and channel sends supply the happens-before edges.
func (f *fakeUpstream) setStartErr(err error) {
	f.mu.Lock()
	f.startErr = err
	f.mu.Unlock()
}

func (f *fakeUpstream) StartRun(ctx context.Context, input string) (string, error) {
	f.record(fakeCall{kind: "start", text: input})
	f.hold(ctx)
	if err := ctx.Err(); err != nil {
		return "", err
	}
	f.mu.Lock()
	if f.singleSlot && f.slotActive {
		// The gateway's single run slot is held by a non-terminal run.
		f.mu.Unlock()
		return "", fmt.Errorf("hermes: start run: %w", hermes.ErrRunConflict)
	}
	startErr := f.startErr
	if len(f.startErrSeq) > 0 {
		startErr = f.startErrSeq[0]
		f.startErrSeq = f.startErrSeq[1:]
	}
	if f.singleSlot && startErr == nil {
		f.slotActive = true
	}
	f.mu.Unlock()
	if startErr != nil {
		return "", startErr
	}
	return f.startID, nil
}

func (f *fakeUpstream) Steer(ctx context.Context, runID, text string) (bool, error) {
	f.record(fakeCall{kind: "steer", run: runID, text: text})
	f.hold(ctx)
	if err := ctx.Err(); err != nil {
		return false, err
	}
	f.mu.Lock()
	f409, steerErr := f.steer409, f.steerErr
	f.mu.Unlock()
	if f409 {
		// Mirror the real client's wrapping so errors.Is works.
		return false, fmt.Errorf("hermes: steer run %s: %w", runID, hermes.ErrNotAccepting)
	}
	if steerErr != nil {
		return false, steerErr
	}
	return true, nil
}

// setSteer409 flips the 409 script while the streamer is running (the same
// mid-run flip discipline as setStartErr).
func (f *fakeUpstream) setSteer409(v bool) {
	f.mu.Lock()
	f.steer409 = v
	f.mu.Unlock()
}

// setStatus rewrites the GetRun answer script while the streamer runs
// (sticky answer; the sequence is cleared). Guarded by mu like the other
// mid-run flips.
func (f *fakeUpstream) setStatus(st hermes.RunStatus) {
	f.mu.Lock()
	f.status = st
	f.statusSeq = nil
	f.mu.Unlock()
}

// setStatusSeq scripts a SEQUENCE of GetRun answers (the last sticks)
// while the streamer runs — guarded by mu like setStatus.
func (f *fakeUpstream) setStatusSeq(seq []hermes.RunStatus) {
	f.mu.Lock()
	f.statusSeq = seq
	f.mu.Unlock()
}

func (f *fakeUpstream) Stop(ctx context.Context, runID string) error {
	f.record(fakeCall{kind: "stop", run: runID})
	f.mu.Lock()
	f.slotActive = false // a stopped run frees the single slot
	f.mu.Unlock()
	if f.blockStop {
		select {
		case <-f.stopGate:
		case <-ctx.Done():
			f.ctxCancelled.Add(1)
		}
		return ctx.Err()
	}
	f.hold(ctx)
	return ctx.Err()
}

func (f *fakeUpstream) GetRun(ctx context.Context, runID string) (hermes.RunStatus, error) {
	f.record(fakeCall{kind: "get", run: runID})
	f.hold(ctx)
	if err := ctx.Err(); err != nil {
		return hermes.RunStatus{}, err
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	if len(f.getErrSeq) > 0 {
		err := f.getErrSeq[0]
		f.getErrSeq = f.getErrSeq[1:]
		return hermes.RunStatus{}, err
	}
	if f.statusErr != nil {
		return hermes.RunStatus{}, f.statusErr
	}
	st := f.status
	if len(f.statusSeq) > 0 {
		st = f.statusSeq[0]
		if len(f.statusSeq) > 1 {
			f.statusSeq = f.statusSeq[1:]
		}
	}
	if f.singleSlot && f.slotActive {
		switch st.Status {
		case "completed", "failed", "cancelled", "interrupted":
			f.slotActive = false // the terminalized run freed the slot
		}
	}
	return st, nil
}

// awaitCalls blocks until at least n calls are recorded and returns a copy.
func (f *fakeUpstream) awaitCalls(t *testing.T, n int) []fakeCall {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for {
		f.mu.Lock()
		got := len(f.calls)
		calls := slices.Clone(f.calls)
		f.mu.Unlock()
		if got >= n {
			return calls
		}
		if time.Now().After(deadline) {
			t.Fatalf("only %d upstream call(s) recorded, want >= %d: %+v", got, n, calls)
		}
		time.Sleep(2 * time.Millisecond)
	}
}

// assertNoMore fails on any call recorded after a settling window.
// callsSnapshot returns a locked copy of every recorded call.
func (f *fakeUpstream) callsSnapshot() []fakeCall {
	f.mu.Lock()
	defer f.mu.Unlock()
	return slices.Clone(f.calls)
}

func (f *fakeUpstream) assertNoMore(t *testing.T, window time.Duration, what string) {
	t.Helper()
	f.mu.Lock()
	base := len(f.calls)
	f.mu.Unlock()
	time.Sleep(window)
	f.mu.Lock()
	extra := slices.Clone(f.calls[base:])
	f.mu.Unlock()
	if len(extra) > 0 {
		t.Errorf("unexpected extra upstream calls (%s): %+v", what, extra)
	}
}

// ---------------------------------------------------------------- helpers

// modeCfg is the test config for one send mode (the base URL is never
// dialed: delivery goes through the fake upstream).
func modeCfg(mode SendMode) config.LLMConfig {
	cfg := enabledCfg("http://127.0.0.1:1")
	cfg.SendMode = string(mode)
	return cfg
}

// collectReplies subscribes an agent_reply collector to the bus.
func collectReplies(bus *events.Bus) chan events.Event {
	ch := make(chan events.Event, 16)
	bus.Subscribe(func(e events.Event) {
		if e.EventType == eventTypeAgentReply {
			select {
			case ch <- e:
			default:
			}
		}
	})
	return ch
}

func waitReply(t *testing.T, ch chan events.Event) events.Event {
	t.Helper()
	select {
	case e := <-ch:
		return e
	case <-time.After(5 * time.Second):
		t.Fatal("no agent_reply event arrived")
		return events.Event{}
	}
}

// assertNoReplies fails on any agent_reply still queued after a window.
func assertNoReplies(t *testing.T, ch chan events.Event, what string) {
	t.Helper()
	time.Sleep(100 * time.Millisecond)
	for {
		select {
		case e := <-ch:
			t.Errorf("unexpected agent_reply (%s): %+v", what, e)
		default:
			return
		}
	}
}

// awaitRecord blocks until the telemetry ring holds exactly n finished
// records and returns the first (Finish lands after the last upstream call,
// so tests must poll rather than read once).
func awaitRecord(t *testing.T, rec *telemetry.Recorder, n int) telemetry.Record {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for {
		snap := rec.Snapshot()
		if len(snap.Records) == n {
			return snap.Records[0]
		}
		if len(snap.Records) > n {
			t.Fatalf("telemetry ring holds %d record(s), want %d", len(snap.Records), n)
		}
		if time.Now().After(deadline) {
			t.Fatalf("telemetry ring holds %d record(s), want %d", len(snap.Records), n)
		}
		time.Sleep(2 * time.Millisecond)
	}
}

// awaitRunActive blocks until the open exchange tracks a live run.
func awaitRunActive(t *testing.T, s *PieceStreamer) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for {
		s.mu.Lock()
		active := s.ex != nil && s.ex.runActive
		s.mu.Unlock()
		if active {
			return
		}
		if time.Now().After(deadline) {
			t.Fatal("no run became active")
		}
		time.Sleep(2 * time.Millisecond)
	}
}

// exchangeOpen reports (under the mutex) whether an exchange is open.
func exchangeOpen(s *PieceStreamer) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.ex != nil
}

// awaitSentPrefix blocks until the open exchange's sentPrefixLen equals want
// and returns the observed value (for a clear failure message). It pins the
// delivery-layer bookkeeping the worker advances under its mutex after a
// successful delivery.
func awaitSentPrefix(t *testing.T, s *PieceStreamer, want int) int {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for {
		s.mu.Lock()
		got := 0
		if s.ex != nil {
			got = s.ex.sentPrefixLen
		}
		s.mu.Unlock()
		if got == want {
			return got
		}
		if time.Now().After(deadline) {
			t.Fatalf("sentPrefixLen = %d, want %d (the delivery layer double-counted the sent prefix)", got, want)
		}
		time.Sleep(2 * time.Millisecond)
	}
}

// ------------------------------------------------------------ pins

// The preambles, the final marker and the correction marker are
// EXACT bytes (the plan pins them); do not reflow.
func TestPinnedStrings(t *testing.T) {
	wantPreamble := "This is a live transcription stream. You will receive a series of user messages, each containing the confirmed (locked) words of the utterance so far — words a later correction might still change are never sent. Intermediate messages may be skipped or merged and are CUMULATIVE, not additive. The final message is marked [FINAL] and is the authoritative full transcript; it may revise earlier fragments. Act on the request as soon as the confirmed words make it unambiguous; otherwise wait for [FINAL]. Do not answer piecemeal. Messages sent mid-utterance exist for IMMEDIATE actions (switching lights etc.) — execute an unambiguous request as soon as it arrives, without waiting for [FINAL]. SPOKEN replies are reserved for the [FINAL] message. A message marked [EARLIER] is a request the user spoke BEFORE the most recent one and interrupted: act on it only if it still makes sense; if it conflicts with a newer request, the newer one wins and the [EARLIER] request must not undo it. A spoken reply to it stays optional and short. Wrap any text that should be spoken aloud by the voice client in [SAY]...[/SAY] blocks — ALWAYS close every block with [/SAY]. Text outside a block is never spoken: never emit log lines, status markers, fragments or commentary (no \"[LOG] …\" lines) — the voice client ignores everything outside a block. Keep spoken [SAY] text to one or two short sentences."
	if cumulativePreamble != wantPreamble {
		t.Errorf("cumulativePreamble drifted:\n got %q\nwant %q", cumulativePreamble, wantPreamble)
	}
	wantSayRule := "Wrap any text that should be spoken aloud by the voice client in [SAY]...[/SAY] blocks — ALWAYS close every block with [/SAY]. Text outside a block is never spoken: never emit log lines, status markers, fragments or commentary (no \"[LOG] …\" lines) — the voice client ignores everything outside a block. Keep spoken [SAY] text to one or two short sentences."
	if sayRulePreamble != wantSayRule {
		t.Errorf("sayRulePreamble drifted:\n got %q\nwant %q", sayRulePreamble, wantSayRule)
	}
	wantSteerStart := "This is a live transcription stream: the message carries the confirmed (locked) words of the utterance so far, and more messages will follow as the speaker continues. Messages sent mid-utterance exist for IMMEDIATE actions (switching lights etc.) — execute an unambiguous request as soon as it arrives. SPOKEN replies are reserved for the [FINAL] message. A message marked [EARLIER] is a request the user spoke BEFORE the most recent one and interrupted: act on it only if it still makes sense; if it conflicts with a newer request, the newer one wins and the [EARLIER] request must not undo it. A spoken reply to it stays optional and short. Wrap any text that should be spoken aloud by the voice client in [SAY]...[/SAY] blocks — ALWAYS close every block with [/SAY]. Text outside a block is never spoken: never emit log lines, status markers, fragments or commentary (no \"[LOG] …\" lines) — the voice client ignores everything outside a block. Keep spoken [SAY] text to one or two short sentences."
	if steerStartPreamble != wantSteerStart {
		t.Errorf("steerStartPreamble drifted:\n got %q\nwant %q", steerStartPreamble, wantSteerStart)
	}
	wantBatch := "This is the authoritative final transcript of the user's utterance. Execute the request in it. A message marked [EARLIER] is a request the user spoke BEFORE the most recent one and interrupted: act on it only if it still makes sense; if it conflicts with a newer request, the newer one wins and the [EARLIER] request must not undo it. A spoken reply to it stays optional and short. Wrap any text that should be spoken aloud by the voice client in [SAY]...[/SAY] blocks — ALWAYS close every block with [/SAY]. Text outside a block is never spoken: never emit log lines, status markers, fragments or commentary (no \"[LOG] …\" lines) — the voice client ignores everything outside a block. Keep spoken [SAY] text to one or two short sentences."
	if batchPreamble != wantBatch {
		t.Errorf("batchPreamble drifted:\n got %q\nwant %q", batchPreamble, wantBatch)
	}
	if streamFinalPrefix != "[FINAL] " {
		t.Errorf("final prefix = %q, want %q", streamFinalPrefix, "[FINAL] ")
	}
	if streamEarlierPrefix != "[EARLIER] " {
		t.Errorf("earlier prefix = %q, want %q", streamEarlierPrefix, "[EARLIER] ")
	}
	if correctionPrefix != "[correction] " {
		t.Errorf("correction prefix = %q, want %q", correctionPrefix, "[correction] ")
	}
	if eventTypeAgentReply != "agent_reply" {
		t.Errorf("agent reply event type = %q", eventTypeAgentReply)
	}
}

func TestSendModeResolveAndSwitch(t *testing.T) {
	for _, tc := range []struct {
		in   string
		want SendMode
	}{
		{"", ModeSteer}, // the pinned downstream default
		{"bogus", ModeSteer},
		{"batch", ModeBatch},
		{"steer", ModeSteer},
		{"cumulative", ModeCumulative},
	} {
		if got := resolveSendMode(tc.in); got != tc.want {
			t.Errorf("resolveSendMode(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}

	s := NewPieceStreamerUpstream(modeCfg(""), events.NewBus(), newFakeUpstream(), nil)
	if got := s.Mode(); got != ModeSteer {
		t.Errorf("Mode() = %q, want steer (empty config resolves to steer)", got)
	}
	s.SetMode(ModeBatch)
	if got := s.Mode(); got != ModeBatch {
		t.Errorf("Mode() = %q after SetMode(batch)", got)
	}
	s.SetMode("turbo") // invalid: ignored
	if got := s.Mode(); got != ModeBatch {
		t.Errorf("Mode() = %q after invalid SetMode, want batch (unchanged)", got)
	}
	s.SetMode(ModeCumulative)
	if got := s.Mode(); got != ModeCumulative {
		t.Errorf("Mode() = %q after SetMode(cumulative)", got)
	}
}

// ------------------------------------------------------------------ batch

// batch: piece signals send NOTHING (the signal is still consumed); the
// close is ONE run with the transcript folded into the batchPreamble
// framing; the reply surfaces as one agent_reply event (12-key contract,
// Metadata {}); telemetry marks land on the finished record.
func TestStreamerMode_Batch(t *testing.T) {
	up := newFakeUpstream()
	// Batch delivers a RUN on the session: the reply comes from the polled
	// run's terminal output (finalizeRunOutcome publishes it).
	up.status = hermes.RunStatus{Status: "completed", Output: "turned on the light"}
	bus := events.NewBus()
	replies := collectReplies(bus)
	rec := telemetry.NewRecorder()
	s := NewPieceStreamerUpstream(modeCfg(ModeBatch), bus, up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.OnPartial("turn the living room light")
	s.OnPartial("turn the living room light on now")
	s.OnPartial("turn the living room light on now please")

	// The third snapshot locks [turn the living room] but batch sends
	// NOTHING for it — and the signal is consumed (dirty cleared).
	up.assertNoMore(t, 150*time.Millisecond, "batch pieces must send nothing")
	deadline := time.Now().Add(2 * time.Second)
	for {
		s.mu.Lock()
		dirty := s.ex != nil && s.ex.dirty
		s.mu.Unlock()
		if !dirty {
			break
		}
		if time.Now().After(deadline) {
			t.Error("batch piece signal was not consumed (exchange still dirty)")
			break
		}
		time.Sleep(2 * time.Millisecond)
	}

	transcript := "turn the living room light on now please"
	bus.Publish(speechEvent(transcript))

	calls := up.awaitCalls(t, 1)
	if calls[0].kind != "start" || calls[0].text != batchPreamble+"\n\n"+transcript {
		t.Errorf("batch close = %+v, want ONE start run [%q] on the session", calls[0], batchPreamble+"\n\n"+transcript)
	}
	for _, c := range up.callsSnapshot() {
		if c.kind == "chat" {
			t.Errorf("batch mode must not call /chat/completions: %+v", c)
		}
	}
	up.assertNoMore(t, 150*time.Millisecond, "batch sends exactly one run + its finalize poll")

	e := waitReply(t, replies)
	if e.EventType != eventTypeAgentReply || e.DeviceID != "dev1" {
		t.Errorf("event = %+v, want agent_reply on dev1", e)
	}
	if e.Transcription == nil || *e.Transcription != "turned on the light" {
		t.Errorf("transcription = %v, want the reply text", e.Transcription)
	}
	raw, err := json.Marshal(e)
	if err != nil {
		t.Fatalf("marshal agent_reply: %v", err)
	}
	var keys map[string]json.RawMessage
	if err := json.Unmarshal(raw, &keys); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if len(keys) != 12 {
		t.Errorf("agent_reply marshalled to %d keys, want the 12-key contract", len(keys))
	}
	if _, ok := keys["metadata"]; !ok || string(keys["metadata"]) != "{}" {
		t.Errorf("metadata = %s, want {}", keys["metadata"])
	}
	assertNoReplies(t, replies, "one reply per terminal output")

	st := s.Status()
	if st.PiecesSent != 0 || st.FinalsSent != 1 || st.Replies != 1 {
		t.Errorf("status = %+v, want 0 pieces + 1 final + 1 reply", st)
	}

	r := awaitRecord(t, rec, 1)
	if r.Mode != "batch" || r.Device != "dev1" || r.Outcome != "completed" {
		t.Errorf("record = %+v, want batch/dev1/completed", r)
	}
	if r.Sends != 1 || r.Runs != 1 || r.Steers != 0 || r.Corrections != 0 {
		t.Errorf("counters = %+v, want sends 1, runs 1, steers/corrections 0", r)
	}
	if r.FirstLockedMS < 0 || r.FirstSendMS < 0 || r.FirstOutputMS < 0 || r.TotalLatencyMS < 0 {
		t.Errorf("telemetry marks missing: %+v", r)
	}
	if r.ApproxInputChars != len(transcript) {
		t.Errorf("ApproxInputChars = %d, want %d (the raw transcript length)", r.ApproxInputChars, len(transcript))
	}
}

// A failed batch run-creating start finishes the record "failed" and
// publishes no reply.
func TestStreamerMode_BatchErrorFinishesFailed(t *testing.T) {
	up := newFakeUpstream()
	up.startErr = errors.New("gateway 500")
	rec := telemetry.NewRecorder()
	s := NewPieceStreamerUpstream(modeCfg(ModeBatch), events.NewBus(), up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	s.OnPartial("a b c d e")
	s.OnPartial("a b c d e f g")
	s.onEvent(speechEvent("a b c d e f g"))

	up.awaitCalls(t, 1)
	r := awaitRecord(t, rec, 1)
	if r.Outcome != "failed" {
		t.Errorf("Outcome = %q, want failed", r.Outcome)
	}
	if n := s.Status().Replies; n != 0 {
		t.Errorf("Replies = %d, want 0 on error", n)
	}
}

// The batch 409 path (reviewer-suggested pin): the first run-creating POST
// is a DEFINITE rejection (ErrRunConflict — no run created); EXACTLY ONE
// replacement starts carrying the SAME folded input (batchPreamble + the
// transcript — identical bytes to the original), is polled, and its terminal
// output surfaces. The llm_send "final" event carries the folded input.
func TestStreamerMode_Batch409ReplacementSameInput(t *testing.T) {
	up := newFakeUpstream()
	up.startErrSeq = []error{hermes.ErrRunConflict, nil}
	up.status = hermes.RunStatus{Status: "completed", Output: "turned on the light"}
	bus := events.NewBus()
	replies := collectReplies(bus)
	sends := collectLLMSends(bus)
	rec := telemetry.NewRecorder()
	s := NewPieceStreamerUpstream(modeCfg(ModeBatch), bus, up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	transcript := "turn the living room light on now please"
	bus.Publish(speechEvent(transcript))

	wantInput := batchPreamble + "\n\n" + transcript
	// start(409), start(replacement — SAME input), get(poll of it).
	calls := up.awaitCalls(t, 3)
	if calls[0].kind != "start" || calls[0].text != wantInput {
		t.Fatalf("first start = %+v, want StartRun(%q)", calls[0], wantInput)
	}
	if calls[1].kind != "start" || calls[1].text != wantInput {
		t.Errorf("replacement = %+v, want StartRun(%q) — the SAME folded input, exactly once", calls[1], wantInput)
	}
	if calls[2].kind != "get" || calls[2].run != "run-1" {
		t.Errorf("third call = %+v, want GetRun(run-1) — the accepted replacement is polled", calls[2])
	}
	e := waitSend(t, sends, "the batch final llm_send")
	assertSendEvent(t, e, llmSendKindFinal, wantInput, "dev1")
	r := waitReply(t, replies)
	if r.Transcription == nil || *r.Transcription != "turned on the light" {
		t.Errorf("agent reply = %v, want the polled run output", r.Transcription)
	}
	rr := awaitRecord(t, rec, 1)
	if rr.Outcome != "completed" || rr.Runs != 1 || rr.Sends != 1 {
		t.Errorf("record = %+v, want completed with runs 1, sends 1 (the close counts once)", rr)
	}
	if rr.ApproxInputChars != len(transcript) {
		t.Errorf("ApproxInputChars = %d, want %d (the RAW transcript length)", rr.ApproxInputChars, len(transcript))
	}
	up.assertNoMore(t, 150*time.Millisecond, "no further POSTs after the accepted replacement")
}

// The batch 409 path, second rejection: a replacement rejected again gets
// NO further replacement — the exchange is suppressed ("failed", no blind
// retry — doc §6) and no further POST follows.
func TestStreamerMode_Batch409SecondRejectionSuppresses(t *testing.T) {
	up := newFakeUpstream()
	up.startErrSeq = []error{hermes.ErrRunConflict, hermes.ErrRunConflict}
	rec := telemetry.NewRecorder()
	bus := events.NewBus()
	s := NewPieceStreamerUpstream(modeCfg(ModeBatch), bus, up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	s.onEvent(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	transcript := "turn the living room light on now please"
	s.onEvent(speechEvent(transcript))

	wantInput := batchPreamble + "\n\n" + transcript
	calls := up.awaitCalls(t, 2)
	if calls[0].kind != "start" || calls[0].text != wantInput {
		t.Fatalf("first start = %+v, want StartRun(%q)", calls[0], wantInput)
	}
	if calls[1].kind != "start" || calls[1].text != wantInput {
		t.Errorf("replacement = %+v, want the SAME folded input, exactly once", calls[1])
	}
	r := awaitRecord(t, rec, 1)
	if r.Outcome != "failed" {
		t.Errorf("Outcome = %q, want failed (the second rejection suppresses the exchange)", r.Outcome)
	}
	up.assertNoMore(t, 150*time.Millisecond, "the second rejection suppresses — no further POSTs")
}

// ------------------------------------------------------------------ cumulative

// cumulative: every throttled release STARTS A RUN carrying the FULL
// cumulative locked text (the session-opening run folds in the pinned
// preamble); the worker polls each run to its terminal state BEFORE the
// next send — the call sequence start,get,start proves the serialization —
// and the "[FINAL] <transcript>" close is the last run. Every non-empty
// run output surfaces as one agent_reply event. The telemetry record
// counts every run-creating send and every started run.
func TestStreamerMode_Cumulative(t *testing.T) {
	gate := make(chan struct{})
	up := newFakeUpstream()
	up.gate = gate
	up.status = hermes.RunStatus{Status: "completed", Output: "ack"}
	bus := events.NewBus()
	replies := collectReplies(bus)
	rec := telemetry.NewRecorder()
	s := NewPieceStreamerUpstream(modeCfg(ModeCumulative), bus, up, rec)
	s.Start()
	// Stop cancels any still-gated call on failure paths; the gate is closed
	// exactly once by the test body.
	t.Cleanup(s.Stop)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})

	// Gate the first run so the second release queues behind it.
	s.OnPartial("x. b c d")
	s.OnPartial("x. b c d e") // locks [x.] → release 1
	calls := up.awaitCalls(t, 1)
	if calls[0].kind != "start" || calls[0].text != cumulativePreamble+"\n\nx." {
		t.Fatalf("piece 1 = %+v, want StartRun(%q)", calls[0], cumulativePreamble+"\n\nx.")
	}

	// While in flight: the throttle holds one snapshot, then releases
	// [x. b c d].
	s.OnPartial("x. b c d e f. g.")
	s.OnPartial("x. b c d e f. g. h. i. j.")

	close(gate) // the worker drains the merged piece

	// start1 → get1 (the terminal poll, INSIDE the first delivery) → start2:
	// the second run-creating send only happens once the first run reached
	// its terminal state — the serialization the one-active-run rule needs.
	calls = up.awaitCalls(t, 3)
	for i, want := range []struct{ kind, text string }{
		{"start", cumulativePreamble + "\n\nx."},
		{"get", ""},
		{"start", "x. b c d"},
	} {
		if calls[i].kind != want.kind || (want.text != "" && calls[i].text != want.text) {
			t.Errorf("call %d = %+v, want kind %q text %q", i, calls[i], want.kind, want.text)
		}
	}

	// Then the authoritative close: the "[FINAL] …" run on the same
	// exchange, polled like every other delivery.
	transcript := "x. b c d e f. g. h. i. j."
	bus.Publish(speechEvent(transcript))

	calls = up.awaitCalls(t, 5)
	if calls[4].kind != "start" || calls[4].text != FinalInput(transcript) {
		t.Errorf("close = %+v, want StartRun(%q)", calls[4], FinalInput(transcript))
	}
	calls = up.awaitCalls(t, 6)
	if calls[5].kind != "get" {
		t.Errorf("close poll = %+v, want get", calls[5])
	}
	up.assertNoMore(t, 150*time.Millisecond, "cumulative sends run,poll per delivery only")

	// Every run's output surfaces.
	for i := 0; i < 3; i++ {
		e := waitReply(t, replies)
		if e.Transcription == nil || *e.Transcription != "ack" {
			t.Errorf("reply %d = %v, want %q", i, e.Transcription, "ack")
		}
	}
	assertNoReplies(t, replies, "one reply per run")

	// Status + telemetry: two piece attempts, one final, three runs, one
	// record finished "completed" with the first output stamped.
	st := s.Status()
	if st.PiecesSent != 2 || st.FinalsSent != 1 || st.Replies != 3 {
		t.Errorf("status = %+v, want PiecesSent 2, FinalsSent 1, Replies 3", st)
	}
	r := awaitRecord(t, rec, 1)
	if r.Outcome != "completed" || r.Sends != 3 || r.Runs != 3 || r.FirstOutputMS < 0 {
		t.Errorf("record = %+v, want completed with sends 3, runs 3, FirstOutputMS stamped", r)
	}
}

// -------------------------------------------------------------------- steer

// steer: the FIRST release starts a run with the joined locked words; a
// LATER release steers the DELTA (never a full repeat); the finalize of a
// clean active run steers the [FINAL]-marked authoritative close, then
// polls the run to its terminal state and surfaces its output as the agent
// reply (FirstOutputMS/TotalLatencyMS stamped).
func TestStreamerMode_Steer_StartThenDeltaThenFinalPollsOutput(t *testing.T) {
	gate := make(chan struct{})
	up := newFakeUpstream()
	up.gate = gate
	up.setStatusSeq([]hermes.RunStatus{
		{Status: "running"}, // pre-close check: the run is LIVE
		{Status: "completed", Output: "the agent reply"}, // the poll's terminal output
	})
	bus := events.NewBus()
	replies := collectReplies(bus)
	rec := telemetry.NewRecorder()
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.OnPartial("x. b c d")
	s.OnPartial("x. b c d e") // locks [x.] → first release
	calls := up.awaitCalls(t, 1)
	if calls[0].kind != "start" || calls[0].text != steerStartPreamble+"\n\nx." {
		t.Fatalf("first release = %+v, want StartRun(%q)", calls[0], steerStartPreamble+"\n\nx.")
	}

	s.OnPartial("x. b c d e f. g.")
	s.OnPartial("x. b c d e f. g. h. i. j.") // locks [x. b c d] → delta release
	close(gate)

	calls = up.awaitCalls(t, 2)
	if calls[1].kind != "steer" || calls[1].run != "run-1" || calls[1].text != "b c d" {
		t.Errorf("second release = %+v, want Steer(run-1, %q) — the delta, not a repeat", calls[1], "b c d")
	}

	// Clean active run at finalize: the [FINAL]-marked close steers into
	// the run (the marker the preamble reserves spoken replies for), then
	// the run is polled and its terminal output surfaces as the agent reply.
	wantClose := FinalInput("x. b c d e f. g. h. i. j.")
	bus.Publish(speechEvent("x. b c d e f. g. h. i. j."))
	calls = up.awaitCalls(t, 5) // + get(pre-close freshness check)
	if calls[2].kind != "get" {
		t.Fatalf("close check = %+v, want GetRun(run-1) — the freshness probe", calls[2])
	}
	if calls[3].kind != "steer" || calls[3].run != "run-1" || calls[3].text != wantClose {
		t.Fatalf("finalize close = %+v, want Steer(run-1, %q)", calls[3], wantClose)
	}
	if calls[4].kind != "get" || calls[4].run != "run-1" {
		t.Errorf("finalize poll = %+v, want GetRun(run-1)", calls[4])
	}
	e := waitReply(t, replies)
	if e.Transcription == nil || *e.Transcription != "the agent reply" || e.DeviceID != "dev1" {
		t.Errorf("finalized run output = %+v, want agent_reply %q on dev1", e, "the agent reply")
	}
	up.assertNoMore(t, 150*time.Millisecond, "the finalized run is polled once and content-sent only the [FINAL] close")

	st := s.Status()
	if st.PiecesSent != 2 || st.FinalsSent != 1 || st.Replies != 1 {
		t.Errorf("status = %+v, want 2 pieces + 1 final + 1 reply", st)
	}
	r := awaitRecord(t, rec, 1)
	if r.Mode != "steer" || r.Device != "dev1" || r.Outcome != "completed" {
		t.Errorf("record = %+v, want steer/dev1/completed", r)
	}
	if r.Runs != 1 || r.Steers != 2 || r.Sends != 3 || r.Corrections != 0 {
		t.Errorf("counters = %+v, want runs 1, steers 2, sends 3, corrections 0", r)
	}
	if r.FirstOutputMS < 0 || r.TotalLatencyMS < 0 {
		t.Errorf("telemetry marks missing: %+v", r)
	}
}

// steer + rollback: the truncation rollback marks the exchange and bumps the
// corrections counter; the next release steers the FULL corrected committed
// text with the [correction] marker; the finalize of a rolled-back exchange
// steers the authoritative final transcript as the [FINAL]-marked close.
func TestStreamerMode_Steer_RollbackCorrection(t *testing.T) {
	gate := make(chan struct{})
	up := newFakeUpstream()
	up.gate = gate
	up.setStatusSeq([]hermes.RunStatus{
		{Status: "running"},   // pre-close check: the run is LIVE
		{Status: "completed"}, // the poll's terminal state (empty output)
	})
	rec := telemetry.NewRecorder()
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), events.NewBus(), up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	s.OnPartial("a b c d")
	s.OnPartial("a b c d e")       // [a] confirmed, held (delta 1)
	s.OnPartial("a b c d e f g")   // [a b] confirmed, held (delta 2)
	s.OnPartial("a b c d e f g h") // [a b c d] delta 4 → first release
	calls := up.awaitCalls(t, 1)
	if calls[0].kind != "start" || calls[0].text != steerStartPreamble+"\n\na b c d" {
		t.Fatalf("first release = %+v, want StartRun(%q)", calls[0], steerStartPreamble+"\n\na b c d")
	}

	// The snapshot revises LOCKED word "c"→"x" (finding 5: a revision in
	// the speculative tail alone no longer rolls back): committed [a b c d]
	// is no longer a word-level prefix of the snapshot → confirmed collapses
	// to [] (margin 0) → rollback to [] with the warn. The re-lock past the
	// truncation releases the [correction] steer.
	s.OnPartial("a b x d e f g h")
	s.OnPartial("a b x d e f g h i") // re-locks [a b x d e] → release

	close(gate)

	calls = up.awaitCalls(t, 2)
	if calls[1].kind != "steer" || calls[1].run != "run-1" || calls[1].text != "[correction] a b x d e" {
		t.Errorf("correction delivery = %+v, want Steer(run-1, %q)", calls[1], "[correction] a b x d e")
	}

	// The finalize of a rolled-back exchange steers the [FINAL]-marked
	// authoritative text, THEN polls the run so its terminal output is
	// surfaced like every branch that ends with a live run.
	finalText := "the corrected words"
	s.onEvent(speechEvent(finalText))
	calls = up.awaitCalls(t, 5) // + get(pre-close freshness check)
	want := FinalInput(finalText)
	if calls[2].kind != "get" {
		t.Errorf("close check = %+v, want GetRun(run-1)", calls[2])
	}
	if calls[3].kind != "steer" || calls[3].text != want {
		t.Errorf("finalize close = %+v, want Steer(%q)", calls[3], want)
	}
	if calls[4].kind != "get" || calls[4].run != "run-1" {
		t.Errorf("post-correction poll = %+v, want GetRun(run-1)", calls[4])
	}
	up.assertNoMore(t, 150*time.Millisecond, "no further deliveries")

	r := awaitRecord(t, rec, 1)
	if r.Corrections != 1 {
		t.Errorf("Corrections = %d, want 1 (the rollback count)", r.Corrections)
	}
	if r.Runs != 1 || r.Steers != 2 || r.Sends != 3 || r.Outcome != "completed" {
		t.Errorf("record = %+v, want runs 1, steers 2, sends 3, completed", r)
	}
}

// Regression pin (defect 1): a rollback-correction steer followed by a later
// delta steer must steer the EXACT undelivered words — no gaps, no double-
// send. The correction re-delivers the full corrected committed text, so a
// successful steer must advance sentPrefixLen exactly once (to len(committed)):
// pre-advancing it under the lock AND letting doSteer advance it again would
// leave the prefix at ~2x the truth, and the next delta would under-report
// (locked words never reaching the run mid-exchange).
func TestStreamerMode_Steer_RollbackCorrectionThenDeltaSteersExactUndelivered(t *testing.T) {
	up := newFakeUpstream()
	rec := telemetry.NewRecorder()
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), events.NewBus(), up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	// Lock [a b c d] → StartRun.
	s.OnPartial("a b c d")
	s.OnPartial("a b c d e")
	s.OnPartial("a b c d e f g")
	s.OnPartial("a b c d e f g h")
	calls := up.awaitCalls(t, 1)
	if calls[0].kind != "start" || calls[0].text != steerStartPreamble+"\n\na b c d" {
		t.Fatalf("first release = %+v, want StartRun(%q)", calls[0], steerStartPreamble+"\n\na b c d")
	}
	awaitRunActive(t, s)

	// A snapshot revising LOCKED word "c"→"x" (finding 5: a speculative-
	// tail revision alone no longer rolls back) rolls the exchange back to
	// []; the re-lock past the truncation releases the [correction] steer
	// carrying the FULL corrected committed text [a b x d e].
	s.OnPartial("a b x d e f g h")   // rolls back to []
	s.OnPartial("a b x d e f g h i") // re-locks [a b x d e] → correction steer
	calls = up.awaitCalls(t, 2)
	if calls[1].kind != "steer" || calls[1].text != correctionPrefix+"a b x d e" {
		t.Fatalf("correction = %+v, want Steer(%q)", calls[1], correctionPrefix+"a b x d e")
	}

	// The correction covers all 5 committed words: one successful steer must
	// leave sentPrefixLen at exactly 5 — advanced ONCE by doSteer's success
	// path, never pre-advanced under the lock as well.
	awaitSentPrefix(t, s, 5)

	// Two more snapshots lock the revision's words past the correction. The
	// next release must steer exactly the undelivered words "f g h i x1" —
	// not nothing (the double-advanced prefix clamps the delta to zero →
	// gap) and not a repeat of the corrected prefix.
	s.OnPartial("a b x d e f g h i x1 y1 z1 w1")
	s.OnPartial("a b x d e f g h i x1 y1 z1 w1 v1")
	calls = up.awaitCalls(t, 3)
	if calls[2].kind != "steer" || calls[2].text != "f g h i x1" {
		t.Errorf("delta after correction = %+v, want Steer(%q) — the exact undelivered words, no gaps, no double-send", calls[2], "f g h i x1")
	}
	up.assertNoMore(t, 150*time.Millisecond, "no further deliveries")
}

// steer + 409: the steered text is re-delivered ONCE as a new run (same
// session — the client owns it), the terminal run's output surfaces as one
// agent_reply, and the rejected steer does NOT count.
func TestStreamerMode_Steer_409StartsNewRun(t *testing.T) {
	gate := make(chan struct{})
	up := newFakeUpstream()
	up.gate = gate
	up.steer409 = true
	up.setStatusSeq([]hermes.RunStatus{
		{Status: "completed", Output: "done thing"},   // piece 409: the dead run's payload
		{Status: "running"},                           // pre-close check: the replacement is LIVE
		{Status: "completed"},                         // close 409: dead replacement, empty output
		{Status: "completed", Output: "close answer"}, // the second replacement's terminal output
	})
	bus := events.NewBus()
	replies := collectReplies(bus)
	rec := telemetry.NewRecorder()
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.OnPartial("w1 w2 w3 w4")
	s.OnPartial("w1 w2 w3 w4 w5")
	s.OnPartial("w1 w2 w3 w4 w5 w6")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7") // locks [w1 w2 w3] → StartRun
	calls := up.awaitCalls(t, 1)
	if calls[0].kind != "start" || calls[0].text != steerStartPreamble+"\n\nw1 w2 w3" {
		t.Fatalf("first release = %+v, want StartRun(%q)", calls[0], steerStartPreamble+"\n\nw1 w2 w3")
	}

	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10") // locks [w1..w6] → delta release
	close(gate)

	// start, steer(409), get, start(replay).
	calls = up.awaitCalls(t, 4)
	if calls[1].kind != "steer" || calls[1].run != "run-1" || calls[1].text != "w4 w5 w6" {
		t.Fatalf("steer = %+v, want Steer(run-1, %q)", calls[1], "w4 w5 w6")
	}
	if calls[2].kind != "get" || calls[2].run != "run-1" {
		t.Errorf("409 handling = %+v, want GetRun(run-1)", calls[2])
	}
	if calls[3].kind != "start" || calls[3].text != "w4 w5 w6" {
		t.Errorf("new run = %+v, want StartRun(%q) — the 409'd text, exactly once", calls[3], "w4 w5 w6")
	}
	up.assertNoMore(t, 150*time.Millisecond, "the run-creating POST is never blind-retried")

	e := waitReply(t, replies)
	if e.Transcription == nil || *e.Transcription != "done thing" || e.DeviceID != "dev1" {
		t.Errorf("409 terminal output = %+v, want agent_reply %q on dev1", e, "done thing")
	}
	assertNoReplies(t, replies, "one reply per terminal output")

	// The piece-level 409 does NOT finish the record (the replacement run
	// keeps the exchange open); the close is what finishes it — the
	// [FINAL]-marked close steer 409s too (the script is still on), the
	// dead replacement's terminal payload surfaces, ONE replacement run
	// carries the [FINAL] text and is polled; the outcome completed marks
	// the record.
	bus.Publish(speechEvent("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10"))

	r := awaitRecord(t, rec, 1)
	if r.Runs != 3 || r.Steers != 0 || r.Sends != 5 || r.Outcome != "completed" {
		t.Errorf("record = %+v, want runs 3, steers 0 (rejected), sends 5, completed", r)
	}
}

// steer + 409 + pending_steer: a steer that landed right as the run finished
// is preserved in the terminal payload and MUST be replayed as the new run's
// input (doc §4.2), counted as a run.
func TestStreamerMode_Steer_409ReplaysPendingSteer(t *testing.T) {
	up := newFakeUpstream()
	up.steer409 = true
	up.startID = "run-2"
	up.setStatusSeq([]hermes.RunStatus{
		{Status: "completed", PendingSteer: "late steer text"}, // piece 409: preserved steer
		{Status: "running"}, // pre-close check: LIVE
		{Status: "completed", PendingSteer: "late steer text"}, // close 409: preserved steer
	})
	rec := telemetry.NewRecorder()
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), events.NewBus(), up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	s.OnPartial("w1 w2 w3 w4")
	s.OnPartial("w1 w2 w3 w4 w5")
	s.OnPartial("w1 w2 w3 w4 w5 w6")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7")
	up.awaitCalls(t, 1)
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10")

	calls := up.awaitCalls(t, 4)
	if calls[3].kind != "start" || calls[3].text != "late steer text" {
		t.Errorf("new run = %+v, want StartRun(%q) — the pending_steer replay", calls[3], "late steer text")
	}
	// The piece-level 409 does NOT finish the record (the replacement run
	// keeps the exchange open). The close: the 409'd words are STILL owed
	// (the replacement's input was the pending_steer, not the delta), so
	// the finalize close steers the FULL [FINAL]-marked authoritative
	// transcript — nothing counted is dropped — which 409s too (the script
	// is still on) and starts one more replacement.
	transcript := "w1 w2 w3 w4 w5 w6 w7 w8 w9 w10"
	s.onEvent(speechEvent(transcript))
	calls = up.awaitCalls(t, 9) // + get(pre-close check) + get(409 status probe)
	wantClose := FinalInput(transcript)
	if calls[4].kind != "get" {
		t.Errorf("close check = %+v, want GetRun — the freshness probe", calls[4])
	}
	if calls[5].kind != "steer" || calls[5].run != "run-2" || calls[5].text != wantClose {
		t.Errorf("finalize close = %+v, want Steer(run-2, %q) — the owed words ride the authoritative transcript", calls[5], wantClose)
	}
	if calls[6].kind != "get" {
		t.Errorf("409 handling = %+v, want GetRun", calls[6])
	}
	// The TERMINAL replacement always carries the authoritative close text,
	// never the gateway-preserved pending steer: the close subsumes the
	// delta's words, and a raw-delta replacement would start the new run
	// with no [FINAL] — the agent keeps waiting for a close that was
	// already delivered (field failure 2026-12-16T18:00Z).
	if calls[7].kind != "start" || calls[7].text != wantClose {
		t.Errorf("second replacement = %+v, want StartRun(%q) — the authoritative close text, exactly once", calls[7], wantClose)
	}
	r := awaitRecord(t, rec, 1)
	if r.Runs != 3 {
		t.Errorf("Runs = %d, want 3 (initial + both replays)", r.Runs)
	}
	if r.Steers != 0 {
		t.Errorf("Steers = %d, want 0 (the 409'd steers were rejected)", r.Steers)
	}
	if r.Outcome != "completed" {
		t.Errorf("Outcome = %q, want completed", r.Outcome)
	}
}

// 409 + pending_steer accounting: the server REPLACED the replacement's
// input with the preserved pending steer, so the 409'd delta words were
// never delivered — sentPrefixLen must NOT count them. The next release
// re-deltas them (plus the new locked words) into the replacement run: no
// counted word is dropped, none is sent twice.
func TestStreamerMode_Steer_409PendingSteerReplayKeepsDeltaOwed(t *testing.T) {
	up := newFakeUpstream()
	up.steer409 = true
	up.startID = "run-2"
	up.status = hermes.RunStatus{Status: "completed", PendingSteer: "late steer text"}
	rec := telemetry.NewRecorder()
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), events.NewBus(), up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	s.OnPartial("w1 w2 w3 w4")
	s.OnPartial("w1 w2 w3 w4 w5")
	s.OnPartial("w1 w2 w3 w4 w5 w6")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7") // locks [w1 w2 w3] → StartRun
	up.awaitCalls(t, 1)
	awaitRunActive(t, s)

	// Delta steer → 409 → GetRun(pending_steer) → replacement whose input
	// is the preserved steer (the 409'd words are replaced, not delivered).
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10")
	calls := up.awaitCalls(t, 4)
	if calls[1].kind != "steer" || calls[1].text != "w4 w5 w6" {
		t.Fatalf("steer = %+v, want Steer(%q)", calls[1], "w4 w5 w6")
	}
	if calls[3].kind != "start" || calls[3].text != "late steer text" {
		t.Fatalf("replacement = %+v, want StartRun(%q) — the pending_steer replay", calls[3], "late steer text")
	}

	// The 409'd words stay undelivered: the sent prefix is still 3.
	awaitSentPrefix(t, s, 3)
	up.setSteer409(false)

	// Three more snapshots lock [w1..w9]: the next release re-deltas the
	// owed words PLUS the new ones into the replacement run.
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12 w13")
	calls = up.awaitCalls(t, 5)
	if calls[4].kind != "steer" || calls[4].run != "run-2" || calls[4].text != "w4 w5 w6 w7 w8 w9" {
		t.Errorf("re-delta = %+v, want Steer(run-2, %q) — the owed 409'd words plus the new ones",
			calls[4], "w4 w5 w6 w7 w8 w9")
	}
	awaitSentPrefix(t, s, 9)
	up.assertNoMore(t, 150*time.Millisecond, "no further deliveries")
}

// Regression pin (defect 2): a PIECE-level steer that gets a 409 whose
// GetRun answers a terminal status must NOT finish the telemetry record —
// the replacement run keeps the exchange OPEN, and the record must land
// exactly once, at the close, with the complete counters. Finishing early
// (telemetry.Finish appends a value copy and is idempotent) would seal the
// record with truncated counters and make the eventual finalize Finish a
// no-op.
func TestStreamerMode_Steer_409TerminalMidExchangeKeepsRecordOpen(t *testing.T) {
	up := newFakeUpstream()
	up.steer409 = true
	up.setStatusSeq([]hermes.RunStatus{
		{Status: "completed", Output: "done thing"}, // piece 409 #1: dead run's payload
		{Status: "completed", Output: "done thing"}, // piece 409 #2: dead run's payload
		{Status: "running"},                         // pre-close check: the replacement is LIVE
		{Status: "completed", Output: "done thing"}, // close 409: dead run's payload
		{Status: "completed", Output: "done thing"}, // the final replacement's terminal output
	})
	bus := events.NewBus()
	replies := collectReplies(bus)
	rec := telemetry.NewRecorder()
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.OnPartial("w1 w2 w3 w4")
	s.OnPartial("w1 w2 w3 w4 w5")
	s.OnPartial("w1 w2 w3 w4 w5 w6")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7") // locks [w1 w2 w3] → StartRun
	calls := up.awaitCalls(t, 1)
	if calls[0].kind != "start" || calls[0].text != steerStartPreamble+"\n\nw1 w2 w3" {
		t.Fatalf("first release = %+v, want StartRun(%q)", calls[0], steerStartPreamble+"\n\nw1 w2 w3")
	}
	awaitRunActive(t, s)

	// Delta steer → 409 → GetRun(completed, output) → replacement run. The
	// terminal payload surfaces as one agent_reply; the exchange stays open.
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10") // locks [w1..w6] → delta steer → 409
	calls = up.awaitCalls(t, 4)
	if calls[1].kind != "steer" || calls[2].kind != "get" || calls[3].kind != "start" {
		t.Fatalf("409 sequence = %+v, want steer(409), get, start", calls)
	}
	e := waitReply(t, replies)
	if e.Transcription == nil || *e.Transcription != "done thing" {
		t.Errorf("terminal output = %+v, want agent_reply %q", e, "done thing")
	}
	assertNoReplies(t, replies, "one reply per terminal output")

	// The record must NOT be in the ring yet: the exchange is still open and
	// the replacement run continues it.
	time.Sleep(150 * time.Millisecond)
	if n := len(rec.Snapshot().Records); n != 0 {
		t.Fatalf("telemetry ring holds %d record(s) after a mid-exchange 409, want 0 — Finish belongs at the close, not at the 409", n)
	}

	// The exchange continues on the replacement run: a second delta round
	// (also 409 → replacement), then the close. Every action stays on the
	// SAME record.
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12 w13") // locks [w1..w9] → delta → 409 → replacement
	calls = up.awaitCalls(t, 7)
	if calls[4].kind != "steer" || calls[4].text != "w7 w8 w9" || calls[6].kind != "start" {
		t.Errorf("second 409 round = %+v, want Steer(%q) then a replacement run", calls[4:7], "w7 w8 w9")
	}

	// The close: the [FINAL]-marked close steer 409s too (the script is
	// still on), the dead run's payload surfaces, ONE replacement carries
	// the [FINAL] text and is polled; the record finishes exactly once,
	// with the complete counters.
	bus.Publish(speechEvent("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12 w13"))
	r := awaitRecord(t, rec, 1)
	if r.Outcome != "completed" {
		t.Errorf("Outcome = %q, want completed", r.Outcome)
	}
	if r.Runs != 4 || r.Steers != 0 || r.Sends != 7 || r.Corrections != 0 {
		t.Errorf("record = %+v, want runs 4, steers 0 (all rejected), sends 7, corrections 0 — complete counters on ONE record", r)
	}
	if r.FirstOutputMS < 0 {
		t.Errorf("FirstOutputMS = %d, want the terminal output stamped", r.FirstOutputMS)
	}
}

// steer + 409 + GetRun error: the run state is unknown, so NO new run is
// started (never blind-retry) and the run flag clears; the next release
// starts fresh with the still-undelivered words.
func TestStreamerMode_Steer_409GetRunErrorStartsFreshLater(t *testing.T) {
	up := newFakeUpstream()
	up.steer409 = true
	up.statusErr = errors.New("gateway unreachable")
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), events.NewBus(), up, nil)
	s.Start()
	t.Cleanup(s.Stop)

	s.OnPartial("w1 w2 w3 w4")
	s.OnPartial("w1 w2 w3 w4 w5")
	s.OnPartial("w1 w2 w3 w4 w5 w6")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7")
	up.awaitCalls(t, 1)
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10")

	calls := up.awaitCalls(t, 3) // start, steer(409), get
	if calls[2].kind != "get" {
		t.Fatalf("third call = %+v, want GetRun", calls[2])
	}
	up.assertNoMore(t, 150*time.Millisecond, "no new run on an unknown status")

	// The next releases start a FRESH run with the undelivered words.
	// committed is [w1..w6] (the 409'd steer never advanced sentPrefixLen);
	// three more snapshots re-lock past it and release the delta.
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12 w13")
	calls = up.awaitCalls(t, 4)
	if calls[3].kind != "start" || calls[3].text != steerStartPreamble+"\n\nw4 w5 w6 w7 w8 w9" {
		t.Errorf("fresh run = %+v, want StartRun(%q)", calls[3], steerStartPreamble+"\n\nw4 w5 w6 w7 w8 w9")
	}
	up.assertNoMore(t, 150*time.Millisecond, "exactly one attempt per call site")
}

// steer finalize + 409 (Review Focus #2 — a steer landing as the run
// completes): the [FINAL]-marked authoritative close steer hits a 409 on
// the run that just finished. The terminal payload's output is
// published, the dead run's flag clears, and the replacement StartRun —
// carrying the 409'd authoritative text (no pending_steer) — IS the final
// delivery. The exchange is already closed (speech_detected nils s.ex), so
// the replacement must NOT be stopped as an orphan: it is POLLED (the
// fix-wave polling of accepted terminal replacements) and its terminal
// output surfaces like every other final run.
func TestStreamerMode_Steer_Final409KeepsReplacementRun(t *testing.T) {
	up := newFakeUpstream()
	up.steer409 = true
	// GetRun #1 (pre-close check): the run is LIVE, so the close steers;
	// GetRun #2: the 409'd run's terminal payload; GetRun #3: the POLLED
	// replacement's terminal output.
	up.setStatusSeq([]hermes.RunStatus{
		{Status: "running"},
		{Status: "completed", Output: "final ack"},
		{Status: "completed", Output: "replacement answer"},
	})
	bus := events.NewBus()
	replies := collectReplies(bus)
	rec := telemetry.NewRecorder()
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.OnPartial("a b c d")
	s.OnPartial("a b c d e")
	s.OnPartial("a b c d e f g")
	s.OnPartial("a b c d e f g h") // locks [a b c d] → StartRun
	calls := up.awaitCalls(t, 1)
	if calls[0].kind != "start" || calls[0].text != steerStartPreamble+"\n\na b c d" {
		t.Fatalf("first release = %+v, want StartRun(%q)", calls[0], steerStartPreamble+"\n\na b c d")
	}
	awaitRunActive(t, s)

	// A snapshot revising a LOCKED word ("c"→"x") rolls the exchange back
	// (finding 5: a speculative-tail revision no longer does — this test's
	// rollback scenery must bite a locked word): the finalize now owes the
	// [FINAL]-marked authoritative close steer (no further piece is
	// released — the rollback locks no new words).
	s.OnPartial("a b x d e f g h")

	// The close: the [FINAL] steer lands as the run finishes → 409.
	finalText := FinalInput("the authoritative words")
	bus.Publish(speechEvent("the authoritative words"))

	// get(pre-close check), steer(409), get(completed), start(the 409'd
	// text), get(poll of the replacement).
	calls = up.awaitCalls(t, 6)
	if calls[1].kind != "get" || calls[1].run != "run-1" {
		t.Fatalf("pre-close check = %+v, want GetRun(run-1) — the freshness probe", calls[1])
	}
	if calls[2].kind != "steer" || calls[2].run != "run-1" || calls[2].text != finalText {
		t.Errorf("finalize steer = %+v, want Steer(run-1, %q)", calls[2], finalText)
	}
	if calls[3].kind != "get" || calls[3].run != "run-1" {
		t.Errorf("409 handling = %+v, want GetRun(run-1)", calls[3])
	}
	if calls[4].kind != "start" || calls[4].text != finalText {
		t.Errorf("replacement run = %+v, want StartRun(%q) — the 409'd authoritative text, exactly once", calls[4], finalText)
	}
	if calls[5].kind != "get" || calls[5].run != "run-1" {
		t.Errorf("replacement poll = %+v, want GetRun(run-1) — the accepted replacement is polled", calls[5])
	}
	// The replacement run is the authoritative final delivery: it must NOT be
	// stopped just because the exchange is closed — the adopt-or-stop dance
	// would kill it instantly and lose the transcript. Settle, then scan the
	// FULL call log: no Stop may appear anywhere.
	time.Sleep(150 * time.Millisecond)
	up.mu.Lock()
	allCalls := slices.Clone(up.calls)
	up.mu.Unlock()
	for _, c := range allCalls {
		if c.kind == "stop" {
			t.Errorf("unexpected Stop(%s) (%+v): the finalize replacement run must run to completion", c.run, c)
		}
	}

	e := waitReply(t, replies)
	if e.Transcription == nil || *e.Transcription != "final ack" || e.DeviceID != "dev1" {
		t.Errorf("409 terminal output = %+v, want agent_reply %q on dev1", e, "final ack")
	}
	e2 := waitReply(t, replies)
	if e2.Transcription == nil || *e2.Transcription != "replacement answer" {
		t.Errorf("polled replacement output = %+v, want agent_reply %q", e2, "replacement answer")
	}
	assertNoReplies(t, replies, "one reply per terminal output")

	if exchangeOpen(s) {
		t.Error("speech_detected did not close the exchange")
	}
	st := s.Status()
	if st.PiecesSent != 1 || st.FinalsSent != 2 || st.Replies != 2 {
		t.Errorf("status = %+v, want 1 piece + 2 finals + 2 replies (dead run's payload + polled replacement)", st)
	}
	r := awaitRecord(t, rec, 1)
	if r.Runs != 2 || r.Steers != 0 || r.Sends != 3 || r.Corrections != 1 || r.Outcome != "completed" {
		t.Errorf("record = %+v, want runs 2, steers 0 (rejected), sends 3, corrections 1, completed", r)
	}
}

// steer + 409 with a FAILED replacement run: the dead run's flag cleared
// before the StartRun attempt (plan: runActive=false), so when the
// replacement fails the exchange tracks no live run — the NEXT release
// takes the fresh StartRun path instead of steering the dead run into yet
// another 409 (no GetRun+StartRun retry storm per throttle release).
func TestStreamerMode_Steer_409FailedReplacementClearsRun(t *testing.T) {
	up := newFakeUpstream()
	up.steer409 = true
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), events.NewBus(), up, nil)
	s.Start()
	t.Cleanup(s.Stop)

	s.OnPartial("w1 w2 w3 w4")
	s.OnPartial("w1 w2 w3 w4 w5")
	s.OnPartial("w1 w2 w3 w4 w5 w6")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7")
	up.awaitCalls(t, 1)  // StartRun("w1 w2 w3") succeeds
	awaitRunActive(t, s) // the run is adopted — safe to flip the script now
	// A CLEAN pre-connect failure (connection refused — the request never
	// reached the gateway): CLEAR under startRunAmbiguous, so the next
	// release may start a fresh run.
	up.setStartErr(fmt.Errorf("dial tcp 127.0.0.1:8642: connect: %w", syscall.ECONNREFUSED))

	// The delta steer 409s; GetRun says completed; the replacement StartRun
	// FAILS.
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10")
	calls := up.awaitCalls(t, 4)
	if calls[1].kind != "steer" || calls[1].run != "run-1" || calls[1].text != "w4 w5 w6" {
		t.Fatalf("steer = %+v, want Steer(run-1, %q)", calls[1], "w4 w5 w6")
	}
	if calls[2].kind != "get" || calls[2].run != "run-1" {
		t.Fatalf("409 handling = %+v, want GetRun(run-1)", calls[2])
	}
	if calls[3].kind != "start" || calls[3].text != "w4 w5 w6" {
		t.Fatalf("replacement = %+v, want StartRun(%q) — the 409'd text, exactly once", calls[3], "w4 w5 w6")
	}

	// The next release must START a fresh run with the still-undelivered
	// words — NOT steer the dead run-1 into another 409.
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12 w13")
	calls = up.awaitCalls(t, 5)
	if calls[4].kind != "start" || calls[4].text != steerStartPreamble+"\n\nw4 w5 w6 w7 w8 w9" {
		t.Errorf("next release = %+v, want a FRESH StartRun(%q) — not a steer at the dead run", calls[4], steerStartPreamble+"\n\nw4 w5 w6 w7 w8 w9")
	}
	up.assertNoMore(t, 150*time.Millisecond, "no steer/get retry storm against the dead run")
}

// steer finalize with no active run: the transcript starts a fresh run so
// no utterance is lost; empty/blank/fallback transcripts deliver the bare
// [FINAL] MARKER through the SAME framed fresh-run machinery (the
// 2026-12-16 parity fix — the session preamble reserves spoken replies for
// [FINAL], so a silently dropped close leaves the agent holding its reply
// forever). The fake's runs complete with EMPTY output: no agent_reply.
func TestStreamerMode_Steer_FinalNoRunDeliversMarkerFiltered(t *testing.T) {
	up := newFakeUpstream()
	bus := events.NewBus()
	replies := collectReplies(bus)
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, nil)
	s.Start()
	t.Cleanup(s.Stop)

	// Filtered closes: nil, empty, blank, fallback label.
	bus.Publish(events.Event{EventType: eventTypeSpeechDetected})
	bus.Publish(speechEvent(""))
	bus.Publish(speechEvent("   "))
	bus.Publish(speechEvent(stt.FallbackTranscript))

	// A real transcript with no exchange open still starts a run — framed
	// with the steer preamble over the [FINAL] marker (a session may never
	// have been opened in this exchange) — and the just-started run is
	// polled within the same bounded poll so its terminal output would
	// surface (here the fake answers completed with EMPTY output: nothing
	// is published).
	real := "turn on the light"
	bus.Publish(speechEvent(real))

	// The worker is serial: each marker (and the real close) reaches
	// upstream as ONE framed run + its terminal poll before the next.
	calls := up.awaitCalls(t, 10)
	wants := []struct{ kind, text string }{
		{"start", steerStartPreamble + "\n\n" + FinalInput("")},
		{"get", ""},
		{"start", steerStartPreamble + "\n\n" + FinalInput("")},
		{"get", ""},
		{"start", steerStartPreamble + "\n\n" + FinalInput("")},
		{"get", ""},
		{"start", steerStartPreamble + "\n\n" + FinalInput(stt.FallbackTranscript)},
		{"get", ""},
		{"start", steerStartPreamble + "\n\n" + FinalInput(real)},
		{"get", ""},
	}
	for i, want := range wants {
		if calls[i].kind != want.kind || (want.kind == "start" && calls[i].text != want.text) {
			t.Errorf("call %d = %+v, want kind %q text %q", i, calls[i], want.kind, want.text)
		}
	}
	up.assertNoMore(t, 150*time.Millisecond, "no calls beyond the markers and the valid close")
	assertNoReplies(t, replies, "no empty agent_reply events")
	if exchangeOpen(s) {
		t.Error("filtered speech_detected did not close the exchange")
	}
}

// A FILTERED close (empty transcript) while a steer run is LIVE steers the
// bare [FINAL] MARKER into the run (the 2026-12-16 parity fix — cumulative
// already delivered the marker; steer silently dropped the close and the
// agent waited forever), polls it and surfaces its output like any real
// close — while the record lands "filtered" whatever the marker's outcome.
// NO Stop: the marker rides the live run, it does not kill it, and the
// record must land exactly once.
func TestStreamerMode_Steer_FilteredCloseSteersMarkerAndFinishesFiltered(t *testing.T) {
	up := newFakeUpstream()
	// GetRun #1 (freshness probe): the run is LIVE, so the close steers the
	// marker into it; GetRun #2 (finalize poll): the terminal output.
	up.setStatusSeq([]hermes.RunStatus{
		{Status: "running"},
		{Status: "completed", Output: "ok"},
	})
	rec := telemetry.NewRecorder()
	bus := events.NewBus()
	replies := collectReplies(bus)
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.OnPartial("w1 w2 w3 w4")
	s.OnPartial("w1 w2 w3 w4 w5")
	s.OnPartial("w1 w2 w3 w4 w5 w6")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7") // locks [w1 w2 w3] → StartRun
	up.awaitCalls(t, 1)
	awaitRunActive(t, s)

	// The empty close: get(probe), steer(run-1, marker), get(poll).
	s.onEvent(speechEvent(""))

	calls := up.awaitCalls(t, 4)
	if calls[1].kind != "get" || calls[1].run != "run-1" {
		t.Fatalf("freshness probe = %+v, want GetRun(run-1)", calls[1])
	}
	if calls[2].kind != "steer" || calls[2].run != "run-1" || calls[2].text != FinalInput("") {
		t.Errorf("marker steer = %+v, want Steer(run-1, %q)", calls[2], FinalInput(""))
	}
	if calls[3].kind != "get" || calls[3].run != "run-1" {
		t.Errorf("finalize poll = %+v, want GetRun(run-1)", calls[3])
	}
	up.assertNoMore(t, 150*time.Millisecond, "marker + poll only")
	// The marker rides the live run: scan the FULL call log — no Stop may
	// appear anywhere (the old silent close stopped the run; the parity fix
	// must not).
	for _, c := range up.callsSnapshot() {
		if c.kind == "stop" {
			t.Errorf("unexpected Stop(%s) (%+v): a filtered close must not kill the run it steers into", c.run, c)
		}
	}
	// The polled output surfaces like any real close…
	e := waitReply(t, replies)
	if e.Transcription == nil || *e.Transcription != "ok" || e.DeviceID != "dev1" {
		t.Errorf("marker reply = %+v, want agent_reply %q on dev1", e, "ok")
	}
	// …while the record lands "filtered" — the close's cause, whatever the
	// marker's outcome. Sends count as the machinery counts them (piece
	// start + the marker steer).
	r := awaitRecord(t, rec, 1)
	if r.Outcome != "filtered" || r.Device != "dev1" || r.Mode != "steer" {
		t.Errorf("record = %+v, want filtered/dev1/steer", r)
	}
	if r.Sends != 2 || r.Steers != 1 {
		t.Errorf("counters = %+v, want sends 2 (piece start + marker steer), steers 1", r)
	}
	if exchangeOpen(s) {
		t.Error("filtered close did not close the exchange")
	}
}

// The fallback-label variant (mirror of
// TestFinalRaceFallbackCloseDeliversFinalMarker): the STT's own
// "[transcription unavailable]" label rides the framed fresh run VERBATIM
// (it IS the transcript the STT produced) and the record lands "filtered".
func TestStreamerMode_Steer_FilteredCloseFallbackLabelMarker(t *testing.T) {
	up := newFakeUpstream()
	rec := telemetry.NewRecorder()
	bus := events.NewBus()
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	// An open exchange, no run: the marker rides the framed fresh run.
	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.onEvent(speechEvent(stt.FallbackTranscript))

	calls := up.awaitCalls(t, 2)
	want := steerStartPreamble + "\n\n" + FinalInput(stt.FallbackTranscript)
	if calls[0].kind != "start" || calls[0].text != want {
		t.Errorf("marker run = %+v, want StartRun(%q) — the label verbatim", calls[0], want)
	}
	if calls[1].kind != "get" || calls[1].run != "run-1" {
		t.Errorf("poll = %+v, want GetRun(run-1) — the fresh run is polled like any final", calls[1])
	}
	up.assertNoMore(t, 150*time.Millisecond, "one run per marker")
	r := awaitRecord(t, rec, 1)
	if r.Outcome != "filtered" || r.Device != "dev1" || r.Mode != "steer" {
		t.Errorf("record = %+v, want filtered/dev1/steer", r)
	}
}

// A FILTERED close whose marker steer 409s on a run that just finished
// (the dead run's payload carries a PRESERVED steer): the terminal
// replacement carries the MARKER itself — never the pending_steer (the
// terminal rule, since the preserved delta's words are subsumed by the
// close) — exactly ONE replacement StartRun, the replacement is polled and
// its output surfaced, and the record lands "filtered". Mirror of
// TestStreamerMode_Steer_Final409KeepsReplacementRun with a filtered close.
func TestStreamerMode_Steer_FilteredClose409ReplacementCarriesMarker(t *testing.T) {
	up := newFakeUpstream()
	up.steer409 = true
	// GetRun #1 (freshness probe): the run is LIVE, so the close steers;
	// GetRun #2: the 409'd run's terminal payload — WITH a preserved steer
	// (the marker landed as the run finished); GetRun #3: the POLLED
	// replacement's terminal output.
	up.setStatusSeq([]hermes.RunStatus{
		{Status: "running"},
		{Status: "completed", Output: "dead ack", PendingSteer: FinalInput("a preserved delta")},
		{Status: "completed", Output: "replacement answer"},
	})
	bus := events.NewBus()
	replies := collectReplies(bus)
	rec := telemetry.NewRecorder()
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	s.OnPartial("w1 w2 w3 w4")
	s.OnPartial("w1 w2 w3 w4 w5")
	s.OnPartial("w1 w2 w3 w4 w5 w6")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7") // locks [w1 w2 w3] → StartRun
	up.awaitCalls(t, 1)
	awaitRunActive(t, s)

	// The empty close: the marker steer 409s on the run that just finished.
	s.onEvent(speechEvent(""))

	// 0 start, 1 get(probe), 2 steer(409), 3 get(payload), 4 start(
	// replacement carrying the MARKER), 5 get(poll of the replacement).
	calls := up.awaitCalls(t, 6)
	wantMarker := FinalInput("")
	if calls[4].kind != "start" || calls[4].text != wantMarker {
		t.Errorf("replacement = %+v, want StartRun(%q) — the terminal replacement carries the marker itself, never the pending_steer", calls[4], wantMarker)
	}
	if calls[5].kind != "get" || calls[5].run != "run-1" {
		t.Errorf("replacement poll = %+v, want GetRun(run-1) — the accepted replacement is polled", calls[5])
	}
	// Exactly ONE replacement StartRun after the 409 (single-replacement
	// convention): the full log holds exactly two starts (the piece release
	// and the replacement) — no retry storm.
	starts := 0
	for _, c := range up.callsSnapshot() {
		if c.kind == "start" {
			starts++
		}
	}
	if starts != 2 {
		t.Errorf("%d StartRun call(s), want 2 (piece release + exactly one replacement)", starts)
	}
	// The dead run's payload and the polled replacement's output both
	// surface; the record lands "filtered" (the close's cause).
	e := waitReply(t, replies)
	if e.Transcription == nil || *e.Transcription != "dead ack" {
		t.Errorf("409 terminal output = %+v, want agent_reply %q", e, "dead ack")
	}
	e2 := waitReply(t, replies)
	if e2.Transcription == nil || *e2.Transcription != "replacement answer" {
		t.Errorf("polled replacement output = %+v, want agent_reply %q", e2, "replacement answer")
	}
	r := awaitRecord(t, rec, 1)
	if r.Outcome != "filtered" {
		t.Errorf("record = %+v, want filtered", r)
	}
	if exchangeOpen(s) {
		t.Error("filtered close did not close the exchange")
	}
}

// A FILTERED close on an exchange whose piece start was AMBIGUOUS: the
// fresh-run suppression applies exactly as on a real close (a run for the
// utterance may already exist — no blind retry, doc §6), and the record
// lands "filtered" — the close's cause — instead of the suppression's
// honest "failed" (parity with cumulative's suppression path).
func TestStreamerMode_Steer_FilteredCloseSuppressedLandsFiltered(t *testing.T) {
	up := newFakeUpstream()
	up.setStartErr(context.DeadlineExceeded) // response lost after the request left
	rec := telemetry.NewRecorder()
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), events.NewBus(), up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	s.OnPartial("w1 w2 w3 w4")
	s.OnPartial("w1 w2 w3 w4 w5")
	s.OnPartial("w1 w2 w3 w4 w5 w6")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7") // locks [w1 w2 w3] → StartRun (ambiguous)
	up.awaitCalls(t, 1)

	// The filtered close: startFinalRun suppresses — ZERO further calls.
	s.onEvent(speechEvent(""))
	up.assertNoMore(t, 200*time.Millisecond, "the suppressed close never reaches the gateway")

	r := awaitRecord(t, rec, 1)
	if r.Outcome != "filtered" {
		t.Errorf("Outcome = %q, want filtered (the close's cause; suppression is the delivery's fate)", r.Outcome)
	}
	if r.Runs != 0 || r.Sends != 1 {
		t.Errorf("counters = %+v, want runs 0, sends 1 (the single ambiguous attempt)", r)
	}
}

// BATCH keeps the SILENT close for filtered transcripts (the parity scope
// is cumulative + steer): no marker run, zero upstream calls, record
// "filtered".
func TestStreamerMode_BatchFilteredCloseStaysSilent(t *testing.T) {
	up := newFakeUpstream()
	rec := telemetry.NewRecorder()
	s := NewPieceStreamerUpstream(modeCfg(ModeBatch), events.NewBus(), up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	s.onEvent(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.onEvent(speechEvent(stt.FallbackTranscript))

	up.assertNoMore(t, 150*time.Millisecond, "the batch filtered close delivers nothing")
	r := awaitRecord(t, rec, 1)
	if r.Outcome != "filtered" || r.Device != "dev1" || r.Mode != "batch" {
		t.Errorf("record = %+v, want filtered/dev1/batch", r)
	}
	if exchangeOpen(s) {
		t.Error("batch filtered close did not close the exchange")
	}
}

// The mode-switch hazard sendFinal's batch guard closes: a FILTERED job
// queued under steer (the queue-time mode's marker rescue) that lands in
// sendFinal AFTER SetMode(ModeBatch) must take the SILENT close —
// deliverBatchFinal is the one content path that ignores job.filtered, so
// without the guard the bare marker would ride as REAL content. Pinned
// deterministically: the worker is gated inside the piece delivery while
// the job queues, so the switch provably lands before the job is processed
// (no race with the worker).
func TestStreamerMode_FilteredJobSwitchedToBatchIsNotDelivered(t *testing.T) {
	gate := make(chan struct{})
	up := newFakeUpstream()
	up.gate = gate
	rec := telemetry.NewRecorder()
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), events.NewBus(), up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	// Occupy the worker: the piece's StartRun blocks on the gate.
	s.onEvent(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.OnPartial("w1 w2 w3 w4")
	s.OnPartial("w1 w2 w3 w4 w5")
	s.OnPartial("w1 w2 w3 w4 w5 w6")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7") // locks [w1 w2 w3] → gated StartRun
	up.awaitCalls(t, 1)

	// Queue the FILTERED close (queued under steer) and switch to batch
	// BEFORE the worker can process it (the worker is gated).
	s.onEvent(speechEvent(""))
	s.SetMode(ModeBatch)

	// Release the worker with an AMBIGUOUS start failure: no run is adopted
	// (nothing to stop), and the queued filtered job — processed under
	// batch — takes the silent closeFiltered: zero calls beyond the gated
	// attempt, record "filtered".
	up.setStartErr(context.DeadlineExceeded)
	close(gate)

	up.awaitCalls(t, 1)
	up.assertNoMore(t, 200*time.Millisecond, "the switched-to-batch filtered close delivers nothing")
	r := awaitRecord(t, rec, 1)
	if r.Outcome != "filtered" {
		t.Errorf("Outcome = %q, want filtered (the silent batch close)", r.Outcome)
	}
	if exchangeOpen(s) {
		t.Error("the switched filtered close did not close the exchange")
	}
}

// wakeword during an active steer run: the abandoned exchange's record
// finishes "abandoned" and the worker delivers a Stop for its run.
func TestStreamerMode_Steer_WakewordStopsActiveRun(t *testing.T) {
	up := newFakeUpstream()
	rec := telemetry.NewRecorder()
	bus := events.NewBus()
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.OnPartial("w1 w2 w3 w4")
	s.OnPartial("w1 w2 w3 w4 w5")
	s.OnPartial("w1 w2 w3 w4 w5 w6")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7")
	up.awaitCalls(t, 1) // StartRun("w1 w2 w3")
	awaitRunActive(t, s)

	// Retrigger: dev2's wakeword abandons dev1's exchange and stops its run.
	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev2"})

	calls := up.awaitCalls(t, 2)
	if calls[1].kind != "stop" || calls[1].run != "run-1" {
		t.Errorf("stop job = %+v, want Stop(run-1)", calls[1])
	}
	up.assertNoMore(t, 150*time.Millisecond, "the abandoned exchange sends nothing else")

	snap := rec.Snapshot()
	if len(snap.Records) != 1 {
		t.Fatalf("ring holds %d record(s), want 1 (the second exchange is still in flight)", len(snap.Records))
	}
	r := snap.Records[0]
	if r.Outcome != "abandoned" || r.Device != "dev1" || r.Mode != "steer" {
		t.Errorf("record = %+v, want abandoned/dev1/steer", r)
	}
}

// SetMode mid-exchange: the NEXT send uses the new mode (the steer run state
// is per-exchange and inert once the mode changes).
func TestStreamerMode_SetModeMidExchange(t *testing.T) {
	up := newFakeUpstream()
	bus := events.NewBus()
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, nil)
	s.Start()
	t.Cleanup(s.Stop)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	lockOnePiece(s) // locks [x.] → steer first release
	calls := up.awaitCalls(t, 1)
	if calls[0].kind != "start" || calls[0].text != steerStartPreamble+"\n\nx." {
		t.Fatalf("first release = %+v, want StartRun(%q)", calls[0], steerStartPreamble+"\n\nx.")
	}

	// Switch to cumulative mid-exchange: the next release is a RUN-creating
	// send, not a steer — even though a run is live. The exchange never had
	// a cumulative session-opening run, so this one folds in the preamble.
	s.SetMode(ModeCumulative)
	s.OnPartial("x. b c d e f. g.")
	s.OnPartial("x. b c d e f. g. h. i. j.")
	calls = up.awaitCalls(t, 3)
	if calls[1].kind != "start" || calls[1].text != cumulativePreamble+"\n\nx. b c d" {
		t.Errorf("post-switch release = %+v, want StartRun(%q)", calls[1], cumulativePreamble+"\n\nx. b c d")
	}
	if calls[2].kind != "get" {
		t.Errorf("post-switch poll = %+v, want get (the run is polled inside its delivery)", calls[2])
	}

	// Switch to batch: the close is ONE framed-transcript run on the session.
	s.SetMode(ModeBatch)
	transcript := "x. b c d e f. g. h. i. j."
	bus.Publish(speechEvent(transcript))
	calls = up.awaitCalls(t, 4)
	if calls[3].kind != "start" || calls[3].text != batchPreamble+"\n\n"+transcript {
		t.Errorf("post-switch close = %+v, want ONE start run [%q]", calls[3], batchPreamble+"\n\n"+transcript)
	}
	up.assertNoMore(t, 150*time.Millisecond, "mode switches change the next send, nothing else")
}

// ------------------------------------------------------- hardening (task 6)

// Task 6: a terminal payload flagged partial:true (a degraded result, doc
// §4.4) STILL publishes its output as one agent_reply and marks the outcome
// — degradation must not silence the agent.
func TestStreamerMode_Steer_409PartialTerminalStillPublishes(t *testing.T) {
	up := newFakeUpstream()
	up.steer409 = true
	up.status = hermes.RunStatus{Status: "completed", Output: "degraded answer", Partial: true}
	bus := events.NewBus()
	replies := collectReplies(bus)
	rec := telemetry.NewRecorder()
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.OnPartial("w1 w2 w3 w4")
	s.OnPartial("w1 w2 w3 w4 w5")
	s.OnPartial("w1 w2 w3 w4 w5 w6")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7") // locks [w1 w2 w3] → StartRun
	up.awaitCalls(t, 1)
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10") // delta steer → 409 → GetRun(partial) → replay

	calls := up.awaitCalls(t, 4)
	if calls[2].kind != "get" || calls[2].run != "run-1" {
		t.Fatalf("409 handling = %+v, want GetRun(run-1)", calls[2])
	}
	if calls[3].kind != "start" || calls[3].text != "w4 w5 w6" {
		t.Fatalf("replay = %+v, want StartRun(%q)", calls[3], "w4 w5 w6")
	}

	e := waitReply(t, replies)
	if e.EventType != eventTypeAgentReply || e.DeviceID != "dev1" {
		t.Errorf("event = %+v, want agent_reply on dev1", e)
	}
	if e.Transcription == nil || *e.Transcription != "degraded answer" {
		t.Errorf("transcription = %v, want the partial terminal output", e.Transcription)
	}
	assertNoReplies(t, replies, "one reply per terminal output")

	// The piece-level 409 does NOT finish the record (the replacement run
	// keeps the exchange open); the close is what finishes it — the
	// [FINAL]-marked close steer 409s too, the partial payload surfaces,
	// ONE replacement carries the [FINAL] text and is polled; the outcome
	// completed marks the record.
	bus.Publish(speechEvent("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10"))

	r := awaitRecord(t, rec, 1)
	if r.Outcome != "completed" {
		t.Errorf("Outcome = %q, want completed (a partial result still marks its outcome)", r.Outcome)
	}
	if r.FirstOutputMS < 0 {
		t.Errorf("FirstOutputMS = %d, want the partial output stamped", r.FirstOutputMS)
	}
	if r.Runs != 3 || r.Steers != 0 {
		t.Errorf("counters = %+v, want runs 3 (replay + the close's replacement counted), steers 0 (rejected)", r)
	}
}

// Task 6: a StartRun TRANSPORT error is never blind-retried — exactly one
// attempt per call site (fake counts calls). A CLEAN pre-connect failure
// (connection refused — the request never reached the gateway) is CLEAR
// under startRunAmbiguous: the exchange logs and CONTINUES, the next
// throttle release is a fresh delivery, attempted exactly once as well (no
// re-send loop). An error that may have occurred AFTER bytes were sent
// (reset/EOF/timeout) is POSSIBLY-STARTED instead — pinned separately.
func TestStreamerMode_Steer_StartRunTransportErrorNoRetry(t *testing.T) {
	up := newFakeUpstream()
	up.startErr = fmt.Errorf("dial tcp 127.0.0.1:8642: connect: %w", syscall.ECONNREFUSED) // pre-connect refusal
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), events.NewBus(), up, nil)
	s.Start()
	t.Cleanup(s.Stop)

	s.OnPartial("w1 w2 w3 w4")
	s.OnPartial("w1 w2 w3 w4 w5")
	s.OnPartial("w1 w2 w3 w4 w5 w6")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7") // locks [w1 w2 w3] → StartRun attempt 1 (fails)

	calls := up.awaitCalls(t, 1)
	if calls[0].kind != "start" || calls[0].text != steerStartPreamble+"\n\nw1 w2 w3" {
		t.Fatalf("first delivery = %+v, want StartRun(%q)", calls[0], steerStartPreamble+"\n\nw1 w2 w3")
	}
	up.assertNoMore(t, 200*time.Millisecond, "the run-creating POST is never blind-retried")

	// The exchange continues: two more snapshots re-lock past the
	// undelivered words and release a FRESH delivery — one attempt, again.
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12")
	calls = up.awaitCalls(t, 2)
	if calls[1].kind != "start" || calls[1].text != steerStartPreamble+"\n\nw1 w2 w3 w4 w5 w6 w7 w8" {
		t.Errorf("second delivery = %+v, want a fresh StartRun(%q) — one attempt each", calls[1], steerStartPreamble+"\n\nw1 w2 w3 w4 w5 w6 w7 w8")
	}
	up.assertNoMore(t, 150*time.Millisecond, "no retry storm around the transport error")
}

// An AMBIGUOUS StartRun failure (the context deadline — the response was
// lost after the request left, so the gateway may have created the run) is
// reconciled as possibly-started: the exchange is flagged and NEVER blind-
// retried — later releases do not start a second run for the same task
// (doc §6), and the close suppresses the fresh-run fallback too, failing
// the record honestly instead of possibly double-starting the agent.
func TestStreamerMode_Steer_AmbiguousStartNeverRetried(t *testing.T) {
	up := newFakeUpstream()
	up.setStartErr(context.DeadlineExceeded) // response lost after the request left
	rec := telemetry.NewRecorder()
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), events.NewBus(), up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	s.OnPartial("w1 w2 w3 w4")
	s.OnPartial("w1 w2 w3 w4 w5")
	s.OnPartial("w1 w2 w3 w4 w5 w6")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7") // locks [w1 w2 w3] → StartRun (ambiguous failure)

	calls := up.awaitCalls(t, 1)
	if calls[0].kind != "start" || calls[0].text != steerStartPreamble+"\n\nw1 w2 w3" {
		t.Fatalf("first delivery = %+v, want StartRun(%q)", calls[0], steerStartPreamble+"\n\nw1 w2 w3")
	}
	up.assertNoMore(t, 200*time.Millisecond, "the ambiguous run-creating POST is never blind-retried")

	// More locked words: the next release must NOT start a second run — the
	// possibly-started one may already be live on the gateway.
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12")
	up.assertNoMore(t, 200*time.Millisecond, "a possibly-started run blocks the next release")

	// The close: the authoritative transcript is the SAME task — starting it
	// would be a blind retry as well; the record lands "failed" instead.
	s.onEvent(speechEvent("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12"))
	up.assertNoMore(t, 200*time.Millisecond, "the close never blind-retries either")
	r := awaitRecord(t, rec, 1)
	if r.Outcome != "failed" {
		t.Errorf("Outcome = %q, want failed (delivery suppressed — no blind retry)", r.Outcome)
	}
	if r.Runs != 0 || r.Sends != 1 {
		t.Errorf("counters = %+v, want runs 0, sends 1 (the single attempt)", r)
	}
}

// Segment boundaries (the cap-continuation case): partials from a NEW
// wyoming session arriving before the old utterance's speech_detected SEAL
// the old exchange instead of polluting it — no spurious rollback, no stray
// steer — and the new segment's words start their own run. The sealed
// exchange's late close finishes from its OWN live state (polled, output
// surfaced) while the new exchange stays open; straggler partials of the
// retired segment are ignored.
func TestStreamerMode_Steer_SegmentBoundarySealsOldExchange(t *testing.T) {
	up := newFakeUpstream()
	up.setStatusSeq([]hermes.RunStatus{
		{Status: "running"},                          // pre-close check: the run is LIVE
		{Status: "completed", Output: "first reply"}, // the poll's terminal output
	})
	bus := events.NewBus()
	replies := collectReplies(bus)
	rec := telemetry.NewRecorder()
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	// Segment 1 accumulates and starts its run.
	s.OnPartialSegment("seg-1", "a b c d")
	s.OnPartialSegment("seg-1", "a b c d e")
	s.OnPartialSegment("seg-1", "a b c d e f")
	s.OnPartialSegment("seg-1", "a b c d e f g") // locks [a b c] → start
	calls := up.awaitCalls(t, 1)
	if calls[0].kind != "start" || calls[0].text != steerStartPreamble+"\n\na b c" {
		t.Fatalf("first release = %+v, want StartRun(%q)", calls[0], steerStartPreamble+"\n\na b c")
	}

	// Cap continuation: segment 2's partials arrive before segment 1's
	// close. They must not touch the sealed exchange (no rollback, no
	// steer), and their throttle has not released yet.
	s.OnPartialSegment("seg-2", "x1 x2 x3 x4")
	s.OnPartialSegment("seg-2", "x1 x2 x3 x4 x5 x6 x7 x8")
	// A straggler of the retired segment must be ignored, not merged.
	s.OnPartialSegment("seg-1", "stale straggler words")
	up.assertNoMore(t, 200*time.Millisecond, "segment-2 and straggler partials never touch the sealed exchange")

	// The sealed exchange's late close — carrying ITS segment id (the
	// identity it pairs on) — finishes from its OWN live state: the
	// [FINAL]-marked close steers into its run, the run is polled to
	// terminal, output surfaced, record completed with ZERO corrections (no
	// pollution) — while the new exchange stays open.
	bus.Publish(speechEventSeg("a b c d e f g", "seg-1"))
	calls = up.awaitCalls(t, 4) // + get(pre-close freshness check)
	wantClose := FinalInput("a b c d e f g")
	if calls[1].kind != "get" || calls[1].run != "run-1" {
		t.Fatalf("sealed close check = %+v, want GetRun(run-1)", calls[1])
	}
	if calls[2].kind != "steer" || calls[2].run != "run-1" || calls[2].text != wantClose {
		t.Fatalf("sealed close steer = %+v, want Steer(run-1, %q)", calls[2], wantClose)
	}
	if calls[3].kind != "get" || calls[3].run != "run-1" {
		t.Fatalf("sealed close poll = %+v, want GetRun(run-1)", calls[3])
	}
	e := waitReply(t, replies)
	if e.Transcription == nil || *e.Transcription != "first reply" || e.DeviceID != "unknown" {
		t.Errorf("sealed exchange reply = %+v, want agent_reply %q on the implicit device", e, "first reply")
	}
	r := awaitRecord(t, rec, 1)
	if r.Outcome != "completed" || r.Corrections != 0 || r.Steers != 1 {
		t.Errorf("sealed record = %+v, want completed with 0 corrections and 1 steer (the [FINAL] close)", r)
	}

	// The new exchange is still open: its own words release their OWN run.
	s.OnPartialSegment("seg-2", "x1 x2 x3 x4 x5 x6 x7 x8 x9 x10 x11")
	calls = up.awaitCalls(t, 5)
	if calls[4].kind != "start" || calls[4].text != steerStartPreamble+"\n\nx1 x2 x3 x4 x5" {
		t.Errorf("new segment release = %+v, want StartRun(%q)", calls[4], steerStartPreamble+"\n\nx1 x2 x3 x4 x5")
	}
}

// Task 6: bounded shutdown. With a run active when Stop() is called, the
// streamer issues EXACTLY ONE best-effort Stop for it on a short bounded
// context — the blocked fake Stop proves shutdown cannot hang on the agent
// (the shrinked timeout releases it), and Stop returns.
func TestStreamer_Stop_StopsActiveRunBounded(t *testing.T) {
	old := streamShutdownStopTimeout
	streamShutdownStopTimeout = 100 * time.Millisecond
	t.Cleanup(func() { streamShutdownStopTimeout = old })

	gate := make(chan struct{}) // never closed by the body: only the bound releases
	up := newFakeUpstream()
	up.blockStop = true
	up.stopGate = gate
	bus := events.NewBus()
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, nil)
	s.Start()

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.OnPartial("w1 w2 w3 w4")
	s.OnPartial("w1 w2 w3 w4 w5")
	s.OnPartial("w1 w2 w3 w4 w5 w6")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7")
	up.awaitCalls(t, 1) // StartRun succeeds and is adopted before Stop
	awaitRunActive(t, s)

	done := make(chan struct{})
	go func() {
		defer close(done)
		s.Stop()
	}()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		close(gate)
		t.Fatal("Stop() hung on the agent — the shutdown run stop is not bounded")
	}
	defer close(gate) // release the fake's blocked Stop (returns via ctx anyway)

	calls := up.awaitCalls(t, 2)
	stops := 0
	for _, c := range calls {
		if c.kind == "stop" {
			stops++
			if c.run != "run-1" {
				t.Errorf("shutdown stop run = %q, want run-1", c.run)
			}
		}
	}
	if stops != 1 {
		t.Errorf("shutdown issued %d Stop call(s), want exactly 1: %+v", stops, calls)
	}
	if up.ctxCancelled.Load() == 0 {
		t.Error("the bounded shutdown Stop context was not released by its deadline")
	}
	s.Stop() // idempotent: no second shutdown stop
	up.assertNoMore(t, 150*time.Millisecond, "Stop is idempotent — exactly one shutdown stop total")
}

// ------------------------------------------------- review-wave fixes

// newLiveRunStreamer starts a steer streamer on a fresh bus whose open
// exchange holds a live run ("run-1"). Script up.status/statusSeq with
// setStatus BEFORE the close (the fake reads both under its mutex).
func newLiveRunStreamer(t *testing.T) (*PieceStreamer, *fakeUpstream, *telemetry.Recorder, *events.Bus) {
	t.Helper()
	up := newFakeUpstream()
	bus := events.NewBus()
	rec := telemetry.NewRecorder()
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, rec)
	s.Start()
	t.Cleanup(s.Stop)
	s.OnPartial("w1 w2 w3 w4")
	s.OnPartial("w1 w2 w3 w4 w5")
	s.OnPartial("w1 w2 w3 w4 w5 w6")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7") // locks [w1 w2 w3] → StartRun
	up.awaitCalls(t, 1)
	awaitRunActive(t, s)
	return s, up, rec, bus
}

func countGets(calls []fakeCall) int {
	n := 0
	for _, c := range calls {
		if c.kind == "get" {
			n++
		}
	}
	return n
}

// Finding 3: the ambiguous/clear boundary of startRunAmbiguous — only a
// CLEAN pre-connect failure (refusal/unreachable/DNS, the request never
// left) is clear; everything that may have occurred after bytes were sent
// (reset, unexpected EOF, mid-request timeout, unclassified) is
// POSSIBLY-STARTED (conservative).
func TestStartRunAmbiguousClassification(t *testing.T) {
	dnsErr := &net.DNSError{Err: "no such host", Name: "gateway.invalid"}
	for _, tc := range []struct {
		name string
		err  error
		want bool
	}{
		{"server-marked possibly started", fmt.Errorf("hermes: start run: %w: status 500", hermes.ErrRunPossiblyStarted), true},
		{"context deadline", context.DeadlineExceeded, true},
		{"context cancelled", context.Canceled, true},
		{"connection refused (pre-connect)", fmt.Errorf("dial tcp 127.0.0.1:8642: connect: %w", syscall.ECONNREFUSED), false},
		{"host unreachable (pre-connect)", fmt.Errorf("dial ip 10.0.0.9: %w", syscall.EHOSTUNREACH), false},
		{"network unreachable (pre-connect)", fmt.Errorf("dial ip 10.0.0.9: %w", syscall.ENETUNREACH), false},
		{"dns failure (pre-connect)", fmt.Errorf("dial tcp: lookup gateway.invalid: %w", dnsErr), false},
		{"connection reset (post-write)", fmt.Errorf("read tcp 127.0.0.1:8642: %w", syscall.ECONNRESET), true},
		{"unexpected EOF (mid-request)", fmt.Errorf("hermes: POST /runs: %w", io.ErrUnexpectedEOF), true},
		{"i/o timeout mid-request", errors.New("context deadline exceeded (Client.Timeout exceeded while awaiting headers)"), true},
		{"unclassified error is conservative", errors.New("gateway 500"), true},
	} {
		if got := startRunAmbiguous(tc.err); got != tc.want {
			t.Errorf("startRunAmbiguous(%s) = %v, want %v", tc.name, got, tc.want)
		}
	}
}

// Finding 3 integration: a connection RESET (bytes may have been sent — the
// gateway may have accepted the run) is treated as possibly-started: the
// next release never blind-retries and the close fails the record honestly.
func TestStreamerMode_Steer_ResetStartTreatedPossiblyStarted(t *testing.T) {
	up := newFakeUpstream()
	up.setStartErr(fmt.Errorf("read tcp 127.0.0.1:8642: %w", syscall.ECONNRESET))
	rec := telemetry.NewRecorder()
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), events.NewBus(), up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	s.OnPartial("w1 w2 w3 w4")
	s.OnPartial("w1 w2 w3 w4 w5")
	s.OnPartial("w1 w2 w3 w4 w5 w6")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7") // StartRun fails: reset (post-write)
	calls := up.awaitCalls(t, 1)
	if calls[0].kind != "start" || calls[0].text != steerStartPreamble+"\n\nw1 w2 w3" {
		t.Fatalf("first delivery = %+v, want StartRun(%q)", calls[0], steerStartPreamble+"\n\nw1 w2 w3")
	}

	// More locked words: the exchange is flagged possibly-started — the
	// next release must NOT blind-retry (a run may be live on the gateway).
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12")
	up.assertNoMore(t, 200*time.Millisecond, "a post-write reset blocks the next release")

	// The close suppresses the fresh-run fallback too: failed, honestly.
	s.onEvent(speechEvent("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12"))
	up.assertNoMore(t, 200*time.Millisecond, "the close never blind-retries either")
	r := awaitRecord(t, rec, 1)
	if r.Outcome != "failed" {
		t.Errorf("Outcome = %q, want failed (delivery suppressed — no blind retry)", r.Outcome)
	}
}

// Finding 1: the shutdown sweep walks the open exchange AND the sealed
// backlog — a sealed exchange holding a live run at Stop is stopped (not
// orphaned) and its record (and the open one's) finishes "shutdown".
func TestStop_ShutdownSweepCoversSealedBacklog(t *testing.T) {
	up := newFakeUpstream()
	rec := telemetry.NewRecorder()
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), events.NewBus(), up, rec)
	s.Start()

	// seg-1 accumulates and starts its run …
	s.OnPartialSegment("seg-1", "a b c d")
	s.OnPartialSegment("seg-1", "a b c d e")
	s.OnPartialSegment("seg-1", "a b c d e f")
	s.OnPartialSegment("seg-1", "a b c d e f g") // locks [a b c] → StartRun
	up.awaitCalls(t, 1)
	awaitRunActive(t, s)

	// … seg-2's partials seal it: the sealed exchange KEEPS its live run
	// and its close never arrives (the detection_error scenario). One
	// untagged-word partial only (no throttle release, no run of its own).
	s.OnPartialSegment("seg-2", "q1 q2 q3 q4")

	s.Stop()

	// The sealed run is stopped on the shutdown sweep and BOTH open
	// records finish "shutdown" — no orphaned agent run, no record left
	// in flight.
	calls := up.awaitCalls(t, 2)
	if calls[1].kind != "stop" || calls[1].run != "run-1" {
		t.Errorf("shutdown stop = %+v, want Stop(run-1) — the SEALED exchange's run", calls[1])
	}
	up.assertNoMore(t, 150*time.Millisecond, "the sweep issues exactly one stop")
	snap := rec.Snapshot()
	if len(snap.Records) != 2 {
		t.Fatalf("ring holds %d record(s), want 2 (open + sealed, both shutdown)", len(snap.Records))
	}
	for _, r := range snap.Records {
		if r.Outcome != "shutdown" {
			t.Errorf("record outcome = %q, want shutdown", r.Outcome)
		}
	}
}

// Finding 2: closes pair with sealed exchanges by SEGMENT IDENTITY, never
// by arrival order. The detection_error mispair: seg-1's detection fails
// (no speech_detected ever carries seg-1's close), so seg-2's close must
// NOT pop seg-1's sealed entry — it pairs with the open seg-2 exchange.
// A later seg-1 close (identity match, NOT the FIFO head after a middle
// pop) still finds its entry.
func TestStreamerMode_Steer_ClosePairsBySegmentIdentity(t *testing.T) {
	up := newFakeUpstream() // both runs report the same fake id ("run-1"):
	// identity pairing is proven by the sealed/record checks below
	up.setStatusSeq([]hermes.RunStatus{
		{Status: "running"}, // seg-2 pre-close check: LIVE
		{Status: "completed", Output: "seg reply"},
		{Status: "running"}, // seg-1 pre-close check: LIVE
		{Status: "completed", Output: "seg reply"},
	})
	bus := events.NewBus()
	replies := collectReplies(bus)
	rec := telemetry.NewRecorder()
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	// seg-1 accumulates and starts its run.
	s.OnPartialSegment("seg-1", "a b c d")
	s.OnPartialSegment("seg-1", "a b c d e")
	s.OnPartialSegment("seg-1", "a b c d e f")
	s.OnPartialSegment("seg-1", "a b c d e f g") // locks [a b c] → StartRun
	up.awaitCalls(t, 1)
	awaitRunActive(t, s)

	// seg-2 seals seg-1 (its close is still ahead) and locks its own
	// words → its own run.
	s.OnPartialSegment("seg-2", "x1 x2 x3 x4")
	s.OnPartialSegment("seg-2", "x1 x2 x3 x4 x5")
	s.OnPartialSegment("seg-2", "x1 x2 x3 x4 x5 x6")
	s.OnPartialSegment("seg-2", "x1 x2 x3 x4 x5 x6 x7") // locks [x1 x2 x3] → StartRun
	calls := up.awaitCalls(t, 2)
	if calls[1].kind != "start" || calls[1].text != steerStartPreamble+"\n\nx1 x2 x3" {
		t.Fatalf("seg-2 run = %+v, want StartRun(%q)", calls[1], steerStartPreamble+"\n\nx1 x2 x3")
	}
	awaitRunActive(t, s)

	// seg-1's detection FAILS: only a detection_error is published — no
	// speech_detected ever carries seg-1. seg-2's close (carrying seg-2's
	// identity) must pair with the OPEN exchange, never pop the sealed
	// seg-1 entry (the old FIFO would mispair here).
	bus.Publish(speechEventSeg("x1 x2 x3 x4 x5 x6 x7", "seg-2"))
	calls = up.awaitCalls(t, 5) // + get(pre-close freshness check)
	wantClose2 := FinalInput("x1 x2 x3 x4 x5 x6 x7")
	if calls[2].kind != "get" || calls[2].run != "run-1" {
		t.Fatalf("seg-2 close check = %+v, want GetRun(run-1)", calls[2])
	}
	if calls[3].kind != "steer" || calls[3].run != "run-1" || calls[3].text != wantClose2 {
		t.Fatalf("seg-2 close steer = %+v, want Steer(run-1, %q) into the OPEN exchange's run", calls[3], wantClose2)
	}
	if calls[4].kind != "get" || calls[4].run != "run-1" {
		t.Fatalf("seg-2 close poll = %+v, want the poll of the OPEN exchange's run", calls[4])
	}
	e := waitReply(t, replies)
	if e.Transcription == nil || *e.Transcription != "seg reply" {
		t.Errorf("seg-2 close reply = %+v, want the polled output", e)
	}
	s.mu.Lock()
	sealedLen := len(s.sealed)
	s.mu.Unlock()
	if sealedLen != 1 {
		t.Errorf("sealed holds %d exchange(s) after seg-2's close, want 1 (seg-1's entry untouched)", sealedLen)
	}
	if n := len(rec.Snapshot().Records); n != 1 {
		t.Fatalf("ring holds %d record(s), want 1 (only seg-2's exchange closed)", n)
	}

	// seg-1's close arrives LATE (identity match, not the FIFO position
	// anymore): it pops the sealed entry and finishes from its own state.
	bus.Publish(speechEventSeg("a b c d e f g", "seg-1"))
	calls = up.awaitCalls(t, 8) // + get(pre-close check) + get(close check)
	wantClose1 := FinalInput("a b c d e f g")
	if calls[5].kind != "get" || calls[5].run != "run-1" {
		t.Errorf("seg-1 close check = %+v, want GetRun(run-1) — the SEALED exchange's freshness probe", calls[5])
	}
	if calls[6].kind != "steer" || calls[6].text != wantClose1 {
		t.Errorf("seg-1 close steer = %+v, want Steer(%q) — the SEALED exchange's [FINAL] close", calls[6], wantClose1)
	}
	if calls[7].kind != "get" || calls[7].run != "run-1" {
		t.Errorf("seg-1 close poll = %+v, want the poll of the SEALED exchange's run", calls[7])
	}
	s.mu.Lock()
	sealedLen = len(s.sealed)
	s.mu.Unlock()
	if sealedLen != 0 {
		t.Errorf("sealed holds %d exchange(s) after seg-1's close, want 0", sealedLen)
	}
	if r := awaitRecord(t, rec, 2); r.Outcome != "completed" {
		t.Errorf("sealed record outcome = %q, want completed", r.Outcome)
	}
}

// Finding 4: owed 409-replay words must not vanish when the utterance
// CLOSES without a further release — the finalize close steers the FULL
// [FINAL]-marked authoritative transcript (the owed words ride it) and the
// run is polled so its output surfaces.
func TestStreamerMode_Steer_Owed409WordsDeliveredAtClose(t *testing.T) {
	up := newFakeUpstream()
	up.steer409 = true
	up.startID = "run-2"
	up.setStatusSeq([]hermes.RunStatus{
		{Status: "completed", PendingSteer: "late steer text"}, // piece 409: preserved steer
		{Status: "running"},                           // pre-close check: LIVE
		{Status: "completed", Output: "final answer"}, // the poll's terminal output
	})
	bus := events.NewBus()
	replies := collectReplies(bus)
	rec := telemetry.NewRecorder()
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	s.OnPartial("w1 w2 w3 w4")
	s.OnPartial("w1 w2 w3 w4 w5")
	s.OnPartial("w1 w2 w3 w4 w5 w6")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7") // locks [w1 w2 w3] → StartRun
	up.awaitCalls(t, 1)
	awaitRunActive(t, s)

	// Delta steer → 409 → replacement whose input is the pending_steer:
	// the 409'd words stay OWED (sentPrefixLen stays 3).
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10")
	up.awaitCalls(t, 4)
	awaitSentPrefix(t, s, 3)

	// No further release: the CLOSE. The [FINAL] close steer is accepted
	// this time and carries the FULL authoritative transcript — the owed
	// words are delivered, not dropped — then the run is polled and its
	// output surfaces.
	up.setSteer409(false)
	transcript := "w1 w2 w3 w4 w5 w6"
	s.onEvent(speechEvent(transcript))
	calls := up.awaitCalls(t, 7)
	// 0 start, 1 steer(409), 2 get, 3 start(replay), 4 get(pre-close check),
	// 5 steer([FINAL]), 6 get(poll)
	wantClose := FinalInput(transcript)
	if calls[4].kind != "get" || calls[4].run != "run-2" {
		t.Errorf("close check = %+v, want GetRun(run-2)", calls[4])
	}
	if calls[5].kind != "steer" || calls[5].run != "run-2" || calls[5].text != wantClose {
		t.Errorf("finalize close = %+v, want Steer(run-2, %q) — the owed words ride the authoritative transcript", calls[5], wantClose)
	}
	if calls[6].kind != "get" || calls[6].run != "run-2" {
		t.Errorf("post-close poll = %+v, want GetRun(run-2)", calls[6])
	}
	e := waitReply(t, replies)
	if e.Transcription == nil || *e.Transcription != "final answer" {
		t.Errorf("final reply = %+v, want the polled output %q", e, "final answer")
	}
	r := awaitRecord(t, rec, 1)
	if r.Outcome != "completed" || r.Runs != 2 || r.Steers != 1 || r.Sends != 4 {
		t.Errorf("record = %+v, want completed, runs 2, steers 1, sends 4", r)
	}
	if r.FirstOutputMS < 0 {
		t.Errorf("FirstOutputMS = %d, want the surfaced output stamped", r.FirstOutputMS)
	}
}

// Finding 7: a TERMINAL (finalize-close) 409 replacement whose
// StartRun fails AMBIGUOUSLY finishes the record "failed" (the
// suppression path's honest convention) — not "completed" for a run whose
// fate is unknown — with no blind retry.
func TestStreamerMode_Steer_Final409AmbiguousReplacementFails(t *testing.T) {
	up := newFakeUpstream()
	up.steer409 = true
	up.setStatusSeq([]hermes.RunStatus{
		{Status: "running"},                        // pre-close check: the run is LIVE
		{Status: "completed", Output: "final ack"}, // the 409'd run's terminal payload
	})
	rec := telemetry.NewRecorder()
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), events.NewBus(), up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	s.OnPartial("a b c d")
	s.OnPartial("a b c d e")
	s.OnPartial("a b c d e f g")
	s.OnPartial("a b c d e f g h") // locks [a b c d] → StartRun
	up.awaitCalls(t, 1)
	awaitRunActive(t, s)

	// A revised snapshot rolls the exchange back: the finalize owes the
	// [FINAL]-marked authoritative close steer.
	s.OnPartial("a b c d e f x y z")

	// The replacement StartRun fails AMBIGUOUSLY (response lost after the
	// request left): the record must land "failed", honestly.
	up.setStartErr(context.DeadlineExceeded)
	s.onEvent(speechEvent("the authoritative words"))
	calls := up.awaitCalls(t, 5) // start, get(close check), steer(409), get, start(ambiguous fail)
	if calls[4].kind != "start" {
		t.Fatalf("replacement = %+v, want the single StartRun attempt", calls[4])
	}
	up.assertNoMore(t, 200*time.Millisecond, "no blind retry of the ambiguous replacement")
	r := awaitRecord(t, rec, 1)
	if r.Outcome != "failed" {
		t.Errorf("Outcome = %q, want failed (the authoritative delivery's fate is unknown)", r.Outcome)
	}
}

// Finding 8: a stop job queued BEFORE BeginStop is attempted synchronously
// on a FRESH bounded context (the cancelled stopCtx would fail it
// instantly), and the queue is left empty. The worker's exit path runs the
// same drain for jobs queued in the [BeginStop, worker-exit) window.
func TestBeginStop_DrainsQueuedStopJobs(t *testing.T) {
	up := newFakeUpstream()
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), events.NewBus(), up, nil)

	// A stop job queued before the stop phase (e.g. a filtered close's run
	// stop published by a detection worker mid-shutdown).
	s.stopCh <- "run-9"
	s.BeginStop()

	calls := up.awaitCalls(t, 1)
	if calls[0].kind != "stop" || calls[0].run != "run-9" {
		t.Errorf("drained stop = %+v, want Stop(run-9)", calls[0])
	}
	if up.ctxCancelled.Load() != 0 {
		t.Error("the drained stop rode the cancelled stopCtx — it would fail instantly")
	}
	if n := len(s.stopCh); n != 0 {
		t.Errorf("stopCh holds %d job(s) after the drain, want 0", n)
	}
}

// Finding 9: the finalize poll maps the run's terminal status to the
// record outcome — failed → "failed", cancelled/interrupted → "abandoned".
func TestFinalizePoll_TerminalStatusesMapToOutcomes(t *testing.T) {
	for _, tc := range []struct {
		st   hermes.RunStatus
		want string
	}{
		{hermes.RunStatus{Status: "failed", Error: "boom"}, "failed"},
		{hermes.RunStatus{Status: "cancelled"}, "abandoned"},
		{hermes.RunStatus{Status: "interrupted"}, "abandoned"},
	} {
		t.Run(tc.st.Status, func(t *testing.T) {
			s, up, rec, _ := newLiveRunStreamer(t)
			up.setStatus(tc.st)
			s.onEvent(speechEvent("w1 w2 w3 w4 w5 w6 w7"))
			r := awaitRecord(t, rec, 1)
			if r.Outcome != tc.want {
				t.Errorf("Outcome = %q, want %q", r.Outcome, tc.want)
			}
		})
	}
}

// Finding 9: a non-terminal status re-polls until terminal — the output is
// surfaced and the telemetry output marks land.
func TestFinalizePoll_RepollsUntilTerminal(t *testing.T) {
	old := streamFinalPollInterval
	streamFinalPollInterval = 5 * time.Millisecond
	t.Cleanup(func() { streamFinalPollInterval = old })

	s, up, rec, bus := newLiveRunStreamer(t)
	replies := collectReplies(bus)
	up.setStatusSeq([]hermes.RunStatus{
		{Status: "queued"},
		{Status: "running"},
		{Status: "completed", Output: "the answer"},
	})
	s.onEvent(speechEvent("w1 w2 w3 w4 w5 w6 w7"))

	e := waitReply(t, replies)
	if e.Transcription == nil || *e.Transcription != "the answer" {
		t.Errorf("reply = %+v, want the terminal output %q", e, "the answer")
	}
	r := awaitRecord(t, rec, 1)
	if r.Outcome != "completed" || r.FirstOutputMS < 0 || r.TotalLatencyMS < 0 {
		t.Errorf("record = %+v, want completed with the output marks stamped", r)
	}
	up.mu.Lock()
	gets := countGets(slices.Clone(up.calls))
	up.mu.Unlock()
	if gets < 3 {
		t.Errorf("recorded %d GetRun call(s), want >= 3 (queued, running, completed)", gets)
	}
}

// Finding 9: budget exhaustion completes WITHOUT surfacing (+ Warn) — and
// the budget is truly enforced: the polls stop at the deadline.
func TestFinalizePoll_BudgetExhaustedCompletesWithoutSurfacing(t *testing.T) {
	oldT, oldI := streamFinalPollTimeout, streamFinalPollInterval
	streamFinalPollTimeout = 80 * time.Millisecond
	streamFinalPollInterval = 10 * time.Millisecond
	t.Cleanup(func() {
		streamFinalPollTimeout, streamFinalPollInterval = oldT, oldI
	})
	cap := captureLogs(t)

	s, up, rec, bus := newLiveRunStreamer(t)
	replies := collectReplies(bus)
	up.setStatus(hermes.RunStatus{Status: "running"}) // never terminal
	s.onEvent(speechEvent("w1 w2 w3 w4 w5 w6 w7"))

	r := awaitRecord(t, rec, 1)
	if r.Outcome != "completed" {
		t.Errorf("Outcome = %q, want completed (delivery did complete)", r.Outcome)
	}
	if r.FirstOutputMS >= 0 || r.TotalLatencyMS >= 0 {
		t.Errorf("output marks stamped (%+v), want none — the output was never surfaced", r)
	}
	assertNoReplies(t, replies, "no reply on budget exhaustion")
	if !cap.contains("budget exhausted") {
		t.Error("no warn logged for the exhausted poll budget")
	}
	// The budget stopped the polls: the get count is stable afterwards.
	up.mu.Lock()
	n1 := countGets(slices.Clone(up.calls))
	up.mu.Unlock()
	if n1 < 2 {
		t.Errorf("recorded %d GetRun call(s), want >= 2 before exhaustion", n1)
	}
	time.Sleep(80 * time.Millisecond)
	up.mu.Lock()
	n2 := countGets(slices.Clone(up.calls))
	up.mu.Unlock()
	if n2 != n1 {
		t.Errorf("GetRun count grew after exhaustion (%d → %d): the budget is not enforced", n1, n2)
	}
}

// Finding 9: a stopCtx cancellation mid-poll completes the record (the
// shutdown cancels the wait between polls).
func TestFinalizePoll_CancelMidPollCompletes(t *testing.T) {
	old := streamFinalPollInterval
	streamFinalPollInterval = 50 * time.Millisecond
	t.Cleanup(func() { streamFinalPollInterval = old })
	cap := captureLogs(t)

	s, up, rec, _ := newLiveRunStreamer(t)
	up.setStatus(hermes.RunStatus{Status: "running"}) // never terminal
	s.onEvent(speechEvent("w1 w2 w3 w4 w5 w6 w7"))
	up.awaitCalls(t, 3) // start + the [FINAL] close steer + the first GetRun
	s.BeginStop()       // shutdown cancels the inter-poll wait

	r := awaitRecord(t, rec, 1)
	if r.Outcome != "completed" {
		t.Errorf("Outcome = %q, want completed (shutdown cancels the poll)", r.Outcome)
	}
	if !cap.contains("cancelled by shutdown") {
		t.Error("no warn logged for the shutdown-cancelled poll")
	}
}

// Fix-wave: the TERMINAL (finalize-close) 409 replacement run is
// POLLED — when the [FINAL]-marked authoritative transcript steers as the
// close and 409s, the between-turns dead run is stopped and the accepted
// replacement IS the authoritative delivery: its terminal output must be
// surfaced (the old code finished "completed" blind, never polling).
func TestStreamerMode_Steer_Final409AcceptedReplacementIsPolled(t *testing.T) {
	up := newFakeUpstream()
	up.steer409 = true
	up.startID = "run-2"
	// The 409'd run is between turns (queued — no terminal payload), and
	// the accepted replacement reports a terminal output.
	up.setStatusSeq([]hermes.RunStatus{
		{Status: "queued"},
		{Status: "completed", Output: "final answer"},
	})
	bus := events.NewBus()
	replies := collectReplies(bus)
	rec := telemetry.NewRecorder()
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	s.OnPartial("w1 w2 w3 w4")
	s.OnPartial("w1 w2 w3 w4 w5")
	s.OnPartial("w1 w2 w3 w4 w5 w6")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7") // locks [w1 w2 w3] → StartRun
	up.awaitCalls(t, 1)
	awaitRunActive(t, s)

	// A revised snapshot diverges at word 3: the rollback truncates
	// committed, the finalize owes the [FINAL]-marked close steer, which
	// 409s too — the replacement is accepted.
	s.OnPartial("w1 w2 zz w4 w5 w6 w7 w8 w9")
	transcript := "the authoritative words"
	s.onEvent(speechEvent(transcript))

	// 0 start, 1 steer(409), 2 get(queued), 3 stop, 4 start(replacement),
	// 5 get(poll of the replacement)
	calls := up.awaitCalls(t, 6)
	wantClose := FinalInput(transcript)
	if calls[4].kind != "start" || calls[4].text != wantClose {
		t.Fatalf("replacement = %+v, want StartRun(%q)", calls[4], wantClose)
	}
	if calls[5].kind != "get" || calls[5].run != "run-2" {
		t.Errorf("post-replacement poll = %+v, want GetRun(run-2) — the accepted replacement must be polled", calls[5])
	}
	e := waitReply(t, replies)
	if e.Transcription == nil || *e.Transcription != "final answer" {
		t.Errorf("final reply = %+v, want the POLLED output %q", e, "final answer")
	}
	r := awaitRecord(t, rec, 1)
	if r.Outcome != "completed" || r.FirstOutputMS < 0 || r.TotalLatencyMS < 0 {
		t.Errorf("record = %+v, want completed with the polled output stamped", r)
	}
}

// Fix-wave: a stop job queued AFTER the worker exited (a late wakeword
// during the orchestrator join — onEvent stays subscribed across it) has no
// consumer: Stop() must drain the queue before the shutdown sweep, or the
// gateway run is orphaned. Pinned deterministically without a worker
// (the same code path the post-exit window takes).
func TestStop_DrainsStopJobsQueuedAfterWorkerExit(t *testing.T) {
	up := newFakeUpstream()
	rec := telemetry.NewRecorder()
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), events.NewBus(), up, rec)
	// Never started: no worker consumer ever exists — the exact shape of a
	// job queued after the worker exited. The open exchange holds a live
	// run the late wakeword must stop.
	s.mu.Lock()
	s.ex = &streamExchange{deviceID: "cam_1", runID: "run-1", runActive: true, rec: s.rec.Begin("steer", "cam_1", time.Now())}
	s.mu.Unlock()

	// The late wakeword clears prev.runActive and queues run-1 into a queue
	// with no consumer.
	s.onEvent(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "cam_2"})

	s.Stop()

	calls := up.awaitCalls(t, 1)
	if calls[0].kind != "stop" || calls[0].run != "run-1" {
		t.Errorf("Stop drained %+v, want Stop(run-1) — the post-exit job was orphaned", calls[0])
	}
	up.assertNoMore(t, 150*time.Millisecond, "the drain issues exactly one stop")
	// The abandoned exchange finished "abandoned"; the fresh one "shutdown".
	snap := rec.Snapshot()
	if len(snap.Records) != 2 {
		t.Fatalf("ring holds %d record(s), want 2", len(snap.Records))
	}
	gotAbandoned, gotShutdown := false, false
	for _, r := range snap.Records {
		switch r.Outcome {
		case "abandoned":
			gotAbandoned = true
		case "shutdown":
			gotShutdown = true
		}
	}
	if !gotAbandoned || !gotShutdown {
		t.Errorf("outcomes = abandoned:%v shutdown:%v, want both true", gotAbandoned, gotShutdown)
	}
}

// Fix-wave: the mid-utterance ambiguous-start suppression is observable —
// each suppressed release moves Status().Suppressed (previously invisible:
// no counter, no log, StreamStatus idle).
func TestStreamerMode_Steer_AmbiguousSuppressionCounted(t *testing.T) {
	up := newFakeUpstream()
	up.setStartErr(fmt.Errorf("read tcp 127.0.0.1:8642: %w", syscall.ECONNRESET))
	rec := telemetry.NewRecorder()
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), events.NewBus(), up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	s.OnPartial("w1 w2 w3 w4")
	s.OnPartial("w1 w2 w3 w4 w5")
	s.OnPartial("w1 w2 w3 w4 w5 w6")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7") // locks [w1 w2 w3] → StartRun fails: reset → possibly started
	up.awaitCalls(t, 1)

	// Two further throttle releases (each re-locks >= streamMinPieceWords
	// new words past the failed start's committed prefix): both are
	// SUPPRESSED (no blind retry) and counted. The worker MERGES piece
	// signals, so the second release is queued only after the first
	// suppression landed — two counted suppressions, not one merged one.
	awaitSuppressed := func(want int) {
		t.Helper()
		deadline := time.Now().Add(5 * time.Second)
		for s.Status().Suppressed < want {
			if time.Now().After(deadline) {
				t.Fatalf("Suppressed = %d, want >= %d (the suppression must be counted)", s.Status().Suppressed, want)
			}
			time.Sleep(2 * time.Millisecond)
		}
	}
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12 w13")
	awaitSuppressed(1)
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12 w13 w14 w15 w16")
	awaitSuppressed(2)
	up.assertNoMore(t, 200*time.Millisecond, "suppressed deliveries never reach the gateway")
}

// blockingGetUpstream wraps the recording fake with a GetRun that blocks
// until the call context is done, then answers "running" (nil error) — an
// unrealistically cooperative gateway, pinned only to prove the LOOP
// advances call-by-call: every call is cut off by the per-call cap and the
// total budget (not one wedged call) ends the poll.
type blockingGetUpstream struct{ *fakeUpstream }

func (b blockingGetUpstream) GetRun(ctx context.Context, runID string) (hermes.RunStatus, error) {
	b.record(fakeCall{kind: "get", run: runID})
	<-ctx.Done()
	b.ctxCancelled.Add(1)
	return hermes.RunStatus{Status: "running"}, nil
}

// Fix-wave: streamFinalPollCallCap bounds a SINGLE GetRun — a GetRun that
// outlasts the cap is cut off by its per-call context, the loop CONTINUES,
// and the total budget (streamFinalPollTimeout) ends the poll. Removing
// the per-call WithTimeout wedges the first call until shutdown, so the
// record never finishes within the test window.
func TestFinalizePoll_PerCallCapCutsOffBlockedGetRun(t *testing.T) {
	oldCap, oldT, oldI := streamFinalPollCallCap, streamFinalPollTimeout, streamFinalPollInterval
	streamFinalPollCallCap = 30 * time.Millisecond
	streamFinalPollTimeout = 150 * time.Millisecond
	streamFinalPollInterval = 5 * time.Millisecond
	t.Cleanup(func() {
		streamFinalPollCallCap, streamFinalPollTimeout, streamFinalPollInterval = oldCap, oldT, oldI
	})
	cap := captureLogs(t)

	up := newFakeUpstream()
	rec := telemetry.NewRecorder()
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), events.NewBus(), blockingGetUpstream{up}, rec)
	s.Start()
	t.Cleanup(s.Stop)

	s.OnPartial("w1 w2 w3 w4")
	s.OnPartial("w1 w2 w3 w4 w5")
	s.OnPartial("w1 w2 w3 w4 w5 w6")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7") // locks [w1 w2 w3] → StartRun
	up.awaitCalls(t, 1)
	awaitRunActive(t, s)

	s.onEvent(speechEvent("w1 w2 w3 w4 w5 w6 w7"))

	r := awaitRecord(t, rec, 1)
	if r.Outcome != "completed" || r.FirstOutputMS >= 0 {
		t.Errorf("record = %+v, want completed without a surfaced output (budget exhaustion)", r)
	}
	if up.ctxCancelled.Load() == 0 {
		t.Error("no GetRun was released by a cancelled context — the per-call cap is not applied")
	}
	up.mu.Lock()
	gets := countGets(slices.Clone(up.calls))
	up.mu.Unlock()
	if gets < 2 {
		t.Errorf("recorded %d GetRun call(s), want >= 2 — one call consumed the whole budget (the per-call cap is not enforced)", gets)
	}
	if !cap.contains("budget exhausted") {
		t.Error("no warn logged for the exhausted poll budget")
	}
}

// An UNRECOVERABLE gateway answer (4xx: a run id the gateway no longer
// knows, a refused credential) cannot recover by retrying: the finalize
// poll gives up AT ONCE — one GetRun, one give-up WARN carrying the error
// count — the record fails honestly, and the serial delivery worker is
// released so the next utterance's StartRun begins immediately. A poll
// that retried such an answer for the whole budget held every later
// utterance behind a run the gateway had already refused.
func TestFinalizePoll_UnrecoverableStatusGivesUpAtOnce(t *testing.T) {
	shrinkPollBudgets(t, 500*time.Millisecond)
	up := newFakeUpstream()
	// A gateway restart answers 404 for the polled run id from then on.
	up.statusErr = &hermes.StatusError{Operation: "get run", Status: http.StatusNotFound}
	bus := events.NewBus()
	replies := collectReplies(bus)
	rec := telemetry.NewRecorder()
	s := NewPieceStreamerUpstream(modeCfg(ModeBatch), bus, up, rec)
	s.Start()
	t.Cleanup(s.Stop)
	cap := captureLogs(t)

	// The wake word opens the exchange (the record only exists with one).
	s.onEvent(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.onEvent(speechEvent("turn the light on now"))
	r := awaitRecord(t, rec, 1)
	if r.Outcome != "failed" {
		t.Errorf("record outcome = %q, want failed (the run's fate is unresolved)", r.Outcome)
	}
	calls := up.awaitCalls(t, 1)
	if n := countGets(calls); n != 1 {
		t.Errorf("get calls = %d, want exactly 1 — an unrecoverable status must not be retried within the budget", n)
	}
	if !cap.contains("giving up") {
		t.Error("no single give-up WARN logged for the unrecoverable poll")
	}

	// The next utterance starts at once: the worker was released after the
	// single refused poll, not after the budget.
	s.onEvent(speechEvent("and the kitchen light"))
	calls = up.awaitCalls(t, 4) // start, get(404), start, get(404)
	if calls[2].kind != "start" {
		t.Fatalf("third call = %+v, want the next utterance's StartRun", calls[2])
	}
	if gap := calls[2].at.Sub(calls[1].at); gap > 100*time.Millisecond {
		t.Errorf("next StartRun began %.0fms after the first refused GetRun — the worker waited behind the dead run's poll budget", gap.Seconds()*1000)
	}
	assertNoReplies(t, replies, "an unrecoverable poll surfaces nothing")
	up.assertNoMore(t, 100*time.Millisecond, "the refused runs get no further polls")
}

// A PERSISTENT transient outage (5xx / transport answers) caps its
// retries: CONSECUTIVE failures give the finalize poll up early, so the
// serial worker is released for the next utterance instead of being held
// for the whole poll budget — every later utterance waited behind an
// unhealthy run (reproduced: the next StartRun began 1.51 s into a 2 s
// test budget).
func TestFinalizePoll_ConsecutiveTransientErrorsGiveUpEarly(t *testing.T) {
	shrinkPollBudgets(t, 2*time.Second)
	up := newFakeUpstream()
	// A PERSISTENT non-status (transport) failure — the kind retrying
	// until the budget expired used to hold the worker for the full 2 s.
	up.statusErr = errors.New("transport: connection reset by peer")
	bus := events.NewBus()
	replies := collectReplies(bus)
	rec := telemetry.NewRecorder()
	s := NewPieceStreamerUpstream(modeCfg(ModeBatch), bus, up, rec)
	s.Start()
	t.Cleanup(s.Stop)
	cap := captureLogs(t)

	s.onEvent(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	t0 := time.Now()
	s.onEvent(speechEvent("turn the light on now"))
	r := awaitRecord(t, rec, 1)
	if r.Outcome != "failed" {
		t.Errorf("record outcome = %q, want failed (the run's fate is unresolved)", r.Outcome)
	}
	calls := up.awaitCalls(t, 6) // start + the 5 capped gets
	if n := countGets(calls); n != 5 {
		t.Errorf("get calls = %d, want exactly 5 — consecutive transient errors must cap the poll", n)
	}
	if !cap.contains("gave up after consecutive") {
		t.Error("no give-up WARN logged for the capped consecutive errors")
	}
	up.assertNoMore(t, 150*time.Millisecond, "the capped poll stops at the cap")

	// The worker was released AT THE CAP, not at the budget: a healthy
	// next utterance completes well inside the 2 s budget.
	up.mu.Lock()
	up.statusErr = nil
	up.status = hermes.RunStatus{Status: "completed", Output: "second reply"}
	up.mu.Unlock()
	s.onEvent(speechEvent("and the kitchen light"))
	e := waitReply(t, replies)
	if e.Transcription == nil || *e.Transcription != "second reply" {
		t.Fatalf("reply = %v, want %q", e.Transcription, "second reply")
	}
	if gap := time.Since(t0); gap > time.Second {
		t.Errorf("the next utterance completed %.2fs after the first close — the capped poll held the worker for the budget", gap.Seconds())
	}
}

// A 429 (rate-limited) or 408 (timed-out) poll answer is TRANSIENT, not
// permanent: the finalize poll retries it — a run that already completed
// must not lose its reply to a rate-limit blip.
func TestFinalizePoll_RateLimitedStatusIsRetried(t *testing.T) {
	shrinkPollBudgets(t, 2*time.Second)
	up := newFakeUpstream()
	up.getErrSeq = []error{
		&hermes.StatusError{Operation: "get run", Status: http.StatusTooManyRequests},
		&hermes.StatusError{Operation: "get run", Status: http.StatusRequestTimeout},
	}
	up.status = hermes.RunStatus{Status: "completed", Output: "rate-limited reply"}
	bus := events.NewBus()
	replies := collectReplies(bus)
	rec := telemetry.NewRecorder()
	s := NewPieceStreamerUpstream(modeCfg(ModeBatch), bus, up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	s.onEvent(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.onEvent(speechEvent("turn the light on now"))
	e := waitReply(t, replies)
	if e.Transcription == nil || *e.Transcription != "rate-limited reply" {
		t.Fatalf("reply = %v, want %q", e.Transcription, "rate-limited reply")
	}
	r := awaitRecord(t, rec, 1)
	if r.Outcome != "completed" {
		t.Errorf("record outcome = %q, want completed", r.Outcome)
	}
	calls := up.awaitCalls(t, 4) // start + get(429) + get(408) + get(completed)
	if n := countGets(calls); n != 3 {
		t.Errorf("get calls = %d, want 3 — rate-limited/timed-out polls must be retried", n)
	}
}
