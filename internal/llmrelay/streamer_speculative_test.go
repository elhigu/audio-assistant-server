package llmrelay

// Speculative early-[FINAL] tests: the orchestrator's speech_soft_closed
// bus event (Metadata["seg"]) soft-closes the exchange by sending the last
// RAW partial snapshot as a speculative [FINAL] while the capture is still
// open; speech_resumed cancels the speculative run (direct Stop goroutine —
// never the stop queue while the worker polls). The authoritative close
// then SKIPS delivery when the spec text word-equals the final transcript
// (and was published), takes CORRECTION framing when it differs or the spec
// was cancelled, and proceeds exactly as today when no spec was dispatched.
//
// Telemetry discipline (G1): a speculative delivery NEVER MarkFinalizeds nor
// Finishes the shared record — the close's own delivery finishes it.

import (
	"sync"
	"testing"
	"time"

	"audioserver/internal/events"
	"audioserver/internal/hermes"
	"audioserver/internal/telemetry"
)

const (
	eventTypeSpeechSoftClosedT = "speech_soft_closed"
	eventTypeSpeechResumedT    = "speech_resumed"
)

func softClosedEvent(seg string) events.Event {
	return events.Event{EventType: eventTypeSpeechSoftClosedT, DeviceID: "dev1", Metadata: map[string]any{"seg": seg}}
}

func resumedEvent(seg string) events.Event {
	return events.Event{EventType: eventTypeSpeechResumedT, DeviceID: "dev1", Metadata: map[string]any{"seg": seg}}
}

// ---------------------------------------------------------------- cumulative

// Equal text: the speculative [FINAL] run completes and surfaces its reply;
// the authoritative close (word-equal transcript) SKIPS delivery — no
// [FINAL] run, no second reply — and the record finishes "completed" with
// the close's MarkFinalized (the spec delivery never finished it).
func TestSpeculative_Cumulative_EqualTextSkipsCloseDelivery(t *testing.T) {
	shrinkPollBudgets(t, 30*time.Second)
	g := newCumGateway()
	rec := telemetry.NewRecorder()
	bus := events.NewBus()
	replies := collectReplies(bus)
	sends := collectLLMSends(bus)
	s := newCumulativeGatewayStreamer(t, g, rec, bus)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.OnPartialSegment("seg-1", "turn the light on now")
	s.OnPartialSegment("seg-1", "turn the light on now please") // prev = 6 words

	bus.Publish(softClosedEvent("seg-1"))
	runs := g.waitRuns(t, 1) // the SPEC run (session-opening: preamble folded)
	wantSpec := cumulativeRunInput(true, FinalInput("turn the light on now please"))
	if runs[0].input != wantSpec {
		t.Fatalf("spec run input = %q, want %q", runs[0].input, wantSpec)
	}
	g.complete("run-1", "spec-ack")
	if e := waitReply(t, replies); e.Transcription == nil || *e.Transcription != "spec-ack" {
		t.Fatalf("spec reply = %v, want spec-ack", e.Transcription)
	}

	// Authoritative close, word-equal: delivery is SKIPPED.
	bus.Publish(speechEventSeg("turn the light on now please", "seg-1"))
	r := awaitRecord(t, rec, 1)
	if r.Outcome != "completed" {
		t.Errorf("record outcome = %q, want completed (close skipped; spec published)", r.Outcome)
	}
	// The spec delivery never touched the record's send/run counters.
	if r.Sends != 0 || r.Runs != 0 {
		t.Errorf("record sends/runs = %d/%d, want 0/0 (spec telemetry is nil-rec)", r.Sends, r.Runs)
	}
	// Exactly ONE run ever started; no [FINAL] close run; the llm_send kinds
	// are speculative only.
	time.Sleep(150 * time.Millisecond)
	if n := g.countEvents("start:"); n != 1 {
		t.Errorf("run-creating POSTs = %d, want 1 (spec only — close skipped)", n)
	}
	assertSendEvent(t, waitSend(t, sends, "spec send"), llmSendKindSpeculative, wantSpec, "dev1")
	assertNoMoreLLMSends(t, sends, "no [FINAL] close send after the skip")
	assertNoReplies(t, replies, "one reply total")
}

// Differing text: the close takes CORRECTION framing — one run carrying
// "[correction] [FINAL] <full transcript>" — and finishes the record.
func TestSpeculative_Cumulative_DiffersTextSendsCorrection(t *testing.T) {
	shrinkPollBudgets(t, 30*time.Second)
	g := newCumGateway()
	rec := telemetry.NewRecorder()
	bus := events.NewBus()
	replies := collectReplies(bus)
	s := newCumulativeGatewayStreamer(t, g, rec, bus)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.OnPartialSegment("seg-1", "turn the light on now")
	s.OnPartialSegment("seg-1", "turn the light on now please")

	bus.Publish(softClosedEvent("seg-1"))
	g.waitRuns(t, 1)
	g.complete("run-1", "spec-ack")
	waitReply(t, replies)

	// Whisper rescored: the final transcript DIFFERS from the snapshot.
	final := "turn the light on now please and then"
	bus.Publish(speechEventSeg(final, "seg-1"))
	runs := g.waitRuns(t, 2)
	want := correctionPrefix + FinalInput(final)
	if runs[1].input != want {
		t.Errorf("correction run input = %q, want %q", runs[1].input, want)
	}
	g.complete("run-2", "close-ack")
	e := waitReply(t, replies)
	if e.Transcription == nil || *e.Transcription != "close-ack" {
		t.Errorf("close reply = %v, want close-ack", e.Transcription)
	}
	r := awaitRecord(t, rec, 1)
	if r.Outcome != "completed" || r.Sends != 1 || r.Runs != 1 {
		t.Errorf("record = %+v, want completed with sends 1, runs 1 (the correction)", r)
	}
}

// Cancelled: speech_resumed stops the speculative run with a DIRECT Stop
// (the gateway logs stop:run-1); the cancelled spec publishes NOTHING, and
// the authoritative close takes correction framing EVEN when its transcript
// word-equals the spec text (R2).
func TestSpeculative_Cumulative_CancelledStopsRunAndCloseTakesCorrection(t *testing.T) {
	shrinkPollBudgets(t, 30*time.Second)
	g := newCumGateway()
	rec := telemetry.NewRecorder()
	bus := events.NewBus()
	replies := collectReplies(bus)
	s := newCumulativeGatewayStreamer(t, g, rec, bus)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.OnPartialSegment("seg-1", "turn the light on now")
	s.OnPartialSegment("seg-1", "turn the light on now please")

	bus.Publish(softClosedEvent("seg-1"))
	g.waitEvent(t, "start:run-1") // the spec run is in flight

	// The speaker resumes: the speculative run is cancelled.
	bus.Publish(resumedEvent("seg-1"))
	g.waitEvent(t, "stop:run-1") // the DIRECT Stop lands (never the stop queue)

	// The cancelled spec run published nothing (the poll sees "cancelled").
	time.Sleep(150 * time.Millisecond)
	assertNoReplies(t, replies, "a cancelled spec publishes nothing")

	// Authoritative close, word-equal to the spec text: STILL correction
	// framing (R2 — a cancelled spec's text is never trusted).
	final := "turn the light on now please"
	bus.Publish(speechEventSeg(final, "seg-1"))
	runs := g.waitRuns(t, 2)
	want := correctionPrefix + FinalInput(final)
	if runs[1].input != want {
		t.Errorf("correction run input = %q, want %q", runs[1].input, want)
	}
	g.complete("run-2", "close-ack")
	e := waitReply(t, replies)
	if e.Transcription == nil || *e.Transcription != "close-ack" {
		t.Errorf("close reply = %v, want close-ack", e.Transcription)
	}
	r := awaitRecord(t, rec, 1)
	if r.Outcome != "completed" {
		t.Errorf("record outcome = %q, want completed", r.Outcome)
	}
}

// ---------------------------------------------------------------- steer

// Steer mode, live run: the speculative [FINAL] rides as a steer into the
// live run; its completed output surfaces; the word-equal authoritative
// close SKIPS delivery (no [FINAL] steer, no fresh run).
func TestSpeculative_Steer_LiveRunEqualTextSkipsClose(t *testing.T) {
	up := newFakeUpstream()
	rec := telemetry.NewRecorder()
	bus := events.NewBus()
	replies := collectReplies(bus)
	sends := collectLLMSends(bus)
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.OnPartialSegment("seg-1", "a b c d e f")
	s.OnPartialSegment("seg-1", "a b c d e f g") // locks [a b c] (delta 3 >= floor) → run-1; prev = 7 words
	awaitRunActive(t, s)
	drainSends(sends) // the piece run's "start" llm_send already fired — drop it

	// Terminal-check poll: running. Final poll: completed with the spec reply.
	up.setStatusSeq([]hermes.RunStatus{
		{Status: "running"},
		{Status: "completed", Output: "spec-ack"},
	})
	bus.Publish(softClosedEvent("seg-1"))

	calls := up.awaitCalls(t, 3) // start(run-1), get(term check), steer(spec)
	if calls[2].kind != "steer" || calls[2].text != FinalInput("a b c d e f g") {
		t.Fatalf("spec steer = %+v, want Steer(run-1, %q)", calls[2], FinalInput("a b c d e f g"))
	}
	if e := waitReply(t, replies); e.Transcription == nil || *e.Transcription != "spec-ack" {
		t.Fatalf("spec reply = %v, want spec-ack", e.Transcription)
	}

	// Authoritative close, word-equal: SKIP — the record finishes completed
	// with no further upstream call.
	bus.Publish(speechEventSeg("a b c d e f g", "seg-1"))
	r := awaitRecord(t, rec, 1)
	if r.Outcome != "completed" {
		t.Errorf("record outcome = %q, want completed", r.Outcome)
	}
	up.assertNoMore(t, 150*time.Millisecond, "close skipped — no [FINAL] steer or fresh run")
	assertSendEvent(t, waitSend(t, sends, "spec send"), llmSendKindSpeculative, FinalInput("a b c d e f g"), "dev1")
	assertNoMoreLLMSends(t, sends, "no final-kind send after the skip")
}

// R3 (G5): the steer close's FRESH run 409s (a conflicting run holds the
// gateway slot) — the close takes the cumulative convention: clean up the
// tracked conflict and start EXACTLY ONE replacement with the SAME input
// (never a bare Finish "failed" that drops the authoritative text).
func TestSpeculative_StartFinalRun409SingleReplacement(t *testing.T) {
	up := newFakeUpstream()
	up.startErrSeq = []error{hermes.ErrRunConflict, nil}
	up.status = hermes.RunStatus{Status: "completed", Output: "recovered"}
	rec := telemetry.NewRecorder()
	bus := events.NewBus()
	replies := collectReplies(bus)
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	bus.Publish(speechEvent("the authoritative words")) // no run ever started

	want := steerStartPreamble + "\n\n" + FinalInput("the authoritative words")
	calls := up.awaitCalls(t, 3) // start(409), start(replacement), get(poll)
	if calls[0].kind != "start" || calls[0].text != want {
		t.Fatalf("first start = %+v, want StartRun(%q)", calls[0], want)
	}
	if calls[1].kind != "start" || calls[1].text != want {
		t.Fatalf("replacement = %+v, want EXACTLY ONE replacement with the SAME input", calls[1])
	}
	if calls[2].kind != "get" {
		t.Errorf("poll = %+v, want GetRun of the replacement", calls[2])
	}
	e := waitReply(t, replies)
	if e.Transcription == nil || *e.Transcription != "recovered" {
		t.Errorf("reply = %v, want recovered", e.Transcription)
	}
	r := awaitRecord(t, rec, 1)
	if r.Outcome != "completed" {
		t.Errorf("record outcome = %q, want completed (the replacement delivered the close)", r.Outcome)
	}
	up.assertNoMore(t, 150*time.Millisecond, "one replacement only — no blind retry")
}

// ---------------------------------------------------------------- batch & drop

// Batch mode is OUT of scope (G7): a soft close in batch mode dispatches
// nothing; the close proceeds exactly as today.
func TestSpeculative_BatchMode_NoSpecDispatch(t *testing.T) {
	up := newFakeUpstream()
	rec := telemetry.NewRecorder()
	bus := events.NewBus()
	s := NewPieceStreamerUpstream(modeCfg(ModeBatch), bus, up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.OnPartialSegment("seg-1", "a b c d e f")
	bus.Publish(softClosedEvent("seg-1"))

	// The close carries the segment identity: the exchange is tagged
	// (OnPartialSegment), and a SEG-LESS close against a tagged open
	// exchange is the mispairing shape finding 1 drops (the
	// orchestrator stamps seg whenever a streaming session existed).
	tr := "a b c d e f"
	bus.Publish(speechEventSeg(tr, "seg-1"))
	calls := up.awaitCalls(t, 2) // start(batch close), get(poll)
	if calls[0].kind != "start" || calls[0].text != batchPreamble+"\n\n"+tr {
		t.Fatalf("close = %+v, want the batch close", calls[0])
	}
	r := awaitRecord(t, rec, 1)
	if r.Outcome != "completed" {
		t.Errorf("record outcome = %q, want completed", r.Outcome)
	}
	up.assertNoMore(t, 150*time.Millisecond, "batch: exactly one run — the close")
}

// G2: the speculative enqueue is NON-BLOCKING — a full spec queue DROPS the
// spec (the exchange keeps today's close path; no delivery is lost).
func TestSpeculative_FullSpecQueue_DropsAndCloseFallsBack(t *testing.T) {
	old := streamSpecDepth
	streamSpecDepth = 2
	t.Cleanup(func() { streamSpecDepth = old })

	g := newCumGateway()
	rec := telemetry.NewRecorder()
	bus := events.NewBus()
	sends := collectLLMSends(bus)
	s := newCumulativeGatewayStreamer(t, g, rec, bus)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.OnPartialSegment("seg-1", "a b c d e f g")
	s.OnPartialSegment("seg-1", "a b c d e f g h i") // locks [a b c] → prefix run

	// Occupy the worker: it polls run-1 (stays "running") inside
	// deliverCumulativeRun and never returns to the select. Fill the spec
	// queue with inert (cancelled) records so the soft close's enqueue DROPS.
	g.waitRuns(t, 1)
	// Gate on the first GET poll: only then is the worker provably inside
	// run-1's finalizeRunOutcome poll (which logs get:run-1) and not back
	// in the select that would drain specCh. Without this the fill can lose
	// a record to the select and the soft close lands instead of dropping.
	g.waitEvent(t, "get:run-1")
	for i := 0; i < streamSpecDepth; i++ {
		s.specCh <- &speculativeRecord{cancelled: true}
	}
	// The soft close arrives with the queue full: dropped (dispatched stays
	// false) — no speculative delivery, no dropped-close loss.
	bus.Publish(softClosedEvent("seg-1"))

	// The authoritative close falls back to today's path.
	final := "a b c d e f g h i"
	bus.Publish(speechEventSeg(final, "seg-1"))
	// The worker is serial: the close run only posts once run-1's poll ends.
	g.complete("run-1", "ack-1")
	runs := g.waitRuns(t, 2)
	want := cumulativeRunInput(false, FinalInput(final)) // session already opened by the prefix run
	if runs[1].input != want {
		t.Errorf("close run input = %q, want %q", runs[1].input, want)
	}
	g.complete("run-2", "ack-2")
	r := awaitRecord(t, rec, 1)
	if r.Outcome != "completed" {
		t.Errorf("record outcome = %q, want completed", r.Outcome)
	}
	// No speculative llm_send ever fired (the enqueue dropped).
	for _, e := range drainSends(sends) {
		if kind, _ := e.Metadata["kind"].(string); kind == llmSendKindSpeculative {
			t.Errorf("speculative llm_send fired despite the dropped enqueue: %+v", e)
		}
	}
}

// drainSends empties a collects channel without failing on empty.
func drainSends(ch chan events.Event) []events.Event {
	var out []events.Event
	for {
		select {
		case e := <-ch:
			out = append(out, e)
		default:
			return out
		}
	}
}

// The cancelled spec's Stop must ride a DIRECT goroutine (C2): with the
// worker wedged polling the spec run, the resume's stop still lands —
// stopCh would never be consumed while the worker polls.
func TestSpeculative_ResumeStopIsDirect_NotStopQueue(t *testing.T) {
	shrinkPollBudgets(t, 30*time.Second)
	g := newCumGateway()
	rec := telemetry.NewRecorder()
	bus := events.NewBus()
	s := newCumulativeGatewayStreamer(t, g, rec, bus)
	replies := collectReplies(bus)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.OnPartialSegment("seg-1", "turn the light on now")
	s.OnPartialSegment("seg-1", "turn the light on now please")

	bus.Publish(softClosedEvent("seg-1"))
	g.waitEvent(t, "start:run-1")
	// The worker is now INSIDE the spec run's poll (run-1 "running"): the
	// stop queue has no consumer. The resume's stop must still land.
	bus.Publish(resumedEvent("seg-1"))
	g.waitEvent(t, "stop:run-1")
	g.complete("run-1", "never") // terminal after the stop; nothing may surface
	time.Sleep(150 * time.Millisecond)
	assertNoReplies(t, replies, "the cancelled spec surfaces nothing")
}

// A DEFINITE 409 on the SPECULATIVE start must NOT poison the exchange:
// every other run-creating site checks hermes.ErrRunConflict FIRST — a
// definite rejection creates NO run, so startUncertain must stay clear and
// the close's authoritative delivery proceeds exactly as today (R3/G5:
// suppressing the close on a spec 409 would DROP the [FINAL] text even
// though the close's own StartRun succeeds).
func TestSpeculative_Steer_SpecStart409DoesNotPoisonClose(t *testing.T) {
	up := newFakeUpstream()
	up.startErrSeq = []error{hermes.ErrRunConflict, nil} // spec start 409s; the close's start succeeds
	up.status = hermes.RunStatus{Status: "completed", Output: "close-ack"}
	rec := telemetry.NewRecorder()
	bus := events.NewBus()
	replies := collectReplies(bus)
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.OnPartialSegment("seg-1", "a b c d") // prev = 4 words; single snapshot → no piece run
	bus.Publish(softClosedEvent("seg-1"))

	up.awaitCalls(t, 1) // the spec's fresh-run StartRun (409)
	time.Sleep(100 * time.Millisecond)

	// Authoritative close, same text: the spec FAILED (409) → today's path,
	// no correction framing; the close's own StartRun is NOT suppressed.
	bus.Publish(speechEventSeg("a b c d", "seg-1"))
	calls := up.awaitCalls(t, 3) // start(spec, 409), start(close), get(poll)
	if calls[0].kind != "start" || calls[1].kind != "start" || calls[2].kind != "get" {
		t.Fatalf("calls = %+v, want spec start(409), close start, close poll", calls)
	}
	wantClose := steerStartPreamble + "\n\n" + FinalInput("a b c d")
	if calls[1].text != wantClose {
		t.Errorf("close start = %q, want %q (the spec's 409 failed → today's path, no framing)", calls[1].text, wantClose)
	}
	e := waitReply(t, replies)
	if e.Transcription == nil || *e.Transcription != "close-ack" {
		t.Errorf("reply = %v, want close-ack", e.Transcription)
	}
	r := awaitRecord(t, rec, 1)
	if r.Outcome != "completed" {
		t.Errorf("record outcome = %q, want completed (the close delivered the authoritative text)", r.Outcome)
	}
	up.assertNoMore(t, 150*time.Millisecond, "no further POSTs after the close's run")
}

// Cumulative counterpart of TestSpeculative_Steer_SpecStart409DoesNotPoison-
// Close: the spec run's DEFINITE 409 must not set startUncertain — the
// cumulative close's suppress check (startUncertain && !runActive) would
// Finish the record "failed" and drop the authoritative [FINAL] text.
func TestSpeculative_Cumulative_SpecStart409DoesNotPoisonClose(t *testing.T) {
	up := newFakeUpstream()
	up.startErrSeq = []error{hermes.ErrRunConflict, nil}
	up.status = hermes.RunStatus{Status: "completed", Output: "close-ack"}
	rec := telemetry.NewRecorder()
	bus := events.NewBus()
	replies := collectReplies(bus)
	s := NewPieceStreamerUpstream(modeCfg(ModeCumulative), bus, up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.OnPartialSegment("seg-1", "a b c d")
	bus.Publish(softClosedEvent("seg-1"))

	up.awaitCalls(t, 1) // the spec's StartRun (409)
	time.Sleep(100 * time.Millisecond)

	// The close: cumOpened stayed false (the 409 opened no session), so the
	// close's run folds the preamble and carries the bare authoritative text.
	bus.Publish(speechEventSeg("a b c d", "seg-1"))
	calls := up.awaitCalls(t, 3) // start(spec, 409), start(close), get(poll)
	if calls[0].kind != "start" || calls[1].kind != "start" || calls[2].kind != "get" {
		t.Fatalf("calls = %+v, want spec start(409), close start, close poll", calls)
	}
	wantClose := cumulativeRunInput(true, FinalInput("a b c d"))
	if calls[1].text != wantClose {
		t.Errorf("close start = %q, want %q", calls[1].text, wantClose)
	}
	e := waitReply(t, replies)
	if e.Transcription == nil || *e.Transcription != "close-ack" {
		t.Errorf("reply = %v, want close-ack", e.Transcription)
	}
	r := awaitRecord(t, rec, 1)
	if r.Outcome != "completed" {
		t.Errorf("record outcome = %q, want completed (the close delivered the authoritative text)", r.Outcome)
	}
	up.assertNoMore(t, 150*time.Millisecond, "no further POSTs after the close's run")
}

// Race pin: consultSpeculative (worker side, the close's consultation) reads
// the record's mutable flags while handleSpeechResumed (bus side) writes
// rec.cancelled under s.mu — every other reader of the record takes s.mu;
// the probe drives both concurrently and fails under -race on an
// unsynchronized read.
func TestSpeculative_ConsultResume_ConcurrentNoRace(t *testing.T) {
	up := newFakeUpstream()
	bus := events.NewBus()
	s := NewPieceStreamerUpstream(modeCfg(ModeCumulative), bus, up, telemetry.NewRecorder())
	s.Start()
	t.Cleanup(s.Stop)

	rec := &speculativeRecord{seg: "seg-r", deviceID: "dev1", text: "a b c d"}
	s.mu.Lock()
	s.specs = append(s.specs, rec)
	s.mu.Unlock()

	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		for i := 0; i < 5000; i++ {
			s.handleSpeechResumed(resumedEvent("seg-r"))
		}
	}()
	go func() {
		defer wg.Done()
		for i := 0; i < 5000; i++ {
			job := finalJob{deviceID: "dev1", transcript: "a b c d", spec: rec}
			_ = s.consultSpeculative(&job)
		}
	}()
	wg.Wait()
}
