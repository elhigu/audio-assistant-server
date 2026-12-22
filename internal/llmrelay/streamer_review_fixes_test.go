package llmrelay

// Regression tests for the five findings of the 2026-12-17 code review of
// internal/llmrelay (group A). Each test reproduces the reported failure
// against the PRE-fix behavior; see /tmp/cr-group-a-report.md for the wave's
// full write-up. Tests are named TestReviewF<N>_<scenario>.

import (
	"errors"
	"fmt"
	"slices"
	"strings"
	"syscall"
	"testing"
	"time"

	"audioserver/internal/events"
	"audioserver/internal/hermes"
	"audioserver/internal/telemetry"
)

// Finding 3 (streamer.go deliverSteerPiece steerSendStart): a DEFINITE 409
// on the FIRST run-creating POST must not be misclassified as a
// possibly-started (ambiguous) failure. Pre-fix: startRunAmbiguous folds
// ErrRunConflict into "possibly started" → startUncertain → every later
// release is suppressed, the close's fresh run is suppressed too, and the
// utterance is silently dropped even though the gateway demonstrably
// created NO run for the POST. Post-fix: ErrRunConflict is checked before
// the ambiguity test (as on every other run-creating site): the words
// stay owed, the next throttle release retries with a fresh StartRun, and
// the authoritative close delivers.
func TestReviewF3_SteerFirstStart409DoesNotDropUtterance(t *testing.T) {
	up := newFakeUpstream()
	conflict := fmt.Errorf("hermes: start run: %w", hermes.ErrRunConflict)
	up.startErrSeq = []error{conflict} // the FIRST start 409s; later starts succeed
	up.setStatusSeq([]hermes.RunStatus{
		{Status: "running"},                    // pre-close freshness probe: LIVE
		{Status: "completed", Output: "reply"}, // the close poll's terminal output
	})
	bus := events.NewBus()
	replies := collectReplies(bus)
	rec := telemetry.NewRecorder()
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	// The first throttle release starts the run — the gateway 409s it.
	s.OnPartial("w1 w2 w3 w4")
	s.OnPartial("w1 w2 w3 w4 w5")
	s.OnPartial("w1 w2 w3 w4 w5 w6")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7") // locks [w1 w2 w3] → StartRun (409)
	up.awaitCalls(t, 1)

	// Pre-fix the exchange is flagged startUncertain here and the next
	// release is SUPPRESSED (no second call ever — the utterance dies);
	// post-fix the definite rejection leaves the words owed and the next
	// release retries with a fresh StartRun.
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12 w13")
	calls := up.awaitCalls(t, 2)
	if calls[1].kind != "start" {
		t.Fatalf("second release = %+v, want a fresh StartRun — a definite 409 created no run (no blind retry, no suppression)", calls[1])
	}
	if n := s.Status().Suppressed; n != 0 {
		t.Errorf("Suppressed = %d, want 0 (a definite 409 is not an ambiguous start)", n)
	}
	awaitRunActive(t, s)

	// The close delivers the authoritative transcript and the reply
	// surfaces (pre-fix: "finalize suppressed", no reply, record failed).
	s.onEvent(speechEvent("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12 w13"))
	calls = up.awaitCalls(t, 5) // + get(probe) steer([FINAL]) get(poll)
	if calls[2].kind != "get" || calls[3].kind != "steer" || calls[3].text != FinalInput("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12 w13") {
		t.Fatalf("close calls = %+v, want get(probe), Steer with the [FINAL] text, then the poll", calls[2:5])
	}
	e := waitReply(t, replies)
	if e.Transcription == nil || *e.Transcription != "reply" {
		t.Fatalf("reply = %v, want %q", e.Transcription, "reply")
	}
	r := awaitRecord(t, rec, 1)
	if r.Outcome != "completed" {
		t.Errorf("record outcome = %q, want completed", r.Outcome)
	}
	up.assertNoMore(t, 150*time.Millisecond, "no further POSTs after the close's run")
}

// Finding 4 (streamer.go finalizeRunOutcome): ONE transient GetRun error
// (a connection reset, a per-call cap timeout) must not abandon the reply —
// the poll RETRIES within the 2-minute budget and surfaces the run's
// terminal output. Pre-fix: the first poll error returned ("completed",
// false) with no retry, nothing was published, and the record still landed
// "completed". Post-fix: the retry sees the terminal status and the reply
// arrives.
func TestReviewF4_TransientPollErrorRetriedWithinBudget(t *testing.T) {
	up := newFakeUpstream()
	// The FIRST poll errors (a connection reset); the retry falls back to
	// the scripted terminal status.
	up.getErrSeq = []error{fmt.Errorf("read tcp 127.0.0.1:8642: %w", syscall.ECONNRESET)}
	up.setStatus(hermes.RunStatus{Status: "completed", Output: "the answer"})
	bus := events.NewBus()
	replies := collectReplies(bus)
	s := NewPieceStreamerUpstream(modeCfg(ModeBatch), bus, up, nil)
	s.Start()
	t.Cleanup(s.Stop)

	// A batch close with no open exchange: ONE run, polled to terminal.
	s.onEvent(speechEvent("turn the light on now"))
	e := waitReply(t, replies)
	if e.Transcription == nil || *e.Transcription != "the answer" {
		t.Fatalf("reply = %v, want the retried poll's output %q (pre-fix the first poll error abandoned the reply)", e.Transcription, "the answer")
	}
	calls := up.awaitCalls(t, 2) // start + BOTH polls
	if n := countGets(calls); n < 2 {
		t.Errorf("get calls = %d, want >= 2 (the transient error must be retried within the budget)", n)
	}
	up.assertNoMore(t, 150*time.Millisecond, "the retry surfaced the reply; no further calls")
}

// Finding 4 (outcome half): when the retry budget EXPIRES with the poll
// still erroring, the run's fate — and the reply — are unknown: the record
// lands "failed" honestly. Pre-fix: the first poll error recorded
// "completed" for a reply that was never surfaced.
func TestReviewF4_PersistentPollErrorFailsRecord(t *testing.T) {
	shrinkPollBudgets(t, 80*time.Millisecond)
	up := newFakeUpstream()
	up.statusErr = errors.New("gateway unreachable") // every poll errors
	bus := events.NewBus()
	replies := collectReplies(bus)
	rec := telemetry.NewRecorder()
	s := NewPieceStreamerUpstream(modeCfg(ModeBatch), bus, up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	// A wake word opens the exchange (the record only exists with one).
	s.onEvent(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.onEvent(speechEvent("turn the light on now"))
	r := awaitRecord(t, rec, 1)
	if r.Outcome != "failed" {
		t.Errorf("record outcome = %q, want failed (a poll that never resolved leaves the reply unknown)", r.Outcome)
	}
	assertNoReplies(t, replies, "a never-resolved poll surfaces nothing")
	calls := up.awaitCalls(t, 1)
	if n := countGets(calls); n < 3 {
		t.Errorf("get calls = %d, want >= 3 (the poll must retry within the shrunken budget)", n)
	}
}

// Finding 5 (streamer.go OnPartialSegment): a revision in the SPECULATIVE
// tail ("lights"→"light") collapses the confirmed region (the margin
// truncates it) WITHOUT touching the locked words. The old rollback check
// read that collapse as a locked-prefix revision: it rolled back words
// that did not change (from_words=4 → to_words=1) and queued a bogus
// [correction]. Post-fix the rollback fires only when committed is no
// longer a word-level prefix of the NEW SNAPSHOT — the review's exact
// scenario keeps [turn on the kitchen] locked, silent, and correction-free.
func TestReviewF5_TailRevisionKeepsUnchangedLockedWords(t *testing.T) {
	cap := captureLogs(t)
	s := NewPieceStreamer(enabledCfg("http://127.0.0.1:1"), events.NewBus())

	// "turn on the kitchen lights please now" twice: the second
	// snapshot's margin locks [turn on the kitchen] (4 words).
	s.OnPartial("turn on the kitchen lights please now")
	s.OnPartial("turn on the kitchen lights please now")
	want := []string{"turn", "on", "the", "kitchen"}
	if got := lockedWords(t, s); !slices.Equal(got, want) {
		t.Fatalf("committed = %v, want %v", got, want)
	}

	// The tail revision: confirmed collapses to [turn] (common prefix 4,
	// margin 1) — but the LOCKED words are intact in the snapshot.
	s.OnPartial("turn on the kitchen light please now")
	if got := lockedWords(t, s); !slices.Equal(got, want) {
		t.Errorf("committed after the tail revision = %v, want the unchanged locked words %v", got, want)
	}
	if cap.contains("rolled back") {
		t.Error("rollback warn fired for a speculative-tail revision — locked words that did not change must not roll back")
	}
	s.mu.Lock()
	corr := s.ex.correctionPending
	s.mu.Unlock()
	if corr {
		t.Error("correctionPending set by a tail revision (would steer a bogus [correction])")
	}

	// The revision flows in as normally re-confirmed words: more snapshots
	// re-lock past it and committed ADVANCES with the original locked
	// prefix intact — no correction.
	s.OnPartial("turn on the kitchen light please now more")
	s.OnPartial("turn on the kitchen light please now more words")
	s.OnPartial("turn on the kitchen light please now more words yet")
	s.OnPartial("turn on the kitchen light please now more words yet anyway")
	if got := lockedWords(t, s); !slices.Equal(got, []string{"turn", "on", "the", "kitchen", "light", "please", "now"}) {
		t.Errorf("committed = %v, want the locked prefix intact plus the re-confirmed revision words", got)
	}
}

// A late close for a segment whose exchange was RETIRED (abandoned by a
// wake retrigger) is delivered as its OWN fresh exchange on the event's
// device — the retired utterance's transcript is a real command ("turn off
// the kitchen lights"), and dropping it silenced it. The open exchange
// keeps its own pending close, and seg-2's flow is untouched. (Closing the
// OPEN exchange instead would steer utterance 1's text into utterance 2's
// run.)
func TestReviewF1_RetiredSegmentCloseDeliveredAsOwnExchange(t *testing.T) {
	up := newFakeUpstream()
	up.singleSlot = true // the gateway holds ONE active run (doc §5)
	up.setStatusSeq([]hermes.RunStatus{
		{Status: "running", Output: ""},                // seg-2 close's freshness probe: LIVE
		{Status: "completed", Output: "seg2 reply"},    // seg-2's close poll
		{Status: "completed", Output: "retired reply"}, // the parked retired close, drained
	})
	bus := events.NewBus()
	replies := collectReplies(bus)
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, nil)
	s.Start()
	t.Cleanup(s.Stop)

	// Utterance 1 (seg-1) under a wake word starts its run.
	s.onEvent(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.OnPartialSegment("seg-1", "a b c d")
	s.OnPartialSegment("seg-1", "a b c d e")
	s.OnPartialSegment("seg-1", "a b c d e f")
	s.OnPartialSegment("seg-1", "a b c d e f g") // locks [a b c] → StartRun
	up.awaitCalls(t, 1)
	awaitRunActive(t, s)

	// The user wakes again while seg-1's STT final is still pending: the
	// retrigger abandons seg-1's exchange (retiring its segment) and
	// queues its run stop. Wait for the stop to land BEFORE seg-2 adopts
	// a run — the fake reuses the run id, and a stop processed after the
	// adoption would clear seg-2's flag.
	s.onEvent(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	calls := up.awaitCalls(t, 2)
	if calls[1].kind != "stop" {
		t.Fatalf("retrigger stop = %+v, want Stop of the abandoned run", calls[1])
	}

	// Utterance 2 (seg-2) starts its own exchange and run.
	s.OnPartialSegment("seg-2", "x1 x2 x3 x4")
	s.OnPartialSegment("seg-2", "x1 x2 x3 x4 x5")
	s.OnPartialSegment("seg-2", "x1 x2 x3 x4 x5 x6")
	s.OnPartialSegment("seg-2", "x1 x2 x3 x4 x5 x6 x7") // locks [x1 x2 x3] → StartRun
	calls = up.awaitCalls(t, 3)
	if calls[2].kind != "start" {
		t.Fatalf("seg-2 release = %+v, want StartRun", calls[2])
	}
	awaitRunActive(t, s)

	// Utterance 1's LATE close (seg-1, retired): delivered as its OWN
	// fresh exchange — a StartRun carrying its transcript, polled to a
	// reply — NOT a steer into seg-2's run and NOT the open exchange's
	// close. The retirement is consumed by the delivery. seg-2's run
	// holds the gateway's single slot, so the close's fresh start is a
	// DEFINITE 409: the exchange is PARKED (neither failed for the
	// conflict nor merged into seg-2's run) and delivers once seg-2's own
	// close terminalized its run and freed the slot.
	closeEv := speechEventSeg("a b c d e f g", "seg-1")
	closeEv.DeviceID = "dev1"
	s.onEvent(closeEv)
	calls = up.awaitCalls(t, 4) // + start(retired close; the 409 parks it)
	if calls[3].kind != "start" || !strings.Contains(calls[3].text, "a b c d e f g") {
		t.Errorf("retired close = %+v, want a fresh StartRun carrying its transcript", calls[3])
	}
	assertNoReplies(t, replies, "retired close while seg-2's run holds the slot")

	// The open seg-2 exchange survived, and seg-2's own words keep flowing
	// into ITS OWN run (before the fix, the abandoned exchange's closure
	// pushed them into a third, implicit exchange on device "unknown").
	s.mu.Lock()
	open := s.ex != nil && s.ex.seg == "seg-2"
	s.mu.Unlock()
	if !open {
		t.Fatal("the retired segment's close closed or retagged the open seg-2 exchange")
	}
	s.OnPartialSegment("seg-2", "x1 x2 x3 x4 x5 x6 x7 x8 x9 x10")
	s.OnPartialSegment("seg-2", "x1 x2 x3 x4 x5 x6 x7 x8 x9 x10 x11")
	calls = up.awaitCalls(t, 5)
	if calls[4].kind != "steer" {
		t.Fatalf("seg-2 delta = %+v, want a steer into seg-2's own run (no third exchange)", calls[4])
	}

	// seg-2's own close delivers ITS transcript; the parked retired close
	// delivers right behind it, once the slot freed.
	s.onEvent(speechEventSeg("x1 x2 x3 x4 x5 x6 x7 x8 x9 x10 x11", "seg-2"))
	calls = up.awaitCalls(t, 10) // + get(probe) steer([FINAL]) get(poll) start(parked) get(poll)
	if calls[6].kind != "steer" || calls[6].text != FinalInput("x1 x2 x3 x4 x5 x6 x7 x8 x9 x10 x11") {
		t.Errorf("seg-2 close = %+v, want Steer with seg-2's [FINAL] text", calls[6])
	}
	if calls[8].kind != "start" || !strings.Contains(calls[8].text, "a b c d e f g") {
		t.Errorf("parked retired close = %+v, want a fresh StartRun carrying its transcript", calls[8])
	}
	e := waitReply(t, replies)
	if e.Transcription == nil || *e.Transcription != "seg2 reply" {
		t.Fatalf("reply = %v, want %q", e.Transcription, "seg2 reply")
	}
	e = waitReply(t, replies)
	if e.Transcription == nil || *e.Transcription != "retired reply" {
		t.Fatalf("reply = %v, want %q", e.Transcription, "retired reply")
	}
}

// A seg-less (buffered STT) close against a TAGGED open exchange is
// delivered as its OWN fresh exchange on the event's device, even when the
// continuation session's partial had already adopted its segment into the
// open exchange — the buffered utterance's transcript is real and must not
// be lost with only a Warn. The tagged open exchange keeps its own pending
// close.
func TestReviewF1_SeglessCloseAgainstTaggedOpenDeliveredFresh(t *testing.T) {
	up := newFakeUpstream()
	up.singleSlot = true // the gateway holds ONE active run (doc §5)
	up.setStatusSeq([]hermes.RunStatus{
		{Status: "running", Output: ""},                  // seg-2 close's freshness probe: LIVE
		{Status: "completed", Output: "seg2 reply"},      // seg-2's close poll
		{Status: "completed", Output: "unmatched reply"}, // the parked seg-less close, drained
	})
	bus := events.NewBus()
	replies := collectReplies(bus)
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, nil)
	s.Start()
	t.Cleanup(s.Stop)

	// A wake word opens an UNTAGGED exchange; the continuation session's
	// partials adopt seg-2 into it and start its run.
	s.onEvent(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.OnPartialSegment("seg-2", "a b c d")
	s.OnPartialSegment("seg-2", "a b c d e")
	s.OnPartialSegment("seg-2", "a b c d e f")
	s.OnPartialSegment("seg-2", "a b c d e f g") // locks [a b c] → StartRun
	up.awaitCalls(t, 1)
	awaitRunActive(t, s)

	// The first segment's BUFFERED close (no seg: the capture ran without
	// a streaming session) arrives while seg-2's exchange is tagged:
	// delivered as its own fresh exchange. seg-2's run holds the gateway's
	// single slot, so the fresh start is a DEFINITE 409: the exchange is
	// PARKED (neither failed for the conflict nor merged into seg-2's run)
	// and delivers once seg-2's own close terminalized its run.
	closeEv := speechEvent("buffered transcript")
	closeEv.DeviceID = "dev1"
	s.onEvent(closeEv)
	calls := up.awaitCalls(t, 2) // + start(seg-less close; the 409 parks it)
	if calls[1].kind != "start" || !strings.Contains(calls[1].text, "buffered transcript") {
		t.Errorf("seg-less close = %+v, want a fresh StartRun carrying its transcript", calls[1])
	}
	assertNoReplies(t, replies, "seg-less close while seg-2's run holds the slot")

	// The tagged open exchange survived: seg-2's own close still pairs.
	s.mu.Lock()
	open := s.ex != nil && s.ex.seg == "seg-2"
	s.mu.Unlock()
	if !open {
		t.Fatal("the seg-less close closed the open seg-2 exchange")
	}
	// seg-2's own close delivers ITS transcript; the parked seg-less close
	// delivers right behind it, once the slot freed.
	s.onEvent(speechEventSeg("a b c d e f g", "seg-2"))
	calls = up.awaitCalls(t, 7) // + get(probe) steer([FINAL]) get(poll) start(parked) get(poll)
	if calls[3].kind != "steer" || calls[3].text != FinalInput("a b c d e f g") {
		t.Errorf("seg-2 close = %+v, want Steer with seg-2's [FINAL] text", calls[3])
	}
	if calls[5].kind != "start" || !strings.Contains(calls[5].text, "buffered transcript") {
		t.Errorf("parked seg-less close = %+v, want a fresh StartRun carrying its transcript", calls[5])
	}
	e := waitReply(t, replies)
	if e.Transcription == nil || *e.Transcription != "seg2 reply" {
		t.Fatalf("reply = %v, want %q", e.Transcription, "seg2 reply")
	}
	e = waitReply(t, replies)
	if e.Transcription == nil || *e.Transcription != "unmatched reply" {
		t.Fatalf("reply = %v, want %q", e.Transcription, "unmatched reply")
	}
}

// Mismatch shapes: a close for a STRANGER segment (no sealed
// entry, not retired) whose open exchange carries a DIFFERENT tag must be
// DROPPED — the open exchange's own close is still coming, and closing it
// here mispairs BOTH closes. Pre-fix the open exchange took the stranger
// close with a Warn and the utterance lost its pairing.
func TestReviewF1_UnmatchedCloseDropped(t *testing.T) {
	up := newFakeUpstream()
	up.setStatusSeq([]hermes.RunStatus{
		{Status: "running", Output: ""},
		{Status: "completed", Output: "seg2 reply"},
	})
	bus := events.NewBus()
	replies := collectReplies(bus)
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, nil)
	s.Start()
	t.Cleanup(s.Stop)

	// One tagged exchange with a live run.
	s.OnPartialSegment("seg-2", "a b c d")
	s.OnPartialSegment("seg-2", "a b c d e")
	s.OnPartialSegment("seg-2", "a b c d e f")
	s.OnPartialSegment("seg-2", "a b c d e f g") // locks [a b c] → StartRun
	up.awaitCalls(t, 1)
	awaitRunActive(t, s)

	// The stranger close: dropped, the open exchange kept.
	s.onEvent(speechEventSeg("some other utterance", "seg-9"))
	up.assertNoMore(t, 200*time.Millisecond, "the stranger segment's close must not reach the gateway")
	s.mu.Lock()
	open := s.ex != nil
	s.mu.Unlock()
	if !open {
		t.Fatal("the unmatched close closed the open seg-2 exchange")
	}

	// seg-2's OWN close still pairs and delivers.
	s.onEvent(speechEventSeg("a b c d e f g", "seg-2"))
	calls := up.awaitCalls(t, 4) // + get(probe) steer([FINAL]) get(poll)
	if calls[2].kind != "steer" || calls[2].text != FinalInput("a b c d e f g") {
		t.Errorf("seg-2 close = %+v, want Steer with seg-2's [FINAL] text", calls[2])
	}
	e := waitReply(t, replies)
	if e.Transcription == nil || *e.Transcription != "seg2 reply" {
		t.Fatalf("reply = %v, want %q", e.Transcription, "seg2 reply")
	}
}

// Finding 2 (streamer.go deliverSpeculativeSteerIntoRun): the speculative
// [FINAL] steer COMPLETES and publishes its reply, but the run stays
// attached: speech resumes, the next delta steer 409s into the dead run,
// and handleSteer409 RE-PUBLISHES the same terminal output — the reply
// spoken twice. Post-fix the definite completion CLEARS the run (as
// beginCumulativeRun does): the resumed delta takes the fresh-StartRun
// path and nothing is re-published.
func TestReviewF2_SteerSpecCompletedRunNotRePublished(t *testing.T) {
	up := newFakeUpstream()
	up.setStatusSeq([]hermes.RunStatus{
		{Status: "running"}, // spec probe: LIVE
		{Status: "completed", Output: "speculative answer"}, // spec poll (and any later probe)
	})
	bus := events.NewBus()
	replies := collectReplies(bus)
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, nil)
	s.Start()
	t.Cleanup(s.Stop)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.OnPartialSegment("seg-1", "a b c d")
	s.OnPartialSegment("seg-1", "a b c d e")
	s.OnPartialSegment("seg-1", "a b c d e f")
	s.OnPartialSegment("seg-1", "a b c d e f g") // locks [a b c] → StartRun
	up.awaitCalls(t, 1)
	awaitRunActive(t, s)

	// The soft close dispatches the speculative [FINAL] INTO the live run;
	// the poll completes it and publishes its output.
	bus.Publish(softClosedEvent("seg-1"))
	e := waitReply(t, replies)
	if e.Transcription == nil || *e.Transcription != "speculative answer" {
		t.Fatalf("spec reply = %v, want %q", e.Transcription, "speculative answer")
	}
	up.awaitCalls(t, 4) // start, get(probe), steer(spec), get(poll)

	// Speech resumes: the resumed words must NOT steer into the completed
	// run (409 → handleSteer409 re-publishes the SAME output).
	bus.Publish(resumedEvent("seg-1"))
	up.setSteer409(true)
	s.OnPartialSegment("seg-1", "a b c d e f g h1")
	s.OnPartialSegment("seg-1", "a b c d e f g h1 i1")
	s.OnPartialSegment("seg-1", "a b c d e f g h1 i1 j1") // delta [d e f] → release
	calls := up.awaitCalls(t, 5)
	if calls[4].kind != "start" {
		t.Fatalf("resumed release = %+v, want a FRESH StartRun — the completed spec run must not be steered into (409 → the reply spoken twice)", calls[4])
	}
	assertNoReplies(t, replies, "the completed spec reply must not be spoken twice")
}

// Finding 2 (cumulative shape): the spec run completes and publishes; the
// run stays attached, so the next 409's cleanup (replaceCumulative409)
// re-publishes the SAME output. Post-fix the definite completion clears
// the run: the 409 finds no tracked conflict and starts the single
// replacement without speaking anything.
func TestReviewF2_CumulativeSpecRunNotRePublished(t *testing.T) {
	up := newFakeUpstream()
	up.setStatus(hermes.RunStatus{Status: "completed", Output: "spec-ack"})
	conflict := fmt.Errorf("hermes: start run: %w", hermes.ErrRunConflict)
	bus := events.NewBus()
	replies := collectReplies(bus)
	s := NewPieceStreamerUpstream(modeCfg(ModeCumulative), bus, up, nil)
	s.Start()
	t.Cleanup(s.Stop)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	// prev = 4 words ≥ speculativeMinWords; the locked delta (1 word) stays
	// below the piece floor — no piece run before the soft close.
	s.OnPartialSegment("seg-1", "turn the light on")
	s.OnPartialSegment("seg-1", "turn the light on")
	bus.Publish(softClosedEvent("seg-1"))
	e := waitReply(t, replies)
	if e.Transcription == nil || *e.Transcription != "spec-ack" {
		t.Fatalf("spec reply = %v, want %q", e.Transcription, "spec-ack")
	}
	up.awaitCalls(t, 2) // spec start, spec poll

	// The piece release's run 409s: the cleanup must not re-speak the
	// spec's output (pre-fix: publish #2 = "spec-ack" again, then a GetRun
	// probe of the completed run before the replacement).
	up.setStartErr(conflict)
	s.OnPartialSegment("seg-1", "turn the light on now please")
	s.OnPartialSegment("seg-1", "turn the light on now please now2") // delta [turn the light] → release
	calls := up.awaitCalls(t, 4)
	if calls[2].kind != "start" || calls[3].kind != "start" {
		t.Fatalf("calls = %+v, want the 409'd piece start and its single replacement (no GetRun probe of the completed spec run)", calls[2:4])
	}
	assertNoReplies(t, replies, "the completed spec reply must not be spoken twice")
}

// Finding 2 backstop: even when the exchange STILL tracks a run whose
// output was already published (the state finding 2's run-clear removes),
// the 409 cleanup must not re-publish it — the single replacement starts,
// nothing is spoken twice.
func TestReviewF2_Steer409SkipsAlreadyPublishedOutput(t *testing.T) {
	up := newFakeUpstream()
	up.steer409 = true
	up.setStatus(hermes.RunStatus{Status: "completed", Output: "once only"})
	bus := events.NewBus()
	replies := collectReplies(bus)
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, nil)
	s.Start()
	t.Cleanup(s.Stop)

	s.OnPartial("w1 w2 w3 w4")
	s.OnPartial("w1 w2 w3 w4 w5")
	s.OnPartial("w1 w2 w3 w4 w5 w6")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7") // locks [w1 w2 w3] → StartRun
	up.awaitCalls(t, 1)
	awaitRunActive(t, s)

	// White-box: flag the tracked run's output as published (the state a
	// speculative publish leaves behind).
	s.mu.Lock()
	s.ex.runOutputPublished = true
	s.mu.Unlock()

	// The delta release steers → 409 → the cleanup sees completed
	// "once only": the publish is SKIPPED and the single replacement still
	// starts.
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11")
	calls := up.awaitCalls(t, 4) // start, steer, get(409 probe), replacement start
	if calls[3].kind != "start" {
		t.Fatalf("calls = %+v, want the single replacement StartRun after the skipped re-publish", calls[3])
	}
	assertNoReplies(t, replies, "the already-published output must not be spoken twice")
}

// A parked close must not wait for an unrelated later utterance: when the
// gateway frees the slot with NO event (the holder's poll gave up, the run
// terminalized gateway-side), the worker's idle wake drains the queue.
func TestReviewF1a_ParkedFinalDrainsWhenSlotFreesWithoutNewUtterance(t *testing.T) {
	up := newFakeUpstream()
	up.singleSlot = true
	up.setStatusSeq([]hermes.RunStatus{{Status: "running", Output: ""}}) // always running
	rec := telemetry.NewRecorder()
	bus := events.NewBus()
	replies := collectReplies(bus)
	shrinkPollBudgets(t, 400*time.Millisecond) // seg-2's give-up is quick
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	// Utterance 1 (seg-1, the kitchen command) under a wake word; a
	// retrigger retires seg-1; utterance 2 (seg-2) takes the single slot.
	s.onEvent(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.OnPartialSegment("seg-1", "turn off the kitchen")
	s.OnPartialSegment("seg-1", "turn off the kitchen lights")
	s.OnPartialSegment("seg-1", "turn off the kitchen lights now")
	s.OnPartialSegment("seg-1", "turn off the kitchen lights now please")
	up.awaitCalls(t, 1)
	awaitRunActive(t, s)
	s.onEvent(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	up.awaitCalls(t, 2) // the retrigger's stop
	s.OnPartialSegment("seg-2", "x1 x2 x3 x4")
	s.OnPartialSegment("seg-2", "x1 x2 x3 x4 x5")
	s.OnPartialSegment("seg-2", "x1 x2 x3 x4 x5 x6")
	s.OnPartialSegment("seg-2", "x1 x2 x3 x4 x5 x6 x7")
	up.awaitCalls(t, 3)
	awaitRunActive(t, s)

	// seg-1's LATE close is a DEFINITE 409: parked behind seg-2's run.
	closeEv := speechEventSeg("turn off the kitchen lights now please", "seg-1")
	closeEv.DeviceID = "dev1"
	s.onEvent(closeEv)
	up.awaitCalls(t, 4) // + the 409 start that parks it

	// seg-2's own close: the steer is accepted, the poll GIVES UP with the
	// run still "running" (budget exhausted) — a give-up outcome releases
	// nothing and triggers no drain. Its record finishes by convention.
	closeEv2 := speechEventSeg("x1 x2 x3 x4 x5 x6 x7 x8 x9 x10 x11", "seg-2")
	closeEv2.DeviceID = "dev1"
	s.onEvent(closeEv2)
	deadline := time.Now().Add(3 * time.Second)
	for {
		done := false
		for _, r := range rec.Snapshot().Records {
			if r.Outcome == "completed" {
				done = true // seg-2's record (the only one that can complete)
			}
		}
		if done {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("seg-2's give-up finalize never finished its record")
		}
		time.Sleep(5 * time.Millisecond)
	}

	// The gateway now frees the slot BY ITSELF. No new utterance ever
	// arrives — the parked close must ride the worker's idle wake.
	up.mu.Lock()
	up.slotActive = false
	up.mu.Unlock()
	up.setStatus(hermes.RunStatus{Status: "completed", Output: "kitchen ack"})

	// Generously past the wake cadence (5s): the kitchen command delivers.
	deadline = time.Now().Add(9 * time.Second)
	for time.Now().Before(deadline) {
		select {
		case e := <-replies:
			if e.Transcription == nil || *e.Transcription != "kitchen ack" {
				t.Fatalf("reply = %v, want %q", e.Transcription, "kitchen ack")
			}
			return
		default:
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatal("parked close never drained: the slot freed with no event and no new utterance arrived (idle wake missing)")
}

// A parked close has a maximum age: beyond it the close is never delivered,
// its record fails honestly, and exactly ONE warn surfaces the expiry.
func TestReviewF1a_ParkedFinalExpiresAfterMaxAge(t *testing.T) {
	cap := captureLogs(t)
	up := newFakeUpstream()
	up.singleSlot = true
	rec := telemetry.NewRecorder()
	bus := events.NewBus()
	replies := collectReplies(bus)
	cfg := modeCfg(ModeSteer)
	cfg.ParkedFinalMaxAgeSeconds = 0.2
	origI := streamParkedRetryInterval
	streamParkedRetryInterval = 50 * time.Millisecond
	t.Cleanup(func() { streamParkedRetryInterval = origI })
	s := NewPieceStreamerUpstream(cfg, bus, up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	// One open exchange holds the slot; the seg-less close is a fresh
	// exchange whose 409 parks it.
	s.onEvent(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.OnPartialSegment("seg-2", "a b c d")
	s.OnPartialSegment("seg-2", "a b c d e")
	s.OnPartialSegment("seg-2", "a b c d e f")
	s.OnPartialSegment("seg-2", "a b c d e f g")
	up.awaitCalls(t, 1)
	awaitRunActive(t, s)
	newer := speechEvent("turn off the kitchen lights now please")
	newer.DeviceID = "dev1"
	bus.Publish(newer)
	up.awaitCalls(t, 2) // + the 409 start that parks the close

	// The record fails once the age passes the (tiny) max: no delivery,
	// one warn, no further start attempts.
	deadline := time.Now().Add(3 * time.Second)
	for {
		failed := false
		for _, r := range rec.Snapshot().Records {
			if r.Outcome == "failed" {
				failed = true
			}
		}
		if failed {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("the expired parked close's record never finished as failed")
		}
		time.Sleep(5 * time.Millisecond)
	}
	cap.mu.Lock()
	lines := slices.Clone(cap.lines)
	cap.mu.Unlock()
	n := 0
	for _, l := range lines {
		if strings.Contains(l, "expired undelivered") {
			n++
		}
	}
	if n != 1 {
		t.Errorf("expiry warn lines = %d, want exactly 1", n)
	}
	// The slot is held forever in this test (seg-2's run is never polled),
	// so every wake-retry attempt 409s and NOTHING is ever delivered.
	assertNoReplies(t, replies, "an expired parked close was delivered")
}

// Ordering: a newer UNRELATED close for the device supersedes the older
// parked close — the parked one is dropped as superseded, never delivered
// behind the newer one. (The slot holder's OWN close keeps the queue: its
// definite release drains the parked closes right behind it.)
func TestReviewF1a_NewerCloseSupersedesOlderParked(t *testing.T) {
	up := newFakeUpstream()
	up.singleSlot = true
	rec := telemetry.NewRecorder()
	bus := events.NewBus()
	replies := collectReplies(bus)
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	// seg-1 (kitchen) retired by a retrigger; seg-2 holds the slot.
	s.onEvent(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.OnPartialSegment("seg-1", "turn off the kitchen")
	s.OnPartialSegment("seg-1", "turn off the kitchen lights")
	s.OnPartialSegment("seg-1", "turn off the kitchen lights now")
	s.OnPartialSegment("seg-1", "turn off the kitchen lights now please")
	up.awaitCalls(t, 1)
	awaitRunActive(t, s)
	s.onEvent(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	up.awaitCalls(t, 2) // the retrigger's stop
	s.OnPartialSegment("seg-2", "x1 x2 x3 x4")
	s.OnPartialSegment("seg-2", "x1 x2 x3 x4 x5")
	s.OnPartialSegment("seg-2", "x1 x2 x3 x4 x5 x6")
	s.OnPartialSegment("seg-2", "x1 x2 x3 x4 x5 x6 x7")
	up.awaitCalls(t, 3)
	awaitRunActive(t, s)

	// seg-1's late close parks behind seg-2's run (409).
	closeEv := speechEventSeg("turn off the kitchen lights now please", "seg-1")
	closeEv.DeviceID = "dev1"
	s.onEvent(closeEv)
	up.awaitCalls(t, 4)

	// The gateway frees the slot; a NEWER, unrelated seg-less close
	// ("what time is it") arrives and must be delivered FIRST — the parked
	// kitchen close is superseded, never delivered behind it.
	up.mu.Lock()
	up.slotActive = false
	up.mu.Unlock()
	up.setStatus(hermes.RunStatus{Status: "completed", Output: "what time reply"})
	newer := speechEvent("what time is it")
	newer.DeviceID = "dev1"
	bus.Publish(newer)

	e := waitReply(t, replies)
	if e.Transcription == nil || *e.Transcription != "what time reply" {
		t.Fatalf("reply = %v, want %q", e.Transcription, "what time reply")
	}
	assertNoReplies(t, replies, "the superseded kitchen close delivered after a newer close")
	// Three records finish: seg-1's retirement (abandoned), the what-time
	// delivery (completed), and the superseded kitchen close. Seg-2's
	// exchange never gets a close, so it never finishes.
	r := awaitRecord(t, rec, 3)
	if r.Outcome != "completed" {
		t.Errorf("newest record = %q, want completed", r.Outcome)
	}
	snap := rec.Snapshot()
	if len(snap.Records) < 2 || snap.Records[1].Outcome != "superseded" {
		outcomes := make([]string, len(snap.Records))
		for i, rr := range snap.Records {
			outcomes[i] = rr.Outcome
		}
		t.Errorf("record outcomes (newest first) = %q, want the parked kitchen close superseded", outcomes)
	}
	starts := 0
	for _, c := range up.awaitCalls(t, 1) {
		if c.kind == "start" && strings.Contains(c.text, "kitchen") {
			starts++
		}
	}
	if starts != 1 {
		t.Errorf("kitchen start calls = %d, want 1 (only the 409 park attempt)", starts)
	}
}

// R1b: a parked close's record is never left open at shutdown — the sweep
// finishes it "shutdown" and clears the queue.
func TestReviewF1b_StopFinishesParkedFinalRecords(t *testing.T) {
	up := newFakeUpstream()
	up.singleSlot = true
	up.setStatusSeq([]hermes.RunStatus{{Status: "running", Output: ""}})
	rec := telemetry.NewRecorder()
	bus := events.NewBus()
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	// seg-2's open exchange holds the slot; the seg-less close parks.
	s.onEvent(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.OnPartialSegment("seg-2", "a b c d")
	s.OnPartialSegment("seg-2", "a b c d e")
	s.OnPartialSegment("seg-2", "a b c d e f")
	s.OnPartialSegment("seg-2", "a b c d e f g")
	up.awaitCalls(t, 1)
	awaitRunActive(t, s)
	parked := speechEvent("turn off the kitchen lights now please")
	parked.DeviceID = "dev1"
	bus.Publish(parked)
	up.awaitCalls(t, 2) // + the 409 start that parks it

	s.Stop()

	snap := rec.Snapshot()
	if len(snap.Records) != 2 {
		t.Fatalf("ring holds %d record(s), want 2 (the open exchange + the parked close)", len(snap.Records))
	}
	for i, r := range snap.Records {
		if r.Outcome != "shutdown" {
			t.Errorf("record %d outcome = %q, want shutdown", i, r.Outcome)
		}
	}
	s.mu.Lock()
	n := len(s.parkedFinals)
	s.mu.Unlock()
	if n != 0 {
		t.Errorf("parked queue holds %d close(s) after shutdown, want 0", n)
	}
}

// EVERY unmatched close — a retired segment's late close or a seg-less
// close against a tagged open exchange — is delivered with the
// "[EARLIER] " marker saying the request
// was spoken BEFORE the most recent one and interrupted. The marker is
// UNCONDITIONAL: it rides the 409 start attempt that parks the close AND
// the drained delivery behind the slot holder's close, so the two commands
// never run in silent reverse order — the agent can judge whether the
// older one still applies.
func TestReviewDOrder_ParkedCloseAfterNewerCloseCarriesMarker(t *testing.T) {
	up := newFakeUpstream()
	up.singleSlot = true
	up.setStatusSeq([]hermes.RunStatus{
		{Status: "running", Output: ""},
		{Status: "completed", Output: "seg2 reply"},
	})
	bus := events.NewBus()
	replies := collectReplies(bus)
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, nil)
	s.Start()
	t.Cleanup(s.Stop)

	// seg-1 (kitchen) retired by a retrigger; seg-2 holds the slot.
	s.onEvent(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.OnPartialSegment("seg-1", "turn off the kitchen")
	s.OnPartialSegment("seg-1", "turn off the kitchen lights")
	s.OnPartialSegment("seg-1", "turn off the kitchen lights now")
	s.OnPartialSegment("seg-1", "turn off the kitchen lights now please")
	up.awaitCalls(t, 1)
	awaitRunActive(t, s)
	s.onEvent(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	up.awaitCalls(t, 2) // the retrigger's stop
	s.OnPartialSegment("seg-2", "x1 x2 x3 x4")
	s.OnPartialSegment("seg-2", "x1 x2 x3 x4 x5")
	s.OnPartialSegment("seg-2", "x1 x2 x3 x4 x5 x6")
	s.OnPartialSegment("seg-2", "x1 x2 x3 x4 x5 x6 x7") // locks [x1 x2 x3] → StartRun
	up.awaitCalls(t, 3)
	awaitRunActive(t, s)

	// seg-1's late close parks behind seg-2's run — the 409 start attempt
	// that parks it ALREADY carries the marker (unconditional).
	closeEv := speechEventSeg("turn off the kitchen lights now please", "seg-1")
	closeEv.DeviceID = "dev1"
	s.onEvent(closeEv)
	calls := up.awaitCalls(t, 4)
	if calls[3].kind != "start" ||
		!strings.Contains(calls[3].text, "[EARLIER] turn off the kitchen lights now please") {
		t.Errorf("parking attempt = %+v, want the [EARLIER]-marked wire text", calls[3])
	}

	// seg-2's own close (the holder) is delivered FIRST; the parked
	// kitchen close then rides the post-job drain — still marked.
	closeEv2 := speechEventSeg("x1 x2 x3 x4 x5 x6 x7", "seg-2")
	closeEv2.DeviceID = "dev1"
	s.onEvent(closeEv2)
	waitReply(t, replies) // seg-2's poll surfaces its reply

	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		var lastKitchen string
		have := false
		for _, c := range up.awaitCalls(t, 1) {
			if c.kind == "start" && strings.Contains(c.text, "kitchen") {
				lastKitchen, have = c.text, true
			}
		}
		if have && strings.Contains(lastKitchen, "[EARLIER] turn off the kitchen lights now please") {
			return // the drained close carries the marker
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatal("the parked kitchen close drained after the newer close WITHOUT the [EARLIER] marker")
}

// An unmatched close delivered IMMEDIATELY (free slot) carries the marker
// in EVERY mode — pieces of the newer utterance may already have reached
// the LLM, so "earlier" is true whether the close parked or not — and the
// mode's session-opening framing explains the marker.
func TestReviewDOrder_ImmediateUnmatchedCloseCarriesMarkerEachMode(t *testing.T) {
	pre := map[SendMode]string{
		ModeSteer:      steerStartPreamble,
		ModeCumulative: cumulativePreamble,
		ModeBatch:      batchPreamble,
	}
	for _, mode := range []SendMode{ModeSteer, ModeCumulative, ModeBatch} {
		t.Run(string(mode), func(t *testing.T) {
			up := newFakeUpstream()
			up.setStatus(hermes.RunStatus{Status: "completed", Output: "ok"})
			bus := events.NewBus()
			s := NewPieceStreamerUpstream(modeCfg(mode), bus, up, nil)
			s.Start()
			t.Cleanup(s.Stop)

			// Utterance 1 (seg-1) is retired by a retrigger; the fake's
			// slot is free (no singleSlot), so its late close delivers
			// IMMEDIATELY as a fresh exchange. Batch sends nothing for
			// the partials and the retrigger queues no stop (no run).
			s.onEvent(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
			s.OnPartialSegment("seg-1", "a b c d")
			s.OnPartialSegment("seg-1", "a b c d e")
			s.OnPartialSegment("seg-1", "a b c d e f")
			s.OnPartialSegment("seg-1", "a b c d e f g") // locks [a b c] → StartRun
			if mode != ModeBatch {
				up.awaitCalls(t, 1) // the session-opening run
			}
			s.onEvent(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})

			closeEv := speechEventSeg("toggle the porch light now", "seg-1")
			closeEv.DeviceID = "dev1"
			s.onEvent(closeEv)

			deadline := time.Now().Add(5 * time.Second)
			var have string
			for time.Now().Before(deadline) {
				have = ""
				for _, c := range up.awaitCalls(t, 1) {
					if c.kind == "start" && strings.Contains(c.text, "toggle the porch light now") {
						have = c.text
					}
				}
				if have != "" {
					break
				}
				time.Sleep(10 * time.Millisecond)
			}
			if !strings.HasPrefix(have, pre[mode]+"\n\n[EARLIER] toggle the porch light now") {
				t.Fatalf("immediate unmatched close (%s mode) = %q,\nwant %q framing the [EARLIER]-marked transcript",
					mode, have, pre[mode]+"\n\n[EARLIER] toggle the porch light now")
			}
		})
	}
}

// A MATCHED close is byte-for-byte unchanged: no marker on any matched
// close (the [EARLIER] marker is for unmatched closes ONLY).
func TestReviewDOrder_MatchedCloseCarriesNoMarker(t *testing.T) {
	up := newFakeUpstream()
	// The freshness probe must see the run LIVE (the default sticky
	// "completed" would ride the terminal-close fresh-run path instead
	// of the steer).
	up.setStatusSeq([]hermes.RunStatus{
		{Status: "running", Output: ""},
		{Status: "completed", Output: "ok"},
	})
	bus := events.NewBus()
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, nil)
	s.Start()
	t.Cleanup(s.Stop)

	s.onEvent(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.OnPartialSegment("seg-1", "a b c d")
	s.OnPartialSegment("seg-1", "a b c d e")
	s.OnPartialSegment("seg-1", "a b c d e f")
	s.OnPartialSegment("seg-1", "a b c d e f g") // locks [a b c] → StartRun
	up.awaitCalls(t, 1)
	awaitRunActive(t, s)

	s.onEvent(speechEventSeg("a b c d e f g", "seg-1")) // the MATCHED close
	calls := up.awaitCalls(t, 3)                        // + get(probe) steer([FINAL])
	if calls[2].kind != "steer" || calls[2].text != FinalInput("a b c d e f g") {
		t.Fatalf("matched close = %+v, want the plain [FINAL] text", calls[2])
	}
	if strings.Contains(calls[2].text, "[EARLIER]") {
		t.Errorf("matched close carries the [EARLIER] marker: %q", calls[2].text)
	}
}

// Each session-opening preamble explains the [EARLIER] marker: the request
// was spoken BEFORE the most recent one and interrupted; act on it only if
// it still makes sense; a conflict resolves in favour of the newer request;
// a spoken reply stays optional and short.
func TestReviewDOrder_PreamblesExplainMarker(t *testing.T) {
	for name, p := range map[string]string{
		"cumulative":  cumulativePreamble,
		"steer start": steerStartPreamble,
		"batch":       batchPreamble,
	} {
		if !strings.Contains(p, "[EARLIER]") {
			t.Errorf("%s preamble does not mention the [EARLIER] marker", name)
		}
		for _, phrase := range []string{"BEFORE", "newer one wins", "optional and short"} {
			if !strings.Contains(p, phrase) {
				t.Errorf("%s preamble lacks the explanation phrase %q", name, phrase)
			}
		}
	}
}
