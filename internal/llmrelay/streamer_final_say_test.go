package llmrelay

// Regression pins for the 2026-12-16 steer [FINAL] failure:
//
//  1. The [FINAL] close must carry the spoken-reply contract ON the message
//     itself (FinalInput = marker + transcript + finalSaySuffix) — the
//     bare "[FINAL] …" steer relied on session-history recall and the
//     small agent answered the fragments with a "[LOG] …" line instead, so
//     sayfence found no block and nothing was spoken (tts_skipped
//     no-say-block).
//  2. A TERMINAL close whose steer FAILS (or 409s with an unknown run
//     status) must never be dropped: the exchange is already closed, so
//     ONE fresh run carries the authoritative text (startFinalRun). The
//     old code finished the record "failed" with the close delivered
//     nowhere — the agent held its spoken reply forever.
//
// Hermetic: the recording fake stands in for the client; no LAN.

import (
	"errors"
	"strings"
	"testing"
	"time"

	"audioserver/internal/events"
	"audioserver/internal/hermes"
	"audioserver/internal/sayfence"
	"audioserver/internal/telemetry"
)

// The wire shape: marker + transcript + the SAY-contract reminder, the
// suffix separated by a blank line. The suffix is deliberately FREE of
// literal [SAY]/[/SAY] markers — a reply echoing it can never produce a
// sayfence block (strict or lenient).
func TestFinalInput_WireShape(t *testing.T) {
	const tr = "turn the lights on"
	got := FinalInput(tr)
	if !strings.HasPrefix(got, "[FINAL] "+tr) {
		t.Errorf("FinalInput = %q, want the marker straight over the transcript", got)
	}
	if !strings.Contains(got, "\n\n") || !strings.HasSuffix(got, finalSaySuffix) {
		t.Errorf("FinalInput = %q, want the SAY reminder separated by a blank line", got)
	}
	if strings.Contains(finalSaySuffix, "[SAY]") || strings.Contains(finalSaySuffix, "[/SAY]") {
		t.Errorf("finalSaySuffix = %q, want NO literal fence markers (an echo would be spoken)", finalSaySuffix)
	}
	if spoken, ok := sayfence.Parse(got); ok {
		t.Errorf("sayfence.Parse(FinalInput) = (%q, true), want no block (the suffix must never speak)", spoken)
	}
}

// steer mode, LIVE run at close: the close steers FinalInput(transcript) —
// the marker AND the on-message SAY contract (not the bare marker).
func TestSteerFinalCloseCarriesSayContract(t *testing.T) {
	up := newFakeUpstream()
	up.setStatusSeq([]hermes.RunStatus{
		{Status: "running"},                   // pre-close check: the run is LIVE
		{Status: "completed", Output: "done"}, // the poll's terminal output
	})
	bus := events.NewBus()
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, nil)
	s.Start()
	t.Cleanup(s.Stop)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.OnPartial("a b c d")
	s.OnPartial("a b c d e")
	s.OnPartial("a b c d e f g")
	s.OnPartial("a b c d e f g h")
	awaitRunActive(t, s)

	const tr = "turn the living room light on"
	bus.Publish(speechEvent(tr))
	calls := up.awaitCalls(t, 4) // start, get(close check), steer(close), get(poll)
	if calls[2].kind != "steer" || calls[2].text != FinalInput(tr) {
		t.Fatalf("finalize steer = %+v, want Steer(%q)", calls[2], FinalInput(tr))
	}
	if !strings.Contains(calls[2].text, "[FINAL] ") || !strings.Contains(calls[2].text, "SAY") {
		t.Errorf("finalize steer text = %q, want the [FINAL] marker AND the SAY reminder", calls[2].text)
	}
}

// steer mode, NO run at close: the fresh run's wire input is the steer
// preamble folded over FinalInput(transcript).
func TestSteerNoRunCloseWireShape(t *testing.T) {
	up := newFakeUpstream()
	up.status = hermes.RunStatus{Status: "completed", Output: "done"}
	bus := events.NewBus()
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, nil)
	s.Start()
	t.Cleanup(s.Stop)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	const tr = "turn the lights on"
	bus.Publish(speechEvent(tr))
	calls := up.awaitCalls(t, 2) // start(close run), get(poll)
	want := steerStartPreamble + "\n\n" + FinalInput(tr)
	if calls[0].kind != "start" || calls[0].text != want {
		t.Fatalf("no-run close = %+v, want StartRun(%q)", calls[0], want)
	}
}

// D1: the terminal close's steer ERRORS — the close must fall back to ONE
// fresh run carrying the framed [FINAL] text, and the record must not land
// "failed" with the authoritative text delivered nowhere.
func TestSteerFinalCloseSurvivesSteerError(t *testing.T) {
	up := newFakeUpstream()
	up.steerErr = errors.New("steer channel down") // set before Start (script field)
	up.setStatusSeq([]hermes.RunStatus{
		{Status: "running"},                        // pre-close check: the run is LIVE
		{Status: "completed", Output: "recovered"}, // the fallback run's terminal output
	})
	rec := telemetry.NewRecorder()
	bus := events.NewBus()
	replies := collectReplies(bus)
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.OnPartial("a b c d")
	s.OnPartial("a b c d e")
	s.OnPartial("a b c d e f g")
	s.OnPartial("a b c d e f g h")
	awaitRunActive(t, s)

	const tr = "the authoritative words"
	bus.Publish(speechEvent(tr))

	// start(run-1), get(close check), steer(FAILED close), start(fresh-run
	// fallback), get(poll).
	calls := up.awaitCalls(t, 5)
	if calls[2].kind != "steer" || calls[2].text != FinalInput(tr) {
		t.Fatalf("finalize steer = %+v, want the [FINAL] close steer", calls[2])
	}
	wantFallback := steerStartPreamble + "\n\n" + FinalInput(tr)
	if calls[3].kind != "start" || calls[3].text != wantFallback {
		t.Fatalf("fallback run = %+v, want exactly ONE fresh run with %q", calls[3], wantFallback)
	}
	if calls[4].kind != "get" {
		t.Errorf("fallback poll = %+v, want GetRun of the fresh run", calls[4])
	}
	// The fresh run's terminal output is the agent reply; the record
	// finishes with the POLLED outcome — not "failed" with nothing delivered.
	e := waitReply(t, replies)
	if e.Transcription == nil || *e.Transcription != "recovered" {
		t.Errorf("agent reply = %v, want the fresh run's output", e.Transcription)
	}
	r := awaitRecord(t, rec, 1)
	if r.Outcome != "completed" {
		t.Errorf("record outcome = %q, want completed (the fallback delivered the close)", r.Outcome)
	}
	up.assertNoMore(t, 150*time.Millisecond, "one fallback run only — no blind retry")
}

// D1, 409 shape: the terminal close's steer 409s AND the run status is
// unknown (GetRun errors) — the 409'd run is dead and the authoritative
// text has not been delivered anywhere, so the fallback fresh run carries
// it exactly once and its output surfaces.
func TestSteerFinalCloseSurvivesSteer409GetRunError(t *testing.T) {
	up := newFakeUpstream()
	up.steer409 = true // set before Start (script field)
	// BOTH GetRuns fail: the pre-close check (unknown → steer as before)
	// and the 409's status probe (unknown → the dead run is untrustworthy).
	up.getErrSeq = []error{errors.New("run status unknown"), errors.New("run status unknown")}
	up.status = hermes.RunStatus{Status: "completed", Output: "recovered"}
	rec := telemetry.NewRecorder()
	bus := events.NewBus()
	replies := collectReplies(bus)
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.OnPartial("a b c d")
	s.OnPartial("a b c d e")
	s.OnPartial("a b c d e f g")
	s.OnPartial("a b c d e f g h")
	awaitRunActive(t, s)

	const tr = "the authoritative words"
	bus.Publish(speechEvent(tr))

	// start(run-1), get(close check, UNKNOWN), steer(409), get(status
	// UNKNOWN), start(fresh-run fallback), get(poll of the fallback).
	calls := up.awaitCalls(t, 6)
	if calls[2].kind != "steer" || calls[2].text != FinalInput(tr) {
		t.Fatalf("finalize steer = %+v, want the [FINAL] close steer", calls[2])
	}
	if calls[3].kind != "get" {
		t.Fatalf("409 handling = %+v, want GetRun(run-1)", calls[3])
	}
	wantFallback := steerStartPreamble + "\n\n" + FinalInput(tr)
	if calls[4].kind != "start" || calls[4].text != wantFallback {
		t.Fatalf("fallback run = %+v, want exactly ONE fresh run with %q", calls[4], wantFallback)
	}
	e := waitReply(t, replies)
	if e.Transcription == nil || *e.Transcription != "recovered" {
		t.Errorf("agent reply = %v, want the fresh run's output", e.Transcription)
	}
	r := awaitRecord(t, rec, 1)
	if r.Outcome != "completed" {
		t.Errorf("record outcome = %q, want completed (the fallback delivered the close)", r.Outcome)
	}
	up.assertNoMore(t, 150*time.Millisecond, "one fallback run only — no blind retry")
}
