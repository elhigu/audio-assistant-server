package llmrelay

// Contract tests for the 2026-12-16 14:53 FIELD failure (steer mode,
// hermes agent): a mid-utterance live-transcript run reached terminal
// "completed" with a META reply ("[SAY] Odotetaan [FINAL]-viesti…"), and
// the [FINAL]-marked close that followed surfaced that stale meta text as
// the exchange's agent_reply (tts_skipped, nothing speakable).
//
// CONTRACT: the authoritative [FINAL] close of an exchange must surface a
// reply generated FROM it — if the live run is terminal (or its next
// terminal output predates the close, i.e. the close steer was preserved
// as pending_steer), the close rides ONE fresh run (startFinalRun) and the
// stale output is never republished as the exchange's reply. A LIVE run is
// still steered into (the clean path), and a mid-utterance reply published
// before the close is never republished as the close's reply.
//
// Reproduction evidence (diagnostics, unfixed code): the accepted-steer-on-
// a-terminal-run path (H2) published the stale meta as the exchange reply
// with NO fresh run carrying the [FINAL] text; the 409 path (H1) surfaced
// the dead payload AND started one replacement; a second terminal output
// (H3) published fresh only.

import (
	"strings"
	"testing"
	"time"

	"audioserver/internal/events"
	"audioserver/internal/hermes"
	"audioserver/internal/telemetry"
)

const (
	staleMetaOutput = "[SAY] Odotetaan [FINAL]-viesti…"
	staleTranscript = "Miten nyt puhe tuntuu toimivan? Osaatko sä vastata mulle nopeasti kaikkeen mitä mä puhun ja ottaa valot päälle?"
)

// staleDrive opens an exchange, starts the run on the first locked words,
// delivers one mid-utterance delta steer, arms the GetRun script, and
// fires the authoritative [FINAL] close — the field sequence.
func staleDrive(t *testing.T, up *fakeUpstream) (*PieceStreamer, chan events.Event, *telemetry.Recorder) {
	t.Helper()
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
	awaitRunActive(t, s)

	// Mid-utterance live-transcript delta steer.
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10") // locks [w1..w6] → delta steer
	up.awaitCalls(t, 2)

	bus.Publish(speechEvent(staleTranscript)) // the authoritative [FINAL] close
	return s, replies, rec
}

// hasFreshFinalRun reports whether a run-creating POST carries the
// framed [FINAL] close text.
func hasFreshFinalRun(t *testing.T, up *fakeUpstream) bool {
	t.Helper()
	up.mu.Lock()
	defer up.mu.Unlock()
	for _, c := range up.calls {
		if c.kind == "start" && strings.Contains(c.text, "[FINAL] "+staleTranscript) {
			return true
		}
	}
	return false
}

// FIELD SHAPE (H2): the run is TERMINAL with the meta reply when the close
// fires and the gateway ACCEPTS the steer — the close must ride ONE fresh
// run carrying FinalInput; the stale meta is never published; the
// exchange's reply is the fresh run's output; the record completes with
// the output marks stamped.
func TestSteerFinalClose_TerminalRunRidesFreshRun(t *testing.T) {
	up := newFakeUpstream()
	up.setStatusSeq([]hermes.RunStatus{
		{Status: "completed", Output: staleMetaOutput},   // the run's state at the close (stale)
		{Status: "completed", Output: "the real answer"}, // the fresh run's terminal output
	})
	_, replies, rec := staleDrive(t, up)

	e := waitReply(t, replies)
	if e.Transcription == nil || *e.Transcription != "the real answer" {
		t.Fatalf("agent_reply = %v, want the FRESH run's output — the stale meta %q must never be republished as the close's reply", e.Transcription, staleMetaOutput)
	}
	assertNoReplies(t, replies, "the stale meta reply is never published")

	// ONE fresh run-creating POST carries the framed [FINAL] close text.
	if !hasFreshFinalRun(t, up) {
		t.Error("no run-creating POST carries the [FINAL] close text: the accepted steer on a terminal run left the close riding nowhere")
	}
	calls := up.awaitCalls(t, 5) // start, delta steer, close check, fresh run, poll
	if calls[3].kind != "start" || calls[3].text != steerStartPreamble+"\n\n"+FinalInput(staleTranscript) {
		t.Errorf("fresh run = %+v, want StartRun(preamble + FinalInput) — the close rides a fresh run", calls[3])
	}
	if calls[4].kind != "get" {
		t.Errorf("fresh-run poll = %+v, want GetRun of the fresh run", calls[4])
	}
	up.assertNoMore(t, 150*time.Millisecond, "one fresh run only — no blind retry")

	r := awaitRecord(t, rec, 1)
	if r.Outcome != "completed" || r.Runs != 2 || r.Sends != 3 || r.Steers != 1 {
		t.Errorf("record = %+v, want completed, runs 2 (session + fresh), sends 3, steers 1", r)
	}
	if r.FirstOutputMS < 0 || r.TotalLatencyMS < 0 {
		t.Errorf("telemetry marks missing: %+v", r)
	}
}

// FINISHING RACE: the run was LIVE at the close check, the [FINAL] steer
// was ACCEPTED but landed as the run finished — the gateway preserved it
// (pending_steer) and the terminal output predates the close. The stale
// output must not be published; the close rides ONE fresh run.
func TestSteerFinalClose_PreservedCloseSteerRidesFreshRun(t *testing.T) {
	closeText := FinalInput(staleTranscript)
	up := newFakeUpstream()
	up.setStatusSeq([]hermes.RunStatus{
		{Status: "running"}, // live at the close check
		{Status: "completed", Output: staleMetaOutput, PendingSteer: closeText}, // the run finished WITHOUT the close
		{Status: "completed", Output: "the real answer"},                        // the fresh run's output
	})
	_, replies, rec := staleDrive(t, up)

	e := waitReply(t, replies)
	if e.Transcription == nil || *e.Transcription != "the real answer" {
		t.Fatalf("agent_reply = %v, want the FRESH run's output — a preserved (pending) close steer means the terminal output predates the close", e.Transcription)
	}
	assertNoReplies(t, replies, "the stale meta reply is never published")
	if !hasFreshFinalRun(t, up) {
		t.Error("no run-creating POST carries the [FINAL] close text after the preserved-steer detection")
	}

	r := awaitRecord(t, rec, 1)
	if r.Outcome != "completed" || r.FirstOutputMS < 0 {
		t.Errorf("record = %+v, want completed with the fresh output stamped", r)
	}
}

// PRESERVATION: a LIVE run at the close is still steered into (the clean
// path), and a mid-utterance reply published BEFORE the close (the dead
// run's surfaced payload after a piece-level 409) is never republished as
// the close's reply — the close's own fresh reply alone surfaces.
func TestSteerFinalClose_LiveRunSteered_MidUtteranceReplyNotRepublished(t *testing.T) {
	up := newFakeUpstream()
	up.steer409 = true // the delta steer 409s mid-exchange
	up.setStatusSeq([]hermes.RunStatus{
		{Status: "completed", Output: "done thing"}, // the 409'd run's payload (surfaces mid-exchange)
		{Status: "running"},                         // the replacement is LIVE at the close check
		{Status: "completed", Output: "the close answer"},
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
	up.awaitCalls(t, 1)
	awaitRunActive(t, s)

	// Delta steer → 409 → the dead run's payload surfaces (mid-exchange).
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9")
	s.OnPartial("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10")
	e := waitReply(t, replies)
	if e.Transcription == nil || *e.Transcription != "done thing" {
		t.Fatalf("mid-exchange reply = %v, want the dead run's surfaced payload", e.Transcription)
	}
	up.awaitCalls(t, 4) // start, steer(409), get, start(replacement)

	// The close: the replacement run is LIVE — the [FINAL] steer lands in
	// it and the poll surfaces the close's own reply.
	up.setSteer409(false)
	bus.Publish(speechEvent(staleTranscript))
	e = waitReply(t, replies)
	if e.Transcription == nil || *e.Transcription != "the close answer" {
		t.Fatalf("close reply = %v, want the close's own fresh reply", e.Transcription)
	}
	assertNoReplies(t, replies, "the mid-utterance reply is not republished as the close's reply")

	calls := up.callsSnapshot()
	var closeSteer bool
	for _, c := range calls {
		if c.kind == "steer" && c.text == FinalInput(staleTranscript) {
			closeSteer = true
		}
	}
	if !closeSteer {
		t.Error("the live run was not steered with the [FINAL] close text")
	}
	r := awaitRecord(t, rec, 1)
	if r.Outcome != "completed" {
		t.Errorf("record = %+v, want completed", r)
	}
}
