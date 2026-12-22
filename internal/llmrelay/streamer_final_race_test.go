package llmrelay

// Regression pins for the 2026-12-15 live failure: in cumulative mode the
// "[FINAL] <transcript>" close NEVER reached the gateway (the TUI timeline
// showed the piece llm_send and the first run's agent_reply, then no second
// llm_send — the server was stopped without one). These tests pin the
// close-delivery sequences around the first cumulative run's terminal state,
// driven through the REAL hermes client against the hermetic fake gateway
// (cumGateway, streamer_cumulative_test.go). No test touches the LAN.

import (
	"testing"
	"time"

	"audioserver/internal/events"
	"audioserver/internal/stt"
	"audioserver/internal/telemetry"
)

// The task's repro: a cumulative exchange whose piece run is still
// NON-TERMINAL when the close arrives. The worker serializes the [FINAL]
// close AFTER the first run's terminal poll: EXACTLY ONE run-creating POST
// carries FinalInput(transcript) on the session (no 409, no loss), and the
// final reply surfaces as agent_reply.
func TestFinalRaceCloseDuringPiecePoll(t *testing.T) {
	shrinkPollBudgets(t, 30*time.Second)
	g := newCumGateway()
	rec := telemetry.NewRecorder()
	bus := events.NewBus()
	replies := collectReplies(bus)
	sends := collectLLMSends(bus)
	s := newCumulativeGatewayStreamer(t, g, rec, bus)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})

	// Prefix 1: the session-opening run (preamble folded).
	s.OnPartial("x. b c d")
	s.OnPartial("x. b c d e")
	runs := g.waitRuns(t, 1)
	if runs[0].input != cumulativePreamble+"\n\nx." || runs[0].session != cumTestSession {
		t.Fatalf("run 1 = %+v, want the session-opening input on session %q", runs[0], cumTestSession)
	}

	// The worker polls run-1 INSIDE the delivery; the fake keeps it running.
	g.waitEvent(t, "get:run-1")

	// The close arrives WHILE run-1 is still non-terminal (the live race).
	bus.Publish(speechEvent("x. b c d e f. g. h. i. j."))

	// The first run finishes ("no [FINAL] yet" — the live reply); the poll
	// surfaces it.
	g.complete("run-1", "ack-1")
	if e := waitReply(t, replies); e.Transcription == nil || *e.Transcription != "ack-1" {
		t.Fatalf("first reply = %v, want ack-1", e.Transcription)
	}

	// The [FINAL] close: exactly ONE run-creating POST, serialized AFTER
	// run-1's terminal poll, on the same session.
	runs = g.waitRuns(t, 2)
	if runs[1].input != FinalInput("x. b c d e f. g. h. i. j.") || runs[1].session != cumTestSession {
		t.Fatalf("close run = %+v, want the [FINAL] close on session %q", runs[1], cumTestSession)
	}
	if g.waitEvent(t, "start:run-2") < g.waitEvent(t, "getdone:run-1") {
		t.Error("[FINAL] posted before the first run's terminal poll completed")
	}
	if n := g.countEvents("run409:"); n != 0 {
		t.Errorf("%d 409 rejection(s) logged, want 0 (the close waits for the terminal poll)", n)
	}

	// The final reply surfaces as agent_reply.
	g.complete("run-2", "ack-2")
	if e := waitReply(t, replies); e.Transcription == nil || *e.Transcription != "ack-2" {
		t.Fatalf("final reply = %v, want ack-2", e.Transcription)
	}

	// ONE llm_send per delivery: cumulative, then final.
	assertSendEvent(t, waitSend(t, sends, "prefix 1"), llmSendKindCumulative, cumulativePreamble+"\n\nx.", "dev1")
	assertSendEvent(t, waitSend(t, sends, "final"), llmSendKindFinal, FinalInput("x. b c d e f. g. h. i. j."), "dev1")
	assertNoMoreLLMSends(t, sends, "the close")

	r := awaitRecord(t, rec, 1)
	if r.Outcome != "completed" || r.Sends != 2 || r.Runs != 2 {
		t.Errorf("record = %+v, want completed with sends 2, runs 2", r)
	}
}

// The 409-on-close sequence: a tight poll budget makes the piece run give
// up WHILE run-1 is still running, so the close's run-creating POST hits the
// gateway's one-active-run rule (409) and takes the single-replacement
// convention: clean up the tracked run (Stop the non-terminal one), then
// EXACTLY ONE replacement carries the SAME "[FINAL] ..." input, serialized
// after the conflicting run's terminal state, and the final reply surfaces.
func TestFinalRaceCloseStartRun409SingleReplacement(t *testing.T) {
	shrinkPollBudgets(t, 80*time.Millisecond)
	g := newCumGateway()
	rec := telemetry.NewRecorder()
	bus := events.NewBus()
	replies := collectReplies(bus)
	s := newCumulativeGatewayStreamer(t, g, rec, bus)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.OnPartial("x. b c d")
	s.OnPartial("x. b c d e")
	g.waitRuns(t, 1)
	// The piece run is ADOPTED and the poll is in flight before the close
	// arrives (a close racing the acceptance would orphan the piece run
	// and post the [FINAL] directly — a different, also-honest sequence).
	g.waitEvent(t, "get:run-1")

	// The close arrives while the piece poll is still in flight; the poll
	// gives up (80 ms budget) with run-1 still running, then the close's
	// StartRun 409s and the replacement carries the SAME [FINAL] input.
	bus.Publish(speechEvent("x. b c d e f. g. h. i. j."))
	g.waitEvent(t, "run409:"+FinalInput("x. b c d e f. g. h. i. j."))

	runs := g.waitRuns(t, 2)
	if runs[1].input != FinalInput("x. b c d e f. g. h. i. j.") || runs[1].session != cumTestSession {
		t.Fatalf("replacement = %+v, want the SAME [FINAL] input on session %q", runs[1], cumTestSession)
	}
	if n := g.countEvents("run409:"); n != 1 {
		t.Errorf("%d 409 rejection(s) logged, want exactly 1 (single replacement)", n)
	}
	g.waitEvent(t, "stop:run-1")
	if g.waitEvent(t, "start:run-2") < g.waitEvent(t, "stop:run-1") {
		t.Error("replacement posted before the conflicting run was stopped")
	}

	g.complete("run-2", "ack-2")
	if e := waitReply(t, replies); e.Transcription == nil || *e.Transcription != "ack-2" {
		t.Fatalf("final reply = %v, want ack-2", e.Transcription)
	}

	r := awaitRecord(t, rec, 1)
	if r.Outcome != "completed" {
		t.Errorf("record outcome = %q, want completed", r.Outcome)
	}
}

// The LIVE symptom repro: the close's transcript is EMPTY (the STT close
// yielded no text). Master filters the close silently — NO [FINAL] run-
// creating POST ever reaches the gateway — so the agent, which was told
// "wait for [FINAL]", holds its spoken reply forever. The close must still
// reach the LLM as the authoritative "[FINAL]" marker.
func TestFinalRaceFilteredCloseDeliversFinalMarker(t *testing.T) {
	shrinkPollBudgets(t, 30*time.Second)
	g := newCumGateway()
	rec := telemetry.NewRecorder()
	bus := events.NewBus()
	replies := collectReplies(bus)
	sends := collectLLMSends(bus)
	s := newCumulativeGatewayStreamer(t, g, rec, bus)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.OnPartial("x. b c d")
	s.OnPartial("x. b c d e")
	g.waitRuns(t, 1)
	g.complete("run-1", "ack-1")
	waitReply(t, replies)

	// The close arrives with an EMPTY transcript.
	bus.Publish(speechEvent(""))

	// Desired: the gateway receives the [FINAL] close run on the session.
	runs := g.waitRuns(t, 2)
	if runs[1].input != FinalInput("") || runs[1].session != cumTestSession {
		t.Fatalf("close run = %+v, want the [FINAL] marker on session %q", runs[1], cumTestSession)
	}
	if g.waitEvent(t, "start:run-2") < g.waitEvent(t, "getdone:run-1") {
		t.Error("[FINAL] posted before the first run's terminal poll completed")
	}
	g.complete("run-2", "ack-2")
	waitReply(t, replies)

	// The close published its llm_send (kind final) like every real delivery.
	assertSendEvent(t, waitSend(t, sends, "prefix 1"), llmSendKindCumulative, cumulativePreamble+"\n\nx.", "dev1")
	assertSendEvent(t, waitSend(t, sends, "final"), llmSendKindFinal, FinalInput(""), "dev1")
	assertNoMoreLLMSends(t, sends, "the close")

	// The record still lands "filtered" — the close's cause (a discarded
	// transcript) is the exchange's outcome whatever the marker's fate.
	r := awaitRecord(t, rec, 1)
	if r.Outcome != "filtered" || r.Sends != 2 || r.Runs != 2 {
		t.Errorf("record = %+v, want filtered with sends 2, runs 2", r)
	}
}

// The fallback-label variant of the live symptom: the STT close yielded its
// own "[transcription unavailable]" label. The marker carries the label
// verbatim (honest — it IS the transcript the STT produced) and the record
// lands "filtered".
func TestFinalRaceFallbackCloseDeliversFinalMarker(t *testing.T) {
	shrinkPollBudgets(t, 30*time.Second)
	g := newCumGateway()
	rec := telemetry.NewRecorder()
	bus := events.NewBus()
	replies := collectReplies(bus)
	sends := collectLLMSends(bus)
	s := newCumulativeGatewayStreamer(t, g, rec, bus)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.OnPartial("x. b c d")
	s.OnPartial("x. b c d e")
	g.waitRuns(t, 1)
	g.complete("run-1", "ack-1")
	waitReply(t, replies)

	// The close arrives with the STT fallback label.
	bus.Publish(speechEvent(stt.FallbackTranscript))

	runs := g.waitRuns(t, 2)
	want := FinalInput(stt.FallbackTranscript)
	if runs[1].input != want || runs[1].session != cumTestSession {
		t.Fatalf("close run = %+v, want %q on session %q", runs[1], want, cumTestSession)
	}
	g.complete("run-2", "ack-2")
	if e := waitReply(t, replies); e.Transcription == nil || *e.Transcription != "ack-2" {
		t.Fatalf("final reply = %v, want ack-2", e.Transcription)
	}
	assertSendEvent(t, waitSend(t, sends, "prefix 1"), llmSendKindCumulative, cumulativePreamble+"\n\nx.", "dev1")
	assertSendEvent(t, waitSend(t, sends, "final"), llmSendKindFinal, want, "dev1")
	assertNoMoreLLMSends(t, sends, "the close")

	r := awaitRecord(t, rec, 1)
	if r.Outcome != "filtered" {
		t.Errorf("record outcome = %q, want filtered", r.Outcome)
	}
}
