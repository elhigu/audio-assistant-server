package llmrelay

// llm_send event tests: EVERY real delivery of text to the LLM publishes
// ONE llm_send bus event (Transcription = the exact text sent, Metadata =
// {"kind", "mode"}), recorded through the evrec seam before the publish;
// paths that send nothing (suppressed/ambiguous refusals, steerSendNone)
// publish nothing. Hermetic — the recording fake stands in for the client.

import (
	"encoding/json"
	"fmt"
	"reflect"
	"strings"
	"syscall"
	"testing"
	"time"

	"audioserver/internal/events"
	"audioserver/internal/hermes"
	"audioserver/internal/telemetry"
)

// collectLLMSends subscribes an llm_send collector to the bus.
func collectLLMSends(bus *events.Bus) chan events.Event {
	ch := make(chan events.Event, 64)
	bus.Subscribe(func(e events.Event) {
		if e.EventType == eventTypeLLMSend {
			select {
			case ch <- e:
			default:
			}
		}
	})
	return ch
}

func waitSend(t *testing.T, ch chan events.Event, what string) events.Event {
	t.Helper()
	select {
	case e := <-ch:
		return e
	case <-time.After(5 * time.Second):
		t.Fatalf("no llm_send event arrived (%s)", what)
		return events.Event{}
	}
}

// assertSendEvent pins the llm_send contract: type, device, the EXACT text,
// and the string kind/mode metadata.
func assertSendEvent(t *testing.T, e events.Event, kind, text, device string) {
	t.Helper()
	if e.EventType != eventTypeLLMSend {
		t.Errorf("event type = %q, want llm_send", e.EventType)
	}
	if e.DeviceID != device {
		t.Errorf("device_id = %q, want %q", e.DeviceID, device)
	}
	if e.Transcription == nil || *e.Transcription != text {
		t.Errorf("transcription = %v, want %q", e.Transcription, text)
	}
	k, _ := e.Metadata["kind"].(string)
	m, _ := e.Metadata["mode"].(string)
	if k != kind {
		t.Errorf("metadata kind = %q, want %q", k, kind)
	}
	if m == "" {
		t.Errorf("metadata mode is not a string: %v", e.Metadata["mode"])
	}
}

// assertNoMoreLLMSends fails on any llm_send still queued after a window.
func assertNoMoreLLMSends(t *testing.T, ch chan events.Event, what string) {
	t.Helper()
	time.Sleep(150 * time.Millisecond)
	for {
		select {
		case e := <-ch:
			t.Errorf("unexpected llm_send (%s): %+v", what, e)
		default:
			return
		}
	}
}

// steer mode: the scripted piece sequence yields llm_send events IN ORDER —
// "start" (first run text), "steer" (the delta), "correction" (the
// rollback correction) and the "[FINAL] …" close as "final" — each
// carrying the EXACT text handed upstream, and the events Store recorder
// receives the same events (record-then-publish).
func TestStreamerLLMSend_SteerStartSteerCorrection(t *testing.T) {
	up := newFakeUpstream()
	up.setStatusSeq([]hermes.RunStatus{
		{Status: "running"},                   // pre-close check: the run is LIVE
		{Status: "completed", Output: "done"}, // the poll's terminal output
	})
	bus := events.NewBus()
	sends := collectLLMSends(bus)
	replies := collectReplies(bus)
	rec := &captureRecorder{}
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, nil)
	s.SetEventRecorder(rec)
	s.Start()
	t.Cleanup(s.Stop)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})

	// Lock [a b c d] → StartRun: ONE "start" event with the run input.
	s.OnPartial("a b c d")
	s.OnPartial("a b c d e")
	s.OnPartial("a b c d e f g")
	s.OnPartial("a b c d e f g h")
	awaitRunActive(t, s)
	awaitSentPrefix(t, s, 4)
	var got []events.Event
	e := waitSend(t, sends, "start")
	assertSendEvent(t, e, llmSendKindStart, steerStartPreamble+"\n\na b c d", "dev1")
	if md, _ := e.Metadata["mode"].(string); md != string(ModeSteer) {
		t.Errorf("metadata mode = %q, want steer", md)
	}
	got = append(got, e)

	// The next throttle release steers the DELTA: ONE "steer" event with
	// exactly the undelivered words.
	s.OnPartial("a b c d e f g h i1")
	s.OnPartial("a b c d e f g h i1 j1")
	s.OnPartial("a b c d e f g h i1 j1 k1")
	awaitSentPrefix(t, s, 7)
	e = waitSend(t, sends, "steer")
	assertSendEvent(t, e, llmSendKindSteer, "e f g", "dev1")
	got = append(got, e)

	// A snapshot revising LOCKED word "c"→"x" (finding 5: a speculative-
	// tail revision alone no longer rolls back) rolls the exchange back to
	// []; the re-lock past the truncation releases the [correction] steer:
	// ONE "correction" event with the FULL corrected committed text.
	s.OnPartial("a b x d e f g h i1")
	s.OnPartial("a b x d e f g h i1 j1")
	awaitSentPrefix(t, s, 6)
	e = waitSend(t, sends, "correction")
	assertSendEvent(t, e, llmSendKindCorrection, correctionPrefix+"a b x d e f", "dev1")
	got = append(got, e)

	// The authoritative close (the exchange had a rollback) steers the
	// [FINAL]-marked transcript: ONE "final" event with the close text,
	// then the polled reply surfaces.
	tr := "a b x d e f g h i1 j1"
	bus.Publish(speechEvent(tr))
	e = waitSend(t, sends, "the [FINAL] close")
	assertSendEvent(t, e, llmSendKindFinal, FinalInput(tr), "dev1")
	got = append(got, e)

	r := waitReply(t, replies)
	if r.Transcription == nil || *r.Transcription != "done" {
		t.Errorf("agent reply = %v, want the polled run output", r.Transcription)
	}
	assertNoMoreLLMSends(t, sends, "steer emits exactly the four deliveries")

	// The 12-key contract: an llm_send marshals to twelve keys with the
	// small {"kind","mode"} metadata overlay.
	raw, err := json.Marshal(got[0])
	if err != nil {
		t.Fatalf("marshal llm_send: %v", err)
	}
	var keys map[string]json.RawMessage
	if err := json.Unmarshal(raw, &keys); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if len(keys) != 12 {
		t.Errorf("llm_send marshalled to %d keys, want the 12-key contract", len(keys))
	}
	if string(keys["metadata"]) != `{"kind":"start","mode":"steer"}` {
		t.Errorf("metadata = %s, want {\"kind\":\"start\",\"mode\":\"steer\"}", keys["metadata"])
	}

	// The events Store recorder received the SAME events as the bus
	// (record-then-publish, in order). The recorder also sees the
	// agent_reply publishAgentReply records — compare the llm_sends only.
	var recorded []events.Event
	for _, e := range rec.snapshot() {
		if e.EventType == eventTypeLLMSend {
			recorded = append(recorded, e)
		}
	}
	if len(recorded) != len(got) {
		t.Fatalf("recorder holds %d llm_send events, want %d", len(recorded), len(got))
	}
	for i := range got {
		if recorded[i].EventType != got[i].EventType ||
			recorded[i].DeviceID != got[i].DeviceID ||
			!reflect.DeepEqual(recorded[i].Transcription, got[i].Transcription) ||
			!reflect.DeepEqual(recorded[i].Metadata, got[i].Metadata) {
			t.Errorf("recorded event %d = %+v, want the published %+v", i, recorded[i], got[i])
		}
	}
}

// The suppressed/ambiguous paths publish NOTHING: an ambiguous StartRun
// failure still publishes its "start" event (the text WAS handed to the
// LLM), but every later piece release the ambiguous-start rule refuses —
// and the finalize the same rule suppresses — publish no event at all.
func TestStreamerLLMSend_SuppressedPathPublishesNothing(t *testing.T) {
	up := newFakeUpstream()
	up.setStartErr(syscall.ECONNRESET) // ambiguous: the POST may have been processed
	bus := events.NewBus()
	sends := collectLLMSends(bus)
	rec := telemetry.NewRecorder()
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})

	// The first release attempts StartRun (the locked words folded into
	// the session-opening framing): the text was handed to the LLM, so ONE
	// "start" event — even though the run's fate is then unknown (ambiguous
	// failure, no blind retry).
	s.OnPartial("a b c d")
	s.OnPartial("a b c d e")
	s.OnPartial("a b c d e f g")
	s.OnPartial("a b c d e f g h")
	up.awaitCalls(t, 1)
	e := waitSend(t, sends, "the ambiguous start attempt")
	assertSendEvent(t, e, llmSendKindStart, steerStartPreamble+"\n\na b c d", "dev1")

	// Later releases are suppressed (words owed, startUncertain, no live
	// run): nothing is sent, so NOTHING is published.
	s.OnPartial("a b c d e f g h i1")
	s.OnPartial("a b c d e f g h i1 j1")
	s.OnPartial("a b c d e f g h i1 j1 k1")
	assertNoMoreLLMSends(t, sends, "the ambiguous-start-suppressed pieces")

	// The finalize takes the same suppression branch (a run for this
	// utterance may already exist): the record fails honestly and NO
	// further event is published.
	bus.Publish(speechEvent("a b c d e f g h i1 j1 k1"))
	awaitRecord(t, rec, 1)
	assertNoMoreLLMSends(t, sends, "the finalize suppression")
}

// cumulative mode: ONE "cumulative" event per throttled prefix RUN-creating
// send (the FULL locked text; the session-opening run folds in the pinned
// preamble), and the authoritative "[FINAL] …" close run is an llm_send of
// kind "final".
func TestStreamerLLMSend_Cumulative(t *testing.T) {
	up := newFakeUpstream()
	up.status = hermes.RunStatus{Status: "completed", Output: "ack"}
	bus := events.NewBus()
	sends := collectLLMSends(bus)
	s := NewPieceStreamerUpstream(modeCfg(ModeCumulative), bus, up, nil)
	s.Start()
	t.Cleanup(s.Stop)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})

	// First throttle release: ONE run-creating send with the full locked
	// text — and ONE llm_send of kind "cumulative" carrying exactly the
	// session-opening input (preamble folded + the locked words).
	s.OnPartial("a b c d")
	s.OnPartial("a b c d e")
	s.OnPartial("a b c d e f g")
	s.OnPartial("a b c d e f g h")
	e := waitSend(t, sends, "the first cumulative prefix")
	assertSendEvent(t, e, llmSendKindCumulative, cumulativePreamble+"\n\na b c d", "dev1")
	if md, _ := e.Metadata["mode"].(string); md != string(ModeCumulative) {
		t.Errorf("metadata mode = %q, want cumulative", md)
	}

	// The next release sends the FULL cumulative text again (no preamble —
	// the session history carries it): ONE more "cumulative" event, never
	// a delta.
	s.OnPartial("a b c d e f g h i1")
	s.OnPartial("a b c d e f g h i1 j1")
	s.OnPartial("a b c d e f g h i1 j1 k1")
	e = waitSend(t, sends, "the second cumulative prefix")
	assertSendEvent(t, e, llmSendKindCumulative, "a b c d e f g", "dev1")

	// The authoritative close: ONE run "[FINAL] <transcript>" — ONE
	// llm_send of kind "final".
	bus.Publish(speechEvent("a b c d e f g h x1"))
	e = waitSend(t, sends, "the cumulative [FINAL] close")
	assertSendEvent(t, e, llmSendKindFinal, FinalInput("a b c d e f g h x1"), "dev1")
	assertNoMoreLLMSends(t, sends, "cumulative emits prefix + final events only")
}

// batch mode: piece signals send NOTHING (no events at all); the ONE final
// run is an llm_send of kind "final" carrying the transcript folded into
// the batchPreamble framing (the exact upstream input).
func TestStreamerLLMSend_Batch(t *testing.T) {
	up := newFakeUpstream()
	up.chatReply = "ok"
	bus := events.NewBus()
	sends := collectLLMSends(bus)
	s := NewPieceStreamerUpstream(modeCfg(ModeBatch), bus, up, nil)
	s.Start()
	t.Cleanup(s.Stop)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})

	// Locked words send NOTHING in batch mode — no events.
	s.OnPartial("a b c d")
	s.OnPartial("a b c d e")
	s.OnPartial("a b c d e f g")
	s.OnPartial("a b c d e f g h")
	assertNoMoreLLMSends(t, sends, "batch piece signals send nothing")

	// The close is ONE run with the framed transcript: ONE "final" event.
	bus.Publish(speechEvent("a b c d e f g h"))
	e := waitSend(t, sends, "the batch final chat")
	assertSendEvent(t, e, llmSendKindFinal, batchPreamble+"\n\na b c d e f g h", "dev1")
	if md, _ := e.Metadata["mode"].(string); md != string(ModeBatch) {
		t.Errorf("metadata mode = %q, want batch", md)
	}
	assertNoMoreLLMSends(t, sends, "batch emits exactly one final event")
}

// A 409 replacement re-delivers text to the LLM (here the server's
// pending_steer replay): the replacement run-creating POST publishes its
// own llm_send, keyed like the delivery it replaces ("steer").
func TestStreamerLLMSend_Steer409Replacement(t *testing.T) {
	up := newFakeUpstream()
	up.setSteer409(true)
	up.setStatus(hermes.RunStatus{Status: "completed", Output: "done", PendingSteer: "replayed"})
	bus := events.NewBus()
	sends := collectLLMSends(bus)
	replies := collectReplies(bus)
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, nil)
	s.Start()
	t.Cleanup(s.Stop)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})

	s.OnPartial("a b c d")
	s.OnPartial("a b c d e")
	s.OnPartial("a b c d e f g")
	s.OnPartial("a b c d e f g h")
	awaitRunActive(t, s)
	awaitSentPrefix(t, s, 4)
	e := waitSend(t, sends, "start")
	assertSendEvent(t, e, llmSendKindStart, steerStartPreamble+"\n\na b c d", "dev1")

	// The delta steer gets 409'd: its event was already published (the
	// text was handed to the LLM), and the replacement run — started with
	// the pending_steer replay — publishes its OWN "steer" event.
	s.OnPartial("a b c d e f g h i1")
	s.OnPartial("a b c d e f g h i1 j1")
	s.OnPartial("a b c d e f g h i1 j1 k1")
	e = waitSend(t, sends, "the 409'd delta")
	assertSendEvent(t, e, llmSendKindSteer, "e f g", "dev1")
	e = waitSend(t, sends, "the 409 replacement")
	assertSendEvent(t, e, llmSendKindSteer, "replayed", "dev1")
	if r := waitReply(t, replies); r.Transcription == nil || *r.Transcription != "done" {
		t.Errorf("agent reply = %v, want the dead run's surfaced output", r.Transcription)
	}
	assertNoMoreLLMSends(t, sends, "the 409 path emits start + steer + replacement only")
}

// Wiring pin (mirrors TestStreamer_PublishAgentReply_RecordsBeforePublish):
// publishLLMSend records into the EventRecorder BEFORE publishing on the
// bus, with the exact text and the {"kind","mode"} metadata.
func TestStreamer_PublishLLMSend_RecordsBeforePublish(t *testing.T) {
	bus := events.NewBus()
	rec := &captureRecorder{}
	var recordedAtPublish []events.Event
	var published events.Event
	bus.Subscribe(func(e events.Event) {
		published = e
		recordedAtPublish = rec.snapshot()
	})
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, nil, nil)
	s.SetEventRecorder(rec)

	s.publishLLMSend("dev1", ModeSteer, llmSendKindSteer, "delta text")

	got := rec.snapshot()
	if len(got) != 1 {
		t.Fatalf("recorder holds %d events, want exactly 1", len(got))
	}
	e := got[0]
	if e.EventType != eventTypeLLMSend {
		t.Errorf("recorded event type = %q, want llm_send", e.EventType)
	}
	if e.DeviceID != "dev1" {
		t.Errorf("recorded device_id = %q, want dev1", e.DeviceID)
	}
	if e.Transcription == nil || *e.Transcription != "delta text" {
		t.Errorf("recorded transcription = %v, want the exact sent text", e.Transcription)
	}
	if k, _ := e.Metadata["kind"].(string); k != llmSendKindSteer {
		t.Errorf("recorded metadata kind = %q, want %q", k, llmSendKindSteer)
	}
	if m, _ := e.Metadata["mode"].(string); m != string(ModeSteer) {
		t.Errorf("recorded metadata mode = %q, want steer", m)
	}
	if !reflect.DeepEqual(recordedAtPublish, []events.Event{published}) {
		t.Error("event was not recorded before the bus publish")
	}
}

// A nil recorder keeps bus-only publishing without panicking.
func TestStreamer_PublishLLMSend_NilRecorder_NoPanic(t *testing.T) {
	bus := events.NewBus()
	sends := collectLLMSends(bus)
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, nil, nil) // no SetEventRecorder

	s.publishLLMSend("dev1", ModeCumulative, llmSendKindCumulative, "prefix text")

	e := waitSend(t, sends, "the nil-recorder publish")
	assertSendEvent(t, e, llmSendKindCumulative, "prefix text", "dev1")
}

// A DEFINITE 409 rejection is not a delivery: the gateway answered and
// created NO run for the POST, so a rejected StartRun publishes no llm_send
// event and bumps no send/piece counter — while the gateway's single slot is
// held, every throttle release would otherwise inflate the telemetry with a
// run that never existed. The release itself still retries (the words stay
// owed and the next release posts a fresh StartRun).
func TestStreamerLLMSend_RepeatedStart409CountsNothing(t *testing.T) {
	up := newFakeUpstream()
	up.startErrSeq = []error{hermes.ErrRunConflict, hermes.ErrRunConflict, hermes.ErrRunConflict}
	up.setStatusSeq([]hermes.RunStatus{{Status: "completed", Output: "reply"}})
	bus := events.NewBus()
	replies := collectReplies(bus)
	sends := collectLLMSends(bus)
	rec := telemetry.NewRecorder()
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, up, rec)
	s.Start()
	t.Cleanup(s.Stop)

	words := []string{}
	text := func(n int) string {
		for i := len(words); i < n; i++ {
			words = append(words, fmt.Sprintf("w%d", i+1))
		}
		return strings.Join(words, " ")
	}

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})

	// Three throttle releases — three StartRun POSTs, each definitively
	// rejected (the gateway's slot is held by a run this exchange does not
	// track). Every release still retries: the words stay owed.
	s.OnPartial(text(4))
	s.OnPartial(text(5))
	s.OnPartial(text(6))
	s.OnPartial(text(7)) // release 1 locks [w1 w2 w3]
	up.awaitCalls(t, 1)
	s.OnPartial(text(12))
	s.OnPartial(text(13)) // release 2 locks [w1..w9]
	up.awaitCalls(t, 2)
	s.OnPartial(text(17))
	transcript := text(18) // release 3 locks [w1..w14]
	s.OnPartial(transcript)
	up.awaitCalls(t, 3)

	// The close delivers the authoritative transcript through a fresh run —
	// a rejected start never cost the utterance.
	bus.Publish(speechEvent(transcript))
	calls := up.awaitCalls(t, 5) // + start([FINAL] close), get(poll)
	if calls[3].kind != "start" || calls[4].kind != "get" {
		t.Fatalf("close calls = %+v, want StartRun([FINAL]) then the poll", calls[3:])
	}
	e := waitReply(t, replies)
	if e.Transcription == nil || *e.Transcription != "reply" {
		t.Fatalf("reply = %v, want %q", e.Transcription, "reply")
	}

	// A rejected start delivered nothing: NO event for it, NO counter bump —
	// only the close's own final send is counted.
	snapshot := waitSend(t, sends, "the close's final llm_send")
	assertSendEvent(t, snapshot, llmSendKindFinal, steerStartPreamble+"\n\n"+FinalInput(transcript), "dev1")
	assertNoMoreLLMSends(t, sends, "the 409'd starts")
	if n := s.Status().PiecesSent; n != 0 {
		t.Errorf("PiecesSent = %d, want 0 (a 409'd start delivered no piece)", n)
	}
	r := awaitRecord(t, rec, 1)
	if r.Outcome != "completed" || r.Sends != 1 {
		t.Errorf("record = %+v, want completed with sends 1 (the close counts once; the 409'd starts count nothing)", r)
	}
	up.assertNoMore(t, 150*time.Millisecond, "no further POSTs after the close's run")
}
