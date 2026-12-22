package llmrelay

// Wiring tests for the PieceStreamer against the Hermes delivery seam:
// exchange lifecycle, serial-in-flight merging, queue drop/block paths,
// shutdown — plus the AutoSender suppression used in streaming mode. The
// mode SEMANTICS live in streamer_modes_test.go; the locked-words state
// machine in streamer_lock_test.go. Hermetic: a recording fake upstream and
// httptest only — the LAN gateway is never contacted.

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"runtime"
	"sync"
	"testing"
	"time"

	"audioserver/internal/events"
	"audioserver/internal/hermes"
	"audioserver/internal/stt"
)

// ---------------------------------------------------------------- helpers

// completionJSON builds the OpenAI-shaped completion body for a reply
// (used by the httptest upstream behind the AutoSender suppression test).
func completionJSON(reply string) []byte {
	b, _ := json.Marshal(map[string]any{
		"choices": []any{map[string]any{
			"message": map[string]any{"role": "assistant", "content": reply},
		}},
	})
	return b
}

// streamUpstreamOpts shapes the mock upstream for the streamer tests.
type streamUpstreamOpts struct {
	responses []string      // reply texts, cycled per request
	gate      chan struct{} // non-nil: every reply blocks until the gate closes
	started   chan struct{} // non-nil: signalled when a request ARRIVES
}

// newStreamUpstream records every decoded request on the returned channel
// and answers from opts.responses (cycling; "ok" when unset).
func newStreamUpstream(t *testing.T, opts streamUpstreamOpts) (*httptest.Server, chan decodedUpstream) {
	t.Helper()
	got := make(chan decodedUpstream, 32)
	var idx int
	var mu sync.Mutex
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Decode and record FIRST, then honour the gate: the body must be
		// read before any block, or net/http never starts its background
		// read and the server cannot notice a cancelled client (Close
		// would hang on an "active" connection forever).
		var d decodedUpstream
		if err := json.NewDecoder(r.Body).Decode(&d); err != nil {
			t.Errorf("upstream could not decode streamed body: %v", err)
		}
		d.RawPath = r.URL.Path
		d.RawMethod = r.Method
		got <- d
		if opts.started != nil {
			select {
			case opts.started <- struct{}{}:
			default:
			}
		}
		if opts.gate != nil {
			select {
			case <-opts.gate:
			case <-r.Context().Done():
				return
			}
		}
		mu.Lock()
		reply := "ok"
		if len(opts.responses) > 0 {
			reply = opts.responses[idx%len(opts.responses)]
			idx++
		}
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(completionJSON(reply))
	}))
	t.Cleanup(srv.Close)
	return srv, got
}

// lockOnePiece feeds the two snapshots that lock exactly one word
// ("x." — released by the sentence-punctuation throttle) and queues the
// piece signal.
func lockOnePiece(s *PieceStreamer) {
	s.OnPartial("x. b c d")
	s.OnPartial("x. b c d e")
}

// ------------------------------------------------------------ lifecycle

// A retrigger abandons the open exchange that never received a FINAL (its
// audio was cancelled — send NOTHING for it) and begins a fresh one. The
// abandoned exchange's queued piece signal must not produce a request:
// the worker is started only AFTER the abandonment, so the stale signal
// finds a fresh (non-dirty) exchange deterministically.
func TestStreamer_RetriggerAbandonsWithoutFinal(t *testing.T) {
	up := newFakeUpstream()
	s := NewPieceStreamerUpstream(modeCfg(ModeCumulative), events.NewBus(), up, nil)

	// Drive the lifecycle directly (no worker running yet).
	s.onEvent(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})
	s.OnPartial("a b c d e")
	s.OnPartial("a b c d e f")     // [a b] confirmed, held (delta 2)
	s.OnPartial("a b c d e f g h") // [a b c] delta 3 → piece signal queued
	s.mu.Lock()
	dirty := s.ex != nil && s.ex.dirty
	s.mu.Unlock()
	if !dirty {
		t.Fatal("precondition: the abandoned exchange should hold a queued piece")
	}

	// Retrigger: abandon, and close the NEW exchange with a FINAL.
	s.onEvent(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev2"})
	s.onEvent(speechEvent("hello there"))

	s.Start()
	// Stop cancels any still-gated call on failure paths; nothing is gated
	// here (the fake answers immediately).
	t.Cleanup(s.Stop)

	calls := up.awaitCalls(t, 2)
	if calls[0].kind != "start" || calls[0].text != cumulativePreamble+"\n\n"+FinalInput("hello there") {
		t.Fatalf("call = %+v, want the close of the SECOND exchange only", calls[0])
	}
	if calls[1].kind != "get" {
		t.Fatalf("call = %+v, want the close run's terminal poll", calls[1])
	}
	up.assertNoMore(t, 150*time.Millisecond,
		"the abandoned exchange must send nothing")
}

// A partial with no open exchange begins an IMPLICIT exchange (the
// cap-continuation case): device "unknown" on the emitted agent_reply,
// same cumulative preamble folded into the session-opening run, no
// re-announce.
func TestStreamer_ImplicitExchangeAgentReply(t *testing.T) {
	up := newFakeUpstream()
	up.status = hermes.RunStatus{Status: "completed", Output: "implicit reply"}
	bus := events.NewBus()
	replies := collectReplies(bus)
	s := NewPieceStreamerUpstream(modeCfg(ModeCumulative), bus, up, nil)
	s.Start()
	t.Cleanup(s.Stop)

	// No wakeword at all: the partials alone open the exchange.
	lockOnePiece(s)

	calls := up.awaitCalls(t, 1)
	if calls[0].kind != "start" || calls[0].text != cumulativePreamble+"\n\nx." {
		t.Errorf("piece = %+v, want the session-opening run carrying %q", calls[0], cumulativePreamble+"\n\nx.")
	}

	e := waitReply(t, replies)
	if e.EventType != eventTypeAgentReply {
		t.Errorf("event type = %q, want agent_reply", e.EventType)
	}
	if e.DeviceID != "unknown" {
		t.Errorf("device_id = %q, want %q (implicit exchange)", e.DeviceID, "unknown")
	}
	if e.Transcription == nil || *e.Transcription != "implicit reply" {
		t.Errorf("transcription = %v, want the reply text", e.Transcription)
	}

	// The 12-key contract holds for the agent_reply event.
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
}

// Empty / blank / fallback transcripts never deliver authoritative CONTENT
// (parity with AutoSender's filter), but in cumulative mode the CLOSE still
// reaches the gateway as the bare "[FINAL] <transcript>" marker run: the
// preambles reserve spoken replies for [FINAL], so a silently dropped close
// would leave the agent holding its reply forever (the 2026-12-15 live
// failure). Each marker run is polled to a terminal state like every final
// run, and every exchange still closes. Proven deterministically: the
// worker is serial, so once the VALID transcript published last has been
// processed, every earlier marker run has already reached upstream too.
func TestStreamer_EmptyFallbackDeliversFinalMarkerAndCloses(t *testing.T) {
	up := newFakeUpstream()
	s := NewPieceStreamerUpstream(modeCfg(ModeCumulative), events.NewBus(), up, nil)
	s.Start()
	t.Cleanup(s.Stop)

	s.bus.Publish(events.Event{EventType: eventTypeSpeechDetected}) // nil transcript
	s.bus.Publish(speechEvent(""))                                  // empty
	s.bus.Publish(speechEvent("   "))                               // blank
	s.bus.Publish(speechEvent(stt.FallbackTranscript))              // fallback label

	real := "real transcript"
	s.bus.Publish(events.Event{EventType: eventTypeSpeechDetected, Transcription: &real})

	calls := up.awaitCalls(t, 10)
	wants := []struct{ kind, text string }{
		{"start", cumulativePreamble + "\n\n" + FinalInput("")},
		{"get", ""},
		{"start", cumulativePreamble + "\n\n" + FinalInput("")},
		{"get", ""},
		{"start", cumulativePreamble + "\n\n" + FinalInput("")},
		{"get", ""},
		{"start", cumulativePreamble + "\n\n" + FinalInput(stt.FallbackTranscript)},
		{"get", ""},
		{"start", cumulativePreamble + "\n\n" + FinalInput(real)},
		{"get", ""},
	}
	for i, want := range wants {
		if calls[i].kind != want.kind || (want.kind == "start" && calls[i].text != want.text) {
			t.Errorf("call %d = %+v, want kind %q text %q", i, calls[i], want.kind, want.text)
		}
	}
	up.assertNoMore(t, 150*time.Millisecond, "no calls beyond the markers and the valid close")
	if exchangeOpen(s) {
		t.Error("exchange not closed by a filtered speech_detected")
	}
}

// ------------------------------------------------- merging / seriality

// Two piece notifications that arrive while a request is in flight MERGE
// into ONE request carrying the latest cumulative locked text — the
// worker never talks to the agent in parallel and never sends a stale
// intermediate snapshot.
func TestStreamer_MergesPiecesWhileInFlight(t *testing.T) {
	gate := make(chan struct{})
	up := newFakeUpstream()
	up.gate = gate
	s := NewPieceStreamerUpstream(modeCfg(ModeCumulative), events.NewBus(), up, nil)
	s.Start()
	// Stop cancels any still-gated request on failure paths; the gate is
	// closed exactly once by the test body.
	t.Cleanup(s.Stop)

	// Occupy the worker: the first piece's run blocks on the gate.
	lockOnePiece(s)
	calls := up.awaitCalls(t, 1)
	if calls[0].text != cumulativePreamble+"\n\nx." {
		t.Fatalf("first request = %q, want the pre-gate piece", calls[0].text)
	}

	// While in flight: two more snapshots. The first confirms [x. b] but
	// the throttle HOLDS it (delta 1 < 3, no sentence punctuation); the
	// second locks [x. b c d] (delta 3) and queues a signal the busy
	// worker cannot take — the merge candidate: ONE request carrying the
	// latest cumulative locked text once the worker is free.
	s.OnPartial("x. b c d e f. g.")
	s.OnPartial("x. b c d e f. g. h. i. j.")

	close(gate) // the worker finishes and drains

	// start1 → get1 (the terminal poll inside the first delivery) → start2
	// carries the LATEST merged text (no preamble — the session opened).
	calls = up.awaitCalls(t, 4)
	if calls[2].kind != "start" || calls[2].text != "x. b c d" {
		t.Errorf("merged request = %+v, want StartRun(%q) (latest cumulative text, one request)",
			calls[2], "x. b c d")
	}
	up.assertNoMore(t, 150*time.Millisecond, "notifications merged, never parallel")
}

// FINAL is never merged away or dropped: with the FINAL queue FULL and
// the worker busy, the FINAL publisher blocks (respecting stopCtx) until
// the worker drains — and every FINAL still gets its own request.
func TestStreamer_FinalNeverDroppedWhenQueueFull(t *testing.T) {
	old := streamFinalDepth
	streamFinalDepth = 1
	t.Cleanup(func() { streamFinalDepth = old })

	gate := make(chan struct{})
	up := newFakeUpstream()
	up.gate = gate
	s := NewPieceStreamerUpstream(modeCfg(ModeCumulative), events.NewBus(), up, nil)
	s.Start()
	// Stop cancels any still-gated request on failure paths; the gate is
	// closed exactly once by the test body.
	t.Cleanup(s.Stop)

	// Occupy the worker with a piece.
	lockOnePiece(s)
	up.awaitCalls(t, 1)

	// Fill the depth-1 FINAL queue.
	s.bus.Publish(speechEvent("one"))

	// The second FINAL must BLOCK (queue full) — but not deadlock: once
	// the gate opens, the worker drains and the publisher completes.
	pubDone := make(chan struct{})
	go func() {
		defer close(pubDone)
		s.bus.Publish(speechEvent("two"))
	}()
	select {
	case <-pubDone:
		// The queue had room after all — acceptable only if the worker
		// already drained "one", which cannot happen while gated; fail
		// loudly to keep the test honest.
		t.Fatal("FINAL publisher did not block on a full queue")
	case <-time.After(100 * time.Millisecond):
	}

	close(gate)
	select {
	case <-pubDone:
	case <-time.After(5 * time.Second):
		t.Fatal("FINAL publisher never completed after the gate opened")
	}

	// Three runs total: the piece, then BOTH FINALs, in order. The close
	// preempted the piece's IN-FLIGHT delivery (the exchange closed while
	// its StartRun was gated), so the piece run is an ORPHAN: it is stopped
	// — freeing the gateway's single active slot for the authoritative
	// close — and its adoption (with the cumOpened mark) never happened.
	// Both closes therefore OPEN the session themselves: each folds in the
	// preamble ("one" cannot know the stopped run's input reached the
	// session; restating the framing is the honest choice), and each is
	// polled (start, get) to terminal.
	calls := up.awaitCalls(t, 6)
	for i, want := range []string{cumulativePreamble + "\n\nx.", cumulativePreamble + "\n\n" + FinalInput("one"), cumulativePreamble + "\n\n" + FinalInput("two")} {
		if calls[i*2].kind != "start" || calls[i*2].text != want {
			t.Errorf("request %d = %+v, want StartRun(%q)", i*2, calls[i*2], want)
		}
	}
	if calls[1].kind != "stop" {
		t.Errorf("request 1 = %+v, want stop (the orphaned piece run)", calls[1])
	}
	if calls[3].kind != "get" || calls[5].kind != "get" {
		t.Errorf("close polls = %+v, %+v, want get (each close run polled to terminal)", calls[3], calls[5])
	}
}

// The piece-signal queue is bounded (depth 1 here): a full queue drops
// the signal with a warn and a drop-counter bump, and the publisher (the
// wyoming reader) is never blocked. The exchange stays dirty, so the
// next signal recovers the send.
func TestStreamer_PieceQueueFull_DropsWarnsNeverBlocks(t *testing.T) {
	old := streamQueueDepth
	streamQueueDepth = 1
	t.Cleanup(func() { streamQueueDepth = old })
	cap := captureLogs(t)

	gate := make(chan struct{})
	up := newFakeUpstream()
	up.gate = gate
	s := NewPieceStreamerUpstream(modeCfg(ModeCumulative), events.NewBus(), up, nil)
	s.Start()
	// Stop cancels any still-gated request on failure paths; the gate is
	// closed exactly once by the test body.
	t.Cleanup(s.Stop)

	// Occupy the worker (signal consumed, request gated).
	lockOnePiece(s)
	up.awaitCalls(t, 1)

	// Grow prev so the next snapshots pass the throttle again.
	s.OnPartial("x. b c d e f. g.")
	s.OnPartial("x. b c d e f. g. h. i. j.") // signal 1 → fills the depth-1 queue

	// Signal 2: the queue is full — the send must drop with a warn and
	// return immediately.
	pubDone := make(chan struct{})
	go func() {
		defer close(pubDone)
		s.OnPartial("x. b c d e f. g. h. i. j. k. l.")
	}()
	select {
	case <-pubDone:
	case <-time.After(2 * time.Second):
		t.Fatal("OnPartial blocked — non-blocking queue send violated")
	}
	if n := s.drops.Load(); n != 1 {
		t.Errorf("drop counter = %d, want 1", n)
	}
	if !cap.contains("piece queue full") {
		t.Error("no warn logged for the dropped piece signal")
	}
}

// ------------------------------------------------------------ shutdown

// Stop() while a request is in flight aborts the upstream call and joins
// the worker without panic or goroutine leak.
func TestStreamer_Stop_AbortsInFlight_NoGoroutineLeak(t *testing.T) {
	gate := make(chan struct{}) // never closed by the body: only ctx cancels
	up := newFakeUpstream()
	up.gate = gate
	bus := events.NewBus()
	s := NewPieceStreamerUpstream(modeCfg(ModeCumulative), bus, up, nil)
	baseline := runtime.NumGoroutine()
	s.Start()
	t.Cleanup(func() { close(gate); s.Stop() })

	lockOnePiece(s)
	up.awaitCalls(t, 1) // the call arrived and is now gated

	done := make(chan struct{})
	go func() {
		defer close(done)
		s.Stop()
	}()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("Stop() did not complete — worker did not abort the in-flight request")
	}
	if up.ctxCancelled.Load() == 0 {
		t.Error("upstream context was not cancelled by Stop()")
	}

	deadline := time.Now().Add(5 * time.Second)
	for runtime.NumGoroutine() > baseline {
		if time.Now().After(deadline) {
			t.Fatalf("goroutine leak: %d after Stop, baseline %d", runtime.NumGoroutine(), baseline)
		}
		time.Sleep(10 * time.Millisecond)
	}
	s.Stop() // idempotent
}

// ------------------------------------------- AutoSender suppression

// Streaming mode: the suppressed AutoSender ignores every
// speech_detected — nothing is queued, nothing reaches the upstream. The
// bus publish is synchronous, so the queue state right after Publish is
// the deterministic proof.
func TestAutoSender_Suppressed_NoQueueNoUpstream(t *testing.T) {
	srv, got := newStreamUpstream(t, streamUpstreamOpts{})
	bus := events.NewBus()
	s := NewAutoSenderSuppressed(enabledCfg(srv.URL), bus)
	s.Start()
	t.Cleanup(s.Stop)

	bus.Publish(speechEvent("hello jarvis"))
	if n := len(s.queue); n != 0 {
		t.Errorf("suppressed AutoSender queued %d transcript(s), want 0", n)
	}
	bus.Publish(events.Event{EventType: "wakeword_detected", Transcription: strPtr("ignored")})
	if n := len(s.queue); n != 0 {
		t.Errorf("suppressed AutoSender queued %d item(s), want 0", n)
	}
	time.Sleep(100 * time.Millisecond)
	if len(got) != 0 {
		t.Errorf("upstream received %d request(s), want 0", len(got))
	}

	// The unsuppressed sender on the same event DOES queue (the flag is
	// what suppresses, not the wiring). Driven directly rather than via
	// Start+Publish: a started worker may drain the queue before the
	// check, which would make the assertion a race.
	normal := NewAutoSender(enabledCfg(srv.URL), bus)
	normal.onEvent(speechEvent("valid transcript"))
	if n := len(normal.queue); n != 1 {
		t.Errorf("normal AutoSender queued %d transcript(s), want 1", n)
	}
}
