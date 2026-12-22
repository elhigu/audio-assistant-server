package orchestrator

// Streaming-seam tests: the orchestrator with a fake StreamFactory. The
// lifecycle under test (brief-pinned):
//
//   - Trigger (step 5) creates the session; a factory error warns and
//     continues WITHOUT streaming; a nil factory keeps today's exact
//     behavior (existing tests in orchestrator_test.go pass untouched).
//   - While p.stream != nil, every rechunked chunk the machine consumes
//     AFTER the trigger frame is Feeded — in order, matching PostAudio
//     byte-for-byte (the trigger frame's own chunks rotated the pre-roll
//     ring and are never streamed).
//   - A Closed outcome moves the session into the detection submission
//     (utterance + session) and clears p.stream; the worker's Finish
//     supplies the transcript and the HTTP transcriber is NEVER called
//     (no double transcription). A Finish error warns and falls back to
//     o.tr.Transcribe(u.PostAudio) with the existing mode semantics.
//   - The Trigger+Close conflict: a Trigger arriving while a session is
//     OPEN (the machine restarts the capture, discarding the previous
//     post buffer) cancels that session — its audio matches no utterance —
//     and the restarted capture runs on the buffered path. A Close in
//     step 4 always moves any open session into the detection submission
//     BEFORE step 5's Trigger can see it, so the two never fight over
//     one session.
//   - Shutdown cancels any session still open in a pipeline; sessions
//     already queued for the worker are Finished during the drain.

import (
	"bytes"
	"context"
	"errors"
	"log/slog"
	"sync"
	"testing"
	"time"

	"audioserver/internal/audio"
	"audioserver/internal/endpoint"
	"audioserver/internal/events"
	"audioserver/internal/vad"
	"audioserver/internal/wakeword"
)

// ---------------------------------------------------------------- fakes

// fakeStreamSession records the StreamSession contract calls.
type fakeStreamSession struct {
	mu          sync.Mutex
	fed         [][]byte
	finishCalls int
	finishText  string
	finishErr   error
	cancelCalls int
	finished    chan struct{}
	seg         string // Seg() answer ("" by default)
}

// Seg implements the StreamSession segment-identity accessor.
func (s *fakeStreamSession) Seg() string { return s.seg }

func newFakeStreamSession() *fakeStreamSession {
	return &fakeStreamSession{finished: make(chan struct{}, 1)}
}

func (s *fakeStreamSession) Feed(chunk []byte) {
	s.mu.Lock()
	s.fed = append(s.fed, bytes.Clone(chunk))
	s.mu.Unlock()
}

func (s *fakeStreamSession) Finish(_ context.Context) (string, error) {
	s.mu.Lock()
	s.finishCalls++
	text, err := s.finishText, s.finishErr
	s.mu.Unlock()
	select {
	case s.finished <- struct{}{}:
	default:
	}
	return text, err
}

func (s *fakeStreamSession) Cancel() {
	s.mu.Lock()
	s.cancelCalls++
	s.mu.Unlock()
}

func (s *fakeStreamSession) fedChunks() [][]byte {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([][]byte(nil), s.fed...)
}

func (s *fakeStreamSession) counts() (finishes, cancels int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.finishCalls, s.cancelCalls
}

// fakeStreamFactory hands out prepared sessions; err makes every
// NewStream fail.
type fakeStreamFactory struct {
	mu       sync.Mutex
	err      error
	sessions []*fakeStreamSession
	prepare  func(s *fakeStreamSession)
}

func (f *fakeStreamFactory) NewStream() (StreamSession, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.err != nil {
		return nil, f.err
	}
	s := newFakeStreamSession()
	if f.prepare != nil {
		f.prepare(s)
	}
	f.sessions = append(f.sessions, s)
	return s, nil
}

func (f *fakeStreamFactory) created() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.sessions)
}

func (f *fakeStreamFactory) first() *fakeStreamSession {
	f.mu.Lock()
	defer f.mu.Unlock()
	if len(f.sessions) == 0 {
		return nil
	}
	return f.sessions[0]
}

// ---------------------------------------------------------------- harness

// buildStreams wires an Orchestrator with the given StreamFactory. The
// identifier is nil (speaker fields null); Shutdown runs at cleanup.
func buildStreams(t *testing.T, factory StreamFactory, probs []float32, tr *fakeTranscriber) *harness {
	t.Helper()
	store := events.NewStore(50, 20, time.Now())
	bus := events.NewBus()
	rec := newRecorder(bus)
	log := &callLog{}
	vads := &vadTracker{}
	var id Identifier // vid == nil
	o := New(testConfig(), store, bus, triggerFirstWW(), vads.factory(probs), tr, id, nil, factory)
	t.Cleanup(o.Shutdown)
	return &harness{orch: o, store: store, rec: rec, log: log, ww: nil, vads: vads, tr: tr}
}

// feedVaried streams n frames whose payloads are tagged per frame index
// (frame i fills byte i+1), so the fed-chunk sequence can be asserted
// byte-for-byte.
func feedVaried(o *Orchestrator, deviceID string, n int, t0 time.Time) {
	for i := 0; i < n; i++ {
		pcm := bytes.Repeat([]byte{byte(i + 1)}, testFrameSize)
		o.OnFrame(audio.Frame{
			DeviceID:   deviceID,
			Timestamp:  t0.Add(time.Duration(i) * testStep),
			PCM16:      pcm,
			SampleRate: 16000,
			Channels:   1,
			SourceKind: "udp",
		})
	}
}

// concatChunks joins the fed chunks into one byte slice.
func concatChunks(chunks [][]byte) []byte {
	var out []byte
	for _, c := range chunks {
		out = append(out, c...)
	}
	return out
}

// ------------------------------------------------------- happy path test

func TestOrchestrator_Stream_ChunksFedInOrder_FinalTranscriptPublished(t *testing.T) {
	log := &callLog{}
	tr := &fakeTranscriber{log: log}
	factory := &fakeStreamFactory{prepare: func(s *fakeStreamSession) {
		s.finishText = "streamed transcript"
	}}
	h := buildStreams(t, factory, detectionProbs(), tr)

	t0 := time.Now()
	feedVaried(h.orch, "cam_1", 8, t0)

	sd := h.rec.waitFor(t, "speech_detected")
	if sd.Transcription == nil || *sd.Transcription != "streamed transcript" {
		t.Fatalf("transcription = %v, want %q (the stream's Finish text)", sd.Transcription, "streamed transcript")
	}

	if got := factory.created(); got != 1 {
		t.Errorf("sessions created = %d, want 1 (one per trigger)", got)
	}
	s := factory.first()
	if s == nil {
		t.Fatal("no session created")
	}

	// Fed chunks: frames 1-5 whole (10 chunks) + frame 6's closing chunk,
	// in order — exactly the utterance's PostAudio (11 × 1024 B). The
	// trigger frame's chunks (frame 0) were never streamed.
	fed := s.fedChunks()
	if len(fed) != 11 {
		t.Fatalf("fed %d chunks, want 11 (post-trigger chunks incl. the closing one)", len(fed))
	}
	for i, c := range fed {
		if len(c) != 1024 {
			t.Fatalf("fed chunk %d = %d bytes, want 1024", i, len(c))
		}
	}
	var want []byte
	for i := 1; i <= 5; i++ {
		want = append(want, bytes.Repeat([]byte{byte(i + 1)}, testFrameSize)...)
	}
	want = append(want, bytes.Repeat([]byte{7}, 1024)...) // frame 6, first chunk only
	if !bytes.Equal(concatChunks(fed), want) {
		t.Error("fed byte stream != post-trigger audio (frames 1-5 whole + frame 6's closing chunk)")
	}
	if got := sd.Metadata["post_audio_bytes"]; got != 11264 {
		t.Errorf("post_audio_bytes = %v, want 11264", got)
	}
	// The stream's Finish produced the transcript: the badge says wyoming.
	if got := sd.Metadata["stt_path"]; got != "wyoming" {
		t.Errorf("stt_path = %v (%T), want %q", got, got, "wyoming")
	}

	// Finish exactly once; the HTTP transcriber NEVER runs (no double
	// transcription) and no session was cancelled on the happy path.
	if fin, can := s.counts(); fin != 1 || can != 0 {
		t.Errorf("finish calls = %d, cancel calls = %d; want 1 / 0", fin, can)
	}
	if got := log.snapshot(); len(got) != 0 {
		t.Errorf("collaborator calls = %v, want none (stream transcript replaces Transcribe)", got)
	}
	// Guard: the success path never fires stt_fallback — the e2e's
	// exactly-two-events invariant (internal/e2e/replay_test.go) depends
	// on a clean transcript staying event-silent.
	time.Sleep(100 * time.Millisecond)
	if got := h.rec.ofType("stt_fallback"); len(got) != 0 {
		t.Errorf("stt_fallback events = %d, want 0 on the success path", len(got))
	}
}

// ------------------------------------------------- Finish-error fallback

func TestOrchestrator_Stream_FinishError_FallsBackToHTTPTranscribe(t *testing.T) {
	log := &callLog{}
	var gotPCM []byte
	tr := &fakeTranscriber{log: log, fn: func(pcm []byte) (string, error) {
		gotPCM = append([]byte(nil), pcm...)
		return "fallback text", nil
	}}
	factory := &fakeStreamFactory{prepare: func(s *fakeStreamSession) {
		s.finishErr = errors.New("wyoming: no final transcript within 10s")
	}}
	h := buildStreams(t, factory, detectionProbs(), tr)

	t0 := time.Now()
	feedVaried(h.orch, "cam_1", 8, t0)

	sd := h.rec.waitFor(t, "speech_detected")
	if sd.Transcription == nil || *sd.Transcription != "fallback text" {
		t.Fatalf("transcription = %v, want %q (HTTP fallback after the stream error)", sd.Transcription, "fallback text")
	}
	if len(gotPCM) != 11264 {
		t.Errorf("fallback Transcribe got %d bytes, want 11264 (u.PostAudio)", len(gotPCM))
	}
	if got := log.snapshot(); len(got) != 1 || got[0] != "transcription" {
		t.Errorf("call log = %v, want exactly [transcription]", got)
	}
	// A stream session existed but its Finish failed: the badge says
	// fallback (the HTTP transcription produced the text).
	if got := sd.Metadata["stt_path"]; got != "fallback" {
		t.Errorf("stt_path = %v (%T), want %q", got, got, "fallback")
	}
	s := factory.first()
	if fin, _ := s.counts(); fin != 1 {
		t.Errorf("finish calls = %d, want 1", fin)
	}
	// The fallback must NOT publish a detection_error in fallback semantics:
	// the fake transcriber returned text + nil error, so the event is a
	// normal speech_detected.
	if got := h.rec.ofType("detection_error"); len(got) != 0 {
		t.Errorf("detection_error events = %d, want 0", len(got))
	}
}

// ------------------------------------- placeholder on the stream-fail path

// TestOrchestrator_Stream_FinishError_PlaceholderPublishesSttFallback is the
// stream-path sibling of the buffered fallback test: when the stream's
// Finish errors AND the HTTP fallback yields the pinned placeholder label,
// the worker publishes exactly one stt_fallback event (path "fallback",
// the session's seg when it carries one) BEFORE the speech_detected, keeps
// the stream-failure Warn, and still publishes the placeholder as a normal
// speech_detected with no detection_error.
func TestOrchestrator_Stream_FinishError_PlaceholderPublishesSttFallback(t *testing.T) {
	t.Run("seg_propagates_when_attached", func(t *testing.T) {
		orig := slog.Default()
		h := &captureHandler{}
		slog.SetDefault(slog.New(h))
		t.Cleanup(func() { slog.SetDefault(orig) })

		log := &callLog{}
		tr := &fakeTranscriber{log: log, fn: func(pcm []byte) (string, error) {
			// Fallback-mode contract: the HTTP attempt also degrades to
			// the pinned label (nil error — never fails the pipeline).
			return fallbackTranscript, nil
		}}
		factory := &fakeStreamFactory{prepare: func(s *fakeStreamSession) {
			s.finishErr = errors.New("wyoming: no final transcript within 10s")
			s.seg = "seg-X"
		}}
		hn := buildStreams(t, factory, detectionProbs(), tr)

		t0 := time.Now()
		feedVaried(hn.orch, "cam_1", 8, t0)

		sd := hn.rec.waitFor(t, "speech_detected")
		if sd.Transcription == nil || *sd.Transcription != fallbackTranscript {
			t.Fatalf("speech_detected transcription = %v, want %q (the placeholder still rides the normal event)", sd.Transcription, fallbackTranscript)
		}

		time.Sleep(100 * time.Millisecond) // pin exactly-one (no duplicates)
		fb := hn.rec.ofType("stt_fallback")
		if len(fb) != 1 {
			t.Fatalf("stt_fallback events = %d, want exactly 1", len(fb))
		}
		if fb[0].DeviceID != "cam_1" {
			t.Errorf("stt_fallback device = %q, want cam_1", fb[0].DeviceID)
		}
		if fb[0].Transcription == nil || *fb[0].Transcription != fallbackTranscript {
			t.Errorf("stt_fallback transcription = %v, want %q", fb[0].Transcription, fallbackTranscript)
		}
		if got := fb[0].Metadata["stt_path"]; got != "fallback" {
			t.Errorf("stt_fallback stt_path = %v (%T), want %q (the HTTP attempt produced the label)", got, got, "fallback")
		}
		if got := fb[0].Metadata["seg"]; got != "seg-X" {
			t.Errorf("stt_fallback seg = %v (%T), want %q (the session's identity)", got, got, "seg-X")
		}
		if got, _ := fb[0].Metadata["triggered_at"].(string); got == "" {
			t.Errorf("stt_fallback triggered_at = %v, want a non-empty ISO timestamp", fb[0].Metadata["triggered_at"])
		}

		// Causal order: the stt_fallback event precedes the speech_detected
		// it explains (the bus is synchronous, so arrival order is publish
		// order).
		all := hn.rec.all()
		fbIdx, sdIdx := -1, -1
		for i, e := range all {
			if fbIdx < 0 && e.EventType == "stt_fallback" {
				fbIdx = i
			}
			if sdIdx < 0 && e.EventType == "speech_detected" {
				sdIdx = i
			}
		}
		if fbIdx < 0 || sdIdx < 0 || fbIdx >= sdIdx {
			t.Errorf("event order: stt_fallback idx %d, speech_detected idx %d; want stt_fallback strictly first", fbIdx, sdIdx)
		}

		// The stream-failure Warn still fires (unchanged), and fallback
		// semantics never error.
		if got := h.countWith("stream transcription failed"); got != 1 {
			t.Errorf("stream-failure Warn logs = %d, want 1", got)
		}
		if got := hn.rec.ofType("detection_error"); len(got) != 0 {
			t.Errorf("detection_error events = %d, want 0", len(got))
		}
	})

	t.Run("no_seg_key_when_session_has_none", func(t *testing.T) {
		log := &callLog{}
		tr := &fakeTranscriber{log: log, fn: func(pcm []byte) (string, error) {
			return fallbackTranscript, nil
		}}
		factory := &fakeStreamFactory{prepare: func(s *fakeStreamSession) {
			s.finishErr = errors.New("wyoming: no final transcript within 10s")
			// seg left "" — the session reports no identity.
		}}
		hn := buildStreams(t, factory, detectionProbs(), tr)

		t0 := time.Now()
		feedVaried(hn.orch, "cam_1", 8, t0)

		hn.rec.waitFor(t, "speech_detected")
		time.Sleep(100 * time.Millisecond)
		fb := hn.rec.ofType("stt_fallback")
		if len(fb) != 1 {
			t.Fatalf("stt_fallback events = %d, want exactly 1", len(fb))
		}
		if _, ok := fb[0].Metadata["seg"]; ok {
			t.Errorf("stt_fallback carries seg %v, want no seg key (the session reports none)", fb[0].Metadata["seg"])
		}
	})
}

// ------------------------------------------------------- factory error

func TestOrchestrator_Stream_FactoryError_NormalBufferedPath(t *testing.T) {
	log := &callLog{}
	tr := &fakeTranscriber{log: log}
	factory := &fakeStreamFactory{err: errors.New("wyoming: dial refused")}
	h := buildStreams(t, factory, detectionProbs(), tr)

	t0 := time.Now()
	feedVaried(h.orch, "cam_1", 8, t0)

	sd := h.rec.waitFor(t, "speech_detected")
	if sd.Transcription == nil || *sd.Transcription != "start monitoring now" {
		t.Errorf("transcription = %v, want the transcriber's text (no streaming)", sd.Transcription)
	}
	if got := log.snapshot(); len(got) != 1 || got[0] != "transcription" {
		t.Errorf("call log = %v, want [transcription]", got)
	}
	if got := factory.created(); got != 0 {
		t.Errorf("sessions created = %d, want 0 (factory always errors)", got)
	}
	// No stream session was ever created: the badge says buffered.
	if got := sd.Metadata["stt_path"]; got != "buffered" {
		t.Errorf("stt_path = %v (%T), want %q", got, got, "buffered")
	}
}

// ------------------------------------------- Trigger with open session

func TestOrchestrator_Stream_TriggerDuringOpenCapture_CancelsSessionBufferedFallback(t *testing.T) {
	// The machine restarts accumulation on a second Trigger, discarding
	// the previous post buffer: the session opened at the first Trigger
	// carries audio that matches NO utterance. It must be Cancel()ed and
	// the restarted capture must run on the buffered path.
	log := &callLog{}
	var gotPCM []byte
	tr := &fakeTranscriber{log: log, fn: func(pcm []byte) (string, error) {
		gotPCM = append([]byte(nil), pcm...)
		return "buffered after retrigger", nil
	}}
	ww := &fakeWW{script: func(call int, deviceID string) (wakeword.Result, error) {
		if call <= 2 {
			return wakeword.Result{Phrase: testPhrase, Score: 0.9, Triggered: true}, nil
		}
		return wakeword.Result{Phrase: testPhrase, Score: 0.1}, nil
	}}
	factory := &fakeStreamFactory{}
	h := buildStreamsFactory(t, factory, retriggerProbs(), tr, ww)

	t0 := time.Now()
	feedVaried(h.orch, "cam_1", 8, t0)

	sd := h.rec.waitFor(t, "speech_detected")
	if sd.Transcription == nil || *sd.Transcription != "buffered after retrigger" {
		t.Fatalf("transcription = %v, want the buffered fallback text", sd.Transcription)
	}
	// The restarted capture runs on the buffered path (its session was
	// cancelled at the retrigger): the badge says buffered.
	if got := sd.Metadata["stt_path"]; got != "buffered" {
		t.Errorf("stt_path = %v (%T), want %q", got, got, "buffered")
	}

	if got := factory.created(); got != 1 {
		t.Errorf("sessions created = %d, want 1 (the retriggered capture runs buffered — no second session)", got)
	}
	s := factory.first()
	if s == nil {
		t.Fatal("no session created")
	}
	// The session fed only frame 1's chunks (frame 1 step 4 runs before
	// frame 1 step 5's second Trigger), then was cancelled — never
	// Finished.
	fed := s.fedChunks()
	if len(fed) != 2 {
		t.Errorf("fed %d chunks, want 2 (frame 1 only, before the retrigger cancelled it)", len(fed))
	}
	for i, c := range fed {
		if len(c) != 0 && c[0] != 2 {
			t.Errorf("fed chunk %d has fill %d, want 2 (frame 1)", i, c[0])
		}
	}
	if fin, can := s.counts(); fin != 0 || can != 1 {
		t.Errorf("finish calls = %d, cancel calls = %d; want 0 / 1", fin, can)
	}
	// The restarted capture's PostAudio: frames 2-6 whole + frame 7's
	// closing chunk = 11 × 1024 B.
	if len(gotPCM) != 11264 {
		t.Errorf("fallback Transcribe got %d bytes, want 11264 (post-restart capture)", len(gotPCM))
	}
}

// retriggerProbs feeds the retrigger test's timeline. The second Trigger
// (frame 1, step 5) resets every run-length counter, so the restarted
// capture needs its own speech run: probs[0..1] serve frame 1 (pre-reset),
// frame 2-4 chunks are speech (frame 4 latches the >=100 ms run), and
// frame 5 onward is silence — closing at frame 7's first chunk (160 ms
// silence run). Chunks past the end reuse the last probability.
func retriggerProbs() []float32 {
	p := make([]float32, 0, 16)
	for i := 0; i < 8; i++ {
		p = append(p, 0.9)
	}
	for i := 0; i < 8; i++ {
		p = append(p, 0.1)
	}
	return p
}

// buildStreamsFactory is buildStreams with a custom wakeword fake.
func buildStreamsFactory(t *testing.T, factory StreamFactory, probs []float32, tr *fakeTranscriber, ww *fakeWW) *harness {
	t.Helper()
	store := events.NewStore(50, 20, time.Now())
	bus := events.NewBus()
	rec := newRecorder(bus)
	log := &callLog{}
	vads := &vadTracker{}
	var id Identifier
	o := New(testConfig(), store, bus, ww, vads.factory(probs), tr, id, nil, factory)
	t.Cleanup(o.Shutdown)
	return &harness{orch: o, store: store, rec: rec, log: log, ww: nil, vads: vads, tr: tr}
}

// --------------------------------------------------- shutdown semantics

func TestOrchestrator_Stream_ShutdownCancelsOpenSessions(t *testing.T) {
	log := &callLog{}
	tr := &fakeTranscriber{log: log}
	factory := &fakeStreamFactory{}
	h := buildStreams(t, factory, detectionProbs(), tr)

	t0 := time.Now()
	// One frame past the trigger: the session is open (capture in
	// progress) when Shutdown runs.
	feedVaried(h.orch, "cam_1", 2, t0)
	h.orch.Shutdown()

	if got := factory.created(); got != 1 {
		t.Fatalf("sessions created = %d, want 1", got)
	}
	s := factory.first()
	if fin, can := s.counts(); fin != 0 || can != 1 {
		t.Errorf("open session at shutdown: finish calls = %d, cancel calls = %d; want 0 / 1", fin, can)
	}
	// No detection was ever submitted → no speech event, no transcription.
	if got := h.rec.ofType("speech_detected"); len(got) != 0 {
		t.Errorf("speech_detected events = %d, want 0 (capture never closed)", len(got))
	}
}

func TestOrchestrator_Stream_ShutdownDrainsFinishedSessions(t *testing.T) {
	log := &callLog{}
	tr := &fakeTranscriber{log: log}
	factory := &fakeStreamFactory{prepare: func(s *fakeStreamSession) {
		s.finishText = "drained transcript"
	}}
	h := buildStreams(t, factory, detectionProbs(), tr)

	t0 := time.Now()
	// All 8 frames: the utterance closes during the feed, so the detection
	// (utterance + session) is queued when Shutdown drains it.
	feedVaried(h.orch, "cam_1", 8, t0)
	h.orch.Shutdown()

	sd := h.rec.waitFor(t, "speech_detected")
	if sd.Transcription == nil || *sd.Transcription != "drained transcript" {
		t.Errorf("transcription = %v, want %q (queued sessions are Finished during the drain)", sd.Transcription, "drained transcript")
	}
	s := factory.first()
	if fin, can := s.counts(); fin != 1 || can != 0 {
		t.Errorf("finish calls = %d, cancel calls = %d; want 1 / 0 (drain, not cancel)", fin, can)
	}
	if got := log.snapshot(); len(got) != 0 {
		t.Errorf("collaborator calls = %v, want none", got)
	}
}

// ---------------------------------------------- compile-time conformance

var (
	_ StreamSession = (*fakeStreamSession)(nil)
	_ StreamFactory = (*fakeStreamFactory)(nil)
	_               = vad.VAD(nil) // keep the vad import honest
)

// --------------------------------------------- panic path cancels the stream

// TestOrchestrator_Stream_IdentifyPanic_CancelsAttachedSession is a review
// fix: when vid.Identify panics, the worker's recover publishes a
// detection_error, but the attached stream must ALSO be Cancel()ed —
// otherwise the abandoned TCP connection leaks until the server closes it
// (the explicit vid-error path already cancels; the panic path didn't).
func TestOrchestrator_Stream_IdentifyPanic_CancelsAttachedSession(t *testing.T) {
	log := &callLog{}
	tr := &fakeTranscriber{log: log}
	vid := &fakeIdentifier{log: log, boom: true}
	store := events.NewStore(50, 20, time.Now())
	bus := events.NewBus()
	rec := newRecorder(bus)
	var id Identifier = vid
	o := New(testConfig(), store, bus, triggerFirstWW(), (&vadTracker{}).factory(detectionProbs()), tr, id, nil, &fakeStreamFactory{})
	defer o.Shutdown()

	s := newFakeStreamSession()
	o.processDetection(detection{
		utterance: &endpoint.Utterance{DeviceID: "cam_1", PostAudio: []byte{0x01, 0x02}},
		stream:    s,
	})

	errs := rec.ofType("detection_error")
	if len(errs) != 1 {
		t.Fatalf("detection_error events = %d, want 1 (the panic is recovered as a detection failure)", len(errs))
	}
	// The error's badge names the LAST ATTEMPTED path: a stream session
	// existed, so the path was wyoming even though transcription never ran.
	if got := errs[0].Metadata["stt_path"]; got != "wyoming" {
		t.Errorf("detection_error stt_path = %v (%T), want %q", got, got, "wyoming")
	}
	if fin, can := s.counts(); fin != 0 || can != 1 {
		t.Errorf("finish calls = %d, cancel calls = %d; want 0 / 1 (the abandoned session is cancelled)", fin, can)
	}
	if got := log.snapshot(); len(got) != 0 {
		t.Errorf("collaborator calls = %v, want none (transcription never runs after a panic)", got)
	}
}

// --------------------------------------------- seg stamping on the close

// TestOrchestrator_Stream_SpeechDetectedCarriesSegIdentity pins the
// producer-side stamp (commit d0bf7cd): the published speech_detected
// carries Metadata["seg"] equal to the attached session's Seg() — the
// identity the streamer pairs sealed exchanges with (never arrival
// order). A different session's close carries a DIFFERENT seg, and a
// buffered detection (no session) carries none. Deleting the stamping
// block in processDetection fails this test.
func TestOrchestrator_Stream_SpeechDetectedCarriesSegIdentity(t *testing.T) {
	log := &callLog{}
	tr := &fakeTranscriber{log: log}
	store := events.NewStore(50, 20, time.Now())
	bus := events.NewBus()
	rec := newRecorder(bus)
	var id Identifier
	o := New(testConfig(), store, bus, triggerFirstWW(), (&vadTracker{}).factory(detectionProbs()), tr, id, nil, nil)
	defer o.Shutdown()

	mk := func(seg, text string) *fakeStreamSession {
		s := newFakeStreamSession()
		s.seg = seg
		s.finishText = text
		return s
	}
	utts := func(b byte) *endpoint.Utterance {
		return &endpoint.Utterance{DeviceID: "cam_1", PostAudio: []byte{b}}
	}
	o.processDetection(detection{utterance: utts(1), stream: mk("seg-A", "first")})
	o.processDetection(detection{utterance: utts(2), stream: mk("seg-B", "second")})
	o.processDetection(detection{utterance: utts(3)}) // no session: the buffered path

	got := rec.ofType("speech_detected")
	if len(got) != 3 {
		t.Fatalf("speech_detected events = %d, want 3", len(got))
	}
	if v := got[0].Metadata["seg"]; v != "seg-A" {
		t.Errorf("first close seg = %v (%T), want %q (the session's Seg())", v, v, "seg-A")
	}
	if v := got[1].Metadata["seg"]; v != "seg-B" {
		t.Errorf("second close seg = %v (%T), want %q — a different session's seg differs", v, v, "seg-B")
	}
	if _, ok := got[2].Metadata["seg"]; ok {
		t.Errorf("buffered close carries seg %v, want no seg key at all", got[2].Metadata["seg"])
	}
}
