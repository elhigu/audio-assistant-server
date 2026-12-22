package orchestrator

// Capture-seam tests: the diagnostics audio ring hooks every CLOSED
// utterance (silence closes AND cap continuations) and never a cancel —
// a cancelled capture has no transcript and no exchange to debug.

import (
	"sync"
	"testing"
	"time"

	"audioserver/internal/endpoint"
	"audioserver/internal/events"
)

// captureSink records the utterances the Capture seam receives.
type captureSink struct {
	mu    sync.Mutex
	items []*endpoint.Utterance
}

func (s *captureSink) add(u *endpoint.Utterance) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.items = append(s.items, u)
}

func (s *captureSink) snapshot() []*endpoint.Utterance {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]*endpoint.Utterance, len(s.items))
	copy(out, s.items)
	return out
}

// buildCapture wires an Orchestrator over testConfig() with the Capture
// seam attached. The hook runs on the feeding goroutine (processFrame is
// synchronous there), so the sink is fully populated when feed returns.
func buildCapture(t *testing.T, probs []float32) (*Orchestrator, *captureSink, *eventRecorder) {
	t.Helper()
	sink := &captureSink{}
	cfg := testConfig()
	cfg.Capture = sink.add
	store := events.NewStore(50, 20, time.Now())
	bus := events.NewBus()
	rec := newRecorder(bus)
	log := &callLog{}
	tr := &fakeTranscriber{log: log}
	vads := &vadTracker{}
	var id Identifier
	o := New(cfg, store, bus, triggerFirstWW(), vads.factory(probs), tr, id, nil, nil)
	t.Cleanup(o.Shutdown)
	return o, sink, rec
}

func TestOrchestrator_Capture_ReceivesSilenceClose(t *testing.T) {
	o, sink, rec := buildCapture(t, detectionProbs())
	feed(o, "cam_1", 8, 0x01, time.Now())
	rec.waitFor(t, "speech_detected") // pipeline completed

	got := sink.snapshot()
	if len(got) != 1 {
		t.Fatalf("captured %d utterances, want 1", len(got))
	}
	u := got[0]
	if u.DeviceID != "cam_1" {
		t.Errorf("captured device = %q, want cam_1", u.DeviceID)
	}
	if u.FinalizedBy != "silence" {
		t.Errorf("captured finalized_by = %q, want silence", u.FinalizedBy)
	}
	if len(u.PreAudio) == 0 || len(u.PostAudio) == 0 {
		t.Errorf("captured audio empty: pre=%d post=%d", len(u.PreAudio), len(u.PostAudio))
	}
}

func TestOrchestrator_Capture_NeverCancels(t *testing.T) {
	// All-silence VAD: the trigger fires, no speech latches, and the
	// machine cancels at max_wait (2 s = 25 frames at the 80 ms step).
	// Cancels must never reach the Capture seam.
	probs := make([]float32, 40)
	for i := range probs {
		probs[i] = 0.1
	}
	o, sink, _ := buildCapture(t, probs)
	feed(o, "cam_1", 30, 0x01, time.Now())
	// The hook is synchronous with processFrame; the cancel already
	// happened inside the feed. A short settle confirms no late capture.
	time.Sleep(50 * time.Millisecond)
	if got := sink.snapshot(); len(got) != 0 {
		t.Fatalf("cancelled capture reached the seam: %d items", len(got))
	}
}

func TestOrchestrator_Capture_ReceivesContinuationSegments(t *testing.T) {
	// The continuation timeline (cap 5 s): segment 1 closes on the cap
	// (Continued), segment 2 closes on silence — BOTH are captured.
	o, sink, rec := buildCapture(t, continuationProbs())
	feedVaried(o, "cam_cont", 85, time.Now())
	rec.waitFor(t, "speech_detected")
	time.Sleep(50 * time.Millisecond) // let the second close publish

	got := sink.snapshot()
	if len(got) != 2 {
		t.Fatalf("captured %d utterances, want 2 (cap + silence close)", len(got))
	}
	if got[0].FinalizedBy != "cap" || got[1].FinalizedBy != "silence" {
		t.Errorf("finalized_by sequence = %q,%q, want cap,silence",
			got[0].FinalizedBy, got[1].FinalizedBy)
	}
}
