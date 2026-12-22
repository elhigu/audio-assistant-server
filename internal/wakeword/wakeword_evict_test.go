package wakeword

// Evict is the orchestrator's device-table-bound seam (finding 8): the UDP
// path mints one device id per source ip:port, so evicted ids must release
// their ONNX scorer, buffer, score and cooldown — a re-arriving id rebuilds
// lazily and is no longer cooldown-suppressed.

import (
	"sync"
	"testing"
)

// closeTracker wraps a fakeScorer to record Close() calls — Evict must
// release the device scorer through the interface{ Close() error } seam
// (the same one Close uses).
type closeTracker struct {
	*fakeScorer
	mu       sync.Mutex
	closedAt int
}

func (c *closeTracker) Close() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.closedAt++
	return nil
}

func (c *closeTracker) isClosed() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.closedAt > 0
}

func TestScorer_Evict_ReleasesDeviceState(t *testing.T) {
	tr := &closeTracker{fakeScorer: &fakeScorer{scores: []float64{0.9}, def: 0.9}}
	factory, builds := deviceFactory(map[string]deviceScorer{"devA": tr})
	now := 1000.0
	s, err := newScorer(testPhrase, 0.5, 2.0, fixedClock(&now), factory)
	if err != nil {
		t.Fatalf("newScorer: %v", err)
	}

	// First window: model loads, scores 0.9 >= threshold → Triggered, and
	// the cooldown starts (a second window within 2s must NOT re-trigger).
	r, err := s.Process(make([]byte, windowBytes), "devA")
	if err != nil {
		t.Fatalf("Process: %v", err)
	}
	if !r.Triggered {
		t.Fatal("first window not triggered, want trigger")
	}
	if *builds != 1 {
		t.Fatalf("scorer builds = %d, want 1", *builds)
	}
	if r2, _ := s.Process(make([]byte, windowBytes), "devA"); r2.Triggered {
		t.Fatal("second window triggered inside cooldown, want suppression")
	}

	// Evict releases the scorer and drops every piece of device state.
	if err := s.Evict("devA"); err != nil {
		t.Fatalf("Evict: %v", err)
	}
	if !tr.isClosed() {
		t.Error("evicted device's scorer was not closed (ONNX sessions leaked)")
	}
	if got := s.CurrentScore("devA"); got != 0 {
		t.Errorf("CurrentScore after Evict = %v, want 0 (state dropped)", got)
	}

	// Unknown ids are a no-op (nothing to close, no error).
	if err := s.Evict("nope"); err != nil {
		t.Errorf("Evict(unknown): %v, want nil", err)
	}

	// Re-arrival: the scorer rebuilds lazily and the cooldown went with the
	// eviction, so the first window triggers immediately.
	r, err = s.Process(make([]byte, windowBytes), "devA")
	if err != nil {
		t.Fatalf("Process after re-arrival: %v", err)
	}
	if *builds != 2 {
		t.Errorf("scorer builds after re-arrival = %d, want 2 (lazy rebuild)", *builds)
	}
	if !r.Triggered {
		t.Error("re-arrived device not triggered, want immediate trigger (cooldown dropped with eviction)")
	}
}
