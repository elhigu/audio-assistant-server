package diagnostics

import (
	"bytes"
	"testing"
	"time"

	"audioserver/internal/endpoint"
)

func utt(device string, at time.Time, pre, post []byte) *endpoint.Utterance {
	return &endpoint.Utterance{
		DeviceID:      device,
		TriggeredAt:   at,
		WakewordScore: 0.9,
		PreAudio:      pre,
		PostAudio:     post,
		FinalizedBy:   "silence",
	}
}

func TestCapture_EvictsOldestByCount(t *testing.T) {
	c := NewCapture(2, DefaultCaptureBytes)
	t0 := time.Now()
	c.Add(utt("a", t0, []byte("1"), nil))
	c.Add(utt("b", t0.Add(time.Second), []byte("2"), nil))
	c.Add(utt("c", t0.Add(2*time.Second), []byte("3"), nil))
	got := c.Snapshot()
	if len(got) != 2 {
		t.Fatalf("snapshot len = %d, want 2", len(got))
	}
	if got[0].DeviceID != "b" || got[1].DeviceID != "c" {
		t.Errorf("snapshot devices = %q,%q, want b,c (oldest evicted first)", got[0].DeviceID, got[1].DeviceID)
	}
}

func TestCapture_EvictsOldestByBytes(t *testing.T) {
	c := NewCapture(DefaultCaptureItems, 100)
	t0 := time.Now()
	c.Add(utt("a", t0, bytes.Repeat([]byte("x"), 60), nil))
	c.Add(utt("b", t0.Add(time.Second), bytes.Repeat([]byte("y"), 60), nil))
	got := c.Snapshot()
	if len(got) != 1 || got[0].DeviceID != "b" {
		t.Fatalf("byte-cap eviction left %d items (first %q), want 1 item b", len(got), got[0].DeviceID)
	}
	// A single item larger than the cap evicts everything (bound wins).
	c2 := NewCapture(DefaultCaptureItems, 10)
	c2.Add(utt("big", t0, bytes.Repeat([]byte("z"), 64), nil))
	if got := c2.Snapshot(); len(got) != 0 {
		t.Errorf("oversized item: snapshot len = %d, want 0 (evict-oldest-first bound)", len(got))
	}
}

func TestCapture_ClonesPayloads(t *testing.T) {
	c := NewCapture(DefaultCaptureItems, DefaultCaptureBytes)
	pre := []byte{1, 2, 3}
	post := []byte{4, 5}
	c.Add(utt("dev", time.Now(), pre, post))
	// Mutating the source after Add must not touch the ring.
	pre[0] = 99
	post[0] = 99
	got := c.Snapshot()
	if len(got) != 1 || !bytes.Equal(got[0].PreAudio, []byte{1, 2, 3}) || !bytes.Equal(got[0].PostAudio, []byte{4, 5}) {
		t.Fatalf("ring aliased the source payloads: pre=%v post=%v", got[0].PreAudio, got[0].PostAudio)
	}
	// Snapshot copies: mutating the returned item must not touch the ring.
	got[0].PreAudio[0] = 77
	if again := c.Snapshot(); again[0].PreAudio[0] != 1 {
		t.Errorf("Snapshot did not copy: ring payload changed to %v", again[0].PreAudio[0])
	}
}

func TestCapture_SnapshotOldestFirstAndFields(t *testing.T) {
	c := NewCapture(DefaultCaptureItems, DefaultCaptureBytes)
	t0 := time.Date(2026, 12, 16, 10, 0, 0, 0, time.UTC)
	c.Add(utt("first", t0, []byte("p"), []byte("q")))
	c.Add(utt("second", t0.Add(time.Minute), []byte("r"), []byte("s")))
	got := c.Snapshot()
	if len(got) != 2 || got[0].DeviceID != "first" || got[1].DeviceID != "second" {
		t.Fatalf("snapshot order wrong: %v", got)
	}
	it := got[0]
	if !it.TriggeredAt.Equal(t0) || it.FinalizedBy != "silence" || it.WakewordScore != 0.9 {
		t.Errorf("item fields wrong: %+v", it)
	}
}

func TestCapture_NilSafeAndDefaults(t *testing.T) {
	c := NewCapture(0, -5)
	if c.maxItems != DefaultCaptureItems || c.maxBytes != DefaultCaptureBytes {
		t.Errorf("NewCapture(0,-5) caps = %d/%d, want defaults", c.maxItems, c.maxBytes)
	}
	c.Add(nil) // must not panic
	if got := c.Snapshot(); len(got) != 0 {
		t.Errorf("nil Add produced %d items, want 0", len(got))
	}
}
