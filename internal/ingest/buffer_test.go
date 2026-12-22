package ingest

import (
	"fmt"
	"testing"
	"time"
)

// TestAudioBufferTracksPacketCount mirrors test_tracks_packet_count.
func TestAudioBufferTracksPacketCount(t *testing.T) {
	buf, err := NewAudioBuffer(10)
	if err != nil {
		t.Fatalf("NewAudioBuffer(10): %v", err)
	}
	if buf.Len() != 0 {
		t.Errorf("Len() = %d on a fresh buffer, want 0", buf.Len())
	}
	now := time.Unix(1700000000, 0)
	buf.Add([]byte("a"), now)
	buf.Add([]byte("b"), now)
	if buf.Len() != 2 {
		t.Errorf("Len() = %d after two adds, want 2", buf.Len())
	}
}

// TestAudioBufferTrimsOldPacketsKeepingNewest mirrors
// test_trims_old_packets_keeping_newest: over capacity the oldest packets are
// trimmed and the newest are retained in order (oldest first).
func TestAudioBufferTrimsOldPacketsKeepingNewest(t *testing.T) {
	buf, err := NewAudioBuffer(5)
	if err != nil {
		t.Fatalf("NewAudioBuffer(5): %v", err)
	}
	base := time.Unix(1700000000, 0)
	for i := range 10 {
		buf.Add([]byte(fmt.Sprintf("p%d", i)), base.Add(time.Duration(i)*time.Second))
	}
	if buf.Len() != 5 {
		t.Fatalf("Len() = %d after 10 adds to a 5-slot buffer, want 5", buf.Len())
	}
	got := buf.Recent(5)
	want := []string{"p5", "p6", "p7", "p8", "p9"}
	if len(got) != len(want) {
		t.Fatalf("Recent(5) returned %d payloads, want %d", len(got), len(want))
	}
	for i := range want {
		if string(got[i]) != want[i] {
			t.Errorf("Recent(5)[%d] = %q, want %q (oldest first)", i, got[i], want[i])
		}
	}
}

// TestAudioBufferClearEmptiesBuffer mirrors test_clear_empties_buffer.
func TestAudioBufferClearEmptiesBuffer(t *testing.T) {
	buf, err := NewAudioBuffer(5)
	if err != nil {
		t.Fatalf("NewAudioBuffer(5): %v", err)
	}
	now := time.Unix(1700000000, 0)
	buf.Add([]byte("a"), now)
	buf.Add([]byte("b"), now)
	buf.Clear()
	if buf.Len() != 0 {
		t.Errorf("Len() = %d after Clear, want 0", buf.Len())
	}
	if got := buf.Recent(5); len(got) != 0 {
		t.Errorf("Recent(5) after Clear returned %d payloads, want 0", len(got))
	}
}

// TestAudioBufferNewRejectsNonPositiveMax pins the oracle's constructor
// guard (Python: ValueError("max_packets must be >= 1")).
func TestAudioBufferNewRejectsNonPositiveMax(t *testing.T) {
	for _, n := range []int{0, -1} {
		buf, err := NewAudioBuffer(n)
		if err == nil {
			t.Errorf("NewAudioBuffer(%d) accepted; want error", n)
			continue
		}
		if buf != nil {
			t.Errorf("NewAudioBuffer(%d) returned a buffer alongside the error", n)
		}
		if err.Error() != "max_packets must be >= 1" {
			t.Errorf("NewAudioBuffer(%d) error = %q, want %q", n, err.Error(), "max_packets must be >= 1")
		}
	}
}

// TestAudioBufferRecentSliceQuirks pins the oracle's
// list(deque)[-max_frames:] slice semantics, as already ported for
// events.Store.RecentEventsNewestFirst (Task 2 ruling: limit=0 -> all):
//
//	n == 0  -> all payloads (Python's list[-0:] is the whole list)
//	n > 0   -> the last n payloads; n >= Len() -> all
//	n < 0   -> drop the first |n| payloads (clamped to Len())
func TestAudioBufferRecentSliceQuirks(t *testing.T) {
	buf, err := NewAudioBuffer(10)
	if err != nil {
		t.Fatalf("NewAudioBuffer(10): %v", err)
	}
	base := time.Unix(1700000000, 0)
	for i := range 5 {
		buf.Add([]byte(fmt.Sprintf("p%d", i)), base.Add(time.Duration(i)*time.Second))
	}
	all := []string{"p0", "p1", "p2", "p3", "p4"}
	last3 := []string{"p2", "p3", "p4"}
	cases := []struct {
		name string
		n    int
		want []string
	}{
		{"zero returns all (Python list[-0:])", 0, all},
		{"fewer than length returns the last n, oldest first", 3, last3},
		{"exact length returns all", 5, all},
		{"beyond length returns all", 10, all},
		{"negative drops the first |n|", -2, last3},
		{"negative beyond length drops everything", -10, nil},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := buf.Recent(tc.n)
			if len(got) != len(tc.want) {
				t.Fatalf("Recent(%d) returned %d payloads, want %d", tc.n, len(got), len(tc.want))
			}
			for i := range tc.want {
				if string(got[i]) != tc.want[i] {
					t.Errorf("Recent(%d)[%d] = %q, want %q", tc.n, i, got[i], tc.want[i])
				}
			}
		})
	}
}
