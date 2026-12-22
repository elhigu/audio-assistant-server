package llmrelay

// Tests for the locked-words state machine — directive 3 (2026-12-13):
// the LLM must NEVER receive a word that a later cumulative STT snapshot
// could still revise. These are pure state tests: the worker is never
// started, OnPartial is called directly (it is the wyoming reader's entry
// point), and the exchange state is inspected under the mutex.

import (
	"slices"
	"strings"
	"testing"

	"audioserver/internal/events"
)

// lockedWords returns a copy of the exchange's committed words (nil when
// no exchange is open).
func lockedWords(t *testing.T, s *PieceStreamer) []string {
	t.Helper()
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.ex == nil {
		return nil
	}
	return slices.Clone(s.ex.committed)
}

// pieceSignalsQueued reports how many piece signals are waiting — the
// observable "a piece would be sent" seam without starting the worker.
func pieceSignalsQueued(s *PieceStreamer) int { return len(s.pieceCh) }

// checkMarginInvariant asserts the directive-3 invariant after a feed of
// snapshot S: the committed text never reaches within streamMarginWords
// words of the snapshot tail — a naive sender would emit an unstable
// tail; this sender must never do so.
func checkMarginInvariant(t *testing.T, s *PieceStreamer, S []string) {
	t.Helper()
	committed := lockedWords(t, s)
	if len(S) > streamMarginWords && len(committed) > len(S)-streamMarginWords {
		t.Errorf("margin violated: committed %d words, snapshot tail margin %d words (S=%v, committed=%v)",
			len(committed), len(S)-streamMarginWords, S, committed)
	}
}

// The two-snapshot + 3-word-margin lock, pinned step by step: a word
// enters committed only when it appears identically in two consecutive
// snapshots AND is at least 3 words back from the snapshot tail.
func TestStreamerLock_TwoSnapshotMargin(t *testing.T) {
	s := NewPieceStreamer(enabledCfg("http://127.0.0.1:1"), events.NewBus())

	// Snapshot 1: nothing to confirm against yet.
	s.OnPartial("the quick brown fox jumps")
	if got := lockedWords(t, s); len(got) != 0 {
		t.Errorf("after snapshot 1: committed = %v, want none", got)
	}

	// Snapshot 2: common prefix 5, minus the 3-word margin → [the quick]
	// confirmed, but the delta is only 2 words (< streamMinPieceWords)
	// and no sentence punctuation → the throttle HOLDS.
	s.OnPartial("the quick brown fox jumps over")
	if got := lockedWords(t, s); len(got) != 0 {
		t.Errorf("after snapshot 2: committed = %v, want none (throttle holds a 2-word delta)", got)
	}
	if n := pieceSignalsQueued(s); n != 0 {
		t.Errorf("piece signals = %d, want 0 (throttle held)", n)
	}

	// Snapshot 3: common prefix 6, margin → [the quick brown], delta 3 →
	// the first piece. The last 2 snapshots' tails (…jumps over / …over
	// the) are NOT in the sent text.
	s.OnPartial("the quick brown fox jumps over the")
	want := []string{"the", "quick", "brown"}
	if got := lockedWords(t, s); !slices.Equal(got, want) {
		t.Errorf("after snapshot 3: committed = %v, want %v", got, want)
	}
	if n := pieceSignalsQueued(s); n != 1 {
		t.Errorf("piece signals = %d, want 1 (throttle passed)", n)
	}
	checkMarginInvariant(t, s, strings.Fields("the quick brown fox jumps over the"))
}

// A longer unstable run: after EVERY feed the committed text must stay at
// least streamMarginWords words behind the snapshot tail (the directive-3
// invariant a naive cumulative sender violates).
func TestStreamerLock_NeverSendsUnstableTail(t *testing.T) {
	s := NewPieceStreamer(enabledCfg("http://127.0.0.1:1"), events.NewBus())
	feeds := []string{
		"alpha",
		"alpha beta",
		"alpha beta gamma",
		"alpha beta gamma delta",
		"alpha beta gamma delta epsilon",
		"alpha beta gamma delta epsilon zeta",
		"alpha beta gamma delta epsilon zeta eta theta",
		"alpha beta gamma delta epsilon zeta eta theta iota",
	}
	for _, f := range feeds {
		s.OnPartial(f)
		checkMarginInvariant(t, s, strings.Fields(f))
	}
	// Every committed word must sit ≥ streamMarginWords words from the
	// final snapshot tail AND have been confirmed twice: at most
	// len(final)-3 words may ever be committed.
	got := lockedWords(t, s)
	if len(got) > len(feeds[len(feeds)-1])-streamMarginWords {
		t.Errorf("committed %d words exceeds the margin bound", len(got))
	}
}

// Revision of a COMMITTED word: whisper rescoring bites anyway →
// committed rolls back to the longest common word-prefix and the warn
// path fires.
func TestStreamerLock_RollbackOnCommittedRevision(t *testing.T) {
	cap := captureLogs(t)
	s := NewPieceStreamer(enabledCfg("http://127.0.0.1:1"), events.NewBus())

	s.OnPartial("a b c d e")
	s.OnPartial("a b c d e f")     // [a b] confirmed, held (delta 2)
	s.OnPartial("a b c d e f g h") // [a b c] delta 3 → committed
	if got := lockedWords(t, s); !slices.Equal(got, []string{"a", "b", "c"}) {
		t.Fatalf("committed = %v, want [a b c]", got)
	}

	// The snapshot revises the locked word "b" → "x": the common prefix
	// collapses to 1 word, confirmed is empty (margin), so committed
	// rolls back to [] with a warn.
	s.OnPartial("a x c d e f g h")
	if got := lockedWords(t, s); len(got) != 0 {
		t.Errorf("committed after revision = %v, want empty (rolled back)", got)
	}
	if !cap.contains("rolled back") {
		t.Error("no warn logged for the rolled-back locked prefix")
	}
}

// Revision of a word that was SEEN but never confirmed (inside the
// speculative margin): nothing was locked, so nothing rolls back and no
// warn fires.
func TestStreamerLock_UnconfirmedRevisionIsSilent(t *testing.T) {
	cap := captureLogs(t)
	s := NewPieceStreamer(enabledCfg("http://127.0.0.1:1"), events.NewBus())

	s.OnPartial("a b c d")
	s.OnPartial("a b c d e") // [a] confirmed, held (delta 1)
	if got := lockedWords(t, s); len(got) != 0 {
		t.Fatalf("committed = %v, want none (throttle holds)", got)
	}
	// "c" (seen twice, still inside the margin) is revised to "x": the
	// confirmed set collapses, but committed was never non-empty.
	s.OnPartial("a b x d e")
	if got := lockedWords(t, s); len(got) != 0 {
		t.Errorf("committed = %v, want none", got)
	}
	if cap.contains("rolled back") {
		t.Error("rollback warn fired for an unconfirmed revision — only COMMITTED words may trigger it")
	}
}

// Throttle: a delta below streamMinPieceWords is held (committed does NOT
// advance — the words wait for the next snapshot); a sentence-ending
// punctuation on the last newly-locked word releases early.
func TestStreamerLock_Throttle(t *testing.T) {
	t.Run("small delta held then recovered", func(t *testing.T) {
		s := NewPieceStreamer(enabledCfg("http://127.0.0.1:1"), events.NewBus())
		s.OnPartial("a b c d")
		s.OnPartial("a b c d e") // [a], delta 1 → hold
		if got := lockedWords(t, s); len(got) != 0 {
			t.Errorf("committed = %v, want none (delta 1 held)", got)
		}
		// The held delta accumulates: two more snapshots push the common
		// prefix to 7, margin → [a b c d], delta 4 ≥ 3 → one cumulative
		// send recovering everything.
		s.OnPartial("a b c d e f g") // prefix 5, margin → [a b], delta 2 held
		s.OnPartial("a b c d e f g h")
		if got := lockedWords(t, s); !slices.Equal(got, []string{"a", "b", "c", "d"}) {
			t.Errorf("committed = %v, want [a b c d]", got)
		}
	})

	t.Run("sentence punctuation releases early", func(t *testing.T) {
		s := NewPieceStreamer(enabledCfg("http://127.0.0.1:1"), events.NewBus())
		s.OnPartial("x. b c d")
		// Common prefix 4, margin → [x.]: delta 1 (< 3) but the last
		// newly-locked word ends with "." → released.
		s.OnPartial("x. b c d e")
		if got := lockedWords(t, s); !slices.Equal(got, []string{"x."}) {
			t.Errorf("committed = %v, want [x.] (punctuation release)", got)
		}
		if n := pieceSignalsQueued(s); n != 1 {
			t.Errorf("piece signals = %d, want 1", n)
		}
	})
}

// Boundaries: whitespace-splitting, empty snapshots, identical repeated
// snapshots.
func TestStreamerLock_Boundaries(t *testing.T) {
	t.Run("whitespace splitting", func(t *testing.T) {
		s := NewPieceStreamer(enabledCfg("http://127.0.0.1:1"), events.NewBus())
		// Irregular whitespace still splits into the same 4 words.
		s.OnPartial("a  b\tc\nd")
		s.OnPartial("a b c d e f") // prefix 4, margin → [a], held
		s.OnPartial("a b c d e f g")
		if got := lockedWords(t, s); !slices.Equal(got, []string{"a", "b", "c"}) {
			t.Errorf("committed = %v, want [a b c]", got)
		}
	})

	t.Run("empty snapshots are no-ops", func(t *testing.T) {
		s := NewPieceStreamer(enabledCfg("http://127.0.0.1:1"), events.NewBus())
		s.OnPartial("a b c d e")
		s.OnPartial("a b c d e f g h") // committed [a b c]
		before := lockedWords(t, s)
		s.OnPartial("")
		s.OnPartial("   ")
		s.OnPartial("\t\n")
		if got := lockedWords(t, s); !slices.Equal(got, before) {
			t.Errorf("empty snapshot changed committed: %v → %v", before, got)
		}
		s.mu.Lock()
		prev := slices.Clone(s.ex.prev)
		s.mu.Unlock()
		if len(prev) != 8 {
			t.Errorf("empty snapshot overwrote prev (%v), want it untouched", prev)
		}
	})

	t.Run("identical repeated snapshots add nothing", func(t *testing.T) {
		s := NewPieceStreamer(enabledCfg("http://127.0.0.1:1"), events.NewBus())
		s.OnPartial("a b c d e")
		s.OnPartial("a b c d e") // prefix 5, margin → [a b], delta 2 held
		s.OnPartial("a b c d e") // identical again: nothing new at all
		if got := lockedWords(t, s); len(got) != 0 {
			t.Errorf("committed = %v, want none (repeats add nothing)", got)
		}
		if n := pieceSignalsQueued(s); n != 0 {
			t.Errorf("piece signals = %d, want 0", n)
		}
		if n := s.notices.Load(); n != 0 {
			t.Errorf("notices = %d, want 0", n)
		}
	})
}

// extractActionBodies: valid JSON block, invalid JSON block, multiple
// blocks in one response, no marker, unterminated block. Each response
// is scanned independently — a block split across two piece responses is
// NOT reassembled mid-stream (pinning that behavior deliberately).
func TestExtractActionBodies(t *testing.T) {
	cases := []struct {
		name string
		in   string
		want []string
	}{
		{"valid single block",
			"sure, here you go:\n```action\n{\"domain\": \"light\", \"service\": \"turn_on\"}\n```\ndone.",
			[]string{`{"domain": "light", "service": "turn_on"}`}},
		{"invalid JSON body still extracted",
			"```action\n{not json at all}\n```",
			[]string{"{not json at all}"}},
		{"multiple blocks",
			"```action\n{\"a\": 1}\n``` text ```action\n{\"b\": 2}\n```",
			[]string{`{"a": 1}`, `{"b": 2}`}},
		{"no marker", "just prose, no fence here", nil},
		{"unterminated block takes the remainder",
			"before ```action\n{\"a\": 1}\n",
			[]string{`{"a": 1}`}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := extractActionBodies(tc.in)
			if !slices.Equal(got, tc.want) {
				t.Errorf("extractActionBodies(%q) = %q, want %q", tc.in, got, tc.want)
			}
		})
	}

	// The marker is matched as a literal substring (the brief pins the
	// exact bytes): "```action" prefixed by a longer marker word still
	// opens a block, and the body runs to the next fence — pinned as
	// implemented behavior.
	got := extractActionBodies("```actions\n{\"a\": 1}\n```")
	if len(got) != 1 || got[0] != "s\n{\"a\": 1}" {
		t.Errorf("prefix-marker behavior changed: %q", got)
	}
}
