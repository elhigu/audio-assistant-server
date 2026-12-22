package tui

import (
	"strings"
	"testing"

	"github.com/charmbracelet/x/ansi"
)

func TestWrapText_WordBoundary(t *testing.T) {
	got := wrapText("hello world foo", 5)
	want := []string{"hello", "world", "foo"}
	if strings.Join(got, "|") != strings.Join(want, "|") {
		t.Errorf("wrapText(width 5) = %q, want %q", got, want)
	}
	// A line that fits exactly stays on one line; one cell more would split.
	if got := wrapText("aa bb", 5); len(got) != 1 || got[0] != "aa bb" {
		t.Errorf("exact fit should stay on one line, got %q", got)
	}
	if got := wrapText("aa bb", 4); len(got) != 2 {
		t.Errorf("one cell short should split, got %q", got)
	}
	// Multiple spaces collapse (word wrapping, not column preservation).
	if got := wrapText("a  b", 10); len(got) != 1 || got[0] != "a b" {
		t.Errorf("runs of spaces should collapse, got %q", got)
	}
}

func TestWrapText_HardBreakLongWord(t *testing.T) {
	got := wrapText("hello wonderful", 5)
	want := []string{"hello", "wonde", "rful"}
	if strings.Join(got, "|") != strings.Join(want, "|") {
		t.Errorf("wrapText(hard break) = %q, want %q", got, want)
	}
	// A word exactly as wide as the line is not broken.
	if got := wrapText("abcdef", 6); len(got) != 1 || got[0] != "abcdef" {
		t.Errorf("exact-width word must not break, got %q", got)
	}
	// No ellipsis is ever inserted.
	for _, l := range got {
		if strings.Contains(l, "…") {
			t.Errorf("wrapText must never truncate with …, got %q", l)
		}
	}
}

func TestWrapText_EdgeWidths(t *testing.T) {
	// Empty input yields a single empty line.
	if got := wrapText("", 10); len(got) != 1 || got[0] != "" {
		t.Errorf("wrapText(\"\") = %q, want [\"\"]", got)
	}
	// Width 1: every rune on its own line.
	if got := wrapText("abc", 1); strings.Join(got, "") != "abc" {
		t.Errorf("wrapText(width 1) = %q, want runes on separate lines", got)
	}
	// Width <= 0 never panics and behaves like width 1.
	if got := wrapText("abc", 0); strings.Join(got, "") != "abc" {
		t.Errorf("wrapText(width 0) = %q, want no panic + width-1 behaviour", got)
	}
}

func TestWrapText_NeverOverflowsOrTruncates(t *testing.T) {
	texts := []string{
		"",
		"x",
		"the quick brown fox jumps over the lazy dog",
		strings.Repeat("supercalifragilistic", 10),
		strings.Repeat("word ", 200),
	}
	for _, width := range []int{1, 2, 7, 23, 80, 500} {
		for _, txt := range texts {
			got := wrapText(txt, width)
			eff := max(width, 1)
			for i, l := range got {
				if w := ansi.StringWidth(l); w > eff {
					t.Errorf("width %d line %d = %q (width %d) overflows", width, i, l, w)
				}
				if strings.Contains(l, "…") {
					t.Errorf("width %d line %d = %q contains ellipsis", width, i, l)
				}
			}
			// Round trip: with all whitespace removed, the wrapped lines
			// reproduce the input exactly (hard-broken words may split
			// across lines, so spaces are not a valid invariant).
			if txt != "" {
				joined := strings.Join(got, "")
				if strings.Join(strings.Fields(joined), "") != strings.Join(strings.Fields(txt), "") {
					t.Errorf("width %d: wrap lost or reordered text:\n%q", width, joined)
				}
			}
		}
	}
}
