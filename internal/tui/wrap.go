package tui

import (
	"strings"

	"github.com/charmbracelet/x/ansi"
)

// wrapText word-wraps s to the given width and returns the resulting
// lines. Words that fit are kept whole; a word longer than width is
// hard-broken across lines (cell-accurate, rune by rune). Lines are never
// truncated and never carry an ellipsis — the detail panel relies on that
// guarantee. width < 1 behaves like width 1; empty (or whitespace-only)
// input yields a single empty line.
//
// Caveat: a single double-width rune on a width-1 line overflows by one
// cell by definition; the frame clip in View bounds that case.
func wrapText(s string, width int) []string {
	if width < 1 {
		width = 1
	}
	words := strings.Fields(s)
	if len(words) == 0 {
		return []string{""}
	}
	var lines []string
	cur := ""
	curW := 0
	flush := func() {
		lines = append(lines, cur)
		cur, curW = "", 0
	}
	for _, word := range words {
		ww := ansi.StringWidth(word)
		if ww <= width {
			switch {
			case curW == 0:
				cur, curW = word, ww
			case curW+1+ww <= width:
				cur += " " + word
				curW += 1 + ww
			default:
				flush()
				cur, curW = word, ww
			}
			continue
		}
		// Word longer than the width: hard-break it, flushing whenever the
		// next rune would overflow the current line.
		for _, r := range word {
			rw := ansi.StringWidth(string(r))
			if curW > 0 && curW+rw > width {
				flush()
			}
			cur += string(r)
			curW += rw
		}
	}
	flush()
	return lines
}
