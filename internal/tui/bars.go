package tui

import "math"

// levelBar renders an audio-level bar of the given cell width from a
// dBFS reading. Mapping (pinned by the TUI brief): -60 dBFS → empty,
// 0 dBFS → full, linear between, clamped outside; nil (no measurement)
// renders empty. Filled cells are ▓, empty cells ░.
func levelBar(dbfs *float64, width int) string {
	filled := 0
	if dbfs != nil && width > 0 {
		frac := (*dbfs + 60) / 60
		if frac < 0 {
			frac = 0
		}
		if frac > 1 {
			frac = 1
		}
		filled = int(math.Round(frac * float64(width)))
	}
	bar := make([]rune, width)
	for i := range bar {
		if i < filled {
			bar[i] = '▓'
		} else {
			bar[i] = '░'
		}
	}
	return string(bar)
}

// scoreBar renders a 0..1 score as a bar of the given width, same cell
// glyphs as levelBar. Out-of-range scores clamp.
func scoreBar(score float64, width int) string {
	if width <= 0 {
		return ""
	}
	if score < 0 {
		score = 0
	}
	if score > 1 {
		score = 1
	}
	filled := int(math.Round(score * float64(width)))
	bar := make([]rune, width)
	for i := range bar {
		if i < filled {
			bar[i] = '▓'
		} else {
			bar[i] = '░'
		}
	}
	return string(bar)
}
