package stt

import (
	"strings"
	"unicode"
)

// NormalizeText lowercases a transcript, drops every rune that is not a
// letter, digit, underscore, or whitespace (Unicode-aware), collapses each run
// of whitespace to a single space, and trims the ends.
//
// Port of the Python oracle's normalize_text (src/audio_server/services/
// transcription.py):
//
//	s = s.lower()
//	s = re.sub(r"[^\w\s]", "", s)   # \w == letters/digits/underscore (+ Unicode)
//	s = re.sub(r"\s+", " ", s).strip()
//
// Downstream comparisons use normalized forms, so exact punctuation/casing
// equality is not the contract — `tiny`-class ASR is imperfect.
func NormalizeText(s string) string {
	s = strings.ToLower(s)

	// Drop runes that are not letter/digit/underscore/whitespace.
	var kept strings.Builder
	kept.Grow(len(s))
	for _, r := range s {
		if unicode.IsLetter(r) || unicode.IsDigit(r) || r == '_' || unicode.IsSpace(r) {
			kept.WriteRune(r)
		}
	}

	// Collapse whitespace runs to a single space, then trim the ends.
	var out strings.Builder
	out.Grow(kept.Len())
	inSpace := false
	for _, r := range kept.String() {
		if unicode.IsSpace(r) {
			if !inSpace {
				out.WriteRune(' ')
				inSpace = true
			}
			continue
		}
		out.WriteRune(r)
		inSpace = false
	}
	return strings.TrimSpace(out.String())
}
