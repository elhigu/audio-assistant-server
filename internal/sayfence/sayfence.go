// Package sayfence implements the speak-back speech contract (design spec
// §1): only text explicitly fenced in [SAY]…[/SAY] blocks is spoken, the
// fence markers never reach the synthesizer, and the configured wake phrase
// is stripped from spoken text before synthesis. No well-formed non-empty
// block means the system says NOTHING (the anti-goal: never guess).
package sayfence

import (
	"strings"
	"unicode"
	"unicode/utf8"
)

const (
	openMarker  = "[SAY]"
	closeMarker = "[/SAY]"
)

// Parse extracts every [SAY]…[/SAY] block of reply, in order, trimmed. The
// scan takes the FIRST [/SAY] after each opening marker, so nested or
// duplicated markers inside a block are literal text and are kept verbatim.
// Empty (whitespace-only) blocks are dropped. ok reports whether at least
// one well-formed non-empty block exists: no block or only empty blocks
// yield ok=false and the caller speaks nothing. A stray [/SAY] without an
// opening marker is literal text and never spoken.
//
// LENIENT FALLBACK (owner decision 2026-12-16): when the strict scan finds
// nothing and the reply carries EXACTLY ONE opening marker and NO closing
// marker anywhere, the text after the opener is unambiguous — it is spoken
// (trimmed; empty after trim → ok=false). Multiple openers with no closers
// stay strict (ambiguous → silence).
func Parse(reply string) (spoken []string, ok bool) {
	rest := reply
	for {
		i := strings.Index(rest, openMarker)
		if i < 0 {
			break
		}
		rest = rest[i+len(openMarker):]
		j := strings.Index(rest, closeMarker)
		if j < 0 {
			break // unclosed fence: not well-formed; lenient pass below
		}
		if body := strings.TrimSpace(rest[:j]); body != "" {
			spoken = append(spoken, body)
		}
		rest = rest[j+len(closeMarker):]
	}
	if len(spoken) == 0 && len(reply) >= len(openMarker) {
		if strings.Count(reply, openMarker) == 1 && !strings.Contains(reply, closeMarker) {
			i := strings.Index(reply, openMarker)
			if body := strings.TrimSpace(reply[i+len(openMarker):]); body != "" {
				return []string{body}, true
			}
		}
	}
	return spoken, len(spoken) > 0
}

// StripWakePhrase removes every whole-phrase, case-insensitive occurrence of
// wakePhrase from each spoken block, punctuation-aware (a comma or period
// glued to the phrase goes with it; whitespace between the phrase's words is
// flexible), and drops blocks left empty. A partial match (one of the
// phrase's words alone) is never stripped. An empty wakePhrase strips
// nothing (blocks are still trimmed and empties dropped).
func StripWakePhrase(spoken []string, wakePhrase string) []string {
	words := coreWords(wakePhrase)
	out := make([]string, 0, len(spoken))
	for _, s := range spoken {
		s = strings.TrimSpace(stripWords(s, words))
		if s != "" {
			out = append(out, s)
		}
	}
	return out
}

// stripWords removes whole-word-sequence matches (case-insensitive,
// punctuation-insensitive cores) from s, together with glue punctuation
// trailing the match. The loop repeats until no match remains.
func stripWords(s string, words []string) string {
	if len(words) == 0 {
		return s
	}
	for {
		start, end, found := findPhrase(s, words)
		if !found {
			return s
		}
		for end < len(s) && isGluePunct(s, end) {
			end++
		}
		head, tail := strings.TrimSpace(s[:start]), strings.TrimSpace(s[end:])
		if head == "" && tail == "" {
			return ""
		}
		if head == "" {
			s = tail
			continue
		}
		if tail == "" {
			s = head
			continue
		}
		s = head + " " + tail
	}
}

// findPhrase locates the first whole-phrase match in s: consecutive
// non-space tokens whose punctuation-stripped lowercased cores equal the
// phrase's words in order. It returns the byte span (including the tokens'
// own glued leading punctuation) or found=false.
func findPhrase(s string, words []string) (start, end int, found bool) {
	type tok struct {
		core       string
		start, end int
	}
	var toks []tok
	for i := 0; i < len(s); {
		// Advance by the DECODED rune's size: skipping one
		// byte of a multi-byte whitespace rune (NBSP, U+3000) let its
		// trailing bytes join the next token, and the match span then
		// sliced mid-rune — the stripped output came back invalid UTF-8.
		if r, sz := utf8.DecodeRuneInString(s[i:]); unicode.IsSpace(r) {
			i += sz
			continue
		}
		j := i
		for j < len(s) {
			r, sz := utf8.DecodeRuneInString(s[j:])
			if unicode.IsSpace(r) {
				break
			}
			j += sz
		}
		toks = append(toks, tok{core: coreOf(s[i:j]), start: i, end: j})
		i = j
	}
	n := len(words)
	for k := 0; k+n <= len(toks); k++ {
		match := true
		for w := 0; w < n; w++ {
			if toks[k+w].core != words[w] {
				match = false
				break
			}
		}
		if match {
			return toks[k].start, toks[k+n-1].end, true
		}
	}
	return 0, 0, false
}

// coreOf lowercases a token and strips leading/trailing non-alphanumeric
// runes ("Jarvis," → "jarvis", "(hey" → "hey").
func coreOf(token string) string {
	runes := []rune(strings.ToLower(token))
	for len(runes) > 0 && !unicode.IsLetter(runes[0]) && !unicode.IsDigit(runes[0]) {
		runes = runes[1:]
	}
	for len(runes) > 0 && !unicode.IsLetter(runes[len(runes)-1]) && !unicode.IsDigit(runes[len(runes)-1]) {
		runes = runes[:len(runes)-1]
	}
	return string(runes)
}

// coreWords splits the wake phrase into the same punctuation-stripped,
// lowercased word cores used for matching, dropping empty cores.
func coreWords(phrase string) []string {
	fields := strings.Fields(phrase)
	cores := make([]string, 0, len(fields))
	for _, f := range fields {
		if c := coreOf(f); c != "" {
			cores = append(cores, c)
		}
	}
	return cores
}

// isGluePunct reports whether the rune at byte i is punctuation that glues
// to a stripped phrase (comma, period, exclam/question, semicolon, colon).
func isGluePunct(s string, i int) bool {
	switch r, _ := utf8.DecodeRuneInString(s[i:]); r {
	case ',', '.', '!', '?', ';', ':':
		return true
	}
	return false
}
