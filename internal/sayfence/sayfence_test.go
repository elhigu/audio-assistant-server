package sayfence

// Speak-contract parser tests (design spec §1): only well-formed
// [SAY]…[/SAY] blocks are spoken; the markers themselves never reach the
// output; no well-formed non-empty block => ok=false (never guess).

import (
	"slices"
	"strings"
	"testing"
	"unicode/utf8"
)

func TestParse_HappyPath(t *testing.T) {
	spoken, ok := Parse("Sure thing. [SAY]The light is on now.[/SAY] Done.")
	if !ok {
		t.Fatalf("ok = false, want true for a well-formed block")
	}
	if len(spoken) != 1 || spoken[0] != "The light is on now." {
		t.Errorf("spoken = %q, want [%q]", spoken, "The light is on now.")
	}
}

func TestParse_MultiBlockOrder(t *testing.T) {
	spoken, ok := Parse("[SAY]first[/SAY] middle [SAY]second[/SAY]")
	if !ok {
		t.Fatal("ok = false, want true")
	}
	if !slices.Equal(spoken, []string{"first", "second"}) {
		t.Errorf("spoken = %q, want [first second] in order", spoken)
	}
}

func TestParse_NoBlock(t *testing.T) {
	spoken, ok := Parse("I turned on the light. No fence here.")
	if ok {
		t.Errorf("ok = true for a reply without any [SAY] block, want false")
	}
	if len(spoken) != 0 {
		t.Errorf("spoken = %q, want empty when ok=false", spoken)
	}
}

// Lenient fallback (owner decision 2026-12-16): exactly one opener and no
// closer anywhere => the text after the opener is spoken. Live case: the
// agent replied "[SAY] 👍 Jep, kuuntelen ja olen hereillä!" with no close.
func TestParse_UnclosedSingleFenceLenient(t *testing.T) {
	spoken, ok := Parse("[SAY] 👍 Jep, kuuntelen ja olen hereillä!")
	if !ok || len(spoken) != 1 || spoken[0] != "👍 Jep, kuuntelen ja olen hereillä!" {
		t.Errorf("Parse = (%q, %v), want the lenient body", spoken, ok)
	}
	spoken, ok = Parse("[SAY]unclosed block never closes")
	if !ok || len(spoken) != 1 || spoken[0] != "unclosed block never closes" {
		t.Errorf("Parse = (%q, %v), want the lenient body", spoken, ok)
	}
}

// The exact FIELD text (2026-12-16 14:53 steer exchange): a meta reply with
// an unclosed [SAY] that mentions [FINAL] literally. The literal "[FINAL]"
// inside SAY text is inert (the parser only scans [SAY]/[/SAY]), and the
// single unclosed opener takes the lenient fallback: the body IS spoken
// (current HEAD). A binary that skips it (tts_skipped no-say-block) is the
// strict-parser behaviour — the skip REASON is pinned in speakback's
// TestFlow_NoBlockSkipped; the parser itself must not "miss" a block here.
func TestParse_FieldMetaTextUnclosedSay(t *testing.T) {
	spoken, ok := Parse("[SAY] Odotetaan [FINAL]-viesti…")
	if !ok || len(spoken) != 1 || spoken[0] != "Odotetaan [FINAL]-viesti…" {
		t.Errorf("Parse = (%q, %v), want the lenient body — [FINAL] inside SAY text is inert", spoken, ok)
	}
}

// Multiple openers with no closers stay ambiguous => silence (strict).
func TestParse_UnclosedMultipleFencesStrict(t *testing.T) {
	spoken, ok := Parse("[SAY]first [SAY]second never closed")
	if ok || len(spoken) != 0 {
		t.Errorf("Parse = (%q, %v), want silence for ambiguous unclosed fences", spoken, ok)
	}
}

// Lenient body that trims to empty => silence.
func TestParse_UnclosedEmptyLenient(t *testing.T) {
	spoken, ok := Parse("prefix [SAY]   ")
	if ok || len(spoken) != 0 {
		t.Errorf("Parse = (%q, %v), want silence for empty lenient body", spoken, ok)
	}
}

// A stray closer without an opener is never lenient-spoken.
func TestParse_StrayCloserStrict(t *testing.T) {
	spoken, ok := Parse("no opener here [/SAY] tail")
	if ok || len(spoken) != 0 {
		t.Errorf("Parse = (%q, %v), want silence for a stray closer", spoken, ok)
	}
}

func TestParse_EmptyBlock(t *testing.T) {
	spoken, ok := Parse("before [SAY]   [/SAY] after")
	if ok {
		t.Errorf("ok = true for an empty block, want false")
	}
	if len(spoken) != 0 {
		t.Errorf("spoken = %q, want empty when ok=false", spoken)
	}
}

func TestParse_MarkersNeverInOutput(t *testing.T) {
	spoken, ok := Parse("[SAY]hello[/SAY]")
	if !ok {
		t.Fatal("ok = false, want true")
	}
	for _, s := range spoken {
		if strings.Contains(s, "[SAY]") || strings.Contains(s, "[/SAY]") {
			t.Errorf("block %q still carries a fence marker", s)
		}
	}
}

// Nested/duplicated markers inside a block are literal text (the scan takes
// the FIRST [/SAY] after the opening [SAY]).
func TestParse_NestedLiteralMarkersKeptVerbatim(t *testing.T) {
	spoken, ok := Parse("[SAY]weird [SAY] literal[/SAY] tail")
	if !ok {
		t.Fatal("ok = false, want true")
	}
	if len(spoken) != 1 || spoken[0] != "weird [SAY] literal" {
		t.Errorf("spoken = %q, want [%q]", spoken, "weird [SAY] literal")
	}
}

// One empty block among well-formed ones does not poison the rest: only
// non-empty blocks count toward ok.
func TestParse_EmptyBlockAmongGoodOnes(t *testing.T) {
	spoken, ok := Parse("[SAY]ok[/SAY][SAY] [/SAY][SAY]also ok[/SAY]")
	if !ok {
		t.Fatal("ok = false, want true")
	}
	if !slices.Equal(spoken, []string{"ok", "also ok"}) {
		t.Errorf("spoken = %q, want [ok also ok] (empty block dropped)", spoken)
	}
}

// --- StripWakePhrase ---------------------------------------------------

func TestStripWakePhrase_CommaAndCase(t *testing.T) {
	got := StripWakePhrase([]string{"Hey Jarvis, hello"}, "Hey Jarvis")
	if !slices.Equal(got, []string{"hello"}) {
		t.Errorf("StripWakePhrase = %q, want [hello]", got)
	}
	got = StripWakePhrase([]string{"hey jarvis, hello there"}, "Hey Jarvis")
	if !slices.Equal(got, []string{"hello there"}) {
		t.Errorf("case-insensitive strip = %q, want [hello there]", got)
	}
}

func TestStripWakePhrase_PhraseOnlyDropped(t *testing.T) {
	got := StripWakePhrase([]string{"Hey Jarvis"}, "Hey Jarvis")
	if len(got) != 0 {
		t.Errorf("StripWakePhrase = %q, want empty (phrase-only block dropped)", got)
	}
	got = StripWakePhrase([]string{"  Hey  Jarvis,  "}, "Hey Jarvis")
	if len(got) != 0 {
		t.Errorf("Spacing-variant strip = %q, want empty", got)
	}
}

func TestStripWakePhrase_NoMatchUnchanged(t *testing.T) {
	in := []string{"the light is on", "turned off"}
	got := StripWakePhrase(in, "Hey Jarvis")
	if !slices.Equal(got, in) {
		t.Errorf("StripWakePhrase = %q, want unchanged %q", got, in)
	}
	// Empty wake phrase: nothing stripped, empties still dropped.
	got = StripWakePhrase([]string{"hello", ""}, "")
	if !slices.Equal(got, []string{"hello"}) {
		t.Errorf("empty wake phrase = %q, want [hello] (empties dropped)", got)
	}
}

func TestStripWakePhrase_WholePhraseOnly(t *testing.T) {
	// A substring match ("Jarvis" alone, or "Hey" alone) is NOT the whole
	// phrase: left untouched.
	got := StripWakePhrase([]string{"ask Jarvis about it", "hey there"}, "Hey Jarvis")
	if !slices.Equal(got, []string{"ask Jarvis about it", "hey there"}) {
		t.Errorf("partial-phrase strip = %q, want unchanged", got)
	}
}

func TestStripWakePhrase_TrailingPunctuation(t *testing.T) {
	got := StripWakePhrase([]string{"Hey Jarvis. turn it on"}, "Hey Jarvis")
	if !slices.Equal(got, []string{"turn it on"}) {
		t.Errorf("trailing-punct strip = %q, want [turn it on]", got)
	}
}

// TestStripWakePhrase_MultibyteWhitespace pins finding 14: the tokenizer
// decoded a rune to test for whitespace but advanced ONE BYTE, so the
// rune's remaining bytes joined the next token and the stripped output
// was sliced mid-rune — invalid UTF-8 reached the TTS as replacement
// characters. Output must be valid UTF-8 and correctly stripped.
func TestStripWakePhrase_MultibyteWhitespace(t *testing.T) {
	const (
		nbsp        = "\u00a0" // U+00A0 NO-BREAK SPACE, 2 bytes
		ideographic = "\u3000" // U+3000 IDEOGRAPHIC SPACE, 3 bytes
	)
	tests := []struct {
		name  string
		block string
		want  string // "" = the block must be dropped (empty after strip)
	}{
		{"nbsp_after_comma", "Okay," + nbsp + "Hey Jarvis, lights on", "Okay, lights on"},
		{"ideographic_space_after_comma", "Okay," + ideographic + "Hey Jarvis, lights on", "Okay, lights on"},
		{"nbsp_inside_phrase", "Hey" + nbsp + "Jarvis lights on", "lights on"},
		{"mixed_nbsp_then_ideographic", "Okay," + nbsp + "Hey" + ideographic + "Jarvis, lights on", "Okay, lights on"},
		{"phrase_only_nbsp_dropped", nbsp + "Hey Jarvis" + nbsp, ""},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := StripWakePhrase([]string{tc.block}, "Hey Jarvis")
			if tc.want == "" {
				if len(got) != 0 {
					t.Errorf("StripWakePhrase = %q, want empty (block left empty is dropped)", got)
				}
				return
			}
			if !slices.Equal(got, []string{tc.want}) {
				t.Errorf("StripWakePhrase = %q, want [%q]", got, tc.want)
				return
			}
			if !utf8.ValidString(got[0]) {
				t.Errorf("output %q is not valid UTF-8", got[0])
			}
		})
	}
}

// FuzzStripWakePhrase pins finding 14's invariant for arbitrary input:
// valid UTF-8 in, valid UTF-8 out (the byte-advance bug sliced mid-rune).
func FuzzStripWakePhrase(f *testing.F) {
	f.Add("Okay,\u00a0Hey Jarvis, lights on", "Hey Jarvis")
	f.Add("Hey\u3000Jarvis\u00a0done", "Hey Jarvis")
	f.Add("hey jarvis", "Hey Jarvis")
	f.Add("", "")
	f.Fuzz(func(t *testing.T, block, phrase string) {
		if !utf8.ValidString(block) {
			return // the contract covers valid UTF-8 input
		}
		for _, out := range StripWakePhrase([]string{block}, phrase) {
			if !utf8.ValidString(out) {
				t.Fatalf("StripWakePhrase(%q, %q) produced invalid UTF-8 %q", block, phrase, out)
			}
		}
	})
}

// The 2026-12-16 live failure shape: the agent answered the fragments with
// a LOG line ("[LOG] Fragmentti: …") and fenced the real answer after it.
// The strict scan finds the [SAY] block wherever it sits — a [SAY] AFTER
// [LOG] lines is still spoken.
func TestParse_SayAfterLogLines(t *testing.T) {
	spoken, ok := Parse("[LOG] Fragmentti: LLM-vastaus\n[SAY] Tässä vastaus[/SAY]")
	if !ok {
		t.Fatal("ok = false, want true (the fenced answer after the log line)")
	}
	if len(spoken) != 1 || spoken[0] != "Tässä vastaus" {
		t.Errorf("spoken = %q, want [\"Tässä vastaus\"]", spoken)
	}
}

// A reply that is ONLY a log line (the observed 2026-12-16 symptom) has no
// well-formed block: silence — the fence never guesses.
func TestParse_LogLineOnlyIsSilent(t *testing.T) {
	spoken, ok := Parse("[LOG] Fragmentti: LLM-vastaus tuli tosi hyvin")
	if ok {
		t.Error("ok = true for a log-line-only reply, want false")
	}
	if len(spoken) != 0 {
		t.Errorf("spoken = %q, want empty when ok=false", spoken)
	}
}
