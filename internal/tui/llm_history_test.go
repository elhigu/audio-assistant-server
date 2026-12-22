package tui

// Tests for the browsable LLM answers (Feature E): the pure pairing
// function (event ↔ history exchange), the DETAIL "llm reply" field row,
// the LLM panel "history: N" line, the 'c' clear key + footer hint, and
// the budget guarantees with a long paired reply. History never touches
// the bus or Event rows — these tests are purely additive over the
// STREAM/selection/stt_path pins.

import (
	"strings"
	"testing"
	"time"

	"audioserver/internal/events"
	"audioserver/internal/llmrelay"
	"audioserver/internal/stt"
	"github.com/charmbracelet/x/ansi"
	"github.com/muesli/termenv"
)

// --- pairReply (pure function of event + history) -----------------------

func exchangeAgo(d time.Duration, transcript, reply string) llmrelay.Exchange {
	return llmrelay.Exchange{At: fixtureNow.Add(-d), Transcript: transcript, Reply: reply}
}

func TestPairReply_Match(t *testing.T) {
	forceProfile(t, termenv.Ascii)
	e := &events.Event{
		EventType:     "speech_detected",
		Timestamp:     fixtureNow.Add(-30 * time.Second),
		Transcription: fs("hello there"),
	}
	hist := []llmrelay.Exchange{exchangeAgo(29*time.Second, "hello there", "hi human")}
	reply, ok := pairReply(e, hist)
	if !ok || reply != "hi human" {
		t.Errorf("pairReply = (%q, %v), want (\"hi human\", true)", reply, ok)
	}
}

func TestPairReply_NoMatch(t *testing.T) {
	e := &events.Event{
		EventType:     "speech_detected",
		Timestamp:     fixtureNow.Add(-30 * time.Second),
		Transcription: fs("hello there"),
	}
	// Different transcript: no pairing.
	if _, ok := pairReply(e, []llmrelay.Exchange{exchangeAgo(29*time.Second, "something else", "x")}); ok {
		t.Error("pairReply matched a different transcript")
	}
	// Nil / empty history: no pairing (renders as today).
	if _, ok := pairReply(e, nil); ok {
		t.Error("pairReply matched against nil history")
	}
	if _, ok := pairReply(e, []llmrelay.Exchange{}); ok {
		t.Error("pairReply matched against empty history")
	}
	// Nil event, wrong event type, nil/blank transcription: no pairing.
	if _, ok := pairReply(nil, []llmrelay.Exchange{exchangeAgo(time.Second, "hello there", "x")}); ok {
		t.Error("pairReply matched a nil event")
	}
	wakeword := *e
	wakeword.EventType = "wakeword_detected"
	if _, ok := pairReply(&wakeword, []llmrelay.Exchange{exchangeAgo(time.Second, "hello there", "x")}); ok {
		t.Error("pairReply matched a non-speech_detected event")
	}
	nilTrans := &events.Event{EventType: "speech_detected", Timestamp: e.Timestamp}
	if _, ok := pairReply(nilTrans, []llmrelay.Exchange{exchangeAgo(time.Second, "", "x")}); ok {
		t.Error("pairReply matched a nil transcription")
	}
	blank := &events.Event{EventType: "speech_detected", Timestamp: e.Timestamp, Transcription: fs("   ")}
	if _, ok := pairReply(blank, []llmrelay.Exchange{exchangeAgo(time.Second, "   ", "x")}); ok {
		t.Error("pairReply matched a blank transcription")
	}
}

func TestPairReply_MultiMatchTieBreakEarliestAtTimestamp(t *testing.T) {
	forceProfile(t, termenv.Ascii)
	e := &events.Event{
		EventType:     "speech_detected",
		Timestamp:     fixtureNow.Add(-30 * time.Second),
		Transcription: fs("same words"),
	}
	// Three exchanges share the transcript: one BEFORE the event timestamp
	// (a previous identical utterance — excluded), then two after. The
	// EARLIEST with At >= event.Timestamp wins.
	hist := []llmrelay.Exchange{
		exchangeAgo(60*time.Second, "same words", "older turn"), // At < timestamp
		exchangeAgo(20*time.Second, "same words", "middle turn"),
		exchangeAgo(10*time.Second, "same words", "newest turn"),
	}
	reply, ok := pairReply(e, hist)
	if !ok || reply != "middle turn" {
		t.Errorf("pairReply = (%q, %v), want (\"middle turn\", true) — earliest At >= timestamp", reply, ok)
	}
	// All candidates before the timestamp: no match.
	before := []llmrelay.Exchange{exchangeAgo(60*time.Second, "same words", "older turn")}
	if _, ok := pairReply(e, before); ok {
		t.Error("pairReply matched an exchange older than the event timestamp")
	}
	// At exactly the timestamp still pairs (>= is inclusive).
	same := []llmrelay.Exchange{exchangeAgo(30*time.Second, "same words", "same instant")}
	if reply, ok := pairReply(e, same); !ok || reply != "same instant" {
		t.Errorf("pairReply with At == timestamp = (%q, %v), want the exchange", reply, ok)
	}
}

func TestPairReply_FallbackLabelExcluded(t *testing.T) {
	forceProfile(t, termenv.Ascii)
	// The fallback label is filtered before auto-send, hence never in
	// history — but even if an exchange somehow carried it, it never pairs.
	e := &events.Event{
		EventType:     "speech_detected",
		Timestamp:     fixtureNow.Add(-30 * time.Second),
		Transcription: fs(stt.FallbackTranscript),
	}
	hist := []llmrelay.Exchange{exchangeAgo(29*time.Second, stt.FallbackTranscript, "should never show")}
	if _, ok := pairReply(e, hist); ok {
		t.Error("pairReply paired the fallback label")
	}
	// A real transcription never pairs with the fallback-labelled exchange.
	real := &events.Event{
		EventType:     "speech_detected",
		Timestamp:     fixtureNow.Add(-30 * time.Second),
		Transcription: fs("hello"),
	}
	if _, ok := pairReply(real, hist); ok {
		t.Error("pairReply paired a real transcript with the fallback exchange")
	}
}

// --- DETAIL pairing ------------------------------------------------------

func TestDetailLines_PairedLlmReply(t *testing.T) {
	forceProfile(t, termenv.Ascii)
	e := &events.Event{
		EventType:     "speech_detected",
		Timestamp:     fixtureNow.Add(-30 * time.Second),
		Transcription: fs("hello there"),
	}
	hist := []llmrelay.Exchange{exchangeAgo(29*time.Second, "hello there", "hi human")}
	joined := strings.Join(detailLines(e, 75, hist), "\n")
	if !strings.Contains(joined, "llm reply: hi human") {
		t.Errorf("detail missing the paired llm reply row in:\n%s", joined)
	}
	// The reply row follows the transcription row.
	iTrans, iReply := strings.Index(joined, "transcription: hello there"), strings.Index(joined, "llm reply: hi human")
	if iTrans < 0 || iReply < 0 || iReply < iTrans {
		t.Errorf("llm reply row not after the transcription row (trans@%d reply@%d) in:\n%s", iTrans, iReply, joined)
	}
	// Unpaired event (nil history) renders as today: no llm reply row.
	joined = strings.Join(detailLines(e, 75, nil), "\n")
	if strings.Contains(joined, "llm reply") {
		t.Errorf("detail renders an llm reply without history:\n%s", joined)
	}
	// Long reply: word-wrapped, never truncated.
	long := strings.Repeat("a rather verbose answer ", 12)
	hist = []llmrelay.Exchange{{At: fixtureNow.Add(-29 * time.Second), Transcript: "hello there", Reply: long}}
	lines := detailLines(e, 40, hist)
	joined = strings.Join(lines, "\n")
	if !strings.Contains(squash(joined), squash("llm reply: "+long)) {
		t.Errorf("long reply not present untruncated in detail:\n%s", joined)
	}
	for _, l := range lines {
		if strings.Contains(l, "…") {
			t.Errorf("detail line truncated with …: %q", l)
		}
	}
}

// --- LLM panel history size ----------------------------------------------

func TestView_LlmHistoryCount(t *testing.T) {
	hist := []llmrelay.Exchange{
		exchangeAgo(30*time.Second, "a", "b"),
		exchangeAgo(20*time.Second, "c", "d"),
		exchangeAgo(10*time.Second, "e", "f"),
	}
	v := plainModel(t, 80, 24, func(o *Options) {
		o.AutoSend = func() llmrelay.AutoSendStatus {
			return llmrelay.AutoSendStatus{SentCount: 3, LastModel: "llama3", LastReply: "hi", History: hist}
		}
	}).View()
	if !strings.Contains(v, "history: 3") {
		t.Errorf("LLM panel missing the history size in:\n%s", v)
	}
	// Model + last reply still render as today.
	for _, want := range []string{"llama3", `"hi"`} {
		if !strings.Contains(v, want) {
			t.Errorf("LLM panel missing %q in:\n%s", want, v)
		}
	}
	// Off (seam nil): renders "off" as today, no history line.
	v = plainModel(t, 80, 24, func(o *Options) { o.AutoSend = nil }).View()
	if !strings.Contains(v, "off") || strings.Contains(v, "history:") {
		t.Errorf("LLM off state changed in:\n%s", v)
	}
	// Known seam with empty history: history: 0.
	v = plainModel(t, 80, 24, func(o *Options) {
		o.AutoSend = func() llmrelay.AutoSendStatus {
			return llmrelay.AutoSendStatus{SentCount: 1, LastModel: "llama3"}
		}
	}).View()
	if !strings.Contains(v, "history: 0") {
		t.Errorf("LLM panel missing history: 0 in:\n%s", v)
	}
}

// --- 'c' clear key --------------------------------------------------------

func TestUpdate_ClearKeyInvokesSeam(t *testing.T) {
	forceProfile(t, termenv.Ascii)
	store := fixtureStore(t)
	cleared := 0
	m := newModel(Options{
		Store:         store,
		TickInterval:  time.Millisecond,
		ClearAutoSend: func() { cleared++ },
	})
	// Works while paused on an older event: selection untouched.
	m = press(m, keyDown)
	sel, follow := m.sel, m.follow
	m = press(m, runeKey("c"))
	if cleared != 1 {
		t.Errorf("c key did not invoke ClearAutoSend (cleared=%d, want 1)", cleared)
	}
	if m.sel != sel || m.follow != follow {
		t.Errorf("c key disturbed selection: sel=%d follow=%v, want %d/%v", m.sel, m.follow, sel, follow)
	}
	// Works while following too.
	m = press(m, keyEnd)
	m = press(m, runeKey("c"))
	if cleared != 2 {
		t.Errorf("c key while following did not invoke ClearAutoSend (cleared=%d, want 2)", cleared)
	}
	if !m.follow || m.sel != 0 {
		t.Errorf("c key disturbed follow state: follow=%v sel=%d", m.follow, m.sel)
	}
}

func TestUpdate_ClearKeyNilSeamNoOp(t *testing.T) {
	forceProfile(t, termenv.Ascii)
	m := newModel(Options{Store: fixtureStore(t)})
	sel, follow := m.sel, m.follow
	next, cmd := m.Update(runeKey("c"))
	if cmd != nil {
		t.Errorf("nil ClearAutoSend seam produced cmd %v, want nil", cmd)
	}
	m2 := next.(Model)
	if m2.sel != sel || m2.follow != follow {
		t.Errorf("nil-seam c key disturbed selection: sel=%d follow=%v", m2.sel, m2.follow)
	}
}

func TestView_FooterClearHistoryHint(t *testing.T) {
	// At the owner's 122 columns the full footer carries the
	// clear-history hint (the tighter footers drop it before the 'd'
	// diagnostics hint — see TestView_Footer).
	m := plainModel(t, 122, 56, nil)
	ls := viewLines(m)
	foot := ls[len(ls)-1]
	if !strings.Contains(foot, "c clear history") {
		t.Errorf("footer = %q, missing the clear-history hint", foot)
	}
	// Existing hints survive.
	for _, want := range []string{"q quit", "f follow", "PgUp/PgDn"} {
		if !strings.Contains(foot, want) {
			t.Errorf("footer = %q, missing %q", foot, want)
		}
	}
}

// --- budget: long paired reply keeps the fit guarantees -------------------

// pairedReplyModel: one long-transcript speech event with a paired
// 300+ char reply in the auto-send history.
func pairedReplyModel(t *testing.T, w, h int) Model {
	t.Helper()
	forceProfile(t, termenv.Ascii)
	long := strings.Repeat("the quick brown fox jumps over the lazy dog ", 5)
	reply := strings.Repeat("a rather verbose answer that wraps ", 8) // 312 chars
	store := events.NewStore(64, 16, fixtureNow.Add(-time.Hour))
	store.AddEvent(events.Event{
		EventType:     "speech_detected",
		Timestamp:     fixtureNow.Add(-30 * time.Second),
		DeviceID:      "udp_primary",
		Transcription: &long,
	})
	hist := []llmrelay.Exchange{{
		At:         fixtureNow.Add(-29 * time.Second),
		Transcript: strings.TrimSpace(long), // what the worker actually sent (it trims before queueing)
		Reply:      reply,
	}}
	m := newModel(Options{
		Store: store,
		Now:   func() time.Time { return fixtureNow },
		AutoSend: func() llmrelay.AutoSendStatus {
			return llmrelay.AutoSendStatus{SentCount: 1, LastModel: "llama3", LastReply: reply, History: hist}
		},
	})
	m.width, m.height = w, h
	return m
}

func TestView_PairedLongReplyFitsAt60x20(t *testing.T) {
	m := pairedReplyModel(t, 60, 20)
	var v string
	func() {
		defer func() {
			if r := recover(); r != nil {
				t.Fatalf("View() panicked at 60x20 with a long paired reply: %v", r)
			}
		}()
		v = m.View()
	}()
	ls := viewLines(m)
	if len(ls) > 20 {
		t.Errorf("60x20: %d lines > 20 in:\n%s", len(ls), v)
	}
	for _, l := range ls {
		if lw := ansi.StringWidth(l); lw > 60 {
			t.Errorf("60x20: line width %d > 60: %q", lw, l)
		}
	}
	if !strings.Contains(v, "DETAIL") || !strings.Contains(v, "EVENTS") || !strings.Contains(v, "LLM") {
		t.Errorf("60x20: sections missing in:\n%s", v)
	}
	if !strings.Contains(v, "history: 1") {
		t.Errorf("60x20: history line missing in:\n%s", v)
	}
}

func TestView_PairedLongReplyNoPanicAtTinySizes(t *testing.T) {
	sizes := [][2]int{{40, 10}, {30, 6}, {12, 3}, {4, 2}, {1, 1}}
	for _, sz := range sizes {
		w, h := sz[0], sz[1]
		t.Run("", func(t *testing.T) {
			m := pairedReplyModel(t, w, h)
			var v string
			func() {
				defer func() {
					if r := recover(); r != nil {
						t.Fatalf("View() panicked at %dx%d with a long paired reply: %v", w, h, r)
					}
				}()
				v = m.View()
			}()
			ls := strings.Split(v, "\n")
			if len(ls) > h {
				t.Errorf("%dx%d: %d lines > height", w, h, len(ls))
			}
			for _, l := range ls {
				if lw := ansi.StringWidth(l); lw > w {
					t.Errorf("%dx%d: line width %d > %d: %q", w, h, lw, w, l)
				}
			}
		})
	}
}

func TestView_PairedReplyShownFullInDetail(t *testing.T) {
	m := pairedReplyModel(t, 80, 60)
	v := m.View()
	d := detailSection(v)
	if len(d) == 0 {
		t.Fatalf("DETAIL section missing in:\n%s", v)
	}
	reply := strings.Repeat("a rather verbose answer that wraps ", 8)
	joined := strings.ReplaceAll(strings.Join(d, ""), "│", "")
	if !strings.Contains(squash(joined), squash("llm reply: "+reply)) {
		t.Errorf("paired reply not present untruncated in DETAIL:\n%s", joined)
	}
}
