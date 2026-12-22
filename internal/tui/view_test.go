package tui

import (
	"strconv"
	"strings"
	"testing"
	"time"

	"audioserver/internal/events"
	"audioserver/internal/llmrelay"
	"audioserver/internal/stt"
	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/muesli/termenv"
)

// forceProfile pins the lipgloss color profile for the duration of a test so
// rendering is deterministic without a TTY, and restores it afterwards.
func forceProfile(t *testing.T, p termenv.Profile) {
	t.Helper()
	prev := lipgloss.ColorProfile()
	lipgloss.SetColorProfile(p)
	t.Cleanup(func() { lipgloss.SetColorProfile(prev) })
}

// plainModel builds a fully-wired fixture model (ASCII colors so substring
// assertions are escape-free) at the given terminal size.
func plainModel(t *testing.T, w, h int, mutate func(*Options)) Model {
	t.Helper()
	forceProfile(t, termenv.Ascii)
	opts := Options{
		Store:     fixtureStore(t),
		STTStatus: func() stt.ServiceStatus { return stt.ServiceStatus{Available: true, Mode: stt.ModeFallback} },
		AutoSend: func() llmrelay.AutoSendStatus {
			return llmrelay.AutoSendStatus{SentCount: 1, LastModel: "llama3", LastReply: "hello back"}
		},
		WyomingOn:  true,
		WakePhrase: "hey jarvis",
		LLMModel:   "llama3",
		Now:        func() time.Time { return fixtureNow },
	}
	if mutate != nil {
		mutate(&opts)
	}
	m := newModel(opts)
	m.width, m.height = w, h
	return m
}

func viewLines(m Model) []string { return strings.Split(m.View(), "\n") }

func joined(lines []string) string { return strings.Join(lines, "\n") }

func TestView_Header(t *testing.T) {
	v := plainModel(t, 80, 24, nil).View()
	for _, want := range []string{"AUDIO SERVER", "up 1h30m", "STT: service_with_fallback", "wyoming on", "auto ON"} {
		if !strings.Contains(v, want) {
			t.Errorf("header missing %q in:\n%s", want, v)
		}
	}
	// STT availability OK.
	if !strings.Contains(v, "OK") {
		t.Errorf("STT availability OK missing in:\n%s", v)
	}
	// wyoming off variant.
	v2 := plainModel(t, 80, 24, func(o *Options) { o.WyomingOn = false }).View()
	if !strings.Contains(v2, "wyoming off") {
		t.Errorf("wyoming off missing in:\n%s", v2)
	}
	// STT down variant.
	v3 := plainModel(t, 80, 24, func(o *Options) {
		o.STTStatus = func() stt.ServiceStatus { return stt.ServiceStatus{Available: false, Mode: stt.ModeStrict} }
	}).View()
	if !strings.Contains(v3, "DOWN") {
		t.Errorf("STT DOWN missing in:\n%s", v3)
	}
	// STT unknown variant (seam nil).
	v4 := plainModel(t, 80, 24, func(o *Options) { o.STTStatus = nil }).View()
	if !strings.Contains(v4, "UNKNOWN") {
		t.Errorf("STT UNKNOWN missing in:\n%s", v4)
	}
}

func TestView_Devices(t *testing.T) {
	v := plainModel(t, 80, 24, nil).View()
	if !strings.Contains(v, "DEVICES") {
		t.Fatalf("DEVICES section missing in:\n%s", v)
	}
	// udp_primary: level bar for -31.5 dBFS is 3/6 filled, numeric always shown.
	for _, want := range []string{"udp_primary", "(udp)", "▓▓▓░░░", "-31.5dBFS", "buf 3"} {
		if !strings.Contains(v, want) {
			t.Errorf("device row missing %q in:\n%s", want, v)
		}
	}
	// microphone: ingress down + no level → n/a.
	if !strings.Contains(v, "microphone") || !strings.Contains(v, "DOWN") {
		t.Errorf("microphone DOWN row missing in:\n%s", v)
	}
	if !strings.Contains(v, "n/a") {
		t.Errorf("nil dBFS should render n/a in:\n%s", v)
	}
}

func TestView_Wake(t *testing.T) {
	v := plainModel(t, 80, 24, nil).View()
	if !strings.Contains(v, "WAKE") {
		t.Fatalf("WAKE section missing in:\n%s", v)
	}
	// Configured phrase + scoreboard entries with 0..1 bars.
	for _, want := range []string{"hey jarvis", "▓▓▓▓▓▓▓▓░░", "0.82", "computer", "▓▓▓░░░░░░░", "0.31"} {
		if !strings.Contains(v, want) {
			t.Errorf("wake panel missing %q in:\n%s", want, v)
		}
	}
}

func TestView_EventsNewestFirstQuotedTruncated(t *testing.T) {
	// 100x30: with the LLM panel's budget accurate (the unconditional
	// speak line counts), 80x24 shows only two event rows — the ordering
	// assertions below need all three fixture event types visible.
	v := plainModel(t, 100, 30, nil).View()
	if !strings.Contains(v, "EVENTS") {
		t.Fatalf("EVENTS section missing in:\n%s", v)
	}
	iErr := strings.Index(v, "detection_error")
	iSpeech := strings.Index(v, "speech_detected")
	iWake := strings.Index(v, "wakeword_detected")
	if iErr < 0 || iSpeech < 0 || iWake < 0 {
		t.Fatalf("event types missing in:\n%s", v)
	}
	if !(iErr < iSpeech && iSpeech < iWake) {
		t.Errorf("events not newest-first: detection_error@%d speech_detected@%d wakeword_detected@%d in:\n%s", iErr, iSpeech, iWake, v)
	}
	// Transcript quoted + truncated (the fixture transcript is 65 chars).
	if !strings.Contains(v, `"this transcript is delib…"`) {
		t.Errorf("long transcript not quoted+truncated in:\n%s", v)
	}
	// Error suffix when present.
	if !strings.Contains(v, "upstream exploded") {
		t.Errorf("error text missing in:\n%s", v)
	}
	// The EVENTS row (first match — the DETAIL section below also mentions
	// the type) carries the ! error suffix.
	errLine := ""
	for _, l := range viewLines(mustModel(t, 100, 30)) {
		if strings.Contains(l, "detection_error") {
			errLine = l
			break
		}
	}
	if !strings.Contains(errLine, "!") {
		t.Errorf("error line lacks ! suffix in:\n%s", errLine)
	}
}

func mustModel(t *testing.T, w, h int) Model {
	t.Helper()
	return plainModel(t, w, h, nil)
}

func TestView_EventColors(t *testing.T) {
	forceProfile(t, termenv.TrueColor)
	store := fixtureStore(t)
	store.AddEvent(events.Event{EventType: "voice_activity", Timestamp: time.Now()})
	m := newModel(Options{Store: store, STTStatus: func() stt.ServiceStatus { return stt.ServiceStatus{} }, TickInterval: time.Millisecond})
	m.width, m.height = 80, 24
	// The newest event (voice_activity) is selected by default and carries
	// the selection's reverse-video style; move the cursor to detection_error
	// so this test keeps asserting per-TYPE colors on unselected rows.
	m.sel = 1
	v := m.View()

	// colorOf returns the frame-interior content of the line holding typ
	// (borders are stripped: they carry the frame color, not the event's).
	colorOf := func(typ string) (string, bool) {
		for _, l := range strings.Split(v, "\n") {
			if !strings.Contains(l, typ) {
				continue
			}
			content := l
			if i := strings.Index(content, "│"); i >= 0 {
				content = content[i+1:]
			}
			if j := strings.LastIndex(content, "│"); j >= 0 {
				content = content[:j]
			}
			return content, true
		}
		return "", false
	}
	cyan, ok := colorOf("wakeword_detected")
	if !ok || !strings.Contains(cyan, "\x1b[") {
		t.Errorf("wakeword_detected line not ANSI-colored: %q", cyan)
	}
	green, ok := colorOf("speech_detected")
	if !ok || !strings.Contains(green, "\x1b[") {
		t.Errorf("speech_detected line not ANSI-colored: %q", green)
	}
	red, ok := colorOf("detection_error")
	if !ok || !strings.Contains(red, "\x1b[") {
		t.Errorf("detection_error line not ANSI-colored: %q", red)
	}
	plain, ok := colorOf("voice_activity")
	if !ok || strings.Contains(plain, "\x1b[") {
		t.Errorf("other event types must stay default-colored: %q", plain)
	}
}

func TestView_LLMStates(t *testing.T) {
	// reply state
	v := plainModel(t, 80, 24, nil).View()
	if !strings.Contains(v, "LLM") || !strings.Contains(v, "llama3") || !strings.Contains(v, `"hello back"`) {
		t.Errorf("LLM reply state missing in:\n%s", v)
	}
	// error state
	v = plainModel(t, 80, 24, func(o *Options) {
		o.AutoSend = func() llmrelay.AutoSendStatus {
			return llmrelay.AutoSendStatus{SentCount: 1, LastModel: "llama3", LastError: "boom"}
		}
	}).View()
	if !strings.Contains(v, "boom") {
		t.Errorf("LLM error state missing in:\n%s", v)
	}
	// idle state
	v = plainModel(t, 80, 24, func(o *Options) {
		o.AutoSend = func() llmrelay.AutoSendStatus { return llmrelay.AutoSendStatus{} }
	}).View()
	if !strings.Contains(v, "idle") {
		t.Errorf("LLM idle state missing in:\n%s", v)
	}
	// off state (seam nil)
	v = plainModel(t, 80, 24, func(o *Options) { o.AutoSend = nil }).View()
	if !strings.Contains(v, "off") {
		t.Errorf("LLM off state missing in:\n%s", v)
	}
}

func TestView_Footer(t *testing.T) {
	// The owner's 122-column terminal: the full footer lists the 'd'
	// diagnostics binding AND the 'm' mode binding (plus clear history),
	// alongside the navigation hints and the render size.
	m := plainModel(t, 122, 56, nil)
	ls := viewLines(m)
	foot := ls[len(ls)-1]
	for _, want := range []string{"select", "PgUp/PgDn", "f follow", "c clear history", "m mode", "d diagnostics", "q quit", "122x56"} {
		if !strings.Contains(foot, want) {
			t.Errorf("122-wide footer = %q, missing %q", foot, want)
		}
	}
	// Narrow terminal: the fallback drops the long labels first but STILL
	// lists 'd' (owner requirement: its command key is listed at the
	// bottom of the screen).
	m60 := plainModel(t, 60, 20, nil)
	ls60 := viewLines(m60)
	foot60 := ls60[len(ls60)-1]
	for _, want := range []string{"d diag", "q quit", "60x20"} {
		if !strings.Contains(foot60, want) {
			t.Errorf("60-wide footer = %q, missing %q", foot60, want)
		}
	}
}

// The footer width ladder, pinned per tier: the widest candidate that
// fits wins, the 'd' binding is listed at every usable width, and no
// returned line ever overflows its terminal (below the narrowest fit the
// line is returned as-is and enforceSize clips it, as before).
func TestView_FooterLineWidthLadder(t *testing.T) {
	size := "122x56"
	if f := footerLine(122, size); !strings.Contains(f, "d diagnostics") || !strings.Contains(f, "m mode") || !strings.Contains(f, "c clear history") {
		t.Errorf("122-wide footerLine = %q, want the full variant (d + m + c)", f)
	}
	if f := footerLine(90, size); !strings.Contains(f, "d diagnostics") || !strings.Contains(f, "m mode") || strings.Contains(f, "c clear history") {
		t.Errorf("90-wide footerLine = %q, want d + m without c", f)
	}
	if f := footerLine(60, "60x20"); !strings.Contains(f, "d diag") {
		t.Errorf("60-wide footerLine = %q, want the narrow fallback listing d", f)
	}
	for w := 60; w <= 240; w++ {
		f := footerLine(w, "240x240")
		if lw := ansi.StringWidth(f); lw > w {
			t.Fatalf("footerLine(%d) is %d columns, want at most %d: %q", w, lw, w, f)
		}
	}
}

// --- DETAIL section / selection / follow indicator -----------------------

// detailSection extracts the body lines between the DETAIL heading and the
// next section heading (LLM).
func detailSection(v string) []string {
	var out []string
	in := false
	for _, l := range strings.Split(v, "\n") {
		if !in {
			if strings.Contains(l, "DETAIL") {
				in = true
			}
			continue
		}
		if strings.Contains(l, "LLM") {
			break
		}
		out = append(out, l)
	}
	return out
}

func squash(s string) string { return strings.Join(strings.Fields(s), "") }

func longTranscriptModel(t *testing.T, w, h int) Model {
	t.Helper()
	forceProfile(t, termenv.Ascii)
	// >200 chars: 5 x 45 = 225.
	long := strings.Repeat("the quick brown fox jumps over the lazy dog ", 5)
	store := events.NewStore(64, 16, fixtureNow.Add(-time.Hour))
	store.AddEvent(events.Event{
		EventType:     "speech_detected",
		Timestamp:     fixtureNow.Add(-30 * time.Second),
		DeviceID:      "udp_primary",
		Transcription: &long,
	})
	m := newModel(Options{
		Store: store,
		Now:   func() time.Time { return fixtureNow },
	})
	m.width, m.height = w, h
	return m
}

func TestView_DetailFullTranscriptUntruncated(t *testing.T) {
	m := longTranscriptModel(t, 80, 40)
	v := m.View()
	d := detailSection(v)
	if len(d) == 0 {
		t.Fatalf("DETAIL section missing in:\n%s", v)
	}
	for _, l := range d {
		if strings.Contains(l, "…") {
			t.Errorf("detail line truncated with …: %q", l)
		}
	}
	// Strip the frame borders, then whitespace: the wrapped detail lines
	// must reproduce the full transcript verbatim.
	joined := strings.ReplaceAll(strings.Join(d, ""), "│", "")
	long := strings.Repeat("the quick brown fox jumps over the lazy dog ", 5)
	if !strings.Contains(squash(joined), squash("transcription: "+long)) {
		t.Errorf("full transcript not present untruncated in detail:\n%s", joined)
	}
}

func TestView_DetailOnlyWhenSet(t *testing.T) {
	forceProfile(t, termenv.Ascii)
	e := &events.Event{
		EventType:         "wakeword_detected",
		Timestamp:         fixtureNow,
		WakewordPhrase:    fs("hey jarvis"),
		WakewordScores:    []float64{0.82, 0.175},
		SpeakerID:         fs("speaker_a"),
		SpeakerConfidence: fp(0.906),
	}
	lines := detailLines(e, 75, nil)
	joined := strings.Join(lines, "\n")
	for _, want := range []string{"type: wakeword_detected", "timestamp:", "wakeword: hey jarvis", "scores: 0.82, 0.175", "speaker: speaker_a", "confidence: 0.906"} {
		if !strings.Contains(joined, want) {
			t.Errorf("detail missing %q in:\n%s", want, joined)
		}
	}
	for _, unwanted := range []string{"transcription", "error", "device"} {
		if strings.Contains(joined, unwanted) {
			t.Errorf("detail must omit unset fields, found %q in:\n%s", unwanted, joined)
		}
	}
}

func TestView_DetailEmptyStoreRendersNothing(t *testing.T) {
	forceProfile(t, termenv.Ascii)
	m := newModel(Options{Store: events.NewStore(8, 8, fixtureNow), Now: func() time.Time { return fixtureNow }})
	m.width, m.height = 80, 24
	v := m.View()
	if strings.Contains(v, "DETAIL") {
		t.Errorf("empty store must render no DETAIL section in:\n%s", v)
	}
	if !strings.Contains(v, "no events yet") {
		t.Errorf("empty store should keep the EVENTS placeholder in:\n%s", v)
	}
}

func TestView_SelectionHighlightReverseVideo(t *testing.T) {
	forceProfile(t, termenv.TrueColor)
	store := fixtureStore(t)
	m := newModel(Options{Store: store, TickInterval: time.Millisecond})
	m.width, m.height = 80, 24
	v := m.View()

	firstError, firstSpeech := "", ""
	for _, l := range strings.Split(v, "\n") {
		if firstError == "" && strings.Contains(l, "detection_error") {
			firstError = l
		}
		if firstSpeech == "" && strings.Contains(l, "speech_detected") {
			firstSpeech = l
		}
	}
	// The newest event (index 0, selected by default) is reverse video.
	if !strings.Contains(firstError, "\x1b[7m") {
		t.Errorf("selected row lacks reverse video (%q) in:\n%s", firstError, v)
	}
	// Unselected rows carry only their type color, never reverse video.
	if strings.Contains(firstSpeech, "\x1b[7m") {
		t.Errorf("unselected row has reverse video: %q", firstSpeech)
	}
}

func TestView_FollowIndicatorCountsPausedArrivals(t *testing.T) {
	forceProfile(t, termenv.Ascii)
	store := fixtureStore(t)
	m := newModel(Options{Store: store, TickInterval: time.Millisecond, Now: func() time.Time { return fixtureNow }})
	m.width, m.height = 80, 24
	// Pause follow, then let two events arrive.
	m = press(m, tea.KeyMsg{Type: tea.KeyDown})
	store.AddEvent(events.Event{EventType: "speech_detected", Timestamp: fixtureNow.Add(-9 * time.Second)})
	store.AddEvent(events.Event{EventType: "speech_detected", Timestamp: fixtureNow.Add(-8 * time.Second)})
	next, _ := m.Update(tickMsg(time.Now()))
	m = next.(Model)

	v := m.View()
	if !strings.Contains(v, "+2 new (f to follow)") {
		t.Errorf("indicator missing in:\n%s", v)
	}
	// The view is not yanked: the selection is still past the newest row.
	if m.sel == 0 {
		t.Errorf("follow paused: sel=%d, want > 0", m.sel)
	}
	// Re-follow clears the indicator.
	m = press(m, tea.KeyMsg{Type: tea.KeyEnd})
	if strings.Contains(m.View(), "f to follow") {
		t.Errorf("indicator survived End in:\n%s", m.View())
	}
}

func TestView_FitsAt60x20WithSelectionAndLongDetail(t *testing.T) {
	m := longTranscriptModel(t, 60, 20)
	var v string
	func() {
		defer func() {
			if r := recover(); r != nil {
				t.Fatalf("View() panicked at 60x20 with long detail: %v", r)
			}
		}()
		v = m.View()
	}()
	ls := viewLines(m)
	if len(ls) > 20 {
		t.Errorf("60x20: %d lines > 20 in:\n%s", len(ls), v)
	}
	for _, l := range ls {
		if w := ansi.StringWidth(l); w > 60 {
			t.Errorf("60x20: line width %d > 60: %q", w, l)
		}
	}
	if !strings.Contains(v, "DETAIL") {
		t.Errorf("60x20: DETAIL section missing in:\n%s", v)
	}
	if !strings.Contains(v, "EVENTS") || !strings.Contains(v, "LLM") {
		t.Errorf("60x20: EVENTS/LLM sections missing in:\n%s", v)
	}
}

func TestView_NoPanicAt40x10WithSelectionAndLongDetail(t *testing.T) {
	sizes := [][2]int{{40, 10}, {30, 6}, {12, 3}, {4, 2}, {1, 1}}
	for _, sz := range sizes {
		w, h := sz[0], sz[1]
		t.Run("", func(t *testing.T) {
			forceProfile(t, termenv.Ascii)
			m := longTranscriptModel(t, w, h)
			// Select an older event so the detail is the long one.
			m = press(m, tea.KeyMsg{Type: tea.KeyDown})
			m = press(m, tea.KeyMsg{Type: tea.KeyHome})
			var v string
			func() {
				defer func() {
					if r := recover(); r != nil {
						t.Fatalf("View() panicked at %dx%d with selection+long detail: %v", w, h, r)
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

func TestView_FitsAt60x20(t *testing.T) {
	m := plainModel(t, 60, 20, nil)
	v := m.View()
	ls := viewLines(m)
	if len(ls) > 20 {
		t.Errorf("60x20: %d lines > 20 in:\n%s", len(ls), v)
	}
	for _, l := range ls {
		if w := ansi.StringWidth(l); w > 60 {
			t.Errorf("60x20: line width %d > 60: %q", w, l)
		}
	}
	for _, want := range []string{"AUDIO SERVER", "DEVICES", "WAKE", "EVENTS", "LLM", "q quit"} {
		if !strings.Contains(v, want) {
			t.Errorf("60x20: %q missing in:\n%s", want, v)
		}
	}
}

func TestView_ClippingExtremeSizes(t *testing.T) {
	sizes := [][2]int{{60, 20}, {40, 10}, {30, 6}, {12, 3}, {4, 2}, {1, 1}}
	for _, sz := range sizes {
		w, h := sz[0], sz[1]
		t.Run("", func(t *testing.T) {
			m := plainModel(t, w, h, nil)
			var v string
			func() {
				defer func() {
					if r := recover(); r != nil {
						t.Fatalf("View() panicked at %dx%d: %v", w, h, r)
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

func TestView_PureFunctionOfState(t *testing.T) {
	m := plainModel(t, 80, 24, nil)
	if m.View() != m.View() {
		t.Error("View() is not a pure function of model state")
	}
}

// --- STREAM section (live partials) ---------------------------------------

func TestView_StreamSectionAbsentWhenInactive(t *testing.T) {
	// Seam nil: the section renders nothing (no heading, no text).
	v := plainModel(t, 80, 24, nil).View()
	if strings.Contains(v, "streaming") {
		t.Errorf("inactive stream (nil seam) must render nothing, found:\n%s", v)
	}
	// Seam returning ("", false).
	v = plainModel(t, 80, 24, func(o *Options) {
		o.Partial = func() (string, bool) { return "", false }
	}).View()
	if strings.Contains(v, "streaming") {
		t.Errorf("inactive stream (\"\", false) must render nothing, found:\n%s", v)
	}
	// Seam returning ("", true): empty text still renders nothing.
	v = plainModel(t, 80, 24, func(o *Options) {
		o.Partial = func() (string, bool) { return "", true }
	}).View()
	if strings.Contains(v, "streaming") {
		t.Errorf("inactive stream (\"\", true) must render nothing, found:\n%s", v)
	}
}

func TestView_StreamSectionShowsPartial(t *testing.T) {
	m := plainModel(t, 80, 24, func(o *Options) {
		o.Partial = func() (string, bool) { return "terve maailma", true }
	})
	v := m.View()
	if !strings.Contains(v, "streaming ▸ terve maailma") {
		t.Errorf("active stream line missing in:\n%s", v)
	}
	// Position: a thin section BETWEEN WAKE and EVENTS.
	iWake := strings.Index(v, "WAKE")
	iStream := strings.Index(v, "streaming")
	iEvents := strings.Index(v, "EVENTS")
	if iWake < 0 || iStream < 0 || iEvents < 0 {
		t.Fatalf("WAKE/streaming/EVENTS not all present in:\n%s", v)
	}
	if !(iWake < iStream && iStream < iEvents) {
		t.Errorf("stream section not between WAKE and EVENTS (wake@%d stream@%d events@%d) in:\n%s",
			iWake, iStream, iEvents, v)
	}
}

func TestStreamLines_CapAndEllipsis(t *testing.T) {
	forceProfile(t, termenv.Ascii)
	// Long text: capped at maxStreamLines, last visible line marked with …,
	// every line within the wrap width.
	long := strings.Repeat("sanapitu ", 60)
	lines := streamLines(long, 30)
	if len(lines) != maxStreamLines {
		t.Fatalf("streamLines returned %d lines, want %d (cap)\n%v", len(lines), maxStreamLines, lines)
	}
	for i, l := range lines {
		if w := ansi.StringWidth(l); w > 30 {
			t.Errorf("line %d width %d > 30: %q", i, w, l)
		}
	}
	if !strings.HasSuffix(lines[maxStreamLines-1], "…") {
		t.Errorf("capped stream must end with …, last line = %q", lines[maxStreamLines-1])
	}
	if !strings.HasPrefix(lines[0], "streaming ▸ ") {
		t.Errorf("first stream line must carry the streaming ▸ prefix, got %q", lines[0])
	}
	// Short text: no cap, no ellipsis.
	lines = streamLines("hello world", 40)
	if len(lines) != 1 || strings.HasSuffix(lines[0], "…") {
		t.Errorf("short stream = %v, want one unmarked line", lines)
	}
	// Empty text: nothing at all.
	if got := streamLines("", 40); got != nil {
		t.Errorf("empty stream = %v, want nil", got)
	}
}

func TestView_StreamFitsAt60x20WithLongPartial(t *testing.T) {
	m := plainModel(t, 60, 20, func(o *Options) {
		o.Partial = func() (string, bool) {
			return strings.Repeat("pitkä osakenttä ", 20), true
		}
	})
	var v string
	func() {
		defer func() {
			if r := recover(); r != nil {
				t.Fatalf("View() panicked at 60x20 with an active long partial: %v", r)
			}
		}()
		v = m.View()
	}()
	ls := viewLines(m)
	if len(ls) > 20 {
		t.Errorf("60x20: %d lines > 20 in:\n%s", len(ls), v)
	}
	for _, l := range ls {
		if w := ansi.StringWidth(l); w > 60 {
			t.Errorf("60x20: line width %d > 60: %q", w, l)
		}
	}
	if !strings.Contains(v, "streaming ▸") {
		t.Errorf("60x20: active partial missing in:\n%s", v)
	}
}

func TestView_StreamNoPanicAtTinySizes(t *testing.T) {
	sizes := [][2]int{{40, 10}, {30, 6}, {12, 3}, {4, 2}, {1, 1}}
	for _, sz := range sizes {
		w, h := sz[0], sz[1]
		t.Run("", func(t *testing.T) {
			m := plainModel(t, w, h, func(o *Options) {
				o.Partial = func() (string, bool) {
					return strings.Repeat("ääri-ilmaisin ", 30), true
				}
			})
			var v string
			func() {
				defer func() {
					if r := recover(); r != nil {
						t.Fatalf("View() panicked at %dx%d with an active long partial: %v", w, h, r)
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

func TestView_StreamPureWithStaticSeam(t *testing.T) {
	m := plainModel(t, 80, 24, func(o *Options) {
		o.Partial = func() (string, bool) { return "statiikkapala", true }
	})
	if m.View() != m.View() {
		t.Error("View() with a static Partial seam is not a pure function of model state")
	}
}

// --- stt_path badge (EVENTS row compact tag + DETAIL field row) ---------

func TestEventRowText_SttPathBadge(t *testing.T) {
	forceProfile(t, termenv.Ascii)
	// The badge is pinned per value and appears ONLY when the metadata
	// field is present, non-empty, and a string.
	base := events.Event{
		EventType: "speech_detected",
		Timestamp: fixtureNow,
		DeviceID:  "udp_primary",
	}
	for path, want := range map[string]string{
		"wyoming":  "[wyoming]",
		"fallback": "[fallback]",
		"buffered": "[buffered]",
	} {
		e := base
		e.Metadata = map[string]any{"stt_path": path}
		if got := eventRowText(e); !strings.Contains(got, want) {
			t.Errorf("eventRowText with stt_path %q = %q, want it to contain %q", path, got, want)
		}
	}
	e := base
	if got := eventRowText(e); strings.Contains(got, "[") {
		t.Errorf("eventRowText without metadata contains a badge: %q", got)
	}
	e.Metadata = map[string]any{"stt_path": ""}
	if got := eventRowText(e); strings.Contains(got, "[") {
		t.Errorf("eventRowText with empty stt_path contains a badge: %q", got)
	}
	// A non-string value (e.g. decoded from JSON as float64) renders no badge.
	e.Metadata = map[string]any{"stt_path": 42.0}
	if got := eventRowText(e); strings.Contains(got, "[") {
		t.Errorf("eventRowText with non-string stt_path contains a badge: %q", got)
	}
}

func TestView_SttPathBadgeInEventRow(t *testing.T) {
	forceProfile(t, termenv.Ascii)
	store := events.NewStore(16, 8, fixtureNow.Add(-time.Minute))
	store.AddEvent(events.Event{
		EventType:     "speech_detected",
		Timestamp:     fixtureNow.Add(-30 * time.Second),
		DeviceID:      "udp_primary",
		Transcription: fs("hello"),
		Metadata:      map[string]any{"stt_path": "wyoming"},
	})
	m := newModel(Options{Store: store, Now: func() time.Time { return fixtureNow }})
	m.width, m.height = 80, 24
	var row string
	for _, l := range viewLines(m) {
		if strings.Contains(l, "speech_detected") && strings.Contains(l, "EVENTS") == false {
			// The EVENTS row itself (the DETAIL row says "type: ...").
			if !strings.Contains(l, "type:") {
				row = l
				break
			}
		}
	}
	if row == "" {
		t.Fatalf("EVENTS row for the speech event not found in:\n%s", m.View())
	}
	if !strings.Contains(row, "[wyoming]") {
		t.Errorf("EVENTS row lacks the [wyoming] badge: %q", row)
	}
}

func TestView_SttPathDetailField(t *testing.T) {
	forceProfile(t, termenv.Ascii)
	e := &events.Event{
		EventType: "speech_detected",
		Timestamp: fixtureNow,
		DeviceID:  "udp_primary",
		Metadata:  map[string]any{"stt_path": "fallback"},
	}
	lines := detailLines(e, 75, nil)
	joined := strings.Join(lines, "\n")
	if !strings.Contains(joined, "stt_path: fallback") {
		t.Errorf("detail missing the stt_path field row in:\n%s", joined)
	}
	// Unset metadata renders no row at all.
	delete(e.Metadata, "stt_path")
	if joined := strings.Join(detailLines(e, 75, nil), "\n"); strings.Contains(joined, "stt_path") {
		t.Errorf("detail renders stt_path for an event without it:\n%s", joined)
	}
}

// --- stt_fallback: the user-visible STT degradation (event row + header badge)

func TestEventRowText_SttFallback(t *testing.T) {
	forceProfile(t, termenv.Ascii)
	// The row carries the event type, the device, the QUOTED (and, at 27
	// runes, truncated) placeholder, and the [stt_path] badge — the same
	// field discipline as the speech rows; only the colour differs (red,
	// like the error rows).
	e := events.Event{
		EventType:     "stt_fallback",
		Timestamp:     fixtureNow,
		DeviceID:      "cam_1",
		Transcription: fs(stt.FallbackTranscript),
		Metadata:      map[string]any{"stt_path": "buffered"},
	}
	got := eventRowText(e)
	want := strconv.Quote(truncRunes(stt.FallbackTranscript, transcriptRunes))
	for _, sub := range []string{"stt_fallback", "cam_1", want, "[buffered]"} {
		if !strings.Contains(got, sub) {
			t.Errorf("eventRowText(stt_fallback) = %q, want it to contain %q", got, sub)
		}
	}
}

func TestView_SttFallbackEventRow(t *testing.T) {
	forceProfile(t, termenv.Ascii)
	store := events.NewStore(16, 8, fixtureNow.Add(-time.Minute))
	store.AddEvent(events.Event{
		EventType:     "stt_fallback",
		Timestamp:     fixtureNow.Add(-30 * time.Second),
		DeviceID:      "udp_primary",
		Transcription: fs(stt.FallbackTranscript),
		Metadata:      map[string]any{"stt_path": "buffered"},
	})
	m := newModel(Options{Store: store, Now: func() time.Time { return fixtureNow }})
	m.width, m.height = 80, 24
	var row string
	for _, l := range viewLines(m) {
		if strings.Contains(l, "stt_fallback") && !strings.Contains(l, "type:") {
			// The EVENTS row itself (the DETAIL row says "type: ...").
			row = l
			break
		}
	}
	if row == "" {
		t.Fatalf("EVENTS row for the stt_fallback event not found in:\n%s", m.View())
	}
	if !strings.Contains(row, "[buffered]") || !strings.Contains(row, "udp_primary") {
		t.Errorf("EVENTS row lacks the badge/device: %q", row)
	}
}

func TestView_SttFallbackHeaderBadge(t *testing.T) {
	forceProfile(t, termenv.Ascii)
	// Present: the NEWEST speech_detected carries the placeholder — the
	// badge names its device.
	store := events.NewStore(16, 8, fixtureNow.Add(-time.Minute))
	store.AddEvent(events.Event{
		EventType:     "stt_fallback",
		Timestamp:     fixtureNow.Add(-40 * time.Second),
		DeviceID:      "cam_1",
		Transcription: fs(stt.FallbackTranscript),
	})
	store.AddEvent(events.Event{
		EventType:     "speech_detected",
		Timestamp:     fixtureNow.Add(-30 * time.Second),
		DeviceID:      "cam_1",
		Transcription: fs(stt.FallbackTranscript),
	})
	m := newModel(Options{Store: store, Now: func() time.Time { return fixtureNow }})
	m.width, m.height = 80, 24
	if v := m.View(); !strings.Contains(v, "STT FALLBACK cam_1") {
		t.Errorf("header badge missing for a placeholder-carrying newest detection in:\n%s", v)
	}

	// Absent: a NEWER successful detection clears the badge — the gate is
	// current state, not session history (self-clearing).
	store2 := events.NewStore(16, 8, fixtureNow.Add(-time.Minute))
	store2.AddEvent(events.Event{EventType: "stt_fallback", Timestamp: fixtureNow.Add(-50 * time.Second), DeviceID: "cam_1", Transcription: fs(stt.FallbackTranscript)})
	store2.AddEvent(events.Event{EventType: "speech_detected", Timestamp: fixtureNow.Add(-40 * time.Second), DeviceID: "cam_1", Transcription: fs(stt.FallbackTranscript)})
	store2.AddEvent(events.Event{EventType: "speech_detected", Timestamp: fixtureNow.Add(-30 * time.Second), DeviceID: "cam_1", Transcription: fs("hello there")})
	m2 := newModel(Options{Store: store2, Now: func() time.Time { return fixtureNow }})
	m2.width, m2.height = 80, 24
	if v := m2.View(); strings.Contains(v, "STT FALLBACK") {
		t.Errorf("header badge persists after a successful detection in:\n%s", v)
	}

	// Absent with no detection at all: a bare stt_fallback event lights
	// nothing — the gate keys on speech_detected.
	store3 := events.NewStore(16, 8, fixtureNow.Add(-time.Minute))
	store3.AddEvent(events.Event{EventType: "stt_fallback", Timestamp: fixtureNow.Add(-30 * time.Second), DeviceID: "cam_1", Transcription: fs(stt.FallbackTranscript)})
	m3 := newModel(Options{Store: store3, Now: func() time.Time { return fixtureNow }})
	m3.width, m3.height = 80, 24
	if v := m3.View(); strings.Contains(v, "STT FALLBACK") {
		t.Errorf("header badge lit without any speech_detected in:\n%s", v)
	}
}

// --- playback_started latency (DETAIL field rows + EVENTS row suffix) ----

func TestView_DetailPlaybackStartedLatency(t *testing.T) {
	forceProfile(t, termenv.Ascii)
	store := events.NewStore(16, 8, fixtureNow.Add(-time.Minute))
	store.AddEvent(events.Event{
		EventType: "playback_started",
		Timestamp: fixtureNow.Add(-30 * time.Second),
		DeviceID:  "udp_primary",
		Metadata: map[string]any{
			"device_label":   "microphone",
			"item_id":        "tts-1-0",
			"first_audio_ms": 1234,
			"queue_ms":       56,
		},
	})
	m := newModel(Options{Store: store, Now: func() time.Time { return fixtureNow }})
	m.width, m.height = 80, 24
	v := m.View()
	d := detailSection(v)
	if len(d) == 0 {
		t.Fatalf("DETAIL section missing in:\n%s", v)
	}
	joined := strings.ReplaceAll(strings.Join(d, ""), "│", "")
	sq := squash(joined)
	for _, want := range []string{"first_audio_ms:1234", "queue_ms:56", "item_id:tts-1-0", "devicelabel:microphone"} {
		if !strings.Contains(sq, want) {
			t.Errorf("DETAIL missing %q in:\n%s", want, joined)
		}
	}
	// The EVENTS row carries the compact one-decimal-seconds suffix.
	if !strings.Contains(v, "1.2s") {
		t.Errorf("EVENTS row lacks the 1.2s latency suffix in:\n%s", v)
	}
}

func TestDetailLines_LatencyOnlyWhenPresent(t *testing.T) {
	forceProfile(t, termenv.Ascii)
	// A non-playback_started event: no latency rows.
	e := &events.Event{EventType: "speech_detected", Timestamp: fixtureNow, DeviceID: "udp_primary"}
	joined := strings.Join(detailLines(e, 75, nil), "\n")
	for _, unwanted := range []string{"first_audio_ms", "queue_ms", "item_id"} {
		if strings.Contains(joined, unwanted) {
			t.Errorf("detail renders %q for an event without it:\n%s", unwanted, joined)
		}
	}
	// playback_started without metadata: no empty latency rows.
	e.EventType = "playback_started"
	joined = strings.Join(detailLines(e, 75, nil), "\n")
	for _, unwanted := range []string{"first_audio_ms", "queue_ms", "item_id"} {
		if strings.Contains(joined, unwanted) {
			t.Errorf("detail renders %q for a metadata-less playback_started:\n%s", unwanted, joined)
		}
	}
	// float64 metadata (JSON-decoded) renders the same integers.
	e.Metadata = map[string]any{"first_audio_ms": float64(1234), "queue_ms": float64(56)}
	joined = strings.Join(detailLines(e, 75, nil), "\n")
	if !strings.Contains(joined, "first_audio_ms: 1234") || !strings.Contains(joined, "queue_ms: 56") {
		t.Errorf("detail missing float64 latency fields in:\n%s", joined)
	}
}

func TestEventRowText_PlaybackLatencySuffix(t *testing.T) {
	forceProfile(t, termenv.Ascii)
	e := events.Event{
		EventType: "playback_started",
		Timestamp: fixtureNow,
		DeviceID:  "udp_primary",
		Metadata:  map[string]any{"first_audio_ms": 1234, "queue_ms": 56},
	}
	want := fixtureNow.Format("15:04:05") + " playback_started udp_primary 1.2s"
	if got := eventRowText(e); got != want {
		t.Errorf("eventRowText = %q, want %q", got, want)
	}
	// Without first_audio_ms the row stays bare (queue_ms alone adds nothing).
	delete(e.Metadata, "first_audio_ms")
	want = fixtureNow.Format("15:04:05") + " playback_started udp_primary"
	if got := eventRowText(e); got != want {
		t.Errorf("eventRowText without first_audio_ms = %q, want %q", got, want)
	}
}
