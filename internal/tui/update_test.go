package tui

import (
	"strings"
	"testing"
	"time"

	"audioserver/internal/events"
	"audioserver/internal/llmrelay"
	"audioserver/internal/stt"
	tea "github.com/charmbracelet/bubbletea"
)

// fixtureNow is the pinned clock so uptime rendering is deterministic.
var fixtureNow = time.Date(2026, 12, 12, 10, 0, 0, 0, time.UTC)

func fs(s string) *string { return &s }

// fixtureStore builds a small but complete store snapshot source: two
// devices (one with a level, one without), a few events including one with
// an error and one with a long transcript, and a scoreboard.
func fixtureStore(t *testing.T) *events.Store {
	t.Helper()
	s := events.NewStore(64, 16, fixtureNow.Add(-90*time.Minute))
	now := fixtureNow
	s.UpdateDeviceStatus(events.DeviceStatus{
		DeviceID:           "udp_primary",
		SourceKind:         "udp",
		LastSeen:           now,
		AudioLevelDBFS:     fp(-31.5),
		IngressOK:          true,
		BufferDepthPackets: 3,
	})
	s.UpdateDeviceStatus(events.DeviceStatus{
		DeviceID:   "microphone",
		SourceKind: "microphone",
		LastSeen:   now,
		IngressOK:  false,
	})
	s.AddEvent(events.Event{
		EventType:      "wakeword_detected",
		Timestamp:      now.Add(-30 * time.Second),
		DeviceID:       "udp_primary",
		WakewordPhrase: fs("hey jarvis"),
	})
	s.AddEvent(events.Event{
		EventType:     "speech_detected",
		Timestamp:     now.Add(-20 * time.Second),
		DeviceID:      "udp_primary",
		Transcription: fs("this transcript is deliberately longer than any sane line width"),
	})
	s.AddEvent(events.Event{
		EventType: "detection_error",
		Timestamp: now.Add(-10 * time.Second),
		Error:     fs("upstream exploded"),
	})
	s.UpdateWakewordScore("hey jarvis", 0.82)
	s.UpdateWakewordScore("computer", 0.31)
	return s
}

func TestUpdate_TickRefreshesSnapshotAndReArms(t *testing.T) {
	store := fixtureStore(t)
	m := newModel(Options{Store: store, TickInterval: time.Millisecond})
	before := len(m.snap.events)

	// A bus event lands after construction; only a refresh can see it.
	store.AddEvent(events.Event{EventType: "speech_detected", Timestamp: time.Now()})

	next, cmd := m.Update(tickMsg(time.Now()))
	m2, ok := next.(Model)
	if !ok {
		t.Fatalf("Update(tickMsg) returned %T, want Model", next)
	}
	if len(m2.snap.events) != before+1 {
		t.Errorf("tick refresh: events = %d, want %d", len(m2.snap.events), before+1)
	}
	if cmd == nil {
		t.Error("tick refresh must re-arm the next tick, got nil cmd")
	}
}

func TestUpdate_WakeupRefreshesSnapshot(t *testing.T) {
	store := fixtureStore(t)
	m := newModel(Options{Store: store, TickInterval: time.Millisecond})
	store.AddEvent(events.Event{EventType: "speech_detected", Timestamp: time.Now()})

	next, cmd := m.Update(wakeupMsg{})
	m2 := next.(Model)
	if len(m2.snap.events) != len(m.snap.events)+1 {
		t.Errorf("wakeup refresh: events = %d, want %d", len(m2.snap.events), len(m.snap.events)+1)
	}
	if cmd != nil {
		t.Errorf("wakeup must not re-arm the tick, got %v", cmd)
	}
}

func TestUpdate_PartialSeamCapturedOnRefresh(t *testing.T) {
	var partial string
	var active bool
	store := fixtureStore(t)
	m := newModel(Options{
		Store:        store,
		TickInterval: time.Millisecond,
		Partial:      func() (string, bool) { return partial, active },
	})
	if m.snap.partialOn {
		t.Error("partial seam captured active before any text was set")
	}
	if strings.Contains(m.View(), "streaming") {
		t.Error("inactive partial seam rendered the STREAM section")
	}

	// A partial lands after construction; only a refresh can see it.
	partial, active = "kuulenko", true
	next, _ := m.Update(tickMsg(time.Now()))
	m2, ok := next.(Model)
	if !ok {
		t.Fatalf("Update(tickMsg) returned %T, want Model", next)
	}
	if m2.snap.partial != "kuulenko" || !m2.snap.partialOn {
		t.Errorf("tick refresh did not capture the partial: %q/%v", m2.snap.partial, m2.snap.partialOn)
	}
	if v := m2.View(); !strings.Contains(v, "streaming ▸ kuulenko") {
		t.Errorf("stream line missing after tick:\n%s", v)
	}

	// The terminal clear (stream finished) also lands via refresh.
	partial, active = "", false
	next, _ = m2.Update(tickMsg(time.Now()))
	m3, ok := next.(Model)
	if !ok {
		t.Fatalf("Update(tickMsg) returned %T, want Model", next)
	}
	if m3.snap.partialOn {
		t.Error("cleared partial still reported active after refresh")
	}
	if v := m3.View(); strings.Contains(v, "streaming") {
		t.Errorf("cleared partial still rendered the STREAM section:\n%s", v)
	}
}

func TestUpdate_QuitKeys(t *testing.T) {
	store := fixtureStore(t)
	m := newModel(Options{Store: store})
	for _, key := range []tea.KeyMsg{
		{Type: tea.KeyRunes, Runes: []rune("q")},
		{Type: tea.KeyCtrlC},
	} {
		_, cmd := m.Update(key)
		if cmd == nil {
			t.Fatalf("key %q: want a quit cmd, got nil", key.String())
		}
		if _, isQuit := cmd().(tea.QuitMsg); !isQuit {
			t.Fatalf("key %q: cmd() = %T, want tea.QuitMsg", key.String(), cmd())
		}
	}
	// An unrelated key changes nothing.
	_, cmd := m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("x")})
	if cmd != nil {
		t.Errorf("unrelated key produced cmd %v, want nil", cmd)
	}
}

func TestUpdate_WindowSize(t *testing.T) {
	store := fixtureStore(t)
	m := newModel(Options{Store: store})
	next, _ := m.Update(tea.WindowSizeMsg{Width: 60, Height: 20})
	m2 := next.(Model)
	if m2.width != 60 || m2.height != 20 {
		t.Errorf("WindowSizeMsg not recorded: %dx%d", m2.width, m2.height)
	}
}

func TestRefresh_CapturesSeams(t *testing.T) {
	store := fixtureStore(t)
	autoStatus := llmrelay.AutoSendStatus{SentCount: 2, LastModel: "llama3", LastReply: "hi"}
	m := newModel(Options{
		Store:     store,
		STTStatus: func() stt.ServiceStatus { return stt.ServiceStatus{Available: true, Mode: stt.ModeFallback} },
		AutoSend:  func() llmrelay.AutoSendStatus { return autoStatus },
	})
	if !m.snap.sttKnown || !m.snap.stt.Available || m.snap.stt.Mode != stt.ModeFallback {
		t.Errorf("STT seam not captured: %+v", m.snap)
	}
	if !m.snap.autoKnown || m.snap.auto.SentCount != 2 || m.snap.auto.LastReply != "hi" {
		t.Errorf("AutoSend seam not captured: %+v", m.snap)
	}
	if len(m.snap.devices) != 2 || len(m.snap.events) != 3 {
		t.Errorf("store not captured: devices=%d events=%d", len(m.snap.devices), len(m.snap.events))
	}
	if len(m.snap.scoreboard) != 2 {
		t.Errorf("scoreboard not captured: %v", m.snap.scoreboard)
	}
}

func TestRefresh_NilSeamsMeanUnknown(t *testing.T) {
	m := newModel(Options{Store: events.NewStore(8, 8, time.Now())})
	if m.snap.sttKnown || m.snap.autoKnown {
		t.Error("nil seams must leave stt/auto unknown")
	}
}

// --- selection / follow-mode tests -------------------------------------

var (
	keyUp   = tea.KeyMsg{Type: tea.KeyUp}
	keyDown = tea.KeyMsg{Type: tea.KeyDown}
	keyHome = tea.KeyMsg{Type: tea.KeyHome}
	keyEnd  = tea.KeyMsg{Type: tea.KeyEnd}
	keyPgUp = tea.KeyMsg{Type: tea.KeyPgUp}
	keyPgDn = tea.KeyMsg{Type: tea.KeyPgDown}
)

func runeKey(s string) tea.KeyMsg {
	return tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune(s)}
}

// press applies msg and returns the updated Model.
func press(m Model, msg tea.Msg) Model {
	next, _ := m.Update(msg)
	return next.(Model)
}

func TestUpdate_SelectionMovement(t *testing.T) {
	store := fixtureStore(t) // 3 events, newest first
	m := newModel(Options{Store: store, TickInterval: time.Millisecond})
	if !m.follow || m.sel != 0 {
		t.Fatalf("initial state: follow=%v sel=%d, want follow=true sel=0", m.follow, m.sel)
	}

	// Down / j move toward older events and pause follow.
	m = press(m, keyDown)
	if m.sel != 1 || m.follow {
		t.Errorf("down: sel=%d follow=%v, want sel=1 follow=false", m.sel, m.follow)
	}
	m = press(m, runeKey("j"))
	if m.sel != 2 {
		t.Errorf("j: sel=%d, want 2", m.sel)
	}
	// Clamped at the oldest event.
	m = press(m, keyDown)
	if m.sel != 2 {
		t.Errorf("down at oldest: sel=%d, want 2", m.sel)
	}
	// Up / k move toward newer.
	m = press(m, keyUp)
	if m.sel != 1 || m.follow {
		t.Errorf("up: sel=%d follow=%v, want sel=1 follow=false", m.sel, m.follow)
	}
	m = press(m, runeKey("k"))
	if m.sel != 0 {
		t.Errorf("k: sel=%d, want 0", m.sel)
	}
	// Clamped at the newest; follow stays off (only End/f re-enable it).
	m = press(m, keyUp)
	if m.sel != 0 || m.follow {
		t.Errorf("up at newest: sel=%d follow=%v, want 0/false", m.sel, m.follow)
	}
	// An empty store ignores movement entirely.
	empty := newModel(Options{Store: events.NewStore(8, 8, fixtureNow)})
	empty = press(empty, keyDown)
	empty = press(empty, keyHome)
	if empty.sel != 0 || !empty.follow {
		t.Errorf("empty store movement: sel=%d follow=%v, want 0/true", empty.sel, empty.follow)
	}
}

func TestUpdate_HomeEndJump(t *testing.T) {
	store := fixtureStore(t)
	m := newModel(Options{Store: store, TickInterval: time.Millisecond})

	// Home jumps to the oldest event and pauses follow.
	m = press(m, keyHome)
	if m.sel != 2 || m.follow {
		t.Errorf("home: sel=%d follow=%v, want sel=2 (oldest) follow=false", m.sel, m.follow)
	}
	// End jumps back to the newest and re-enables follow.
	m = press(m, keyEnd)
	if m.sel != 0 || !m.follow || m.newCount != 0 {
		t.Errorf("end: sel=%d follow=%v newCount=%d, want 0/true/0", m.sel, m.follow, m.newCount)
	}
}

func TestUpdate_FollowOffCountsNewEvents(t *testing.T) {
	store := fixtureStore(t)
	m := newModel(Options{Store: store, TickInterval: time.Millisecond})

	m = press(m, keyDown) // pause follow at the speech_detected event (sel=1)

	// One arrival: the counter counts it and the selection tracks the SAME
	// event (shifted down the newest-first list), not the same index.
	store.AddEvent(events.Event{EventType: "speech_detected", Timestamp: fixtureNow.Add(-9 * time.Second)})
	m = press(m, tickMsg(time.Now()))
	if m.newCount != 1 {
		t.Errorf("newCount = %d, want 1", m.newCount)
	}
	if m.sel != 2 {
		t.Errorf("sel = %d, want 2 (selection follows the same event)", m.sel)
	}

	// Two more arrivals accumulate.
	store.AddEvent(events.Event{EventType: "speech_detected", Timestamp: fixtureNow.Add(-8 * time.Second)})
	store.AddEvent(events.Event{EventType: "speech_detected", Timestamp: fixtureNow.Add(-7 * time.Second)})
	m = press(m, tickMsg(time.Now()))
	if m.newCount != 3 {
		t.Errorf("newCount = %d, want 3", m.newCount)
	}

	// f turns follow back on: selection snaps to the newest, counter resets.
	m = press(m, runeKey("f"))
	if !m.follow || m.sel != 0 || m.newCount != 0 {
		t.Errorf("f: follow=%v sel=%d newCount=%d, want true/0/0", m.follow, m.sel, m.newCount)
	}

	// While following, new events never yank the selection.
	store.AddEvent(events.Event{EventType: "speech_detected", Timestamp: fixtureNow.Add(-6 * time.Second)})
	m = press(m, tickMsg(time.Now()))
	if m.sel != 0 || m.newCount != 0 || !m.follow {
		t.Errorf("follow-on refresh: sel=%d newCount=%d follow=%v, want 0/0/true", m.sel, m.newCount, m.follow)
	}
}

func TestUpdate_PageMoves(t *testing.T) {
	// 12 events, no devices/scores: at 80x24 the EVENTS panel fits all 8
	// snapshot rows, so a page step is 8.
	store := events.NewStore(64, 16, fixtureNow)
	for i := 1; i <= 12; i++ {
		store.AddEvent(ev(i))
	}
	m := newModel(Options{Store: store, TickInterval: time.Millisecond})
	m.width, m.height = 80, 24
	if got := m.pageStep(); got != 8 {
		t.Fatalf("pageStep = %d, want 8 (panel height)", got)
	}

	m = press(m, keyPgDn)
	if m.sel != 8 || m.follow {
		t.Errorf("pgdn: sel=%d follow=%v, want 8/false", m.sel, m.follow)
	}
	// Clamped at the oldest.
	m = press(m, keyPgDn)
	if m.sel != 11 {
		t.Errorf("pgdn at end: sel=%d, want 11", m.sel)
	}
	m = press(m, keyPgUp)
	if m.sel != 3 {
		t.Errorf("pgup: sel=%d, want 3", m.sel)
	}
	// End re-follows from anywhere.
	m = press(m, keyEnd)
	if m.sel != 0 || !m.follow {
		t.Errorf("end: sel=%d follow=%v, want 0/true", m.sel, m.follow)
	}
	// PageUp pauses follow even when the cursor cannot move further.
	m = press(m, keyPgUp)
	if m.follow || m.sel != 0 {
		t.Errorf("pgup at newest: sel=%d follow=%v, want 0/false", m.sel, m.follow)
	}
}

func TestUpdate_FollowOnNeverCounts(t *testing.T) {
	store := fixtureStore(t)
	m := newModel(Options{Store: store, TickInterval: time.Millisecond})
	for i := range 5 {
		store.AddEvent(events.Event{EventType: "speech_detected", Timestamp: fixtureNow.Add(time.Duration(-i) * time.Second)})
		m = press(m, tickMsg(time.Now()))
	}
	if m.newCount != 0 || m.sel != 0 || !m.follow {
		t.Errorf("follow on: newCount=%d sel=%d follow=%v, want 0/0/true", m.newCount, m.sel, m.follow)
	}
}

// ev is a test event stamped at the given minute offset (newest = largest).
func ev(minute int) events.Event {
	return events.Event{
		EventType: "speech_detected",
		Timestamp: fixtureNow.Add(time.Duration(minute) * time.Minute),
	}
}

func TestCountNewEvents(t *testing.T) {
	prev := []events.Event{ev(3), ev(2), ev(1)} // newest first
	cases := []struct {
		name      string
		prev, cur []events.Event
		want      int
	}{
		{"identical", prev, append([]events.Event{}, prev...), 0},
		{"empty prev", nil, []events.Event{ev(1)}, 1},
		{"empty cur", prev, nil, 0},
		{"growth below cap", prev, []events.Event{ev(5), ev(4), ev(3), ev(2), ev(1)}, 2},
		{"at cap, one arrival", prev, []events.Event{ev(4), ev(3), ev(2)}, 1},
		{"at cap, two arrivals", prev, []events.Event{ev(5), ev(4), ev(3)}, 2},
		{"burst beyond capacity counts capacity", prev, []events.Event{ev(8), ev(7), ev(6)}, 3},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if got := countNewEvents(c.prev, c.cur); got != c.want {
				t.Errorf("countNewEvents = %d, want %d", got, c.want)
			}
		})
	}
}

func TestRefresh_FollowOffAtStoreCap(t *testing.T) {
	// A store capped at 3 events: a burst of 5 arrivals between refreshes
	// fully replaces the snapshot; the documented semantics count the
	// observable replacement (3), not the invisible surplus.
	store := events.NewStore(3, 3, fixtureNow)
	for i := 1; i <= 3; i++ {
		store.AddEvent(ev(i))
	}
	m := newModel(Options{Store: store, TickInterval: time.Millisecond})
	m = press(m, keyDown) // pause follow
	for i := 4; i <= 8; i++ {
		store.AddEvent(ev(i))
	}
	m = press(m, tickMsg(time.Now()))
	if m.newCount != 3 {
		t.Errorf("newCount at cap = %d, want 3", m.newCount)
	}
	if m.sel > 2 {
		t.Errorf("sel = %d, want clamped to <= 2", m.sel)
	}
}

func TestDefaultTickInterval(t *testing.T) {
	m := newModel(Options{Store: events.NewStore(8, 8, time.Now())})
	if m.opts.tickInterval != 500*time.Millisecond {
		t.Errorf("default tick = %v, want 500ms", m.opts.tickInterval)
	}
}
