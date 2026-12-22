package tui

// Tests for Task 9: the 'm' send-mode cycle and the LLM panel "send:
// <mode>" line. The cycle helper (NextMode) is a pure function pinned by a
// table; the 'm' key mirrors the 'c' clear key exactly (works while paused
// or following, never disturbs the selection, nil seam is a no-op); the
// view renders the mode line only when the SendMode seam is set.

import (
	"strings"
	"testing"
	"time"

	"audioserver/internal/llmrelay"
	"github.com/muesli/termenv"
)

// --- NextMode (pure cycle helper) ---------------------------------------

func TestNextMode(t *testing.T) {
	for _, tc := range []struct{ from, want llmrelay.SendMode }{
		{llmrelay.ModeBatch, llmrelay.ModeSteer},
		{llmrelay.ModeSteer, llmrelay.ModeCumulative},
		{llmrelay.ModeCumulative, llmrelay.ModeBatch},
	} {
		if got := NextMode(tc.from); got != tc.want {
			t.Errorf("NextMode(%q) = %q, want %q", tc.from, got, tc.want)
		}
	}
	// Three steps from any mode return to it (the cycle is closed).
	for _, start := range []llmrelay.SendMode{llmrelay.ModeBatch, llmrelay.ModeSteer, llmrelay.ModeCumulative} {
		m := start
		for range 3 {
			m = NextMode(m)
		}
		if m != start {
			t.Errorf("three NextMode steps from %q = %q, want %q", start, m, start)
		}
	}
}

// --- 'm' key ------------------------------------------------------------

func TestUpdate_MKeyInvokesSeam(t *testing.T) {
	forceProfile(t, termenv.Ascii)
	store := fixtureStore(t)
	cycled := 0
	m := newModel(Options{
		Store:         store,
		TickInterval:  time.Millisecond,
		CycleSendMode: func() { cycled++ },
	})
	// Works while paused on an older event: selection untouched.
	m = press(m, keyDown)
	sel, follow := m.sel, m.follow
	m = press(m, runeKey("m"))
	if cycled != 1 {
		t.Errorf("m key did not invoke CycleSendMode (cycled=%d, want 1)", cycled)
	}
	if m.sel != sel || m.follow != follow {
		t.Errorf("m key disturbed selection: sel=%d follow=%v, want %d/%v", m.sel, m.follow, sel, follow)
	}
	// Works while following too.
	m = press(m, keyEnd)
	m = press(m, runeKey("m"))
	if cycled != 2 {
		t.Errorf("m key while following did not invoke CycleSendMode (cycled=%d, want 2)", cycled)
	}
	if !m.follow || m.sel != 0 {
		t.Errorf("m key disturbed follow state: follow=%v sel=%d", m.follow, m.sel)
	}
}

func TestUpdate_MKeyNilSeamNoOp(t *testing.T) {
	forceProfile(t, termenv.Ascii)
	m := newModel(Options{Store: fixtureStore(t)})
	sel, follow := m.sel, m.follow
	next, cmd := m.Update(runeKey("m"))
	if cmd != nil {
		t.Errorf("nil CycleSendMode seam produced cmd %v, want nil", cmd)
	}
	m2 := next.(Model)
	if m2.sel != sel || m2.follow != follow {
		t.Errorf("nil-seam m key disturbed selection: sel=%d follow=%v", m2.sel, m2.follow)
	}
}

// --- LLM panel send-mode line ------------------------------------------

func TestView_SendModeLine(t *testing.T) {
	forceProfile(t, termenv.Ascii)
	// Seam set: renders "send: steer". plainModel wires an AutoSend seam,
	// so the panel shows the model/reply line, history, and the send line.
	v := plainModel(t, 80, 24, func(o *Options) {
		o.SendMode = func() string { return "steer" }
	}).View()
	if !strings.Contains(v, "send: steer") {
		t.Errorf("LLM panel missing send: steer in:\n%s", v)
	}
	// Seam nil: no send line (streaming off renders as today).
	v = plainModel(t, 80, 24, func(o *Options) { o.SendMode = nil }).View()
	if strings.Contains(v, "send:") {
		t.Errorf("LLM panel renders a send line with the seam nil in:\n%s", v)
	}
	// Every mode renders verbatim.
	for _, mode := range []string{"batch", "steer", "cumulative"} {
		v := plainModel(t, 80, 24, func(o *Options) {
			o.SendMode = func() string { return mode }
		}).View()
		if !strings.Contains(v, "send: "+mode) {
			t.Errorf("LLM panel missing send: %s in:\n%s", mode, v)
		}
	}
}
