package tui

// 'd'-key session-diagnostics tests: the seam runs off the event loop
// (writeDiagCmd → diagDoneMsg), the toast survives diagTTL and clears only
// on a message match, and a nil seam makes the key a no-op.

import (
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"

	"audioserver/internal/events"
	tea "github.com/charmbracelet/bubbletea"
	"github.com/muesli/termenv"
)

const testDiagDir = "/repo/diagnostics/20261216-142233Z-session"

func TestUpdate_DKeyWritesAndToasts(t *testing.T) {
	forceProfile(t, termenv.Ascii)
	calls := 0
	m := newModel(Options{
		Store: fixtureStore(t),
		WriteDiagnostics: func() (string, error) {
			calls++
			return testDiagDir, nil
		},
	})
	m.width, m.height = 80, 24

	// 'd' arms the off-loop write and sets the pending guard.
	next, cmd := m.Update(runeKey("d"))
	if cmd == nil {
		t.Fatal("'d' produced no cmd (off-loop write not armed)")
	}
	m = next.(Model)
	if !m.diagPending {
		t.Error("diagPending not set after 'd'")
	}
	if calls != 0 {
		t.Errorf("seam ran %d times before the cmd executed, want 0", calls)
	}

	// A second 'd' while pending is a no-op (no second cmd, no second call).
	next2, cmd2 := m.Update(runeKey("d"))
	if cmd2 != nil {
		t.Error("re-entrant 'd' armed a second write")
	}
	m = next2.(Model)

	// Run the cmd (as the event loop would) and feed the outcome back.
	msg := cmd()
	done, ok := msg.(diagDoneMsg)
	if !ok || done.dir != testDiagDir || done.err != nil {
		t.Fatalf("cmd result = %#v, want diagDoneMsg{%q, nil}", msg, testDiagDir)
	}
	m = press(m, done)
	if m.diagPending {
		t.Error("diagPending still set after the write completed")
	}
	if want := "diagnostics: " + testDiagDir; m.diagMsg != want {
		t.Errorf("diagMsg = %q, want %q", m.diagMsg, want)
	}
	v := m.View()
	if !strings.Contains(v, "DIAGNOSTICS") || !strings.Contains(v, testDiagDir) {
		t.Errorf("DIAGNOSTICS panel missing from:\n%s", v)
	}
	if calls != 1 {
		t.Errorf("seam calls = %d, want 1", calls)
	}

	// The clear tick only clears a message it carried: a stale tick can't
	// wipe a newer toast.
	stale := press(m, diagClearMsg{msg: "diagnostics: /other"})
	if stale.diagMsg == "" {
		t.Error("stale diagClearMsg wiped the toast")
	}
	cleared := press(m, diagClearMsg{msg: m.diagMsg})
	if cleared.diagMsg != "" {
		t.Errorf("matching diagClearMsg left %q", cleared.diagMsg)
	}
	if strings.Contains(cleared.View(), "DIAGNOSTICS") {
		t.Error("DIAGNOSTICS panel rendered after the clear")
	}
}

func TestUpdate_DKeyFailureToasts(t *testing.T) {
	forceProfile(t, termenv.Ascii)
	m := newModel(Options{
		Store: fixtureStore(t),
		WriteDiagnostics: func() (string, error) {
			return "", errors.New("create bundle dir: permission denied")
		},
	})
	m.width, m.height = 80, 24
	_, cmd := m.Update(runeKey("d"))
	m = press(m, cmd().(diagDoneMsg))
	if want := "diagnostics failed: create bundle dir: permission denied"; m.diagMsg != want {
		t.Errorf("diagMsg = %q, want %q", m.diagMsg, want)
	}
	if v := m.View(); !strings.Contains(v, "diagnostics failed") {
		t.Errorf("failure toast missing from:\n%s", v)
	}
}

func TestUpdate_DKeyNilSeamNoOp(t *testing.T) {
	m := newModel(Options{Store: fixtureStore(t)})
	next, cmd := m.Update(runeKey("d"))
	if cmd != nil {
		t.Errorf("nil seam produced cmd %v, want nil", cmd)
	}
	m2 := next.(Model)
	if m2.diagPending || m2.diagMsg != "" {
		t.Errorf("nil-seam 'd' changed state: pending=%v msg=%q", m2.diagPending, m2.diagMsg)
	}
}

// TestView_DiagnosticsToastSurvivesFullEventList pins finding 12: the
// toast was the LAST take() in View, so once EVENTS/DETAIL/LLM had eaten
// the budget a completed write showed NEITHER the DIAGNOSTICS heading NOR
// the bundle path at any terminal size. The panel budget now reserves the
// toast rows before EVENTS is sized. Reviewer's scenario: ~20 events in
// the store at 80x24 and 100x30.
func TestView_DiagnosticsToastSurvivesFullEventList(t *testing.T) {
	for _, size := range [][2]int{{80, 24}, {100, 30}} {
		t.Run(fmt.Sprintf("%dx%d", size[0], size[1]), func(t *testing.T) {
			// fixtureStore holds 3 events (2 devices, scoreboard); the
			// plainModel Options wire every other panel — the worst case
			// for the row budget.
			store := fixtureStore(t)
			for i := range 17 {
				store.AddEvent(events.Event{
					EventType:     "speech_detected",
					Timestamp:     fixtureNow.Add(time.Duration(i) * time.Second),
					DeviceID:      "udp_primary",
					Transcription: fs("turn the lights off in the kitchen"),
				})
			}
			m := plainModel(t, size[0], size[1], func(o *Options) { o.Store = store })
			m = press(m, diagDoneMsg{dir: testDiagDir})
			v := m.View()
			if !strings.Contains(v, "DIAGNOSTICS") {
				t.Errorf("DIAGNOSTICS heading missing at %dx%d:\n%s", size[0], size[1], v)
			}
			if !strings.Contains(v, testDiagDir) {
				t.Errorf("bundle path %q missing at %dx%d:\n%s", testDiagDir, size[0], size[1], v)
			}
		})
	}
}

func TestView_DiagnosticsPanelHiddenWhenEmpty(t *testing.T) {
	v := plainModel(t, 80, 24, nil).View()
	if strings.Contains(v, "DIAGNOSTICS") {
		t.Errorf("DIAGNOSTICS panel rendered with no toast:\n%s", v)
	}
}

func TestHelp_ListsDiagnosticsBinding(t *testing.T) {
	m := press(plainModel(t, 80, 24, nil), keyHelp)
	if v := m.View(); !strings.Contains(v, "write session diagnostics") {
		t.Errorf("help overlay missing the 'd' binding:\n%s", v)
	}
}

// The tea.Msg contract: diagDoneMsg/diagClearMsg are plain messages the
// Update switch handles (compile-time pin).
var (
	_ tea.Msg = diagDoneMsg{}
	_ tea.Msg = diagClearMsg{}
)
