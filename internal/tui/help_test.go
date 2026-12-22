package tui

// Hermetic tests for the '?' HELP overlay: off by default, every binding
// listed when toggled on, toggling restores the normal view byte-identically,
// the overlay never disturbs event-window/selection state, and no line
// overflows the frame (122x46 and degenerate sizes).

import (
	"strings"
	"testing"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/x/ansi"
)

var keyHelp = tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("?")}

// everyBinding pins the full binding list the overlay must carry (key
// fragment → one-line description fragment), including '?' itself.
var everyBinding = []struct{ key, desc string }{
	{"?", "show/hide this help"},
	{"q / ctrl+c", "quit"},
	{"↑/↓ or k/j", "move the selection"},
	{"PgUp/PgDn", "page through events"},
	{"home", "jump to the oldest event"},
	{"end or f", "follow the newest event"},
	{"c", "clear the LLM history"},
	{"m", "cycle the send-mode"},
	{"d", "write session diagnostics"},
}

func TestHelp_OffByDefault(t *testing.T) {
	m := plainModel(t, 80, 24, nil)
	if m.helpOn {
		t.Error("help overlay on by default, want off")
	}
	if strings.Contains(m.View(), "HELP") {
		t.Error("HELP section rendered without the '?' toggle")
	}
}

func TestHelp_ToggleOnRendersEveryBinding(t *testing.T) {
	m := plainModel(t, 80, 24, nil)
	m = press(m, keyHelp)
	if !m.helpOn {
		t.Fatal("'?' did not toggle the overlay on")
	}
	v := m.View()
	if !strings.Contains(v, "HELP") {
		t.Fatalf("HELP section missing from:\n%s", v)
	}
	for _, b := range everyBinding {
		if !strings.Contains(v, b.key) || !strings.Contains(v, b.desc) {
			t.Errorf("binding %q / %q missing from the overlay in:\n%s", b.key, b.desc, v)
		}
	}
}

func TestHelp_ToggleRestoresViewByteIdentically(t *testing.T) {
	m := plainModel(t, 122, 46, nil)
	off := m.View()
	on := press(m, keyHelp).View()
	if on == off {
		t.Error("toggling '?' on did not change the view")
	}
	again := press(press(m, keyHelp), keyHelp).View()
	if again != off {
		t.Errorf("toggling '?' off did not restore the view byte-identically:\n--- off ---\n%s\n--- back on/off ---\n%s", off, again)
	}
}

func TestHelp_DoesNotDisturbSelectionState(t *testing.T) {
	m := plainModel(t, 80, 24, nil)
	m = press(m, keyDown) // pause follow, sel=1
	selBefore, followBefore, countBefore := m.sel, m.follow, m.newCount
	evBefore := append([]string(nil), eventWindowLines(m.snap, m.sel, len(m.snap.events))...)

	toggled := press(m, keyHelp)
	if toggled.sel != selBefore || toggled.follow != followBefore || toggled.newCount != countBefore {
		t.Errorf("overlay toggle disturbed state: sel=%d follow=%v newCount=%d, want %d/%v/%d",
			toggled.sel, toggled.follow, toggled.newCount, selBefore, followBefore, countBefore)
	}
	evAfter := eventWindowLines(toggled.snap, toggled.sel, len(toggled.snap.events))
	if strings.Join(evBefore, "\n") != strings.Join(evAfter, "\n") {
		t.Error("overlay toggle changed the event window rows")
	}

	// Toggling back restores both the state and the exact view.
	back := press(toggled, keyHelp)
	if back.View() != m.View() {
		t.Error("toggling the overlay off twice did not restore the original view")
	}
}

// assertNoOverflow pins the frame contract at the given size: at most h
// lines, every line at most w display columns.
func assertNoOverflow(t *testing.T, m Model, w, h int) {
	t.Helper()
	lines := viewLines(m)
	if len(lines) > h {
		t.Errorf("view renders %d lines, want at most %d", len(lines), h)
	}
	for i, l := range lines {
		if cw := ansi.StringWidth(l); cw > w {
			t.Errorf("line %d is %d columns, want at most %d: %q", i, cw, w, l)
		}
	}
}

func TestHelp_NoOverflowAt122x46(t *testing.T) {
	m := shotModel(t, 1) // the owner's 122x46 fixture
	assertNoOverflow(t, m, 122, 46)
	m = press(m, keyHelp)
	assertNoOverflow(t, m, 122, 46)
	if !strings.Contains(m.View(), "HELP") {
		t.Error("HELP section missing at 122x46")
	}
}

func TestHelp_NoOverflowDegenerateSizes(t *testing.T) {
	for _, size := range [][2]int{{1, 1}, {3, 2}, {20, 6}, {60, 20}} {
		m := plainModel(t, size[0], size[1], nil)
		m = press(m, keyHelp)
		assertNoOverflow(t, m, size[0], size[1])
	}
}

func TestHelp_OtherKeysKeepSemanticsWhileShown(t *testing.T) {
	m := plainModel(t, 80, 24, nil)
	m = press(m, keyHelp)
	// Navigation still works with the overlay up.
	m = press(m, keyDown)
	if m.sel != 1 || m.follow {
		t.Errorf("down while help shown: sel=%d follow=%v, want sel=1 follow=false", m.sel, m.follow)
	}
	// And quit still quits with the overlay up.
	if _, cmd := m.Update(runeKey("q")); cmd == nil {
		t.Error("'q' while help shown: want a quit cmd, got nil")
	}
	// '?' itself never produces a cmd.
	if _, cmd := m.Update(keyHelp); cmd != nil {
		t.Error("'?' must not produce a cmd")
	}
}
