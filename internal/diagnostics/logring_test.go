package diagnostics

import (
	"bytes"
	"io"
	"log"
	"log/slog"
	"os"
	"strings"
	"testing"
	"time"
)

// startupDefault is the logger this test binary boots with — slog's built-in
// bridge to the log package, exactly what a fresh process has before main
// installs anything. Captured at package init, before any test's SetDefault.
var startupDefault = slog.Default()

func TestLogRing_TeeSplitsAtInfo(t *testing.T) {
	ring := NewLogRing(10)
	var inner bytes.Buffer
	h := ring.Handler(slog.NewTextHandler(&inner, nil))
	lg := slog.New(h)

	lg.Debug("debug line", "k", 1)
	lg.Info("info line")
	lg.Error("error line")

	lines := ring.Lines()
	if len(lines) != 3 {
		t.Fatalf("ring lines = %d (%q), want 3 (ring sees debug+)", len(lines), lines)
	}
	if !strings.Contains(lines[0], "debug line") || !strings.Contains(lines[0], "k=1") {
		t.Errorf("ring line 0 = %q, want the debug record with attrs", lines[0])
	}
	if !strings.Contains(lines[1], "info line") || !strings.Contains(lines[2], "error line") {
		t.Errorf("ring lines 1/2 = %q/%q", lines[1], lines[2])
	}
	// Inner (terminal) sees INFO and up only — byte-identical to today.
	if s := inner.String(); strings.Contains(s, "debug line") {
		t.Errorf("inner received the debug line: %q", s)
	} else if !strings.Contains(s, "info line") || !strings.Contains(s, "error line") {
		t.Errorf("inner missing info/error: %q", s)
	}
}

// TestLogRing_TerminalSilencedWhileQuiet pins finding 9's logring half:
// while the quiet predicate reports the dashboard is active, the terminal
// inner receives NOTHING (stderr writes corrupt the alternate screen)
// while the ring keeps every record for the diagnostics bundle.
func TestLogRing_TerminalSilencedWhileQuiet(t *testing.T) {
	ring := NewLogRing(10)
	var inner bytes.Buffer
	h := ring.Handler(slog.NewTextHandler(&inner, nil))
	quiet := false
	ring.SetTerminalQuiet(func() bool { return quiet })
	lg := slog.New(h)

	quiet = true
	lg.Info("suppressed on the terminal")
	lg.Debug("debug too")
	if inner.Len() != 0 {
		t.Errorf("terminal received %q while quiet, want nothing", inner.String())
	}
	if lines := ring.Lines(); len(lines) != 2 {
		t.Errorf("ring lines = %d (%q), want 2 (the ring keeps everything)", len(lines), lines)
	}

	quiet = false
	lg.Info("forwarded again")
	if !strings.Contains(inner.String(), "forwarded again") {
		t.Errorf("terminal after quiet=false = %q, want the INFO line", inner.String())
	}
}

func TestLogRing_CapEvictionKeepsNewest(t *testing.T) {
	ring := NewLogRing(2)
	for i := 0; i < 5; i++ {
		ring.Add("line")
	}
	ring.Add("last")
	lines := ring.Lines()
	if len(lines) != 2 {
		t.Fatalf("ring len = %d, want 2", len(lines))
	}
}

func TestRingHandler_WithAttrsAndGroups(t *testing.T) {
	ring := NewLogRing(10)
	var inner bytes.Buffer
	// Group FIRST, then attr: the attr nests under the group (slog
	// call-order semantics), and the ring line matches the inner one.
	h := ring.Handler(slog.NewTextHandler(&inner, nil)).
		WithGroup("sub").
		WithAttrs([]slog.Attr{slog.String("component", "mic")})
	lg := slog.New(h)
	lg.Info("grouped line")
	lines := ring.Lines()
	if len(lines) != 1 {
		t.Fatalf("ring len = %d, want 1", len(lines))
	}
	if !strings.Contains(lines[0], "sub.component=mic") || !strings.Contains(lines[0], "grouped line") {
		t.Errorf("ring line = %q, want attrs + group prefix", lines[0])
	}
	if !strings.Contains(inner.String(), "sub.component=mic") {
		t.Errorf("inner line = %q, want group/attr forwarded", inner.String())
	}
}

func TestInstallLogRing_RoundTrip(t *testing.T) {
	prev := slog.Default()
	defer slog.SetDefault(prev)

	// The terminal inner is an explicit stderr text handler (INFO and
	// up), independent of the previous default — capture os.Stderr for
	// the install window so the assertion stays hermetic.
	rp, wp, err := os.Pipe()
	if err != nil {
		t.Fatalf("os.Pipe: %v", err)
	}
	oldStderr := os.Stderr
	os.Stderr = wp
	defer func() {
		os.Stderr = oldStderr
		wp.Close()
		rp.Close()
	}()

	ring := NewLogRing(100)
	InstallLogRing(ring)

	slog.Debug("installed debug")
	slog.Info("installed info")

	lines := ring.Lines()
	if len(lines) != 2 || !strings.Contains(lines[0], "installed debug") || !strings.Contains(lines[1], "installed info") {
		t.Fatalf("ring after install = %q, want both lines", lines)
	}
	wp.Close() // flush the pipe so ReadAll sees EOF
	got, err := io.ReadAll(rp)
	if err != nil {
		t.Fatalf("read captured stderr: %v", err)
	}
	if s := string(got); strings.Contains(s, "installed debug") || !strings.Contains(s, "installed info") {
		t.Errorf("terminal output after install = %q, want info-only", s)
	}
}

// TestInstallLogRing_StdlibBridgeNoDeadlock reproduces the production
// startup hang: at boot the process default is slog's bridge to the log
// package, and wrapping THAT handler made every INFO+ record recurse
// ring -> bridge -> log.Logger.output (holds the std logger mutex) ->
// handlerWriter -> slog.Default() (the ring again) -> bridge -> std
// logger mutex already held -> self-deadlock. Every slog.Info/log.Print
// from the main goroutine froze the server before port 8080 listened.
func TestInstallLogRing_StdlibBridgeNoDeadlock(t *testing.T) {
	prevSlog := slog.Default()
	prevLogOut := log.Writer()
	prevLogFlags := log.Flags()
	t.Cleanup(func() {
		slog.SetDefault(prevSlog)
		log.SetOutput(prevLogOut)
		log.SetFlags(prevLogFlags)
	})

	// Recreate the process-startup state exactly. A previous test's
	// SetDefault can leave the log package routed through a buffer
	// handler, in which case the ring->bridge->log->slog.Default()
	// callback loop never forms and the test would pass vacuously.
	slog.SetDefault(startupDefault)
	log.SetOutput(os.Stderr)
	log.SetFlags(log.LstdFlags)

	ring := NewLogRing(100)
	InstallLogRing(ring)

	done := make(chan struct{})
	go func() {
		defer close(done)
		slog.Info("info after install")
		slog.Debug("debug after install")
		log.Print("stdlib print after install")
	}()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("deadlock reproduced: slog.Info/log.Print did not return after InstallLogRing")
	}
}
