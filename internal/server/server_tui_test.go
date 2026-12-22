package server

import (
	"bytes"
	"errors"
	"log/slog"
	"os"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"golang.org/x/term"
)

// forceTTY pins the dashboard TTY seam for the duration of a test.
func forceTTY(t *testing.T, tty bool) {
	t.Helper()
	prev := dashboardTTY
	dashboardTTY = func() bool { return tty }
	t.Cleanup(func() { dashboardTTY = prev })
}

// fakeDash is the test double for the dashboard seam: Run blocks until
// Exit/Kill, recording both. runErr (set before Start) makes Run return an
// error — the crash path.
type fakeDash struct {
	runStarted chan struct{}
	exitCh     chan struct{}
	once       sync.Once
	mu         sync.Mutex
	killed     bool
	runErr     error
}

func newFakeDash() *fakeDash {
	return &fakeDash{runStarted: make(chan struct{}), exitCh: make(chan struct{})}
}

func (f *fakeDash) Run() error {
	close(f.runStarted)
	<-f.exitCh
	return f.runErr
}

func (f *fakeDash) Exit() { f.once.Do(func() { close(f.exitCh) }) }

func (f *fakeDash) Kill() {
	f.mu.Lock()
	f.killed = true
	f.mu.Unlock()
	f.Exit()
}

func (f *fakeDash) wasKilled() bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.killed
}

func waitRunStarted(t *testing.T, d *fakeDash) {
	t.Helper()
	select {
	case <-d.runStarted:
	case <-time.After(3 * time.Second):
		t.Fatal("dashboard Run was never called")
	}
}

// TestStart_TTYMode_RunsDashboardNotMonitor: monitorEnabled AND a TTY →
// the dashboard factory runs and the line monitor does NOT start.
func TestStart_TTYMode_RunsDashboardNotMonitor(t *testing.T) {
	forceTTY(t, true)
	srv := newServer(t, nil)
	dash := newFakeDash()
	built := 0
	srv.newTUI = func(*Server) (dashboard, error) {
		built++
		return dash, nil
	}
	if err := srv.Start(true); err != nil {
		t.Fatalf("Start: %v", err)
	}
	waitRunStarted(t, dash)
	if built != 1 {
		t.Errorf("dashboard factory called %d times, want 1", built)
	}
	if srv.monStarted {
		t.Error("line monitor must NOT start when the dashboard runs")
	}
	if srv.TUIExited() == nil {
		t.Error("TUIExited() must be non-nil while the dashboard runs")
	}
	srv.Shutdown()
}

// TestStart_NonTTYMode_RunsLineMonitor: no TTY → the line monitor starts
// exactly as before and the dashboard factory is never called.
func TestStart_NonTTYMode_RunsLineMonitor(t *testing.T) {
	forceTTY(t, false)
	srv := newServer(t, nil)
	srv.newTUI = func(*Server) (dashboard, error) {
		t.Error("dashboard factory must not be called in line-monitor mode")
		return nil, nil
	}
	if err := srv.Start(true); err != nil {
		t.Fatalf("Start: %v", err)
	}
	if !srv.monStarted {
		t.Error("line monitor must start when the TTY seam is false")
	}
	if srv.TUIExited() != nil {
		t.Error("TUIExited() must be nil when the dashboard is off")
	}
	srv.Shutdown()
}

// TestStart_MonitorDisabled_NothingStarts: monitorEnabled=false → neither
// the monitor nor the dashboard, regardless of the TTY.
func TestStart_MonitorDisabled_NothingStarts(t *testing.T) {
	forceTTY(t, true)
	srv := newServer(t, nil)
	srv.newTUI = func(*Server) (dashboard, error) {
		t.Error("dashboard factory must not be called when monitoring is disabled")
		return nil, nil
	}
	if err := srv.Start(false); err != nil {
		t.Fatalf("Start: %v", err)
	}
	if srv.monStarted {
		t.Error("line monitor must not start when disabled")
	}
	if srv.TUIExited() != nil {
		t.Error("TUIExited() must be nil when the dashboard is off")
	}
	srv.Shutdown()
}

// TestStart_DashboardFactoryError_FallsBackToMonitor: a construction
// failure degrades to the line monitor instead of losing the terminal UI
// entirely.
func TestStart_DashboardFactoryError_FallsBackToMonitor(t *testing.T) {
	forceTTY(t, true)
	srv := newServer(t, nil)
	srv.newTUI = func(*Server) (dashboard, error) {
		return nil, errors.New("no terminal")
	}
	if err := srv.Start(true); err != nil {
		t.Fatalf("Start: %v", err)
	}
	if !srv.monStarted {
		t.Error("factory error must fall back to the line monitor")
	}
	if srv.TUIExited() != nil {
		t.Error("TUIExited() must be nil after fallback")
	}
	srv.Shutdown()
}

// TestTUIExited_FiresWhenProgramExits: the dashboard exiting on its own
// (the q key) closes TUIExited so main can trigger the graceful shutdown.
func TestTUIExited_FiresWhenProgramExits(t *testing.T) {
	forceTTY(t, true)
	srv := newServer(t, nil)
	dash := newFakeDash()
	srv.newTUI = func(*Server) (dashboard, error) { return dash, nil }
	if err := srv.Start(true); err != nil {
		t.Fatalf("Start: %v", err)
	}
	waitRunStarted(t, dash)
	dash.Exit() // simulate q
	select {
	case <-srv.TUIExited():
	case <-time.After(3 * time.Second):
		t.Fatal("TUIExited() did not fire after the dashboard exited")
	}
	srv.Shutdown()
}

// TestShutdown_TUIQuitPath_RunsOrderedShutdown keeps the shutdown-order
// test honest with the dashboard in the picture: the program exits first
// (q), then Shutdown runs the SAME ordered steps as the line-monitor path
// — the dashboard replaces the monitor step, it does not add one.
func TestShutdown_TUIQuitPath_RunsOrderedShutdown(t *testing.T) {
	forceTTY(t, true)
	srv := newServer(t, nil)

	var (
		mu     sync.Mutex
		record []string
	)
	srv.onShutdownStep = func(step string) {
		mu.Lock()
		record = append(record, "step:"+step)
		mu.Unlock()
	}
	srv.closeModels = func() {
		mu.Lock()
		record = append(record, "closeModels")
		mu.Unlock()
	}

	dash := newFakeDash()
	srv.newTUI = func(*Server) (dashboard, error) { return dash, nil }
	if err := srv.Start(true); err != nil {
		t.Fatalf("Start: %v", err)
	}
	waitRunStarted(t, dash)

	dash.Exit() // q key: the program returns on its own
	select {
	case <-srv.TUIExited():
	case <-time.After(3 * time.Second):
		t.Fatal("TUIExited() did not fire after the dashboard exited")
	}

	srv.Shutdown()

	mu.Lock()
	got := slices.Clone(record)
	mu.Unlock()
	want := []string{"step:udp", "step:monitor", "step:orchestrator", "step:http", "closeModels"}
	if !slices.Equal(got, want) {
		t.Errorf("shutdown steps = %v, want %v", got, want)
	}
}

// TestShutdown_KillsRunningDashboard: shutting down while the dashboard is
// running must Kill it, join its goroutine (no leak), and still run the
// ordered steps.
func TestShutdown_KillsRunningDashboard(t *testing.T) {
	forceTTY(t, true)
	srv := newServer(t, nil)
	var (
		mu     sync.Mutex
		record []string
	)
	srv.onShutdownStep = func(step string) {
		mu.Lock()
		record = append(record, step)
		mu.Unlock()
	}
	dash := newFakeDash()
	srv.newTUI = func(*Server) (dashboard, error) { return dash, nil }
	if err := srv.Start(true); err != nil {
		t.Fatalf("Start: %v", err)
	}
	waitRunStarted(t, dash)

	srv.Shutdown() // must not hang: Kill + join

	if !dash.wasKilled() {
		t.Error("Shutdown must Kill a still-running dashboard")
	}
	mu.Lock()
	got := slices.Clone(record)
	mu.Unlock()
	want := []string{"udp", "monitor", "orchestrator", "http"}
	if !slices.Equal(got, want) {
		t.Errorf("shutdown steps = %v, want %v", got, want)
	}
}

// syncBuf is a bytes.Buffer safe for concurrent use: the logger writes it
// from the dashboard goroutine while the test polls it.
type syncBuf struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *syncBuf) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *syncBuf) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

// awaitTerminalLog polls the captured terminal output for a line until the
// deadline (the exit-marking close can race the error log that follows it).
func awaitTerminalLog(t *testing.T, inner *syncBuf, want string) {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		if strings.Contains(inner.String(), want) {
			return
		}
		time.Sleep(2 * time.Millisecond)
	}
	t.Fatalf("terminal never received %q; got %q", want, inner.String())
}

// A dashboard that exits on its own must hand the terminal back: the
// running predicate goes false when Run returns — BEFORE the crash is
// logged — so the "dashboard exited" error and every later shutdown log
// reach the terminal instead of staying silenced in the ring. A predicate
// that stays true after the exit silences exactly the logs an operator
// needs to see why the process died.
func TestDashboardRunning_FalseAfterDashboardExits(t *testing.T) {
	forceTTY(t, true)
	srv := newServer(t, nil)
	dash := newFakeDash()
	dash.runErr = errors.New("boom") // a mid-session crash
	srv.newTUI = func(*Server) (dashboard, error) { return dash, nil }

	// Tee the process logger through the server's ring with a capturing
	// terminal inner, exactly as InstallLogRing wires it in production.
	inner := &syncBuf{}
	prev := slog.Default()
	srv.logRing.SetTerminalQuiet(srv.dashboardRunning)
	slog.SetDefault(slog.New(srv.logRing.Handler(slog.NewTextHandler(inner, nil))))
	t.Cleanup(func() { slog.SetDefault(prev) })

	if err := srv.Start(true); err != nil {
		t.Fatalf("Start: %v", err)
	}
	waitRunStarted(t, dash)
	if !srv.dashboardRunning() {
		t.Fatal("dashboardRunning must be true while the dashboard runs")
	}

	dash.Exit() // the crash: Run returns the error
	select {
	case <-srv.TUIExited():
	case <-time.After(3 * time.Second):
		t.Fatal("TUIExited() did not fire after the dashboard exited")
	}

	if srv.dashboardRunning() {
		t.Error("dashboardRunning still true after the dashboard exited — terminal silencing would swallow the crash log and every shutdown log")
	}
	awaitTerminalLog(t, inner, "dashboard exited")
	if lines := strings.Join(srv.logRing.Lines(), "\n"); !strings.Contains(lines, "dashboard exited") {
		t.Errorf("ring missing the crash log: %s", lines)
	}

	srv.Shutdown()
	if srv.dashboardRunning() {
		t.Error("dashboardRunning still true after Shutdown")
	}
}

// TestDashboardTTY_Default: the real seam excludes TERM=dumb and otherwise
// reports whether stdout is a terminal.
func TestDashboardTTY_Default(t *testing.T) {
	prev := dashboardTTY
	t.Cleanup(func() { dashboardTTY = prev })
	dashboardTTY = defaultDashboardTTY

	t.Setenv("TERM", "dumb")
	if dashboardTTY() {
		t.Error("TERM=dumb must disable the dashboard even on a TTY")
	}

	t.Setenv("TERM", "xterm-256color")
	want := term.IsTerminal(int(os.Stdout.Fd()))
	if got := dashboardTTY(); got != want {
		t.Errorf("dashboardTTY() = %v, want IsTerminal(stdout) = %v", got, want)
	}
}
