package main

// Entrypoint tests mirroring tests/unit/test_main_entrypoint.py's TestMain
// (help exits 0) plus the Go brief's additions: a missing explicit config
// file is a non-zero exit with a message, and --microphone forces the
// microphone on AFTER config load while the API still serves on the
// configured host/port. The start/serve package-var hooks mirror the
// oracle tests' monkeypatching of start_server/uvicorn.run — no sockets are
// bound and no models load.

import (
	"bytes"
	"fmt"
	"log/slog"
	"net"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"

	"audioserver/internal/server"
)

// capture swaps the stdout/stderr sinks and silences slog for the test.
func capture(t *testing.T) (out, errBuf *bytes.Buffer) {
	t.Helper()
	out, errBuf = &bytes.Buffer{}, &bytes.Buffer{}
	oldOut, oldErr := stdout, stderr
	stdout, stderr = out, errBuf
	prev := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(&bytes.Buffer{}, nil)))
	t.Cleanup(func() {
		stdout, stderr = oldOut, oldErr
		slog.SetDefault(prev)
	})
	return out, errBuf
}

func TestRun_HelpExitsZero(t *testing.T) {
	out, _ := capture(t)
	if code := run([]string{"--help"}); code != 0 {
		t.Errorf("run(--help) = %d, want 0", code)
	}
	if out.Len() == 0 {
		t.Error("--help printed no usage")
	}
}

func TestRun_MissingExplicitConfig(t *testing.T) {
	_, errBuf := capture(t)
	missing := filepath.Join(t.TempDir(), "nope.yaml")
	code := run([]string{"--config", missing})
	if code == 0 {
		t.Error("run with a missing explicit config exited 0; want non-zero")
	}
	if !strings.Contains(errBuf.String(), "config file not found") ||
		!strings.Contains(errBuf.String(), missing) {
		t.Errorf("stderr = %q, want it to name the missing config file", errBuf.String())
	}
}

func TestRun_MicrophoneFlagOverridesConfig(t *testing.T) {
	capture(t)

	dir := t.TempDir()
	cfgFile := filepath.Join(dir, "cfg.yaml")
	content := "api:\n  host: 127.0.0.1\n  port: 18099\n" +
		"stt:\n  mode: service_with_fallback\n"
	if err := os.WriteFile(cfgFile, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}

	var (
		capturedSrv     *server.Server
		capturedMonitor bool
		serveCalls      int
	)
	oldStart, oldServe := startServer, serve
	startServer = func(s *server.Server, monitorEnabled bool) error {
		capturedSrv, capturedMonitor = s, monitorEnabled
		return nil
	}
	serve = func(*server.Server) error { serveCalls++; return nil }
	t.Cleanup(func() { startServer, serve = oldStart, oldServe })

	code := run([]string{"--config", cfgFile, "--microphone", "--no-monitor"})
	if code != 0 {
		t.Fatalf("run = %d, want 0", code)
	}
	if serveCalls != 1 {
		t.Errorf("serve called %d times, want 1", serveCalls)
	}
	if capturedSrv == nil {
		t.Fatal("startServer hook never saw a server")
	}
	if !capturedSrv.MicEnabled || !capturedSrv.Cfg.Microphone.Enabled {
		t.Errorf("--microphone did not force the microphone on (MicEnabled=%v, cfg=%v)",
			capturedSrv.MicEnabled, capturedSrv.Cfg.Microphone.Enabled)
	}
	if capturedMonitor {
		t.Error("--no-monitor did not disable the monitor")
	}
	if got := capturedSrv.HTTP.Addr; got != "127.0.0.1:18099" {
		t.Errorf("HTTP.Addr = %q, want 127.0.0.1:18099 (config host/port)", got)
	}
}

// TestRun_SignalDuringStartupShutsDownGracefully pins the final-review M5
// fix: SIGTERM/SIGINT handling must be installed BEFORE the startup work
// (config load, Build, startServer), so a signal arriving during startup is
// caught and triggers the graceful shutdown → exit 0. Before the fix
// NotifyContext was installed only after startServer returned; a signal in
// that window hit the process's default disposition and killed it — this
// test signals from inside the startServer stub, which in the old code ran
// with no handler installed (the test binary dies: the RED evidence).
func TestRun_SignalDuringStartupShutsDownGracefully(t *testing.T) {
	capture(t)

	dir := t.TempDir()
	cfgFile := filepath.Join(dir, "cfg.yaml")
	content := "api:\n  host: 127.0.0.1\n  port: 18098\n" +
		"stt:\n  mode: service_with_fallback\n"
	if err := os.WriteFile(cfgFile, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}

	var serveCalls int
	oldStart, oldServe := startServer, serve
	startServer = func(s *server.Server, monitorEnabled bool) error {
		// Signal while startup is still in progress: with the fix the
		// handler is already installed and the signal is buffered for the
		// select below.
		if err := syscall.Kill(os.Getpid(), syscall.SIGTERM); err != nil {
			t.Errorf("kill self: %v", err)
		}
		return nil
	}
	serve = func(*server.Server) error { serveCalls++; return nil }
	t.Cleanup(func() { startServer, serve = oldStart, oldServe })

	done := make(chan int, 1)
	go func() { done <- run([]string{"--config", cfgFile}) }()

	select {
	case code := <-done:
		if code != 0 {
			t.Errorf("run = %d, want 0 (graceful shutdown on SIGTERM during startup)", code)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("run did not return after SIGTERM during startup")
	}
	if serveCalls != 1 {
		t.Errorf("serve called %d times, want 1", serveCalls)
	}
}

// TestRun_TUIExitTriggersGracefulShutdown pins the dashboard wiring: when
// the TUI program exits on its own (the q key), run() triggers the SAME
// graceful shutdown SIGINT would and exits 0 after Serve drains. The serve
// hook is the real s.Serve (loopback, ephemeral port) so the shutdown is
// observable: HTTP.Shutdown unblocks ListenAndServe. Without the TUIExited
// select case, run() would hang forever — the watchdog below catches that.
func TestRun_TUIExitTriggersGracefulShutdown(t *testing.T) {
	// The config validator rejects port 0, so grab a free loopback port
	// the same way: bind, note, release. The real s.Serve then binds it.
	probe, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	port := probe.Addr().(*net.TCPAddr).Port
	probe.Close()

	dir := t.TempDir()
	cfgFile := filepath.Join(dir, "cfg.yaml")
	content := fmt.Sprintf("api:\n  host: 127.0.0.1\n  port: %d\n", port)
	if err := os.WriteFile(cfgFile, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}

	_, errBuf := capture(t)
	tuiCh := make(chan struct{})
	started := make(chan struct{})
	oldTUI, oldStart := tuiExited, startServer
	tuiExited = func(*server.Server) <-chan struct{} { return tuiCh }
	startServer = func(*server.Server, bool) error {
		close(started)
		return nil
	}
	t.Cleanup(func() { tuiExited, startServer = oldTUI, oldStart })

	codeCh := make(chan int, 1)
	go func() { codeCh <- run([]string{"--config", cfgFile}) }()

	select {
	case <-started:
	case <-time.After(5 * time.Second):
		t.Fatalf("run never reached the serve loop; stderr: %s", errBuf.String())
	}

	close(tuiCh) // simulate the q key: the dashboard exited

	select {
	case code := <-codeCh:
		if code != 0 {
			t.Errorf("run after dashboard exit = %d, want 0; stderr: %s", code, errBuf.String())
		}
	case <-time.After(5 * time.Second):
		t.Fatal("run did not shut down after the dashboard exited (missing TUIExited select case?)")
	}
}
