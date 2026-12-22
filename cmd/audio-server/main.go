// Command audio-server is the entry point of the Go rewrite of the audio
// server (the Python oracle's src/audio_server/__main__.py). Flags:
//
//	--config      YAML config path (default: $AUDIO_SERVER_CONFIG or config/config.yaml)
//	--no-monitor  disable the periodic terminal monitor
//	--microphone  enable the local microphone even if the config disables it
//
// Logging mapping (approved deviation): the oracle configures
// logging.basicConfig(level=INFO, format="%(asctime)s %(levelname)s
// %(name)s: %(message)s"). This binary keeps Go's default log/slog text
// handler, which renders the same information — "2026/12/11 15:20:05 INFO
// message key=value" — without the Python logger name and as key-value
// attributes instead of %-formatting. The exact Python format is not
// required; startup/shutdown ordering and component statuses are.
//
// SIGINT/SIGTERM trigger the graceful shutdown (microphone → UDP → monitor
// → orchestrator → HTTP), mirroring the oracle's finally block. When
// stdout is a real terminal (and TERM is not "dumb"), the periodic monitor
// is replaced by the Bubble Tea TUI dashboard; exiting the dashboard (q /
// Ctrl+C) triggers that same graceful shutdown.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"os"
	"os/signal"
	"syscall"

	"audioserver/internal/config"
	"audioserver/internal/server"
)

// stdout/stderr are package vars so tests capture output instead of writing
// to the console; the startServer/serve hooks mirror the oracle tests'
// monkeypatching of start_server and uvicorn.run (tests observe the wired
// Server without binding sockets).
var (
	stdout io.Writer = os.Stdout
	stderr io.Writer = os.Stderr

	startServer = func(s *server.Server, monitorEnabled bool) error {
		return s.Start(monitorEnabled)
	}
	serve = func(s *server.Server) error {
		return s.Serve()
	}
	// tuiExited returns a channel that closes when the TUI dashboard
	// program exits on its own (q / Ctrl+C); a test seam like the hooks
	// above. The channel is nil when the dashboard is not running — a
	// nil channel blocks forever in a select, which is exactly right.
	tuiExited = func(s *server.Server) <-chan struct{} {
		return s.TUIExited()
	}
)

func main() {
	os.Exit(run(os.Args[1:]))
}

// run is main's testable body: it returns the process exit code.
func run(args []string) int {
	fs := flag.NewFlagSet("audio-server", flag.ContinueOnError)
	fs.SetOutput(stdout)
	configPath := fs.String("config", "", "YAML config path (default: $AUDIO_SERVER_CONFIG or config/config.yaml)")
	noMonitor := fs.Bool("no-monitor", false, "disable the periodic terminal monitor")
	microphone := fs.Bool("microphone", false, "enable the local microphone even if config disables it")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0 // --help exits 0, usage already printed
		}
		return 2 // flag syntax error; the FlagSet already reported it
	}

	// Signal handling is installed BEFORE the startup work (final-review
	// M5): a SIGINT/SIGTERM arriving during config load, Build, or
	// startServer is caught and buffered for the graceful-shutdown select
	// below instead of killing the process with the default disposition.
	// Startup order and exit codes are unchanged.
	sigCtx, stopSignals := signal.NotifyContext(context.Background(),
		os.Interrupt, syscall.SIGTERM)
	defer stopSignals()

	cfg, err := config.Load(*configPath)
	if err != nil {
		fmt.Fprintln(stderr, err)
		return 1
	}
	// The --microphone flag forces the microphone on AFTER config load
	// (oracle: config["microphone"]["enabled"] = True).
	if *microphone {
		cfg.Microphone.Enabled = true
	}

	srv, err := server.Build(cfg)
	if err != nil {
		fmt.Fprintln(stderr, "server build failed:", err)
		return 1
	}
	// Route the process logger through the diagnostics log ring (ring sees
	// debug+, terminal stays info+) — process-global, so it is installed
	// here in the entry point, never inside Build (tests call Build
	// repeatedly and must not nest tee handlers).
	srv.InstallLogRing()

	if err := startServer(srv, !*noMonitor); err != nil {
		fmt.Fprintln(stderr, err)
		srv.Shutdown() // release whatever Start already brought up
		return 1
	}
	slog.Info("serving API", "url", fmt.Sprintf("http://%s:%d", cfg.API.Host, cfg.API.Port))

	// SIGINT/SIGTERM (already being watched since before the startup work)
	// → graceful shutdown (oracle finally block); the serve goroutine
	// unblocks and the process exits 0.
	serveDone := make(chan error, 1)
	go func() { serveDone <- serve(srv) }()

	code := 0
	select {
	case err := <-serveDone:
		// Bind or serve errors are fatal.
		if err != nil {
			fmt.Fprintln(stderr, "server error:", err)
			code = 1
		}
	case <-sigCtx.Done():
		srv.Shutdown()
		<-serveDone
	case <-tuiExited(srv):
		// The dashboard exited on its own (q / Ctrl+C): run the SAME
		// graceful shutdown SIGINT would, then let Serve drain.
		srv.Shutdown()
		<-serveDone
	}
	srv.Shutdown() // idempotent; covers the serve-error path too
	return code
}
