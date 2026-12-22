package diagnostics

import (
	"context"
	"log/slog"
	"os"
	"strings"
	"sync"
)

// DefaultLogRingLines is the ring cap for the session debug log.
const DefaultLogRingLines = 4000

// LogRing is a mutex-guarded ring of the newest log lines (oldest first
// out). The diagnostics writer dumps it as debug.log; the ring is fed by
// the tee handler InstallLogRing puts in front of the process logger.
type LogRing struct {
	mu    sync.Mutex
	lines []string
	max   int

	// quiet is the dashboard-active seam: the predicate server.go
	// installs (its dashboardRunning method). While it reports true the
	// tee's terminal inner receives nothing — stderr writes would
	// corrupt the alternate screen — while the ring keeps everything.
	quiet func() bool
}

// SetTerminalQuiet installs the dashboard-active predicate consulted by
// the tee InstallLogRing puts in front of the process logger. While the
// predicate reports true the terminal inner is silenced (the TUI dashboard
// owns the terminal; INFO+ records on stderr would corrupt its rendering);
// the ring keeps every record either way, so the diagnostics bundle is
// unaffected. nil (the default) keeps INFO+ on stderr, as before.
func (r *LogRing) SetTerminalQuiet(f func() bool) {
	r.mu.Lock()
	r.quiet = f
	r.mu.Unlock()
}

// terminalReceives reports whether the terminal inner should see a record
// right now (predicate read under the lock, called outside it).
func (r *LogRing) terminalReceives() bool {
	r.mu.Lock()
	f := r.quiet
	r.mu.Unlock()
	return f == nil || !f()
}

// NewLogRing builds a ring holding at most maxLines lines; values below
// 1 fall back to the default.
func NewLogRing(maxLines int) *LogRing {
	if maxLines < 1 {
		maxLines = DefaultLogRingLines
	}
	return &LogRing{max: maxLines}
}

// Add appends one line, evicting the oldest past the cap.
func (r *LogRing) Add(line string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.lines = append(r.lines, line)
	if over := len(r.lines) - r.max; over > 0 {
		r.lines = r.lines[over:]
	}
}

// Lines returns the retained lines, oldest first.
func (r *LogRing) Lines() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]string, len(r.lines))
	copy(out, r.lines)
	return out
}

// terminalHandler is InstallLogRing's terminal inner: text format on
// stderr, INFO and up — the pre-install process default's behavior.
func terminalHandler() slog.Handler {
	return slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{Level: slog.LevelInfo})
}

// InstallLogRing routes the process-default logger through the ring: the
// ring sees DEBUG and up, the terminal keeps receiving INFO and up.
//
// The terminal inner is an EXPLICIT handler, never the previous default's
// handler. When the default is still slog's stdlib bridge
// (*slog.defaultHandler), that bridge dispatches through the CURRENT
// slog default at call time: wrapping it makes every INFO+ record recurse
// ring -> bridge -> log.Logger.output (holding the std logger mutex) ->
// handlerWriter -> slog.Default() (the ring again) -> bridge -> the same
// held mutex -> self-deadlock, freezing the process at the first startup
// log line (slog.Info/log.Print never return). The explicit inner writes
// straight to stderr and never touches slog.Default(), cutting the loop.
//
// Called once from the entry point (cmd/audio-server main.run) —
// process-global side effects belong there, never in Build, so tests
// never nest tee handlers.
func InstallLogRing(r *LogRing) {
	slog.SetDefault(slog.New(r.Handler(terminalHandler())))
}

// Handler wraps inner in the tee: Enabled is always true (the ring must
// see debug records), Handle formats every record into the ring with a
// throwaway text handler and forwards it to inner ONLY at INFO and up
// (and only while the ring's terminal is not silenced — SetTerminalQuiet).
// WithAttrs/WithGroups apply to both sides, so group/attr context survives
// in the ring lines exactly as in the terminal output.
func (r *LogRing) Handler(inner slog.Handler) slog.Handler {
	return &ringHandler{ring: r, inner: inner}
}

// ringHandler mirrors the slog.Handler chain semantics exactly: the
// WithAttrs/WithGroup calls are recorded in order (ops) and replayed on a
// throwaway text handler per record, so a ring line renders exactly the
// way the inner (terminal) handler renders the same record.
type ringHandler struct {
	ring  *LogRing
	inner slog.Handler
	ops   []ringOp
}

type ringOp struct {
	attrs []slog.Attr
	group string // non-empty = a WithGroup call
}

func (h *ringHandler) Enabled(_ context.Context, _ slog.Level) bool { return true }

func (h *ringHandler) Handle(ctx context.Context, rec slog.Record) error {
	var buf strings.Builder
	var th slog.Handler = slog.NewTextHandler(&buf, nil)
	for _, op := range h.ops {
		if op.group != "" {
			th = th.WithGroup(op.group)
		}
		if len(op.attrs) > 0 {
			th = th.WithAttrs(op.attrs)
		}
	}
	_ = th.Handle(ctx, rec)
	h.ring.Add(strings.TrimRight(buf.String(), "\n"))
	if rec.Level >= slog.LevelInfo && h.ring.terminalReceives() {
		return h.inner.Handle(ctx, rec)
	}
	return nil
}

func (h *ringHandler) WithAttrs(attrs []slog.Attr) slog.Handler {
	return &ringHandler{
		ring:  h.ring,
		inner: h.inner.WithAttrs(attrs),
		ops:   append(append([]ringOp{}, h.ops...), ringOp{attrs: attrs}),
	}
}

func (h *ringHandler) WithGroup(name string) slog.Handler {
	return &ringHandler{
		ring:  h.ring,
		inner: h.inner.WithGroup(name),
		ops:   append(append([]ringOp{}, h.ops...), ringOp{group: name}),
	}
}
