// Package monitor is the console rendering surface of the audio server:
// it periodically renders a status snapshot to an io.Writer and logs each
// bus event as one line, mirroring the Python oracle's terminal monitor
// (adapters/terminal_monitor.py).
//
// Presentation only: it reads snapshots from the events.Store and never
// requires a real TTY. All rendering is panic-contained — a panicking
// writer or a malformed payload must never break the server.
package monitor

import (
	"fmt"
	"io"
	"maps"
	"slices"
	"strings"
	"sync"
	"time"

	"audioserver/internal/events"
)

const (
	// ruleWidth mirrors the oracle's _WIDTH = 60: "=" rules top and bottom.
	ruleWidth = 60

	// header is the stable snapshot title line.
	header = "AUDIO MONITORING BENCHMARK - STATUS"

	// recentShown mirrors the oracle's [-5:] slices for recent events and
	// recent errors (oldest -> newest within the window).
	recentShown = 5

	// transcriptLimit / transcriptKeep / transcriptSuffix mirror the
	// oracle's detection-block truncation: len > 80 -> transcript[:77] + "...".
	transcriptLimit  = 80
	transcriptKeep   = 77
	transcriptSuffix = "..."

	// scoreboardMaxBar mirrors "#" * max(0, min(20, int(score * 20))).
	scoreboardMaxBar = 20

	// defaultMode mirrors getattr(stt, "mode", "local"): an empty sttMode
	// (the oracle's stt=None default) renders as "local".
	defaultMode = "local"

	// stopJoinTimeout mirrors stop()'s thread.join(timeout=2.0).
	stopJoinTimeout = 2 * time.Second
)

// componentMarkers mirrors the oracle's _COMPONENT_MARKERS; any other
// value renders the "??" fallback marker.
var componentMarkers = map[string]string{
	"ok":       "OK",
	"degraded": "!!",
	"error":    "XX",
}

// Monitor renders status snapshots and one-line event logs to a writer.
type Monitor struct {
	store          *events.Store
	sttMode        string
	sttAvailable   func() bool
	w              io.Writer
	renderInterval time.Duration

	mu      sync.Mutex
	running bool
	stop    chan struct{}
	done    chan struct{}

	// dashboardActive is the dashboard-active seam: the predicate
	// server.go installs (its dashboardRunning method). While it reports
	// true the TUI owns the terminal and LogEvent stays silent.
	dashboardActive func() bool
}

// SetDashboardActive installs the dashboard-active predicate. While it
// reports true the Bubble Tea dashboard owns the terminal, and the bus's
// raw "EVENT ..." lines must NOT be printed over the alternate screen
// (they landed at the cursor inside the alt screen — a "stray block
// above the header" anomaly). Unwired (nil), every bus event writes one
// line exactly as before.
func (m *Monitor) SetDashboardActive(f func() bool) {
	m.mu.Lock()
	m.dashboardActive = f
	m.mu.Unlock()
}

// dashboardQuiet reports whether the monitor must stay silent right now.
// The predicate is read under the lock and called OUTSIDE it, so a
// predicate that re-enters the monitor can never deadlock.
func (m *Monitor) dashboardQuiet() bool {
	m.mu.Lock()
	f := m.dashboardActive
	m.mu.Unlock()
	return f != nil && f()
}

// New creates a Monitor and subscribes its LogEvent method value to the
// bus — exactly ONE registration (the bus dedupes by code pointer, so a
// second Subscribe(m.LogEvent) by the caller is a no-op, and the monitor
// must never register the same handler twice itself). A nil bus skips
// the subscription; a nil sttAvailable seam renders service=unknown,
// mirroring the oracle's stt=None.
func New(store *events.Store, bus *events.Bus, sttMode string, sttAvailable func() bool, w io.Writer, renderInterval time.Duration) *Monitor {
	m := &Monitor{
		store:          store,
		sttMode:        sttMode,
		sttAvailable:   sttAvailable,
		w:              w,
		renderInterval: renderInterval,
	}
	if bus != nil {
		bus.Subscribe(m.LogEvent)
	}
	return m
}

// ------------------------------------------------------------- rendering

// RenderSnapshot renders the current system snapshot to stable text,
// mirroring the oracle's render_snapshot: width-60 "=" rules around the
// header, Started (offset-free local ISO-8601), component markers, the
// STT backend line, device ingress lines, the pinned Latest Detection
// block (only-when-set fields, transcripts truncated past 80 chars),
// the Wakeword Scores scoreboard, the last 5 recent events
// (oldest -> newest), and the last 5 recent errors.
//
// Rendering is panic-contained: the oracle catches at each call site;
// here a recover keeps RenderSnapshot itself safe to call anywhere,
// falling back to a minimal header snapshot.
//
// Python iterated the snapshot's component/score dicts in insertion
// order; the Go store keeps them in unordered maps, so names are sorted
// for a stable render.
func (m *Monitor) RenderSnapshot() (out string) {
	defer func() {
		if recover() != nil {
			out = minimalSnapshot()
		}
	}()
	out = m.render()
	return out
}

// minimalSnapshot is the panic-contained fallback: the header block
// without any snapshot data.
func minimalSnapshot() string {
	rule := strings.Repeat("=", ruleWidth)
	return strings.Join([]string{rule, header, rule}, "\n")
}

func (m *Monitor) render() string {
	rule := strings.Repeat("=", ruleWidth)
	lines := []string{
		rule,
		header,
		rule,
		"Started: " + events.FormatISO(m.store.StartedAt),
	}

	// Component Status
	lines = append(lines, "", "Component Status:")
	components := m.store.ComponentStatus()
	if len(components) == 0 {
		lines = append(lines, "  (none reported)")
	} else {
		for _, name := range slices.Sorted(maps.Keys(components)) {
			value := components[name]
			marker, ok := componentMarkers[value]
			if !ok {
				marker = "??"
			}
			lines = append(lines, fmt.Sprintf("  %s: [%s] (%s)", name, marker, value))
		}
	}

	// STT backend
	lines = append(lines, "", m.renderSTT())

	// Devices
	lines = append(lines, "", "Devices:")
	devices := m.store.Devices()
	if len(devices) == 0 {
		lines = append(lines, "  (no devices)")
	} else {
		for _, d := range devices {
			ingress := "ok"
			if !d.IngressOK {
				ingress = "DOWN"
			}
			level := "n/a"
			if d.AudioLevelDBFS != nil {
				level = fmt.Sprintf("%.1f dBFS", *d.AudioLevelDBFS)
			}
			lines = append(lines, fmt.Sprintf(
				"  %s (%s) ingress=%s audio=%s buffered=%d last_seen=%s",
				d.DeviceID, d.SourceKind, ingress, level,
				d.BufferDepthPackets, d.LastSeen.Format("15:04:05"),
			))
		}
	}

	// Latest Detection (only when pinned)
	if d := m.store.LastDetection(); d != nil {
		lines = append(lines, "")
		lines = append(lines, renderDetection(*d)...)
	}

	// Wakeword Scores
	if scores := m.store.WakewordScoreboard(); len(scores) > 0 {
		lines = append(lines, "", "Wakeword Scores:")
		for _, phrase := range slices.Sorted(maps.Keys(scores)) {
			score := scores[phrase]
			filled := max(0, min(scoreboardMaxBar, int(score*scoreboardMaxBar)))
			lines = append(lines, fmt.Sprintf("  %s: %.2f [%s]", phrase, score, strings.Repeat("#", filled)))
		}
	}

	// Recent Events (last 5, oldest -> newest)
	lines = append(lines, "", "Recent Events:")
	recent := m.store.RecentEventsNewestFirst(recentShown)
	if len(recent) == 0 {
		lines = append(lines, "  (none)")
	} else {
		slices.Reverse(recent)
		for _, e := range recent {
			lines = append(lines, "  - "+eventLine(e))
		}
	}

	// Recent Errors (last 5, oldest -> newest; header only when present)
	if errs := m.store.RecentErrors(); len(errs) > 0 {
		lines = append(lines, "", "Recent Errors:")
		if len(errs) > recentShown {
			errs = errs[len(errs)-recentShown:]
		}
		for _, msg := range errs {
			lines = append(lines, "  - "+msg)
		}
	}

	lines = append(lines, rule)
	return strings.Join(lines, "\n")
}

// renderSTT mirrors the oracle's _render_stt:
// "STT Backend: mode=<mode> service=available|unavailable|unknown".
// A nil sttAvailable seam stands in for the oracle's stt=None and
// renders "unknown".
func (m *Monitor) renderSTT() string {
	mode := m.sttMode
	if mode == "" {
		mode = defaultMode
	}
	availability := "unknown"
	if m.sttAvailable != nil {
		if m.sttAvailable() {
			availability = "available"
		} else {
			availability = "unavailable"
		}
	}
	return fmt.Sprintf("STT Backend: mode=%s service=%s", mode, availability)
}

// renderDetection mirrors the oracle's _render_detection: Type/Time/
// Device always, then only-when-set Wake phrase (with per-score "%.2f"),
// Speaker (confidence "%.2f" or n/a), Transcript (truncated past 80
// chars), and Error.
func renderDetection(d events.Event) []string {
	lines := []string{
		"Latest Detection:",
		"  Type: " + d.EventType,
		"  Time: " + d.Timestamp.Format("15:04:05"),
		"  Device: " + d.DeviceID,
	}
	if d.WakewordPhrase != nil && *d.WakewordPhrase != "" {
		scores := make([]string, 0, len(d.WakewordScores))
		for _, s := range d.WakewordScores {
			scores = append(scores, fmt.Sprintf("%.2f", s))
		}
		lines = append(lines, fmt.Sprintf("  Wake phrase: '%s' (%s)", *d.WakewordPhrase, strings.Join(scores, ", ")))
	}
	if d.SpeakerID != nil && *d.SpeakerID != "" {
		confidence := "n/a"
		if d.SpeakerConfidence != nil {
			confidence = fmt.Sprintf("%.2f", *d.SpeakerConfidence)
		}
		lines = append(lines, fmt.Sprintf("  Speaker: %s (%s)", *d.SpeakerID, confidence))
	}
	if d.Transcription != nil && *d.Transcription != "" {
		lines = append(lines, "  Transcript: "+truncateTranscript(*d.Transcription))
	}
	if d.Error != nil && *d.Error != "" {
		lines = append(lines, "  Error: "+*d.Error)
	}
	return lines
}

// truncateTranscript mirrors the oracle: len > 80 -> first 77 chars + "...".
// The oracle's len()/slicing operate on Python str, i.e. CODE POINTS —
// truncation counts runes and never splits a multi-byte rune.
func truncateTranscript(s string) string {
	r := []rune(s)
	if len(r) > transcriptLimit {
		return string(r[:transcriptKeep]) + transcriptSuffix
	}
	return s
}

// eventLine mirrors the oracle's _event_line: one stable line per event,
// shared by the Recent Events block and the EVENT log lines. Speaker and
// transcript default to "-"; the error suffix appears only when set. The
// playback_started latency fields (first_audio_ms / queue_ms / item) are
// appended when present — the ms values are the only honest latency
// readout (timestamps have 1s resolution), and log-based latency analysis
// needs them.
func eventLine(e events.Event) string {
	speaker := "-"
	if e.SpeakerID != nil && *e.SpeakerID != "" {
		speaker = *e.SpeakerID
	}
	transcript := "-"
	if e.Transcription != nil && *e.Transcription != "" {
		transcript = *e.Transcription
	}
	errorPart := ""
	if e.Error != nil && *e.Error != "" {
		errorPart = " error=" + *e.Error
	}
	var latency string
	if ms, ok := metaMs(e.Metadata["first_audio_ms"]); ok {
		latency += fmt.Sprintf(" first_audio_ms=%d", ms)
	}
	if ms, ok := metaMs(e.Metadata["queue_ms"]); ok {
		latency += fmt.Sprintf(" queue_ms=%d", ms)
	}
	if id, ok := e.Metadata["item_id"].(string); ok && id != "" {
		latency += " item=" + id
	}
	return fmt.Sprintf("%s %s device=%s speaker=%s transcript=%s%s%s",
		e.Timestamp.Format("15:04:05"), e.EventType, e.DeviceID, speaker, transcript, errorPart, latency)
}

// metaMs extracts an integer millisecond value from event metadata — an
// int from the in-memory bus, a float64 after a JSON round-trip — and
// reports whether the value was present and numeric.
func metaMs(v any) (int, bool) {
	switch n := v.(type) {
	case int:
		return n, true
	case float64:
		return int(n), true
	}
	return 0, false
}

// ---------------------------------------------------------------- logging

// LogEvent writes one "EVENT <event_line>\n" line (bus-subscriber safe).
// Mirroring the oracle's log_event, writer failures are contained: a
// panicking or erroring writer never raises through the monitor. While
// the dashboard is active (SetDashboardActive) the line is dropped — the
// alternate screen owns the terminal.
func (m *Monitor) LogEvent(e events.Event) {
	if m.dashboardQuiet() {
		return
	}
	m.write("EVENT " + eventLine(e) + "\n")
}

// write is the single writer chokepoint: a nil writer is a no-op and a
// panicking Write is recovered, mirroring the oracle's try/except around
// every _write call site.
func (m *Monitor) write(text string) {
	defer func() { _ = recover() }() // a panicking writer never raises through the monitor
	if m.w == nil {
		return
	}
	_, _ = m.w.Write([]byte(text))
}

// ---------------------------------------------------------------- lifecycle

// Start runs the periodic refresh on a goroutine: for each
// renderInterval it writes RenderSnapshot()+"\n". The FIRST render
// happens at +renderInterval, not immediately (Python parity: the oracle
// waits on its stop event before the first write). Idempotent: Start on
// a running monitor is a no-op.
func (m *Monitor) Start() {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.running {
		return
	}
	m.running = true
	m.stop = make(chan struct{})
	m.done = make(chan struct{})
	stop, done := m.stop, m.done

	go func() {
		defer close(done)
		for {
			timer := time.NewTimer(m.renderInterval)
			select {
			case <-stop:
				timer.Stop()
				return
			case <-timer.C:
				m.write(m.RenderSnapshot() + "\n")
			}
		}
	}()
}

// Stop signals the refresh goroutine and joins it within 2s (Python
// parity: join(timeout=2.0)); after Stop returns, no further renders are
// written. Start may be called again afterwards.
func (m *Monitor) Stop() {
	m.mu.Lock()
	if !m.running {
		m.mu.Unlock()
		return
	}
	m.running = false
	stop, done := m.stop, m.done
	m.stop, m.done = nil, nil
	m.mu.Unlock()

	close(stop)
	select {
	case <-done:
	case <-time.After(stopJoinTimeout):
	}
}
